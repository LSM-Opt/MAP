"""Discovers devices and maps the logical names in the YAML to real IDs. No model is loaded."""

import csv
from dataclasses import asdict, dataclass, field
import io
import json
import os
import re
import subprocess
import sys

from .errors import DeviceNotFoundError

# Vendor list shared by the discovery, configuration and startup rules. Discovery runs in this
# order.
VENDORS = ("nvidia", "mobilint", "rebellions")


@dataclass
class Device:
    vendor: str
    kind: str
    index: str
    identifier: str
    name: str
    total_memory_mib: float | None = None
    free_memory_mib: float | None = None
    status: str = "unknown"
    usable: bool = True


@dataclass
class Probe:
    vendor: str
    status: str  # ok / no_devices / missing_tool / failed / timeout / unrecognized
    detail: str = ""


@dataclass
class Inventory:
    devices: list[Device] = field(default_factory=list)
    probes: list[Probe] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def run_command(command, timeout=10):
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=timeout, check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        # Exit code 6 in the NVIDIA documentation means the object was not found.
        if result.returncode == 6 and "no devices" in detail.lower():
            return ""
        raise RuntimeError(f"{command[0]} exit={result.returncode}: {detail[:2000]}")
    return result.stdout


def memory_number(value):
    try:
        result = float(value)
        return result if result >= 0 else None
    except (ValueError, TypeError):
        return None


def parse_nvidia(text):
    devices = []
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        if len(row) != 7:
            raise ValueError("nvidia-smi CSV에서 7개 열을 기대했습니다.")
        index, uuid, name, total, free, bus, mig = [item.strip() for item in row]
        if not index.isdecimal() or not uuid.startswith("GPU-"):
            raise ValueError("nvidia-smi에서 유효한 장치 index/UUID를 얻지 못했습니다.")
        # A successful query means the device responds. Memory fit is checked at load time.
        usable = mig.lower() != "enabled"
        devices.append(Device("nvidia", "GPU", index, uuid, name,
                              memory_number(total), memory_number(free),
                              "available" if usable else "MIG enabled (unsupported)", usable))
    return devices


def visible_nvidia(devices):
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return devices
    if mask.strip() in {"", "-1"}:
        return []
    identifiers = [value.strip() for value in mask.split(",")]
    if not all(value.startswith("GPU-") for value in identifiers):
        # CUDA numbering can differ from the nvidia-smi order. Check it in a separate process.
        script = (
            "import json,torch; print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) "
            "for i in range(torch.cuda.device_count())]))"
        )
        output = run_command([sys.executable, "-c", script], timeout=30)
        identifiers = json.loads(output.strip().splitlines()[-1])
    selected = []
    for identifier in identifiers:
        if not identifier.startswith("GPU-"):
            identifier = "GPU-" + identifier
        matches = [device for device in devices if device.identifier.startswith(identifier)]
        if len(matches) != 1:
            raise ValueError(f"CUDA_VISIBLE_DEVICES의 ID를 유일하게 확인할 수 없습니다: {identifier}")
        if matches[0] not in selected:
            selected.append(matches[0])
    return selected


def parse_mobilint_listing(text):
    """Uses the device path or an explicit (dev N). The row number of the table is ignored."""
    indices = set(re.findall(r"/dev/aries(\d+)\b", text))
    indices.update(re.findall(
        r"^NPU\s+\d+:\s+aries\S*\s+\(dev\s+(\d+)\)\s*$", text, re.I | re.M,
    ))
    indices = sorted(indices, key=int)
    if not indices and text.strip() and not re.search(r"no (?:npu |aries )?devices", text, re.I):
        raise ValueError("Mobilint 출력에서 /dev/ariesN 또는 aries (dev N)을 찾지 못했습니다.")
    return indices


def labeled_memory(text, label):
    # Only fields with an explicit unit and meaning are parsed. Numbers without a unit are not
    # guessed.
    pattern = rf"(?:{label}\s+memory|memory\s+{label})\s*[:=|]\s*([0-9.]+)\s*(MiB|GiB|MB|GB)\b"
    match = re.search(pattern, text, re.I)
    if not match:
        return None
    value = memory_number(match.group(1))
    if value is None:
        return None
    factors = {"mib": 1, "gib": 1024, "mb": 10**6 / 2**20, "gb": 10**9 / 2**20}
    return value * factors[match.group(2).lower()]


def parse_mobilint_status(index, text):
    # Treat it as MLA100 etc. only when the product name is actually printed.
    match = re.search(r"\bMLA\s*[-_]?\s*(\d+)\b", text, re.I)
    name = "MLA" + match.group(1) if match else "Mobilint ARIES (model unknown)"
    product = re.search(r"^\s*Product\s*:\s*(\S[^\n]*)", text, re.M)
    if product:
        name = product.group(1).strip()
    failed = bool(re.search(r"\b(error|offline|unavailable|fault)\b", text, re.I))
    status = "unavailable" if failed else "unknown"
    if not failed and re.search(r"\b(ready|normal|healthy|online)\b", text, re.I):
        status = "available"
    total = labeled_memory(text, "total")
    free = labeled_memory(text, "free")
    used = labeled_memory(text, "used")
    # qb 1.4 --query prints Usage/Total with units under Memory.
    section = re.search(r"^    Memory\s*\n((?:        [^\n]*\n?)+)", text, re.M)
    if section:
        total = labeled_memory(re.sub(r"\bTotal\s*:", "Total memory:", section.group(1)), "total")
        used = labeled_memory(re.sub(r"\bUsage\s*:", "Used memory:", section.group(1)), "used")
    if free is None and total is not None and used is not None and used <= total:
        free = total - used
    return Device("mobilint", "NPU", index, f"/dev/aries{index}", name,
                  total, free, status=status, usable=not failed)


def bytes_to_mib(value):
    number = memory_number(value)
    return None if number is None else number / 2**20


def rebellions_json():
    """Read a single driver snapshot. Older PC3 drivers ship rbln-stat."""
    try:
        return run_command(["rbln-smi", "-j"])
    except FileNotFoundError:
        return run_command(["rbln-stat", "--json"])


def parse_rebellions(text):
    """Reads the devices list of `rbln-stat --json`. The schema is the one observed on PC3 (KMD
    3.0.0).
    """
    if not text.strip():
        return []
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("devices"), list):
        raise ValueError("rbln-stat JSON에서 devices 목록을 찾지 못했습니다.")
    devices = []
    seen = set()
    for row in data["devices"]:
        if not isinstance(row, dict):
            raise ValueError("rbln-stat 장치 항목이 매핑이 아닙니다.")
        index, name = row.get("npu"), row.get("name")
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError("rbln-stat에서 유효한 장치 index를 얻지 못했습니다.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("rbln-stat에서 장치 제품명을 얻지 못했습니다.")
        seen.add(index)
        # Prefer the UUID so that the same board is addressed after a reboot. Fall back to the
        # device node.
        uuid, node = row.get("uuid"), row.get("device")
        if isinstance(uuid, str) and uuid.strip():
            identifier = uuid.strip()
        else:
            node = node.strip() if isinstance(node, str) and node.strip() else f"rbln{index}"
            identifier = node if node.startswith("/dev/") else f"/dev/{node}"
        memory = row.get("memory") if isinstance(row.get("memory"), dict) else {}
        total, used = bytes_to_mib(memory.get("total")), bytes_to_mib(memory.get("used"))
        free = total - used if total is not None and used is not None and used <= total else None
        status = row.get("status")
        usable = status == "normal"
        devices.append(Device("rebellions", "NPU", str(index), identifier, name.strip(), total, free,
                              "available" if usable else f"{status} (unsupported)", usable))
    return devices


def discover_devices():
    inventory = Inventory()
    for vendor in VENDORS:
        found = []
        try:
            if vendor == "nvidia":
                text = run_command([
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,memory.total,memory.free,pci.bus_id,mig.mode.current",
                    "--format=csv,noheader,nounits",
                ])
                found = visible_nvidia(parse_nvidia(text))
            elif vendor == "rebellions":
                found = parse_rebellions(rebellions_json())
            else:
                listing = run_command(["mobilint-cli", "status", "--list-npus"])
                for index in parse_mobilint_listing(listing):
                    text = run_command(["mobilint-cli", "status", "--id", index,
                                        "--query", "--select", "PRODUCT,MEMORY,PCI"])
                    found.append(parse_mobilint_status(index, text))
            inventory.devices.extend(found)
            inventory.probes.append(Probe(vendor, "ok" if found else "no_devices"))
        except FileNotFoundError as exc:
            inventory.probes.append(Probe(vendor, "missing_tool", str(exc)))
        except subprocess.TimeoutExpired as exc:
            inventory.probes.append(Probe(vendor, "timeout", str(exc)))
        except (OSError, RuntimeError) as exc:
            inventory.probes.append(Probe(vendor, "failed", str(exc)))
        except (ValueError, KeyError, IndexError) as exc:
            inventory.probes.append(Probe(vendor, "unrecognized", str(exc)))
    return inventory


# rbln-stat reports "RBLN-CA22". "ATOM" alone does not identify the product.
PRODUCT_PATTERNS = (
    ("A100", r"\bA100\b"), ("H100", r"\bH100\b"),
    ("RTX5090", r"\bRTX\s*5090\b"), ("MLA100", r"\bMLA\s*[-_]?\s*100\b"),
    ("CA22", r"\bCA\s*[-_]?\s*22\b"),
)


def product_alias(name):
    """Finds the canonical name of a known product in the name reported by the discovery tool. None
    if unknown.
    """
    upper = name.upper()
    for alias, pattern in PRODUCT_PATTERNS:
        if re.search(pattern, upper):
            return alias
    return None


def canonical_name(name):
    """Normalizes only differences in the canonical spelling. It does not pick H100 etc. by
    substring search.
    """
    return product_alias(name) or re.sub(r"[^A-Z0-9]", "", name.upper())


def map_devices(profile, inventory):
    mapping = {}
    used = set()
    # Devices of the same product are chosen in ascending order of the real index, not in YAML
    # order.
    requested = sorted(profile.devices, key=lambda key: (key[:3], int(key[3:])))
    detected = sorted(inventory.devices, key=lambda device: (device.vendor, int(device.index)))
    # Reserve explicit IDs before assigning interchangeable devices to unpinned slots.
    for logical in sorted(requested, key=lambda key: profile.devices[key].identifier is None):
        request = profile.devices[logical]
        candidates = []
        for device in detected:
            if device.identifier in used or not device.usable or device.kind != logical[:3]:
                continue
            # Per-device product names declared by the user. The alias is not applied to every ARIES
            # device.
            declared = profile.runtimes.get(device.vendor, {}).get("device_names", {})
            name = declared.get(device.identifier, device.name)
            if canonical_name(name) != canonical_name(request.name):
                continue
            if request.identifier is not None and request.identifier not in {device.identifier, device.index}:
                continue
            candidates.append(device)
        if not candidates:
            diagnostics = "; ".join(f"{probe.vendor}: {probe.status} {probe.detail}" for probe in inventory.probes)
            raise DeviceNotFoundError(
                f"IDX {profile.idx}: {logical}={request.name} (ID={request.identifier})를 사용할 수 없습니다. {diagnostics}",
                stage="mapping", action="장치명/ID, 드라이버 도구, CUDA_VISIBLE_DEVICES를 확인하세요.",
            )
        mapping[logical] = candidates[0]
        used.add(candidates[0].identifier)
    # prepare_plan builds its engine list in this order, which also determines round-robin order.
    return {logical: mapping[logical] for logical in requested}
