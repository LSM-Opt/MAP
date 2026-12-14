"""Compile a locally generated float32 MLP TorchScript archive for ARIES using qb Compiler 1.4."""

from pathlib import Path
import re

from .ca22_mlp import source_probe
from .graph import _version, _write_json
from .registry import Registry
from .spec import validate_spec


def make_spec(registry, artifact_id):
    source, probe = source_probe(Registry(registry), artifact_id)
    return validate_spec({"schema_version": 1, "kind": "subgraph", "backend": "mobilint-hf-mlp",
                          "target": "MLA100", "model": source["model"], "revision": source["revision"],
                          "dtype": source["dtype"], "passes": source["passes"], "shapes": {"input": probe["shape"]},
                          "options": {"source_artifact": artifact_id, "module": probe["module"],
                                      "calibration": "random-compilability"}})


def compile_probe(spec, output_dir, registry):
    spec = validate_spec(spec)
    source_id = spec["options"]["source_artifact"]
    if spec != make_spec(registry, source_id):
        raise ValueError("Mobilint MLP specification differs from the source artifact")
    import qbcompiler
    import torch

    version = _version("qbcompiler", qbcompiler)
    if not re.match(r"^1\.4(?:[.+-]|$)", version):
        raise ValueError(f"mobilint-hf-mlp supports qbcompiler 1.4.x; installed version: {version}")
    archive = Registry(registry).artifact_path(source_id) / "probe" / "transformed.pt"
    traced = torch.jit.load(str(archive), map_location="cpu")
    inputs = [argument for argument in traced.forward.schema.arguments if argument.name != "self"]
    if len(inputs) != 1:
        raise ValueError("expected a TorchScript MLP with a single tensor input")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "transformed.mxq"
    sample = torch.randn(spec["shapes"]["input"], generator=torch.Generator().manual_seed(2026), dtype=torch.float32)
    qbcompiler.mxq_compile(model=str(archive), target_device="aries-rb", save_path=str(output),
                           backend="torchscript", feed_dict={inputs[0].name: sample},
                           device="cpu", use_random_calib=True, cpu_offload=False)
    if not output.is_file() or output.stat().st_size == 0:
        raise ValueError("qbcompiler did not write a nonempty transformed.mxq")
    result = {"kind": "subgraph", "entrypoint": output.name,
              "versions": {"qbcompiler": version, "torch": str(torch.__version__)},
              "validation": {"status": "unverified", "scope": "none"},
              "details": {"source_artifact": source_id, "module": spec["options"]["module"], "sdk_target": "aries-rb",
                          "input_shape": spec["shapes"]["input"], "source_dtype": "float32",
                          "calibration": "SDK random input for compilability only", "cpu_offload": False,
                          "npu_execution_verified": False}}
    _write_json(directory / "mlp_result.json", result)
    return result
