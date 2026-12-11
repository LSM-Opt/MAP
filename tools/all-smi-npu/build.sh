#!/bin/bash
# Build all-smi 0.28.1 with the NPU patch (all-smi-npu.patch) and install the binary in this directory.
#
# all-smi is https://github.com/lablup/all-smi (Apache-2.0, see LICENSE.all-smi). The patch adds
# per-board NPU rows and panels to the local view; `unified_vllm all-smi` runs the binary built here.
#
# Needs git, Rust >= 1.96 (cargo) and protoc. Optional environment:
#   ALLSMI_SRC        checkout to build in (default: ~/.cache/unified-vllm/all-smi-v0.28.1)
#   CARGO_HOME        a Rust install outside the default location (its bin/ is put on PATH)
#   PROTOC            protoc executable (default: protoc on PATH)
#   CARGO_TARGET_DIR  build directory (default: $ALLSMI_SRC/target)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${ALLSMI_SRC:-${XDG_CACHE_HOME:-$HOME/.cache}/unified-vllm/all-smi-v0.28.1}
REV=03e8fd0d35b359f43ef3ea935f4b919806fb76a1          # tag v0.28.1
if [ -n "${CARGO_HOME:-}" ]; then
  export PATH="$CARGO_HOME/bin:$PATH"
fi
PROTOC=${PROTOC:-$(command -v protoc || true)}
export PROTOC
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$SRC/target}

command -v cargo >/dev/null || { echo "cargo not found: install Rust (https://rustup.rs) or set CARGO_HOME"; exit 1; }
[ -n "$PROTOC" ] && [ -x "$PROTOC" ] || { echo "protoc not found: install it or set PROTOC"; exit 1; }
if [ ! -e "$SRC/.git" ]; then   # a directory, or a file in a git worktree
  mkdir -p "$(dirname "$SRC")"
  git clone --depth 1 --branch v0.28.1 https://github.com/lablup/all-smi.git "$SRC"
fi
cd "$SRC"
[ "$(git rev-parse HEAD)" = "$REV" ] || { echo "$SRC is not all-smi v0.28.1 ($REV)"; exit 1; }
if git diff --quiet; then
  git apply "$HERE/all-smi-npu.patch"
elif ! git diff | cmp -s - "$HERE/all-smi-npu.patch"; then
  echo "$SRC has changes that differ from all-smi-npu.patch (an older patch, or local edits)."
  echo "Run 'git -C $SRC checkout -- .' to start over from v0.28.1."
  exit 1
fi
cargo --version
rustc --version
# Unit tests of the patched modules, then the release binary.
cargo test --locked --release --lib --bins -- pc3_npu local_details layout gpu_renderer process_list gpu_sparkline_panel aggregator render_snapshot
cargo build --locked --release --bin all-smi
install -m 755 "$CARGO_TARGET_DIR/release/all-smi" "$HERE/all-smi"
"$HERE/all-smi" --version
