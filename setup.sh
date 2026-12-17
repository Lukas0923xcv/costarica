#!/usr/bin/env bash
# One-time setup on Linux: builds the Rust generator, creates a Python
# virtual environment with PyTorch (CUDA) and the other packages, and
# exports the glyph templates. Safe to run again after `git pull`.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v cargo >/dev/null; then
  echo "Rust is missing. Install it with:  curl https://sh.rustup.rs -sSf | sh   then open a new terminal."
  exit 1
fi
if ! python3 -c "import venv, ensurepip" 2>/dev/null; then
  echo "python3-venv is missing. On Ubuntu/Debian:  sudo apt install python3-venv"
  exit 1
fi

echo "== Building the generator (Rust)"
cargo build --release --manifest-path platesim/Cargo.toml

echo "== Python environment"
[ -d .venv ] || python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
pip install --upgrade pip
# PyPI's torch wheels ship with CUDA; RTX 50xx cards (Blackwell) need CUDA 12.8 or newer,
# which current wheels have
python -c "import torch" 2>/dev/null || pip install torch
pip install -r requirements.txt

echo "== Glyph templates"
./platesim/target/release/platesim templates --out data/templates

echo "== Check"
python - <<'EOF'
import torch
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| PyTorch", torch.__version__, "| CUDA", torch.version.cuda)
    x = torch.randn(1024, 1024, device="cuda"); (x @ x).sum().item()
    print("GPU test ok")
else:
    print("WARNING: PyTorch sees no GPU. Check `nvidia-smi`; the app still runs on the CPU, slowly.")
EOF
echo
echo "Done. Start the app with:  ./run.sh   then open http://localhost:8000"
