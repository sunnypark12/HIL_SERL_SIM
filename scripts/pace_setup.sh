#!/usr/bin/env bash
# One-time (and after every lockfile change) setup on PACE ICE.
# Run from the repo root, inside an interactive GPU session (not the login node):
#   bash scripts/pace_setup.sh
set -euo pipefail

# keep big caches out of the small home quota
SCRATCH_DIR="${SCRATCH_DIR:-$HOME/scratch}"
export UV_CACHE_DIR="$SCRATCH_DIR/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$SCRATCH_DIR/.uv-python"
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "== installing uv to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

echo "== gpu / driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "no nvidia-smi: not on a gpu node?"
echo "(locked torch uses CUDA 13: needs driver >= 580)"

echo "== sync env exactly from uv.lock"
uv sync --frozen

echo "== smoke test"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
uv run python -m scripts.smoke_test
