#!/bin/bash
# One array per arm; array task id = seed.
#   sbatch --array=0-9 scripts/slurm_array.sbatch configs/A_no_itv.yaml [key=value ...]
# R after C, seed by seed:
#   sbatch --array=0-9 --dependency=aftercorr:<C_jobid> scripts/slurm_array.sbatch configs/R_random.yaml
# CHECK against PACE ICE docs before the first real launch: partition / gpu type flags (e.g. -C or --gres=gpu:H100:1).
#SBATCH -J hilserl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# walltime: a 30k-step run takes ~23 min (arm A on an RTX Pro 6000); 1.5 h leaves slack for slower nodes
#SBATCH -t 1:30:00
#SBATCH -o logs/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export MUJOCO_GL=egl
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${SCRATCH_DIR:-$HOME/scratch}/.uv-cache"

CONFIG="$1"; shift
SEED="${SLURM_ARRAY_TASK_ID}"
echo "config=${CONFIG} seed=${SEED} node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
uv run --frozen python -m src.train --config "${CONFIG}" --seed "${SEED}" "$@"
