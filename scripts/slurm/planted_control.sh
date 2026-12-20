#!/bin/bash
# Planted-feature test at one site (DECISIONS.md, Nov 26): plant known directions in the
# activations on the fly, train one SAE (Freeze 1a recipe), score recovery on discovery.
# Usage (from the repo root): sbatch scripts/slurm/planted_control.sh configs/planted/L2_seed0.yaml
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_planted
#SBATCH --partition=gpu_rtx6000    # same card type as the Freeze 1a SAEs
#SBATCH --gpus=rtx_pro_6000_blackwell:1
#SBATCH --time=1:30:00             # training ~2 min; analysis on the CPUs dominates (budget 2 GPU-h)
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/slurm-%x-%j.out
# No email by default (Slurm's default); add #SBATCH --mail-type=FAIL for long unattended jobs.

set -euo pipefail
SECONDS=0
export PYTHONUNBUFFERED=1          # stream Python output to the log as the job runs

# ── Provenance ────────────────────────────────────────
BASEDIR=$(git rev-parse --show-toplevel)
cd "$BASEDIR"

echo "=== PROVENANCE ==="
echo "Job ID:      $SLURM_JOB_ID"
echo "Script:      $0"
echo "Git hash:    $(git rev-parse HEAD)"
echo "Git dirty:   $(git status --porcelain --untracked-files=all -- . ':!logs' ':!results' ':!runs' | head -5)"
echo "Date:        $(date -Iseconds)"
echo "Node:        $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# Environment: the project's uv venv (in $HOME; see docs/SETUP.md). Fail early if it
# does not match uv.lock, e.g. after a git pull without re-running uv sync.
module load uv/0.13.5
echo "uv:          $(uv --version)"
uv sync --locked --extra cu130 --check --quiet \
    || { echo "ERROR: .venv out of date; run: uv sync --locked --extra cu130"; exit 1; }
source "$BASEDIR/.venv/bin/activate"
echo "Python:      $(python --version 2>&1)"
python -c "import torch; print('torch:      ', torch.__version__, 'cuda', torch.version.cuda, \
'| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

# Data locations: sourced explicitly (~/.bashrc may return early in batch jobs).
JETSAE_ENV="$HOME/.config/jetsae/env.sh"
[ -f "$JETSAE_ENV" ] || { echo "ERROR: $JETSAE_ENV missing; see docs/SETUP.md"; exit 1; }
source "$JETSAE_ENV"
echo "JETSAE_DATA: $JETSAE_DATA"
echo "JETSAE_SCRATCH: $JETSAE_SCRATCH"
echo "=== END PROVENANCE ==="
# ──────────────────────────────────────────────────────

# ── Main ──────────────────────────────────────────────
CONFIG=${1:?usage: sbatch scripts/slurm/planted_control.sh <config.yaml>}
echo "Config:      $CONFIG"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python scripts/planted_control.py --config "$CONFIG" --run-id "job${SLURM_JOB_ID}"

echo "Elapsed: $((SECONDS / 60)) min"
