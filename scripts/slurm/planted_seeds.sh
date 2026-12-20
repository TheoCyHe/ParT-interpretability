#!/bin/bash
# Known-answer check for the subspace methods (DECISIONS.md, Nov 26 "framing and Freeze 2/3
# direction", item C1c): planted SAE seeds 1 and 2 on the harder planted test (same planted
# data and hold-out as seed 0, job 34824821), then scripts/planted_groups.py on all three.
# Usage (from the repo root): sbatch scripts/slurm/planted_seeds.sh
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_planted_seeds
#SBATCH --partition=gpu_rtx6000    # same card as the planted seed-0 SAE (job 34824821)
#SBATCH --gpus=rtx_pro_6000_blackwell:1
#SBATCH --time=3:00:00             # planted test ~4 GPU-min each; groups ~30 min (CPU-bound)
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=10G
#SBATCH --output=logs/slurm-%x-%j.out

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
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
RUN="job${SLURM_JOB_ID}"
CFG=configs/planted/L2_seed0_pcspan.yaml
python scripts/planted_control.py --config "$CFG" --sae-seed 1 --run-id "${RUN}_s1"
python scripts/planted_control.py --config "$CFG" --sae-seed 2 --run-id "${RUN}_s2"
python scripts/planted_groups.py --config "$CFG" --extras configs/atlas/extras.yaml --run-id "$RUN"

echo "Elapsed: $((SECONDS / 60)) min"
