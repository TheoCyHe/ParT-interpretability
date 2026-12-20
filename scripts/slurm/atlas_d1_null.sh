#!/bin/bash
# False-candidate rate of rule D1 at one site (DECISIONS.md, Nov 27; CPU job, discovery only):
# stand-in reliable latents from random dictionaries put through D1, 1,000 draws each.
# Usage (from the repo root): sbatch scripts/slurm/atlas_d1_null.sh configs/atlas/full_L2.yaml results/atlas/part_seed0/job34790846
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_d1null
#SBATCH --partition=day            # CPU only
#SBATCH --time=3:00:00             # dev (8k jets, laptop): 30 s; full site: rough estimate 15-30 min
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G                  # L2 full run peak 22 GB (sacct MaxRSS, job 34790846)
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
CONFIG=${1:?usage: sbatch scripts/slurm/atlas_d1_null.sh <config.yaml> <site run dir>}
SITE_RUN=${2:?usage: sbatch scripts/slurm/atlas_d1_null.sh <config.yaml> <site run dir>}
echo "Config:      $CONFIG"
echo "Site run:    $SITE_RUN"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python scripts/atlas_d1_null.py --config "$CONFIG" --site-run "$SITE_RUN" --run-id "job${SLURM_JOB_ID}"

echo "Elapsed: $((SECONDS / 60)) min"
