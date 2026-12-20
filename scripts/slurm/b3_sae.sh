#!/bin/bash
# B3-SAE: scripts/b3_sae.py with configs/bottomup/b3_sae.yaml (CPU job; discovery only: half A
# chooses and fits, half B scores). Plan approved by Theo, Dec 9, 2026.
# Usage (repo root): sbatch scripts/slurm/b3_sae.sh [extra args, e.g. --sites L4]
# Needs $JETSAE_DATA/bottomup/B1/surrogate_scores.parquet (SHA-256 checked by the script).
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_b3sae
#SBATCH --partition=day            # CPU only: probes and random dictionaries, no forward passes
#SBATCH --time=2:00:00             # estimate ~15-30 min (L3 + L4; L4 atlas: 8 s per random dictionary, ~30 s per probe fit)
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G                  # 4 dictionaries x 3 summaries of 1,024 latents for all discovery jets (~5 GB) + copies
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
echo "Arguments:   $*"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python scripts/b3_sae.py --config configs/bottomup/b3_sae.yaml --run-id "job${SLURM_JOB_ID}" "$@"

echo "Elapsed: $((SECONDS / 60)) min"
