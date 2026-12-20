#!/bin/bash
# Evaluate a claim list on one split (DECISIONS.md, Nov 27, item 3; CPU job). The split guard
# refuses validation before the freeze-2 tag and causal before freeze-3.
# Usage (from the repo root): sbatch scripts/slurm/validate_claims.sh configs/validation/dummy_discovery.yaml discovery [ID,ID]
#   optional third argument: only these claim ids (scripts/validate_claims.py --only)
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_validate
#SBATCH --partition=day            # CPU only
#SBATCH --time=10:00:00            # laptop, 6 L2 claims on discovery: ~10 min; Freeze 2 multi-site
                                   # claims (span reproducibility): estimate 1-3 h
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G                  # L2 full run peak 22 GB (job 34790846); +2 SAE seeds per site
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
CLAIMS=${1:?usage: sbatch scripts/slurm/validate_claims.sh <claims.yaml> <split>}
SPLIT=${2:?usage: sbatch scripts/slurm/validate_claims.sh <claims.yaml> <split>}
echo "Claims:      $CLAIMS"
ONLY=${3:-}
echo "Split:       $SPLIT"
echo "Only:        ${ONLY:-all claims}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python scripts/validate_claims.py --claims "$CLAIMS" --split "$SPLIT" --run-id "job${SLURM_JOB_ID}" ${ONLY:+--only "$ONLY"}

echo "Elapsed: $((SECONDS / 60)) min"
