#!/bin/bash
# Latent-group structure, coverage curves, rotation check and pattern directions at one site
# (DECISIONS.md, Nov 27 "after the follow-ups", items 1-4; CPU job, discovery only):
# scripts/coverage.py and scripts/latent_structure.py on the trained model, then
# scripts/latent_structure.py on the random-weight ParT (baseline).
# Usage (from the repo root): sbatch scripts/slurm/latent_structure.sh L3
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_structure
#SBATCH --partition=day            # CPU only
#SBATCH --time=10:00:00            # estimate 1-2 h (extras job at L2: 72 min)
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G                  # 11 feature sets (4 at 1.2 GB) + caches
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
SITE=${1:?usage: sbatch scripts/slurm/latent_structure.sh <site>}
echo "Site:        $SITE"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
RUN="job${SLURM_JOB_ID}"
X=configs/atlas/extras.yaml
python scripts/coverage.py --config "configs/atlas/full_${SITE}.yaml" --extras "$X" --run-id "$RUN"
python scripts/latent_structure.py --config "configs/atlas/full_${SITE}.yaml" --extras "$X" --run-id "$RUN"
python scripts/latent_structure.py --config "configs/atlas/random_${SITE}.yaml" --extras "$X" --run-id "$RUN" --no-random-dicts

echo "Elapsed: $((SECONDS / 60)) min"
