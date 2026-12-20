#!/bin/bash
# Random-weight ParT control for RQ1 at one site (DECISIONS.md, Nov 26 "framing and Freeze 2/3
# direction", item C3), CPU part: rule D1 and part B (scripts/atlas_jets.py --parts D1,B), then
# rule D1's false-candidate rate (scripts/atlas_d1_null.py), as for the trained model.
# Needs scripts/slurm/random_part_discovery.sh to have finished.
# Usage (from the repo root): sbatch scripts/slurm/atlas_random_site.sh configs/atlas/random_L2.yaml
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_atlas_random
#SBATCH --partition=day            # CPU only
#SBATCH --time=6:00:00             # trained model: parts A-C 34-88 min per site, D1 null 3-8 min
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G                  # trained model's L2 full run peak 22 GB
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
CONFIG=${1:?usage: sbatch scripts/slurm/atlas_random_site.sh <config.yaml>}
echo "Config:      $CONFIG"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
RUN="job${SLURM_JOB_ID}"
python scripts/atlas_jets.py --config "$CONFIG" --run-id "$RUN" --parts D1,B
python scripts/atlas_d1_null.py --config "$CONFIG" --run-id "$RUN" \
    --site-run "results/atlas/part_random_s0/$RUN"

echo "Elapsed: $((SECONDS / 60)) min"
