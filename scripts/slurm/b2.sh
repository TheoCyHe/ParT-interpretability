#!/bin/bash
# B2: output-sensitive directions at L4 (scripts/b2_active_subspace.py; configs/bottomup/b2.yaml).
# Discovery only (half A selects, half B evaluates; src/jetsae/bottomup.py). Usage (repo root):
#   sbatch scripts/slurm/b2.sh [--steps ...]   (arguments are passed to the script)
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_b2
#SBATCH --partition=gpu            # gpu_devel for quick tests (one job, 6 h, no arrays)
#SBATCH --gpus=rtx_5000_ada:1      # always name the card (CLAUDE.md, Compute)
#SBATCH --time=3:00:00             # estimate ~1.5 h: half-A gradients + bootstrap ~10 min, erasures on
                                   # half B (59k jets, <=20 targets x 1,001 runs) ~70 min, random ParT ~10 min
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G          # all jets of the split loaded once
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
echo "Arguments:   $*"
python scripts/b2_active_subspace.py --config configs/bottomup/b2.yaml --run-id "job${SLURM_JOB_ID}" "$@"

echo "Elapsed: $((SECONDS / 60)) min"
