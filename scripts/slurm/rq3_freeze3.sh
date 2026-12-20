#!/bin/bash
# Freeze 3 runner (scripts/rq3_freeze3.py; docs/PREREG.md "Freeze 3"). Before the tag: the discovery
# check (--split discovery --n-per-class 20000). After the tag: the frozen run on causal_a (no
# arguments: every arm, all jets). The split guard refuses causal_a before freeze-3.
# Usage (from the repo root): sbatch scripts/slurm/rq3_freeze3.sh [--split discovery --n-per-class 20000] [--arms ...]
#   (all arguments are passed to scripts/rq3_freeze3.py)
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_rq3f3
#SBATCH --partition=gpu            # gpu_devel for quick tests (one job, 6 h, no arrays)
#SBATCH --gpus=rtx_5000_ada:1      # always name the card (CLAUDE.md, Compute)
#SBATCH --time=6:00:00             # estimate on 40k jets: scan L3+L4 ~50 min, directions+ridge ~35 min,
                                   # spans ~10 min; causal_a (49.6k jets) about 1.25x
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
python scripts/rq3_freeze3.py --config configs/rq3/freeze3.yaml --run-id "job${SLURM_JOB_ID}" "$@"

echo "Elapsed: $((SECONDS / 60)) min"
