#!/bin/bash
# Cache activations at all sites for the SAE/analysis splits, verify them, and run the
# broken-cache self-test. Usage (from the repo root):
#   sbatch scripts/slurm/cache_acts.sh configs/acts/seed0.yaml
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_cache_acts
#SBATCH --partition=gpu            # gpu_devel for quick tests (one job, 6 h, no arrays)
#SBATCH --gpus=rtx_5000_ada:1      # always name the card (partitions are mixed); Blackwell:
                                   # --partition=gpu_rtx6000 --gpus=rtx_pro_6000_blackwell:1,
                                   # chosen per batch. No H200/B200 (CLAUDE.md, Compute)
#SBATCH --time=3:00:00             # estimate: ~600k jets fp32 forward + writes, <1 h
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G          # sae_train arrays (~2 GB) plus awkward intermediates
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
CONFIG=${1:?usage: sbatch scripts/slurm/cache_acts.sh <config.yaml>}
echo "Config:      $CONFIG"
python scripts/cache_acts.py --config "$CONFIG"
python scripts/verify_cache.py --config "$CONFIG"
python scripts/verify_cache.py --config "$CONFIG" --self-test

echo "Elapsed: $((SECONDS / 60)) min"
