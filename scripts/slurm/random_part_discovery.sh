#!/bin/bash
# Random-weight ParT control for RQ1 (DECISIONS.md, Nov 26 "framing and Freeze 2/3 direction",
# item C3), GPU part, label-free: (1) cache its discovery activations, (2) train SAE seeds 1, 2
# at every site and apply the single-latent rule, (3) encode discovery codes (not frozen, not
# shared). Then run scripts/slurm/atlas_random_site.sh per site (CPU).
# Usage (from the repo root): sbatch scripts/slurm/random_part_discovery.sh
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_random_disc
#SBATCH --partition=gpu_rtx6000    # same card as the control's seed-0 SAEs (job 34689064)
#SBATCH --gpus=rtx_pro_6000_blackwell:1
#SBATCH --time=3:00:00             # estimate: cache ~10 min, 10 SAEs x ~2 min, export ~5 min
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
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
RUN="job${SLURM_JOB_ID}"
python scripts/cache_acts.py --config configs/acts/random_s0_discovery.yaml
python scripts/verify_cache.py --config configs/acts/random_s0_discovery.yaml
python scripts/random_part_seeds.py --config configs/control/random_part_seeds.yaml --run-id "$RUN"
python scripts/export_codes.py --config configs/export/random_s0.yaml \
    --qualifying-dir "results/sae/part_random_s0/seeds/$RUN"

echo "Elapsed: $((SECONDS / 60)) min"
