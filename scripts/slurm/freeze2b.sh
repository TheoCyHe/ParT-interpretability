#!/bin/bash
# Freeze 2b claims (docs/PREREG.md, "Freeze 2b"): scripts/freeze2b_claims.py with
# configs/validation/freeze2b.yaml. Each part runs in its own Python process (each declares its
# own analysis; jetsae.guard refuses validation before the freeze-2b tag), then `combine` writes
# claims.csv. All outputs: results/validation/part_seed0/<split>/job<SLURM_JOB_ID>/freeze2b/.
#
# Usage (repo root):
#   sbatch scripts/slurm/freeze2b.sh <split> [part ...] [-- --combine-with <dir> ...]
#     parts: inputs | b1 b2 b4 b4sub (default: b1 b2 b4 b4sub). `inputs` (discovery only) writes
#     the frozen inputs to .../job<ID>/freeze2b_inputs/ instead and skips `combine`.
#   To split the work over two jobs, run e.g. `b1 b2 b4` in one and `b4sub` in a second with
#   `-- --combine-with results/validation/part_seed0/<split>/job<first ID>/freeze2b`.
# Measured on discovery half B (RTX 5000 Ada): see docs/PREREG.md, "Freeze 2b", Cost.
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_freeze2b
#SBATCH --partition=gpu            # gpu_devel (6 h) for a part-split run
#SBATCH --gpus=rtx_5000_ada:1      # always name the card (CLAUDE.md, Compute)
#SBATCH --time=8:00:00             # measured: discovery 3 h 9 min (job 36056779); validation ~4.2 h
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G          # all tested jets and their L4 activations held at once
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
echo "Git tags:    $(git tag --points-at HEAD | tr '\n' ' ')"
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
SPLIT=${1:?usage: sbatch scripts/slurm/freeze2b.sh <split> [part ...] [-- --combine-with DIR ...]}
shift
PARTS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do PARTS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
COMBINE_ARGS=("$@")
[ ${#PARTS[@]} -eq 0 ] && PARTS=(b1 b2 b4 b4sub)
CLAIMS=configs/validation/freeze2b.yaml
echo "Split:       $SPLIT"
echo "Parts:       ${PARTS[*]}"
echo "Claim file:  $CLAIMS (sha256 $(sha256sum "$CLAIMS" | cut -c1-16)...)"
for part in "${PARTS[@]}"; do
    echo "--- part $part ($(date -Iseconds))"
    python scripts/freeze2b_claims.py --claims "$CLAIMS" --split "$SPLIT" --part "$part" \
        --run-id "job${SLURM_JOB_ID}"
done
if [ "${PARTS[*]}" != "inputs" ]; then
    echo "--- combine ($(date -Iseconds))"
    python scripts/freeze2b_claims.py --claims "$CLAIMS" --split "$SPLIT" --part combine \
        --run-id "job${SLURM_JOB_ID}" "${COMBINE_ARGS[@]}"
fi

echo "Elapsed: $((SECONDS / 60)) min"
