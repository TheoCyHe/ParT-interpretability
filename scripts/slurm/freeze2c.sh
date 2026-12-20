#!/bin/bash
# Freeze 2c claims (docs/PREREG.md, "Freeze 2c"): scripts/freeze2c_claims.py with
# configs/validation/freeze2c.yaml. CPU only. Each part runs in its own Python process (each
# declares its own analysis; jetsae.guard refuses validation before the freeze-2c tag), then
# `combine` writes claims.csv. Outputs: results/validation/part_seed0/<split>/job<SLURM_JOB_ID>/freeze2c/.
#
# Usage (repo root):
#   sbatch scripts/slurm/freeze2c.sh <split> [part ...] [-- --combine-with <dir> ...]
#     parts: c1 b3s c3 b3 (default: all four, then combine)
#     `inputs` (discovery only, once before the tag) runs inputs_c3 and inputs_b3: the frozen
#     fits go to $JETSAE_DATA/freeze2c/job<ID>/, their report to .../job<ID>/freeze2c_inputs/;
#     no combine.
# Environment: the physics extra (energyflow, for B3's EFPs) lives in its own venv,
# .venv-physics, built by `sbatch scripts/slurm/env_setup.sh physics`, so the main .venv (and
# every other job script's check) is unchanged.
# Measured on discovery: see docs/PREREG.md, "Freeze 2c", Cost.
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_freeze2c
#SBATCH --partition=day            # CPU only: no forward passes
#SBATCH --time=3:00:00             # estimate: inputs ~30 min; the four claim parts ~30 min
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G                  # B3-SAE: 4 dictionaries x 3 summaries of 1,024 latents, all jets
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
echo "CPUs:        $SLURM_CPUS_PER_TASK"

# Environment: the project's uv venv with the physics extra (in $HOME; see docs/SETUP.md).
# Fail early if it does not match uv.lock.
module load uv/0.13.5
echo "uv:          $(uv --version)"
export UV_PROJECT_ENVIRONMENT="$BASEDIR/.venv-physics"
uv sync --locked --extra cu130 --extra physics --check --quiet \
    || { echo "ERROR: .venv-physics out of date; run: sbatch scripts/slurm/env_setup.sh physics"; exit 1; }
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
echo "Python:      $(python --version 2>&1)"
python -c "import importlib.metadata as m; print('versions:   ', {p: m.version(p) for p in \
('scikit-learn', 'numpy', 'joblib', 'energyflow', 'torch')})"

# Data locations: sourced explicitly (~/.bashrc may return early in batch jobs).
JETSAE_ENV="$HOME/.config/jetsae/env.sh"
[ -f "$JETSAE_ENV" ] || { echo "ERROR: $JETSAE_ENV missing; see docs/SETUP.md"; exit 1; }
source "$JETSAE_ENV"
echo "JETSAE_DATA: $JETSAE_DATA"
echo "JETSAE_SCRATCH: $JETSAE_SCRATCH"
echo "=== END PROVENANCE ==="
# ──────────────────────────────────────────────────────

# ── Main ──────────────────────────────────────────────
SPLIT=${1:?usage: sbatch scripts/slurm/freeze2c.sh <split> [part ...] [-- --combine-with DIR ...]}
shift
PARTS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do PARTS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
COMBINE_ARGS=("$@")
[ ${#PARTS[@]} -eq 0 ] && PARTS=(c1 b3s c3 b3)
INPUTS=0
if [ "${PARTS[*]}" = "inputs" ]; then PARTS=(inputs_c3 inputs_b3); INPUTS=1; fi
CLAIMS=configs/validation/freeze2c.yaml
echo "Split:       $SPLIT"
echo "Parts:       ${PARTS[*]}"
echo "Claim file:  $CLAIMS (sha256 $(sha256sum "$CLAIMS" | cut -c1-16)...)"
for part in "${PARTS[@]}"; do
    echo "--- part $part ($(date -Iseconds))"
    python scripts/freeze2c_claims.py --claims "$CLAIMS" --split "$SPLIT" --part "$part" \
        --run-id "job${SLURM_JOB_ID}"
done
if [ "$INPUTS" = 0 ]; then
    echo "--- combine ($(date -Iseconds))"
    python scripts/freeze2c_claims.py --claims "$CLAIMS" --split "$SPLIT" --part combine \
        --run-id "job${SLURM_JOB_ID}" "${COMBINE_ARGS[@]}"
fi

echo "Elapsed: $((SECONDS / 60)) min"
