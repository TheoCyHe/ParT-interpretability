#!/bin/bash
# Freeze 2 secondary replications at one particle site on `validation` (docs/PREREG.md, "Freeze 2",
# secondary table; CPU job). The same scripts that produced the discovery values, run with the
# validation copies of the site configs (configs/atlas/validation/, which differ only in split):
#   1. atlas parts A-C, the positive control and the report (as scripts/slurm/atlas_site.sh;
#      part D, the class token, at L3 only, as on discovery): D2 verdicts, dense probes, subjets;
#   2. rule D1's chance rate for the trained model (scripts/atlas_d1_null.py);
#   3. coverage at k = 1-8 and floors (scripts/discovery_baselines.py --parts C2,C5);
#   4. coverage curves up to k = 16 (scripts/coverage.py);
#   5. the random-weight ParT: rule D1 and part B, and D1's chance rate (as
#      scripts/slurm/atlas_random_site.sh); needs scripts/slurm/random_part_validation.sh first.
# Needs the freeze-2 tag in the checked-out history (jetsae.guard).
# Usage (from the repo root): sbatch --array=0-4%3 scripts/slurm/validation_site.sh
#   (array index 0-4 = L0-L4)
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_val_site
#SBATCH --partition=day            # CPU only
#SBATCH --time=14:00:00            # discovery: atlas 34-88 min, extras 15-72, coverage 24-41,
                                   # random-ParT atlas 19-64 min per site
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G                  # discovery peaks: atlas 22 GB, coverage + structure < 80 GB
#SBATCH --output=logs/slurm-%x-%A_%a.out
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
SITES=(L0 L1 L2 L3 L4)
SITE=${SITES[${SLURM_ARRAY_TASK_ID:?run as an array: sbatch --array=0-4%3 ...}]}
CFG="configs/atlas/validation/full_${SITE}.yaml"
RCFG="configs/atlas/validation/random_${SITE}.yaml"
X=configs/atlas/extras.yaml
RUN="job${SLURM_JOB_ID}"
echo "Site:        $SITE (array job ${SLURM_ARRAY_JOB_ID}, task ${SLURM_ARRAY_TASK_ID})"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python scripts/atlas_jets.py --config "$CFG" --run-id "$RUN"
python scripts/atlas_tokens.py --config "$CFG" --run-id "$RUN"
python scripts/atlas_control.py --config "$CFG" --run-id "$RUN"
if [ "$SITE" = "L3" ]; then
    python scripts/cls_pca.py --config "$CFG" --run-id "$RUN"
fi
python scripts/atlas_report.py --run "results/atlas/part_seed0/$RUN"
python scripts/atlas_d1_null.py --config "$CFG" --run-id "$RUN" --site-run "results/atlas/part_seed0/$RUN"
python scripts/discovery_baselines.py --config "$CFG" --extras "$X" --run-id "$RUN" --parts C2,C5
python scripts/coverage.py --config "$CFG" --extras "$X" --run-id "$RUN"
python scripts/atlas_jets.py --config "$RCFG" --run-id "$RUN" --parts D1,B
python scripts/atlas_d1_null.py --config "$RCFG" --run-id "$RUN" --site-run "results/atlas/part_random_s0/$RUN"

echo "Elapsed: $((SECONDS / 60)) min"
