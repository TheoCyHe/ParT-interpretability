#!/bin/bash
# Milestone A data step (CPU): download TopLandscape into $JETSAE_DATA/raw, check its md5,
# extract (archive kept), and write the file report to results/data_report/.
# Making raw read-only (chmod -R a-w) is done by hand afterwards, once the report is checked.
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_get_data
#SBATCH --partition=devel
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G           # report reads one per-particle column of 1.2M jets
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
SECONDS=0
export PYTHONUNBUFFERED=1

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
module load uv/0.13.5
echo "uv:          $(uv --version)"
uv sync --locked --extra cu130 --check --quiet \
    || { echo "ERROR: .venv out of date; run: sbatch scripts/slurm/env_setup.sh"; exit 1; }
source "$BASEDIR/.venv/bin/activate"
echo "Python:      $(python --version 2>&1)"
JETSAE_ENV="$HOME/.config/jetsae/env.sh"
[ -f "$JETSAE_ENV" ] || { echo "ERROR: $JETSAE_ENV missing; see docs/SETUP.md"; exit 1; }
source "$JETSAE_ENV"
echo "JETSAE_DATA: $JETSAE_DATA"
echo "JETSAE_SCRATCH: $JETSAE_SCRATCH"
echo "=== END PROVENANCE ==="
# ──────────────────────────────────────────────────────

# ── Main ──────────────────────────────────────────────
python scripts/get_data.py --config configs/data/toplandscape.yaml
echo "--- raw dir"
ls -la "$JETSAE_DATA/raw" "$JETSAE_DATA/raw/TopLandscape"
du -sh "$JETSAE_DATA/raw"

echo "--- report"
set +e
python scripts/inspect_raw.py --config configs/splits.yaml \
    --data-config configs/data/toplandscape.yaml --out-dir results/data_report
rc=$?
set -e
[ $rc -eq 2 ] && echo "REPORT FLAGS RAISED (see Flags section): stop and ask before going on"
[ $rc -ne 0 ] && [ $rc -ne 2 ] && exit $rc

echo "Elapsed: $((SECONDS / 60)) min"
