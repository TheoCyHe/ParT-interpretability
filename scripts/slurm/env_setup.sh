#!/bin/bash
# Build the project's uv environment on Bouchet (CPU job; the login node kills a 3 GB
# wheel install). Re-run after a git pull that changes uv.lock. Also reports whether
# compute nodes can reach the internet (needed for the data download job).
#
# Usage: sbatch scripts/slurm/env_setup.sh            # .venv, extra cu130 (every job script)
#        sbatch scripts/slurm/env_setup.sh physics    # .venv-physics, extras cu130 + physics
#   The physics variant (energyflow, fastjet; Freeze 2c's B3 part, scripts/slurm/freeze2c.sh)
#   is a separate venv because `uv sync --check` treats extra packages as out of date: adding
#   them to .venv would make every other job script's environment check fail.
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_env_setup
#SBATCH --partition=devel
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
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
# Data locations: sourced explicitly (~/.bashrc may return early in batch jobs).
JETSAE_ENV="$HOME/.config/jetsae/env.sh"
[ -f "$JETSAE_ENV" ] || { echo "ERROR: $JETSAE_ENV missing; see docs/SETUP.md"; exit 1; }
source "$JETSAE_ENV"
echo "JETSAE_DATA: $JETSAE_DATA"
echo "JETSAE_SCRATCH: $JETSAE_SCRATCH"
echo "=== END PROVENANCE ==="
# ──────────────────────────────────────────────────────

# ── Main ──────────────────────────────────────────────
echo "--- internet from compute node (HEAD requests only)"
for url in https://pypi.org/simple/ https://download.pytorch.org/whl/cu130/ \
           https://hqu.web.cern.ch/datasets/TopLandscape/TopLandscape.tar; do
    code=$(curl -sS -o /dev/null -w '%{http_code}' -I --max-time 20 "$url" || echo "none")
    echo "$code  $url"
done

EXTRAS=(--extra cu130)
VENV=.venv
if [ "${1:-}" = physics ]; then
    EXTRAS=(--extra cu130 --extra physics)
    VENV=.venv-physics
    export UV_PROJECT_ENVIRONMENT="$BASEDIR/$VENV"
fi
echo "--- uv sync: $VENV (${EXTRAS[*]})"
uv sync --locked "${EXTRAS[@]}"
uv sync --locked "${EXTRAS[@]}" --check --quiet && echo "env matches uv.lock"
if [ "$VENV" != .venv ]; then   # the main venv is untouched and still matches uv.lock
    (unset UV_PROJECT_ENVIRONMENT; uv sync --locked --extra cu130 --check --quiet \
        && echo ".venv (extra cu130) still matches uv.lock")
fi
"$VENV/bin/python" -c "import sys, torch; print('python', sys.version.split()[0], '| torch', \
torch.__version__, '| cuda', torch.version.cuda, '| arches', torch.cuda.get_arch_list())"

echo "--- size"
du -sh "$VENV" "$HOME/.cache/uv"
echo "files: $VENV $(find "$VENV" | wc -l), uv cache $(find "$HOME/.cache/uv" | wc -l)"
getquota 2>&1 | grep -i 'home' || true   # site-specific quota command; harmless if absent

echo "Elapsed: $((SECONDS / 60)) min"
