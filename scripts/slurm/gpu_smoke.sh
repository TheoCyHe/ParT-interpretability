#!/bin/bash
# GPU smoke test (milestone A): CUDA visible, device name, a small matmul checked
# against CPU. Needs the uv environment (scripts/slurm/env_setup.sh) first.
# Commit and push before submitting, and submit from the repo root (logs/ is relative).
#SBATCH --job-name=jetsae_gpu_smoke
#SBATCH --partition=gpu_devel      # quick test (one job, 6 h, no arrays)
#SBATCH --gpus=rtx_5000_ada:1      # always name the card (partitions are mixed)
#SBATCH --time=0:10:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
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
python - <<'EOF'
import time

import torch

assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
print("device:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
g = torch.Generator().manual_seed(0)
a = torch.randn(1024, 1024, generator=g)
b = torch.randn(1024, 1024, generator=g)
ref = a @ b  # CPU float32 reference
for dtype, tol in ((torch.float32, 1e-3), (torch.float16, 1e-2)):
    x, y = a.to(dev, dtype), b.to(dev, dtype)
    c = x @ y  # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        c = x @ y
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 10 * 1e3
    err = ((c.float().cpu() - ref).abs().max() / ref.abs().max()).item()
    print(f"matmul {dtype} 1024x1024: {ms:.3f} ms, max rel. error vs CPU {err:.1e}")
    assert err < tol, f"{dtype} matmul differs from CPU beyond {tol}"
print("GPU smoke test OK")
EOF

echo "Elapsed: $((SECONDS / 60)) min"
