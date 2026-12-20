"""B4 rotated controls for candidates B4-3, B4-8 and B4-9 (Theo, Dec 3, 2026; discovery only).

A control applies the target switch-off's own per-particle edit Δ_p = −Σ_i f_i d_i / s, turned by
one random rotation shared by all particles, so every particle's (and jet's) change keeps exactly
its size but points elsewhere.
- primary ("cov"): Δ' = Σ^{1/2} R Σ^{-1/2} Δ, rescaled per particle to |Δ| (Σ = the target class's
  particle covariance on half A; covariance-shaped like Freeze 3's ``whitened_random_eraser``);
- secondary ("haar"): Δ' = R Δ (plain uniform rotation).
Targets: L4 QCD #377+#982, top 5, top 20 (all half-B jets; 1,000 cov + 200 haar each); the L4 #982
family at t = 0.3 (the sweep's 20,000 half-B jets; 1,000 + 200); the L3 τ₃₂ families #159, #136,
#285 at t = 0.3 (same 20,000 jets; 200 + 50 each).

Usage: python scripts/b4_rotated.py --config configs/bottomup/b4.yaml --attr <b4_attr run>
           [--run-id ID] [--n-jets N --max-controls N]   (smoke)
"""

from __future__ import annotations

from jetsae.guard import declare_analysis

declare_analysis("B4")

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from jetsae.analysis_data import sae_run_dir  # noqa: E402
from jetsae.bottomup import decoder_family, load_half  # noqa: E402
from jetsae.forward import load_part, run_forward, set_fp32_precision  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.rq3 import haar_basis  # noqa: E402
from jetsae.rq3_freeze3 import Harness  # noqa: E402
from jetsae.rq3_inputs import load_patterns  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402
from jetsae.train import Tensors  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def switch_off_delta(sae, lat: torch.Tensor):
    def d(X):
        return -(sae.encode(X)[:, lat] @ sae.W_dec[:, lat].T) / sae.scale
    return d


def rotated(d, A: torch.Tensor | None):
    """Per-particle Δ turned by A (Δ' = Δ Aᵀ), rescaled to |Δ| per particle; A None = no turn."""
    def f(X):
        D = d(X)
        if A is None:
            return D
        Dr = D @ A.T
        n0, n1 = D.norm(dim=1, keepdim=True), Dr.norm(dim=1, keepdim=True)
        return torch.where(n1 > 0, Dr * (n0 / n1.clamp_min(1e-30)), torch.zeros_like(Dr))
    return f


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--attr", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None)
    ap.add_argument("--max-controls", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "b4_rotated" / run_id
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32 = set_fp32_precision()
    cap = (lambda n: min(n, args.max_controls)) if args.max_controls else (lambda n: n)
    t0 = time.time()
    model, part_info = load_part(cfg["part_run"], device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    saes = {s: load_sae(sae_run_dir(s) / "sae.pt", device=device)[0].eval() for s in ("L3", "L4")}
    mu = {s: load_patterns(s, config=cfg["inputs"])["pooled__mean"] for s in ("L3", "L4")}
    write_run_info(out, args.config, label="B4 rotated controls (discovery half B)",
                   split="discovery", part=part_info, device=str(device), attr_run=args.attr,
                   smoke_n_jets=args.n_jets, forward=fp32,
                   gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")

    # half-A particle covariance per site and class (for the covariance-shaped rotations)
    A = load_half("A", cfg["props"], n_jets=args.n_jets)
    dA = Tensors.from_arrays(A.jets, device)
    mom = {(s, c): [torch.zeros(128, dtype=torch.float64, device=device),
                    torch.zeros(128, 128, dtype=torch.float64, device=device), 0]
           for s in ("L3", "L4") for c in (0, 1)}
    for b in run_forward(model, dA, cfg["batch_size"], capture=("L3", "L4")):
        lab = dA.label[b.idx]
        cls = lab[torch.repeat_interleave(torch.arange(len(b.idx), device=device),
                                          b.mask.sum(1))]
        for s in ("L3", "L4"):
            X = b.acts[s][b.mask].double()
            for c in (0, 1):
                Xc = X[cls == c]
                m = mom[(s, c)]
                m[0] += Xc.sum(0)
                m[1] += Xc.T @ Xc
                m[2] += Xc.shape[0]
    del dA
    shape = {}
    for (s, c), (s1, s2, n) in mom.items():
        Sig = (s2 / n - torch.outer(s1 / n, s1 / n)).cpu().numpy()
        lam, V = np.linalg.eigh(Sig)
        lam = np.clip(lam, 1e-8 * lam.max(), None)
        shape[(s, c)] = ((V * np.sqrt(lam)) @ V.T, (V / np.sqrt(lam)) @ V.T)
    log("half-A covariances done")
    rng = np.random.default_rng([seed, 501])
    runs: list[dict] = []

    def run_set(h, site, cls, name, lat, n_cov, n_haar):
        sae = saes[site]
        lat_t = torch.as_tensor(lat, device=device)
        d = switch_off_delta(sae, lat_t)
        R12, Rm12 = shape[(site, cls)]
        specs = [("target", None)]
        specs += [("cov", "cov")] * cap(n_cov) + [("haar", "haar")] * cap(n_haar)
        for role, kind in specs:
            if kind is None:
                Amat = None
            else:
                R = haar_basis(128, 128, rng)
                Amat = R if kind == "haar" else R12 @ R @ Rm12
                Amat = torch.as_tensor(Amat, dtype=torch.float32, device=device)
            f = rotated(d, Amat)
            if site == "L4":
                lg, size, _ = h.run_l4(lambda X, c_, j_, n_, f=f: f(X))
            else:
                def interv(act, mask, f=f):
                    o = act.clone()
                    o[mask] = act[mask] + f(act[mask].float()).to(act.dtype)
                    return o
                lg = h.run_full("L3", interv)
                size = h.size_l3(lambda X, c_, j_, n_, f=f: f(X))
            runs.append({"id": name, "site": site, "role": role, "n_latents": len(lat),
                         **h.outcomes(lg, size)})
        log(f"  {name}: {len(lat)} latents, {cap(n_cov)} cov + {cap(n_haar)} haar rotations")
        pd.DataFrame(runs).to_csv(out / "runs.csv.gz", index=False, float_format="%.6g")

    tops = pd.read_csv(Path(args.attr) / "top_latents.csv").query(
        "model == 'part_seed0' and ranking == 'mean_abs_attr' and key == 'L4' and "
        "`class` == 'qcd'").sort_values("rank").latent.astype(int).tolist()
    B = load_half("B", cfg["props"], n_jets=args.n_jets)
    h = Harness(cfg, model, Tensors.from_arrays(B.jets, device), B.obs, {}, {"L4": mu["L4"]},
                {"L4": saes["L4"]}, device, np.random.default_rng([seed, 0]))
    log(f"B4-3 targets on {h.n:,} half-B jets")
    for name, n in (("pair", 2), ("top5", 5), ("top20", 20)):
        run_set(h, "L4", 0, name, tops[:n], 1000, 200)
    del h
    B = load_half("B", cfg["props"], n_per_class=None if args.n_jets else 10000,
                  n_jets=args.n_jets)
    h = Harness(cfg, model, Tensors.from_arrays(B.jets, device), B.obs, {}, mu, saes, device,
                np.random.default_rng([seed, 0]), cache_l3=True)
    log(f"families on {h.n:,} half-B jets (jet hash {B.info['jet_ids_sha256'][:12]})")
    for site, j, cls, n_cov, n_haar in (("L4", 982, 0, 1000, 200), ("L3", 159, 1, 200, 50),
                                         ("L3", 136, 1, 200, 50), ("L3", 285, 1, 200, 50)):
        W = saes[site].W_dec.detach().cpu().numpy().astype(np.float64)
        alive = (h.rate[site]["top"] > 0) | (h.rate[site]["qcd"] > 0)
        run_set(h, site, cls, f"{site}-{j}-family0.3", decoder_family(W, j, 0.3, alive),
                n_cov, n_haar)
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
