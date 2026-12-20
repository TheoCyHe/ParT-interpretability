"""Shared pieces for SAE runs after the sweep (controls, extra seeds).

``load_site`` reproduces the sweep's data handling exactly (scripts/train_saes.py): the same
held-out 5% of sae_train jets and the same geometric-median b_dec init, both drawn from the
config seed, so controls and extra SAE seeds differ from the picked SAEs only in what they
are meant to vary. ``train_eval`` trains one SAE, measures held-out FVU / dead / L0 and the
splice metrics, and saves weights + metrics.json (never overwriting an existing run).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from jetsae import paths
from jetsae.acts import open_cache, scale_factor
from jetsae.data import load_split
from jetsae.forward import load_part, predict_logits, set_fp32_precision
from jetsae.model import ParT
from jetsae.provenance import git_info, load_config
from jetsae.sae import SAEConfig, eval_sae, geometric_median, save_sae, train_sae
from jetsae.splice import splice_metrics
from jetsae.train import Tensors


@dataclass
class SiteData:
    site: str
    part_run: str
    X: torch.Tensor          # training rows (float16, on device)
    X_ho: torch.Tensor       # held-out rows
    scale: float
    b0: np.ndarray
    b0_sha: str
    gm_iters: int
    d: int
    kind: str                # "particle" or "class"


def holdout_rows(view, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean row masks (train, held-out); held-out = all rows of a random frac of jets."""
    rng = np.random.default_rng(seed)
    jets = rng.random(view.n_jets) < frac
    rows = np.repeat(jets, np.diff(view.offsets)) if view.is_particle else jets
    return ~rows, rows


def load_site(part_run: str, site: str, cfg: dict, device: torch.device) -> SiteData:
    """cfg: the sweep config (split, holdout_frac, seed, gm_sample)."""
    view = open_cache(paths.scratch_root() / "acts" / part_run, site, cfg["split"],
                      read_meta=False)
    scale = scale_factor(view.manifest)
    tr, ho = holdout_rows(view, cfg["holdout_frac"], cfg["seed"])
    acts = np.asarray(view.acts)
    X = torch.from_numpy(acts[tr]).to(device)
    X_ho = torch.from_numpy(acts[ho]).to(device)
    del acts
    rng = np.random.default_rng(cfg["seed"])
    sample = X[torch.from_numpy(rng.choice(len(X), min(cfg["gm_sample"], len(X)),
                                           replace=False)).to(device)]
    b0, gm_iters = geometric_median(sample.float().cpu().numpy() * scale)
    b0_sha = hashlib.sha256(b0.astype(np.float32).tobytes()).hexdigest()[:16]
    return SiteData(site, part_run, X, X_ho, scale, b0, b0_sha, gm_iters, view.acts.shape[1],
                    "particle" if view.is_particle else "class")


@dataclass
class Splicer:
    model: ParT
    ckpt: dict
    data: Tensors
    base: np.ndarray
    batch_size: int


def make_splicer(part_run: str, checkpoint: str, splice_cfg: dict,
                 device: torch.device) -> Splicer:
    set_fp32_precision()
    model, ckpt = load_part(part_run, checkpoint, device)
    splits = load_config("configs/splits.yaml")
    pv = load_split(splits[splice_cfg["split"]], n_jets=splice_cfg.get("n_jets"))
    data = Tensors.from_arrays(pv, device)
    return Splicer(model, ckpt, data, predict_logits(model, data, splice_cfg["batch_size"]),
                   splice_cfg["batch_size"])


def sae_config(sd: SiteData, tc: dict, k: int, expansion: int, lr: float, seed: int,
               arch: str = "topk", l1_coef: float = 0.0, n_steps: int | None = None
               ) -> SAEConfig:
    return SAEConfig(d=sd.d, n_latents=sd.d * expansion, k=k, arch=arch, k_aux=tc["k_aux"],
                     aux_coef=tc["aux_coef"], lr=lr, weight_decay=tc["weight_decay"],
                     batch_size=tc[sd.kind]["batch_size"],
                     n_steps=n_steps or tc[sd.kind]["n_steps"], grad_clip=tc["grad_clip"],
                     dead_rows_threshold=tc["dead_rows_threshold"], seed=seed, l1_coef=l1_coef)


def train_eval(sd: SiteData, sp: Splicer, scfg: SAEConfig, name: str, control: str,
               frozen_decoder: bool = False, extra: dict | None = None, save: bool = True,
               log=print) -> dict:
    run_dir = paths.sae_run_dir(sd.part_run, sd.site, name)
    if save and (run_dir / "metrics.json").exists():
        log(f"{sd.site} {name}: exists, skipped")
        return json.loads((run_dir / "metrics.json").read_text())
    sae, summary = train_sae(scfg, sd.X, sd.scale, sd.b0, log_every=5000,
                             frozen_decoder=frozen_decoder, log=log)
    ev = eval_sae(sae, sd.X_ho)
    spl = splice_metrics(sp.model, sp.data, sd.site, sae, sp.base, sp.batch_size)
    m = {"site": sd.site, "run": name, "control": control, "part_run": sd.part_run,
         "k": scfg.k, "expansion": scfg.n_latents // sd.d, "n_latents": scfg.n_latents,
         "arch": scfg.arch, "sae_seed": scfg.seed, "lr": scfg.lr, "l1_coef": scfg.l1_coef,
         "frozen_decoder": frozen_decoder, **{f"heldout_{k}": v for k, v in ev.items()},
         **spl, **summary, "scale": sd.scale, "b_dec_init_sha256_16": sd.b0_sha,
         "checkpoint_sha256": sp.ckpt["sha256"], "git": git_info(),
         "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
         "device": torch.cuda.get_device_name(0) if sd.X.is_cuda else "cpu", **(extra or {})}
    if save:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_sae(sae, scfg, run_dir / "weights.pt", {"site": sd.site, "part_run": sd.part_run,
                                                     "b_dec_init_sha256_16": sd.b0_sha})
        (run_dir / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    log(f"{sd.site} {name}: FVU {ev['fvu']:.4f} dead {ev['dead_frac']:.3f} L0 {ev['l0']:.2f}"
        f" | AUC {spl['auc_orig']:.5f} -> {spl['auc_spliced']:.5f} (d {spl['d_auc']:+.5f})"
        f" dCE {spl['d_ce']:+.4f} |dlogit| {spl['mean_abs_dlogit']:.3f}"
        f" | {summary['train_s']:.0f} s")
    return m


def l1_search(sd: SiteData, tc: dict, expansion: int, lr: float, seed: int,
              lambdas: list[float], steps: int, target_l0: float, log=print
              ) -> tuple[float, list[dict]]:
    """Short ReLU+L1 runs over lambdas; held-out L0 for each; λ* by log-log interpolation
    between the two lambdas that bracket target_l0 (label-free). Returns (λ*, table)."""
    table = []
    for lam in lambdas:
        t0 = time.time()
        scfg = sae_config(sd, tc, k=int(target_l0), expansion=expansion, lr=lr, seed=seed,
                          arch="relu_l1", l1_coef=lam, n_steps=steps)
        sae, _ = train_sae(scfg, sd.X, sd.scale, sd.b0, log=lambda *_: None, log_every=10**9)
        ev = eval_sae(sae, sd.X_ho)
        table.append({"l1_coef": lam, "steps": steps, **{f"heldout_{k}": v for k, v in ev.items()}})
        log(f"{sd.site} L1 search: λ {lam:.1e} -> L0 {ev['l0']:.2f}, FVU {ev['fvu']:.4f}, "
            f"dead {ev['dead_frac']:.3f} ({time.time() - t0:.0f} s)")
    return interpolate_lambda(table, target_l0), table


def interpolate_lambda(table: list[dict], target_l0: float) -> float:
    """λ at which held-out L0 crosses target_l0, interpolating log L0 linearly in log λ.
    L0 falls as λ grows; outside the searched range, extrapolate from the nearest pair."""
    pts = sorted((r["l1_coef"], r["heldout_l0"]) for r in table if r["heldout_l0"] > 0)
    if len(pts) < 2:
        raise ValueError("need at least two λ with non-zero L0")
    lam = np.log([p[0] for p in pts])
    l0 = np.log([p[1] for p in pts])
    t = np.log(target_l0)
    i = next((j for j in range(len(pts) - 1) if (l0[j] - t) * (l0[j + 1] - t) <= 0), None)
    if i is None:
        i = 0 if t > l0[0] else len(pts) - 2
    slope = (l0[i + 1] - l0[i]) / (lam[i + 1] - lam[i])
    return float(np.exp(lam[i] + (t - l0[i]) / slope))


def run_dir_of(part_run: str, site: str, name: str) -> Path:
    return paths.sae_run_dir(part_run, site, name)
