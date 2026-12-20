"""Activation cache: write and read per-site activations (layout in CLAUDE.md, Data contracts).

    <root>/<site>/<split>/
        tok.npy       [n_tokens, d] float16   particle sites (L0-L4), real particles only
        jet.npy       [n_jets, d]   float16   class-token sites (Cls0, Cls1)
        offsets.npy   [n_jets + 1]  int64     particle sites: tokens of jet i are
                                              tok[offsets[i]:offsets[i+1]]
        meta.parquet  particle sites, one row per token: jet_id, jet_index, rank (p_T rank,
                      0 = leading), part_index (index in the raw constituent list), pt, eta,
                      phi, E (GeV; absolute η, φ), deta, dphi (relative to the jet axis)
                      class-token sites, one row per jet: jet_id, jet_index, label, logit
        manifest.json provenance and summary statistics; written last, so a directory
                      without one is an incomplete cache

<root> is normally $JETSAE_SCRATCH/acts/<part_run>. Tokens are stored jet by jet in split
order and, within a jet, in p_T order, which is the model's token order. jet_index is the
row of the jet in the split after exclusions.

Activations come from ``jetsae.forward.run_forward`` (eval mode, float32) and are stored
as float16: its rounding error (relative 2^-11 ≈ 4.9e-4 per element) is far below any SAE
reconstruction error, and halving the size halves I/O and the size of shared layers. The
writer refuses values outside the float16 range and records the round-trip error per site.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jetsae.data import JetArrays
from jetsae.forward import run_forward, set_fp32_precision
from jetsae.model import CLASS_SITES, PARTICLE_SITES, ParT
from jetsae.train import Tensors

FP16_MAX = 65504.0
STORE_DTYPES = {"float16": np.float16, "float32": np.float32}


def site_dir(root: str | Path, site: str, split: str) -> Path:
    return Path(root) / site / split


def token_counts(mask: np.ndarray) -> np.ndarray:
    return mask.sum(1).astype(np.int64)


def make_offsets(counts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


def token_meta(arrays: JetArrays, jet_eta: np.ndarray, jet_phi: np.ndarray) -> pd.DataFrame:
    """Per-token metadata in cache order (jets in order, particles in p_T order)."""
    m = arrays.mask
    counts = token_counts(m)
    jet_index = np.repeat(np.arange(len(arrays), dtype=np.int64), counts)
    v = arrays.vectors[m]                    # [n_tokens, 4] (px, py, pz, E)
    deta = arrays.features[..., 5][m]        # part_deta, used unstandardized
    dphi = arrays.features[..., 6][m]
    phi = (jet_phi[jet_index] + dphi + np.pi) % (2 * np.pi) - np.pi
    rank = np.concatenate([np.arange(c, dtype=np.int16) for c in counts]) if len(counts) \
        else np.zeros(0, np.int16)
    part_index = (arrays.part_index[m] if arrays.part_index is not None
                  else np.full(len(v), -1, np.int16))
    return pd.DataFrame({
        "jet_id": arrays.jet_id[jet_index], "jet_index": jet_index, "rank": rank,
        "part_index": part_index.astype(np.int16),
        "pt": np.hypot(v[:, 0], v[:, 1]).astype(np.float32),
        "eta": (jet_eta[jet_index] + deta).astype(np.float32), "phi": phi.astype(np.float32),
        "E": v[:, 3].astype(np.float32), "deta": deta.astype(np.float32),
        "dphi": dphi.astype(np.float32),
    })


class _SiteStats:
    """Running max |x|, mean squared norm and float16 round-trip error for one site."""

    def __init__(self):
        self.n = 0
        self.max_abs = 0.0
        self.sq_norm = 0.0
        self.err_sq = 0.0

    def update(self, x: torch.Tensor, stored: np.ndarray) -> None:
        x = x.float()
        self.n += x.shape[0]
        self.max_abs = max(self.max_abs, float(x.abs().max()) if x.numel() else 0.0)
        self.sq_norm += float((x.double() ** 2).sum())
        back = torch.from_numpy(stored.astype(np.float32)).to(x.device)
        self.err_sq += float(((back - x).double() ** 2).sum())

    def summary(self) -> dict:
        return {"n_rows": self.n, "max_abs": self.max_abs,
                "mean_sq_norm": self.sq_norm / max(self.n, 1),
                "store_rel_rmse": (self.err_sq / max(self.sq_norm, 1e-30)) ** 0.5}


def write_cache(
    model: ParT, arrays: JetArrays, root: str | Path, split: str, sites: list[str],
    jet_eta: np.ndarray, jet_phi: np.ndarray, batch_size: int = 512,
    dtype: str = "float16", provenance: dict | None = None,
    device: torch.device | str = "cpu", log=print,
) -> dict[str, dict]:
    """Run the model over ``arrays`` once, capturing ``sites``, and write one cache directory
    per site. Returns {site: manifest}."""
    forward_settings = set_fp32_precision()
    np_dtype = STORE_DTYPES[dtype]
    data = Tensors.from_arrays(arrays, torch.device(device))
    counts = token_counts(arrays.mask)
    offsets = make_offsets(counts)
    n_jets, n_tokens = len(arrays), int(offsets[-1])
    d = model.norm.normalized_shape[0]
    dirs, out, stats = {}, {}, {}
    for site in sites:
        sd = site_dir(root, site, split)
        if sd.exists() and any(sd.iterdir()):
            # never overwrite or delete a cache from code (CLAUDE.md: deletions are literal)
            raise FileExistsError(f"{sd} is not empty; remove it by hand to regenerate")
        sd.mkdir(parents=True, exist_ok=True)
        dirs[site] = sd
        shape = (n_tokens, d) if site in PARTICLE_SITES else (n_jets, d)
        name = "tok.npy" if site in PARTICLE_SITES else "jet.npy"
        out[site] = np.lib.format.open_memmap(sd / name, mode="w+", dtype=np_dtype, shape=shape)
        stats[site] = _SiteStats()

    logits = np.empty(n_jets, np.float32)
    t_pos = 0
    for nb, b in enumerate(run_forward(model, data, batch_size, capture=sites), start=1):
        i0, i1 = int(b.idx[0]), int(b.idx[-1]) + 1
        logits[i0:i1] = b.logit.cpu().numpy()
        n_tok = int(b.mask.sum())
        for site in sites:
            act = b.acts[site]
            x = act[b.mask] if site in PARTICLE_SITES else act
            if not torch.isfinite(x).all():
                raise ValueError(f"{site}: non-finite activations in jets {i0}-{i1}")
            if dtype == "float16" and float(x.abs().max()) >= FP16_MAX:
                raise ValueError(f"{site}: |activation| exceeds the float16 range")
            stored = x.cpu().numpy().astype(np_dtype)
            if site in PARTICLE_SITES:
                out[site][t_pos:t_pos + n_tok] = stored
            else:
                out[site][i0:i1] = stored
            stats[site].update(x, stored)
        t_pos += n_tok
        if nb % 100 == 0 or i1 == n_jets:
            log(f"  {split}: {i1:,}/{n_jets:,} jets")
    if t_pos != n_tokens:
        raise RuntimeError(f"wrote {t_pos} tokens, expected {n_tokens}")

    tmeta = token_meta(arrays, jet_eta, jet_phi) if set(sites) & set(PARTICLE_SITES) else None
    jmeta = pd.DataFrame({"jet_id": arrays.jet_id, "jet_index": np.arange(n_jets),
                          "label": arrays.label, "logit": logits})
    manifests = {}
    for site in sites:
        out[site].flush()
        del out[site]
        sd = dirs[site]
        if site in PARTICLE_SITES:
            np.save(sd / "offsets.npy", offsets)
            tmeta.to_parquet(sd / "meta.parquet", index=False)
        else:
            jmeta.to_parquet(sd / "meta.parquet", index=False)
        manifest = {
            "site": site, "split": split, "kind": "particle" if site in PARTICLE_SITES else "class",
            "dtype": dtype, "d": d, "n_jets": n_jets, "n_tokens": n_tokens if site in
            PARTICLE_SITES else None, "batch_size": batch_size, "forward": forward_settings,
            "stats": stats[site].summary(),
            "time": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "device": torch.cuda.get_device_name(0) if torch.device(device).type == "cuda"
            else "cpu", "torch": torch.__version__, **(provenance or {}),
        }
        (sd / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        manifests[site] = manifest
    return manifests


@dataclass
class CacheView:
    """A site/split cache opened read-only. acts is a memmap [n_rows, d] (float16)."""

    path: Path
    manifest: dict
    acts: np.ndarray
    offsets: np.ndarray | None
    meta: pd.DataFrame

    @property
    def is_particle(self) -> bool:
        return self.manifest["kind"] == "particle"

    @property
    def n_jets(self) -> int:
        return self.manifest["n_jets"]

    def jet_rows(self, i: int) -> np.ndarray:
        """Activations of jet i: [n_tokens_i, d] (particle) or [1, d] (class token)."""
        if self.is_particle:
            return self.acts[self.offsets[i]:self.offsets[i + 1]]
        return self.acts[i:i + 1]


def open_cache(root: str | Path, site: str, split: str, mmap: bool = True,
               read_meta: bool = True) -> CacheView:
    sd = site_dir(root, site, split)
    mpath = sd / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"{sd}: no manifest.json (missing or incomplete cache)")
    manifest = json.loads(mpath.read_text())
    is_particle = manifest["kind"] == "particle"
    acts = np.load(sd / ("tok.npy" if is_particle else "jet.npy"),
                   mmap_mode="r" if mmap else None)
    offsets = np.load(sd / "offsets.npy") if is_particle else None
    meta = pd.read_parquet(sd / "meta.parquet") if read_meta else pd.DataFrame()
    return CacheView(sd, manifest, acts, offsets, meta)


def scale_factor(manifest: dict) -> float:
    """The one scalar per site that makes the mean squared norm equal d (DECISIONS.md,
    second batch, item 3): x_scaled = x * scale_factor."""
    return float((manifest["d"] / manifest["stats"]["mean_sq_norm"]) ** 0.5)


__all__ = ["write_cache", "open_cache", "CacheView", "site_dir", "scale_factor",
           "token_meta", "make_offsets", "PARTICLE_SITES", "CLASS_SITES"]
