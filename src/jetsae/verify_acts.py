"""Cache verification: check a cached site/split against the data and fresh forward passes.

Checks (each raises CacheVerificationError naming the check):
- manifest:  manifest present and complete; site, split and dtype as expected; the
             checkpoint sha256 is the one the model was loaded from; file dtype and shape
             match the manifest.
- structure: offsets start at 0, never decrease and end at n_tokens; meta has one row per
             token (particle sites) or per jet (class-token sites).
- jets:      jet_ids and labels in the cache equal the split's, in order.
- counts:    tokens per jet equal the number of real particles (catches leaked padding and
             misaligned offsets).
- token_meta per-token jet_id, p_T rank and p_T agree with the data (catches misordered
             or misattributed tokens).
- values:    for a random sample of jets, a fresh forward pass (different batch order and
             size than the writer used) reproduces every cached token (or class token) to
             within rel_tol in relative L2 norm, and the cached logit (class-token sites).
             float16 storage gives ~3e-4; float32 GPU nondeterminism ~1e-6; storing at
             bfloat16 precision would give ~2e-3, so rel_tol = 1e-3 separates them.

``corrupt_cache`` makes deliberately broken copies for the self-test: shuffled tokens,
off-by-one jet, leaked padding, wrong site and truncated precision.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from jetsae.acts import CacheView, open_cache, token_counts
from jetsae.data import JetArrays
from jetsae.forward import run_forward, set_fp32_precision
from jetsae.model import PARTICLE_SITES, ParT
from jetsae.train import Tensors

CORRUPTIONS = ("shuffled_tokens", "off_by_one_jet", "leaked_padding", "wrong_site",
               "truncated_precision")


class CacheVerificationError(AssertionError):
    def __init__(self, check: str, msg: str):
        super().__init__(f"[{check}] {msg}")
        self.check = check


def _fail(check: str, msg: str):
    raise CacheVerificationError(check, msg)


def check_manifest(view: CacheView, site: str, split: str, dtype: str,
                   checkpoint_sha256: str | None) -> None:
    m = view.manifest
    if m.get("site") != site or m.get("split") != split:
        _fail("manifest", f"manifest says {m.get('site')}/{m.get('split')}, "
              f"expected {site}/{split}")
    if m.get("dtype") != dtype or str(view.acts.dtype) != dtype:
        _fail("manifest", f"dtype: manifest {m.get('dtype')}, file {view.acts.dtype}, "
              f"expected {dtype}")
    if checkpoint_sha256 is not None and m.get("checkpoint", {}).get("sha256") != checkpoint_sha256:
        _fail("manifest", "checkpoint sha256 differs from the model being verified against")
    n_rows = m["n_tokens"] if view.is_particle else m["n_jets"]
    if view.acts.shape != (n_rows, m["d"]):
        _fail("manifest", f"array shape {view.acts.shape} != ({n_rows}, {m['d']})")


def check_structure(view: CacheView) -> None:
    if view.is_particle:
        o = view.offsets
        if len(o) != view.n_jets + 1 or o[0] != 0 or (np.diff(o) < 0).any():
            _fail("structure", "offsets are not a valid [n_jets + 1] cumulative index")
        if o[-1] != len(view.acts):
            _fail("structure", f"offsets end at {o[-1]}, tok.npy has {len(view.acts)} rows")
        if len(view.meta) != len(view.acts):
            _fail("structure", f"meta has {len(view.meta)} rows, tok.npy {len(view.acts)}")
    elif len(view.meta) != len(view.acts):
        _fail("structure", f"meta has {len(view.meta)} rows, jet.npy {len(view.acts)}")


def check_jets(view: CacheView, arrays: JetArrays) -> None:
    if view.n_jets != len(arrays):
        _fail("jets", f"cache has {view.n_jets} jets, split has {len(arrays)}")
    if view.is_particle:
        first = view.meta["jet_id"].to_numpy()[view.offsets[:-1].clip(max=len(view.meta) - 1)]
        if not np.array_equal(first, arrays.jet_id):
            _fail("jets", "first-token jet_ids differ from the split's jet_ids")
    else:
        if not np.array_equal(view.meta["jet_id"].to_numpy(), arrays.jet_id):
            _fail("jets", "jet_ids differ from the split's, or are out of order")
        if not np.array_equal(view.meta["label"].to_numpy(), arrays.label):
            _fail("jets", "labels differ from the split's")


def check_counts(view: CacheView, arrays: JetArrays) -> None:
    if not view.is_particle:
        return
    got, want = np.diff(view.offsets), token_counts(arrays.mask)
    bad = np.flatnonzero(got != want)
    if len(bad):
        i = bad[0]
        _fail("counts", f"{len(bad)} jets have the wrong token count (jet {i}: {got[i]} "
              f"cached, {want[i]} real particles); leaked padding or misaligned offsets")


def check_token_meta(view: CacheView, arrays: JetArrays) -> None:
    if not view.is_particle:
        return
    meta, counts = view.meta, np.diff(view.offsets)
    want_jet = np.repeat(arrays.jet_id, counts)
    if not np.array_equal(meta["jet_id"].to_numpy(), want_jet):
        _fail("token_meta", "per-token jet_ids disagree with offsets")
    want_rank = np.concatenate([np.arange(c) for c in counts]) if len(counts) else []
    if not np.array_equal(meta["rank"].to_numpy(), want_rank):
        _fail("token_meta", "p_T ranks are not 0..n-1 within each jet")
    v = arrays.vectors[arrays.mask]
    pt = np.hypot(v[:, 0], v[:, 1])
    if not np.allclose(meta["pt"].to_numpy(), pt, rtol=1e-5, atol=1e-6):
        _fail("token_meta", "per-token p_T disagrees with the data")


def check_values(
    view: CacheView, site: str, model: ParT, arrays: JetArrays, n_sample: int = 256,
    rel_tol: float = 1e-3, logit_tol: float = 1e-3, seed: int = 0, batch_size: int = 61,
    device: torch.device | str = "cpu",
) -> dict:
    """Recompute a random sample of jets in a shuffled order and compare. Returns stats."""
    set_fp32_precision()
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(len(arrays), size=min(n_sample, len(arrays)), replace=False))
    sub = Tensors.from_arrays(arrays.subset(sample), torch.device(device))
    order = rng.permutation(len(sample))   # different batch composition than the writer
    worst, sq_err, sq_ref, worst_logit = 0.0, 0.0, 0.0, 0.0
    for b in run_forward(model, sub, batch_size, capture=[site], order=order):
        act = b.acts[site]
        for r, j in enumerate(b.idx.cpu().numpy()):
            i = int(sample[j])
            fresh = (act[r][b.mask[r]] if site in PARTICLE_SITES else act[r:r + 1]).cpu()
            cached = torch.from_numpy(np.asarray(view.jet_rows(i), dtype=np.float32))
            if cached.shape != fresh.shape:
                _fail("values", f"jet {i}: cached shape {tuple(cached.shape)} != fresh "
                      f"{tuple(fresh.shape)}")
            err = (cached - fresh).norm(dim=1)
            ref = fresh.norm(dim=1).clamp_min(1e-12)
            rel = float((err / ref).max())
            worst = max(worst, rel)
            sq_err += float((err.double() ** 2).sum())
            sq_ref += float((ref.double() ** 2).sum())
            if rel > rel_tol:
                tok = int((err / ref).argmax())
                _fail("values", f"jet {i} token {tok}: relative error {rel:.2e} > {rel_tol:.0e}")
            if not view.is_particle:
                dl = abs(float(view.meta["logit"].iloc[i]) - float(b.logit[r]))
                worst_logit = max(worst_logit, dl)
                if dl > logit_tol:
                    _fail("values", f"jet {i}: cached logit differs from fresh by {dl:.2e}")
    return {"n_sample": int(len(sample)), "max_rel_err": worst,
            "rel_rmse": (sq_err / max(sq_ref, 1e-30)) ** 0.5, "max_logit_diff": worst_logit}


def verify(
    root: str | Path, site: str, split: str, model: ParT, arrays: JetArrays,
    dtype: str = "float16", checkpoint_sha256: str | None = None, n_sample: int = 256,
    rel_tol: float = 1e-3, seed: int = 0, device: torch.device | str = "cpu",
) -> dict:
    """Run every check; raise CacheVerificationError on the first failure, else return a
    summary."""
    view = open_cache(root, site, split)
    check_manifest(view, site, split, dtype, checkpoint_sha256)
    check_structure(view)
    check_jets(view, arrays)
    check_counts(view, arrays)
    check_token_meta(view, arrays)
    values = check_values(view, site, model, arrays, n_sample=n_sample, rel_tol=rel_tol,
                          seed=seed, device=device)
    return {"site": site, "split": split, "n_jets": view.n_jets,
            "n_rows": int(len(view.acts)), "passed": True, **values}


# ── Deliberately broken caches ────────────────────────────────────────────────────────


def padding_row(model: ParT, arrays: JetArrays, site: str,
                device: torch.device | str = "cpu") -> np.ndarray:
    """The site's activation at a padded slot: the shortest jet's first padded position,
    batched with the longest jet. This is what a cache that ignored the mask would store."""
    n = token_counts(arrays.mask)
    short, long_ = int(n.argmin()), int(n.argmax())
    if n[short] == n[long_]:
        raise ValueError("all jets have the same length; no padded slot to read")
    sub = Tensors.from_arrays(arrays.subset(np.array([short, long_])), torch.device(device))
    b = next(run_forward(model, sub, 2, capture=[site]))
    return b.acts[site][0, int(n[short])].cpu().numpy()



def corrupt_cache(src_root: str | Path, dst_root: str | Path, site: str, split: str,
                  kind: str, other_site: str | None = None, seed: int = 0,
                  pad_row: np.ndarray | None = None) -> Path:
    """Copy <src_root>/<site>/<split> to <dst_root>/<site>/<split> and break it.

    shuffled_tokens      permute tokens within every jet (class sites: permute jets)
    off_by_one_jet       give each jet the activations of the next jet (offsets follow)
    leaked_padding       append pad_row (the site's activation at a padded slot; zeros at
                         L0) to every 10th jet, offsets and meta following, as if the mask
                         had been ignored
    wrong_site           replace the activations with other_site's (same split)
    truncated_precision  round the stored values to bfloat16 precision (still saved as fp16)
    """
    src = Path(src_root) / site / split
    dst = Path(dst_root) / site / split
    shutil.copytree(src, dst)   # fails if dst exists: never overwrites
    manifest = json.loads((dst / "manifest.json").read_text())
    particle = manifest["kind"] == "particle"
    name = "tok.npy" if particle else "jet.npy"
    acts = np.load(dst / name)
    rng = np.random.default_rng(seed)

    if kind == "shuffled_tokens":
        if particle:
            off = np.load(dst / "offsets.npy")
            for a, b in zip(off[:-1], off[1:], strict=True):
                if b - a > 1:
                    perm = rng.permutation(b - a)
                    while (perm == np.arange(b - a)).all():
                        perm = rng.permutation(b - a)
                    acts[a:b] = acts[a:b][perm]
        else:
            acts = acts[rng.permutation(len(acts))]
    elif kind == "off_by_one_jet":
        if particle:
            off = np.load(dst / "offsets.npy")
            blocks = [acts[a:b] for a, b in zip(off[:-1], off[1:], strict=True)]
            blocks = blocks[1:] + blocks[:1]
            acts = np.concatenate(blocks)
            np.save(dst / "offsets.npy", np.concatenate(
                [[0], np.cumsum([len(x) for x in blocks])]).astype(np.int64))
        else:
            acts = np.roll(acts, -1, axis=0)
    elif kind == "leaked_padding":
        if not particle:
            raise ValueError("leaked_padding applies to particle sites only")
        import pandas as pd

        off = np.load(dst / "offsets.npy")
        meta = pd.read_parquet(dst / "meta.parquet")
        if pad_row is None:
            pad_row = np.zeros(acts.shape[1], acts.dtype)
        blocks, mblocks, counts = [], [], []
        for i, (a, b) in enumerate(zip(off[:-1], off[1:], strict=True)):
            blk, mblk = acts[a:b], meta.iloc[a:b]
            if i % 10 == 0:
                blk = np.concatenate([blk, pad_row[None].astype(acts.dtype)])
                extra = mblk.iloc[-1:].copy()
                extra["rank"] = len(mblk)
                mblk = pd.concat([mblk, extra])
            blocks.append(blk)
            mblocks.append(mblk)
            counts.append(len(blk))
        acts = np.concatenate(blocks)
        pd.concat(mblocks).to_parquet(dst / "meta.parquet", index=False)
        np.save(dst / "offsets.npy", np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
        manifest["n_tokens"] = int(len(acts))
    elif kind == "wrong_site":
        other = Path(src_root) / other_site / split
        acts = np.load(other / ("tok.npy" if particle else "jet.npy"))
    elif kind == "truncated_precision":
        t = torch.from_numpy(acts.astype(np.float32)).to(torch.bfloat16).float()
        acts = t.numpy().astype(acts.dtype)
    else:
        raise ValueError(f"unknown corruption {kind!r}; choose from {CORRUPTIONS}")

    np.save(dst / name, acts)
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dst
