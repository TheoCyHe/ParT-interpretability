"""Guarded loaders for association (latent–observable) analysis.

Every function here calls ``jetsae.guard.check_association_split`` before touching a file,
so analysis code that loads its inputs through this module cannot read ``validation`` or
``causal`` before their freeze tags (CLAUDE.md hard rule 4). Label-free pipelines (SAE
training, splice metrics, the code export, cache verification) keep their own loaders and
are unaffected.

Layout (CLAUDE.md, Data contracts; docs/PIPELINE.md "Sparse-code export"), under
``codes_dir(freeze, part_run)`` = ``$JETSAE_DATA/codes/<freeze>/<part_run>``:

    <site>/<sae_run>/<split>/idx.npy      [n_tokens, k] uint16, 65535 = inactive slot
    <site>/<sae_run>/<split>/val.npy      [n_tokens, k] float16 (SAE input units)
    <site>/<sae_run>/<split>/offsets.npy  [n_jets + 1] int64
    Cls0|Cls1/dense/<split>/jet.npy        [n_jets, 128] float16 class tokens
    tokens/<split>.parquet                 jet_id, rank, part_index, pt, eta, phi, E, deta, dphi
    jets/<split>.parquet                   jet_id, label, logit
    qualifying/<site>.csv                  single-latent rule per latent (label-free)

**Split views.** A split whose entry in ``configs/splits.yaml`` names a ``parent`` (the causal
halves ``causal_a`` and ``causal_b``, parent ``causal``) has no files of its own. Every loader
here checks the guard for the half's own name, then reads the parent's files and keeps only the
half's jets (``jetsae.data.split_mask`` on ``jet_id``), in the parent's order. Memmapped codes
and activations of a view are gathered into memory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jetsae import paths
from jetsae.guard import check_association_split

INACTIVE = 65535
SPLITS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "splits.yaml"


def split_config(split: str) -> dict:
    """The split's entry in configs/splits.yaml."""
    from jetsae.provenance import load_config

    splits = load_config(SPLITS_CONFIG)
    if split not in splits:
        raise KeyError(f"{split!r} is not in {SPLITS_CONFIG}")
    return splits[split]


def file_split(split: str) -> tuple[str, dict | None]:
    """(name the split's files are stored under, the split's config if it is a view of a
    parent split, else None). Views: the causal halves (files of ``causal``)."""
    try:
        sp = split_config(split)
    except KeyError:
        return split, None
    parent = sp.get("parent")
    return (parent, sp) if parent else (split, None)


def _view_keep(view: dict | None, jet_id) -> np.ndarray | None:
    from jetsae.data import split_mask

    return None if view is None else split_mask(view, np.asarray(jet_id))


def gather_jets(offsets: np.ndarray, keep: np.ndarray, *arrays: np.ndarray):
    """Keep the jets where ``keep`` is True from token arrays laid out by ``offsets``
    ([n_jets + 1]; tokens of jet i are rows offsets[i]:offsets[i+1]). Returns
    (new offsets, [each array's kept rows]) in the original jet order."""
    keep = np.asarray(keep, bool)
    starts, stops = offsets[:-1][keep], offsets[1:][keep]
    lens = stops - starts
    new_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    rows = np.repeat(starts - new_off[:-1], lens) + np.arange(new_off[-1])
    return new_off, [np.asarray(a[rows]) for a in arrays]


def codes_dir(freeze: str = "freeze-1a", part_run: str = "part_seed0") -> Path:
    """Root of one export: $JETSAE_DATA/codes/<freeze>/<part_run>."""
    return paths.data_root() / "codes" / freeze / part_run


def codes_root_of(cfg: dict) -> Path:
    """Export root named by an analysis config: ``codes_subdir`` (relative to $JETSAE_DATA,
    e.g. the random-weight ParT control's export) if given, else the Freeze 1a export."""
    if cfg.get("codes_subdir"):
        return paths.data_root() / cfg["codes_subdir"]
    return codes_dir(cfg.get("freeze", "freeze-1a"), "part_seed0")


@dataclass
class CodeSet:
    """Sparse codes of one site and split. idx/val are memmaps [n_tokens, k]."""

    site: str
    split: str
    sae_run: str
    path: Path
    idx: np.ndarray
    val: np.ndarray
    offsets: np.ndarray
    manifest: dict

    @property
    def n_jets(self) -> int:
        return len(self.offsets) - 1

    @property
    def n_tokens(self) -> int:
        return int(self.offsets[-1])

    @property
    def n_latents(self) -> int:
        return int(self.manifest["n_latents"])

    def head(self, n_jets: int | None) -> CodeSet:
        """The first n_jets jets (all if None), for small-scale runs."""
        if n_jets is None or n_jets >= self.n_jets:
            return self
        t = int(self.offsets[n_jets])
        return CodeSet(self.site, self.split, self.sae_run, self.path, self.idx[:t],
                       self.val[:t], self.offsets[:n_jets + 1], self.manifest)

    @property
    def token_jet(self) -> np.ndarray:
        """Jet index (row in the split) of every token, [n_tokens] int64."""
        return np.repeat(np.arange(self.n_jets), np.diff(self.offsets))


def sae_run_dir(site: str, root: str | Path | None = None) -> Path:
    """The single exported SAE folder for a site (the frozen pick)."""
    root = Path(root) if root is not None else codes_dir()
    runs = sorted(p for p in (root / site).iterdir() if (p / "sae.pt").exists())
    if len(runs) != 1:
        raise FileNotFoundError(f"{root / site}: expected one exported SAE, found {runs}")
    return runs[0]


def open_codes(site: str, split: str, root: str | Path | None = None,
               mmap: bool = True) -> CodeSet:
    check_association_split(split)
    src, view = file_split(split)
    export = Path(root) if root is not None else codes_dir()
    run = sae_run_dir(site, export)
    d = run / src
    manifest = json.loads((d / "manifest.json").read_text())
    mode = "r" if mmap and view is None else None
    idx = np.load(d / "idx.npy", mmap_mode=mode)
    val = np.load(d / "val.npy", mmap_mode=mode)
    offsets = np.load(d / "offsets.npy")
    if view is not None:   # jets are in the order of the export's jets table
        jid = pd.read_parquet(export / "jets" / f"{src}.parquet", columns=["jet_id"]).jet_id
        offsets, (idx, val) = gather_jets(offsets, _view_keep(view, jid), idx, val)
        manifest = {**manifest, "view_of": src, "view_split": split}
    return CodeSet(site, split, run.name, d, idx, val, offsets, manifest)


def load_jet_observables(split: str, columns: list[str] | None = None,
                         path: str | Path | None = None) -> pd.DataFrame:
    """observables/<split>.parquet (one row per jet, keyed by jet_id, with label)."""
    check_association_split(split)
    src, view = file_split(split)
    cols = None if columns is None else list(dict.fromkeys([*columns, "jet_id"]))
    df = pd.read_parquet(path or paths.observables_path(src), columns=cols)
    if view is not None:
        df = df[_view_keep(view, df.jet_id)].reset_index(drop=True)
    return df if columns is None else df[columns]


def load_token_observables(split: str, path: str | Path | None = None) -> pd.DataFrame:
    """observables/<split>_tokens.parquet (jet_id, rank, subjet3, w_pair)."""
    check_association_split(split)
    src, view = file_split(split)
    path = path or paths.data_root() / "observables" / f"{src}_tokens.parquet"
    df = pd.read_parquet(path)
    if view is not None:
        df = df[_view_keep(view, df.jet_id)].reset_index(drop=True)
    return df


def load_code_tables(split: str, root: str | Path | None = None
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(tokens, jets) tables of the export: per-token kinematics, per-jet label and logit."""
    check_association_split(split)
    src, view = file_split(split)
    root = Path(root) if root is not None else codes_dir()
    tok = pd.read_parquet(root / "tokens" / f"{src}.parquet")
    jets = pd.read_parquet(root / "jets" / f"{src}.parquet")
    if view is not None:
        tok = tok[_view_keep(view, tok.jet_id)].reset_index(drop=True)
        jets = jets[_view_keep(view, jets.jet_id)].reset_index(drop=True)
    return tok, jets


def load_class_tokens(site: str, split: str, root: str | Path | None = None) -> np.ndarray:
    """Dense class-token activations [n_jets, d] float16 (Cls0 or Cls1)."""
    check_association_split(split)
    src, view = file_split(split)
    root = Path(root) if root is not None else codes_dir()
    x = np.load(root / site / "dense" / src / "jet.npy")
    if view is not None:   # rows are in the order of the export's jets table
        jid = pd.read_parquet(root / "jets" / f"{src}.parquet", columns=["jet_id"]).jet_id
        x = x[_view_keep(view, jid)]
    return x


def load_analysis_jets(split: str, n_jets: int | None = None, raw_dir=None):
    """Raw jets of an analysis split (duplicates excluded) as JetArrays, for forward passes
    that feed association or ablation analysis."""
    check_association_split(split)
    from jetsae.data import load_exclusions, load_split

    return load_split(split_config(split), n_jets=n_jets, raw_dir=raw_dir,
                      exclusions=load_exclusions())


def open_site_acts(site: str, split: str, part_run: str = "part_seed0",
                   root: str | Path | None = None):
    """Dense activation cache of a site and analysis split (``jetsae.acts.CacheView``), for
    dense probes and random-dictionary baselines."""
    check_association_split(split)
    from jetsae.acts import CacheView, open_cache

    src, view = file_split(split)
    root = Path(root) if root is not None else paths.scratch_root() / "acts" / part_run
    c = open_cache(root, site, src)
    if view is None:
        return c
    manifest = {**c.manifest, "view_of": src, "view_split": split}
    if c.is_particle:   # meta: one row per token, jets in cache order
        jid = c.meta.jet_id.to_numpy()[c.offsets[:-1]]
        keep = _view_keep(view, jid)
        offsets, (acts,) = gather_jets(c.offsets, keep, c.acts)
        meta = c.meta[_view_keep(view, c.meta.jet_id)].reset_index(drop=True)
    else:               # meta: one row per jet
        keep = _view_keep(view, c.meta.jet_id)
        offsets, acts = None, np.asarray(c.acts[keep])
        meta = c.meta[keep].reset_index(drop=True)
    manifest["n_jets"] = int(keep.sum())
    return CacheView(c.path, manifest, acts, offsets, meta)


def load_qualifying(site: str, root: str | Path | None = None) -> pd.DataFrame:
    """Single-latent rule table for a site (label-free, from sae_train held-out rows)."""
    root = Path(root) if root is not None else codes_dir()
    return pd.read_csv(root / "qualifying" / f"{site}.csv")


__all__ = ["INACTIVE", "CodeSet", "codes_dir", "codes_root_of", "split_config", "file_split",
           "gather_jets", "sae_run_dir", "open_codes",
           "load_jet_observables", "load_token_observables", "load_code_tables",
           "load_class_tokens", "load_analysis_jets", "open_site_acts", "load_qualifying"]
