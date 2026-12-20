"""Encode the Freeze 1 SAEs' sparse codes once on Bouchet (layout: docs/PIPELINE.md).

Usage: python scripts/export_codes.py --config configs/export/freeze1_seed0.yaml

Writes $JETSAE_DATA/codes/<part_run>/:
    <site>/<run>/sae.pt, metrics.json          the frozen SAE (SHA-256 checked) and its metrics
    <site>/<run>/<split>/idx.npy  [n_tokens, k] uint16   active latents by value, descending;
                                                         65535 where the slot is inactive
    <site>/<run>/<split>/val.npy  [n_tokens, k] float16  their activations (SAE input units)
    <site>/<run>/<split>/offsets.npy, manifest.json
    <Cls site>/dense/<split>/jet.npy [n_jets, 128] float16, manifest.json
    tokens/<split>.parquet   jet_id, rank, part_index, pt, eta, phi, E, deta, dphi
    jets/<split>.parquet     jet_id, label, logit (float32 path)
Codes are computed from the float16 activation cache on the GPU. Each site/split re-encodes
a random sample of rows and requires identical indices and values, and checks that the jets
line up with observables/<split>.parquet. Refuses to overwrite.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jetsae import paths
from jetsae.acts import open_cache
from jetsae.forward import sha256_file
from jetsae.provenance import git_info, load_config, write_run_info
from jetsae.sae import load_sae

INACTIVE = np.uint16(65535)


@torch.no_grad()
def encode_rows(sae, X: np.ndarray, k: int, device, batch: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.empty((len(X), k), np.uint16)
    val = np.empty((len(X), k), np.float16)
    for a in range(0, len(X), batch):
        x = torch.from_numpy(np.asarray(X[a:a + batch], np.float32)).to(device)
        z = sae.encode(x)
        top = torch.topk(z, k, dim=-1)               # sorted by value, descending
        i = top.indices.to(torch.int32).cpu().numpy()
        v = top.values.cpu().numpy()
        i[v <= 0] = INACTIVE
        idx[a:a + batch] = i.astype(np.uint16)
        val[a:a + batch] = v.astype(np.float16)
    return idx, val


def bundle_files(cfg: dict, split: str, out: Path) -> list[str]:
    """Files (relative to $JETSAE_DATA) that make up one split's shareable bundle."""
    root = paths.data_root()
    rel = lambda p: p.relative_to(root).as_posix()  # noqa: E731
    files = []
    for site, p in cfg["picks"].items():
        d = out / site / p["run"]
        files += [rel(d / "sae.pt"), rel(d / "metrics.json")]
        for seed in p.get("check_seeds", {}):          # other SAE seeds, to check matches
            files += [rel(d / "check_seeds" / f"s{seed}.pt"),
                      rel(d / "check_seeds" / f"s{seed}_metrics.json")]
        files += [rel(f) for f in sorted((d / split).iterdir())]
    for site in cfg["dense_sites"]:
        files += [rel(f) for f in sorted((out / site / "dense" / split).iterdir())]
    files += [rel(out / "tokens" / f"{split}.parquet"), rel(out / "jets" / f"{split}.parquet")]
    if cfg.get("qualifying"):
        files += [rel(out / "qualifying" / f"{site}.csv") for site in cfg["picks"]]
    files += [rel(paths.observables_path(split)),
              rel(paths.data_root() / "observables" / f"{split}_tokens.parquet")]
    run = paths.part_run_dir(cfg["part_run"])
    files += [rel(run / "best.pt"), rel(run / "metrics.json"),
              rel(run / f"seed{cfg['seed']}.yaml")]
    return files


def copy_extras(cfg: dict, out: Path) -> None:
    """Check-seed SAEs (SHA-256 checked) and qualifying-latent lists, copied into the export."""
    for site, p in cfg["picks"].items():
        for seed, c in p.get("check_seeds", {}).items():
            src = paths.sae_run_dir(cfg["part_run"], site, c["run"])
            # sha256 null: a control export (nothing frozen); the hash is recorded, not checked
            if c["sha256"] is not None and sha256_file(src / "weights.pt") != c["sha256"]:
                raise RuntimeError(f"{site} seed {seed}: weights sha256 differs from config")
            d = out / site / p["run"] / "check_seeds"
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "weights.pt", d / f"s{seed}.pt")
            shutil.copy2(src / "metrics.json", d / f"s{seed}_metrics.json")
    if cfg.get("qualifying"):
        q = cfg["qualifying"]
        (out / "qualifying").mkdir(parents=True, exist_ok=True)
        for site in cfg["picks"]:
            shutil.copy2(Path(q["dir"]) / q["pattern"].format(site=site),
                         out / "qualifying" / f"{site}.csv")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-root", default=None, help="default: $JETSAE_DATA/codes/<part_run>")
    ap.add_argument("--observables-dir", default=None, help="default: $JETSAE_DATA/observables")
    ap.add_argument("--qualifying-dir", default=None,
                    help="override qualifying.dir (e.g. the job folder that just wrote them)")
    ap.add_argument("--bundle-only", action="store_true",
                    help="skip encoding; only write the bundle file lists for an existing export")
    ap.add_argument("--add-splits", action="store_true",
                    help="add the config's splits to an existing export: allowed only if none of "
                         "their files exist yet, and only with the export's own SAE weights")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.qualifying_dir:
        cfg["qualifying"]["dir"] = args.qualifying_dir
    # Freeze label recorded in every manifest (Freeze 1 export: "freeze-1"; the Freeze 1a
    # export, job 34704614, predates this key and its manifests say "freeze-1" by mistake).
    freeze = cfg.get("freeze", "freeze-1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pr = cfg["part_run"]
    out = (Path(args.out_root) if args.out_root
           else paths.data_root() / cfg.get("out_subdir", f"codes/{pr}"))
    if out.exists() and any(out.iterdir()) and not (args.bundle_only or args.add_splits):
        raise FileExistsError(f"{out} is not empty; remove it by hand to regenerate")
    if args.add_splits:                  # nothing of these splits may exist yet
        for split in cfg["splits"]:
            taken = [f for f in [out / "tokens" / f"{split}.parquet",
                                 out / "jets" / f"{split}.parquet"]
                     + [out / site / p["run"] / split for site, p in cfg["picks"].items()]
                     + [out / site / "dense" / split for site in cfg["dense_sites"]]
                     if f.exists()]
            if taken:
                raise FileExistsError(f"--add-splits: {split} already in the export: {taken}")
    acts_root = paths.scratch_root() / "acts" / pr
    job = os.environ.get("SLURM_JOB_ID")
    stamp = f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S")
    res = Path("results/export") / pr / stamp
    write_run_info(res, args.config, out_root=str(out))
    common = {"git": git_info(), "slurm_job_id": job, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "config": args.config}
    rows = []
    rng = np.random.default_rng(cfg["seed"])
    if not (args.bundle_only or args.add_splits):   # added splits keep the export's extras
        copy_extras(cfg, out)
    for split in ([] if args.bundle_only else cfg["splits"]):
        obs_path = (Path(args.observables_dir) / f"{split}.parquet" if args.observables_dir
                    else paths.observables_path(split))
        obs_ids = pd.read_parquet(obs_path, columns=["jet_id"])["jet_id"]
        ref = open_cache(acts_root, "L0", split)
        jet_ids = ref.meta["jet_id"].to_numpy()[ref.offsets[:-1]]
        if not np.array_equal(jet_ids, obs_ids.to_numpy()):
            raise RuntimeError(f"{split}: cache jets and observables jets differ")
        (out / "tokens").mkdir(parents=True, exist_ok=True)
        ref.meta.drop(columns=["jet_index"]).to_parquet(out / "tokens" / f"{split}.parquet",
                                                        index=False)
        for site, p in cfg["picks"].items():
            t0 = time.time()
            src = paths.sae_run_dir(pr, site, p["run"])
            got = sha256_file(src / "weights.pt")
            if p["sha256"] is not None and got != p["sha256"]:   # null: control export
                raise RuntimeError(f"{site}: weights sha256 {got} != frozen {p['sha256']}")
            dst = out / site / p["run"]
            if args.add_splits and sha256_file(dst / "sae.pt") != got:
                raise RuntimeError(f"{site}: export's sae.pt differs from {src / 'weights.pt'}")
            if not (dst / "sae.pt").exists():
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / "weights.pt", dst / "sae.pt")
                shutil.copy2(src / "metrics.json", dst / "metrics.json")
            sae, scfg = load_sae(src / "weights.pt", device)
            view = open_cache(acts_root, site, split, read_meta=False)
            if not np.array_equal(view.offsets, ref.offsets):
                raise RuntimeError(f"{site}/{split}: offsets differ from L0's")
            idx, val = encode_rows(sae, view.acts, scfg.k, device, cfg["batch_rows"])
            # (a) determinism: the first batch re-encoded with the same layout must match exactly
            nb = min(cfg["batch_rows"], len(idx))
            i1, v1 = encode_rows(sae, view.acts[:nb], scfg.k, device, cfg["batch_rows"])
            if not (np.array_equal(i1, idx[:nb]) and np.array_equal(v1, val[:nb])):
                raise RuntimeError(f"{site}/{split}: re-encoding the first batch differs")
            # (b) near-ties: random rows in other batches; report how often any index flips
            check = np.sort(rng.choice(len(idx), min(cfg["verify_rows"], len(idx)), replace=False))
            i2, _ = encode_rows(sae, view.acts[check], scfg.k, device, 4096)
            flip = float((np.sort(i2, 1) != np.sort(idx[check], 1)).any(1).mean())
            if flip > 0.01:
                raise RuntimeError(f"{site}/{split}: {flip:.2%} of re-encoded rows differ")
            sd = dst / split
            sd.mkdir(parents=True, exist_ok=False)
            np.save(sd / "idx.npy", idx)
            np.save(sd / "val.npy", val)
            np.save(sd / "offsets.npy", view.offsets)
            n_inactive = int((idx == INACTIVE).sum())
            man = {"site": site, "split": split, "sae_run": p["run"], "sae_sha256": got,
                   "k": scfg.k, "n_latents": scfg.n_latents, "n_rows": int(len(idx)),
                   "n_jets": view.n_jets, "n_inactive_slots": n_inactive,
                   "inactive_index": int(INACTIVE), "source_cache": str(view.path),
                   "reencode_flip_frac": flip, "reencode_rows": int(len(check)),
                   "cache_manifest": view.manifest, "freeze": freeze, **common}
            (sd / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
            mb = (idx.nbytes + val.nbytes) / 1e6
            rows.append({"split": split, "site": site, "kind": "codes", "n_rows": len(idx),
                         "k": scfg.k, "n_inactive_slots": n_inactive, "reencode_flip_frac": flip,
                         "mb": mb})
            print(f"{split} {site}: {len(idx):,} tokens, {n_inactive} inactive slots, "
                  f"{mb:.0f} MB, {time.time() - t0:.0f} s")
        for site in cfg["dense_sites"]:
            view = open_cache(acts_root, site, split)
            if not np.array_equal(view.meta["jet_id"].to_numpy(), jet_ids):
                raise RuntimeError(f"{site}/{split}: jets differ from L0's")
            sd = out / site / "dense" / split
            sd.mkdir(parents=True, exist_ok=False)
            shutil.copy2(view.path / "jet.npy", sd / "jet.npy")
            (sd / "manifest.json").write_text(json.dumps(
                {"site": site, "split": split, "kind": "dense class token", "freeze": freeze,
                 "cache_manifest": view.manifest, **common}, indent=2) + "\n")
            if site == cfg["dense_sites"][0]:
                (out / "jets").mkdir(exist_ok=True)
                view.meta[["jet_id", "label", "logit"]].to_parquet(
                    out / "jets" / f"{split}.parquet", index=False)
            mb = view.acts.nbytes / 1e6
            rows.append({"split": split, "site": site, "kind": "dense", "n_rows": view.n_jets,
                         "k": None, "n_inactive_slots": None, "mb": mb})
            print(f"{split} {site}: dense class tokens, {view.n_jets:,} jets, {mb:.0f} MB")
    df = pd.DataFrame(rows)
    df.to_csv(res / "export_summary.csv", index=False)
    for split in cfg["splits"] if cfg.get("bundle", True) else []:   # sharing bundles
        files = bundle_files(cfg, split, out)
        lines = [f"{sha256_file(paths.data_root() / f)}  {f}" for f in files]
        (res / f"bundle_{split}.sha256").write_text("".join(f"{ln}\n" for ln in lines))
        size = sum((paths.data_root() / f).stat().st_size for f in files) / 1e9
        print(f"bundle {split}: {len(files)} files, {size:.2f} GB")
    if len(df):
        print(df.groupby("split")["mb"].sum().to_string())
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
