"""B4 step 1: attribution of the score to every SAE latent at L0-L4 (gradient × contribution,
summed over a jet's particles), with the SAE error and the decoder bias as their own terms.
Plan approved Dec 2, 2026. Discovery only.

For the trained ParT (part_seed0, Freeze 1a SAEs) on half A (selection) and half B (to check that
the ranking carries over), plus SAE seeds 1 and 2 at L3/L4 on half A (cross-seed partners); for the
random-weight ParT (its own SAEs) on half A. Per site, class and latent: mean attribution, mean
|attribution| (over jets), attribution per firing, firing rate, mean activation. The top latents
per site and class (primary ranking: mean |attribution| on half A) go to ``top_latents.csv`` and
are what ``scripts/b4_effects.py`` switches off on half B.

Usage: python scripts/b4_attribution.py --config configs/bottomup/b4.yaml [--run-id ID]
           [--n-jets N] (CPU smoke) [--skip-random]
Outputs: results/bottomup/<part_run>/discovery/b4_attr/<run-id>/.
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

from jetsae import paths  # noqa: E402
from jetsae.analysis_data import sae_run_dir  # noqa: E402
from jetsae.attribution import AttributionAccumulator, site_gradients, token_attribution  # noqa: E402
from jetsae.bottomup import load_half  # noqa: E402
from jetsae.forward import load_part, set_fp32_precision  # noqa: E402
from jetsae.provenance import load_config, write_run_info  # noqa: E402
from jetsae.sae import load_sae  # noqa: E402
from jetsae.train import Tensors  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_saes(sites, root=None, seed_sites=(), device="cpu") -> dict:
    """{key: sae}: key = site for seed 0, f'{site}/s{k}' for check seeds k = 1, 2."""
    out = {}
    for s in sites:
        d = sae_run_dir(s, root)
        out[s] = load_sae(d / "sae.pt", device=device)[0].eval()
        if s in seed_sites:
            for k in (1, 2):
                out[f"{s}/s{k}"] = load_sae(d / "check_seeds" / f"s{k}.pt", device=device)[0].eval()
    return out


def attribute(model, data, saes: dict, sites, bs, device):
    """One pass over the jets: AttributionAccumulator over the keys of saes, and the mean
    score per class (a sanity check against the cached logits)."""
    acc = AttributionAccumulator({k: s.W_dec.shape[1] for k, s in saes.items()})
    n = len(data)
    ssum = {0: 0.0, 1: 0.0}
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n), device=device)
        feats, vecs, mask, _ = data.batch(idx)
        acts, grads, score = site_gradients(model, feats, vecs, mask, sites)
        with torch.no_grad():
            for c in (0, 1):
                ssum[c] += float(score[data.label[idx] == c].sum())
            counts = mask.sum(1)
            jet = torch.repeat_interleave(torch.arange(len(idx), device=device), counts)
            lab = data.label[idx]
            for key, sae in saes.items():
                site = key.split("/")[0]
                t = token_attribution(sae, acts[site][mask], grads[site][mask])
                acc.add(key, t, jet, len(idx), lab, lab[jet])
    lab = data.label.cpu().numpy()
    return acc, {c: ssum[c] / max((lab == c).sum(), 1) for c in (0, 1)}


def top_table(lat: pd.DataFrame, key: str, n: int) -> pd.DataFrame:
    rows = []
    for (site, cname), g in lat[lat.key == key].groupby(["site", "class"]):
        g = g[g.rate > 0]
        for rank_by, col in (("mean_abs_attr", g.mean_abs_attr), ("abs_mean_attr",
                                                                   g.mean_attr.abs())):
            o = g.assign(score=col).sort_values("score", ascending=False).head(n)
            for r, row in enumerate(o.itertuples(), 1):
                rows.append({"key": key, "site": site, "class": cname, "ranking": rank_by,
                             "rank": r, "latent": int(row.latent), "mean_attr": row.mean_attr,
                             "mean_abs_attr": row.mean_abs_attr,
                             "attr_per_firing": row.attr_per_firing, "rate": row.rate})
    return pd.DataFrame(rows)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-jets", type=int, default=None, help="CPU smoke: first N discovery jets")
    ap.add_argument("--skip-random", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ac = cfg["attribution"]
    job = os.environ.get("SLURM_JOB_ID")
    run_id = args.run_id or (f"job{job}" if job else time.strftime("local-%Y%m%d-%H%M%S"))
    out = Path("results/bottomup") / cfg["part_run"] / "discovery" / "b4_attr" / run_id
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32 = set_fp32_precision()
    t0 = time.time()
    A = load_half("A", cfg["props"], n_jets=args.n_jets)
    B = load_half("B", cfg["props"], n_jets=args.n_jets)
    model, part_info = load_part(cfg["part_run"], device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    write_run_info(out, args.config, label="B4 attribution (discovery)", split="discovery",
                   part=part_info, device=str(device), gpu=gpu, forward=fp32, half_a=A.info,
                   half_b=B.info, smoke_n_jets=args.n_jets)
    log(f"B4 attribution on {gpu}: half A {A.info['n_jets']:,} jets (hash checked "
        f"{A.info['half_a_hash_checked']}), half B {B.info['n_jets']:,}")
    sites = ac["sites"]
    lat_tabs, term_tabs = [], []

    def run(tag, mdl, half, saes, use_keys):
        data = Tensors.from_arrays(half.jets, device)
        ta = time.time()
        acc, mscore = attribute(mdl, data, {k: saes[k] for k in use_keys}, sites,
                                cfg["grad_batch_size"], device)
        lt = acc.latent_table().rename(columns={"site": "key"})
        lt.insert(0, "site", lt.key.str.split("/").str[0])
        lt.insert(0, "half", half.name)
        lt.insert(0, "model", tag)
        tt = acc.terms_table().rename(columns={"site": "key"})
        tt.insert(0, "half", half.name)
        tt.insert(0, "model", tag)
        tt["mean_score"] = tt["class"].map({"top": mscore[1], "qcd": mscore[0]})
        lat_tabs.append(lt)
        term_tabs.append(tt)
        log(f"  {tag} half {half.name}: {len(data):,} jets in {time.time() - ta:.0f} s; max "
            f"additivity error {tt.max_rel_additivity_error.max():.1e}")
        del data

    saes = load_saes(sites, None, ac["seed_sites"], device)
    run("part_seed0", model, A, saes, list(saes))
    run("part_seed0", model, B, saes, sites)
    if not args.skip_random:
        rmodel, rinfo = load_part(cfg["random_part_run"], which=cfg["random_part_which"],
                                  device=device)
        for p in rmodel.parameters():
            p.requires_grad_(False)
        rsaes = load_saes(sites, paths.data_root() / cfg["random_codes_subdir"], (), device)
        run("part_random_s0", rmodel, A, rsaes, sites)
        write_run_info(out / "random_part", args.config, part=rinfo)

    lat = pd.concat(lat_tabs, ignore_index=True)
    lat.to_csv(out / "attr_latents.csv.gz", index=False, float_format="%.6g")
    terms = pd.concat(term_tabs, ignore_index=True)
    terms.to_csv(out / "attr_terms.csv", index=False, float_format="%.6g")
    if terms.max_rel_additivity_error.max() > 1e-3:
        raise RuntimeError("attribution terms do not add up to gradient × activation")
    tops = []
    for tag in lat.model.unique():
        sub = lat[(lat.model == tag) & (lat.half == "A")]
        for key in sub.key.unique():
            t = top_table(sub, key, ac["n_top_saved"])
            t.insert(0, "model", tag)
            tops.append(t)
    pd.concat(tops, ignore_index=True).to_csv(out / "top_latents.csv", index=False,
                                              float_format="%.6g")
    # pooled half-A mean activation per latent (for mean ablation in b4_effects)
    pooled = {}
    for (tag, key), g in lat[lat.half == "A"].groupby(["model", "key"]):
        tt = terms[(terms.model == tag) & (terms.half == "A") & (terms.key == key)]
        ntok = tt.set_index("class").n_tokens
        m = sum(g[g["class"] == c].sort_values("latent").mean_z.to_numpy() * ntok[c]
                for c in ("top", "qcd")) / ntok.sum()
        pooled[f"{tag}__{key.replace('/', '_')}"] = m
    np.savez(out / "mean_z_halfA.npz", **pooled)
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
