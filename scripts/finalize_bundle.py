"""Finish a staged sharing bundle on the laptop: verify checksums, write SHA256SUMS + README.

Usage: python scripts/finalize_bundle.py --dest data/share/<bundle> --manifest
           results/export/part_seed0/job<ID>/bundle_<split>.sha256 --split discovery

The bundle's files are first copied from Bouchet into --dest with their $JETSAE_DATA-relative
paths (a tar stream; see docs/PIPELINE.md "Sparse-code export"). This script checks every
file against the manifest made on Bouchet, fails on any missing or mismatched file, and
writes SHA256SUMS and README.md into --dest.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jetsae.forward import sha256_file

README = """# ParT SAE project: shared bundle ({split}, ParT seed 0, {freeze})

Made by `scripts/export_codes.py` on Bouchet (SLURM {job}) and staged with
`scripts/finalize_bundle.py`. Everything here is described in the repo's
`docs/PIPELINE.md` (sections "Sparse-code export", "Observables", "Activation cache") and
frozen in `docs/DECISIONS.md` ("{freeze_entry}"). Check the files with `sha256sum -c SHA256SUMS`.

Unpack so that the folders below sit under your `$JETSAE_DATA`:

- `{codes}/<site>/<sae_run>/`: the frozen SAE (`sae.pt`, load with
  `jetsae.sae.load_sae`), its metrics, `check_seeds/s1.pt`, `s2.pt` (the same configuration
  with SAE seeds 1 and 2, for checking matches), and `{split}/idx.npy`, `val.npy` (k = 8 active
  latents per particle token, by value; index 65535 = inactive slot), `offsets.npy` (tokens of
  jet i are rows offsets[i]:offsets[i+1], in p_T order) and `manifest.json`. Sites L0-L4.
- `{codes}/qualifying/<site>.csv`: every alive latent of the frozen SAE with its best
  partner in seeds 1 and 2 (decoder cosine, activation correlation) and `qualifies`: the
  single-latent rule (cosine ≥ 0.9 and correlation ≥ 0.7 in both other seeds). Only
  qualifying latents support single-latent claims; all others, group-level claims only.
- `{codes}/Cls0|Cls1/dense/{split}/jet.npy`: dense class-token activations
  (float16, one row per jet). There are no SAEs at the class-token sites.
- `{codes}/tokens/{split}.parquet`: per-token jet_id, p_T rank and kinematics
  (nuisances via `jetsae.tokens`); `{codes}/jets/{split}.parquet`: jet_id, label,
  ParT logit.
- `observables/{split}.parquet` and `{split}_tokens.parquet`: the frozen observables.
- `runs/part/part_seed0/`: the primary ParT checkpoint (best.pt), its config and metrics.

Rules: never re-encode codes (CPU and GPU top-k differ on near-ties; use these). Since the
`freeze-1` tag, latent-observable analysis is allowed on `discovery` only; `validation`
and `causal` are shared at their own freezes.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--codes", default="codes/part_seed0", help="codes folder in the bundle")
    ap.add_argument("--freeze", default="Freeze 1", help="e.g. 'Freeze 1a'")
    ap.add_argument("--freeze-entry", default="Freeze 1")
    args = ap.parse_args()
    dest = Path(args.dest)
    entries = [line.split(maxsplit=1) for line in Path(args.manifest).read_text().splitlines()
               if line.strip()]
    bad = []
    for digest, rel in entries:
        f = dest / rel
        if not f.exists():
            bad.append(f"missing {rel}")
        elif sha256_file(f) != digest:
            bad.append(f"checksum mismatch {rel}")
    if bad:
        print("\n".join(bad))
        return 1
    (dest / "SHA256SUMS").write_text("".join(f"{d}  {r}\n" for d, r in entries))
    job = Path(args.manifest).parent.name
    (dest / "README.md").write_text(README.format(split=args.split, job=job, codes=args.codes,
                                                  freeze=args.freeze,
                                                  freeze_entry=args.freeze_entry),
                                    encoding="utf-8")
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"{len(entries)} files verified; bundle {dest} is {size / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
