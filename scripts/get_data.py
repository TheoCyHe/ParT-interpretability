"""Download TopLandscape into $JETSAE_DATA/raw, verify its md5 and extract it.

Usage: python scripts/get_data.py --config configs/data/toplandscape.yaml

Idempotent: a verified archive is not downloaded again, and extraction is skipped when all
expected files exist. Never overwrites or deletes anything in $JETSAE_DATA/raw; on an md5
mismatch it stops and leaves the file for inspection. The archive is kept after extraction.
"""

from __future__ import annotations

import argparse
import sys
import time

from jetsae import paths
from jetsae.provenance import load_config, write_run_info
from jetsae.rawdata import download, extract, md5sum


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    raw = paths.raw_root()
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / cfg["archive"]
    print(f"raw dir: {raw}")

    if archive.exists():
        print(f"archive exists: {archive} ({archive.stat().st_size} bytes); checking md5")
    else:
        t0 = time.time()
        print(f"downloading {cfg['url']}")
        download(cfg["url"], archive)
        print(f"downloaded {archive.stat().st_size} bytes in {time.time() - t0:.0f} s")

    t0 = time.time()
    got = md5sum(archive)
    print(f"md5 {got} (expected {cfg['md5']}, {time.time() - t0:.0f} s)")
    if got != cfg["md5"]:
        print("ERROR: md5 mismatch; leaving the file in place for inspection", file=sys.stderr)
        return 1
    if archive.stat().st_size != cfg["size_bytes"]:
        print(f"WARNING: size {archive.stat().st_size} != expected {cfg['size_bytes']}")

    expected = {k: raw / v for k, v in cfg["files"].items()}
    if all(p.exists() for p in expected.values()):
        print("all expected files exist; skipping extraction")
        members = None
    else:
        t0 = time.time()
        members = extract(archive, raw)
        print(f"extracted {len(members)} members in {time.time() - t0:.0f} s:")
        for m in members:
            print("  ", m)
    missing = [str(p) for p in expected.values() if not p.exists()]
    if missing:
        print(f"ERROR: expected files missing after extraction: {missing}", file=sys.stderr)
        return 1
    sizes = {k: p.stat().st_size for k, p in expected.items()}
    for k, s in sizes.items():
        print(f"{k:6s} {expected[k]}  {s / 2**20:.0f} MiB")

    info_dir = paths.data_root() / "runs" / "data" / cfg["name"]
    write_run_info(info_dir, args.config, md5=got, file_sizes=sizes, members=members)
    print(f"run info: {info_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
