#!/usr/bin/env python3
"""Select the single-band air antennas of 12x12, 15x15, 35x35 or 45x45 for radiation patterns.

    python scripts/radiation_patterns/select_single_band_other_grids.py --source 35x35_extra --out <selection.csv>

The antennas, their classes and their split come from the Chunk 51 manifest (webapp_private/, local only), so S11 and
radiation use the same split. Single-band antennas that Chunk 51 left out only to keep its sets balanced are added to
the training split. Every antenna is found by its pixels (SHA-1) and checked against its saved lowest S11, so
sample_idx is the processed graph number even where the raw files are numbered differently. The rows are in random
order. Needs pandas, NumPy and SciPy.
"""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import scipy.io as sio

from run_patterns_25x25 import list_files

ROOT = Path(__file__).resolve().parents[2]
DATA = r"H:\antenna_dataset\fine-tuning dataset"
MANIFEST = ROOT / "webapp_private" / "artifacts" / "ch51_manifest.parquet"
SOURCES = ("12x12", "15x15", "35x35", "35x35_extra", "45x45")
SEED = 6500


def fingerprint(pattern):
    return hashlib.sha1(np.asarray(pattern).astype(np.uint8).tobytes()).hexdigest()


def read(root, names):
    out = []
    for n in names:
        m = sio.loadmat(f"{root}/{n}", variable_names=["patch_pattern", "S11_dB", "resonant_freqs"])
        out.append((fingerprint(m["patch_pattern"]), float(m["S11_dB"].min()), m["resonant_freqs"].size))
    return out


def match(root, files, rows, workers=8):
    """Selection rows for the wanted manifest rows, each with the raw file that has the same pixels."""
    with ProcessPoolExecutor(workers) as ex:
        info = [x for part in ex.map(partial(read, root), [files[i:i + 250] for i in range(0, len(files), 250)]) for x in part]
    where = {}
    for f, (sha, lowest, n) in zip(files, info):
        where.setdefault(sha, (f, lowest, n))
    out = []
    for r in rows:
        if r["cls"] != "single_band" or r["dup_dropped"]:
            continue
        if r["pattern_sha1"] not in where:
            raise SystemExit(f"STOP: antenna {r['sample_idx']} not found among the raw files")
        f, lowest, n = where[r["pattern_sha1"]]
        if abs(lowest - r["min_db"]) > 1e-3:
            raise SystemExit(f"STOP: the S11 of {f} differs from the manifest")
        if n == 1:
            out.append(dict(sample_idx=int(r["sample_idx"]), file=f, cls="single_band", split=r["split"] or "train"))
    return out


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=SOURCES, required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"STOP: {out} already exists")
    m = pd.read_parquet(a.manifest)
    m = m[m.source == a.source]
    root = f"{a.data}/{a.source}"
    rows = match(root, list_files(root), m.to_dict("records"))
    rows = [rows[i] for i in np.random.default_rng(SEED).permutation(len(rows))]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, ["sample_idx", "file", "cls", "split"])
        w.writeheader()
        w.writerows(rows)
    n = {k: sum(r["split"] == k for r in rows) for k in ("train", "val", "test")}
    print(f"{a.source}: {(m.cls == 'single_band').sum():,} single band in the manifest | selected {len(rows):,} {n} -> {out}")


if __name__ == "__main__":
    main()
