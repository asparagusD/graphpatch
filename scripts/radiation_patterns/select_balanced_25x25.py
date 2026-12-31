#!/usr/bin/env python3
"""Select a balanced set of 25x25 air antennas for radiation patterns: half single band, half non-functioning.

    export/.venv/Scripts/python.exe scripts/radiation_patterns/select_balanced_25x25.py --per-class 7500 --out <selection.csv>

With --all-single-band <indices.json> it selects every single-band antenna of the training split instead (used with
--exclude for the antennas that have no pattern yet).

Classes from the saved S11 curve, as in Chunk 51:
  single_band       min S11 < -10 dB, exactly one band (prominence >= 3 dB, >= 150 MHz apart), and one saved resonance
  non_functioning   min S11 >= -10 dB; antennas whose lowest S11 is at 1 or 4 GHz are left out, because they may
                    resonate just outside the sweep
sample_idx is the 25x25 graph number (sample_<i>.pt). The rows are in random order. Needs NumPy and SciPy.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import find_peaks

from run_patterns_25x25 import DATA, list_files

SEED = 5800


def classify(y, n_saved):
    y = np.asarray(y, dtype=float).ravel()
    if y.min() < -10:
        bands = len(find_peaks(-y, height=10, prominence=3, distance=10)[0])
        return "single_band" if bands == 1 and n_saved == 1 else None
    return "non_functioning" if n_saved == 0 and y.argmin() not in (0, y.size - 1) else None


def select(cls, per_class, seed):
    rng = np.random.default_rng(seed)
    picks = []
    for c in ("single_band", "non_functioning"):
        pool = np.flatnonzero(cls == c)
        if len(pool) < per_class:
            raise SystemExit(f"STOP: only {len(pool)} {c} antennas")
        picks.append(rng.choice(pool, per_class, replace=False))
    return rng.permutation(np.concatenate(picks))


def split_ids(split, part):
    """25x25 antenna numbers of one part of indices.json, which holds [grid, number] pairs."""
    return [int(i) for g, i in split[part] if int(g) == 25]


def all_single_band(cls, ids, seed):
    ids = np.array(ids)
    return np.random.default_rng(seed).permutation(np.sort(ids[cls[ids] == "single_band"]))


def selected_ids(selections):
    """Antennas of earlier selection CSVs."""
    ids = set()
    for path in selections:
        with open(path, newline="") as f:
            ids |= {int(r["sample_idx"]) for r in csv.DictReader(f)}
    return ids


def read(root, names):
    out = []
    for n in names:
        m = sio.loadmat(f"{root}/{n}", variable_names=["S11_dB", "resonant_freqs"])
        out.append(classify(m["S11_dB"], m["resonant_freqs"].size))
    return out


def classes(root, files, skip, workers=8):
    """Class of every antenna; those in skip get None and their files are not opened."""
    ids = [i for i in range(len(files)) if i not in skip]
    out = np.full(len(files), None, dtype=object)
    with ProcessPoolExecutor(workers) as ex:
        parts = ex.map(partial(read, root), [[files[i] for i in ids[k:k + 500]] for k in range(0, len(ids), 500)])
        out[ids] = [c for p in parts for c in p]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=7500)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--exclude", nargs="*", default=[], help="earlier selection CSVs whose antennas must not be selected again")
    ap.add_argument("--all-single-band", metavar="INDICES_JSON", help="every single-band antenna of the training split in this file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"STOP: {out} already exists")
    files = list_files(a.data)
    cls = classes(a.data, files, selected_ids(a.exclude))
    if a.all_single_band:
        idx = all_single_band(cls, split_ids(json.loads(Path(a.all_single_band).read_text()), "train"), SEED)
    else:
        idx = select(cls, a.per_class, SEED)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_idx", "file", "cls"])
        w.writerows([int(i), files[i], cls[i]] for i in idx)
    print(f"available: {(cls == 'single_band').sum():,} single band, {(cls == 'non_functioning').sum():,} non-functioning | "
          f"selected {len(idx):,} ({(cls[idx] == 'single_band').mean():.0%} single band) -> {out}")


if __name__ == "__main__":
    main()
