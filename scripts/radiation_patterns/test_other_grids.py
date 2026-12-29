"""Tests of the 12x12, 15x15, 35x35 and 45x45 selection and launcher options (synthetic files, no MATLAB needed)."""
import csv

import numpy as np
import pytest
import run_patterns_25x25 as r
import scipy.io as sio
import select_single_band_other_grids as s


def antenna(path, seed, resonances=1):
    p = (np.random.default_rng(seed).random((12, 12)) < 0.5).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(path, {"patch_pattern": p, "S11_dB": np.full(201, -1.0 - seed), "resonant_freqs": np.full(resonances, 3.0)})
    return p


def row(p, idx, seed, cls="single_band", split="train", dup=False):
    return dict(sample_idx=idx, pattern_sha1=s.fingerprint(p), min_db=-1.0 - seed, cls=cls, split=split, dup_dropped=dup)


def test_antennas_are_found_by_their_pixels_not_by_their_number(tmp_path):
    # the processed number (5, 9) differs from the position of the raw file, as for 15x15
    a, b = antenna(tmp_path / "Mat_Files/Antenna_Seed_1.mat", 1), antenna(tmp_path / "Mat_Files/Antenna_Seed_2.mat", 2)
    got = s.match(tmp_path, r.list_files(tmp_path), [row(b, 5, 2, split="test"), row(a, 9, 1, split="")], workers=1)
    assert [(x["sample_idx"], x["file"], x["split"]) for x in got] == [
        (5, "Mat_Files/Antenna_Seed_2.mat", "test"), (9, "Mat_Files/Antenna_Seed_1.mat", "train")]


def test_only_single_band_antennas_without_duplicates_are_kept(tmp_path):
    ps = [antenna(tmp_path / f"Mat_Files/Antenna_Seed_{i}.mat", i) for i in range(4)]
    rows = [row(ps[0], 0, 0), row(ps[1], 1, 1, cls="non_functioning"), row(ps[2], 2, 2, dup=True), row(ps[3], 3, 3)]
    assert [x["sample_idx"] for x in s.match(tmp_path, r.list_files(tmp_path), rows, workers=1)] == [0, 3]


def test_an_antenna_with_two_saved_resonances_is_left_out(tmp_path):
    p, q = antenna(tmp_path / "Mat_Files/a.mat", 1, resonances=2), antenna(tmp_path / "Mat_Files/b.mat", 2)
    assert [x["sample_idx"] for x in s.match(tmp_path, r.list_files(tmp_path), [row(p, 0, 1), row(q, 1, 2)], workers=1)] == [1]


def test_a_missing_antenna_or_a_wrong_curve_stops_the_selection(tmp_path):
    p = antenna(tmp_path / "Mat_Files/a.mat", 1)
    with pytest.raises(SystemExit, match="not found"):
        s.match(tmp_path, r.list_files(tmp_path), [row(1 - p, 0, 1)], workers=1)
    with pytest.raises(SystemExit, match="S11"):
        s.match(tmp_path, r.list_files(tmp_path), [row(p, 0, 7)], workers=1)


def test_files_directly_under_mat_files_are_listed(tmp_path):
    antenna(tmp_path / "Mat_Files/Antenna_Seed_1.mat", 1)
    antenna(tmp_path / "Batch-0/Mat_Files/Antenna_Seed_2.mat", 2)
    assert r.list_files(tmp_path) == ["Batch-0/Mat_Files/Antenna_Seed_2.mat", "Mat_Files/Antenna_Seed_1.mat"]


def test_other_grids_accept_processed_numbers_but_not_unknown_files(tmp_path):
    p = tmp_path / "selection.csv"
    with open(p, "w", newline="") as f:
        csv.writer(f).writerows([("sample_idx", "file", "cls"), (7, "b.mat", "single_band")])
    assert r.read_selection(p, ["a.mat", "b.mat"], numbered_by_position=False) == [(7, "b.mat")]
    with pytest.raises(SystemExit):
        r.read_selection(p, ["a.mat", "c.mat"], numbered_by_position=False)
    with pytest.raises(SystemExit):
        r.read_selection(p, ["a.mat", "b.mat"])
