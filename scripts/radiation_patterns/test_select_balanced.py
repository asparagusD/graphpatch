"""Tests of the balanced selection (synthetic curves, no dataset needed)."""
import numpy as np
import pytest
import scipy.io as sio
import select_balanced_25x25 as s


def curve(*dips):
    y = np.full(201, -1.0)
    for i, depth in dips:
        for k in range(-4, 5):
            if 0 <= i + k < 201:
                y[i + k] = min(y[i + k], depth * (1 - abs(k) / 5))
    return y


def test_classes():
    assert s.classify(curve((100, -20)), 1) == "single_band"
    assert s.classify(curve((60, -20), (140, -15)), 2) is None        # dual band
    assert s.classify(curve((100, -20)), 2) is None                   # the file lists two resonances
    assert s.classify(curve((100, -8)), 0) == "non_functioning"
    assert s.classify(curve((200, -8)), 0) is None                    # lowest S11 at the sweep edge
    assert s.classify(curve((200, -20)), 0) is None                   # below -10 dB only at the edge


def test_selection_is_balanced_repeatable_and_mixed():
    cls = np.array(["single_band", "non_functioning", None], dtype=object)[np.arange(900) % 3]
    a, b = s.select(cls, 100, 1), s.select(cls, 100, 1)
    assert (a == b).all() and len(set(a)) == 200
    assert sum(cls[a] == "single_band") == 100 and sum(cls[a] == "non_functioning") == 100
    assert 30 < sum(cls[a[:100]] == "single_band") < 70               # shuffled, so a partial run is usable too


def test_excluded_antennas_are_never_selected_again(tmp_path):
    p = tmp_path / "selection.csv"
    p.write_text("sample_idx,file,cls\n0,a.mat,single_band\n1,b.mat,non_functioning\n")
    cls = np.array(["single_band", "non_functioning"], dtype=object)[np.arange(20) % 2]
    assert s.selected_ids([p]) == {0, 1}
    left = cls.copy()
    left[list(s.selected_ids([p]))] = None
    assert not {0, 1} & set(s.select(left, 9, 1))


def test_all_single_band_of_one_split():
    cls = np.array(["single_band", "non_functioning", None], dtype=object)[np.arange(30) % 3]
    split = {"train": [[25, i] for i in range(20)] + [[12, 21]], "val": [[25, i] for i in range(20, 30)]}
    got = s.all_single_band(cls, s.split_ids(split, "train"), 1)
    assert sorted(got) == [0, 3, 6, 9, 12, 15, 18]                    # 21 is a 12x12 number, 24 and 27 are validation antennas
    assert (got == s.all_single_band(cls, s.split_ids(split, "train"), 1)).all() and list(got) != sorted(got)


def test_a_damaged_file_stops_the_selection_unless_it_is_excluded(tmp_path):
    for n in ("a.mat", "c.mat"):
        sio.savemat(tmp_path / n, {"S11_dB": curve((100, -20)), "resonant_freqs": [2.5]})
    (tmp_path / "b.mat").write_bytes((tmp_path / "a.mat").read_bytes()[:150])
    files = ["a.mat", "b.mat", "c.mat"]
    assert list(s.classes(tmp_path, files, skip={1}, workers=1)) == ["single_band", None, "single_band"]
    with pytest.raises(Exception):
        s.classes(tmp_path, files, skip=set(), workers=1)
