"""Tests of the balanced selection (synthetic curves, no dataset needed)."""
import numpy as np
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
    left = s.exclude(cls, [p])
    assert left[0] is None and left[1] is None and cls[0] == "single_band"
    assert not {0, 1} & set(s.select(left, 9, 1))
