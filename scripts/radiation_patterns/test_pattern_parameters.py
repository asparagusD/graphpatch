"""Tests of pattern_parameters.py on patterns with known answers."""
import numpy as np
import pytest

from pattern_parameters import AZ, EL, WEIGHT, beamwidth, cut, parameters

E, A = np.meshgrid(np.radians(EL), np.radians(AZ), indexing='ij')


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-2))


def test_weights_and_isotropic_pattern():
    assert WEIGHT.sum() == pytest.approx(1)
    q = parameters(np.zeros((1, 37, 72)))
    assert q['efficiency'][0] == pytest.approx(1) and q['directivity'][0] == pytest.approx(0) and q['beamwidth_0'][0] == 360


def test_cosine_beam():
    # power 4 sin(elevation) above the ground plane: efficiency 1, 6.02 dBi, beamwidth 120 degrees in every cut
    q = parameters(db(4 * np.maximum(np.sin(E), 0))[None])
    assert q['peak_gain'][0] == pytest.approx(6.02, abs=0.01)
    assert q['efficiency'][0] == pytest.approx(1, abs=0.02)
    assert q['beamwidth_0'][0] == pytest.approx(120, abs=1) and q['beamwidth_90'][0] == pytest.approx(120, abs=1)
    assert q['front_to_back'][0] == pytest.approx(26.02, abs=0.01)                  # floor -20 dBi
    assert np.allclose(q['peak_direction'][0], [0, 0, 1], atol=1e-9)


def test_loss_lowers_gain_not_directivity():
    p = db(4 * np.maximum(np.sin(E), 0) + 0.05)
    a, b = parameters(p[None]), parameters(p[None] - 3.0103)
    assert b['efficiency'][0] == pytest.approx(a['efficiency'][0] / 2, rel=1e-4)
    assert b['directivity'][0] == pytest.approx(a['directivity'][0], abs=1e-6)


def test_different_beamwidths_and_tilt():
    x, y, z = np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.maximum(np.sin(E), 0)
    q = parameters(db(np.exp(-(x / 0.5) ** 2 - (y / 0.8) ** 2) * (z > 0) + 1e-3)[None])
    half = lambda s: 2 * np.degrees(np.arcsin(s * np.sqrt(np.log(10 ** 0.3))))
    assert q['beamwidth_0'][0] == pytest.approx(half(0.5), abs=1.5) and q['beamwidth_90'][0] == pytest.approx(half(0.8), abs=1.5)
    tilted = parameters(db(np.maximum(np.cos(np.radians(60)) * x + np.sin(np.radians(60)) * np.sin(E), 0) ** 4)[None])
    assert np.degrees(np.arcsin(tilted['peak_direction'][0][2])) == pytest.approx(60)
    assert tilted['front_to_back'][0] == pytest.approx(20)


def test_cut_order_and_mirror():
    p = (EL[:, None] + 0.01 * AZ[None])
    c = cut(p, 90)
    assert len(c) == 72 and c[0] == p[0, 18] and c[18] == p[18, 18] and c[36] == p[36, 18] and c[54] == p[18, 54]
    rng = np.random.default_rng(0)
    s = 5 * np.cos(np.radians(np.arange(72) * 5 - 170)) + rng.normal(0, 0.1, 72)
    assert beamwidth(s) == pytest.approx(beamwidth(s[::-1]), abs=1e-9)
