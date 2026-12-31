"""Antenna parameters from full-sphere patterns in dBi.

Patterns have shape (n, 37, 72): elevation -90..90 (90 = straight up) and azimuth 0..355, both in 5 degree steps.
"""
import numpy as np

EL, AZ = np.arange(-90, 91, 5.0), np.arange(0, 360, 5.0)
_w = np.cos(np.radians(EL))
_w[[0, -1]] = (1 - np.cos(np.radians(2.5))) / (2 * np.sin(np.radians(2.5)))
WEIGHT = np.repeat(_w[:, None], 72, 1) / (_w.sum() * 72)          # solid angle, sums to 1


def cut(p, azimuth):
    """Full-circle vertical cut: 72 values from straight down over `azimuth`, straight up and the opposite side."""
    j = int(round(azimuth / 5)) % 72
    return np.concatenate([p[:, j], p[::-1, (j + 36) % 72][1:-1]])


def beamwidth(c):
    """Width in degrees of the main lobe 3 dB below the maximum of a full-circle cut; 360 if it never falls by 3 dB."""
    n, k = len(c), int(np.argmax(c))
    c = np.roll(c, -k) - c[k] + 3.0                                # the maximum comes first, the limit is at 0
    if (c > 0).all():
        return 360.0
    right = int(np.argmax(c <= 0))
    left = int(np.argmax(c[::-1] <= 0)) + 1                       # steps to the left of the maximum
    a = right - 1 + c[right - 1] / (c[right - 1] - c[right])
    b = left - 1 + c[(-left + 1) % n] / (c[(-left + 1) % n] - c[-left])
    return (a + b) * 360.0 / n


def direction(i, j):
    e, a = np.radians(EL[i]), np.radians(AZ[j])
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def parameters(patterns):
    """dict of arrays: peak gain, its direction, beamwidths of the 0 and 90 degree cuts, front-to-back ratio, efficiency, directivity."""
    p = np.asarray(patterns, float)
    i, j = np.unravel_index(p.reshape(len(p), -1).argmax(1), p.shape[1:])
    r = np.arange(len(p))
    peak = p[r, i, j]
    efficiency = (10 ** (p / 10) * WEIGHT).sum((1, 2))
    return dict(peak_gain=peak, peak_direction=direction(i, j),
                beamwidth_0=np.array([beamwidth(cut(x, 0)) for x in p]), beamwidth_90=np.array([beamwidth(cut(x, 90)) for x in p]),
                front_to_back=peak - p[r, 36 - i, (j + 36) % 72], efficiency=efficiency, directivity=peak - 10 * np.log10(efficiency))
