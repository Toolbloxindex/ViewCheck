"""Sharp paired hole-Dice bounds with arbitrary certain/unknown truth pixels.

The count solver is pure Python. Arrays and boundary stress add NumPy and SciPy.
Pattern indices are binary AB (00, 01, 10, 11), with A the candidate.
Both-empty Dice is zero by convention.
"""
from fractions import Fraction
from math import isqrt
from operator import index
from typing import NamedTuple


class Endpoint(NamedTuple):
    delta: Fraction
    positives: tuple[int, int, int, int]


def _four(seq):
    vals = tuple(map(index, seq))
    if len(vals) != 4 or any(i < 0 for i in vals):
        raise ValueError("Expected four nonnegative pattern counts")
    return vals


def _stationary_neighbours(q, c, u, v):
    """Integer neighbours of real roots of u(c+x)^2 - v(q+x)^2."""
    a, b, d = u - v, 2 * (u * c - v * q), u * c * c - v * q * q
    if not a:
        if b:
            k = (-d) // b
            yield k
            yield k + 1
        return
    if a < 0:
        a, b, d = -a, -b, -d
    disc = b * b - 4 * a * d
    if disc < 0:
        return
    floor = isqrt(disc)
    ceil = floor + int(floor * floor < disc)
    for k in ((-b - ceil) // (2 * a), (-b + floor) // (2 * a)):
        yield k
        yield k + 1


def sharp(totals, certain, possible, min_true=0, max_true=None):
    """Return exact lower and upper endpoints, each with a realizing witness.

    'possible' includes all certain positives. All other pixels are negatives.
    Counts min_true and max_true optionally restrict the size of the true mask.
    """
    totals, low, high = map(_four, (totals, certain, possible))
    if not all(i <= j <= n for n, i, j in zip(totals, low, high)):
        raise ValueError("Infeasible pattern counts")
    lo = max(index(min_true), sum(low))
    hi = sum(high) if max_true is None else min(index(max_true), sum(high))
    if lo > hi:
        raise ValueError("Empty true count range")
    q, c = totals[2] + totals[3], totals[1] + totals[3]
    # At fixed truth size, the 11 coefficient has the sign of c-q.
    ascending = (1, 3, 0, 2) if c < q else (1, 0, 3, 2)

    def optimize(order, select):
        best = Endpoint(Fraction(0), (0, 0, 0, 0)) if lo == 0 else None
        pos = list(low)
        for i in order:
            start = sum(pos)
            end = start + high[i] - low[i]
            first, last = max(1, lo, start), min(hi, end)
            if first <= last:
                a, b = divmod(i, 2)
                k = pos[2] + pos[3] - a * start
                h = pos[1] + pos[3] - b * start
                roots = _stationary_neighbours(q, c, a * q - k, b * c - h)
                for t in (first, last, *roots):
                    if first <= t <= last:
                        diff = (Fraction(2 * (a * t + k), q + t)
                                - Fraction(2 * (b * t + h), c + t))
                        witness = pos.copy()
                        witness[i] += t - start
                        item = Endpoint(diff, tuple(witness))
                        best = item if best is None else select(best, item)
            pos[i] = high[i]
        if best is None:
            raise RuntimeError("Internal count solver error")
        return best
    return optimize(ascending, min), optimize(reversed(ascending), max)


def _binary(array, shape=None):
    import numpy as np
    x = np.asarray(array)
    if shape is not None and x.shape != shape:
        raise ValueError("Shape mismatch")
    if x.dtype.kind != 'b' and not np.all((x == 0) | (x == 1)):
        raise ValueError("Expected Boolean or strictly binary arrays")
    return x.astype(bool, copy=False)


def masks(candidate, baseline, certain, possible, roi=None, **kw):
    """All arrays mark holes. Pixels outside the common ROI never contribute."""
    import numpy as np
    a = _binary(candidate)
    b, low, high = (_binary(x, a.shape) for x in (baseline, certain, possible))
    if np.any(low & ~high):
        raise ValueError("Every certain hole must be possible")
    code = (a.astype(np.uint8) << 1) | b
    if roi is not None:
        roi = _binary(roi, a.shape)
        code, low, high = (x[roi] for x in (code, low, high))

    def counts(codes):
        return np.bincount(codes.ravel(), minlength=4)
    return sharp(counts(code), counts(code[low]), counts(code[high]), **kw)


def stress(candidate, baseline, photo_holes, roi=None, radii=(0, 1, 2, 3, 5)):
    """Euclidean pixel-center displacement test with no clipping before erosion.

    Returns exact intervals and (certain, nominal, possible, region) pixel counts.
    """
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    p = _binary(photo_holes)
    if p.ndim != 2 or not p.size:
        raise ValueError("Expected nonempty 2D image")
    region = np.ones_like(p) if roi is None else _binary(roi, p.shape)
    if not np.any(region):
        raise ValueError("Empty ROI")
    # Define distances on the finite image. The ROI must exclude the frame
    # if off-frame uncertainty is relevant to the intended interpretation.
    near_zero = distance_transform_edt(p) if not p.all() else np.full(p.shape, np.inf)
    near_one = distance_transform_edt(~p) if p.any() else np.full(p.shape, np.inf)
    out = {}
    for radius in radii:
        r = index(radius)
        if r < 0:
            raise ValueError("Radius must be nonnegative")
        low, high = near_zero > r, near_one <= r
        result = masks(candidate, baseline, low, high, region)
        counts = tuple(int(np.count_nonzero(region & x)) for x in (low, p, high))
        out[r] = (result, counts + (int(region.sum()),))
    return out
