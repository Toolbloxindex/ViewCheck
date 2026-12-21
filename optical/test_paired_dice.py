"""Independent brute-force, prevalence, and synthetic mask checks. No external files."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import itertools
from fractions import Fraction
from random import Random
from paired_dice import sharp, masks, stress


def score(n, y):
    t = sum(y)
    return tuple(Fraction(2 * sum(y[i] for i in range(4) if i & k),
                          max(1, t + sum(n[i] for i in range(4) if i & k)))
                 for k in (2, 1))


def delta(n, y):
    a, b = score(n, y)
    return a - b


def check(n, lo, hi, left, right, expected):
    endpoints = sharp(n, lo, hi, left, right)
    assert tuple(x.delta for x in endpoints) == expected, (n, lo, hi, expected, endpoints)
    for value, witness in endpoints:
        assert all(i <= w <= j for w, i, j in zip(witness, lo, hi))
        assert left <= sum(witness) <= right
        assert delta(n, witness) == value


def exhaustive():
    intervals = universes = 0
    for size in range(6):
        # Pixel states are (prediction pair, negative/optional/certain).
        for seq in itertools.combinations_with_replacement(range(12), size):
            n, lo, hi = [[0] * 4 for _ in range(3)]
            for label in seq:
                i, status = divmod(label, 3)
                n[i] += 1
                lo[i] += status == 2
                hi[i] += status >= 1
            by_total = {i: [] for i in range(sum(lo), sum(hi) + 1)}
            for y in itertools.product(*(range(i, j + 1) for i, j in zip(lo, hi))):
                by_total[sum(y)].append(delta(n, y))
            for left in by_total:
                bag = []
                for right in range(left, sum(hi) + 1):
                    bag += by_total[right]
                    check(n, lo, hi, left, right, (min(bag), max(bag)))
                    intervals += 1
            universes += 1
    print("Exhaustive count states", universes, "truth size intervals", intervals)


def prevalence():
    # Independently enumerate feasible prevalences, sort explicit rational
    # per-pixel weights from scratch and fill to the required size.
    rng = Random(2311409)
    total_cases = 96
    for case in range(total_cases):
        n = [rng.randrange(500) for i in range(4)]
        lo = [rng.randrange(i + 1) for i in n]
        hi = [rng.randrange(i, j + 1) for i, j in zip(lo, n)]
        if case % 3 == 0:
            lo, hi = [0] * 4, list(n)
        left = rng.randint(sum(lo), sum(hi)) if case % 2 else sum(lo)
        right = rng.randint(left, sum(hi)) if case % 2 else sum(hi)
        vals = []
        for t in range(left, right + 1):
            a = Fraction(2, max(t + n[2] + n[3], 1))
            b = Fraction(2, max(t + n[1] + n[3], 1))
            weights = [0, -b, a, a - b]
            for rev in (False, True):
                y = lo.copy()
                for i in sorted(range(4), key=weights.__getitem__, reverse=rev):
                    y[i] += min(hi[i] - y[i], t - sum(y))
                vals.append(delta(n, y))
        check(n, lo, hi, left, right, (min(vals), max(vals)))
    print("Independent prevalence scans", total_cases)


def examples():
    # A and B have equally many predictions. They share 9 positives.
    # A's sole exclusive positive is certainly a hole. B's is certainly not.
    n, lo, hi = (0, 1, 1, 9), (0, 0, 1, 0), (0, 0, 1, 9)
    actual = [score(n, (0, 0, 1, k)) for k in range(10)]
    marginal_lower = min(a for a, _ in actual) - max(b for _, b in actual)
    gain = sharp(n, lo, hi)[0].delta
    assert marginal_lower == -Fraction(79, 110) and gain == Fraction(1, 10)
    print("Separately optimized lower", marginal_lower, "shared lower", gain)
    # Positive labels on 00 can give a strict interior extremum.
    rng = Random(1431)
    for step in range(500):
        n = tuple(rng.randint(1, 40) for i in range(4))
        lo = (0,) + tuple(rng.randint(0, k) for k in n[1:])
        hi = (n[0],) + lo[1:]
        values = [delta(n, (k,) + lo[1:]) for k in range(hi[0] + 1)]
        if min(values) < min(values[0], values[-1]):
            point = sharp(n, lo, hi)[0]
            assert point.delta == min(values)
            print("Interior minimum", n, lo, hi, str(point.delta), point.positives)
            break
    else:
        raise AssertionError("Expected an interior minimum")
    # Integer magnitudes far beyond float64 precision.
    k = 10 ** 80 + 55
    n, lo, hi = (0, 1, 1, k), (0, 0, 1, 0), (0, 0, 1, k)
    check(n, lo, hi, 1, k + 1, (Fraction(1, k + 1), Fraction(2, k + 2)))
    print("Arbitrary precision passed")


def geometric():
    import numpy as np
    y, x = np.indices((512, 512))
    roi = (x - 256) ** 2 + (y - 256) ** 2 < 210 ** 2
    p = ((x - 185) ** 2 + (y - 300) ** 2 < 35 ** 2) | (
        (x - 342) ** 2 + 2 * (y - 190) ** 2 < 45 ** 2)
    a = np.roll(p, 1, axis=0)
    b = np.roll(p, 7, axis=0)
    last = None
    for r, ((lower, upper), counts) in stress(a, b, p, roi).items():
        if r == 0:
            assert lower.delta == upper.delta
        if last:
            assert lower.delta <= last[0] <= last[1] <= upper.delta
        last = lower.delta, upper.delta
        for offset in range(-r, r + 1):
            truth = np.roll(p, offset, axis=0)
            def dice(x):
                return Fraction(2 * int((x & truth & roi).sum()),
                                int((x & roi).sum() + (truth & roi).sum()))
            direct = dice(a) - dice(b)
            assert lower.delta <= direct <= upper.delta
        print("Synthetic radius", r, "sizes", counts, "delta",
              round(float(lower.delta), 7), round(float(upper.delta), 7))
    assert last[0] < 0
    for same in (np.ones_like(p), np.zeros_like(p)):
        for (lower, upper), _ in stress(a, a, same, roi).values():
            assert lower.delta == upper.delta == 0
    bad_inputs = [(a, b, ~p, p), (a, b[1:], p, p),
                  (a.astype(float) * 2, b, p, p)]
    for args in bad_inputs:
        try:
            masks(*args)
        except ValueError:
            continue
        raise AssertionError("Expected input validation error")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    exhaustive()
    prevalence()
    examples()
    geometric()
    print("PASS")
