"""Finite certificate checks for FAN-GAPS.md, integer and rational arithmetic.

No measured data. Uses Python 3 standard library only. Pi from Machin's identity.
"""
from functools import lru_cache
from fractions import Fraction as Q
import csv
from pathlib import Path
from fan_gaps import WIDTHS, BUDGETS, schedule, csv_rows

R = Q(1750, 20533)
SCALE = 10 ** 19
TINY = Q(49, 5)


def down(x):
    return Q((x * SCALE).__floor__(), SCALE)


def up(x):
    return Q((x * SCALE).__ceil__(), SCALE)


def atan_inv(n, terms=22):
    """Bounds by the alternating power series for atan(1/n)."""
    assert n > 1 and terms % 2 == 0
    low = sum(Q((-1) ** i, n ** (2*i+1) * (2*i+1)) for i in range(terms))
    return low, low + Q(1, n ** (2*terms+1) * (2*terms+1))


a, b = atan_inv(5)
c, d = atan_inv(239)
PI = down(16 * a - 4 * d), up(16 * b - 4 * c)


def series(x, which):
    """Sine or cosine at fixed x. Pair of successive bounds."""
    assert 0 <= x < Q(3, 2)
    power = 1 if which == 'sin' else 0
    term = x if power else Q(1)
    total = term
    for _ in range(11):
        term = -term * x * x / ((power + 1) * (power + 2))
        total += term
        power += 2
    tail = -term * x * x / ((power + 1) * (power + 2))
    assert tail >= 0
    return down(total), up(total + tail)


@lru_cache(None)
def sc(deg):
    assert isinstance(deg, (int, Q)) and 0 <= deg <= 80
    lo, hi = (pi * deg / 180 for pi in PI)
    return (series(lo, 'sin')[0], series(hi, 'sin')[1],
            series(hi, 'cos')[0], series(lo, 'cos')[1])


def tan(deg):
    sl, sh, cl, ch = sc(deg)
    assert cl > 0
    return sl / ch, sh / cl


@lru_cache(None)
def tangent(d, kind):
    """Enclose tan(apparent gap / 2) for the indicated central gap."""
    sl, sh, cl, ch = sc(Q(d) / 2)
    if kind == 'D':
        assert cl > R
        return sl / (ch - R), sh / (cl - R)
    if kind == 'W':
        return (sl + R) / ch, (sh + R) / cl
    raise ValueError(kind)


def value(d, w):
    pairs = [tangent(Q(d), 'D'), tangent(Q(w), 'W')]
    return tuple(map(max, zip(*pairs)))


def constants():
    assert sc(Q(49,10))[0] > R  # gamma < 4.9
    sl, sh, cl, ch = sc(41)
    assert cl - sh > R  # W>F on [0,82]
    # At d<=28, direct gap excess <3 degrees, and half of
    # crossing gap excess exceeds 4.5 degrees.
    sl, sh, cl, ch = sc(14)
    assert R * sh / (1 - R * cl) < tan(Q(3,2))[0]
    assert R * cl / (1 + R * sh) > tan(Q(9,2))[1]
    # A same-sign maximum cannot be spoiled by an entering neighbour.
    assert R / (1 - R) * (28 + Q(7,2)) < Q(7,2)
    # Detector intercept at nominal tangent <55.9 mm
    assert (Q(55374,100) * R) ** 2 < Q(559,10) ** 2 * (1 - R**2)
    print("Rational constants PASS", PI)


def bounds():
    problems, options, small = 0, 0, []
    for L in WIDTHS:
        D = 180 - L
        for k in BUDGETS:
            problems += 1
            estimate, rows = schedule(L, k)
            assert all((2*x).is_integer() for x in rows)
            gaps = [Q(x) - Q(y) for x, y in zip(rows, (L,) + rows)]
            w = 180 - Q(rows[-1])
            assert len(gaps) == k and min(gaps) > 0 and w > TINY
            optimum = value(max(gaps), w)
            # Interval for the actual output objective with 1e-8 degree slack
            center = Q(f"{estimate:.8f}")
            assert tan((center-Q(1,10**8))/2)[1] < optimum[0]
            assert tan((center+Q(1,10**8))/2)[0] > optimum[1]
            # Upper m for centre gaps of all hypothetical improving schedules.
            m = Q((center * 100).__ceil__(), 100)
            assert m < 82 and optimum[1] < tan(m/2)[0]
            h = D - k*m
            assert h >= Q(7,2)
            if h < TINY:
                assert m <= 28 and D - (k-1)*m > 2*TINY
                # A large companion gap would contradict improvement.
                assert tangent((D-TINY)/k, 'D')[0] > tan(m/2)[1]
                small.append((L, k, str(m), str(h)))
            # The continuous equalizer has w > 9.8.
            assert tangent((D-TINY)/k,'D')[0] > tangent(TINY,'W')[1]
            # Every possible designated switch-gap length. Equality of
            # expressions is tested structurally when intervals overlap.
            for i in range(1, 2*D-k+1):
                options += 1
                altw = Q(i, 2)
                altd = Q((2*D-i + k-1)//k, 2)
                alt = value(altd, altw)
                if optimum[1] < alt[0]:
                    continue
                assert (max(gaps), w) == (altd, altw) or (
                    altd == max(gaps) and tangent(altd,'D')[0] > max(
                        tangent(w,'W')[1], tangent(altw,'W')[1]))
    assert len(small) == 5
    print("All", problems, "schedules verified over", options, "designated wrap gaps")
    print("Small-gap cases (L, k, m, D-km)", small)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    constants()
    bounds()
    with Path(__file__).with_name("fan-gaps.csv").open(newline="") as stream:
        cached = list(csv.DictReader(stream))
    actual = list(csv_rows())
    assert len(cached) == len(actual)
    for saved, row in zip(cached, actual):
        for key in ("wedge_deg", "extra", "native_offsets_deg", "uniform_offsets_deg"):
            assert saved[key] == str(row[key])
        for key in ("max_gap_deg", "uniform_max_gap_deg",
                    "continuous_max_gap_deg", "continuous_offsets_deg"):
            a, b = saved[key].split(), row[key].split()
            assert len(a) == len(b) and all(abs(float(x)-float(y)) < 2e-8 for x, y in zip(a,b))
    print("Table replay PASS")
