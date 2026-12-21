"""Independent Cartesian ray-direction replay on the nominal disk, CPU only."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from fan_gaps import WIDTHS, BUDGETS, schedule, equal, continuous


def points(deg, radius):
    angle = np.deg2rad(deg)
    return radius * np.column_stack((np.cos(angle), np.sin(angle)))


def measured_gap(source_deg, observers):
    """No gap formulas. Compute and sort unoriented lines from Cartesian positions."""
    source = points(source_deg, 410.66)
    dx = source[None,:,0] - observers[:,None,0]
    dy = source[None,:,1] - observers[:,None,1]
    theta = np.remainder(np.arctan2(dy, dx), np.pi)
    theta.sort(axis=1)
    g = np.diff(theta, axis=1, append=theta[:,0:1]+np.pi)
    return np.rad2deg(g.max())


def test_table():
    residual = count = 0
    for L in WIDTHS:
        for k in BUDGETS:
            for fn in (schedule, equal, continuous):
                proposed, rows = fn(L, k)
                sources = np.r_[np.arange(0, L+.25, .5), rows]
                # Include source arc midpoints and sample the rest of the rim.
                mid = (sources + np.r_[sources[1:], 360]) / 2
                observers = np.vstack([np.zeros((1,2)), points(mid, 35),
                                       points(np.arange(0, 360, .5), 35)])
                got = measured_gap(sources, observers)
                residual = max(residual, abs(got-proposed))
                count += 1
    print("Cartesian witness replays", count, "max error deg", f"{residual:.3g}")
    assert residual < 1e-8


def test_challengers():
    # The five near-swap classes are sampled aggressively, including an
    # almost cancelled pair and both source signs in the missing arc.
    rng = np.random.default_rng(413077)
    count = 0
    max_intrusion = 0
    for L,k in ((90,3),(90,4),(80,4),(70,4),(60,4)):
        base = np.arange(0, L+.25, .5)
        bound = continuous(L,k)[0]
        for _ in range(90):
            gap = rng.uniform(3.5, 9.79)
            rest = np.full(k, (180-L-gap)/k)
            gaps = np.insert(rest, rng.integers(k+1), gap)
            rows = L + np.cumsum(gaps[:-1]) + rng.integers(0,2,k)*180
            sources = np.r_[base, rows]
            observers = points(np.arange(0,360,3),35)
            observed = measured_gap(sources, observers)
            assert observed > bound
            count += 1
            max_intrusion = max(max_intrusion, 9.8-gap)
    print("Near-swap adversarial schedules", count, "no improvement")
    assert max_intrusion > 6


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    test_table()
    test_challengers()
    print("PASS")
