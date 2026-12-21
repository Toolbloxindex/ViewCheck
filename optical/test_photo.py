"""Synthetic orientation, scoring, and optical controls. No HTC data."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from fractions import Fraction
import numpy as np
from photo_test import original_stack, paired_photo, reference_mask, ROI, STARTS
from optical_b import holes


def locations():
    # Coordinates are (column,row), centers at integer values. (350,215) is
    # a sample in the ORIGINAL photo. Expected canonical rounded positions
    # were computed by hand, well clear of a common diagonal ambiguity.
    expected = ((350,215),(351,294),(296,350),(217,351))
    a = np.zeros((4,128,128),bool)
    for i,(x,y) in enumerate(expected):
        a[i,y//4,x//4] = True
    b = original_stack(a)
    for j,r in enumerate(b):
        assert r[215,350] and 10 <= int(r.sum()) <= 22
        assert not r[350,215]
    assert np.array_equal(b[0], np.repeat(np.repeat(a[0], 4, axis=0),4,axis=1))
    # A canonical impulse at [215,350] takes the converse rotation.
    a[:] = False
    a[:,215//4,350//4] = True
    back = original_stack(a)
    photo = ((350,215),(294,160),(215,161),(160,217))
    for j,(x,y) in enumerate(photo):
        assert back[j,y,x]
    print("Both transform directions and nearest-cell placement PASS")


def synthetic():
    y,x = np.indices((512,512))
    plate = (x-258)**2+(y-251)**2 < 235**2
    p = ((x-350)**2+(y-215)**2 < 35**2) | ((x-165)**2+2*(y-330)**2 < 28**2)
    rgb = np.full((512,512,3),245,np.uint8)
    rgb[plate & ~p] = [140,165,180]
    rgb[207:212,203:208] = [245,245,245]
    rgb[180:190,203:226] = [182,218,250]
    mask,diag = holes(rgb)
    assert diag["flags"] == [] and diag["full_components"] == 2
    assert mask[215,350] and mask[330,165]
    assert not mask[208,205] and not mask[185,215]
    assert not mask[10,12]
    assert np.count_nonzero(mask ^ p) < 32
    # Construct predictions using the forward photo-to-canonical geometry
    # evaluated analytically at each 4-by-4 cell center.
    a, b = [], []
    Y,X = np.indices((128,128))*4 - 254
    for s in STARTS:
        t = np.deg2rad(s)
        x0 = X*np.cos(t)+Y*np.sin(t)+255.5
        y0 = -X*np.sin(t)+Y*np.cos(t)+255.5

        def projected(dx):
            return ((x0-350-dx)**2+(y0-215)**2 < 35**2) | (
                (x0-165-dx)**2+2*(y0-330)**2 < 28**2)

        a.append(projected(0))
        b.append(projected(7))
    a, b = np.stack(a), np.stack(b)
    result = paired_photo(a,b,rgb=rgb)
    assert result["candidate_mean"] > .95
    assert .08 < result["mean_delta"] < .20
    # Independent shift calculation from sliced binary masks and exact
    # fractions. Each row/column displacement is common to all four starts.
    obs = []
    for dr in range(-2,3):
        for dc in range(-2,3):
            y1,x1 = y[ROI]-dr, x[ROI]-dc
            truth = mask[y1,x1]
            score = Fraction(0)
            for sign, stack in ((+1,original_stack(a)),(-1,original_stack(b))):
                for v in stack:
                    candidate = v[ROI]
                    score += sign * Fraction(2*int(np.sum(candidate & truth)),
                        int(candidate.sum()+truth.sum()))
            obs.append(score/4)
    shifted = result["common_translation"]
    assert Fraction(shifted["minimum_exact"]) == min(obs)
    assert Fraction(shifted["maximum_exact"]) == max(obs)
    assert len(shifted["all_row_col_delta"]) == 25
    assert Fraction(result["mean_delta_exact"]) == obs[12]
    envelope = result["uncertainty"]["3"]
    assert Fraction(envelope["mean_lower_exact"]) <= min(obs)
    assert Fraction(envelope["mean_upper_exact"]) >= max(obs)
    opposite = paired_photo(b,a,photo_holes=mask)
    assert Fraction(opposite["mean_delta_exact"]) == -obs[12]
    print("Photo extraction, four starts, 25 common shifts and radius bounds PASS")
    print("Synthetic nominal delta", f"{result['mean_delta']:.7f}",
          "common translation range",f"{float(min(obs)):.7f}",f"{float(max(obs)):.7f}")


def rejected():
    for value in (np.zeros((4,128,128)),np.zeros((128,128),bool)):
        try:
            original_stack(value)
        except ValueError:
            continue
        raise AssertionError("Invalid prediction accepted")
    try:
        reference_mask()
    except ValueError:
        pass
    else:
        raise AssertionError("Missing photo accepted")
    print("Invalid input checks PASS")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    locations()
    synthetic()
    rejected()
    print("PASS")
