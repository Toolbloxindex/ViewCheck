"""An optimistic test for the value of one validation view. Seven development parts only."""

from pathlib import Path
from fractions import Fraction
import argparse, sys, time, json, math, hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE / "bounds"), str(BASE)]
from source_data import read_all, Q
from check import deposition, feasible
from geometry import calibration, center, pathlength
from acquire import path
from discs import DEVELOPMENT as PARTS, archive, scan

GRID = tuple(range(0, 360, 5))
INIT = tuple(range(0, 180, 30))
EXTRA = tuple(k for k in GRID if k not in INIT)
OLD = [GRID.index(k) for k in INIT]
OPT = [GRID.index(k) for k in EXTRA]
LABELS = ("ct", "photo", "neural")
TARGET = HERE / "screen.json"
assert len(OPT) == 66
assert Q == 16384 and len(PARTS) == 7 and all(k.endswith("b") for k in PARTS)


def calib(s, curve):
    a = np.asarray(INIT)
    initial = s[2 * a]
    c = center(initial, a)
    solid = pathlength(c, a)
    mask = (solid >= 175) & (solid <= 240)
    ratio = initial[mask] / np.interp(solid[mask], curve[1], curve[0])
    gain = float(np.median(ratio))
    assert 0.93 <= gain <= 1.08
    return c, gain


def readings(s, curve):
    # Identical instrument correction regardless of the seventh position.
    c, gain = calib(s, curve)
    hidden = np.full_like(s, np.nan)
    hidden[2 * np.array(INIT)] = s[2 * np.array(INIT)]
    c2, g2 = calib(hidden, curve)
    assert np.array_equal(c, c2) and g2 == gain
    solid = pathlength(c, np.array(GRID))
    deficit = np.where(
        solid > 40, solid - np.interp(s[2 * np.array(GRID)] / gain, *curve), 0.0
    )
    normalized = (
        (deficit / 512).reshape(len(GRID), 140, 4).mean(axis=-1).astype(np.float32)
    )
    y = np.rint(normalized.astype(float) * (512 * 4 * Q)).astype(np.int64)
    line = np.rint(solid.reshape(len(GRID), 140, 4).sum(axis=-1) - y / Q).astype(
        np.int64
    )
    return y, line


def project(all_masks):
    rows = np.zeros((len(PARTS), len(LABELS), len(GRID), 140), np.int64)
    inds = [np.flatnonzero(e) for n in all_masks for e in n]
    for j, k in enumerate(GRID):
        ray = deposition(k)
        for h, idx in enumerate(inds):
            out = rows[h // 3, h % 3, j]
            for i, a in ray:
                # The sum of integer weights is below 2^53. No fractional weights.
                total = np.bincount(i[idx], weights=a[idx], minlength=140)
                assert np.max(total) < 2**53 and np.all(total == np.rint(total))
                out += total.astype(np.int64)
    return rows


def norms(diff, m):
    xx = sum(int(u) * int(u) for u in diff)
    xy = sum(int(u) * int(v) for u, v in zip(diff, m))
    yy = sum(int(u) * int(u) for u in m)
    beta = Fraction(xy, Q * yy) if yy else Fraction(0)
    beta = min(Fraction(1, 10), max(Fraction(-1, 10), beta))
    return Fraction(xx, Q * Q), Fraction(xx, Q * Q) - 2 * beta * Fraction(
        xy, Q
    ) + beta * beta * yy


def passed(pair, A, B):
    return pair[0] <= A * A and pair[1] <= B * B


def assess(norm, A, B, refs):
    candidates = []
    cts = []
    eligible = []
    any_bad = []
    details = {}
    for part, obs in zip(PARTS, norm):
        ok = np.asarray([[passed(v, A, B) for v in item] for item in obs])
        ref = ok[list(refs)].all(axis=0)
        present = bool(ref[OLD].all() and ok[2, OLD].all())
        beats = (~ok[2, OPT]) & ref[OPT] & present
        candidates.append(beats)
        cts.append(bool(ref.all()))
        eligible.append(present)
        any_bad.append(int(np.count_nonzero(~ref)))
        details[part] = dict(
            six_prediction=bool(ok[2, OLD].all()),
            six_references=bool(ref[OLD].all()),
            valid_extras=int(ref[OPT].sum()),
            falsifying=[k for k, t in zip(EXTRA, beats) if t],
            first_six_failing=[int(GRID[j]) for j in OLD if not ok[2, j]],
        )
    M = np.stack(candidates)
    winners = M.sum(axis=0)
    oracle = int(M.any(axis=1).sum())
    fixed = int(winners.max())
    return dict(
        radii=[A, B],
        six_admitted=sum(eligible),
        all_pass=sum(cts),
        excluded_rows=sum(any_bad),
        oracle=oracle,
        fixed=fixed,
        fixed_angles=[k for k, w in zip(EXTRA, winners) if w == fixed],
        mean_random=float(np.round(winners.mean(), 6)),
        meets=oracle >= 3 and oracle - fixed >= 1,
        by_object=details,
    )


def run():
    ref = read_all(path("train"), path("held"))
    f = BASE / "six/local/forecasts.npz"
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "b97f276ecdafcfab411b3ab74efb0a91966ea5236bea9192532aca25d852bc55"
    )
    with np.load(f, allow_pickle=False) as data:
        forecast = data["6-plus"][::4] >= 128
    curve = calibration()
    images = []
    rows = []
    with archive() as z:
        for i, k in enumerate(PARTS):
            y, m = readings(scan(z, k), curve)
            y0, m0, ct, photo = ref[i + 1]
            assert np.array_equal(y[OLD], y0) and np.array_equal(m[OLD], m0)
            rows.append((y, m))
            images.append([ct, photo, np.kron(forecast[i], np.ones((4, 4), bool))])
    pred = project(images)
    values = []
    maxima = []
    for i, (y, m) in enumerate(rows):
        objs = []
        inds = {}
        for label, s in zip(LABELS, pred[i]):
            pairs = [norms(a, b) for a, b in zip(y - s, m)]
            objs.append(pairs)
            for e in [197, 317]:
                assert all(passed(pairs[k], 441, e) for k in OLD) == feasible(
                    (y - s)[OLD], m[OLD], e
                )
            inds[label] = dict(
                gain=round(math.sqrt(max(a for a, b in pairs)), 6),
                drift=round(math.sqrt(max(b for a, b in pairs)), 6),
            )
        values.append(objs)
        maxima.append(inds)
    wide = [
        max(
            default,
            math.ceil(
                math.sqrt(
                    max(v[i] for part in values for item in part[:2] for v in item)
                )
            ),
        )
        for i, default in enumerate([441, 317])
    ]
    return dict(
        primary=assess(values, 441, 317, [0, 1]),
        tight=assess(values, 441, 197, [0]),
        wide=assess(values, *wide, [0, 1]),
        worst=dict(zip(PARTS, maxima)),
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use ordinary Python")
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    cli = p.parse_args()
    start = time.process_time()
    out = run()
    if cli.record:
        with TARGET.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        assert json.loads(TARGET.read_bytes()) == out
    for name in ["primary", "tight", "wide"]:
        print(
            name,
            {
                k: v
                for k, v in out[name].items()
                if k not in ("by_object", "fixed_angles")
            },
        )
        print([(k, len(v["falsifying"])) for k, v in out[name]["by_object"].items()])
    print("CPU seconds", round(time.process_time() - start, 3))
