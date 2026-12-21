"""Directional integer lower bounds on segmentation errors, conditional on the stated measurement model."""

import argparse, time, math, json, itertools, hashlib
import numpy as np
from screen import (
    PARTS,
    Q,
    BASE,
    HERE,
    read_all,
    path,
    scan,
    archive,
    calibration,
    center,
    pathlength,
    deposition,
    norms,
    passed,
)

TARGET = HERE / "falsify.json"
RADII = ((550, 545), (441, 317), (441, 197))
S = 32768


def ceil_norm(w, b):
    v = sum(int(a) ** 2 for a in w) * int(b) ** 2
    i = math.isqrt(v)
    return i + (i**2 < v)


def contrast(w, u, m, R, E):
    assert w.dtype == np.int64 and max(abs(w)) <= S
    penalty = min(
        ceil_norm(w, 10 * Q * R),
        ceil_norm(w, 10 * Q * E) + Q * abs(sum(int(k) * int(a) for k, a in zip(w, m))),
    )
    return 10 * sum(int(k) * int(a) for k, a in zip(w, u)) - penalty


def prefix(c, target):
    # For binary errors even the largest k entries must suffice.
    if target <= 0:
        return 0, 0
    positive = c[c > 0]
    assert len(positive) and int(positive.max()) * len(positive) < 2**63
    cap = int(positive.max())
    basic = (target + cap - 1) // cap
    cs = np.cumsum(np.sort(positive)[::-1])
    if int(cs[-1]) < target:
        raise ValueError("No compatible binary image")
    k = int(np.searchsorted(cs, target)) + 1
    assert (
        k >= basic and (k == 1 or int(cs[k - 2]) < target) and int(cs[k - 1]) >= target
    )
    return basic, k


def clip(v, R):
    lo, hi = 0.0, np.max(np.abs(v))
    if np.linalg.norm(v) <= R:
        return v.copy()
    for _ in range(32):
        t = (lo + hi) / 2
        if np.linalg.norm(np.clip(v, -t, t)) < R:
            lo = t
        else:
            hi = t
    return np.clip(v, -hi, hi)


def directions(u, m, R, E):
    r = u / Q
    mean = m @ r / (m @ m)
    t = r - np.clip(mean, -0.1, 0.1) * m
    v = clip(t, E)
    for w in [r, t, clip(r, R), v, v - ((v @ m) / (m @ m)) * m]:
        yield np.rint(S * w / max(1e-10, np.max(abs(w)))).astype(np.int64)


def measure(s, curve, n):
    angles = np.arange(n) * 180 / n
    initial = s[np.rint(angles * 2).astype(int)]
    c = center(initial, angles)
    t = pathlength(c, angles)
    mask = (t >= 175) & (t <= 240)
    ratio = initial[mask] / np.interp(t[mask], curve[1], curve[0])
    gain = float(np.median(ratio))
    assert 0.93 <= gain <= 1.08
    a = np.r_[angles, 90 / n]
    solid = pathlength(c, a)
    deficit = np.where(
        solid > 40, solid - np.interp(s[np.rint(2 * a).astype(int)] / gain, *curve), 0.0
    )
    normalized = (
        (deficit / 512).reshape(len(a), 140, 4).mean(axis=-1).astype(np.float32)
    )
    y = np.rint(normalized.astype(float) * (512 * 4 * Q)).astype(np.int64)
    line = np.rint(solid.reshape(len(a), 140, 4).sum(axis=-1) - y / Q).astype(np.int64)
    return a, y, line


def project(ray, p):
    total = np.zeros(140, np.int64)
    idx = np.flatnonzero(p)
    for g, a in ray:
        np.add.at(total, g[idx], a[idx])
    return total


def test_row(ray, p, y, m, rad):
    u = y - project(ray, p)
    R, E = rad
    # If already admissible no linear combination can separate the two.
    if passed(norms(u, m), R, E):
        return [0, 0, 0, -1]
    sigma = math.isqrt(sum(int(a) ** 2 for a in u))
    cap = math.ceil(max(int(k) for k in np.sum([a for _, a in ray], axis=0)))
    triangle = max(0, (sigma - Q * R + cap - 1) // cap)
    basic, best, idx = 0, 0, -1
    sign = 1 - 2 * p.ravel().astype(np.int64)
    for j, w in enumerate(directions(u, m, R, E)):
        target = contrast(w, u, m, R, E)
        if target > 0:
            c = 10 * sign * sum(w[g] * a for g, a in ray)
            b, k = prefix(c, target)
            basic = max(b, basic)
            if k > best:
                best, idx = k, j
    return [triangle, basic, max(triangle, best), idx]


def audit_tiny():
    rng = np.random.default_rng(81451)
    states = np.array(list(itertools.product([0, 1], repeat=6)), np.int64)
    count = 0
    hits = 0
    for _ in range(9):
        A = rng.integers(0, Q * 2, size=(4, 6))
        m = rng.integers(0, 3, size=4)
        w = rng.integers(-S, S + 1, size=4)
        noise = rng.integers(-Q // 3, Q // 3 + 1, size=4)
        for x in states:
            y = A @ x + noise
            assert passed(norms(y - A @ x, m), 1, 1)
            for p in states:
                t = contrast(w, y - A @ p, m, 1, 1)
                c = 10 * (1 - 2 * p) * (w @ A)
                b, k = prefix(c, t)
                assert t <= int(c @ abs(x - p))
                assert 0 <= b <= k <= np.count_nonzero(p != x)
                count += 1
                hits += int(k > 0)
    assert hits > 0
    return dict(pairs=count, positive=hits)


def summarize(rows):
    out = {}
    for l in ["neural", "conventional"]:
        cases = [entry[l] for entry in rows.values()]
        inc = sum(c["after"][2] > c["before"][2] for c in cases)
        frac = round(
            sum(c["after"][2] / max(1, c["errors"][0]) for c in cases) / len(cases), 8
        )
        admit = sum(all(e["admitted"]) for e in rows.values())
        stronger = sum(c["after"][2] > c["after"][0] for c in cases)
        out[l] = dict(
            admitted=admit,
            improved=inc,
            mean_fraction=frac,
            better_than_triangle=stronger,
            passes=admit == 7 and inc >= 3 and frac >= 0.10 and stronger > 0,
        )
    return out


def evaluate(n, refs, curve, scans):
    baselines = {4: "4-binary1", 6: "6-binary2"}
    forecasts = {}
    for l, setting, k in [
        ("neural", "local", f"{n}-plus"),
        ("conventional", "calibrated", baselines[n]),
    ]:
        with np.load(BASE / f"six/{setting}/forecasts.npz", allow_pickle=False) as f:
            forecasts[l] = f[k][::4] >= 128
    rows = {str(e): {} for _, e in RADII}
    for i, k in enumerate(PARTS):
        a, y, m = measure(scans[i], curve, n)
        y0, m0, ct, photo = refs[i + 1]
        if n == 6:
            assert np.array_equal(y[:-1], y0) and np.array_equal(m[:-1], m0)
        images = [ct, photo] + [
            np.kron(forecasts[l][i], np.ones((4, 4), bool)) for l in forecasts
        ]
        res = {str(e): [[] for _ in images] for _, e in RADII}
        for angle, v, line in zip(a, y, m):
            ray = deposition(float(angle))
            for j, p in enumerate(images):
                for rad in RADII:
                    res[str(rad[1])][j].append(test_row(ray, p, v, line, rad))
        for R, E in RADII:
            records = res[str(E)]
            admissible = []
            for g, p in enumerate(images[:2]):
                ref_ok = all(
                    passed(norms(v - project(deposition(float(angle)), p), line), R, E)
                    for v, line, angle in zip(y, m, a)
                )
                admissible.append(ref_ok)
                if ref_ok:
                    assert np.max(np.array(records[g])[:, :3]) == 0
            obj = dict(admitted=admissible)
            for l, r, p in zip(forecasts, records[2:], images[2:]):
                errors = [int(np.count_nonzero(t != p)) for t in images[:2]]
                before = np.max(np.asarray(r)[:-1, :3], axis=0).tolist()
                after = np.max(np.asarray(r)[:, :3], axis=0).tolist()
                for b, error in zip(admissible, errors):
                    if b:
                        assert after[2] <= error
                obj[l] = dict(errors=errors, before=before, after=after, by_row=r)
            rows[str(E)][k] = obj
    return {
        str(e): dict(
            radii=[r, e],
            angles=a.tolist(),
            summary=summarize(rows[str(e)]),
            objects=rows[str(e)],
        )
        for r, e in RADII
    }


def run():
    assert Q == 16384 and S == 32768
    out = dict(tiny=audit_tiny())
    ref = read_all(path("train"), path("held"))
    hashes = {}
    for d in ["local", "calibrated"]:
        f = BASE / f"six/{d}/forecasts.npz"
        hashes[d] = hashlib.sha256(f.read_bytes()).hexdigest()
    assert (
        hashes["local"]
        == "b97f276ecdafcfab411b3ab74efb0a91966ea5236bea9192532aca25d852bc55"
    )
    out["forecasts"] = hashes
    curve = calibration()
    with archive() as z:
        scans = [scan(z, k) for k in PARTS]
    for n in [4, 6]:
        out[str(n)] = evaluate(n, ref, curve, scans)
    return out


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
    print(out["tiny"])
    for n in ["4", "6"]:
        for e, res in out[n].items():
            print(n, e, res["summary"])
            print(
                [
                    (k, t["neural"]["after"][2], t["neural"]["errors"][0])
                    for k, t in res["objects"].items()
                ]
            )
    print("CPU seconds", round(time.process_time() - start, 3))
