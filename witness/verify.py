"""Stand-alone error certificate checker. NumPy and the standard library only.

Run with no arguments in a checkout after the confirmation has been recorded.
It uses the frozen integer measurements, four-view predictions and contrasts.
It does not read a single reference mask, fit a model or call the network.
"""

from pathlib import Path
import math, json, hashlib, argparse
import numpy as np

Q = 16384
R, E = 550, 545
ANGLES = (0, 45, 90, 135, 22.5)
HERE = Path(__file__).resolve().parent


def digest(f):
    with open(f, "rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def get(folder, stem):
    p = folder / f"{stem}.npz"
    rec = json.loads((folder / f"{stem}.json").read_bytes())
    assert digest(p) == rec["sha256"]
    with np.load(p, allow_pickle=False) as f:
        out = {}
        for k in f.files:
            x = f[k]
            assert x.dtype.kind in "uif" and x.size < 2**23
            assert hashlib.sha256(x.tobytes()).hexdigest() == rec["arrays"][k]
            out[k] = x
    assert set(out) == set(rec["arrays"])
    return out


def stencil(deg):
    i = np.arange(512 * 512, dtype=np.int64)
    x = i % 512 - 255.5
    y = i // 512 - 255.5
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    D = 553.74 / 0.2
    z = 1 / (1 - (s * x + c * y) / D)
    u = (x * c - y * s) * z
    amp = z * np.sqrt(1 + (u / D) ** 2)
    a = u + 279.5
    j = np.floor(a).astype(np.int64)
    first = j // 4
    second = (j + 1) // 4
    share = np.where(first != second, a - j, 0.0)
    nodes = np.stack([first, second])
    weights = np.rint((amp * Q) * np.stack([1 - share, share])).astype(np.int64)
    weights[(nodes < 0) | (nodes >= 140)] = 0
    assert weights.min() >= 0 and weights.sum(0).max() <= 2 * Q
    return nodes.clip(0, 139), weights


def round_up(x):
    return 0 if x == 0 else math.isqrt(int(x) - 1) + 1


def recalc(ray, mask, y, m, vectors):
    bins, amounts = ray
    active = np.flatnonzero(mask)
    f = np.bincount(
        bins[:, active].ravel(), weights=amounts[:, active].ravel(), minlength=140
    )
    assert np.max(f) < 2**53 and np.all(f == f.astype(np.int64))
    residual = y - f.astype(np.int64)
    norm = math.isqrt(sum(int(r) ** 2 for r in residual))
    a = int(amounts.sum(0).max())
    triangle = max(0, -((R * Q - norm) // a))
    direct, ordered, idx = 0, 0, -1
    for j, w in enumerate(vectors):
        if not np.any(w):
            continue
        sq = sum(int(x) ** 2 for x in w)
        plane = sum(int(x) * int(t) for x, t in zip(w, residual))
        drift = abs(sum(int(x) * int(t) for x, t in zip(w, m)))
        rhs = 10 * plane - min(
            round_up(sq * (10 * R * Q) ** 2),
            round_up(sq * (10 * E * Q) ** 2) + Q * drift,
        )
        if rhs <= 0:
            continue
        # Every pixel can contribute only once. Products and totals fit in int64.
        weights = (amounts * w[bins]).sum(0) * 10
        weights[mask] *= -1
        assert int(abs(weights).max()) * len(weights) < 2**63
        by_value, counts = np.unique(weights[weights > 0], return_counts=True)
        assert len(by_value)
        direct = max(direct, -((-rhs) // int(by_value[-1])))
        # Count full bins of tied coefficients. Only the last bin may be partial.
        used = 0
        for val, hits in zip(by_value[::-1], counts[::-1]):
            v, n = int(val), int(hits)
            if v * n >= rhs:
                need = -((-rhs) // v)
                assert v * (need - 1) < rhs <= v * need
                used += need
                break
            used += n
            rhs -= v * n
        else:
            raise ValueError("certificate excludes every binary image")
        if used > ordered:
            ordered, idx = used, j
    return [int(triangle), int(direct), max(int(triangle), int(ordered)), idx]


def verify(folder, n):
    if not __debug__:
        raise SystemExit("use ordinary Python")
    rec = get(folder, "evidence")
    f = get(folder, "four")
    y, m = rec["y"], rec["m"]
    for z, bound in ((y, 2**30), (m, 2**16)):
        assert (
            z.shape == (n, 5, 140)
            and z.dtype == np.int64
            and z.min() >= -bound
            and z.max() <= bound
        )
    rays = [stencil(a) for a in ANGLES]
    for name in ["neural", "conventional"]:
        W = rec[name + "_weights"]
        L = rec[name + "_rows"]
        bits = rec[name + "_bits"]
        assert (
            W.dtype == L.dtype == np.int64
            and W.min() >= -32768
            and W.max() <= 32768
            and W.shape == (n, 5, 5, 140)
        )
        assert (
            L.shape == (n, 5, 4) and bits.dtype == np.uint8 and bits.shape == (n, 2048)
        )
        q = np.unpackbits(bits, axis=1).reshape(n, 128, 128).astype(bool)
        assert f[name].dtype == np.uint8 and np.array_equal(q, f[name] >= 128)
        for i in range(n):
            mask = np.repeat(np.repeat(q[i], 4, 0), 4, 1).ravel()
            for a, ray in enumerate(rays):
                t = recalc(ray, mask, y[i, a], m[i, a], W[i, a])
                assert t == L[i, a].tolist(), (name, i, a, t, L[i, a].tolist())
        print(
            name, n * 5, "row bounds verified", int((L[:, :, -2] > 0).sum()), "positive"
        )
    print("All conditional bounds independently reproduced")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    verify(HERE.parent / "cache/witness" if a.dev else HERE, 28 if a.dev else 56)
