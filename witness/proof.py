"""Generate all integer rays and contrasts before any labels are read."""

from guard import (
    ANGLES,
    RAD,
    MODELS,
    STARTS,
    calibration,
    archive,
    store,
    load,
    lock,
    np,
    time,
    argparse,
)
from discs import _member, _read_scan, provenance
from falsify import measure, project, deposition, test_row, directions, passed, norms


def collect(parts, four):
    curve = calibration()
    data = []
    with archive() as z:
        a = np.array(ANGLES)
        rows = provenance(a)
        for part in parts:
            raw = _read_scan(_member(z, part, "full.mat", parts))
            for ix in rows:
                sparse = np.full_like(raw, np.nan)
                sparse[provenance(a, [0])[0]] = raw[ix]
                angles, y, m = measure(sparse, curve, 4)
                assert np.array_equal(a, angles)
                data.append((y, m))
    y, m = (np.stack(v) for v in zip(*data))
    out = dict(y=y, m=m)
    for k in MODELS:
        q = four[k] >= 128
        masks = np.kron(q, np.ones((4, 4), bool))
        assert masks.shape == (len(parts) * len(STARTS), 512, 512)
        rows = []
        tests = []
        for i, p in enumerate(masks):
            d = []
            r = []
            for j, theta in enumerate(ANGLES):
                ray = deposition(theta)
                u = y[i, j] - project(ray, p)
                line = m[i, j]
                t = test_row(ray, p, y[i, j], line, RAD)
                r.append(t)
                if passed(norms(u, line), *RAD):
                    d.append(np.zeros((5, 140), np.int64))
                else:
                    d.append(np.stack(list(directions(u, line, *RAD))))
            rows.append(r)
            tests.append(d)
        out[k + "_rows"] = np.array(rows, np.int64)
        out[k + "_weights"] = np.stack(tests)
        out[k + "_bits"] = np.packbits(q.reshape(len(q), -1), axis=1)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dev", action="store_true")
    ag = cli.add_mutually_exclusive_group(required=True)
    ag.add_argument("--record", action="store_true")
    ag.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    parts, folder = lock(opts.dev)
    t = time.monotonic()
    four = load(folder, "four")
    load(folder, "five")
    out = collect(parts, four)
    store(folder, "evidence", out, opts.check, ["four", "five"], time.monotonic() - t)


if __name__ == "__main__":
    main()
