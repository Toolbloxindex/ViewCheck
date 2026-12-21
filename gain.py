"""Estimate per-part attenuation drift from unperforated shoulders."""

from bench import *
from geometry import center, pathlength, observed
from discs import provenance
from physics import rivals
import argparse

OUT = ROOT / "six/calibrated"


def shoulder(sample, angles, curve):
    if not np.isfinite(sample).all():
        raise ValueError("unobserved input")
    c = center(sample, angles)
    t = pathlength(c, angles)
    shoulder = (t >= 175) & (t <= 240)
    if np.count_nonzero(shoulder) < 8 * len(angles):
        raise ValueError("no shoulder")
    g = np.median(sample[shoulder] / np.interp(t[shoulder], curve[1], curve[0]))
    g = float(np.clip(g, 0.93, 1.08))
    p, c = observed(sample / g, angles, curve, c)
    return p, c.astype(np.float32), g


def correct(s, angles, curve, starts=STARTS):
    out = []
    for ix in provenance(angles, starts):
        v = shoulder(s[ix], angles, curve)
        alt = np.full_like(s, np.nan)
        alt[ix] = s[ix]
        w = shoulder(alt[ix], angles, curve)
        assert all(np.array_equal(a, b) for a, b in zip(v, w))
        out.append(v)
    return tuple(np.stack(x) for x in zip(*out))


def recalibrate(angles, device, starts=STARTS):
    curve = calibration()
    with archive() as z:
        a = [correct(scan(z, p), angles, curve, starts) for p in DEVELOPMENT]
    v, c, g = (np.concatenate(x, axis=0) for x in zip(*a))
    return torch.as_tensor(v, device=device), torch.as_tensor(c, device=device), g


def compare_calibrations(klist, method):
    t = torch.tensor(answers(), dtype=torch.float32)
    table = {}
    for n in klist:
        op = LinearFan(schedule(n), "cpu")
        v0, _ = data(n, "cpu")
        v, _, g = method(op.degrees, "cpu")
        f = op.emit(t)
        split = lambda x: x.view(len(DEVELOPMENT), -1)

        def err(w):
            r = split(w - f)
            return dict(
                rms=list(map(float, r.square().mean(1).sqrt())),
                mass_ratio=list(map(float, split(w).sum(1) / split(f).sum(1))),
            )

        table[str(n)] = dict(
            gain=g.reshape(len(DEVELOPMENT), -1).tolist(), before=err(v0), after=err(v)
        )
    return table


def lock():
    return protocol(
        OUT,
        ["gain.py", "sparse.py", "six/classic/result.json"],
        dict(
            chord=[175, 240],
            ratio="median",
            clip=[0.93, 1.08],
            baseline="same classical rules as sparse.py",
        ),
    )


def measured(op, y, c, m):
    v, c, g = recalibrate(op.degrees, op.device)
    return rivals(op, v, c, m)


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    cli = argparse.ArgumentParser()
    ag = cli.add_mutually_exclusive_group(required=True)
    for k in ("lock", "predict", "score", "check", "rerun"):
        ag.add_argument("--" + k, action="store_true")
    cli.add_argument("--cpu", action="store_true")
    a = cli.parse_args()
    ident = lock()
    if a.lock:
        return
    if a.predict or a.rerun:
        if a.predict and (OUT / "forecasts.npz").exists():
            raise SystemExit("already scored")
        prepare()
        start = utc()
        m = Meter(5400 if a.cpu else 420, "cpu" if a.cpu else "cuda")
        ops = {n: LinearFan(schedule(n), m.device) for n in BUDGETS}
        with torch.inference_mode():
            pred, adj = forecast(ops, measured, m)
        print(m.step("end"))
        if a.predict:
            save_forecasts(OUT, ident, pred, adj, m, start)
            return
        rerun(OUT, pred)
    arrays = get_forecasts(OUT)
    result = analysis(arrays, answers())
    summary = result["metrics"]
    result["best"] = {
        str(n): max(
            [k for k in arrays if k.startswith(str(n) + "-")],
            key=lambda k: summary[k]["dice"],
        )
        for n in BUDGETS
    }
    result["correction"] = compare_calibrations(BUDGETS, recalibrate)
    print("Selected reference rules", result["best"])
    path = OUT / "result.json"
    if a.score:
        write(path, result)
    else:
        expected = jread(path)
        ca = result.pop("correction")
        cb = expected.pop("correction")
        assert expected == result
        for n in ca:
            for tag in ("before", "after"):
                for stat in ("rms", "mass_ratio"):
                    np.testing.assert_allclose(
                        ca[n][tag][stat], cb[n][tag][stat], rtol=0.00002
                    )
        print("PASS score replay")


if __name__ == "__main__":
    main()
