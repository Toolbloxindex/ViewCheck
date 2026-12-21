"""Evaluate strictly B-only high-resolution stress tests separately from training."""

from bench import *
from precision import STEPS, PENALTIES, FineFan, strict_rows, improve
from discs import _member
from photo import paired_photo
from gain import correct
import argparse

BASE = ROOT / "sharp"
LOCKED = ROOT / "six"


def lock():
    return protocol(
        BASE,
        [
            "six.py",
            "gain.py",
            "sparse.py",
            "learned.py",
            "fit_six.py",
            "six/calibrated/forecasts.npz",
            "six/local/forecasts.npz",
            "six/local/final.npz",
            "six/local/training.json",
            "six/protocol.json",
            "sharp/plan.lock.json",
            "precision.py",
            "refined.py",
            "photo.py",
            "optical/photo_test.py",
        ],
        dict(
            n=6,
            grid=list(PENALTIES),
            steps=STEPS,
            lambda_grid=PENALTIES,
            group_size=4,
            rule="all cold + classical-warm vs plus + network-warm",
        ),
    )


def rowdata():
    curve = calibration()
    angles = schedule(6)
    out = []
    with archive() as z:
        for part in DEVELOPMENT:
            s = scan(z, part)
            v, c = strict_rows(s, angles, curve)
            v0, c0, _ = correct(s, angles, curve)
            assert np.max(
                np.abs(v.reshape(4, 6, 140, 4).mean(-1) - v0)
            ) < 3e-6 and np.array_equal(c, c0)
            out.append((v, c))
    return tuple(np.concatenate(x, 0) for x in zip(*out))


def bases():
    c = get_forecasts(LOCKED / "calibrated")["6-binary2"]
    n = get_forecasts(LOCKED / "local")["6-plus"]
    return c, n


def future(device, meter):
    y, c = rowdata()
    v, ctr, classic, net = [
        torch.as_tensor(z, device=device, dtype=torch.float32) for z in (y, c, *bases())
    ]
    classic /= 255
    net /= 255
    pred, adj = {}, {}
    for size in (128, 256, 512):
        op = FineFan(schedule(6), device, size)
        adj[str(size)] = op.check_operator()
        arrays = {}
        for i, k in enumerate(DEVELOPMENT):
            sl = slice(4 * i, 4 * i + 4)
            batch = improve(op, v[sl], ctr[sl], classic[sl], net[sl], meter)
            for name, img in batch.items():
                values = packed(img.cpu().numpy())
                assert values.shape == (4, 128, 128)
                arrays.setdefault(name, []).append(values)
            e = meter.step(k + "-" + str(size))
            print(
                k,
                size,
                round(e["wall"], 2),
                e["temperature"],
                e["reserved"] // 2**20,
                flush=True,
            )
        for k, r in arrays.items():
            assert len(r) == len(DEVELOPMENT)
            pred[f"6-{k}-{size}"] = np.concatenate(r, 0)
    return pred, adj


def optical(pred, base):
    parts = {}
    with archive() as z:
        for i, p in enumerate(DEVELOPMENT):
            s = slice(4 * i, 4 * i + 4)
            r = paired_photo(
                pred[s] >= 128, base[s] >= 128, _member(z, p, "photo.png", DEVELOPMENT)
            )
            parts[p] = dict(
                mean=r["mean_delta"],
                minimum=r["common_translation"]["minimum"],
                lower2=r["uncertainty"]["2"]["mean_lower"],
                warnings=r["photo"]["flags"],
            )

    def avg(key):
        return float(np.mean([x[key] for x in parts.values()]))

    return dict(
        parts=parts, mean=avg("mean"), worst_shift=avg("minimum"), lower2=avg("lower2")
    )


def score():
    data = get_forecasts(BASE)
    cc, nn = bases()
    data["6-c-old"] = cc
    data["6-n-old"] = nn
    a = analysis(data, answers())
    summary = a["metrics"]

    def top(name):
        return max(
            (k for k in sorted(data) if k.startswith("6-" + name + "-")),
            key=lambda k: summary[k]["dice"],
        )

    classic, learned = top("c"), top("n")
    a.update(classic=classic, learned=learned)
    decisions = {}
    for name in sorted({"6-n-old", learned}):
        decision = compare(summary[name], summary[classic], threshold=0.0)
        verify = optical(data[name], data[classic])
        if verify["worst_shift"] <= 0 or verify["mean"] <= 0:
            decision["passed"] = False
        decisions[name] = dict(**decision, optical=verify)
        print(
            name,
            classic,
            decision["passed"],
            decision["wins"],
            decision["gap"],
            verify["mean"],
            verify["worst_shift"],
        )
    a["decisions"] = decisions
    a["eight_control"] = jread(LOCKED / "calibrated" / "result.json")["metrics"][
        "8-binary2"
    ]
    return a


def test():
    prepare()
    # Do not open any physical mask in the operator check.
    y, c = rowdata()
    print("Measurements", y.shape, c.shape)
    for size in (128, 256, 512):
        op = FineFan(schedule(6), "cpu", size)
        print(size, op.check_operator())
        if size == 128:
            ref = LinearFan(schedule(6), "cpu")
            x = torch.rand(2, 128, 128)
            delta = float((op.emit(x) - ref.emit(x)).abs().max())
            print("128 implementation drift", delta)
            assert delta < 3e-5
            m = Meter(30, "cpu")
            arr = improve(op, torch.tensor(y[:2]), torch.tensor(c[:2]), x, x, m)
            assert torch.equal(arr["c-dart"], arr["n-dart"])
    print("PASS shape, adjoint, DART symmetry, raw resampling and visibility")


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    cli = argparse.ArgumentParser()
    ag = cli.add_mutually_exclusive_group(required=True)
    for k in ("test", "lock", "predict", "score", "check", "rerun"):
        ag.add_argument("--" + k, action="store_true")
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    if args.test:
        test()
        return
    ident = lock()
    if args.lock:
        return
    if args.predict or args.rerun:
        if args.predict and (BASE / "forecasts.npz").exists():
            raise FileExistsError("Forecast sealed")
        prepare()
        start = utc()
        m = Meter(18000 if args.cpu else 1120, "cpu" if args.cpu else "cuda")
        with torch.inference_mode():
            p, r = future(m.device, m)
        m.step("end")
        if args.predict:
            save_forecasts(BASE, ident, p, r, m, start)
        else:
            rerun(BASE, p)
        return
    res = score()
    if args.score:
        write(BASE / "result.json", res)
    else:
        assert jread(BASE / "result.json") == res
        print("PASS complete score replay")


if __name__ == "__main__":
    main()
