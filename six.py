"""Evaluate the frozen few-view protocol on B only. Never read H."""

from bench import *
from learned import Update, iterate
from fit_six import PARAMS, history, fit
from gain import recalibrate
import argparse

BASE = ROOT / "six"
METHOD = "plus"


def lock():
    return protocol(
        BASE,
        [
            "six.py",
            "gain.py",
            "sparse.py",
            "learned.py",
            "fit_six.py",
            "smoke_six.py",
            "six/CALIBRATION.md",
            "six/NEURAL.md",
            "six/classic/result.json",
            "six/calibrated/result.json",
        ],
        dict(PARAMS, chosen=METHOD),
    )


def loadnet(folder, role, dev):
    meta = jread(folder / "training.json")
    assert (
        meta["program"] == history()
        and meta["cfg"] == PARAMS
        and meta["seed"] == PARAMS["seeds"][role]
    )
    p = folder / "final.npz"
    assert digest(p) == meta["weights"] and p.stat().st_size < 2000000
    net = Update().eval()
    with np.load(p, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
    for p in net.parameters():
        assert torch.isfinite(p).all()
    return net.to(dev)


def estimate(net, op, y, c, controls=True):
    valid = op.support(c)
    z = iterate(net, op, y, c)
    original = z[-1].sigmoid() * valid
    final = op.sirt_box(y, valid, 28, original, relaxation=1.35)
    scores = dict(learned=original, plus=final, one=z[0].sigmoid() * valid)
    if controls:
        # Keep the actual center. Rotate the angular data order by one detector row.
        wrong = y.roll(1, dims=1)
        p = iterate(net, op, wrong, c)[-1].sigmoid() * valid
        scores["wrong"] = op.sirt_box(wrong, valid, 28, p, relaxation=1.35)
    return scores


def measurements(net):
    def score(op, v, c, m):
        y, b, g = recalibrate(op.degrees, op.device)
        batch = estimate(net, op, y, b)
        batch["old_gain"] = estimate(net, op, v, c, False)["plus"]
        return batch

    return score


def top(n):
    v = []
    for group in ("classic", "calibrated"):
        r = jread(BASE / group / "result.json")
        k = r["best"][str(n)]
        v.append((group, k, r["metrics"][k]))
    return max(v, key=lambda x: x[2]["dice"])


def scoring(output):
    pred = get_forecasts(output)
    result = analysis(pred, answers())
    comparisons = {}
    for n in BUDGETS:
        group, k, base = top(n)
        d = compare(result["metrics"][str(n) + "-" + METHOD], base)
        comparisons[str(n)] = dict(source=group, rival=k, base=base["dice"], **d)
    result["comparisons"] = comparisons
    result["pass_six"] = comparisons["6"]["passed"]
    print("Decision at six", comparisons["6"])
    return result


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    cli = argparse.ArgumentParser()
    ag = cli.add_mutually_exclusive_group(required=True)
    for k in ("lock", "train", "predict", "score", "check", "rerun"):
        ag.add_argument("--" + k, action="store_true")
    cli.add_argument("--role", choices=list(PARAMS["seeds"]), default="local")
    cli.add_argument("--cpu", action="store_true")
    a = cli.parse_args()
    ident = lock()
    output = BASE / a.role
    if a.lock:
        return
    if a.train:
        if a.cpu:
            raise SystemExit("training needs a GPU")
        fit(output, a.role)
        return
    if a.predict or a.rerun:
        if a.predict and (output / "forecasts.npz").exists():
            raise SystemExit("already scored")
        prepare()
        start = utc()
        m = Meter(1200 if a.cpu else 120, "cpu" if a.cpu else "cuda")
        net = loadnet(output, a.role, m.device)
        ops = {n: LinearFan(schedule(n), m.device) for n in BUDGETS}
        with torch.inference_mode():
            pred, adj = forecast(ops, measurements(net), m)
        print(m.step("end"))
        if a.predict:
            if not (output / "protocol.json").exists():
                with (output / "protocol.json").open("xb") as f:
                    f.write((BASE / "protocol.json").read_bytes())
            assert digest(output / "protocol.json") == ident
            save_forecasts(output, ident, pred, adj, m, start)
            return
        rerun(output, pred)
    else:
        loadnet(output, a.role, "cpu")
    result = scoring(output)
    path = output / "result.json"
    if a.score:
        write(path, result)
    else:
        assert jread(path) == result
        print("PASS score replay")


if __name__ == "__main__":
    main()
