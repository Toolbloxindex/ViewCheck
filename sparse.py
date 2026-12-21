"""Prespecified classical references."""

import argparse
from bench import *
from physics import rivals, PENALTIES, STEPS

OUT = ROOT / "six/classic"


def lock():
    return protocol(OUT, ["sparse.py"], dict(tv_penalties=list(PENALTIES), steps=STEPS))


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
            pred, adj = forecast(ops, rivals, m)
        print(m.step("end"))
        if a.predict:
            save_forecasts(OUT, ident, pred, adj, m, start)
            return
        rerun(OUT, pred)
    data = get_forecasts(OUT)
    result = analysis(data, answers())
    summary = result["metrics"]
    result["best"] = {
        str(n): max(
            [k for k in data if k.startswith(str(n) + "-")],
            key=lambda k: summary[k]["dice"],
        )
        for n in BUDGETS
    }
    print("Selected reference rules", result["best"])
    path = OUT / "result.json"
    if a.score:
        write(path, result)
    else:
        assert jread(path) == result
        print("PASS score replay")


if __name__ == "__main__":
    main()
