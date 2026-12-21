"""Prespecified physics-only update of the frozen pilot network on seven B parts."""

from model import Fan, Meter, UNet, prepare, torch, np, ORDER
from train import measure, restore
from geometry import ROOT, STARTS, calibration, reference
from discs import DEVELOPMENT, archive, scan, mask, integrity, write, digest, utc
import argparse, json

ANG = {**ORDER, "gap": np.r_[0:31, 61.5, 93.0, 124.5, 156.0]}
RES = ROOT / "rescue"
BASE = (
    "discs.py",
    "geometry.py",
    "train.py",
    "model.py",
    "acquire.py",
    "ALLOCATION.md",
    "pilot/protocol.json",
    "pilot/final.npz",
    "pilot/training.json",
    "rescue.py",
    "rescue/plan.lock.json",
)


def lock():
    identities = {k: digest(ROOT / k) for k in BASE}
    recipe = dict(
        files=identities,
        angles={k: v.tolist() for k, v in ANG.items()},
        starts=list(STARTS),
        parts=list(DEVELOPMENT),
    )
    file = RES / "protocol.json"
    if not file.exists():
        write(file, recipe)
    assert recipe == json.loads(file.read_bytes())
    print("Source protocol", digest(file))
    return digest(file)


def sirt(op, v, c, steps, dispersed=False, init=None, meter=None):
    valid = op.support(c)
    r = op.project(valid).clamp_min(0.18)
    x = torch.zeros_like(valid) if init is None else init
    for i in range(steps):
        z = op.back((v - op.project(x)) / r)
        dx = 0.5 * (z[:, :31].mean(1) + z[:, 31:].mean(1)) if dispersed else z.mean(1)
        x = (x + 1.6 * dx).clamp(0, 1) * valid
        if meter and i % 128 == 127 and (ROOT / "PAUSE").exists():
            meter.step("interrupt")
    return x


def packed(x):
    return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)


@torch.inference_mode()
def predict(m, check=False):
    dev = m.device
    net = UNet().to(dev).eval()
    restore(net)
    curve = calibration()
    ops = {k: Fan(angles, dev) for k, angles in ANG.items()}
    out = {}
    meta = {}
    with archive() as z:
        for name in DEVELOPMENT:
            s = scan(z, name)
            forecast = {}
            meta[name] = {}
            for group, op in ops.items():
                y, b = integrity(s, ANG[group], curve)
                v = torch.as_tensor(y, device=dev)
                c = torch.as_tensor(b, device=dev)
                meta[name][group] = b.tolist()
                u = op.features(v, c)
                if group in ("sector", "extend", "spread"):
                    forecast[group] = net(u).sigmoid() * op.support(c)
                if group == "spread":
                    bad = torch.cat([v[:, :31], v[:, 31:].flip(1)], dim=1)
                    forecast["wrong"] = net(op.features(bad, c)).sigmoid() * op.support(
                        c
                    )
                    forecast["correct"] = sirt(
                        op, v, c, 64, True, forecast["spread"], m
                    )
                    forecast["spread_plain256"] = sirt(op, v, c, 256, meter=m)
                forecast[group + "_fbp"] = u[:, 6] * op.support(c)
                forecast[group + "_plain32"] = op.sirt(v, c)
                forecast[group + "_w256"] = sirt(
                    op, v, c, 256, group in ("spread", "gap"), meter=m
                )
                m.step(name + "-" + group)
            for k, v in forecast.items():
                out[name + "_" + k] = packed(v.cpu().numpy())
            r = m.points[-1]
            print(name, round(r["wall"], 2), "s", r["temperature"], "C", flush=True)
    return out, meta


def assessment(mapping):
    rows = []
    with archive() as z:
        for part in DEVELOPMENT:
            m = mask(z, part)
            for i, a in enumerate(STARTS):
                t = reference(m, a)
                row = dict(part=part, angle=a)
                for k, v in mapping.items():
                    if k.startswith(part + "_"):
                        row[k[4:]] = measure(v[i] >= 128, t)
                rows.append(row)
    summary = {}
    for k in sorted(set(rows[0]) - {"angle", "part"}):
        by = {
            p: float(np.mean([r[k]["dice"] for r in rows if r["part"] == p]))
            for p in DEVELOPMENT
        }
        summary[k] = dict(
            dice=float(np.mean(list(by.values()))),
            part=by,
            **{
                metric: sum(r[k][metric] for r in rows)
                for metric in (
                    "errors",
                    "miss",
                    "extra",
                    "large_missed",
                    "large_invented",
                )
            },
        )
    rank = sorted(summary, key=lambda k: -summary[k]["dice"])
    for k in rank:
        v = summary[k]
        print(
            f"{k:19s}",
            round(v["dice"] * 100, 3),
            v["errors"],
            v["large_missed"],
            v["large_invented"],
            " ".join(f"{d * 100:.2f}" for d in v["part"].values()),
        )
    best = max(["spread_w256", "gap_w256"], key=lambda k: summary[k]["dice"])
    gain = summary["correct"]["dice"] - summary[best]["dice"]
    net = summary["correct"]["dice"] - summary["spread"]["dice"]
    wins = sum(
        summary["correct"]["part"][p] > summary[best]["part"][p] for p in DEVELOPMENT
    )
    passed = (
        gain >= 0.01
        and net >= 0.01
        and summary["correct"]["dice"] >= 0.90
        and wins >= 5
    )
    print("Best cold", best, "gain", gain, "net", net, "wins", wins, "passed", passed)
    return dict(
        passed=passed,
        versus=best,
        delta=gain,
        over_network=net,
        wins=wins,
        metrics=summary,
        rows=rows,
    )


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    cli = argparse.ArgumentParser()
    ag = cli.add_mutually_exclusive_group(required=True)
    for k in ("lock", "predict", "score", "check", "rerun"):
        ag.add_argument("--" + k, action="store_true")
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    protocol = lock()
    if args.lock:
        return
    pf = RES / "forecasts.npz"
    fr = RES / "forecast.json"
    rf = RES / "result.json"
    if args.predict or args.rerun:
        if args.predict and (pf.exists() or fr.exists()):
            raise SystemExit("forecasts already saved")
        prepare()
        start = utc()
        m = Meter(720 if not args.cpu else 5400, "cpu" if args.cpu else "cuda")
        pred, meta = predict(m, args.rerun)
        end = m.step("end")
        print("End", end, flush=True)
        if args.predict:
            with pf.open("xb") as f:
                np.savez_compressed(f, **pred)
            write(
                fr, dict(protocol=protocol, sha256=digest(pf), utc=utc(), center=meta)
            )
            write(
                RES / "cost.json",
                dict(
                    utc=start,
                    colab=0,
                    paid=0,
                    device="cpu" if args.cpu else torch.cuda.get_device_name(0),
                    torch=torch.__version__,
                    points=m.points,
                ),
            )
            print("Forecast sealed", digest(pf))
            return
    receipt = json.loads(fr.read_bytes())
    assert receipt["sha256"] == digest(pf) and receipt["protocol"] == protocol
    with np.load(pf, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    if args.rerun:
        assert set(arrays) == set(pred)
        # Compare actual post-threshold disagreements, capped at five pixels per image.
        changed = max(
            int(np.max(np.sum((v >= 128) != (pred[k] >= 128), axis=(1, 2))))
            for k, v in arrays.items()
        )
        print("Maximum threshold differences per image", changed)
        assert changed <= 5
    result = assessment(arrays)
    if args.score:
        write(rf, result)
    else:
        original = json.loads(rf.read_bytes())
        assert original == result
        print("PASS receipt replay")


if __name__ == "__main__":
    main()
