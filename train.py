"""Fixed-step synthetic training and measured teaching scan comparison.

Cache holds model arrays, training checkpoints and visualizations. Public
receipts retain grouped statistics, code identities, masks and CPU/GPU costs.
"""

from model import *
from geometry import (
    teaching,
    load,
    reference,
    acquisition,
    calibration,
    TEACH,
    STARTS,
    ROOT,
)
from scipy import ndimage as ndi
from datetime import datetime, timezone
import math
import argparse, hashlib


STEPS = 1536
SEED = 624713
BATCH = 12
OUT = ROOT / "pilot"
TMP = ROOT / "cache/pilot"
TASKS = ("spread", "sector", "extend", "spread", "extend", "spread", "sector", "spread")
SAVED = (384, 768, 1152, STEPS)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def save(k, v):
    p = OUT / k
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def lock(check):
    lock = dict(
        seed=SEED,
        steps=STEPS,
        batch=BATCH,
        order=TASKS,
        save=SAVED,
        hash={
            p: sha(ROOT / p)
            for p in (
                "train.py",
                "model.py",
                "geometry.py",
                "geometry_check.py",
                "smoke.py",
                "acquire.py",
                "pilot/plan.lock.json",
            )
        },
    )
    p = OUT / "protocol.json"
    if check or p.exists():
        assert json.loads(p.read_bytes()) == json.loads(json.dumps(lock))
    else:
        save("protocol.json", lock)
    print("Source lock", sha(p), flush=True)


def fit(net, ops, meter):
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.00125, weight_decay=0.001, foreach=False
    )
    losses = []
    events = []
    for i in range(1, STEPS + 1):
        group = TASKS[(i - 1) % len(TASKS)]
        op = ops[group]
        y, c, x = generate(op, BATCH)
        u = op.features(y, c)
        optimizer.zero_grad(set_to_none=True)
        a = i / STEPS
        lr = 0.00008 + 0.00117 * (0.5 + 0.5 * math.cos(math.pi * a))
        for g in optimizer.param_groups:
            g["lr"] = lr
        z = net(u)
        cost = criterion(z, x)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, foreach=False)
        optimizer.step()
        losses.append(cost.detach())
        if i % 64 == 0 or i == 1:
            stats = meter.step("step-" + str(i))
            avg = float(torch.stack(losses).mean())
            assert np.isfinite(avg)
            print(
                "Train",
                i,
                "loss",
                round(avg, 5),
                "wall",
                round(stats["wall"], 2),
                "peak",
                stats["reserved"],
                "C",
                stats["temperature"],
                flush=True,
            )
            events.append(dict(step=i, loss=avg, lr=lr))
            losses = []
        if i in SAVED:
            values = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
            np.savez(TMP / f"step{i}.npz", **values)
    return events


def restore(net):
    file = OUT / "final.npz"
    with np.load(file, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)


def blobs(a, min_area=40):
    z, n = ndi.label(a)
    out = []
    for i in range(1, n + 1):
        v = z == i
        if int(v.sum()) >= min_area:
            out.append(v)
    return out


def measure(prob, ref):
    p = prob >= 0.5
    k = int((p & ref).sum())
    dice = 2 * k / max(1, int(p.sum()) + int(ref.sum()))
    miss = int((~p & ref).sum())
    add = int((p & ~ref).sum())
    fp = sum(float(ref[v].mean()) < 0.2 for v in blobs(p))
    fn = sum(float(p[v].mean()) < 0.2 for v in blobs(ref))
    return dict(
        dice=dice,
        errors=miss + add,
        miss=miss,
        extra=add,
        large_missed=fn,
        large_invented=fp,
    )


@torch.inference_mode()
def score(net, ops, meter):
    net.eval()
    dev = next(net.parameters()).device
    curve = calibration()
    array = {}
    rows = []
    with teaching() as z:
        for name in TEACH:
            s = load(z, name)
            forecast = {}
            for group in ORDER:
                rays, centers = zip(*(acquisition(s, a, group, curve) for a in STARTS))
                v = torch.as_tensor(np.stack(rays), device=dev, dtype=torch.float32)
                c = torch.as_tensor(np.stack(centers), device=dev, dtype=torch.float32)
                op = ops[group]
                forecast[group + "_sirt"] = op.sirt(v, c)
                forecast[group + "_fbp"] = op.features(v, c)[:, 6] * op.support(c)
                if group != "uniform":
                    forecast[group] = net(op.features(v, c)).sigmoid() * op.support(c)
                    if group == "spread":
                        bad = torch.cat([v[:, :31], v[:, 31:].flip(1)], dim=1)
                        forecast["wrong"] = net(
                            op.features(bad, c)
                        ).sigmoid() * op.support(c)
            pred = {k: v.cpu().numpy() for k, v in forecast.items()}
            # No scoring label enters any forward call, including registration.
            labels = load(z, name, "label")
            for j, a in enumerate(STARTS):
                t = reference(labels, a)
                row = dict(part=name, angle=a)
                ident = f"{name}_{a}"
                array[ident + "_ref"] = t.astype(np.uint8)
                for k, v in pred.items():
                    row[k] = measure(v[j], t)
                    array[ident + "_" + k] = np.rint(np.clip(v[j], 0, 1) * 255).astype(
                        np.uint8
                    )
                rows.append(row)
            meter.step(name)
    summary = {}
    for k in pred:
        by = {
            p: float(np.mean([r[k]["dice"] for r in rows if r["part"] == p]))
            for p in TEACH
        }
        summary[k] = dict(
            dice=float(np.mean(list(by.values()))),
            part=by,
            **{
                metric: sum(r[k][metric] for r in rows)
                for metric in ("errors", "large_missed", "large_invented")
            },
        )
    diff = summary["spread"]["dice"] - summary["extend"]["dice"]
    wins = sum(
        summary["spread"]["part"][p] > summary["extend"]["part"][p] for p in TEACH
    )
    passed = bool(summary["spread"]["dice"] >= 0.8 and diff >= 0.04 and wins >= 3)
    print("Means", {k: round(z["dice"], 5) for k, z in summary.items()})
    print("Gain", diff, "wins", wins, "passed", passed)
    return dict(passed=passed, delta=diff, wins=wins, metrics=summary, rows=rows), array


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--check", action="store_true", help="Re-score from the frozen arrays"
    )
    cli.add_argument("--cpu", action="store_true", help="CPU replay only")
    opt = cli.parse_args()
    if opt.cpu and not opt.check:
        raise ValueError("use --check with --cpu")
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True, parents=True)
    lock(opt.check)
    if not opt.check and (OUT / "result.json").exists():
        raise SystemExit("scored already, use --check")
    begin = stamp()
    dev = "cpu" if opt.cpu else "cuda"
    prepare(SEED)
    meter = Meter(480, dev)
    ops = {k: Fan(angles, dev) for k, angles in ORDER.items()}
    net = UNet().to(dev)
    print("Parameters", sum(x.numel() for x in net.parameters()), flush=True)
    if opt.check:
        restore(net)
        meter.step("loaded")
    else:
        start = meter.step("train")
        events = fit(net, ops, meter)
        end = meter.step("freeze")
        c = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        with (OUT / "final.npz").open("xb") as f:
            np.savez(f, **c)
        save(
            "training.json",
            dict(
                train_wall=end["wall"] - start["wall"],
                losses=events,
                final_sha256=sha(OUT / "final.npz"),
                time=stamp(),
            ),
        )
    ans, arrays = score(net, ops, meter)
    final = meter.step("end")
    print("Finish", final)
    if opt.check:
        expected = json.loads((OUT / "result.json").read_bytes())
        training = json.loads((OUT / "training.json").read_bytes())
        assert sha(OUT / "final.npz") == training["final_sha256"]
        assert ans["passed"] == expected["passed"]
        for k, r in ans["metrics"].items():
            for part, v in r["part"].items():
                assert abs(v - expected["metrics"][k]["part"][part]) < 0.001
        print("PASS score replay")
    else:
        save("result.json", ans)
        np.savez_compressed(OUT / "images.npz", **arrays)
        save(
            "cost.json",
            dict(
                begin=begin,
                end=stamp(),
                device=torch.cuda.get_device_name(0),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                numpy=np.__version__,
                colab=0,
                paid=0,
                measurements=meter.points,
            ),
        )


if __name__ == "__main__":
    main()
