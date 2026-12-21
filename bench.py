"""Protocol, storage and per-object scoring for the few-view studies."""

from model import np, torch, prepare, Meter
from geometry import ROOT, STARTS, calibration, reference
from discs import digest, write, utc, archive, DEVELOPMENT, integrity, mask, scan
from physics import BUDGETS, LinearFan, schedule
from train import measure
from rescue import packed
import json
from scipy import ndimage as ndi

ROOTS = [
    "geometry.py",
    "model.py",
    "acquire.py",
    "discs.py",
    "train.py",
    "rescue.py",
    "physics.py",
    "bench.py",
    "allocation.json",
    "ALLOCATION.md",
    "six/plan.lock.json",
]


def jread(f):
    return json.loads(f.read_bytes())


def protocol(directory, files, config, device=None):
    directory.mkdir(exist_ok=True, parents=True)
    spec = dict(
        settings=config,
        groups=list(DEVELOPMENT),
        starts=list(STARTS),
        angles={str(n): schedule(n).tolist() for n in BUDGETS},
        sha256={k: digest(ROOT / k) for k in ROOTS + files},
    )
    file = directory / "protocol.json"
    if not file.exists():
        write(file, spec)
    if jread(file) != json.loads(json.dumps(spec)):
        raise SystemExit("code changed")
    print("Source protocol", digest(file), flush=True)
    return digest(file)


def data(n, device, starts=STARTS):
    curve = calibration()
    angles = schedule(n)
    out = {}
    with archive() as z:
        for part in DEVELOPMENT:
            out[part] = integrity(scan(z, part), angles, curve, starts)
    y, c = (np.concatenate(x, axis=0) for x in zip(*out.values()))
    return torch.as_tensor(y, device=device), torch.as_tensor(c, device=device)


def forecast(opset, callback, m, check=False):
    pred = {}
    valid = {}
    for n, op in opset.items():
        valid[str(n)] = op.validity(m.device)
        v, c = data(n, m.device)
        batch = callback(op, v, c, m)
        for k, r in batch.items():
            vals = r.cpu().numpy()
            assert vals.shape == (len(STARTS) * len(DEVELOPMENT), 128, 128)
            assert np.isfinite(vals).all()
            pred[f"{n}-{k}"] = packed(vals)
        stat = m.step("inference-" + str(n))
        print(
            "Views",
            n,
            "wall",
            round(stat["wall"], 2),
            "s",
            stat["temperature"],
            "C",
            stat["reserved"] // 2**20,
            "MiB",
            flush=True,
        )
    return pred, valid


def save_forecasts(output, protocol_id, pred, valid, m, utc_start):
    pf = output / "forecasts.npz"
    with pf.open("xb") as f:
        np.savez_compressed(f, **pred)
    write(
        output / "forecast.json",
        dict(utc=utc(), protocol=protocol_id, sha256=digest(pf), adjoint=valid),
    )
    write(
        output / "cost.json",
        dict(
            start=utc_start,
            torch=torch.__version__,
            colab=0,
            paid=0,
            device="cpu" if m.device == "cpu" else torch.cuda.get_device_name(0),
            points=m.points,
        ),
    )
    print("Forecast sealed", digest(pf), flush=True)


def get_forecasts(output):
    pf = output / "forecasts.npz"
    meta = jread(output / "forecast.json")
    assert meta["protocol"] == digest(output / "protocol.json") and meta[
        "sha256"
    ] == digest(pf)
    with np.load(pf, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def rerun(output, pred):
    a = get_forecasts(output)
    assert set(a) == set(pred)
    changes = [
        int(np.max(np.sum((a[k] >= 128) != (pred[k] >= 128), axis=(1, 2)))) for k in a
    ]
    print("Maximum threshold differences per image", max(changes))
    assert max(changes) <= 6


def answers():
    with archive() as z:
        out = [reference(mask(z, p), s) for p in DEVELOPMENT for s in STARTS]
    return np.stack(out)


def _scores(v, t):
    # Unsigned fixed point threshold 128 is equivalent to rounding 255*x at x=.5.
    r = measure(v >= 128, t)
    r["area_abs"] = abs(r["miss"] - r["extra"])
    r["components"] = ndi.label(v >= 128)[1] - ndi.label(t)[1]
    return r


def analysis(a, t, display=True):
    summary = {}
    rows = []
    for k in sorted(a):
        v = a[k]
        by = {p: [] for p in DEVELOPMENT}
        agg = {
            metric: 0
            for metric in (
                "errors",
                "miss",
                "extra",
                "area_abs",
                "large_missed",
                "large_invented",
            )
        }
        for j, (b, e) in enumerate(zip(v, t, strict=True)):
            p = DEVELOPMENT[j // len(STARTS)]
            u = _scores(b, e)
            rows.append(dict(method=k, part=p, angle=STARTS[j % len(STARTS)], **u))
            by[p].append(u["dice"])
            for h in agg:
                agg[h] += u[h]
        means = {p: float(np.mean(x)) for p, x in by.items()}
        summary[k] = dict(dice=float(np.mean(list(means.values()))), part=means, **agg)
    if display:
        for n in BUDGETS:
            for k in sorted(
                [q for q in a if q.startswith(str(n) + "-")],
                key=lambda q: -summary[q]["dice"],
            ):
                v = summary[k]
                print(
                    f"{k:20s}",
                    "%6.3f" % (v["dice"] * 100),
                    v["errors"],
                    v["large_missed"],
                    v["large_invented"],
                    " ".join(f"{d * 100:.2f}" for d in v["part"].values()),
                )
    return dict(metrics=summary, rows=rows)


def compare(candidate, rival, threshold=0.92, delta=0.015):
    gaps = {p: candidate["part"][p] - rival["part"][p] for p in DEVELOPMENT}
    wins = sum(v > 0 for v in gaps.values())
    diff = candidate["dice"] - rival["dice"]
    passed = (
        candidate["dice"] >= threshold
        and diff >= delta
        and wins >= 5
        and min(gaps.values()) >= -0.020
    )
    return dict(
        passed=passed, gap=diff, wins=wins, min_gap=min(gaps.values()), part=gaps
    )
