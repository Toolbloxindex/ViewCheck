"""Train only on simulated parts. No measured-data directory is needed or consulted."""

from learned import Update, synthetic, iterate, combined_loss
from physics import LinearFan, schedule, BUDGETS
from model import np, torch, prepare, Meter
import math, sys, hashlib, time, json
from pathlib import Path
from datetime import datetime, timezone

PARAMS = dict(
    steps=2048,
    seeds={"local": 783201, "replica": 290143},
    batch=12,
    pattern=[6, 4, 6, 8, 6, 4, 6, 12, 8, 6, 4],
    lr_start=0.00115,
    lr_end=0.00006,
)
SOURCES = [
    "acquire.py",
    "geometry.py",
    "model.py",
    "physics.py",
    "learned.py",
    "fit_six.py",
]


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def history():
    return {f: digest(Path(__file__).resolve().parent / f) for f in SOURCES}


def fit(where, label):
    if not __debug__:
        raise SystemExit("use assertions")
    cfg = PARAMS
    seed = cfg["seeds"][label]
    begin = stamp()
    prepare(seed)
    folder = Path(where)
    folder.mkdir(exist_ok=True, parents=True)
    artifact = folder / "final.npz"
    if artifact.exists() or (folder / "training.json").exists():
        raise FileExistsError("weights already saved")
    m = Meter(710, "cuda")
    device = torch.cuda.get_device_name(0)
    ops = {k: LinearFan(schedule(k), "cuda") for k in BUDGETS}
    net = Update().cuda()
    count = sum(x.numel() for x in net.parameters())
    print("Device", device, "parameters", count, "seed", seed, flush=True)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr_start"], weight_decay=0.001, foreach=False
    )
    initial = m.step("fit")
    records = []
    losses = []
    for i in range(1, cfg["steps"] + 1):
        alpha = i / cfg["steps"]
        lr = cfg["lr_end"] + (cfg["lr_start"] - cfg["lr_end"]) * 0.5 * (
            1 + math.cos(math.pi * alpha)
        )
        for g in optimizer.param_groups:
            g["lr"] = lr
        op = ops[cfg["pattern"][(i - 1) % len(cfg["pattern"])]]
        v, c, target = synthetic(op, cfg["batch"], (i - 1) % 3)
        optimizer.zero_grad(set_to_none=True)
        logits = iterate(net, op, v, c)
        loss = combined_loss(logits, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, foreach=False)
        optimizer.step()
        losses.append(loss.detach())
        if i % 64 == 0 or i in (1, 8):
            stat = m.step(str(i))
            avg = float(torch.stack(losses).mean())
            assert np.isfinite(avg)
            print(
                "Train",
                i,
                "loss",
                round(avg, 6),
                "wall",
                round(stat["wall"], 2),
                "peak",
                stat["reserved"],
                "C",
                stat["temperature"],
                flush=True,
            )
            records.append(dict(step=i, loss=avg, lr=lr))
            losses = []
    end = m.step("freeze")
    with artifact.open("xb") as f:
        np.savez(
            f, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        )
    final = m.step("end")
    record = dict(
        program=history(),
        cfg=cfg,
        label=label,
        seed=seed,
        device=device,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        numpy=np.__version__,
        start=begin,
        end=stamp(),
        driver=final["wall"],
        fit=end["wall"] - initial["wall"],
        cpu=final["cpu"],
        parameters=count,
        updates=records,
        points=m.points,
        weights=digest(artifact),
    )
    with (folder / "training.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")
    print("Training complete", record["weights"], record["fit"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python fit_six.py DIR local|replica")
    fit(sys.argv[1], sys.argv[2])
