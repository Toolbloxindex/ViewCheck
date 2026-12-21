"""Only calibrated detector inputs enter this stage. No reference member is read."""

from guard import (
    BASE,
    ANGLES,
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
from model import torch, prepare, Meter
from physics import LinearFan
from six import loadnet, estimate
from gain import correct
from rescue import packed


def inputs(parts, n):
    angles = np.array(ANGLES[:n])
    curve = calibration()
    obs = []
    rows = provenance(angles)
    if n == 4:
        assert set(rows.ravel()).isdisjoint(provenance(np.array([22.5])).ravel())
    with archive() as z:
        for part in parts:
            raw = _read_scan(_member(z, part, "full.mat", parts))
            limited = np.full_like(raw, np.nan)
            limited[rows] = raw[rows]
            batch = correct(limited, angles, curve)
            obs.append(batch)
    v, c, g = (np.concatenate(a, axis=0) for a in zip(*obs))
    return angles, v, c, g


@torch.inference_mode()
def models(parts, n):
    prepare(624713)
    meter = Meter(750, "cpu")
    torch.use_deterministic_algorithms(True)
    net = loadnet(BASE / "six/local", "local", "cpu")
    angles, v, c, g = inputs(parts, n)
    op = LinearFan(angles, "cpu")
    op.validity("cpu")
    output = {k: [] for k in MODELS}
    for lo in range(0, len(v), len(STARTS)):
        y = torch.as_tensor(v[lo : lo + len(STARTS)])
        b = torch.as_tensor(c[lo : lo + len(STARTS)])
        result = estimate(net, op, y, b, False)["plus"]
        valid = op.support(b)
        w = 0.0012
        t = op.tv(y, valid, w)
        t = op.tv(y, valid, w, 128, t, 1.5 * w)
        t = op.tv(y, valid, w, 192, t, 4 * w)
        for k, q in zip(MODELS, (result, t)):
            assert torch.isfinite(q).all() and q.shape == (4, 128, 128)
            output[k].append(packed(q.cpu().numpy()))
        meter.step(parts[lo // len(STARTS)])
    out = {k: np.concatenate(output[k]) for k in MODELS}
    out.update(center=c, gain=g, views=angles)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["four", "five"])
    cli.add_argument("--dev", action="store_true")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--check", action="store_true")
    a = cli.parse_args()
    parts, folder = lock(a.dev)
    start = time.monotonic()
    if a.stage == "five":
        load(folder, "four")
    n = 4 if a.stage == "four" else 5
    output = models(parts, n)
    if a.dev and n == 4:
        for k, d, key in [
            ("neural", "local", "4-plus"),
            ("conventional", "calibrated", "4-binary1"),
        ]:
            with np.load(BASE / f"six/{d}/forecasts.npz", allow_pickle=False) as f:
                # Floating point implementations may differ near the threshold.
                delta = np.count_nonzero((output[k] >= 128) != (f[key] >= 128))
                print("CPU vs pilot binary pixel differences", k, delta)
                assert delta < output[k].size * 0.005
    store(
        folder,
        a.stage,
        output,
        a.check,
        [] if n == 4 else ["four"],
        time.monotonic() - start,
    )


if __name__ == "__main__":
    main()
