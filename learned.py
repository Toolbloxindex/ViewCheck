"""Parametric simulator and a shared recurrent image update for a few true fan views."""

from model import torch, nn, F, np, R, N, UNet, block, criterion
import math


def synthetic(op, batch=12, kind=0):
    """No detector, image or sampling mask is read from measured objects here."""
    device = op.device
    shp = (batch, 1, 1, 1)
    k = 17

    def u(n=1):
        return torch.rand((batch, n, 1, 1), device=device)

    def warp(size):
        d = torch.randn((batch, 2, size, size), device=device)
        return F.interpolate(d, size=(N, N), mode="bicubic", align_corners=False)

    center = 25 * (torch.rand((batch, 2), device=device) - 0.5)
    x = op.x - center[:, 0, None, None]
    y = op.y - center[:, 1, None, None]
    nd = torch.randint(2, k + 1, shp, device=device)
    on = torch.arange(k, device=device)[None, :, None, None] < nd
    a = torch.pi * (2 * u(k) - 1)
    r = torch.sqrt(u(k)) * (160 + 34 * u())
    px = r * a.cos()
    py = r * a.sin()
    if kind == 0:
        jit = warp(5) * u() * 1.8
    elif kind == 1:
        jit = warp(7) * u() * 9 + warp(14) * u() * 2.2
    else:
        jit = warp(6) * u() * 16 + warp(17) * u() * 4
    dx = x[:, None] - px + jit[:, 0:1]
    dy = y[:, None] - py + jit[:, 1:2]
    base = torch.pi * u()
    if kind == 1:
        # Erode a stochastic Voronoi mosaic. Each cell has finite radius.
        aspect = 0.62 + 0.65 * u()
        e = base.cos() * dx + base.sin() * dy
        f = (-base.sin() * dx + base.cos() * dy) * aspect
        dist = torch.where(on, torch.sqrt(e * e + f * f), 1000.0)
        best = torch.topk(dist, k=2, dim=1, largest=False, sorted=True).values
        cut = 8 + u()[:, 0] * 22
        signed = torch.maximum(
            best[:, 0] - (32 + u()[:, 0] * 59), 0.5 * (cut + best[:, 0] - best[:, 1])
        )
    else:
        s = (12 + 48 * u(k)) if kind == 0 else (18 + 50 * u(k))
        turn = base + (u(k) - 0.5) * (0.35 + 2.9 * u())
        e = turn.cos() * dx + turn.sin() * dy
        f = (-turn.sin() * dx + turn.cos() * dy) / (0.32 + 0.79 * u(k))
        p = u(k)
        dist = torch.where(
            p < 0.48,
            torch.sqrt(e * e + f * f),
            torch.where(
                p < 0.83, torch.maximum(e.abs(), f.abs()), (e.abs() + f.abs()) * 0.86
            ),
        )
        signed = torch.where(on, dist - s, 512.0).amin(1)
    cut = R - 12 - 24 * u()[:, 0]
    signed = torch.maximum(signed, torch.sqrt(x * x + y * y) - cut)
    obj = (signed < 0).float()
    presample = (0.50 - 0.22 * signed).clamp(0, 1)
    # Train against several projector errors. Spatial normalization is 512 fine pixels.
    v = op.emit(presample) if kind == 1 else op.project(presample)
    support = op.support(center)
    total = op.project(support)
    gain = (u()[:, 0] - 0.5) * 0.064
    offset = (u()[:, 0] - 0.64) * 0.027
    noise = 0.001 + 0.006 * u()[:, 0]
    y = v * (1 + gain) + offset * total + torch.randn_like(v) * noise
    y += torch.randn_like(v[:, :, :1]) * 0.0016 * total
    return y, center, obj


class Update(UNet):
    """All stages share their convolution weights. Projection features are detached."""

    def __init__(self):
        super().__init__()
        self.b0 = block(20, 16)


def measured_features(op, y, valid):
    b = op.lift(y)
    z = op.lift(op.ramp(y))
    return [
        valid,
        b.mean(1) * 3,
        b.amin(1) * 6,
        b.amax(1) * 2,
        b.std(1) * 5,
        (z.mean(1) * 0.5).clamp(-4, 4),
        z.amin(1).clamp(-8, 8) * 0.25,
        z.amax(1).clamp(-8, 8) * 0.25,
        torch.full_like(valid, op.a * 0.125),
    ]


def update_features(op, y, valid, prev, anchored, step):
    v = op.lift(y - op.emit(prev))
    # Preserve directional information about the residual.
    t = torch.tensor(np.deg2rad(2 * op.degrees), device=y.device, dtype=y.dtype)[
        None, :, None, None
    ]
    h = v.mean(1) * 38
    c = (v * t.cos()).mean(1) * 50
    s = (v * t.sin()).mean(1) * 50
    q = op.lift(op.ramp(y - op.emit(anchored))).mean(1)
    return [
        prev,
        anchored,
        prev - anchored,
        h,
        v.amin(1) * 20,
        v.amax(1) * 20,
        v.std(1) * 36,
        c,
        s,
        q.clamp(-3, 3),
        torch.full_like(valid, step * 0.5),
    ]


def iterate(net, op, y, centers, cycles=3):
    with torch.no_grad():
        valid = op.support(centers)
        const = measured_features(op, y, valid)
        initial = op.fast(y, valid, 22)
        p = initial
    result = []
    for i in range(cycles):
        with torch.no_grad():
            anchored = op.fast(y, valid, 9, init=p) if i else initial
            channels = const + update_features(op, y, valid, p, anchored, i)
            X = torch.stack(channels, 1)
        z = net(X)
        out = z + 4.0 * (anchored - 0.5)
        result.append(out)
        p = out.detach().sigmoid() * valid
    return result


def combined_loss(outputs, target):
    # Deep supervision, with the largest weight on the last refinement.
    return sum((i + 1) * criterion(z, target) for i, z in enumerate(outputs)) / sum(
        range(1, 1 + len(outputs))
    )
