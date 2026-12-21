"""Adversarial classical benchmarks for six fan angles at native detector pitch."""

from model import np, torch, F
from physics import LinearFan
from geometry import L, R, pathlength, STARTS
from discs import provenance
from gain import shoulder


PENALTIES = {256: (0.0007, 0.0024, 0.008, 0.020), 512: (0.0012, 0.0040, 0.012)}
STEPS = (576, 144, 208)


def calibrated_rows(sample, angles, curve):
    # Reuse the locked attenuation estimate. Keep all detector bins.
    old, c, g = shoulder(sample, angles, curve)
    t = pathlength(c, angles)
    raw = np.where(t > 40, (t - np.interp(sample / g, *curve)) / 512, 0).astype(
        "float32"
    )
    if np.max(np.abs(raw.reshape(len(angles), 140, 4).mean(-1) - old)) > 3e-6:
        raise ValueError("nominal and native detector values disagree")
    return raw, c


def strict_rows(s, angles, curve, starts=STARTS):
    result = []
    for ix in provenance(angles, starts):
        a, b = calibrated_rows(s[ix], angles, curve)
        alt = np.full_like(s, np.nan)
        alt[ix] = s[ix]
        d, e = calibrated_rows(alt[ix], angles, curve)
        assert np.array_equal(a, d) and np.array_equal(b, e)
        result.append((a, b))
    return tuple(np.stack(x) for x in zip(*result))


class FineFan(LinearFan):
    """Same first order fan splat and exact discrete transpose on a finer grid."""

    def __init__(self, angles, device, n):
        if n not in (128, 256, 512):
            raise ValueError(n)
        self.n = n
        self.d = 560 * n // 512
        self.a = len(angles)
        self.degrees = angles.copy()
        self.device = device
        delta = 512 / n
        q = torch.tensor(np.deg2rad(angles), device=device, dtype=torch.float64)[
            :, None, None
        ]
        c, s = torch.cos(q), torch.sin(q)
        coords = (
            torch.arange(n, device=device, dtype=torch.float64) + 0.5
        ) * delta - 256
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        self.x = x.float()
        self.y = y.float()
        along = x * s + y * c
        across = x * c - y * s
        den = 1 - along / L
        t = across / den
        loc = t / delta + (self.d - 1) / 2
        floor = torch.floor(loc)
        ok = (floor >= 0) & (floor < self.d - 1)
        w = torch.sqrt(1 + (t / L) ** 2) / den * ok
        self.i = floor.clamp(0, self.d - 2).long().view(1, self.a, n * n)
        self.j = self.i + 1
        self.left = (w * (1 - loc + floor)).float().view(1, self.a, n * n)
        self.right = (w * (loc - floor)).float().view(1, self.a, n * n)

    def signal(self, y):
        return y.reshape(len(y), self.a, self.d, 560 // self.d).mean(-1)

    def emit(self, x):
        z = x.reshape(len(x), 1, self.n**2)
        out = z.new_zeros((len(x), self.a, self.d))
        out.scatter_add_(2, self.i.expand(len(x), -1, -1), self.left * z)
        out.scatter_add_(2, self.j.expand(len(x), -1, -1), self.right * z)
        return out / self.n

    def lift(self, y):
        left = y.gather(2, self.i.expand(len(y), -1, -1))
        right = y.gather(2, self.j.expand(len(y), -1, -1))
        return (left * self.left + right * self.right).reshape(
            len(y), self.a, self.n, self.n
        )

    def check_operator(self):
        r = torch.Generator(device=self.device).manual_seed(self.n + 13 * self.a)
        z = torch.rand((2, self.n, self.n), generator=r, device=self.device)
        y = torch.rand((2, self.a, self.d), generator=r, device=self.device)
        x = self.emit(z)
        lhs = (x * y).double().sum().item() * self.n / self.a
        rhs = (z * self.transpose(y)).double().sum().item()
        error = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        norm = float(self.transpose(self.emit(torch.ones_like(z))).max())
        assert error < 3e-6 and norm < 1.46, (error, norm)
        small = self.finish(z)
        diff = (small.double().mean() - z.double().mean()).abs().item()
        assert diff < 1e-6
        return dict(
            relative_adjoint_error=error, positive_operator_bound=norm, mean_drift=diff
        )

    def finish(self, z):
        n = self.n // 128
        return z.reshape(len(z), 128, n, 128, n).mean((2, 4))

    def initial(self, z):
        return F.interpolate(
            z[:, None], size=(self.n, self.n), mode="bilinear", align_corners=False
        )[:, 0]


def discrete(op, y, valid, prior, cycles=8, count=24):
    """DART-style fixed interiors and free boundary updates with relaxation."""
    x = prior
    d = op.emit(valid).clamp_min(0.18)
    for r in range(cycles):
        binary = (x >= 0.5).float() * valid
        spread = F.max_pool2d(binary, 3, 1, 1) + F.max_pool2d(-binary, 3, 1, 1)
        # Reopen one ninth of other pixels in deterministic rotating groups.
        i = torch.arange(binary.shape[-1], device=binary.device)
        periodic = (i[None, :] + i[:, None] * 5 + r) % 9 == 0
        free = (periodic | (spread > 0)).float() * valid
        x = free * x + (1 - free) * binary
        for _ in range(count):
            x = (x + 1.4 * op.transpose((y - op.emit(x)) / d) * free).clamp(0, 1)
        x = (0.7 * x + 0.3 * F.avg_pool2d(x, 3, 1, 1)) * valid
    return x


def improve(op, values, centers, classic, net, meter):
    """All candidates use the same validated set of physical angles."""
    n = op.n
    valid = op.support(centers)
    y = op.signal(values)
    out = {}

    def emit(name, field):
        z = op.finish(field)
        assert torch.isfinite(z).all() and z.min() >= -1e-6 and z.max() <= 1.00001
        out[name] = z

    if n == 128:
        emit("c-dart", discrete(op, y, valid, classic))
        emit("n-dart", discrete(op, y, valid, net))
        emit("c-fastdart", discrete(op, y, valid, op.fast(y, valid, 120)))
        return out

    def continuation(x, lam):
        x = op.tv(y, valid, lam, STEPS[1], x, 1.5 * lam, meter)
        return op.tv(y, valid, lam, STEPS[2], x, 4 * lam, meter)

    for i, lam in enumerate(PENALTIES[n]):
        x = op.tv(y, valid, lam, STEPS[0], meter=meter)
        emit("c-tv" + str(i), x)
        emit("c-binary" + str(i), continuation(x, lam))
        meter.step(f"{n}-tv{i}")
    for source, prior in (("c", classic), ("n", net)):
        start = op.initial(prior) * valid
        x = op.sirt_box(y, valid, 88, start, 1.35)
        emit(source + "-residual", x)
        emit(source + "-warm", continuation(x, PENALTIES[n][1]))
        meter.step(f"{n}-warm{source}")
    return out
