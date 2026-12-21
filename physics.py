"""Few-view detector deposition, its discrete transpose and reference algorithms."""

from model import Fan, torch, np, N, D, L, F
from geometry import ROOT

BUDGETS = (6, 4, 8, 12)
PENALTIES = (0.00035, 0.0012, 0.0040, 0.014)
STEPS = 512


def schedule(n):
    return np.arange(n) * 180 / n


class LinearFan(Fan):
    """Pixel-driven first-order detector splat. transpose() is normalized by N/k."""

    def __init__(self, degrees, device):
        super().__init__(degrees, device)
        a = self.a
        u = self.bgrid.view(a, N * N, 2)[:, :, 0] * (D / 2) + (D - 1) * 0.5
        left = torch.floor(u)
        j = left.long()
        ok = (j >= 0) & (j < D - 1)
        w = self.weight.view(a, N * N) * ok
        self.i = j.clamp(0, D - 2)[None]
        self.j = self.i + 1
        self.right = ((u - left) * w)[None]
        self.left = w[None] - self.right

    def emit(self, x):
        b = x.size(0)
        x = x.view(b, 1, N * N)
        y = torch.zeros((b, self.a, D), device=x.device, dtype=x.dtype)
        y.scatter_add_(2, self.i.expand(b, -1, -1), self.left * x)
        y.scatter_add_(2, self.j.expand(b, -1, -1), self.right * x)
        return y / N

    def lift(self, y):
        b = len(y)
        l = y.gather(2, self.i.expand(b, -1, -1))
        r = y.gather(2, self.j.expand(b, -1, -1))
        return (l * self.left + r * self.right).view(b, self.a, N, N)

    def transpose(self, y):
        return self.lift(y).mean(1)

    def validity(self, device):
        r = torch.Generator(device=device).manual_seed(4379 + self.a)
        y = torch.rand((4, self.a, D), generator=r, device=device)
        x = torch.rand((4, N, N), generator=r, device=device)
        lhs = (self.emit(x) * y).double().sum().item() * N / self.a
        rhs = (x * self.transpose(y)).double().sum().item()
        # Row sum bound on the positive normal matrix.
        norm_bound = float(self.transpose(self.emit(torch.ones_like(x))).amax())
        err = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        assert err < 2.0e-6 and norm_bound < 1.42, (err, norm_bound)
        return dict(adjoint=err, bound=norm_bound)

    def sirt_box(self, v, valid, count, init=None, relaxation=1.5):
        d = self.emit(valid).clamp_min(0.18)
        x = torch.zeros_like(valid) if init is None else init
        for _ in range(count):
            x = (x + relaxation * self.transpose((v - self.emit(x)) / d)).clamp(
                0, 1
            ) * valid
        return x

    def fast(self, v, valid, count=16, init=None, momentum=True):
        d = self.emit(valid).clamp_min(0.18)
        a = x = torch.zeros_like(valid) if init is None else init
        for i in range(count):
            p = (x + self.transpose((v - self.emit(x)) / d) * 0.91).clamp(0, 1) * valid
            x = p + (p - a) * (i / (i + 3)) if momentum else p
            a = p
        return a

    def tv(self, v, valid, penalty, steps=STEPS, prior=None, binary=0, meter=None):
        # Linearized primal-dual iteration. f=(N/2k) ||A x-v||².
        # For binary mode subtract binary * sum(x²-x) in value,
        # i.e. add binary * sum(x-x²). This part is nonconvex.
        tau = 1.13
        sigma = 0.018
        x = torch.zeros_like(valid) if prior is None else prior
        bar = x
        px = torch.zeros_like(x)
        py = torch.zeros_like(x)
        for i in range(steps):
            dx = F.pad(bar[:, :, 1:] - bar[:, :, :-1], (0, 1))
            dy = F.pad(bar[:, 1:, :] - bar[:, :-1, :], (0, 0, 0, 1))
            px = px + sigma * dx
            py = py + sigma * dy
            scale = (
                torch.rsqrt((px * px + py * py).clamp_min(penalty * penalty)) * penalty
            )
            px = px * scale
            py = py * scale
            div = (
                px
                - F.pad(px[:, :, :-1], (1, 0))
                + py
                - F.pad(py[:, :-1, :], (0, 0, 1, 0))
            )
            residual = self.transpose(v - self.emit(x))
            if binary:
                residual = residual + binary * (2 * x - 1)
            p = (x + tau * (residual + div)).clamp(0, 1) * valid
            bar = 2 * p - x
            x = p
            if meter and i % 128 == 127 and (ROOT / "PAUSE").exists():
                meter.step("interrupt")
        return x


def rivals(op, v, c, meter):
    valid = op.support(c)
    forecasts = {
        "fbp": op.lift(op.ramp(v)).mean(1) * valid,
        "sirt": op.sirt_box(v, valid, 256),
        "accelerated": op.fast(v, valid, 96),
    }
    meter.step(str(op.a) + "-sirt")
    for i, lam in enumerate(PENALTIES):
        x = op.tv(v, valid, lam, meter=meter)
        forecasts["tv" + str(i)] = x
        if i in (1, 2):
            # Two-stage discrete penalty continuation with TV.
            x = op.tv(v, valid, lam, 128, x, 1.5 * lam, meter)
            forecasts["binary" + str(i)] = op.tv(
                v, valid, lam, 192, x, 4.0 * lam, meter
            )
        meter.step(str(op.a) + "-tv" + str(i))
    return forecasts
