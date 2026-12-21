from pathlib import Path
import os, sys, time, json

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
os.environ["CUDA_CACHE_DISABLE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
HERE = Path(__file__).resolve().parent
if (HERE.parent / "Control/gpu/torch").is_dir():
    sys.path[:0] = [
        str(HERE.parent / "Control/gpu"),
        str(HERE.parent / "ColabScout/vendor/optical"),
    ]
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from torch import nn
from torch.nn import functional as F

import subprocess
from geometry import N, D, PIX, L, R, ORDER


def prepare(seed=624713):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def health():
    args = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.free",
        "--format=csv,noheader,nounits",
    ]
    row = subprocess.check_output(args, text=True, timeout=10).splitlines()[0]
    t, p, u, m = map(float, row.split(","))
    return dict(temperature=t, watts=p, busy=u, free_mib=m)


class Meter:
    def __init__(self, deadline=480, device="cuda"):
        import psutil

        self.proc = psutil.Process()
        self.device = device
        self.start = time.monotonic()
        self.deadline = deadline
        self.points = []
        if os.name == "nt":
            self.proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        if self.device == "cuda":
            assert torch.cuda.is_available()
            torch.cuda.set_per_process_memory_fraction(0.46)
        self.step("start")

    def step(self, tag):
        if self.device == "cuda":
            torch.cuda.synchronize()
            s = health()
            s.update(
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
        else:
            s = dict(allocated=0, reserved=0, temperature=0)
        s.update(wall=time.monotonic() - self.start, cpu=time.process_time(), tag=tag)
        rss = self.proc.memory_info()
        s["rss"] = max(rss.rss, getattr(rss, "peak_wset", 0))
        self.points.append(s)
        if (
            s["temperature"] >= 74
            or s["reserved"] >= 4 * 2**30
            or s["wall"] > self.deadline - 6
            or (HERE / "PAUSE").exists()
        ):
            raise RuntimeError("resource stop")
        return s


def pixel(device):
    x = torch.arange(N, device=device, dtype=torch.float32) * 4 - 254
    y, x = torch.meshgrid(x, x, indexing="ij")
    return x, y


class Fan:
    """Ray-driven fan transform and sampled image-space adjoint."""

    def __init__(self, degrees, device):
        self.device = device
        self.a = len(degrees)
        self.degrees = degrees.copy()
        q = torch.tensor(np.deg2rad(degrees), device=device, dtype=torch.float32)[
            :, None, None
        ]
        c, s = torch.cos(q), torch.sin(q)
        y = (torch.arange(D, device=device, dtype=torch.float32) * 4 - 278)[
            None, None, :
        ]
        t = y.transpose(1, 2)
        u = t * (1 - y / L)
        self.pgrid = (
            torch.stack([u * c + y * s, -u * s + y * c], -1).reshape(1, -1, D, 2) / 256
        )
        self.factor = (1 + (t.squeeze(2) / L) ** 2) ** 0.5
        a, b = pixel(device)
        x0 = a * c - b * s
        y0 = a * s + b * c
        denom = 1 - y0 / L
        t = x0 / denom
        v = (
            2
            * (torch.arange(self.a, device=device, dtype=torch.float32) + 0.5)
            / self.a
            - 1
        )
        self.bgrid = torch.stack([t / 280, v[:, None, None].expand_as(t)], -1).reshape(
            1, -1, N, 2
        )
        self.weight = (1 + (t / L) ** 2) ** 0.5 / denom
        freq = torch.fft.rfftfreq(2 * D, device=device)
        self.filt = torch.pi * N * freq * torch.exp(-1.6 * freq * freq)
        self.x, self.y = a, b

    def project(self, x):
        b = len(x)
        z = F.grid_sample(
            x[:, None], self.pgrid.expand(b, -1, -1, -1), align_corners=False
        )
        return z.reshape(b, self.a, D, D).sum(-1) * self.factor / N

    def back(self, y):
        b = len(y)
        shape = [b, self.a, N, N]
        z = F.grid_sample(
            y[:, None], self.bgrid.expand(b, -1, -1, -1), align_corners=False
        )
        return z.reshape(shape) * self.weight

    def ramp(self, y):
        return torch.fft.irfft(torch.fft.rfft(y, n=2 * D) * self.filt, n=2 * D)[..., :D]

    def support(self, c):
        x = self.x - c[:, 0, None, None]
        y = self.y - c[:, 1, None, None]
        return (x * x + y * y < R * R).float()

    def features(self, y, c):
        z = self.back(y)
        f = self.back(self.ramp(y))
        extra = z[:, 31:35] * 2.75
        if self.a < 35:
            extra = torch.zeros((len(y), 4, N, N), device=self.device)
        b = z[:, :31]
        a = b.mean(1)
        low = torch.stack(
            [
                a * 3,
                b.amin(1) * 4,
                b.amax(1) * 2,
                b.std(1) * 6,
                f[:, :31].mean(1).clamp(-4, 4),
                z.amin(1) * 4,
                f.mean(1).clamp(-4, 4),
                self.support(c),
            ],
            1,
        )
        return torch.cat([low, extra], 1)

    def sirt(self, y, c, steps=32):
        valid = self.support(c)
        r = self.project(valid).clamp_min(0.18)
        x = torch.zeros_like(valid)
        for _ in range(steps):
            z = self.back((y - self.project(x)) / r).mean(1)
            x = (x + 1.6 * z).clamp(0, 1) * valid
        return x


def generate(fan, batch, holes=17):
    # Synthetic material deficits only. All choices use the fixed generator.
    dev = fan.device
    shp = (batch, holes, 1, 1)

    def u():
        return torch.rand(shp, device=dev)

    n = torch.randint(3, holes + 1, (batch, 1, 1, 1), device=dev)
    enabled = torch.arange(holes, device=dev)[None, :, None, None] < n
    size = 8 + u() * 36
    aspect = 0.40 + 0.70 * u()
    r = torch.sqrt(u()) * (R - size * 1.35 - 8)
    theta = torch.pi * u() * 2.0
    center = (torch.rand((batch, 2), device=dev) - 0.5) * 22
    xx = fan.x - r * theta.cos() - center[:, 0, None, None, None]
    yy = fan.y - r * theta.sin() - center[:, 1, None, None, None]
    a = torch.pi * u()
    c, s = a.cos(), a.sin()
    x = (xx * c - yy * s) / size
    y = (xx * s + yy * c) / (size * aspect)
    q = u()
    signed = (
        torch.where(
            q < 0.46,
            torch.maximum(x.abs(), y.abs()),
            torch.where(q < 0.85, (x * x + y * y).sqrt(), x.abs() + y.abs()),
        )
        - 1
    )
    dist = torch.where(enabled, signed * size * aspect, 512.0).amin(1)
    support = fan.support(center)
    target = (dist < 0).float() * support
    continuous = (0.5 - 0.22 * dist).clamp(0, 1) * support
    rays = fan.project(continuous)
    gain = (torch.rand((batch, 1, 1), device=dev) - 0.5) * 0.10
    phi = torch.randn((batch, 1, 1), device=dev) * 0.009
    noise = torch.randn_like(rays) * 0.004
    fade = (rays > 0).float()
    rays = rays * (1 + gain) + phi * fade + noise
    return rays, center, target


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.b0 = block(12, 16)
        self.b1 = block(16, 32)
        self.b2 = block(32, 48)
        self.b3 = block(48, 80)
        self.c2 = block(80 + 48, 48)
        self.c1 = block(48 + 32, 32)
        self.c0 = block(32 + 16, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        def join(z, b):
            return torch.cat(
                [F.interpolate(z, scale_factor=2, mode="nearest"), b], dim=1
            )

        a = self.b0(x)
        b = self.b1(F.avg_pool2d(a, 2))
        c = self.b2(F.avg_pool2d(b, 2))
        d = self.b3(F.avg_pool2d(c, 2))
        z = self.c2(join(d, c))
        z = self.c1(join(z, b))
        z = self.c0(join(z, a))
        return self.head(z)[:, 0]


def criterion(logits, y):
    p = logits.sigmoid()
    dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / ((p + y).sum((1, 2)) + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice.mean()
