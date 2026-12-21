"""Fan-beam geometry and public calibration, independent of any scoring masks."""

from pathlib import Path
import math, io, hashlib, zipfile
import numpy as np
from scipy.io import loadmat
from scipy import ndimage as ndi

from acquire import path

ROOT = Path(__file__).resolve().parent
REFERENCE = "0b7aa2a252ff63d07a9aa3d9f9af218a57f0da1f4bb8fb5e00e6c6595ce18472"
TEACH = ("ta", "tb", "tc", "td")
N = 128
D = 140
PIX = 0.2 * 410.66 / 553.74
L = 410.66 / PIX
R = 235.13
TD = np.arange(560) - 279.5
STARTS = (0, 45, 90, 135)
ORDER = {
    "sector": np.arange(31),
    "extend": np.arange(35),
    "spread": np.r_[0:31, 60, 90, 120, 150],
    "uniform": np.rint(np.arange(35) * 360 / 35) / 2,
}


def teaching():
    blob = path("train").read_bytes()
    if hashlib.sha256(blob).hexdigest() != REFERENCE:
        raise ValueError("unexpected teaching archive")
    return zipfile.ZipFile(io.BytesIO(blob))


def load(z, name, kind="raw"):
    if name not in TEACH + ("solid_disc",):
        raise ValueError("teaching only")
    tail = {"raw": "", "label": "_recon_fbp_seg"}[kind]
    fn = "htc2022_teaching_data/htc2022_" + name + "_full" + tail + ".mat"
    if z.getinfo(fn).file_size > 3000000:
        raise ValueError(fn)
    a = loadmat(io.BytesIO(z.read(fn)), simplify_cells=True)
    if kind == "label":
        m = a["reconFullFbpSeg"]
        if m.shape != (512, 512) or not np.isin(m, [0, 1]).all():
            raise ValueError(fn)
        return m
    r = a["CtDataFull"]
    spec = r["parameters"]
    if (
        spec["distanceSourceOrigin"] != 410.66
        or spec["distanceSourceDetector"] != 553.74
    ):
        raise ValueError("wrong scanner")
    if spec["pixelSizePost"] != 0.2 or not np.array_equal(
        spec["angles"], np.arange(721) * 0.5
    ):
        raise ValueError("angular grid")
    s = r["sinogram"]
    if s.shape != (721, 560) or not np.isfinite(s).all():
        raise ValueError("bad sinogram")
    return s[:720]


def center(sino, degrees):
    # Approximate detector tangencies by local regression of squared signal.
    valid = sino > 0.20
    b = np.argmax(valid, axis=1)
    e = 559 - np.argmax(valid[:, ::-1], axis=1)
    if np.min(e - b) < 450 or np.max(e - b) > 500:
        raise ValueError("unsupported object span")

    def boundary(idx, direction):
        x = idx[:, None] + direction * np.arange(6)
        q = np.take_along_axis(sino, x, axis=1) ** 2
        q0 = q - q.mean(axis=1, keepdims=True)
        return (
            x.mean(axis=1)
            - 279.5
            - q.mean(axis=1) * ((x * q0).sum(axis=1) / (q0 * q0).sum(axis=1))
        )

    ll = boundary(b, 1)
    rr = boundary(e, -1)
    mids = (ll + rr) * 0.5
    t = np.deg2rad(degrees)
    design = np.stack([np.cos(t), -np.sin(t)], axis=1)
    normal = np.stack([np.sin(t), np.cos(t)], axis=1)
    c = np.zeros(2)
    for _ in range(3):
        w = 1 - (normal @ c) / L
        x = mids * (w**2 - (R / L) ** 2) / w
        c = np.linalg.lstsq(design, x, rcond=None)[0]
    return c


def pathlength(c, degrees, radius=R):
    t = np.deg2rad(degrees)
    x = c[0] * np.cos(t) - c[1] * np.sin(t)
    y = c[0] * np.sin(t) + c[1] * np.cos(t)
    q = (TD[None, :] * (1 - y[:, None] / L) - x[:, None]) ** 2 / (
        1 + (TD[None, :] / L) ** 2
    )
    return 2 * np.sqrt(np.maximum(0, radius**2 - q))


def calibration():
    with teaching() as z:
        s = load(z, "solid_disc")
    angles = np.arange(len(s)) * 0.5
    c = center(s, angles)
    t = pathlength(c, angles).ravel()
    ids = np.clip(np.rint(t / 4).astype(int), 0, 118)
    groups = np.bincount(ids, minlength=119)
    vals = np.bincount(ids, weights=s.ravel(), minlength=119)
    length = np.bincount(ids, weights=t, minlength=119)
    ok = groups >= 32
    assert (np.diff((vals / groups.clip(1))[ok]) > 0).all()
    return vals[ok] / groups[ok], length[ok] / groups[ok]


def observed(sino, degrees, curve, c=None):
    if c is None:
        c = center(sino, degrees)
    total = pathlength(c, degrees)
    deficit = total - np.interp(sino, *curve)
    deficit = np.where(total > 40, deficit, 0)
    return (deficit / 512).reshape(len(degrees), D, 4).mean(axis=-1).astype(
        "float32"
    ), c


def acquisition(s, start, group, curve):
    a = ORDER[group].copy()
    i = (np.rint((start + a) * 2).astype(int)) % 720
    return observed(s[i], a, curve)


def reference(mask, start):
    # The reference is used only after the forward pass.
    void = ndi.binary_fill_holes(mask) & ~mask.astype(bool)
    if start == 0:
        rotated = void
    else:
        t = math.radians(start)
        x, y = np.meshgrid(np.arange(512) - 255.5, np.arange(512) - 255.5)
        X = x * math.cos(t) + y * math.sin(t) + 255.5
        Y = -x * math.sin(t) + y * math.cos(t) + 255.5
        rotated = ndi.map_coordinates(void.astype(float), [Y, X], order=1)
    return rotated.reshape(N, 4, N, 4).mean(axis=(1, 3)) >= 0.5
