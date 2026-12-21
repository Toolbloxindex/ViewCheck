"""Identify the development scans. Keep measured inputs separate from references."""

import hashlib
import io
import zipfile
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.io import loadmat

from acquire import path
from geometry import ROOT, calibration, observed, STARTS

DEVELOPMENT = tuple(f"{i:02}b" for i in range(1, 8))
SOURCE = "8a19e3ef853a96d21bdf411e4846012218a7258bc5260fc8cf5aa908f395f9bf"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, data):
    with open(p, "x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


def archive():
    item = path("held")
    if item.stat().st_size != 109762897 or digest(item) != SOURCE:
        raise ValueError("unexpected challenge archive")
    if (
        digest(ROOT / "ALLOCATION.md")
        != json.loads((ROOT / "allocation.json").read_bytes())["sha256"]
    ):
        raise ValueError("allocation has changed")
    return zipfile.ZipFile(item)


def _member(z, part, suffix, allowed):
    if part not in allowed or suffix not in (
        "full.mat",
        "recon_fbp_seg.mat",
        "photo.png",
    ):
        raise ValueError("member outside of authorized split")
    f = "htc2022_" + part + "_" + suffix
    if z.getinfo(f).file_size > 3500000:
        raise ValueError(f)
    return z.read(f)


def _read_scan(raw):
    a = loadmat(io.BytesIO(raw), simplify_cells=True)["CtDataFull"]
    spec = a["parameters"]
    if (
        spec["distanceSourceOrigin"] != 410.66
        or spec["distanceSourceDetector"] != 553.74
    ):
        raise ValueError("geometry")
    if spec["pixelSizePost"] != 0.2 or not np.array_equal(
        spec["angles"], np.arange(721) * 0.5
    ):
        raise ValueError("angular grid")
    s = a["sinogram"]
    if s.shape != (721, 560):
        raise ValueError("unexpected shape")
    # Ignore the repeated 360-degree scan and never normalize using unused rows.
    return s[:720]


def scan(z, part):
    return _read_scan(_member(z, part, "full.mat", DEVELOPMENT))


def _read_mask(raw):
    q = loadmat(io.BytesIO(raw), simplify_cells=True)
    arrays = [
        v for k, v in q.items() if not k.startswith("_") and isinstance(v, np.ndarray)
    ]
    if (
        len(arrays) != 1
        or arrays[0].shape != (512, 512)
        or not np.isin(arrays[0], [0, 1]).all()
    ):
        raise ValueError("unexpected segmentation")
    return arrays[0].astype(bool)


def mask(z, part):
    return _read_mask(_member(z, part, "recon_fbp_seg.mat", DEVELOPMENT))


def provenance(angles, starts=STARTS):
    f = np.array(starts)[:, None] + np.array(angles)[None, :]
    j = np.rint(f * 2)
    if not np.array_equal(j, f * 2) or len(np.unique(j[0] % 720)) != len(angles):
        raise ValueError("each physical view must identify one distinct recorded angle")
    return j.astype(int) % 720


def selected(s, angles, curve, starts=STARTS):
    inds = provenance(angles, starts)
    p = s[inds]
    if not np.isfinite(p).all():
        raise ValueError("missing measurement")
    a, b = zip(*(observed(v, angles, curve) for v in p))
    return np.stack(a), np.stack(b).astype("float32")


def integrity(s, angles, curve, starts=STARTS):
    a, b = selected(s, angles, curve, starts)
    for i, ix in enumerate(provenance(angles, starts)):
        v = np.full_like(s, np.nan)
        v[ix] = s[ix]
        x, c = selected(v, angles, curve, [starts[i]])
        assert np.array_equal(x[0], a[i]) and np.array_equal(c[0], b[i])
    return a, b


if __name__ == "__main__":
    from geometry import ORDER

    curve = calibration()
    with archive() as z:
        for part in DEVELOPMENT:
            s = scan(z, part)
            for name, degrees in ORDER.items():
                a, c = integrity(s, degrees, curve)
            print(part, "native rows independent of omitted values")
        for part in ("01a", "07c", "../01b", "07B"):
            try:
                _member(None, part, "full.mat", DEVELOPMENT)
            except ValueError:
                continue
            raise AssertionError(part)
    print("PASS")
