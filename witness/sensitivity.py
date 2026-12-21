"""Descriptive stress test after scoring. Never changes the primary mask or verdict."""

from guard import (
    H,
    ANGLES,
    RAD,
    HERE,
    STARTS,
    archive,
    load,
    lock,
    ready,
    np,
    argparse,
    json,
    digest,
    write,
)
from discs import _member
from rotations import spin, error_rows
from score import targets
from optical_a import ROI, luminance, otsu
from falsify import passed, test_row, deposition
from scipy import ndimage as ndi
from io import BytesIO
from PIL import Image
import math

FILE = HERE / "sensitivity.json"


def alternative(rgb):
    y = luminance(rgb)
    t = max(205, otsu(y[ROI]))
    bright = y > t
    seed = bright & (rgb.min(axis=2) >= 215) & (np.ptp(rgb, axis=2) <= 18)
    ay, ax = np.ogrid[-3:4, -3:4]
    seed = ndi.binary_erosion(seed, structure=(ax * ax + ay * ay <= 9))
    lab, n = ndi.label(bright, structure=np.ones((3, 3), bool))
    seeds = set(np.unique(lab[seed]))
    outside = set(np.unique(lab[~ROI]))
    p = np.isin(lab, list(seeds - outside - {0}))
    return p, t, len(seeds - outside - {0})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    a = cli.parse_args()
    _, folder = lock(False)
    ready(folder)
    assert (
        digest(folder / "scores.json")
        == "afa4d81e5c263d114bed782c72539a6de364499bbb5e41e73cfb35e02aa02268"
    )
    s = load(folder, "evidence")
    f = load(folder, "four")
    result = {}
    wider = (750, 745)
    for i, k in enumerate(H):
        with archive() as z:
            ref, meta = targets(z, k, H)
            with Image.open(BytesIO(_member(z, k, "photo.png", H))) as im:
                opt, thr, count = alternative(np.asarray(im.convert("RGB")))
        out = dict(
            old=meta,
            threshold=int(thr),
            components=count,
            count=int(opt.sum()),
            change=int(np.count_nonzero(opt != ref["photo"])),
            views={},
        )
        for h, b in enumerate(STARTS):
            ix = i * 4 + h
            y, m = s["y"][ix], s["m"][ix]
            ct = spin(ref["ct"], b)
            op = spin(opt, b)
            p = np.kron(f["neural"][ix] >= 128, np.ones((4, 4), bool))
            ct_error = int(np.count_nonzero(p != ct))
            photo_error = int(np.count_nonzero(p != op))
            distances = error_rows(y, m, ANGLES, op)
            model_a = all(passed(pair, *RAD) for pair in distances)
            model_b = all(passed(pair, *wider) for pair in distances)
            floors = [
                test_row(deposition(theta), p, y[j], m[j], wider)[2]
                for j, theta in enumerate(ANGLES)
            ]
            assert max(floors) <= ct_error
            if model_b:
                assert max(floors) <= photo_error
            out["views"][str(b)] = dict(
                original=model_a,
                wider=model_b,
                worst=[
                    round(math.sqrt(float(max(t[j] for t in distances))), 5)
                    for j in range(2)
                ],
                ct=ct_error,
                photo=photo_error,
                wide=max(floors),
                wide_before=max(floors[:-1]),
            )
        result[k] = out
    all_views = [v for part in result.values() for v in part["views"].values()]
    print(
        "Changed",
        [
            (k, v["threshold"], v["components"], v["change"])
            for k, v in result.items()
            if v["change"]
        ],
    )
    for key in ["original", "wider"]:
        print(key, sum(v[key] for v in all_views), len(all_views))
    for key in ["wide_before", "wide"]:
        print(
            "wider mean",
            key,
            [
                (t, float(np.mean([v[key] / max(1, v[t]) for v in all_views])))
                for t in ["ct", "photo"]
            ],
        )
    print(
        "Misses with alternative masks",
        [
            (k, h, v["worst"])
            for k, p in result.items()
            for h, v in p["views"].items()
            if not v["original"]
        ],
    )
    if a.record:
        write(FILE, result)
    else:
        assert result == json.loads(FILE.read_bytes())


if __name__ == "__main__":
    main()
