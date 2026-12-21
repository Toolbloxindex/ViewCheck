"""Rotation and calibration diagnostics for the seven development discs only."""

from falsify import (
    PARTS,
    BASE,
    HERE,
    read_all,
    path,
    scan,
    archive,
    calibration,
    measure,
    deposition,
    project,
    test_row,
    norms,
    passed,
)
import numpy as np
from scipy import ndimage as ndi
import math, json, argparse
from geometry import STARTS

RAD = (550, 545)


def spin(h, start):
    if start == 0:
        return h
    t = math.radians(start)
    y, x = np.indices((512, 512), dtype=float) - 255.5
    X = x * math.cos(t) + y * math.sin(t) + 255.5
    Y = -x * math.sin(t) + y * math.cos(t) + 255.5
    return ndi.map_coordinates(h.astype(float), [Y, X], order=1) >= 0.5


def error_rows(y, m, a, mask):
    return [
        norms(z - project(deposition(float(angle)), mask), l)
        for z, l, angle in zip(y, m, a)
    ]


def audit(y, m, a, imgs, labels):
    pp = {}
    rr = {}
    for k, target in labels.items():
        e = error_rows(y, m, a, target)
        rr[k] = dict(
            admitted=all(passed(pair, *RAD) for pair in e),
            limits=[round(math.sqrt(float(max(t[j] for t in e))), 4) for j in range(2)],
        )
    for name, p in imgs.items():
        rows = [
            test_row(deposition(float(theta)), p, z, l, RAD)
            for theta, z, l in zip(a, y, m)
        ]
        errors = {k: int(np.count_nonzero(p != ref)) for k, ref in labels.items()}
        before = np.max(np.asarray(rows[:-1])[:, :3], axis=0).tolist()
        after = np.max(np.asarray(rows)[:, :3], axis=0).tolist()
        for k, r in rr.items():
            if r["admitted"]:
                assert after[2] <= errors[k]
        pp[name] = dict(errors=errors, before=before, after=after, rows=rows)
    return dict(models=pp, references=rr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--check", action="store_true")
    opt.add_argument("--record", action="store_true")
    cli = parser.parse_args()
    ref = read_all(path("train"), path("held"))
    curve = calibration()
    models = {}
    for name, d, k in [
        ("neural", "local", "4-plus"),
        ("conventional", "calibrated", "4-binary1"),
    ]:
        with np.load(BASE / f"six/{d}/forecasts.npz", allow_pickle=False) as t:
            models[name] = t[k] >= 128
    obj = {}
    with archive() as z:
        for i, k in enumerate(PARTS):
            data = scan(z, k)
            masks = ref[i + 1][2:4]
            obj[k] = {}
            for h, b in enumerate(STARTS):
                s = np.roll(data, -2 * b, axis=0)
                a, y, m = measure(s, curve, 4)
                p = {
                    x: np.kron(v[4 * i + h], np.ones((4, 4), bool))
                    for x, v in models.items()
                }
                t = {key: spin(w, b) for key, w in zip(("ct", "photo"), masks)}
                r = audit(y, m, a, p, t)
                if h == 0:
                    old = json.loads((HERE / "falsify.json").read_bytes())["4"]["545"][
                        "objects"
                    ][k]
                    for name, v in r["models"].items():
                        assert (
                            v["after"] == old[name]["after"]
                            and v["rows"] == old[name]["by_row"]
                        )
                obj[k][str(b)] = r
    for model in models:
        grouped = []
        for k, cases in obj.items():
            m = [v["models"][model] for v in cases.values()]
            gains = np.mean(
                [
                    [
                        w["before"][2] / w["errors"]["ct"],
                        w["after"][2] / w["errors"]["ct"],
                        w["after"][2] / w["errors"]["photo"],
                        w["after"][0] / w["errors"]["ct"],
                        w["after"][1] / w["errors"]["ct"],
                    ]
                    for w in m
                ],
                axis=0,
            )
            grouped.append(gains)
            print(
                model,
                k,
                np.round(100 * gains, 3),
                [sum(w["after"][2] > w["before"][2] for w in m)],
            )
        print(model, "overall", 100 * np.mean(grouped, axis=0))
    for k in ["ct", "photo"]:
        p = [v["references"][k] for c in obj.values() for v in c.values()]
        print(
            k, sum(x["admitted"] for x in p), np.max([x["limits"] for x in p], axis=0)
        )
    file = HERE / "rotations.json"
    if cli.record:
        with file.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        assert obj == json.loads(file.read_bytes())


if __name__ == "__main__":
    main()
