"""Evaluate strictly after the complete prediction and evidence chain."""

from guard import (
    MODELS,
    REFS,
    RAD,
    STARTS,
    ANGLES,
    archive,
    load,
    lock,
    ready,
    np,
    time,
    argparse,
    json,
    digest,
    write,
)
from discs import _member, _read_mask
from rotations import spin, error_rows
from optical_b import holes
from falsify import passed, deposition, test_row
from verify import verify
from scipy import ndimage as ndi
from io import BytesIO
from PIL import Image
import math


def targets(z, k, parts):
    ct = _read_mask(_member(z, k, "recon_fbp_seg.mat", parts))
    with Image.open(BytesIO(_member(z, k, "photo.png", parts))) as im:
        if im.size != (512, 512):
            raise ValueError("unexpected photo size")
        photo, meta = holes(np.asarray(im.convert("RGB")))
    return dict(ct=ndi.binary_fill_holes(ct) & ~ct, photo=photo), meta


def coordinates(p, t):
    v = np.count_nonzero(p != t)
    a = np.count_nonzero(p) + np.count_nonzero(t)
    return dict(errors=int(v), dice=1 - v / max(a, 1))


def orientation(ix, angle, refs, four, five, data):
    y = data["y"][ix]
    m = data["m"][ix]
    checks = {}
    t = {k: spin(q, angle) for k, q in refs.items()}
    for name, p in t.items():
        pairs = error_rows(y, m, ANGLES, p)
        ok = [passed(v, *RAD) for v in pairs]
        for j, valid in enumerate(ok):
            if valid:
                assert test_row(deposition(ANGLES[j]), p, y[j], m[j], RAD)[2] == 0
        checks[name] = dict(
            valid=ok,
            rows=[[round(math.sqrt(float(x)), 6) for x in r] for r in pairs],
            count=int(p.sum()),
        )
    models = {}
    for name in MODELS:
        q, r = (
            np.kron(doc[name][ix] >= 128, np.ones((4, 4), bool)) for doc in (four, five)
        )
        rows = data[name + "_rows"][ix]
        assert rows.shape == (5, 4)
        scores = {key: coordinates(q, mask) for key, mask in t.items()}
        for key in t:
            for j, ok in enumerate(checks[key]["valid"]):
                if ok:
                    assert rows[j, 2] <= scores[key]["errors"]
        models[name] = dict(
            before=rows[:4, :3].max(0).tolist(),
            after=rows[:, :3].max(0).tolist(),
            novel=rows[-1].tolist(),
            four=scores,
            five={key: coordinates(r, mask) for key, mask in t.items()},
        )
    return dict(references=checks, models=models)


def an_object(cases, name):
    stats = []
    for view in cases["angles"].values():
        v = view["models"][name]
        ct = max(1, v["four"]["ct"]["errors"])
        photo = max(1, v["four"]["photo"]["errors"])
        lo = v["before"][2]
        hi = v["after"][2]
        stats.append(
            dict(
                before=lo / ct,
                after=hi / ct,
                triangle=v["after"][0] / ct,
                scaling=v["after"][1] / ct,
                photo=hi / photo,
                increase=(hi - lo) / ct,
                over_triangle=(hi - v["after"][0]) / ct,
                over_scaling=(hi - v["after"][1]) / ct,
                floor=hi,
                ct_errors=v["four"]["ct"]["errors"],
                photo_errors=v["four"]["photo"]["errors"],
                dice_ct=v["four"]["ct"]["dice"],
                five_ct=v["five"]["ct"]["dice"],
                dice_photo=v["four"]["photo"]["dice"],
                five_photo=v["five"]["photo"]["dice"],
            )
        )
    return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}


def describe(units):
    n = len(units)
    ix = np.random.default_rng(920381).integers(n, size=(20000, n))
    summary = {}
    for k in units[0]:
        g = np.array([v[k] for v in units])
        dist = g[ix].mean(1)
        leave = (g.sum() - g) / (n - 1)
        summary[k] = dict(
            mean=float(g.mean()),
            median=float(np.median(g)),
            wins=int(np.sum(g > 0)),
            bootstrap=np.quantile(dist, [0.025, 0.5, 0.975]).tolist(),
            leave=leave.tolist(),
        )
    return summary


def grade(objects):
    levels = sorted({k[:2] for k in objects})
    admit = {
        k: sum(
            all(v["references"][k]["valid"])
            for u in objects.values()
            for v in u["angles"].values()
        )
        for k in REFS
    }
    flags = [k for k, u in objects.items() if u["optical"]["flags"]]
    valid = not flags and min(admit.values()) == 4 * len(objects)
    results = dict(admitted=admit, flags=flags)
    for model in MODELS:
        obj = {k: an_object(u, model) for k, u in objects.items()}
        level = {}
        for prefix in levels:
            group = [v for k, v in obj.items() if k.startswith(prefix)]
            level[prefix] = {k: float(np.mean([v[k] for v in group])) for k in group[0]}
        d = describe(list(obj.values()))
        jl = describe(list(level.values()))
        rules = dict(
            validation=valid,
            ct=d["after"]["mean"] >= 0.10,
            photo=d["photo"]["mean"] >= 0.08,
            improved=d["increase"]["wins"] > len(objects) / 2,
            gain=d["increase"]["mean"] >= 0.05,
            uncertainty=d["increase"]["bootstrap"][0] > 0,
            margin=d["over_triangle"]["mean"] >= 0.05,
        )
        results[model] = dict(
            by_object=obj,
            by_level=level,
            summary=d,
            grouped=jl,
            rules=rules,
            passes=all(rules.values()),
        )
    return results


def run(dev):
    parts, folder = lock(dev)
    ready(folder)
    verify(folder, len(parts) * 4)
    four, five, data = (load(folder, s) for s in ["four", "five", "evidence"])
    objects = {}
    with archive() as z:
        for i, k in enumerate(parts):
            ref, meta = targets(z, k, parts)
            obj = dict(optical=meta, angles={})
            for h, b in enumerate(STARTS):
                obj["angles"][str(b)] = orientation(4 * i + h, b, ref, four, five, data)
            objects[k] = obj
    result = grade(objects)
    print("Both support checks", result["admitted"], result["flags"])
    for model in MODELS:
        r = result[model]
        print(model, r["rules"])
        print({k: round(v["mean"], 6) for k, v in r["summary"].items()})
        print(
            "Paired gain",
            r["summary"]["increase"]["bootstrap"],
            "levels",
            r["grouped"]["increase"]["bootstrap"],
        )
    parents = {k: digest(folder / (k + ".json")) for k in ("four", "five", "evidence")}
    return folder / "scores.json", dict(
        parents=parents, results=result, objects=objects
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dev", action="store_true")
    ag = cli.add_mutually_exclusive_group(required=True)
    ag.add_argument("--record", action="store_true")
    ag.add_argument("--check", action="store_true")
    a = cli.parse_args()
    start = time.monotonic()
    path, doc = run(a.dev)
    if a.record:
        write(path, doc)
    else:
        assert doc == json.loads(path.read_bytes())
    print(digest(path), "seconds", round(time.monotonic() - start, 3))


if __name__ == "__main__":
    main()
