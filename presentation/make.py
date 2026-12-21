"""Build the portable viewer from locked results and the two public archives."""

from pathlib import Path
import sys, base64, json, hashlib, argparse

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "witness"))
from guard import MODELS, STARTS, ANGLES, archive, load, lock, ready, np, digest
from score import targets
from rotations import spin

TARGET = BASE / "ViewCheck.html"


def b64(arr):
    return base64.b64encode(arr.tobytes()).decode("ascii")


def runs(p):
    # Alternate off/on rows of a flat binary image. Store variable-length integers.
    x = p.ravel()
    changes = np.flatnonzero(np.diff(np.r_[False, x, False].astype(np.int8)))
    out = bytearray()
    for v in np.diff(np.r_[0, changes]):
        n = int(v)
        while n >= 128:
            out.append(128 + (n & 127))
            n >>= 7
        out.append(n)
    return base64.b64encode(out).decode("ascii")


def payload():
    parts, folder = lock(False)
    ready(folder)
    assert (
        digest(folder / "scores.json")
        == "afa4d81e5c263d114bed782c72539a6de364499bbb5e41e73cfb35e02aa02268"
    )
    doc = json.loads((folder / "scores.json").read_bytes())
    four, five, proof = (load(folder, label) for label in ["four", "five", "evidence"])
    info = dict(
        angles=list(ANGLES),
        starts=list(STARTS),
        results=doc["results"],
        sha=digest(folder / "scores.json"),
        rows={},
    )
    with archive() as z:
        for i, k in enumerate(parts):
            ref, meta = targets(z, k, parts)
            obj = doc["objects"][k]
            assert obj["optical"] == meta
            views = {}
            for h, b in enumerate(STARTS):
                ix = i * 4 + h
                targets_at = {key: spin(t, b) for key, t in ref.items()}
                record = obj["angles"][str(b)]
                for key in targets_at:
                    assert (
                        int(targets_at[key].sum()) == record["references"][key]["count"]
                    )
                data = dict(
                    refs=record["references"],
                    masks={key: runs(p) for key, p in targets_at.items()},
                    y=proof["y"][ix].tolist(),
                    m=proof["m"][ix].tolist(),
                )
                for name in MODELS:
                    x = record["models"][name].copy()
                    packed = []
                    for label, pred in [("four", four), ("five", five)]:
                        bits = pred[name][ix] >= 128
                        packed.append(b64(np.packbits(bits.ravel())))
                        for key, mask in targets_at.items():
                            err = int(
                                np.count_nonzero(
                                    mask != np.kron(bits, np.ones((4, 4), bool))
                                )
                            )
                            assert x[label][key]["errors"] == err
                    x["bits"] = packed
                    w = []
                    rows = proof[name + "_rows"][ix]
                    for j, t in enumerate(rows):
                        if t[-1] < 0:
                            w.append(None)
                        else:
                            v = proof[name + "_weights"][ix, j, t[-1]]
                            w.append(v.tolist())
                    x["floor"] = rows[:, 2].tolist()
                    x["weights"] = w
                    data[name] = x
                views[str(b)] = data
            info["rows"][k] = dict(views=views, flags=meta["flags"])
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    data = payload()
    text = (HERE / "page.html").read_text(encoding="utf-8")
    js = (HERE / "viewer.js").read_text(encoding="utf-8")
    code = (HERE / "proof.js").read_text(encoding="utf-8")
    values = json.dumps(
        data, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    assert "<" not in values and "</script" not in code + js
    text = (
        text.replace("%%DATA%%", values)
        .replace("%%CHECKER%%", code)
        .replace("%%SCRIPT%%", js)
    )
    assert "%%" not in text
    b = text.encode("utf-8")
    if a.check:
        assert TARGET.read_bytes() == b
    else:
        TARGET.write_bytes(b)
    print(len(b), hashlib.sha256(b).hexdigest())


if __name__ == "__main__":
    main()
