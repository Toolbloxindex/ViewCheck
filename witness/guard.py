"""Frozen source and receipt checks. No data are extracted by this module."""

from pathlib import Path
import sys, json, time as time, argparse, hashlib

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(HERE), str(BASE / "probe"), str(BASE / "bounds"), str(BASE)]
import numpy as np
from discs import digest, write, utc, DEVELOPMENT, STARTS, archive as archive
from geometry import calibration as calibration

H = tuple(f"{i:02}{a}" for i in range(1, 8) for a in "ac")
assert not set(H).intersection(DEVELOPMENT) and len(H) == 14
assert STARTS == (0, 45, 90, 135)
ANGLES = (0.0, 45.0, 90.0, 135.0, 22.5)
MODELS = ("neural", "conventional")
REFS = ("ct", "photo")
RAD = (550, 545)
FROZEN = (
    "ALLOCATION.md allocation.json acquire.py geometry.py discs.py model.py train.py rescue.py physics.py bench.py gain.py fit_six.py learned.py six.py six/local/training.json six/local/final.npz bounds/check.py bounds/optical_b.py bounds/source_data.py probe/screen.py probe/falsify.py probe/rotations.py witness/PROTOCOL.md witness/guard.py witness/predict.py witness/proof.py witness/score.py witness/verify.py"
).split()
MANIFEST = HERE / "sources.json"
PLAN = HERE / "plan.lock.json"
DEV = BASE / "cache/witness"


def spec():
    return dict(
        program={f: digest(BASE / f) for f in FROZEN},
        parts=list(H),
        starts=list(STARTS),
        angles=list(ANGLES),
        radii=list(RAD),
        models=list(MODELS),
        references=list(REFS),
    )


def lock(dev):
    if not __debug__:
        raise SystemExit("use ordinary Python")
    if dev:
        DEV.mkdir(exist_ok=True, parents=True)
        return DEVELOPMENT, DEV
    assert spec() == json.loads(MANIFEST.read_bytes())
    p = json.loads(PLAN.read_bytes())["snapshot"]
    assert (
        p["parent_run"] == "ct-falsify"
        and p["run"] == "ct-witness-test"
        and p["stage"] == "confirmation"
    )
    assert digest(MANIFEST) in p["command"]
    return H, HERE


def array_sha(a):
    assert not a.dtype.hasobject
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load(folder, name):
    f = folder / (name + ".npz")
    s = json.loads((folder / (name + ".json")).read_bytes())
    if folder == HERE:
        assert s["manifest"] == digest(MANIFEST) and s["plan"] == digest(PLAN)
    assert digest(f) == s["sha256"]
    with np.load(f, allow_pickle=False) as src:
        v = {k: src[k] for k in src.files}
    assert {k: array_sha(a) for k, a in v.items()} == s["arrays"]
    return v


def store(folder, name, arrays, check, dependencies, seconds):
    if check:
        old = load(folder, name)
        assert arrays.keys() == old.keys()
        for k, a in arrays.items():
            b = old[k]
            assert a.dtype == b.dtype and np.array_equal(a, b), (
                name,
                k,
                a.shape,
                b.shape,
                np.count_nonzero(a != b),
            )
        print("Replayed", name, len(arrays), "arrays in", round(seconds, 2), "seconds")
        return
    f = folder / (name + ".npz")
    record = dict(
        utc=utc(),
        seconds=round(seconds, 4),
        arrays={k: array_sha(a) for k, a in arrays.items()},
        parents={k: digest(folder / (k + ".json")) for k in dependencies},
    )
    if folder == HERE:
        record.update(manifest=digest(MANIFEST), plan=digest(PLAN))
    with f.open("xb") as z:
        np.savez_compressed(z, **arrays)
    record["sha256"] = digest(f)
    write(folder / (name + ".json"), record)
    load(folder, name)
    print("Saved", name, record["sha256"], record["seconds"], "seconds", flush=True)


def ready(folder):
    for name in ["four", "five", "evidence"]:
        load(folder, name)
        p = json.loads((folder / (name + ".json")).read_bytes())
        d = {"four": [], "five": ["four"], "evidence": ["four", "five"]}[name]
        assert p["parents"] == {n: digest(folder / (n + ".json")) for n in d}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    ag = cli.add_mutually_exclusive_group(required=True)
    ag.add_argument("--freeze", action="store_true")
    ag.add_argument("--check", action="store_true")
    a = cli.parse_args()
    if a.freeze:
        write(MANIFEST, spec())
    else:
        lock(False)
    print(digest(MANIFEST))
