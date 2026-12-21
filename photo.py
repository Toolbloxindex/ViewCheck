"""Paired optical evidence on the seven development parts only."""

import argparse, sys
from discs import DEVELOPMENT, ROOT, archive, _member, digest, write
import numpy as np
from pathlib import Path
import json

sys.path.insert(0, str(ROOT / "optical"))
from photo_test import paired_photo


def packs(folder):
    p = folder / "forecasts.npz"
    if digest(p) != json.loads((folder / "forecast.json").read_bytes())["sha256"]:
        raise ValueError("digest")
    with np.load(p, allow_pickle=False) as t:
        return {k: t[k] >= 128 for k in t.files}


def run(role):
    if role == "rescue":
        folder = ROOT / "rescue"
        a = b = packs(folder)
        keys = ["correct", "spread_w256"]
    else:
        folder = ROOT / "six" / role
        a = packs(folder)
        b = packs(ROOT / "six/calibrated")
        keys = ["6-plus", "6-binary2"]
    pairs = {}
    with archive() as z:
        for i, k in enumerate(DEVELOPMENT):
            sl = slice(4 * i, 4 * i + 4)
            if role == "rescue":
                pred, base = [a[k + "_" + w] for w in keys]
            else:
                pred, base = a[keys[0]][sl], b[keys[1]][sl]
            img = _member(z, k, "photo.png", DEVELOPMENT)
            p = paired_photo(pred, base, img)
            if p["photo"]["flags"]:
                print("Photo warning", k, p["photo"]["flags"])

            def pct(v):
                return f"{100 * v:.3f}"

            print(
                k,
                *[pct(p[t]) for t in ("candidate_mean", "baseline_mean", "mean_delta")],
                pct(p["common_translation"]["minimum"]),
                pct(p["uncertainty"]["3"]["mean_lower"]),
                flush=True,
            )
            pairs[k] = p
    summary = {
        k: sum(r[k] for r in pairs.values()) / len(pairs)
        for k in ("candidate_mean", "baseline_mean", "mean_delta")
    }
    summary["wins"] = sum(r["mean_delta"] > 0 for r in pairs.values())
    summary["shift_minimum"] = sum(
        r["common_translation"]["minimum"] for r in pairs.values()
    ) / len(pairs)
    summary["inner_bounds"] = {
        str(i): sum(r["uncertainty"][str(i)]["mean_lower"] for r in pairs.values())
        / len(pairs)
        for i in (0, 1, 2, 3, 5)
    }
    print(role, summary, flush=True)
    return dict(names=keys, role=role, ranking=summary, parts=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=["rescue", "local", "replica"])
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    res = run(a.role)
    path = ROOT / "optical-results" / (a.role + ".json")
    if a.check:
        assert json.loads(path.read_bytes()) == res
        print("PASS complete photo replay")
    else:
        path.parent.mkdir(exist_ok=True)
        write(path, res)
