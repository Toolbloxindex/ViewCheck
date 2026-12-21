"""Replay optical validation by group using only the allowed ZIP members.

B runs development calibration, with optional model comparison.
H requires existing predictions for every held object. H reads only photos by
default. Supply --include-held-ct only if that separate evaluation is released.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
from scipy import ndimage as ndi
from scipy.io import loadmat
from optical_a import holes as holes_a
from optical_b import ROI
from photo_test import decode_png, digest, paired_photo, reference_mask, RADII


def names(group):
    if group not in ("B","H"):
        raise ValueError("Invalid group")
    return [f"htc2022_0{i}{letter}" for i in range(1,8)
            for letter in ("b" if group=="B" else "ac")]


def _members(z, objects, ct):
    suffixes = ["_photo.png"]
    if ct:
        suffixes.append("_recon_fbp_seg.mat")
    allow = {name+s for name in objects for s in suffixes}
    selected = [(PurePosixPath(f.filename).name, f) for f in z.infolist()
                if PurePosixPath(f.filename).name in allow]
    if len(selected) != len(allow) or {i for i,f in selected} != allow:
        raise ValueError("Missing or duplicate permitted member")
    if any(f.file_size > 8000000 for i,f in selected):
        raise ValueError("Unexpected member size")
    return dict(selected)


def _predictions(folder, names):
    if folder is None:
        return {}
    values = {}
    for name in names:
        path = folder / (name+".npz")
        if path.stat().st_size > 4_000_000:
            raise ValueError("Use a dedicated two-array prediction NPZ")
        data = path.read_bytes()
        with ZipFile(io.BytesIO(data)) as zip_npz:
            expected = {"candidate.npy","baseline.npy"}
            if (len(zip_npz.infolist()) != 2 or set(zip_npz.namelist()) != expected
                or any(f.file_size > 1_000_000 for f in zip_npz.infolist())):
                raise ValueError("Expected a candidate and a baseline only")
        with np.load(io.BytesIO(data),allow_pickle=False) as npz:
            a,b = npz["candidate"],npz["baseline"]
        if any(x.shape != (4,128,128) or x.dtype.kind != 'b' for x in (a,b)):
            raise ValueError("Expected Boolean [4,128,128] prediction stacks")
        values[name] = (a,b,hashlib.sha256(data).hexdigest())
    return values


def compare_ct(p, a, data):
    support = loadmat(io.BytesIO(data), simplify_cells=True, mat_dtype=True,
                      variable_names=["reconFullFbpSeg"])["reconFullFbpSeg"]
    if support.shape != p.shape or support.dtype.kind != 'b':
        raise ValueError("Unexpected CT proxy format")
    y = ~support
    size = int(np.count_nonzero(y & ROI))

    def dice(x):
        return 2*int(np.count_nonzero(x & y & ROI))/max(1,size+int(np.count_nonzero(x&ROI)))

    dihedral = [(dice(np.rot90(p[:,::flip],rot)),f"{flip:+d}/rot{rot}")
                for flip in (1,-1) for rot in range(4)]
    best,second = sorted(dihedral,reverse=True)[:2]
    shift,r,c = max((dice(np.roll(p,(r,c),axis=(0,1))),r,c)
                    for r in range(-5,6) for c in range(-5,6))
    row = dict(CT_area=size,photo_area=int(np.count_nonzero(p & ROI)),dice=dice(p),
               A_dice=dice(a),best=best[1],runner_up=second[1],runner_dice=second[0],
               opt_shift_row=r,opt_shift_col=c,opt_shift_dice=shift)
    inside = ndi.distance_transform_edt(p) if not p.all() else np.full(p.shape,np.inf)
    outside = ndi.distance_transform_edt(~p) if p.any() else np.full(p.shape,np.inf)
    for r in RADII:
        bad_positive = int(np.count_nonzero((inside>r) & ROI & ~y))
        bad_negative = int(np.count_nonzero((outside>r) & ROI & y))
        row[f"wrong_core_{r}"] = bad_positive
        row[f"outside_{r}"] = bad_negative
        row[f"violations_per_ct_pixel_{r}"] = (bad_positive + bad_negative) / max(1,size)
    return row


def verify_b(results):
    base = Path(__file__).parent
    with (base/"B-optical-comparison.csv").open(newline="") as fd:
        expected = list(csv.DictReader(fd))
    if len(expected) != 7:
        raise ValueError("Invalid calibration receipt")
    logged = (base/"B-photos.log").read_text(encoding="utf-8-sig").splitlines()
    hashes = [l.split()[-1] for l in logged if l.startswith("mask-uint8-sha256")]
    if len(hashes) != 7:
        raise ValueError("Invalid photo receipt")
    for item,row,sha in zip(results,expected,hashes):
        if item["photo"]["mask_sha256"] != sha:
            raise ValueError("Development photo mask digest mismatch")
        if item["object"] != f'htc2022_0{row["level"]}b':
            raise ValueError("Unexpected development order")
        for key,value in item["ct_comparison"].items():
            if isinstance(value,str):
                if value != row[key]:
                    raise ValueError(key)
            elif abs(value-float(row[key])) > 1e-12:
                raise ValueError(key)


def summarize(pairs):
    def avg(values):
        return float(sum((Fraction(v) for v in values),Fraction(0))/len(pairs))
    return dict(n_objects=len(pairs),
                mean_delta=avg(p["mean_delta_exact"] for p in pairs),
                mean_lower_by_radius={
                    str(r):avg(p["uncertainty"][str(r)]["mean_lower_exact"] for p in pairs)
                    for r in RADII},
                mean_upper_by_radius={
                    str(r):avg(p["uncertainty"][str(r)]["mean_upper_exact"] for p in pairs)
                    for r in RADII},
                mean_worst_common_shift=avg(
                    p["common_translation"]["minimum_exact"] for p in pairs),
                mean_best_common_shift=avg(
                    p["common_translation"]["maximum_exact"] for p in pairs))


def run(archive,group,predictions=None,include_held_ct=False):
    if group == "H" and predictions is None:
        raise ValueError("Precompute both prediction stacks for every held object first")
    objects = names(group)
    ct = group=="B" or include_held_ct
    frozen = _predictions(predictions,objects)
    results = []
    with ZipFile(archive) as z:
        lookup = _members(z,objects,ct)
        # Phase one constructs photo masks without any CT proxy or predictions.
        optical = {}
        for name in objects:
            data = z.read(lookup[name+"_photo.png"])
            p,meta = reference_mask(data)
            a = holes_a(decode_png(data)[0])[0] if ct else None
            optical[name] = (p,meta,a)
        for name in objects:
            p,meta,a = optical[name]
            row = dict(object=name,photo=meta)
            if frozen:
                cand,base,sha = frozen[name]
                row["prediction_npz_sha256"] = sha
                pair = paired_photo(cand,base,photo_holes=p)
                pair.pop("photo")
                row["paired"] = pair
            if ct:
                raw = z.read(lookup[name+"_recon_fbp_seg.mat"])
                row["segmentation_sha256"] = hashlib.sha256(raw).hexdigest()
                row["ct_comparison"] = compare_ct(p,a,raw)
            results.append(row)
    result = dict(group=group,objects=results,n_objects=len(results),
                  flagged=[r["object"] for r in results if r["photo"]["flags"]])
    if group=="B":
        verify_b(results)
        result["development_replay"] = "PASS"
    if ct:
        scores = [r["ct_comparison"]["dice"] for r in results]
        result["photo_vs_ct"] = dict(mean_dice=sum(scores)/len(scores),min_dice=min(scores))
    if frozen:
        result["paired_summary"] = summarize([row["paired"] for row in results])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--group",choices=["B","H"],required=True)
    ap.add_argument("--predictions",type=Path)
    ap.add_argument("--include-held-ct",action="store_true")
    args = ap.parse_args()
    output = run(args.archive,args.group,args.predictions,args.include_held_ct)
    print(json.dumps(output,indent=2,allow_nan=False))
