"""Photo-only, common-reference scoring for four canonical HTC hole predictions.

Input arrays are Boolean [4,128,128] with True for holes. Native rows increase
down. Starts are exactly 0,45,90,135 degrees in that order. No CT labels needed.
"""
from fractions import Fraction
from functools import lru_cache
import hashlib
from io import BytesIO
from math import sqrt
import numpy as np
from optical_b import ROI, holes
from paired_dice import stress

STARTS = (0, 45, 90, 135)
RADII = (0, 1, 2, 3, 5)


def decode_png(data):
    from PIL import Image
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("Provide raw PNG bytes")
    with Image.open(BytesIO(data)) as im:
        if im.format != 'PNG' or im.size != (512,512) or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Expected a single 512 x 512 PNG")
        rgb = np.asarray(im.convert("RGB"))
        diag = {"mode": im.mode,
                "alpha_range": list(im.convert("RGBA").getchannel("A").getextrema())}
    return rgb, diag


def _bool(x, shape):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind != 'b':
        raise ValueError(f"Expected Boolean prediction or mask with shape {shape}")
    return a


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype=np.uint8).tobytes(order='C')).hexdigest()


@lru_cache(maxsize=1)
def _lookup():
    """Index into canonical grids at each original 512 pixel center."""
    y, x = np.indices((512,512),dtype=np.int32)
    X, Y = x.astype(float)-255.5, y.astype(float)-255.5
    # Inverse of the canonical-to-original sampling map used to make labels.
    # Combine integer differences before multiplying to preserve exact zero.
    t = sqrt(.5)
    grids = [(X,Y), ((X-Y)*t,(X+Y)*t), (-Y,X), (-(X+Y)*t,(X-Y)*t)]
    result = []
    for u,v in grids:
        j = np.floor((u+256)/4).astype(np.int32)
        i = np.floor((v+256)/4).astype(np.int32)
        inside = (j>=0)&(j<128)&(i>=0)&(i<128)
        if not inside[ROI].all():
            raise RuntimeError("Scoring region exceeds canonical field of view")
        # Index 16384 is the explicit out-of-frame False sentinel.
        idx = np.where(inside, 128*i+j, 16384).astype(np.int32)
        idx.flags.writeable = False
        result.append(idx)
    return tuple(result)


def original_stack(canonical):
    """Back-map [4,128,128] hole masks onto the original [4,512,512] photo frame."""
    a = _bool(canonical, (4,128,128))
    return np.stack([np.append(x.ravel(), False)[idx] for x,idx in zip(a,_lookup())])


def reference_mask(photo_bytes=None, *, rgb=None, photo_holes=None):
    if sum(t is not None for t in (photo_bytes,rgb,photo_holes)) != 1:
        raise ValueError("Provide exactly one of photo_bytes, rgb, photo_holes")
    meta = {}
    if photo_bytes is not None:
        rgb, meta = decode_png(photo_bytes)
        meta["png_sha256"] = hashlib.sha256(photo_bytes).hexdigest()
    if rgb is not None:
        photo_holes, diag = holes(rgb)
        meta.update(diag)
        if "alpha_range" in meta and meta["alpha_range"] != [255,255]:
            meta["flags"].append("nonopaque PNG")
    else:
        meta["flags"] = ["precomputed photo mask"]
    p = _bool(photo_holes, (512,512))
    meta.update(roi_area=int(np.count_nonzero(ROI)),
                photo_hole_area=int(np.count_nonzero(p & ROI)),
                mask_sha256=digest(p))
    return p, meta


def _scores(stack, p):
    truth = p & ROI
    n = int(np.count_nonzero(truth))
    scores = []
    for mask in stack:
        denom = n + int(np.count_nonzero(mask & ROI))
        tp = int(np.count_nonzero(mask & truth))
        scores.append(Fraction(2*tp, denom) if denom else Fraction(0))
    return scores


def _mean(values):
    return sum(values,Fraction(0))/len(values)


def _translation(a, b, p):
    # The 210-pixel radius region excludes every wrapped edge.
    grid = []
    for dr in range(-2,3):
        for dc in range(-2,3):
            y = np.roll(p,(dr,dc),axis=(0,1))
            delta = _mean(_scores(a,y)) - _mean(_scores(b,y))
            grid.append((delta,dr,dc))
    worst, best = min(grid), max(grid)
    return {"minimum": float(worst[0]), "minimum_exact": str(worst[0]),
            "worst_row_col": list(worst[1:]),
            "maximum": float(best[0]), "maximum_exact": str(best[0]),
            "best_row_col": list(best[1:]),
            "all_row_col_delta": [[i,j,float(d)] for d,i,j in grid]}


def paired_photo(candidate, baseline, photo_bytes=None, *, rgb=None, photo_holes=None):
    """Return a JSON-ready per-object result. Positive delta favours candidate.

    The third positional argument may be raw PNG bytes. As an alternative,
    supply rgb=uint8_array or photo_holes=Boolean_512_mask. No auto-alignment.
    """
    p, meta = reference_mask(photo_bytes, rgb=rgb, photo_holes=photo_holes)
    a, b = original_stack(candidate), original_stack(baseline)
    sa, sb = _scores(a,p), _scores(b,p)
    differences = [x-y for x,y in zip(sa,sb)]
    sweep = [stress(x,y,p,ROI,RADII) for x,y in zip(a,b)]
    uncertainty = {}
    for radius in RADII:
        lo = [s[radius][0][0].delta for s in sweep]
        hi = [s[radius][0][1].delta for s in sweep]
        if radius == 0 and not (lo == differences == hi):
            raise RuntimeError("Nominal radius cross-check failed")
        uncertainty[str(radius)] = dict(
            sizes=list(sweep[0][radius][1]), min_by_start=list(map(float,lo)),
            max_by_start=list(map(float,hi)), mean_lower=float(_mean(lo)),
            mean_upper=float(_mean(hi)), mean_lower_exact=str(_mean(lo)),
            mean_upper_exact=str(_mean(hi)))
    return dict(photo=meta, starts=list(STARTS),
                candidate_sha256=digest(candidate), baseline_sha256=digest(baseline),
                candidate_by_start=list(map(float,sa)), baseline_by_start=list(map(float,sb)),
                delta_by_start=list(map(float,differences)), candidate_mean=float(_mean(sa)),
                baseline_mean=float(_mean(sb)), mean_delta=float(_mean(differences)),
                mean_delta_exact=str(_mean(differences)), uncertainty=uncertainty,
                common_translation=_translation(a,b,p))


if __name__ == "__main__":
    from pathlib import Path
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="NPZ, candidate and baseline Boolean arrays")
    parser.add_argument("photo", type=Path, help="Original optical PNG")
    args = parser.parse_args()
    with np.load(args.predictions, allow_pickle=False) as pred:
        result = paired_photo(pred["candidate"],pred["baseline"],args.photo.read_bytes())
    print(json.dumps(result, indent=2, allow_nan=False))
