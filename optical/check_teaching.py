"""Teaching TA cross-check of the forward canonical convention and inverse scorer."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import io
import math
import sys
import zipfile
import numpy as np
from scipy import ndimage as ndi
from scipy.io import loadmat
from photo_test import ROI, STARTS, digest, original_stack


def canonical(air,angle):
    row,col = np.indices((512,512),dtype=float)-255.5
    co,si = math.cos(math.radians(angle)),math.sin(math.radians(angle))
    coords = np.array([co*row-si*col+255.5,si*row+co*col+255.5])
    sampled = ndi.map_coordinates(air.astype(float),coords,order=1,mode="constant")
    return sampled.reshape(128,4,128,4).sum(axis=(1,3)) >= 8


def verify(archive):
    path = "htc2022_teaching_data/htc2022_ta_full_recon_fbp_seg.mat"
    with zipfile.ZipFile(archive) as z:
        data = z.read(path)
    plate = loadmat(io.BytesIO(data),simplify_cells=True,mat_dtype=True)["reconFullFbpSeg"]
    air = ndi.binary_fill_holes(plate) & ~plate
    stack = np.stack([canonical(air,s) for s in STARTS])
    restored = original_stack(stack)
    print("ta, canonical and original hole mask digests",digest(stack),digest(air))
    print("back",digest(restored))
    # Original independent calls to the project's ground-truth convention.
    assert digest(stack) == "6e3894edb9a95ca377c293a0bb77061adfc2bf8debdf45fe3d9c0f427684aaed"
    assert digest(air) == "8e33997d9054be66c235ba34ab4f85ed8c3ff676d6a3e990f59e36a56f350203"
    assert digest(restored) == "e9cc54fd1bb7ad1232dc8437115e452b7ebfcc927eaeb9e52fe5f89147e9779b"
    for s,x in zip(STARTS,restored):
        score = 2*np.count_nonzero(x&air&ROI)/(np.count_nonzero(x&ROI)+np.count_nonzero(air&ROI))
        print("ta",s,score)
        assert score > .95
    print("PASS")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify(sys.argv[1])
