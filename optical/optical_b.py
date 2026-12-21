"""Frozen B optical hole mask. The source images are row-major uint8 RGB."""
import numpy as np
from scipy import ndimage as ndi
from optical_a import ROI, BAND, luminance, otsu


def holes(rgb):
    y = luminance(rgb)
    t = otsu(y[ROI])
    bright = y > t
    raw_seed = bright & (np.min(rgb,axis=2) >= 215) & (np.ptp(rgb,axis=2) <= 18)
    ay,ax = np.ogrid[-3:4,-3:4]
    seed = ndi.binary_erosion(raw_seed, structure=(ax*ax+ay*ay <= 9))
    labels, n = ndi.label(bright, structure=np.ones((3,3),bool))
    qualifies = np.zeros(n + 1, bool)
    qualifies[np.unique(labels[seed])] = True
    outside = np.zeros(n + 1, bool)
    for edge in (labels[0], labels[-1], labels[:,0], labels[:,-1]):
        outside[np.unique(edge)] = True
    qualifies[0] = outside[0] = False
    selected = qualifies & ~outside
    p = selected[labels]
    flags = []
    if not np.any(p & ROI):
        flags.append("empty")
    if float(bright[BAND].mean()) > 0.20:
        flags.append("bright rim")
    if np.any(outside[labels] & ROI):
        flags.append("exterior reaches ROI")
    if np.any(p & ~ROI):
        flags.append("aperture outside ROI")
    return p, {"threshold": t, "dark_in_band": round(1-float(bright[BAND].mean()),4),
               "full_components": int(selected.sum()), "flags": flags}
