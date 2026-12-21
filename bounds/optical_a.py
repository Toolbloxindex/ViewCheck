"""Frozen A. Positive is an optical hole. RGB images and masks are row-major."""
import numpy as np
from scipy import ndimage as ndi

yy, xx = np.indices((512,512))
r2 = (xx-255.5)**2 + (yy-255.5)**2
ROI = r2 <= 210**2
BAND = ROI & (r2 >= 196**2)


def luminance(rgb):
    if rgb.shape != (512,512,3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB 512 by 512")
    y = (299 * rgb[:,:,0].astype(np.int32) + 587 * rgb[:,:,1].astype(np.int32)
         + 114 * rgb[:,:,2].astype(np.int32) + 500) // 1000
    return ndi.median_filter(y.astype(np.uint8),size=3,mode="reflect")


def otsu(values):
    hist = np.bincount(values.ravel(), minlength=256)
    n = int(values.size)
    total = sum(i * int(c) for i,c in enumerate(hist))
    left = part = 0
    winner = None
    for i,c in enumerate(hist):
        left += int(c)
        part += i * int(c)
        if not 0 < left < n:
            continue
        num = (part * n - total * left)**2
        den = left * (n-left)
        if winner is None or num * prevden > prevnum * den:
            winner, prevnum, prevden = i,num,den
    if winner is None:
        raise ValueError("No intensity separation")
    return winner


def holes(rgb):
    y = luminance(rgb)
    t = otsu(y[ROI])
    dark = y <= t
    dark_fraction = float(dark[BAND].mean())
    mask = ~dark if dark_fraction > .5 else dark
    labels, _ = ndi.label(mask, np.ones((3,3),bool))
    keep = np.bincount(labels.ravel()) >= 16
    keep[0] = False
    return keep[labels], {"threshold": t, "dark_in_band": round(dark_fraction,4)}
