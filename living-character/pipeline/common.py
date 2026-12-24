"""Shared by every step: where files live, loading, compositing, filling and matting."""

import cv2, numpy as np, os
from scipy import ndimage as ndi

cv2.setNumThreads(1)  # scripts parallelise with processes; threads + fork deadlock
# this folder holds drawings/1.webp … 19.webp (input) and work/ (everything in between); see README
SP = os.environ.get("CHARACTER_BUILD", os.path.dirname(os.path.abspath(__file__)))
W = H = 1254


def load(i):
    return cv2.cvtColor(cv2.imread(f"{SP}/drawings/{i}.webp"), cv2.COLOR_BGR2RGB).astype(np.float32)


def save(name, a):
    a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 4:
        a = cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA)
    elif a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"{SP}/work/{name}", a)


def over(pm, alpha, bg):
    """premultiplied rgb 0..255 + alpha 0..1 over flat or image bg"""
    bg = np.asarray(bg, np.float32)
    return pm + (1 - alpha[..., None]) * bg


def nearest_fill(img, known):
    """fill unknown pixels with the nearest known colour"""
    idx = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return img[idx[0], idx[1]]


def matte_known_bg(C, B, solid, maybe, smooth=2.0):
    """alpha of C over known background B. solid: definitely fg, maybe: region where alpha is unknown."""
    F = nearest_fill(C, solid)
    F = np.where(solid[..., None], C, cv2.GaussianBlur(F, (0, 0), smooth))
    d = B - F
    den = np.maximum((d * d).sum(-1), 1.0)
    a = ((B - C) * d).sum(-1) / den
    a = np.clip(a, 0, 1)
    a = np.where(solid, 1, np.where(maybe, a, 0))
    pm = np.clip(C - (1 - a[..., None]) * B, 0, 255)
    pm = np.minimum(pm, 255 * a[..., None])
    return pm.astype(np.float32), a.astype(np.float32)
