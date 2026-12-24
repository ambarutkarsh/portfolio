"""Beard edge in front of the dark collar opening (side poses): dark on dark defeats the matte, so the edge is traced from the drawing."""

from common import *

EDGE = {
    16: ([(782, 717), (791, 711), (804, 701), (815.6, 691.5), (828, 679), (839, 662)], (780, 834)),
    17: ([(430, 664), (441.8, 682), (449, 692), (455.5, 698), (465.5, 706.7), (474, 714)], (440, 475)),
}
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
for i, (q, (x0, x1)) in EDGE.items():
    f = f"{SP}/work/head_{i}.npz"
    z = dict(np.load(f).items())
    C = load(i)
    q = np.float32(q)
    l = np.interp(np.arange(W), q[:, 0], q[:, 1])
    s = np.interp(np.arange(W), (q[1:, 0] + q[:-1, 0]) / 2, np.abs(np.diff(q[:, 1]) / np.diff(q[:, 0])))
    d = (l[None] - yy) / np.sqrt(1 + s**2)[None]  # distance above the edge
    L = cv2.GaussianBlur(C, (0, 0), 0.8) @ np.float32([0.299, 0.587, 0.114])
    k = (xx >= x0) & (xx <= x1) & (yy > 625) & ((L < 92) | ((d > 2.5) & (L < 165)) | (d > 9))
    new = np.clip(d + 0.5, 0, 1)
    a = np.where(k & (d > 0), np.maximum(new, z["a"]), np.where(k & (d > -14) & (xx > x0 + 3), np.minimum(new, z["a"]), z["a"]))
    F = np.where((k & (d > 0))[..., None], C, z["F"].astype(np.float32))
    core = k & (d > 1.5)
    F = np.where((k & (d <= 1.5) & (d > -3))[..., None], nearest_fill(F, core | ((a > 0.98) & ~k)), F)
    z["a"] = a.astype(np.float32)
    z["F"] = F.clip(0, 255).astype(np.uint8)
    np.savez_compressed(f, **z)
