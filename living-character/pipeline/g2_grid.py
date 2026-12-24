"""Displacement of the glasses mesh in every pose: homography, refined by flow on the isolated layers."""

from common import *
from mesh import *
from m2_flow import dis, gray
from m3_head import GF, el

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def flat(i):
    Z = np.load(f"{SP}/work/glass.npz")
    return over(Z[f"p{i}"], Z[f"a{i}"], np.float32([235, 150, 95]))


def solve(i):
    Hm = GF[f"H{i}"]
    f = GF["front13"]
    w = Hm[2, 0] * xx + Hm[2, 1] * yy + Hm[2, 2]
    D = np.stack([(Hm[0, 0] * xx + Hm[0, 1] * yy + Hm[0, 2]) / w - xx, (Hm[1, 0] * xx + Hm[1, 1] * yy + Hm[1, 2]) / w - yy], -1).astype(np.float32)
    c = (slice(330, 530), slice(370, 890))
    a = flat(13)
    b = flat(i)
    W_ = lambda D: cv2.remap(b, (xx + D[..., 0])[c], (yy + D[..., 1])[c], cv2.INTER_CUBIC, borderValue=(235, 150, 95))
    m = (cv2.dilate(f.astype(np.uint8), el(3)) > 0)[c]
    e0 = np.abs(W_(D) - a[c]).mean(-1)[m].mean()
    for s in (12, 7, 5):
        fl = dis(gray(a[c]), gray(W_(D)), finest=0)
        n = np.linalg.norm(fl, axis=2, keepdims=True)
        fl *= np.minimum(1, 6 / np.maximum(n, 1e-3))
        k = m.astype(np.float32)
        D[c] += cv2.GaussianBlur(fl * k[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(k, (0, 0), s), 0.05)[..., None]
    e1 = np.abs(W_(D) - a[c]).mean(-1)[m].mean()
    py, px = np.nonzero(f & ((xx + yy) % 3 == 0))
    P = np.stack([px, py], 1).astype(float)
    d = D[py, px].astype(float)
    X = fit(P, d, np.full(len(P), 3.0), bend=60.0, g=GLASS)
    print(i, "frame diff", e0.round(2), "->", e1.round(2), "min cell", jac(GLASS.pos() + X, GLASS).min().round(2), flush=True)
    return X


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ids = [16, 17, 15, 14]
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(solve, ids)))
    np.savez_compressed(f"{SP}/work/grid_glass.npz", **{str(i): R[i] for i in ids})
