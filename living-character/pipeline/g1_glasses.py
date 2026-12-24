"""Segment the frame front in the base, register it to every pose with an ECC homography, then mask the side arms."""

from common import *
from s2_neck import lum

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
OFF = {13: (0, 0), 7: (0, -2), 8: (-14, 14), 9: (-26, 13), 11: (-2, 0), 14: (1, 70), 15: (2, -48), 16: (73, -2), 17: (-53, 1), 18: (0, 0)}


def navy(a):
    s = cv2.GaussianBlur(a, (0, 0), 0.7)
    return s[..., 2] - s[..., 0], lum(s)


def base_front():
    a = load(13)
    br, L = navy(a)
    box = (xx > 415) & (xx < 836) & (yy > 360) & (yy < 494)
    eyes = ((((xx - 531) / 60) ** 2 + ((yy - 408) / 30) ** 2) < 1) | ((((xx - 718) / 60) ** 2 + ((yy - 408) / 30) ** 2) < 1)
    strict = (br > 1) & (L < 120) & box & ~eyes
    loose = (br > -9) & (L < 100) & box & ~eyes
    # hair/sideburn is brown (br<-9 when lit); frame bars stay inside these x-ranges below the hinge
    loose &= ~((yy > 404) & ((xx < 430) | (xx > 814)))
    loose |= (L < 92) & (yy > 392) & (yy < 492) & (xx > 428) & (xx < np.where(yy > 404, 814, 822)) & ~eyes  # rims below the hinges: darkness alone is enough
    lab, n = ndi.label(loose | strict)
    keep = np.bincount(lab[strict])
    keep[0] = 0
    m = lab == keep.argmax()
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    h = ndi.binary_fill_holes(m) & ~m
    hl, n = ndi.label(h)
    for k in range(1, n + 1):
        if (hl == k).sum() < 500:
            m |= hl == k
    return m


def frameness(im):
    """dark AND not brown: skin, brows and hair behind the frame do not pull the fit"""
    q = cv2.GaussianBlur(im, (0, 0), 0.7)
    L = lum(q)
    br = q[..., 2] - q[..., 0]
    return (np.clip((br + 16) / 14, 0, 1) * np.clip((150 - L) / 90, 0, 1) * 255).astype(np.float32)


def register(i, m):
    """robust Gauss-Newton homography on the frame pixels, coarse to fine"""
    dx, dy = OFF[i]
    A, B = frameness(load(13)), frameness(load(i))
    roi = cv2.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    py, px = np.nonzero(roi)
    sel = np.random.default_rng(1).permutation(len(px))[:9000]
    px, py = px[sel].astype(np.float64), py[sel].astype(np.float64)
    cx, cy, sc = 625.0, 427.0, 220.0
    u, v = (px - cx) / sc, (py - cy) / sc
    p = np.array([1, 0, dx / sc, 0, 1, dy / sc, 0, 0], float)
    res = 0
    for s, it, dof in ((9, 40, 6), (5, 40, 6), (5, 30, 8), (2.5, 40, 8), (1.0, 40, 8)):
        a = cv2.GaussianBlur(A, (0, 0), s)[py.astype(int), px.astype(int)]
        b = cv2.GaussianBlur(B, (0, 0), s)
        gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8) * sc
        gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8) * sc
        for _ in range(it):
            w = p[6] * u + p[7] * v + 1
            X = (p[0] * u + p[1] * v + p[2]) / w
            Y = (p[3] * u + p[4] * v + p[5]) / w
            mx, my = (X * sc + cx).astype(np.float32), (Y * sc + cy).astype(np.float32)
            S = lambda q: cv2.remap(q, mx[None], my[None], cv2.INTER_LINEAR)[0].astype(float)
            r = S(b) - a
            Gx, Gy = S(gx) / w, S(gy) / w
            J = np.stack([Gx * u, Gx * v, Gx, Gy * u, Gy * v, Gy, -(Gx * X + Gy * Y) * u, -(Gx * X + Gy * Y) * v], 1)[:, :dof]
            k = 12.0
            W_ = 1 / np.maximum(1, np.abs(r) / k)
            JW = J * W_[:, None]
            d = np.linalg.solve(JW.T @ J + 1e-3 * np.eye(dof) * np.trace(JW.T @ J) / dof, -JW.T @ r)
            p[:dof] += d
            if np.abs(d).max() < 1e-6:
                break
        res = np.abs(r).mean()
    N = np.array([[1 / sc, 0, -cx / sc], [0, 1 / sc, -cy / sc], [0, 0, 1]])
    M = np.linalg.inv(N) @ np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1]]) @ N
    return M / M[2, 2], res


if __name__ == "__main__":
    m = base_front()
    out = {"front13": m}
    t = []
    a = load(13)
    v = a.copy()
    v[m] = v[m] * 0.3 + np.float32([0, 255, 60]) * 0.7
    t.append(v[330:510, 340:920])
    from concurrent.futures import ProcessPoolExecutor

    ids = (16, 17, 15, 14, 7, 8, 9, 11)
    with ProcessPoolExecutor(4) as ex:
        RR = list(ex.map(register, ids, [m] * 8))
    for i, (M, cc) in zip(ids, RR):
        out[f"H{i}"] = M
        b = load(i)
        w = cv2.warpPerspective(m.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
        dx, dy = OFF[i]
        e = w > 0.5
        ed = e & ~ndi.binary_erosion(e, iterations=1)
        v = b.copy()
        v[ed] = (0, 255, 60)
        t.append(v[330 + dy : 510 + dy, 340 + dx : 920 + dx])
        print(i, "mean residual", round(float(cc), 4))
    np.savez_compressed(f"{SP}/work/gfront.npz", **out)
    save("gm.png", np.vstack([np.hstack(t[k : k + 3]) for k in (0, 3, 6)]))
