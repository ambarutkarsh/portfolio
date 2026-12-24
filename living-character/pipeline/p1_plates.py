"""Glasses-free clean plates for the base and each pose, from real pixels of the other poses."""

from common import *
from mesh import *
from m3_head import headcomp, gmask, warp, el
from scipy.interpolate import LinearNDInterpolator
from fill import membrane, exemplar

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def dense(X, gx=GX, gy=GY):
    """grid displacement -> per-pixel (bilinear, edge-extended)"""
    fx = np.interp(np.arange(W), gx, np.arange(len(gx))).astype(np.float32)
    fy = np.interp(np.arange(H), gy, np.arange(len(gy))).astype(np.float32)
    mx, my = np.meshgrid(fx, fy)
    return cv2.remap(X.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def inverse(X, gx=GX, gy=GY, step=2):
    """pose pixel -> base pixel displacement field (E: base = y + E(y))"""
    bx, by = np.meshgrid(gx, gy)
    P = np.stack([bx + X[..., 0], by + X[..., 1]], -1).reshape(-1, 2)
    B = np.stack([bx, by], -1).reshape(-1, 2)
    f = LinearNDInterpolator(P, B - P)
    q = np.mgrid[0:H:step, 0:W:step]
    e = f(q[1].astype(float), q[0].astype(float)).astype(np.float32)
    bad = np.isnan(e[..., 0])
    e = nearest_fill(e, ~bad)
    e = cv2.resize(e, (e.shape[1] * step, e.shape[0] * step), interpolation=cv2.INTER_LINEAR)
    return cv2.warpAffine(e, np.float32([[1, 0, -(step - 1) / 2], [0, 1, -(step - 1) / 2]]), (W, H), borderMode=cv2.BORDER_REPLICATE)


def tone(target, cand, ok, s=9):
    """shift cand so that its low frequencies meet the target where both are visible"""
    w = ok.astype(np.float32)
    d = (target - cand) * w[..., None]
    n = cv2.GaussianBlur(w, (0, 0), s)
    f = cv2.GaussianBlur(d, (0, 0), s) / np.maximum(n, 1e-3)[..., None]
    far = n < 0.02
    if far.any():
        f = nearest_fill(f, ~far)
    return cand + cv2.GaussianBlur(f, (0, 0), 3)


def pullpush(img, w):
    if min(w.shape) <= 3:
        return img / np.maximum(w[..., None], 1e-6)
    s = ((w.shape[1] + 1) // 2, (w.shape[0] + 1) // 2)
    lo = pullpush(cv2.resize(img, s, interpolation=cv2.INTER_AREA), cv2.resize(w, s, interpolation=cv2.INTER_AREA))
    return img + (1 - np.clip(w, 0, 1))[..., None] * cv2.resize(lo, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)


RG, RP, SH = 7, 8, 13


def base_plate(D):
    ba, bal = headcomp(13)
    hid = gmask(13, RG, SH)
    acc = np.zeros_like(ba)
    ws = np.zeros((H, W), np.float32)
    for i, d in D.items():
        pa, pal = headcomp(i)
        c = warp(pa, d)
        a = warp(pal.astype(np.float32), d, cv2.INTER_LINEAR, 0)
        g = warp(gmask(i, RP, SH).astype(np.float32), d, cv2.INTER_LINEAR, 0)
        vis = (g < 0.02) & (a > 0.98)
        dist = cv2.distanceTransform(vis.astype(np.uint8), cv2.DIST_L2, 3)
        ring = cv2.dilate(hid.astype(np.uint8), el(12)).astype(bool) & ~hid & vis & (bal > 0.98)
        c = tone(ba, c, ring)
        w = np.clip(dist / 7, 0, 1) ** 3
        w[~hid] = 0
        w *= np.where(np.abs(c - cv2.GaussianBlur(ba, (0, 0), 25)).max(-1) > 1e9, 0, 1)
        acc += c * w[..., None]
        ws += w
    got = ws > 0.02
    F = np.where(got[..., None], acc / np.maximum(ws, 1e-4)[..., None], ba)
    left = hid & ~got & (bal > 0.5)
    # what no drawing shows: skin continues its surrounding tone; behind the side arms real hair strands are copied in
    lu = F @ np.float32([0.299, 0.587, 0.114])
    skin = (lu > 125) & (F[..., 0] - F[..., 2] > 55) & (bal > 0.98)
    skin = cv2.erode(skin.astype(np.uint8), el(2)) > 0
    hair = left & ((xx < 428) | (xx > 818))
    sk = left & ~hair
    y0, y1, x0, x1 = 300, 600, 320, 940
    c = (slice(y0, y1), slice(x0, x1))
    G = membrane(F[c], sk[c], skin[c])
    sm = cv2.GaussianBlur(G, (0, 0), 2)
    F[c] = np.where(sk[c][..., None], sm, F[c])
    dark = (lu < 105) & (bal > 0.98)
    F[c] = exemplar(F[c], hair[c], (dark & ~hid)[c])
    # feather recovered/filled areas into the untouched drawing
    F = np.where(hid[..., None], F, ba)
    out = np.where(hid[..., None], F, ba)
    print("hidden", int((hid & (bal > 0.5)).sum()), "recovered from other poses", round(float((hid & got & (bal > 0.5)).sum() / (hid & (bal > 0.5)).sum()), 3))
    return out, bal, left


def pose_plate(i, B0, bal, X):
    pa, pal = headcomp(i)
    E = inverse(X)
    c = warp(B0, E)
    a = cv2.remap(bal, xx + E[..., 0], yy + E[..., 1], cv2.INTER_LINEAR, borderValue=0)
    hid = gmask(i, RP, SH)
    if i == 15:  # its outline is damaged: outline and rim come from the clean base
        sd = cv2.distanceTransform((a > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        own = cv2.distanceTransform((pal > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        k = np.clip((np.minimum(sd, own) - 9) / 8, 0, 1)
        k = cv2.GaussianBlur(k.astype(np.float32), (0, 0), 1.5)
        vis = (k > 0.99) & ~hid
        c = tone(
            pa, c, vis & (cv2.distanceTransform((a > 0.5).astype(np.uint8), cv2.DIST_L2, 5) < 40) | (vis & (cv2.dilate(hid.astype(np.uint8), el(12)) > 0)), 12
        )
        out = np.where(hid[..., None], c, pa * k[..., None] + c * (1 - k[..., None]))
        al = a
    else:
        ring = (cv2.dilate(hid.astype(np.uint8), el(12)) > 0) & ~hid & (pal > 0.98) & (a > 0.98)
        c = tone(pa, c, ring)
        out = np.where(hid[..., None], c, pa)
        al = np.where(hid, np.maximum(a, 0), pal)
    return out, al.astype(np.float32)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    R = np.load(f"{SP}/work/grid_pose.npz")
    ids = [16, 17, 15, 14]
    D = {i: dense(R[str(i)]) for i in ids}
    B0, bal, left = base_plate(D)
    with ProcessPoolExecutor(4) as ex:
        O = dict(zip(ids, ex.map(pose_plate, ids, [B0] * 4, [bal] * 4, [R[str(i)] for i in ids])))
    np.savez_compressed(
        f"{SP}/work/plates.npz",
        c13=np.clip(B0, 0, 255).astype(np.uint8),
        a13=bal.astype(np.float32),
        **{f"c{i}": np.clip(O[i][0], 0, 255).astype(np.uint8) for i in ids},
        **{f"a{i}": O[i][1] for i in ids},
    )
    dk = np.float32([24, 26, 32])
    al = lambda c, a: c * a[..., None] + dk * (1 - a[..., None])
    o = {13: (0, 0), 16: (50, 0), 17: (-30, 0), 15: (0, -30), 14: (0, 45)}
    t = [al(B0, bal)[300:520, 350:910]] + [al(*O[i])[300 + o[i][1] : 520 + o[i][1], 350 + o[i][0] : 910 + o[i][0]] for i in ids]
    save(
        "plates.png",
        np.vstack(
            [np.hstack([t[0], t[1]]), np.hstack([t[2], t[3]]), np.hstack([t[4], np.where(left[..., None], np.float32([255, 0, 255]), B0)[300:520, 350:910]])]
        ),
    )
