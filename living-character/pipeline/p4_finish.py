"""Final face plates: the untouched drawing wherever no glasses pixel sits, seamless clone of the resting face underneath them."""

from common import *
from mesh import *
from m3_head import headcomp, GF, el, warp
from marks import AP
from fill import membrane
from p1_plates import inverse

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
# far side of the turned head: what lies between hair edge and ear edge is background, also behind the frame
OUT = {
    16: [
        (871, 353),
        (870, 356),
        (861, 367),
        (852, 376),
        (847.5, 384),
        (846, 395),
        (847, 404),
        (855, 403),
        (863, 405),
        (871, 409.5),
        (878, 416.5),
        (882, 427),
        (905, 427),
        (905, 353),
    ],
    17: [(378, 355), (382.5, 365), (388, 374), (392, 384), (394, 395), (393, 404.5), (385, 408.5), (378, 416), (373, 425), (350, 425), (350, 355)],
}


def aapoly(q, ss=8):
    q = np.float32(q)
    x0, y0 = np.floor(q.min(0)).astype(int) - 2
    x1, y1 = np.ceil(q.max(0)).astype(int) + 3
    m = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    cv2.fillPoly(m, [np.round((q - [x0, y0] + 0.5) * ss * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
    o = np.zeros((H, W), np.float32)
    o[y0:y1, x0:x1] = cv2.resize(m, None, fx=1 / ss, fy=1 / ss, interpolation=cv2.INTER_AREA) / 255.0
    return o


def front(i):
    f = GF["front13"].astype(np.float32)
    return ((f if i == 13 else cv2.warpPerspective(f, GF[f"H{i}"], (W, H))) > 0.5).astype(np.uint8)


def glasses(i, G):
    """drop stray specks: outside the lenses the frame picture ends at the frame, only the soft shadow below may go further"""
    f = front(i)
    lens = ndi.binary_fill_holes(f).astype(np.uint8) & ~f
    r = np.nonzero(f.any(1))[0]
    t = (yy - r[0]) / (r[-1] - r[0])
    keep = cv2.dilate(f, el(1)).astype(bool) | (lens > 0) | ((t > 0.42) & (cv2.dilate(f, el(16)) > 0))
    for q in AP[i][1:] if i in (16, 17) else []:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.int32(q)], 1)
        keep |= m > 0
    k = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 0.6)
    k = np.where(cv2.erode(keep.astype(np.uint8), el(1)) > 0, 1, k)
    pm, a = G[f"fp{i}"] * k[..., None], G[f"fa{i}"] * k
    # inside the lens right at a dark edge only shadow (dark) or rim light (bright, thin) is allowed, no skin coloured crumbs
    lab, n = ndi.label(a > 0.3)
    sz = ndi.sum(a > 0.3, lab, range(1, n + 1))
    small = np.isin(lab, 1 + np.nonzero(sz < 25)[0])
    small = cv2.dilate(small.astype(np.uint8), el(1)) > 0
    small &= a < 0.98
    a = np.where(small, 0, a)
    pm = np.where(small[..., None], 0, pm)
    return pm.astype(np.float32), a.astype(np.float32)


def telea(P, hole, ok, r=5):
    """fill from the drawing's own neighbouring pixels only"""
    ys, xs = np.nonzero(hole)
    if len(ys) == 0:
        return P
    y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 21, max(xs.min() - 20, 0), xs.max() + 21
    q = (slice(y0, y1), slice(x0, x1))
    m = (hole | ~ok)[q]
    src = nearest_fill(P[q], ~m) if (~m).any() else P[q]
    im = np.where(m[..., None], src, P[q]).clip(0, 255).astype(np.uint8)
    f = cv2.inpaint(im, (m & hole[q]).astype(np.uint8), r, cv2.INPAINT_NS).astype(np.float32)
    o = P.copy()
    o[q] = np.where(hole[q][..., None], f, P[q])
    return o


def finish(i, base=None):
    Z = dict(np.load(f"{SP}/work/plates2.npz").items())
    G = dict(np.load(f"{SP}/work/glass3.npz").items())
    X = None if i == 13 else np.load(f"{SP}/work/grid_pose.npz")[str(i)]
    C, pal = headcomp(i)
    P, a0 = Z[f"c{i}"].astype(np.float32), Z[f"a{i}"]
    fp, fa = glasses(i, G)
    la, ra = G[f"la{i}"], G[f"ra{i}"]
    ga = 1 - (1 - fa) * (1 - la) * (1 - ra)
    f = front(i)
    dist = cv2.distanceTransform(1 - f, cv2.DIST_L2, 5)
    own = np.ones((H, W), bool)
    if i == 15:
        own = cv2.distanceTransform((np.minimum(a0, pal) > 0.5).astype(np.uint8), cv2.DIST_L2, 5) > 17
    poly = aapoly(OUT[i]) if i in OUT else np.zeros((H, W), np.float32)
    solid = ga > 0.45
    guard = cv2.dilate(solid.astype(np.uint8), el(2)) > 0
    for q in AP[i]:  # the whole drawn side arm counts as glasses, except the ear in front of it
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.int32(q)], 1)
        guard |= (cv2.dilate(m, el(1)) > 0) & ~(
            (C[..., 0] - C[..., 2] > 85) & (C.mean(-1) > 120) & (ga < 0.02) & (cv2.dilate(solid.astype(np.uint8), el(1)) == 0)
        )
    q = cv2.GaussianBlur(C, (0, 0), 0.6)
    rb = q[..., 0] - q[..., 2]
    L = q @ np.float32([0.299, 0.587, 0.114])
    near = cv2.dilate(solid.astype(np.uint8), el(7)) > 0
    glassy = (
        near & (pal > 0.5) & (((rb < 2) & (L < 130)) | ((rb < 30) & (L > 98) & (L < 235))) & ~((dist > 5) & (ndi.binary_fill_holes(f)))
    )  # not inside the lenses (eye white)
    glassy = cv2.morphologyEx(glassy.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    guard |= cv2.dilate(glassy, el(1)) > 0
    farz = (xx > 835) if i == 16 else (xx < 418) if i == 17 else np.zeros((H, W), bool)
    guard |= farz & ((cv2.dilate(f, el(4)) > 0) | (ga > 0.02)) & (yy > 355)
    free = (ga < 0.02) & ~guard & own & (pal > 0.98) & (poly < 0.02)
    d = np.abs(C - P).max(-1)
    skin = (C[..., 0] - C[..., 2] > 55) & (C.mean(-1) > 105)
    use = free & ((d > 10) | (dist > 18) | ~skin)
    P = np.where(use[..., None], C, P)
    al = a0.copy() if i == 15 else np.where((ga > 0.02) | guard, 1, pal)
    if i in OUT:
        al = np.where(cv2.dilate(f, el(4)) > 0, 1, al)
        nf = (cv2.dilate(f, el(4)) > 0) | (ga > 0.02) | guard
        al = np.where(nf & (poly <= 0) & (pal < 0.5) & ~((xx > 846) & (xx < 884) if i == 16 else (xx > 370) & (xx < 396)), 0, al)
        al = np.minimum(al, 1 - poly)
    y0, y1, x0, x1 = 300, 560, 330, 930
    s = (slice(y0, y1), slice(x0, x1))
    if i == 13:
        P = telea(P, guard & ~solid & ~free & (dist > 3), free | solid, 3)
    else:
        B, Ba = base
        core = Ba > 0.95
        B = nearest_fill(B, core)
        E = inverse(X)
        c = warp(B, E)
        if i == 15:  # outline and rim: the clean resting face, only its broad tone follows this drawing
            w = (al > 0.9).astype(np.float32)
            lo = cv2.GaussianBlur((P - c) * w[..., None], (0, 0), 14) / np.maximum(cv2.GaussianBlur(w, (0, 0), 14), 0.02)[..., None]
            k = cv2.GaussianBlur((~own).astype(np.float32), (0, 0), 2)[..., None] * (al > 0.01)[..., None]
            P = P * (1 - k) + np.clip(c + np.clip(lo, -30, 30), 0, 255) * k
        hid = guard & (al > 0.01)
        far = hid & ((xx > 835) if i == 16 else (xx < 418) if i == 17 else False)
        src = free & ~hid & (al > 0.98) & (np.abs(P - c).max(-1) < 40)
        dm = membrane(np.clip(P - c, -45, 45)[s], hid[s], src[s])
        n = P.copy()
        n[s] = np.clip(c[s] + dm, 0, 255)
        P = np.where(hid[..., None], n, P)
        if i in OUT:
            P = telea(P, far, free, 6)
    core = al > 0.9
    P = np.where(core[..., None], P, nearest_fill(P, core))
    return np.clip(P, 0, 255), al.astype(np.float32), fp, fa


def residual(i, P, al, fp, fa, G):
    """make plate + glasses equal the drawing. Differences that look like glasses go to the nearest part, everything else belongs to the face"""
    C, pal = headcomp(i)
    f = front(i)
    lay = {"f": [fp.copy(), fa.copy()], "l": [G[f"lp{i}"].copy(), G[f"la{i}"].copy()], "r": [G[f"rp{i}"].copy(), G[f"ra{i}"].copy()]}

    def comp(P):
        v = P * al[..., None] + 254 * (1 - al[..., None])
        for k in "lrf":
            v = over(lay[k][0], lay[k][1], v)
        return v

    own = np.ones((H, W), bool)
    if i == 15:
        own = cv2.distanceTransform((np.minimum(al, pal) > 0.5).astype(np.uint8), cv2.DIST_L2, 5) > 12
    q = cv2.GaussianBlur(C, (0, 0), 0.5)
    rb = q[..., 0] - q[..., 2]
    L = q @ np.float32([0.299, 0.587, 0.114])
    lens = ndi.binary_fill_holes(f) & (f == 0)
    skinny = (rb > 62) & (L > 112)
    hairy = (rb > 7) & (L < 100)
    for k in "lr":  # nothing of the ear or the hair travels with a side arm
        p_, a_ = lay[k]
        drop = (a_ > 0) & (skinny | (hairy & (cv2.erode((a_ > 0.9).astype(np.uint8), el(2)) == 0) & (rb < 34))) & (f == 0)
        drop = drop & (cv2.erode((a_ > 0.9).astype(np.uint8), el(3)) == 0)
        lay[k] = [np.where(drop[..., None], 0, p_).astype(np.float32), np.where(drop, 0, a_).astype(np.float32)]
    d = {
        k: cv2.distanceTransform((lay[k][1] < 0.5).astype(np.uint8), cv2.DIST_L2, 5) if (lay[k][1] >= 0.5).any() else np.full((H, W), 1e3, np.float32)
        for k in lay
    }
    m = np.minimum.reduce(list(d.values()))
    v = comp(P)
    e = np.abs(C - v).max(-1)
    bad = (e > 7) & (m < 9) & own
    b0 = e[own & (m < 9)].mean()
    # soft edge of the frame in front of plain background: a real matte, never white paint
    core = cv2.erode(f, el(2)) > 0
    F = nearest_fill(C, core)
    bgz = (al < 0.02) & (d["f"] < 5) & (cv2.dilate(f, el(4)) > 0)
    am = np.clip(((254 - C) * (254 - F)).sum(-1) / np.maximum(((254 - F) ** 2).sum(-1), 1), 0, 1)
    am = np.where(am < 0.06, 0, am)
    lay["f"][1] = np.where(bgz, am, lay["f"][1]).astype(np.float32)
    lay["f"][0] = np.where(bgz[..., None], F * am[..., None], lay["f"][0]).astype(np.float32)
    bad &= ~bgz
    tot = 1 - (1 - lay["f"][1]) * (1 - lay["l"][1]) * (1 - lay["r"][1])
    r = np.nonzero(f.any(1))[0]
    t = (yy - r[0]) / (r[-1] - r[0])
    face = bad & (tot < 0.85) & (al > 0.98) & ~lens & (((d["f"] > 9) & (skinny | hairy | (m > 2.2))) | ((t < 0.2) & (d["f"] > 2.5)))  # belongs to the face
    pmt = v - (P * al[..., None] + 254 * (1 - al[..., None])) * (1 - tot[..., None])
    Pn = np.clip((C - pmt) / np.maximum(1 - tot, 0.15)[..., None], 0, 255)
    P = np.where(face[..., None], Pn, P)
    v = comp(P)
    bad &= np.abs(C - v).max(-1) > 7
    a = np.maximum((v - C) / np.maximum(v, 1), (C - v) / np.maximum(255 - v, 1)).max(-1).clip(0, 1)
    a = np.clip(a * 1.15, 0, 1)
    pm = np.clip(C - (1 - a[..., None]) * v, 0, 255 * a[..., None])
    for k in lay:
        z = bad & (d[k] <= m + 1e-3) & (m < (3 if k != "f" else 9))
        p_, a_ = lay[k]
        lay[k] = [np.where(z[..., None], pm + (1 - a[..., None]) * p_, p_).astype(np.float32), np.where(z, a + (1 - a) * a_, a_).astype(np.float32)]
    e = np.abs(C - comp(P)).max(-1)
    print(i, "near-glasses error", b0.round(2), "->", e[own & (m < 9)].mean().round(2), "share over 20:", (e[own & (m < 9)] > 20).mean().round(4))
    return P, lay


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    b = finish(13)
    ids = [16, 17, 15, 14]
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(finish, ids, [(b[0], b[1])] * 4)))
    R[13] = b
    G = dict(np.load(f"{SP}/work/glass3.npz").items())
    out = {}
    for i in R:
        P, l = residual(i, *R[i], G)
        al = R[i][1]
        out[f"c{i}"] = P.clip(0, 255).astype(np.uint8)
        out[f"a{i}"] = al
        for k in l:
            G[f"{k}p{i}"], G[f"{k}a{i}"] = l[k]
        # signed distance to the solid outline (stray hairs ignored), used to morph silhouettes between drawings
        so = cv2.morphologyEx((al > 0.5).astype(np.uint8), cv2.MORPH_OPEN, el(3))
        out[f"s{i}"] = np.clip(cv2.distanceTransform(so, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - so, cv2.DIST_L2, 5), -40, 40).astype(np.float32)
    np.savez_compressed(f"{SP}/work/glass4.npz", **G)
    np.savez_compressed(f"{SP}/work/plates3.npz", **out)
