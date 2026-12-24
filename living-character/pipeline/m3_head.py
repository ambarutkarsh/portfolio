"""Final skin/hair correspondence: glasses ignored, ears pinned, outline snapped to outline."""

from common import *
from m2_flow import warp, tps, dis, gray, BG
from h1_head import jaw, BA
from marks import AL, AR, ears
from scipy.spatial import cKDTree

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
GF = dict(np.load(f"{SP}/work/gfront.npz").items())
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def headcomp(i):
    if i != 15:
        z = np.load(f"{SP}/work/head_{i}.npz")
        al = z["a"]
        return z["F"].astype(np.float32) * al[..., None] + BG * (1 - al[..., None]), al
    a = load(15)
    L = a.max(-1)
    line = jaw(15, a)
    blk = cv2.morphologyEx((L < 16).astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    lab, n = ndi.label(blk)
    out = np.isin(lab, [v for v in np.unique(np.r_[lab[0], lab[:600, 0], lab[:600, -1]]) if v])
    out = cv2.dilate(out.astype(np.uint8), el(6)) > 0
    onbody = cv2.dilate((BA > 0.02).astype(np.uint8), np.ones((3, 3))) > 0
    out |= onbody & (yy > line[None] + 2)
    out |= yy > 760
    out |= (yy > 592) & ((xx < 425) | (xx > 828))
    s = 1 - out.astype(np.float32)
    sd = cv2.distanceTransform(s.astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform((s < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    s = np.clip(cv2.GaussianBlur(sd, (0, 0), 2) + 0.5, 0, 1)[..., None]
    return a * s + BG * (1 - s), s[..., 0]


def gmask(i, r, shadow=0):
    """glasses (front + arms, grown by r) in pose i; shadow: also grow downwards below the rims"""
    from marks import AP

    m = GF["front13"].astype(np.float32)
    if i != 13:
        m = cv2.warpPerspective(m, GF[f"H{i}"], (W, H))
    m = (m > 0.5).astype(np.uint8)
    front = m.copy()
    for q in AP.get(i, []):  # drawings 7 and 11 need the front only
        cv2.fillPoly(m, [np.int32(q)], 1)
    m = cv2.dilate(m, el(r))
    if shadow:
        k = np.zeros((2 * shadow + 1, 3), np.uint8)
        k[: shadow + 1] = 1  # smear downwards
        cy = np.nonzero(front.any(1))[0]
        low = front.copy()
        low[: int(cy[0] + 0.62 * (cy[-1] - cy[0]))] = 0
        m |= cv2.dilate(cv2.dilate(low, k, anchor=(1, shadow)), el(r))
    return m > 0


def rough_gmask(i, r):
    """glasses for the image match below: frame front and side arms as plain hulls, generously grown"""
    m = GF["front13"].astype(np.float32)
    if i != 13:
        m = cv2.warpPerspective(m, GF[f"H{i}"], (W, H))
    m = (m > 0.5).astype(np.uint8)
    for A in (AL, AR):
        q = np.int32([A[i][0], A[i][2], A[i][3], A[i][1]])
        cv2.fillConvexPoly(m, cv2.convexHull(q), 1)
    return cv2.dilate(m, el(r)) > 0


def contour(al):
    c = max(cv2.findContours((al > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(np.float32)
    return c


def constraints(i):
    ba, bal = headcomp(13)
    pa, pal = headcomp(i)
    z = np.load(f"{SP}/work/sift.npz")[str(i)]
    ix = lambda p: (p[:, 1].astype(int).clip(0, H - 1), p[:, 0].astype(int).clip(0, W - 1))
    gb, gp = rough_gmask(13, 9), rough_gmask(i, 9)
    earb = ((xx < 424) | (xx > 830)) & (yy > 404) & (yy < 592)
    M = z[(bal[ix(z)] > 0.9) & ~gb[ix(z)] & ~earb[ix(z)] & ~gp[ix(z[:, 2:4])] & (pal[ix(z[:, 2:4])] > 0.5)][:, :4]
    E = ears(i)
    Dt = None
    for it in range(4):
        A = np.vstack([M, np.repeat(E, 3, 0) + np.random.default_rng(0).normal(0, 0.05, (len(E) * 3, 4)).astype(np.float32)])
        Dt = tps(A, 0.6)
        r = np.linalg.norm(M[:, 2:] - M[:, :2] - Dt[ix(M)], axis=1)
        if it < 3:
            M = M[r < max(3, np.percentile(r, 93))]
    return ba, bal, pa, pal, M, E, Dt, gb, gp


def snap(D, bal, pal, iters=3):
    """outline of the base head -> outline of the pose head (hair + beard; ears come from landmarks)"""
    cb = contour(bal)[::7]
    cp = contour(pal)
    t = cKDTree(cp)
    hair = (cb[:, 1] < 398) | ((cb[:, 1] > 600))
    cb = cb[hair]
    q = cb + D[cb[:, 1].astype(int), cb[:, 0].astype(int)]
    dd, j = t.query(q)
    s = cp[j] - q
    # smooth the correction along the outline
    tb = cKDTree(cb)
    d, nn = tb.query(cb, k=9)
    w = np.exp(-((d / 28) ** 2))
    s = (s[nn] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    q = q + s
    dd, j = t.query(q)
    q = np.where((dd < 9)[:, None], cp[j], q)
    return np.c_[cb, q].astype(np.float32)


def solve(i):
    ba, bal, pa, pal, M, E, D, gb, gp = constraints(i)
    Rp = lambda P, n, s=0.05: np.repeat(P, n, 0) + np.random.default_rng(1).normal(0, s, (len(P) * n, 4)).astype(np.float32)
    S = snap(D, bal, pal)
    D = tps(np.vstack([M, Rp(E, 3), Rp(S, 2)]), 0.35)
    S = snap(D, bal, pal)
    D = tps(np.vstack([M, Rp(E, 3), Rp(S, 2)]), 0.35)
    g0 = gray(ba)
    hm = (cv2.erode((bal > 0.5).astype(np.uint8), el(2)) > 0) & ~gb
    log = []
    err = lambda D: float(np.abs(warp(pa, D) - ba).mean(-1)[hm & ~(warp(gp.astype(np.float32), D, cv2.INTER_LINEAR, 0) > 0.1)].mean())
    log.append(err(D))
    band = cv2.dilate((bal > 0.05).astype(np.uint8), el(3)) > 0
    for s, fin in ((10, 1), (6, 1), (4, 0), (3, 0)):
        gpw = warp(gp.astype(np.float32), D, cv2.INTER_LINEAR, 0) > 0.1
        ok = band & ~gb & ~gpw  # trust the image only where no glasses are involved
        w = warp(pa, D)
        f = dis(g0, gray(w), finest=fin)
        fb = dis(gray(w), g0, finest=fin)
        cons = np.linalg.norm(f + cv2.remap(fb, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR), axis=2) < 2.5
        n = np.linalg.norm(f, axis=2, keepdims=True)
        f = f * np.minimum(1, 9 / np.maximum(n, 1e-3))
        c = (ok & cons).astype(np.float32)
        c *= np.where(((xx < 424) | (xx > 830)) & (yy > 404) & (yy < 592), 0.35, 1)
        ws = cv2.GaussianBlur(c, (0, 0), s)
        fs = cv2.GaussianBlur(f * c[..., None], (0, 0), s) / (ws + 0.06)[..., None]
        D = D + fs
        log.append(err(D))
    print(i, "pts", len(M), "err", np.round(log, 2), flush=True)
    return D.astype(np.float32)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ids = [16, 17, 15, 14]
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(solve, ids)))
    np.savez_compressed(f"{SP}/work/skin_flow.npz", **{str(i): R[i] for i in ids})
    rows = []
    ba, _ = headcomp(13)
    for i in ids:
        pa, _ = headcomp(i)
        w = warp(pa, R[i])
        rows.append(np.vstack([w[5:800, 320:930], np.clip(128 + (w - ba), 0, 255)[5:800, 320:930]]))
    save("flow_view.png", cv2.resize(np.hstack(rows), None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA))
