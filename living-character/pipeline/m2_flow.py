"""Dense, smooth base(13)->pose displacement fields: feature matches -> TPS -> optical-flow refinement."""

from common import *
from scipy.interpolate import RBFInterpolator
from h1_head import jaw

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
BG = np.float32([254, 254, 254])


def comp(i):
    if i == 15:
        a = load(15)
        L = a.max(-1)
        line = jaw(15, a)
        blk = (L < 16).astype(np.uint8)
        blk = cv2.morphologyEx(blk, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
        lab, n = ndi.label(blk)
        out = np.isin(lab, [v for v in np.unique(np.r_[lab[0], lab[:600, 0], lab[:600, -1]]) if v])
        out = cv2.dilate(out.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        # shirt and neck
        out |= (yy > line[None] + 2) & ((yy > 640) | (xx < 440) | (xx > 820))
        s = cv2.GaussianBlur((~out).astype(np.float32), (0, 0), 0.8)[..., None]
        return a * s + BG * (1 - s), (~out)
    z = np.load(f"{SP}/work/head_{i}.npz")
    return z["F"].astype(np.float32) * z["a"][..., None] + BG * (1 - z["a"][..., None]), z["a"] > 0.5


def gray(a):
    g = cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[..., 0]
    return g


def warp(img, D, interp=cv2.INTER_CUBIC, border=254):
    return cv2.remap(img, xx + D[..., 0], yy + D[..., 1], interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(border,) * 3 if img.ndim == 3 else border)


def tps(M, smooth, step=6, neigh=90):
    gy, gx = np.mgrid[0 : H + step : step, 0 : W + step : step].astype(np.float32)
    q = np.stack([gx.ravel(), gy.ravel()], 1)
    d = RBFInterpolator(M[:, :2] / 100, M[:, 2:4] - M[:, :2], kernel="thin_plate_spline", smoothing=smooth, neighbors=min(neigh, len(M)), degree=1)(q / 100)
    d = d.reshape(*gx.shape, 2).astype(np.float32)
    big = cv2.resize(d, (gx.shape[1] * step, gx.shape[0] * step), interpolation=cv2.INTER_LINEAR)
    sh = (step - 1) / 2  # cv2.resize is pixel-centre aligned
    m = np.float32([[1, 0, -sh], [0, 1, -sh]])
    big = cv2.warpAffine(big, m, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return big


def dis(a, b, finest=0, alpha=30.0, gamma=10.0, delta=5.0, patch=12):
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f.setFinestScale(finest)
    f.setPatchSize(patch)
    f.setPatchStride(4)
    f.setGradientDescentIterations(40)
    f.setVariationalRefinementIterations(12)
    f.setVariationalRefinementAlpha(alpha)
    f.setVariationalRefinementGamma(gamma)
    f.setVariationalRefinementDelta(delta)
    f.setUseSpatialPropagation(True)
    f.setUseMeanNormalization(True)
    return f.calc(a, b, None)


def solve(i, extra=None, verbose=True):
    z = np.load(f"{SP}/work/sift.npz")[str(i)]
    ba, bm = comp(13)
    pa, pmk = comp(i)
    M = z[bm[z[:, 1].astype(int).clip(0, H - 1), z[:, 0].astype(int).clip(0, W - 1)]]
    if extra is not None:
        M = np.vstack([M, np.c_[extra, np.zeros(len(extra))].astype(np.float32)])
    # robust fit
    for it in range(3):
        D = tps(M, 0.4)
        r = np.linalg.norm(M[:, 2:4] - M[:, :2] - D[M[:, 1].astype(int), M[:, 0].astype(int)], axis=1)
        k = r < max(3.0, np.percentile(r, 92))
        if it < 2:
            M = M[k]
    g0 = gray(ba)
    er = []
    hm = cv2.erode(bm.astype(np.uint8), np.ones((3, 3))) > 0
    err = lambda D: np.abs(warp(pa, D) - ba).mean(-1)[hm].mean()
    er.append(err(D))
    for s, fin in ((9, 1), (5, 1), (3, 0)):
        w = gray(warp(pa, D))
        f = dis(g0, w, finest=fin)
        m = cv2.dilate(bm.astype(np.uint8), np.ones((9, 9))) > 0
        f[~m] = 0
        n = np.linalg.norm(f, axis=2, keepdims=True)
        f *= np.minimum(1, 14 / np.maximum(n, 1e-3))
        wt = cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)[..., None]
        f = cv2.GaussianBlur(cv2.medianBlur(f.astype(np.float32), 5), (0, 0), s) / np.maximum(wt, 0.05)
        D = D + f * np.minimum(wt * 1.5, 1)
        er.append(err(D))
    if verbose:
        print(i, "matches", len(M), "mean |diff| after each step", np.round(er, 2), flush=True)
    return D, ba, pa, bm, pmk


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    cv2.setNumThreads(1)
    ids = [16, 17, 15, 14, 7, 8]
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(solve, ids)))
    np.savez_compressed(f"{SP}/work/flow.npz", **{str(i): R[i][0].astype(np.float32) for i in ids})
    rows = []
    for i in (16, 17, 15, 14):
        D, ba, pa, bm, pmk = R[i]
        w = warp(pa, D)
        rows.append(np.vstack([w[5:800, 320:930], np.clip(128 + (w - ba), 0, 255)[5:800, 320:930]]))
    save("flow_view.png", cv2.resize(np.hstack(rows), None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA))
