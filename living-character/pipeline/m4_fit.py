"""Pose displacement on the animation grid: flow samples + lids + ears, bending-regularised, fold-checked."""

from common import *
from mesh import *
from m3_head import headcomp, gmask, warp, el
from marks import ears

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
L = dict(np.load(f"{SP}/work/lids.npz").items())


def lidpts(i):
    b, p = L["13"], L[str(i)]
    return np.c_[b.reshape(-1, 2), p.reshape(-1, 2)]


def eyezone(r):
    m = np.zeros((H, W), np.uint8)
    for e in L["13"]:
        cv2.fillPoly(m, [np.int32(np.r_[e[0], e[1][::-1]])], 1)
    return cv2.dilate(m, el(r)) > 0


def pose(i, D, bend=110.0):
    ba, bal = headcomp(13)
    gb = gmask(13, 6)
    gp = warp(gmask(i, 6).astype(np.float32), D, cv2.INTER_LINEAR, 0) > 0.1
    g = cv2.cvtColor(np.clip(ba, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    t = cv2.GaussianBlur(np.hypot(cv2.Sobel(g, 5, 1, 0), cv2.Sobel(g, 5, 0, 1)), (0, 0), 4)
    t = np.clip(t / 60, 0.02, 1)  # texture = how much the flow can be trusted
    c = t * (cv2.erode((bal > 0.3).astype(np.uint8), el(1)) > 0) * ~gb * ~gp * ~eyezone(7)
    c = c * np.where(((xx < 424) | (xx > 830)) & (yy > 404) & (yy < 592), 0.5, 1)
    st = 3
    py, px = np.mgrid[7 : H - 450 : st, 317:937:st]
    py, px = py.ravel(), px.ravel()
    k = c[py, px] > 0.01
    py, px = py[k], px[k]
    P = np.stack([px, py], 1).astype(np.float64)
    d = D[py, px].astype(np.float64)
    w = c[py, px].astype(np.float64) * st * st
    q = lidpts(i)
    e = ears(i)
    far = {16: slice(14, 28), 17: slice(0, 14)}.get(i)
    we = np.full(len(e), 25.0)
    if far is not None:
        we[far] = np.where(np.isin(np.arange(14), (0, 1, 2, 3, 4, 5)), 14.0, 2.0)  # far ear: only its visible rim is certain
    HP = np.r_[q[:, :2], e[:, :2]].astype(np.float64)
    HD = np.r_[q[:, 2:] - q[:, :2], e[:, 2:] - e[:, :2]].astype(np.float64)
    hw = np.r_[np.full(len(q), 60.0), we]
    return unfold(P, d, w, bend, HP, HD, hw, bal)


def unfold(P, d, w, bend, HP, HD, hw, bal, limit=0.22, rounds=14):
    """re-solve with the data relaxed around cells that fold or collapse, until none are left"""
    from scipy.spatial import cKDTree

    base = np.stack([VX, VY], -1)
    w = w.copy()
    hw = hw.copy()
    cx, cy = (GX[:-1] + GX[1:]) / 2, (GY[:-1] + GY[1:]) / 2
    vis = cv2.dilate((bal > 0.05).astype(np.uint8), el(8))[np.clip(cy.astype(int), 0, H - 1)[:, None], np.clip(cx.astype(int), 0, W - 1)[None]] > 0
    ez = eyezone(6)[np.clip(cy.astype(int), 0, H - 1)[:, None], np.clip(cx.astype(int), 0, W - 1)[None]]
    tp = cKDTree(P)
    th = cKDTree(HP)
    lid = np.arange(len(HP)) < 44
    for n in range(rounds):
        X = fit(P, d, w, bend, hard=(HP, HD, hw), robust=1.2)
        J = jac(base + X)
        lim = np.where(ez, 0.06, limit)
        bad = (J < lim) & vis
        if not bad.any():
            break
        jj, ii = np.nonzero(bad)
        C = np.stack([cx[ii], cy[jj]], 1)
        k = np.unique(np.concatenate(tp.query_ball_point(C, 16)).astype(int))
        w[k] *= 0.45
        kh = np.unique(np.concatenate(th.query_ball_point(C, 16)).astype(int))
        hw[kh] *= np.where(lid[kh], 0.85, 0.7)
    print("   rounds", n + 1, "left", int(bad.sum()), flush=True)
    return X


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    F = np.load(f"{SP}/work/skin_flow.npz")
    ids = [16, 17, 15, 14]
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(pose, ids, [F[str(i)] for i in ids])))
    np.savez_compressed(f"{SP}/work/grid_pose.npz", **{str(i): R[i] for i in ids})
    base = np.stack([VX, VY], -1)
    al = headcomp(13)[1]
    inside = al[np.clip(VY[:-1, :-1].astype(int) + 4, 0, H - 1), np.clip(VX[:-1, :-1].astype(int) + 4, 0, W - 1)] > 0.5
    for i in ids:
        J = jac(base + R[i])
        print(
            i,
            "cells",
            inside.sum(),
            "folded",
            int(((J <= 0) & inside).sum()),
            "squeezed<0.25",
            int(((J < 0.25) & inside).sum()),
            "min",
            round(float(J[inside].min()), 2),
        )
