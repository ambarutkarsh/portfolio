"""Expressions of the upper face as displacement of the resting head: surprised (drawing 7) and thinking (drawing 11)."""

from common import *
from mesh import *
from m3_head import gmask, warp
from m2_flow import dis, gray
from p1_plates import dense

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
L = dict(np.load(f"{SP}/work/lids.npz").items())
S = dict(np.load(f"{SP}/work/sift.npz").items())
# brows: left (outer tip, top outer, top mid, top inner, inner end, bottom mid, bottom inner), right (inner end, top inner, top mid, top outer, outer tip, bottom mid)
BR = {
    13: [
        (457.8, 362),
        (480, 337),
        (505, 333.3),
        (541, 337),
        (580, 357.8),
        (505, 359),
        (549.4, 360.5),
        (663.3, 362),
        (680, 344),
        (719, 337.8),
        (757.8, 344),
        (787, 364.7),
        (719, 363.3),
    ],
    7: [
        (457.2, 346.4),
        (480, 290.8),
        (505, 281.7),
        (541, 281.7),
        (581.4, 317.2),
        (505, 307.5),
        (549.4, 311.7),
        (663.3, 324.2),
        (680, 296.4),
        (719, 286.7),
        (757.8, 296.4),
        (790.6, 353.3),
        (719, 311.7),
    ],
    11: [
        (459.2, 353),
        (480, 317),
        (505, 312.2),
        (541, 314.2),
        (581.4, 348.9),
        (505, 336.4),
        (549.4, 348.9),
        (662, 361.4),
        (680, 342),
        (719, 335.6),
        (757.8, 341),
        (787, 367),
        (719, 361),
    ],
}


def solve(i):
    a, b = load(13), load(i)
    s = S[str(i)]
    gb = gmask(13, 5)
    gi = gmask(i, 5)
    lp = np.c_[L["13"].reshape(-1, 2), L[str(i)].reshape(-1, 2)]
    near = np.zeros((H, W), bool)
    near[300:372, 440:815] = 1  # brows and lower forehead
    k = near[s[:, 1].astype(int), s[:, 0].astype(int)] & (np.linalg.norm(s[:, 2:4] - s[:, :2], axis=1) < 45)
    m = s[k]
    anch = np.float32(
        [(x, y) for x in range(330, 930, 30) for y in (30, 90, 150, 190)]
        + [(x, y) for x in range(330, 930, 30) for y in (500, 540)]
        + [(x, y) for y in range(200, 500, 30) for x in (385, 405, 845, 865)]
        + [(x, y) for x in (595, 625, 655) for y in (420, 450, 480)]
    )
    b0, b1 = np.float32(BR[13]), np.float32(BR[i])
    HP = np.r_[lp[:, :2], anch, b0].astype(float)
    HD = np.r_[lp[:, 2:] - lp[:, :2], anch * 0, b1 - b0].astype(float)
    hw = np.r_[np.full(len(lp), 60.0), np.full(len(anch), 20.0), np.full(len(b0), 40.0)]
    P = m[:, :2].astype(float)
    d = (m[:, 2:4] - m[:, :2]).astype(float)
    X = (
        fit(HP, HD, np.full(len(HP), 0.1), bend=12.0, hard=(HP, HD, hw))
        if i == 7
        else fit(P, d, np.full(len(P), 12.0), bend=60.0, hard=(HP, HD, hw), robust=3.0)
    )
    ok = near & ~gb & (yy < 368)
    g0 = gray(a)
    for q in (9, 6):
        Dn = dense(X)
        vis = ok & ~(warp(gi.astype(np.float32), Dn, cv2.INTER_LINEAR, 0) > 0.1)
        f = dis(g0, gray(warp(b, Dn)), finest=1)
        n = np.linalg.norm(f, axis=2, keepdims=True)
        f *= np.minimum(1, 8 / np.maximum(n, 1e-3))
        w = vis.astype(np.float32)
        T = Dn + cv2.GaussianBlur(f * w[..., None], (0, 0), q) / (cv2.GaussianBlur(w, (0, 0), q) + 0.05)[..., None]
        py, px = np.nonzero(vis & (xx.astype(int) % 5 == 0) & (yy.astype(int) % 5 == 0))
        X = fit(np.stack([px, py], 1).astype(float), T[py, px].astype(float), np.full(len(px), 3.0), bend=90.0, hard=(HP, HD, hw))
    # eyelids must not fold
    J = jac(HEAD.pos() + X)
    e0 = np.abs(a - b).mean(-1)[vis].mean()
    e1 = np.abs(warp(b, dense(X)) - a).mean(-1)[vis].mean()
    br = [np.round(dense(X)[y, x], 1).tolist() for x, y in ((520, 345), (725, 345), (560, 330), (690, 330))]
    return X.astype(np.float32), J.min(), e0, e1, br, len(m)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(2) as ex:
        R = dict(zip((7, 11), ex.map(solve, (7, 11))))
    for i in R:
        print(
            i,
            "matches",
            R[i][5],
            "min cell",
            round(float(R[i][1]), 2),
            "brow diff",
            R[i][2].round(1),
            "->",
            R[i][3].round(1),
            "brow motion L/R/inner L/inner R",
            R[i][4],
        )
    np.savez_compressed(f"{SP}/work/expr.npz", **{str(i): R[i][0] for i in R})
