import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl


def lines(a, b, zones, coarse=10.0):
    """grid lines from a to b, finer inside zones [(lo,hi,step)]"""
    v = [a]
    while v[-1] < b - 1e-6:
        x = v[-1]
        st = coarse
        for lo, hi, s in zones:
            if lo - 1e-6 <= x < hi:
                st = min(st, s)
            elif x < lo < x + st:
                st = max(lo - x, s * 0.6)
        v.append(min(x + st, b))
    return np.array(v, np.float64)


class Grid:
    def __init__(s, gx, gy):
        s.gx, s.gy = np.asarray(gx, float), np.asarray(gy, float)
        s.nx, s.ny = len(gx), len(gy)
        s.VX, s.VY = [g.astype(np.float32) for g in np.meshgrid(s.gx, s.gy)]
        s.ops = None

    def pos(s):
        return np.stack([s.VX, s.VY], -1)


GX = lines(316, 938, [(472, 588, 5.0), (660, 776, 5.0), (588, 660, 8.0)])
GY = lines(6, 806, [(372, 448, 3.6), (520, 632, 7.0)])
NX, NY = len(GX), len(GY)
VX, VY = [g.astype(np.float32) for g in np.meshgrid(GX, GY)]


def bary(P, g=None):
    """bilinear weights of points P (n,2) on the grid -> sparse matrix n x (NX*NY)"""
    GX, GY = (g.gx, g.gy) if g else (HEAD.gx, HEAD.gy)
    NX, NY = len(GX), len(GY)
    x = np.clip(P[:, 0], GX[0], GX[-1] - 1e-3)
    y = np.clip(P[:, 1], GY[0], GY[-1] - 1e-3)
    i = np.clip(np.searchsorted(GX, x, "right") - 1, 0, NX - 2)
    j = np.clip(np.searchsorted(GY, y, "right") - 1, 0, NY - 2)
    fx = (x - GX[i]) / (GX[i + 1] - GX[i])
    fy = (y - GY[j]) / (GY[j + 1] - GY[j])
    n = len(P)
    r = np.arange(n)
    return sp.csr_matrix(
        (
            np.r_[(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy],
            (np.r_[r, r, r, r], np.r_[j * NX + i, j * NX + i + 1, (j + 1) * NX + i, (j + 1) * NX + i + 1]),
        ),
        shape=(n, NX * NY),
    )


HEAD = Grid(GX, GY)
GLASS = Grid(lines(388, 868, [], 10.0), lines(352, 512, [], 8.0))


def smooth_ops(g):
    """second derivatives (bending), area-weighted, and first derivatives"""
    GX, GY, NX, NY = g.gx, g.gy, g.nx, g.ny

    def d2(g):
        n = len(g)
        h = np.diff(g)
        R, C, V, W = [], [], [], []
        for k in range(1, n - 1):
            a, b = h[k - 1], h[k]
            R += [k - 1] * 3
            C += [k - 1, k, k + 1]
            V += [2 / (a * (a + b)), -2 / (a * b), 2 / (b * (a + b))]
            W.append((a + b) / 2)
        return sp.csr_matrix((V, (R, C)), shape=(n - 2, n)), np.array(W)

    def d1(g):
        n = len(g)
        h = np.diff(g)
        k = np.arange(n - 1)
        return sp.csr_matrix((np.r_[-1 / h, 1 / h], (np.r_[k, k], np.r_[k, k + 1])), shape=(n - 1, n)), h

    cell = lambda g: np.r_[np.diff(g)[0] / 2, (np.diff(g)[:-1] + np.diff(g)[1:]) / 2, np.diff(g)[-1] / 2]
    Ix, Iy = sp.identity(NX), sp.identity(NY)
    cx, cy = cell(GX), cell(GY)
    Dxx, wx = d2(GX)
    Dyy, wy = d2(GY)
    Dx, hx = d1(GX)
    Dy, hy = d1(GY)
    B = [(sp.kron(Iy, Dxx), np.outer(cy, wx).ravel()), (sp.kron(Dyy, Ix), np.outer(wy, cx).ravel()), (sp.kron(Dy, Dx) * np.sqrt(2), np.outer(hy, hx).ravel())]
    G = [(sp.kron(Iy, Dx), np.outer(cy, hx).ravel()), (sp.kron(Dy, Ix), np.outer(hy, cx).ravel())]
    Q = lambda ops: sum(M.T @ sp.diags(w) @ M for M, w in ops)
    return Q(B).tocsc(), Q(G).tocsc()


def fit(P, D, w, bend=60.0, memb=0.002, robust=1.5, iters=6, hard=None, g=None):
    """regularised, outlier-robust displacement at the grid vertices. P (n,2) base points, D (n,2) displacement, w weights (area units)"""
    g = g or HEAD
    if g.ops is None:
        g.ops = smooth_ops(g)
    B, G = g.ops
    A = bary(P, g)
    x = None
    rw = np.ones(len(P))
    R = bend * B + memb * G + 1e-9 * sp.identity(g.nx * g.ny)
    if hard is not None:
        Ah = bary(hard[0], g)
        Hh = Ah.T @ sp.diags(hard[2]) @ Ah
        bh = Ah.T @ (hard[1] * hard[2][:, None])
    for _ in range(iters):
        W = w * rw
        N = A.T @ sp.diags(W) @ A + R
        b = A.T @ (D * W[:, None])
        if hard is not None:
            N = N + Hh
            b = b + bh
        s = spl.splu(N.tocsc())
        x = np.stack([s.solve(b[:, 0]), s.solve(b[:, 1])], 1)
        r = np.linalg.norm(A @ x - D, axis=1)
        rw = 1 / (1 + (r / robust) ** 2)
    return x.reshape(g.ny, g.nx, 2).astype(np.float32)


def jac(V, g=None):
    """min signed area ratio per cell of deformed grid (NY,NX,2 positions)"""
    g = g or HEAD
    a = V[:-1, 1:] - V[:-1, :-1]
    b = V[1:, :-1] - V[:-1, :-1]
    c = V[1:, 1:] - V[1:, :-1]
    d = V[1:, 1:] - V[:-1, 1:]
    ar = np.outer(np.diff(g.gy), np.diff(g.gx))
    cr = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    return np.minimum.reduce([cr(a, b), cr(a, d), cr(c, b), cr(c, d)]) / ar


if __name__ == "__main__":
    print("grid", NX, NY, NX * NY)
