import numpy as np, cv2, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy import ndimage as ndi


def membrane(img, hole, src):
    """Laplace fill of `hole`; only pixels in `src` act as boundary values, other neighbours are insulated"""
    ys, xs = np.nonzero(hole)
    n = len(ys)
    ix = -np.ones(hole.shape, int)
    ix[ys, xs] = np.arange(n)
    R, C, V = [], [], []
    d = np.full(n, 1e-6)
    b = np.zeros((n, 3))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        Y, X = ys + dy, xs + dx
        ok = (Y >= 0) & (Y < hole.shape[0]) & (X >= 0) & (X < hole.shape[1])
        Y, X = Y.clip(0, hole.shape[0] - 1), X.clip(0, hole.shape[1] - 1)
        inn = ok & hole[Y, X]
        bd = ok & ~hole[Y, X] & src[Y, X]
        k = np.nonzero(inn)[0]
        R.append(k)
        C.append(ix[Y[k], X[k]])
        V.append(-np.ones(len(k)))
        d += inn | bd
        b[bd] += img[Y[bd], X[bd]]
    A = sp.csc_matrix((np.r_[np.concatenate(V), d], (np.r_[np.concatenate(R), np.arange(n)], np.r_[np.concatenate(C), np.arange(n)])), shape=(n, n))
    s = spl.splu(A)
    out = img.copy()
    out[ys, xs] = np.stack([s.solve(b[:, c]) for c in range(3)], 1)
    return out


def exemplar(img, hole, src, patch=11, win=70):
    """onion-peel exemplar fill: copies real patches (hair strands) into the hole"""
    r = patch // 2
    I = img.astype(np.float32).copy()
    H = hole.copy()
    conf = (~H).astype(np.float32)
    h, w = H.shape
    valid = cv2.erode((src & ~hole).astype(np.uint8), np.ones((patch, patch)), borderValue=0) > 0
    while H.any():
        fr = H & ndi.binary_dilation(~H)
        fy, fx = np.nonzero(fr)
        c = cv2.boxFilter(conf, -1, (patch, patch))
        k = np.argmax(c[fy, fx])
        y, x = fy[k], fx[k]
        y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, h), max(x - r, 0), min(x + r + 1, w)
        T = I[y0:y1, x0:x1]
        M = ~H[y0:y1, x0:x1]
        Y0, Y1, X0, X1 = max(y - win, r), min(y + win, h - r), max(x - win, r), min(x + win, w - r)
        S = I[Y0 - r : Y1 + r + 1, X0 - r : X1 + r + 1]
        m = np.repeat(M[..., None], 3, 2).astype(np.float32)
        if T.shape[:2] != (patch, patch):
            H[y, x] = False
            I[y, x] = cv2.inpaint(np.clip(I[y0:y1, x0:x1], 0, 255).astype(np.uint8), (~M).astype(np.uint8), 3, cv2.INPAINT_TELEA)[y - y0, x - x0]
            continue
        q = cv2.matchTemplate(S, T, cv2.TM_SQDIFF, mask=m)
        v = valid[Y0 : Y1 + 1, X0 : X1 + 1][: q.shape[0], : q.shape[1]]
        yy, xx = np.mgrid[Y0 : Y0 + q.shape[0], X0 : X0 + q.shape[1]]
        q = q + ((yy - y) ** 2 + (xx - x) ** 2) * m.sum() / 3 * 0.02
        q[~v] = np.inf
        j = np.unravel_index(np.argmin(q), q.shape)
        sy, sx = Y0 + j[0], X0 + j[1]
        P = I[sy - r : sy + r + 1, sx - r : sx + r + 1]
        u = ~M
        I[y0:y1, x0:x1][u] = P[u]
        conf[y0:y1, x0:x1][u] = c[y, x]
        H[y0:y1, x0:x1] = False
    return I
