from common import *
import time


# automatic feature matches base(13) -> pose, filtered by local motion consensus
def feats(a):
    g = cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(3.0, (12, 12)).apply(g)
    s = cv2.SIFT_create(12000, 3, 0.012, 18, 1.3)
    m = np.zeros(g.shape, np.uint8)
    m[0:900, 250:1000] = 255
    return s.detectAndCompute(g, m)


def match(a, b, prior, rad=60, ratio=0.86):
    ka, da = feats(a)
    kb, db = feats(b)
    pa = np.float32([k.pt for k in ka])
    pb = np.float32([k.pt for k in kb])
    da = np.sqrt(da / (da.sum(1, keepdims=True) + 1e-6))
    db = np.sqrt(db / (db.sum(1, keepdims=True) + 1e-6))
    pred = pa + np.asarray(prior, np.float32)
    out = []
    for s in range(0, len(pa), 800):
        d = ((pred[s : s + 800, None] - pb[None]) ** 2).sum(-1)
        sim = da[s : s + 800] @ db.T
        dist = np.sqrt(np.maximum(2 - 2 * sim, 0))
        dist[d > rad * rad] = 9
        o = np.argpartition(dist, 2, axis=1)[:, :2]
        r = np.arange(len(o))
        d0 = np.minimum(dist[r, o[:, 0]], dist[r, o[:, 1]])
        d1 = np.maximum(dist[r, o[:, 0]], dist[r, o[:, 1]])
        j = np.where(dist[r, o[:, 0]] <= dist[r, o[:, 1]], o[:, 0], o[:, 1])
        ok = (d0 < ratio * d1) & (d0 < 0.75)
        for i in np.nonzero(ok)[0]:
            out.append((*pa[s + i], *pb[j[i]], d0[i]))
    M = np.float32(out)
    # local consensus: displacement must agree with the median of its neighbours
    from scipy.spatial import cKDTree

    keep = np.ones(len(M), bool)
    for it, (k, th) in enumerate(((24, 16), (16, 10), (12, 7), (10, 5))):
        P = M[keep]
        t = cKDTree(P[:, :2])
        D = P[:, 2:4] - P[:, :2]
        _, ix = t.query(P[:, :2], k=k)
        # local affine-ish prediction with robust median
        med = np.median(D[ix], axis=1)
        e = np.linalg.norm(D - med, axis=1)
        kk = np.nonzero(keep)[0]
        keep[kk[e > th]] = False
    return M[keep]


if __name__ == "__main__":
    base = load(13)
    pri = {16: (60, 0), 17: (-40, 2), 15: (1, -33), 14: (-1, 52), 7: (0, 0), 8: (-9, 10), 9: (-17, 8), 11: (-1, 0), 18: (0, 0)}
    t = time.time()
    res = {}
    for i in pri:
        m = match(base, load(i), pri[i])
        res[str(i)] = m
        d = m[:, 2:4] - m[:, :2]
        print(i, len(m), "mean", d.mean(0).round(1), "min", d.min(0).round(0), "max", d.max(0).round(0), round(time.time() - t, 1))
    np.savez(f"{SP}/work/sift.npz", **res)
