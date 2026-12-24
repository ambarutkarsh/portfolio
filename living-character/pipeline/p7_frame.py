"""Glasses with clean edges: the frame is described by smooth sub-pixel contours, and both sides of them keep the drawing's own pixels."""

from p4_finish import *
from p1_plates import inverse
from hinge import HL, HR
from scipy.ndimage import map_coordinates, gaussian_filter1d, median_filter

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
IDS = (13, 16, 17, 15, 14)
g1 = lambda v, s: gaussian_filter1d(v, s, axis=0, mode="wrap")


def even(p, step=1.0):
    q = np.r_[p, p[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    n = int(s[-1] / step)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]


fair = lambda p, s: 2 * g1(p, s) - g1(g1(p, s), s)  # smooths without shrinking


def normal(p):
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    return np.c_[t[:, 1], -t[:, 0]]


def trace(f):
    u = cv2.GaussianBlur(cv2.resize(f.astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR), (0, 0), 4) > 0.5
    cs, h = cv2.findContours(u.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c, k in zip(cs, h[0]):
        if cv2.contourArea(c) < 3000 * 16:
            continue
        p = even((c[:, 0].astype(float) + 0.5) / 4 - 0.5)
        hole = k[3] >= 0
        a = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        p = p[::-1] if a < 0 else p  # same direction for all
        out.append((hole, p))
    return sorted(out, key=lambda q: (q[0], q[1][:, 0].mean()))


def snap(C, p, hole):
    """move every contour point onto the colour edge between navy frame and whatever is next to it"""
    Q = cv2.GaussianBlur(C[..., 2] - C[..., 0], (0, 0), 0.6)
    T = np.arange(-6, 6.01, 0.25)
    info = None
    for it in range(5):
        n = normal(p) * (-1 if hole else 1)
        X = p[:, None, :] + n[:, None, :] * T[None, :, None]
        v = map_coordinates(Q, [X[..., 1], X[..., 0]], order=1, mode="nearest")
        vi = np.median(v[:, (T >= -6) & (T <= -3)], 1)
        vo = np.median(v[:, (T >= 2.5)], 1)
        m = (vi + vo) / 2
        w = np.clip((vi - vo - 14) / 30, 0, 1)
        b = v < m[:, None]
        b[:, T < -4.5] = False
        k = np.argmax(b, 1)
        ok = b.any(1) & (k > 0)
        k = np.clip(k, 1, len(T) - 1)
        r = np.arange(len(p))
        va, vb = v[r, k - 1], v[r, k]
        d = T[k - 1] + 0.25 * np.clip((va - m) / np.maximum(va - vb, 1e-3), 0, 1)
        w = w * ok
        dm = median_filter(np.where(w > 0.05, d, 0), size=9, mode="wrap")
        w = w * (np.abs(d - dm) < 1.2)
        s = 3 if it < 4 else 2.5
        ds = g1((w * d)[:, None], s)[:, 0] / np.maximum(g1(w[:, None], s)[:, 0], 0.08)
        ds = np.where(g1(w[:, None], s)[:, 0] > 0.08, ds, 0)
        info = (np.sqrt(np.average((d - ds) ** 2, weights=w + 1e-6)), (w > 0.2).mean())
        p = even(fair(p + n * ds[:, None], 2.2))
    return p, info


def splice(p, q):
    """replace the part of the closed contour p between the ends of q by q"""
    q = np.float64(q)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    from scipy.interpolate import PchipInterpolator

    n = int(t[-1])
    u = np.linspace(0, t[-1], n + 1)
    q = np.c_[PchipInterpolator(t, q[:, 0])(u), PchipInterpolator(t, q[:, 1])(u)]
    i, j = [int(np.argmin(np.linalg.norm(p - e, axis=1))) for e in (q[0], q[-1])]
    N = len(p)
    a = p[np.arange(i, i + (j - i) % N + 1) % N]
    b = p[np.arange(j, j + (i - j) % N + 1) % N]  # two ways round: drop the one next to the hinge
    near = lambda c: np.linalg.norm(c[:, None] - q[None], axis=2).min(1).mean()
    r = np.r_[q, b[1:-1]] if near(a) < near(b) else np.r_[q[::-1], a[1:-1]]
    r = even(r)
    m = np.linalg.norm(r[:, None] - np.stack([q[0], q[-1]])[None], axis=2).min(1) < 7
    return np.where(m[:, None], g1(r, 2.0), g1(r, 0.7))


def orient(p):
    return p[::-1] if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0 else p


def fillp(ps):
    u = np.zeros((H * 8, W * 8), np.uint8)
    y0, y1, x0, x1 = [int(v) for v in (ps[0][1][:, 1].min() - 8, ps[0][1][:, 1].max() + 8, ps[0][1][:, 0].min() - 8, ps[0][1][:, 0].max() + 8)]
    u = np.zeros(((y1 - y0) * 8, (x1 - x0) * 8), np.uint8)
    for hole, p in ps:
        cv2.fillPoly(u, [np.round(((p - [x0, y0] + 0.5) * 8 - 0.5) * 16).astype(np.int32)], 0 if hole else 255, cv2.LINE_8, 4)
    o = np.zeros((H, W), np.float32)
    o[y0:y1, x0:x1] = cv2.resize(u, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return o


def frame(i, base=None, OUT=1.3, IN=2.6):
    P = dict(np.load(f"{SP}/work/plates4.npz").items())
    G = dict(np.load(f"{SP}/work/glass5.npz").items())
    C = load(i).astype(np.float32)
    old = P[f"c{i}"].astype(np.float32)
    al = P[f"a{i}"]
    cs = []
    rep = []
    for hole, p in trace(front(i)):
        q, inf = snap(C, p, hole)
        q = q if hole else orient(splice(orient(splice(q, HL[i])), HR[i]))
        n = normal(q) * (-1 if hole else 1)
        cs.append((hole, q + n * (IN if hole else OUT)))
        rep.append([round(float(v), 2) for v in inf])
    a = fillp(cs)
    side = np.maximum(G[f"la{i}"], G[f"ra{i}"])
    # beside the head there is white paper behind the frame: separate it from the frame's own colour
    bg = (cv2.erode(al, el(1)) < 0.97) & (fillp([c for c in cs if not c[0]]) < 1) | ((al < 0.97) & (a < 1) & False)
    core = nearest_fill(C, fillp([(h, p - normal(p) * (-1 if h else 1) * (IN + 2.2 if h else OUT + 2.2)) for h, p in cs]) > 0.999)
    W_ = 254.0
    rim = cv2.dilate((fillp([c for c in cs if not c[0]]) < 0.999).astype(np.uint8), el(3)) > 0
    bg = rim & (cv2.erode(al, el(2)) < 0.97)  # only along the outside of the frame
    un = 1 - np.clip(((C - core) * (W_ - core)).sum(-1) / np.maximum(((W_ - core) ** 2).sum(-1), 1), 0, 1)
    a2 = np.where(bg, np.minimum(a, np.where(un > 0.93, 1, un)), a)
    col = np.where((bg & (a2 < 0.999))[..., None], core, C)
    # what lies under the frame
    hid = cv2.dilate((a > 0).astype(np.uint8), el(2)) > 0
    soft = np.clip(1 - cv2.distanceTransform((a <= 0).astype(np.uint8), cv2.DIST_L2, 5) / 2.6, 0, 1)[..., None]
    keep = (cv2.dilate((side > 0.02).astype(np.uint8), el(2)) > 0) | (al < 0.98)
    if i == 16:
        keep |= (xx > 836) & (xx < 866) & (yy > 374) & (yy < 412)  # far temple seen through the lens has its own sprite
    LU = np.float32([0.299, 0.587, 0.114])
    skin = lambda q: (q[..., 0] - q[..., 2] > 60) & (q @ LU > 112)
    ring = hid & ~keep
    src = (~hid) & ~keep
    y0, y1, x0, x1 = 270, 560, 330, 930
    s = (slice(y0, y1), slice(x0, x1))
    S = np.where((~hid & ~keep)[..., None], C, old)
    donor = old.copy()
    if i == 15:  # looking up, the frame covers the lower brows: continue them with the finished resting plate
        iv = inverse(dict(np.load(f"{SP}/work/grid_pose.npz").items())["15"])
        donor = cv2.remap(base.astype(np.float32), xx + iv[..., 0], yy + iv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        hz = (xx < 432) | (xx > 822)
        donor = np.where(hz[..., None], old, donor)
    diff = np.where(src[..., None], C - donor, 0)
    close = np.abs(cv2.GaussianBlur(diff, (0, 0), 1) @ LU) < 60
    A = donor[s] + membrane(diff[s], ring[s], (src & close)[s])
    bs = cv2.erode((skin(cv2.GaussianBlur(C, (0, 0), 1)) | ~src).astype(np.uint8), el(1)) > 0
    B = membrane(np.where(src[..., None], C, 0)[s], ring[s], (src & bs)[s])
    sk = (xx > {13: 431, 16: 500, 17: 412, 15: 9999, 14: 430}[i]) & (
        xx < {13: 818, 16: 838, 17: 796, 15: 0, 14: 822}[i]
    )  # between the sideburns there is only skin below the frame
    t = cv2.GaussianBlur(sk.astype(np.float32), (0, 0), 2.5)[s][..., None]
    S[s] = np.where(ring[s][..., None], (A * (1 - t) + B * t) * soft[s] + C[s] * (1 - soft[s]), S[s])
    v = S * al[..., None] + 254 * (1 - al[..., None])
    for k in "lr":
        v = over(G[f"{k}p{i}"], G[f"{k}a{i}"], v)
    v = over(col * a2[..., None], a2, v)
    near = cv2.dilate((a > 0).astype(np.uint8), el(12)) > 0
    e = np.abs(v - C).max(-1)[near & (al > 0.98)]
    return S.clip(0, 255), col * a2[..., None], a2, v, rep, (e.mean().round(2), (e > 25).mean().round(4))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as ex:
        R = dict(zip((13, 16, 17, 14), ex.map(frame, (13, 16, 17, 14))))
    R[15] = frame(15, R[13][0])
    P = dict(np.load(f"{SP}/work/plates4.npz").items())
    G = dict(np.load(f"{SP}/work/glass5.npz").items())
    for i in IDS:
        P[f"c{i}"] = np.round(R[i][0]).astype(np.uint8)
        G[f"fp{i}"], G[f"fa{i}"] = R[i][1].astype(np.float32), R[i][2].astype(np.float32)
        print(i, "contour fit rms/coverage (outer, lens L, lens R)", R[i][4], "near frame error, share >25", R[i][5])
    np.savez_compressed(f"{SP}/work/plates5.npz", **P)
    np.savez_compressed(f"{SP}/work/glass6.npz", **G)
    v = []
    for i, (x, y) in {13: (390, 340), 16: (430, 340), 17: (380, 340), 15: (390, 290), 14: (390, 410)}.items():
        c = (slice(y, y + 165), slice(x, x + 480))
        g = over(R[i][1], R[i][2], np.float32([70, 160, 110]))
        v.append(np.hstack([g[c], R[i][0][c]]))
    save("frame.png", cv2.resize(np.vstack(v), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC))
