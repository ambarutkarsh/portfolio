"""One mesh for the chai arm, from the holding drawing (10) to the sipping drawing (9).
The cup follows its own landmarks (it must stay a rigid clay cup), the hand follows the image match, the sleeve its drawn seams."""

from common import *
from mesh import *

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
Z = dict(np.load(f"{SP}/work/arms.npz").items())
BG = (120, 130, 150)
CHAI = Grid(np.linspace(-240, 480, 49), np.linspace(728, 1500, 53))
CUP = np.float64(
    [
        [244.5, 780, 420.5, 605],
        [440, 777.5, 610, 612.5],
        [342.5, 753, 515.5, 590],
        [285, 757.5, 460, 589.5],
        [395, 757, 567.5, 597],
        [255, 777.5, 430.7, 598],
        [429, 776, 598, 612.5],
        [342.5, 767, 515.5, 604.5],
        [261, 781, 442.5, 602.5],
        [424, 781, 590, 615.5],
        [342.5, 794.5, 515.5, 616],
        [342.5, 799.5, 515.5, 619.5],
        [342.5, 813.7, 515.5, 633],
        [251, 798.7, 426, 620],
        [435, 798, 602.5, 631],
        [421, 841, 590, 671],
        [407.5, 910, 570, 735],
        [396, 942.5, 551, 775],
        [395, 957.5, 549, 792.5],
        [385, 967, 539, 799.5],
        [366, 973, 516, 802.5],
        [342.5, 852, 510.5, 671],
        [363.7, 850.7, 531.7, 671],
        [388, 848, 555, 672],
        [407.5, 844, 574, 672.5],
    ]
)
SLV = np.float64(
    [
        [140, 1033.5, 238, 858.6],
        [265.9, 1120, 365.5, 956.6],
        [70.6, 1149.4, 169, 960],
        [247, 1173, 341, 991],
        [166.5, 1187.5, 275.5, 992],
        [228, 1254, 302, 1098],
        [29.4, 1193.5, 122, 1022],
        [100, 1099, 200, 905],
        [185, 1141, 288, 942],
        [230.6, 1226, 320, 1055],
        [209, 1153, 322, 975],
        [180, 1247, 278, 1057],
    ]
)
comp = lambda i: Z[f"c{i}"].astype(np.float32) * Z[f"a{i}"][..., None] + np.float32(BG) * (1 - Z[f"a{i}"][..., None])
M = np.load(f"{SP}/work/sip.npz")["M"].astype(float)
sim = lambda p: p @ M[:, :2].T + M[:, 2]


def dense(X, w=W, h=H, x0=0, y0=0):
    mx, my = np.meshgrid(
        np.interp(np.arange(w) + x0, CHAI.gx, np.arange(CHAI.nx)).astype(np.float32),
        np.interp(np.arange(h) + y0, CHAI.gy, np.arange(CHAI.ny)).astype(np.float32),
    )
    return cv2.remap(X.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


if __name__ == "__main__":
    A, B = comp(10), comp(9)
    a10 = Z["a10"]
    V = CHAI.pos().reshape(-1, 2).astype(float)
    S = (sim(V) - V).reshape(CHAI.ny, CHAI.nx, 2)
    ax10 = np.array([-54.0, 120.0]) / np.hypot(54, 120)
    ax9 = np.array([-147.0, 262.0]) / np.hypot(147, 262)
    ext = []
    for p, q in (((29.4, 1193.5), (122, 1022)), ((228, 1254), (302, 1098)), ((130, 1225), (212, 1062))):
        for t in (90, 180, 270):
            ext.append(np.r_[np.array(p) + ax10 * t, np.array(q) + ax9 * t])
    HP = np.r_[CUP, SLV, ext]
    hw = np.r_[np.full(len(CUP), 40.0), np.full(len(SLV), 25.0), np.full(len(ext), 6.0)]
    # hand and cup move as one rigid piece (similarity); only the rim ellipse flattens as the cup rises to eye height
    s10 = (a10 > 0.9) & (yy < 1130)
    pts = lambda m, s: np.stack(np.nonzero(m & ((xx.astype(int) % s == 0) & (yy.astype(int) % s == 0)))[::-1], 1).astype(float)
    ph = pts(s10, 9)
    cx, cy, rx, ry = 342.5, 775.5, 98.0, 22.5
    cup = lambda p: np.exp(-np.maximum(np.hypot((p[:, 0] - cx) / 125, (p[:, 1] - cy) / 34) - 1, 0) ** 2 * 3)

    def rim(p):  # affine map of the rim ellipse taken from the landmarks
        L = CUP[:20]
        k = np.r_[0:17]
        Q = np.c_[L[k, :2], np.ones(len(k))]
        T, _, _, _ = np.linalg.lstsq(Q, L[k, 2:], rcond=None)
        return np.c_[p, np.ones(len(p))] @ T

    w = cup(ph)[:, None]
    tgt = sim(ph) * (1 - w) + rim(ph) * w
    print("rim map vs landmarks", np.linalg.norm(rim(CUP[:17, :2]) - CUP[:17, 2:], axis=1).round(1).max())
    X = (
        fit(
            ph,
            tgt - sim(ph),
            np.full(len(ph), 10.0),
            bend=60.0,
            hard=(HP[len(CUP) :, :2], HP[len(CUP) :, 2:] - sim(HP[len(CUP) :, :2]), hw[len(CUP) :] * 0.25),
            g=CHAI,
            robust=6.0,
        ).reshape(CHAI.ny, CHAI.nx, 2)
        + S
    )
    print("min cell", jac(CHAI.pos() + X, CHAI).min().round(2), jac(CHAI.pos() + X, CHAI).max().round(2))
    np.savez_compressed(f"{SP}/work/chai.npz", X=X.astype(np.float32), gx=CHAI.gx, gy=CHAI.gy)
    D = dense(X)
    px, py = xx - 175, yy + 180
    for _ in range(25):
        d = cv2.remap(D, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        px, py = xx - d[..., 0], yy - d[..., 1]
    c10 = cv2.remap(Z["c10"], px.astype(np.float32), py.astype(np.float32), cv2.INTER_CUBIC).astype(np.float32)
    al = cv2.remap(a10, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR)[..., None]
    S9 = load(9)

    bg = S9.copy()
    hid = cv2.dilate((Z["a9"] > 0.02).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    bg = np.where(hid[..., None], (150, 150, 150), bg)
    v = c10 * al + bg * (1 - al)
    c = (slice(540, 1254), slice(0, 680))
    save("sip2.png", np.hstack([S9[c], v[c]]))
