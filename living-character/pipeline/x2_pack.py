"""Pack every layer into one 2048 x 2048 texture (two files: the face first, hands and mouths later) and write the compact rig data."""

from common import *
from scipy import ndimage as ndi
from mesh import *
from m3_head import el
from e3_eyeball import holes, rims, Ld, poly
from marks import QL, QR
import json, sys
from PIL import Image

S = 0.72
AW = 2048
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{SP}/work"
os.makedirs(OUT, exist_ok=True)
N = lambda f: dict(np.load(f"{SP}/work/{f}.npz").items())
P, G, Bd, Eb, Cl, Mm, Mo, Ex, Ar, Ch, Tm = [
    N(f) for f in ("plates5", "glass6", "body_layer", "eyeball", "closed", "mouthmask", "mouth", "expr", "arms", "chin", "temple")
]
POSES = [13, 16, 17, 15, 14]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def rs(q, w, h):
    return np.stack([np.asarray(Image.fromarray(q[..., k].astype(np.float32), mode="F").resize((w, h), Image.LANCZOS)) for k in range(q.shape[2])], -1)


def crop(rgb, a, box, s=S):
    """straight-alpha crop at scale s, colours bled outwards first so filtering never picks up a fringe"""
    x0, y0, x1, y1 = box
    c = rgb[y0:y1, x0:x1].astype(np.float32)
    al = a[y0:y1, x0:x1].astype(np.float32)
    g = al > 0.5
    c = np.where(g[..., None], c, nearest_fill(c, g)) if g.any() else c
    w, h = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
    q = np.dstack([c, al * 255]) if s == 1 else rs(np.dstack([c, al * 255]), w, h)
    return np.clip(q, 0, 255)


def bbox(a, m=5, lim=None):
    h, w = a.shape
    ys, xs = np.nonzero(a > 0.02)
    return [max(int(xs.min()) - m, 0), max(int(ys.min()) - m, 0), min(int(xs.max()) + m + 1, w), min(int(ys.max()) + m + 1, h)]


def unpm(pm, a):
    return np.where(a[..., None] > 0.003, pm / np.maximum(a, 0.003)[..., None], 0)


def tidy(i):
    """The side arms of the glasses were lifted off the face; a hair-thin outline and a few pale pixels of them stayed behind and would show where drawings are blended."""
    c = P[f"c{i}"].astype(np.float32)
    arm = np.zeros((H, W), np.uint8)
    for q in (QL, QR):
        cv2.fillPoly(arm, [np.int32(q[i])], 1)
    near = cv2.dilate(((arm > 0) | (G[f"la{i}"] > 0.05) | (G[f"ra{i}"] > 0.05)).astype(np.uint8), el(8)) > 0
    med = cv2.medianBlur(P[f"c{i}"].astype(np.uint8), 9).astype(np.float32)
    Y = np.float32([0.299, 0.587, 0.114])
    lum, lm = c @ Y, med @ Y
    skin = (med[..., 0] - med[..., 2] > 45) & (lm > 110)
    pale = (c.max(-1) - c.min(-1) < 0.24 * c.max(-1)) & (lum > 62) if i == 14 else (c[..., 2] > c[..., 0] - 12) & (lum > 80)
    pale = near & (cv2.dilate(pale.astype(np.uint8), el(2 if i == 14 else 1)) > 0) & ~(c[..., 0] - c[..., 2] > 70)
    c = np.where(pale[..., None], cv2.GaussianBlur(nearest_fill(c, ~pale & (P[f"a{i}"] > 0.5)), (0, 0), 1.0), c)
    line = near & ~pale & np.where(skin, np.abs(c - med).max(-1) > 7, (c @ Y) - lm > 20)
    w = cv2.GaussianBlur(cv2.dilate(line.astype(np.uint8), el(1)).astype(np.float32), (0, 0), 0.8)[..., None] * near[..., None]
    return c * (1 - w) + med * w, int(pale.sum()), int(line.sum())


for i in POSES[1:]:
    q, *n = tidy(i)
    P[f"c{i}"] = np.clip(q, 0, 255).astype(np.uint8)
    print("tidied", i, n)
face, extra = {}, {}
# the drawing cuts his sleeves off at its left and right border: feather that cut, a hard one would hop from pixel to pixel when he sways
b = bbox(Bd["a"], 0)
b = [0, b[1], W, H]
face["body"] = (crop(unpm(Bd["pm"], Bd["a"]), Bd["a"] * np.clip((np.minimum(xx, W - 1 - xx) - 1.4) / 4.2, 0, 1), b), b)
for n, i in zip("CRLUD", POSES):
    rgb, a = holes(i, P[f"c{i}"].astype(np.float32), P[f"a{i}"])
    a = a.copy()
    b = bbox(a)
    full = P[f"c{i}"].astype(np.float32)
    x0, y0, x1, y1 = b
    w, h = int(round((x1 - x0) * S)), int(round((y1 - y0) * S))
    face["h" + n] = (
        np.clip(
            rs(np.dstack([np.where((P[f"a{i}"] > 0.5)[..., None], rgb, nearest_fill(full, P[f"a{i}"] > 0.5))[y0:y1, x0:x1], a[y0:y1, x0:x1] * 255]), w, h),
            0,
            255,
        ),
        b,
    )
    f = G[f"fa{i}"]
    b = bbox(np.where(f > 0.05, f, 0))
    face["g" + n] = (crop(unpm(G[f"fp{i}"], f), f, b, 0.9), b)
    for s, Q in (("l", QL), ("r", QR)):
        f = G[f"{s}a{i}"]
        if f.max() < 0.5:
            continue
        q = np.float32(Q[i])
        b = [int(q[:, 0].min()) - 4, int(q[:, 1].min()) - 4, int(q[:, 0].max()) + 5, int(q[:, 1].max()) + 5]
        face[s + n] = (crop(unpm(G[f"{s}p{i}"], f), f, b, 0.9), b)
# closed eyes: above the lash line the drawn lid, below it only the lashes themselves
lum = Cl["c"].astype(np.float32) @ np.float32([0.299, 0.587, 0.114])
ca = Cl["a"].astype(np.float32)
arc = np.zeros(W)
for x in np.nonzero((ca > 0.8).any(0))[0]:
    r = np.nonzero(ca[:, x] > 0.8)[0]
    arc[x] = r[np.argmin(cv2.GaussianBlur(lum[r, x][:, None], (1, 5), 0)[:, 0])]
for p, q in ((470, 592), (660, 775)):
    k = np.arange(p, q)
    k = k[arc[k] > 0]
    arc[k] = ndi.gaussian_filter1d(ndi.median_filter(arc[k], 9), 3)
low = np.clip(yy - arc[None] - 1.5, 0, 1) * (arc[None] > 0)
sk = np.zeros(W, np.float32)
for x in np.nonzero(arc)[0]:
    y = int(arc[x])
    sk[x] = np.median(lum[y + 10 : y + 16, x])
sk = np.where(arc > 0, ndi.gaussian_filter1d(np.where(arc > 0, sk, sk[arc > 0].mean()), 6), 1)
dark = np.clip((sk[None] - 6 - lum) / np.maximum(sk[None] - 46, 20), 0, 1)
Cl["a"] = ca * (1 - low) + ca * low * dark
Cl["c"] = np.where((low > 0.5)[..., None], np.float32([38, 18, 10]), Cl["c"])
print("lash line", arc[[500, 530, 560, 690, 720, 750]].round(1))
for e in (0, 1):
    m = Cl["a"] * ((xx < 625) if e == 0 else (xx >= 625))
    b = bbox(m, 2)
    face[f"cl{e}"] = (crop(Cl["c"].astype(np.float32), m, b, 0.9), b)
b = bbox(Tm["a"], 3)
face["tR"] = (crop(Tm["c"].astype(np.float32), Tm["a"], b, 1), b)
for e in (0, 1):
    q = Eb[f"S{e}"]
    face[f"sc{e}"] = (np.clip(rs(np.dstack([q, np.full(q.shape[:2], 255.0)]), round(125 * S), round(89 * S)), 0, 255), [-62, -44, 63, 45])
    I, A = Eb[f"I{e}"], Eb[f"A{e}"]
    fx, fy = [float(v) for v in Eb[f"f{e}"]]
    face[f"ir{e}"] = (np.dstack([I, A * 255]).astype(np.float32), [-24 - fx, -24 - fy, 25 - fx, 25 - fy])


def mult(m, box, s=0.25):
    """multiply map: opaque, white where it does nothing, white frame so its border can never show"""
    h, w = m.shape[:2]
    q = rs(m, round(w * s), round(h * s))
    q[[0, -1]] = 1
    q[:, [0, -1]] = 1
    return (np.dstack([np.clip(q, 0, 1) * 255, np.full(q.shape[:2], 255.0)]).astype(np.float32), box)


face["chin"] = mult(Ch["m"], [int(v) for v in Ch["box"]])
# ---- mouths and brows: pictures with a feathered mask
MOUTHS = {"18": "e", "6": "a", "5": "l", "4": "t", "3": "s", "2": "r", "1": "w", "19": "u", "7": "o"}
for i, n in MOUTHS.items():
    b = bbox(Mm[i], 2)
    q = load(int(i))
    x0, y0, x1, y1 = b
    extra["m_" + n] = (np.clip(rs(np.dstack([q[y0:y1, x0:x1], Mm[i][y0:y1, x0:x1] * 255]), round((x1 - x0) * S), round((y1 - y0) * S)), 0, 255), b)
sm = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
from p4_finish import front
from fill import membrane

f13 = front(13) > 0
top = np.where(f13.any(0), f13.argmax(0), 0)
run = np.array([np.argmin(f13[t : t + 14, x]) if t and not f13[t : t + 14, x].all() else 14 for x, t in enumerate(top)])
ymid = np.interp(np.arange(W), np.nonzero(top)[0], (top + run / 2)[top > 0])
for i, n in ((7, "wow"), (11, "hmm")):  # brows, lids and lashes as drawn, with real openings for the eyeballs
    q = load(i).astype(np.float32)
    F = front(i)
    hole = cv2.dilate(F, el(5)) > 0
    lum = q @ np.float32([0.299, 0.587, 0.114])
    skin = (q[..., 0] - q[..., 2] > 60) & (lum > 118)
    src = ~hole & (cv2.erode(skin.astype(np.uint8), el(1)) > 0)
    y0, y1, x0, x1 = 300, 540, 400, 860
    s_ = (slice(y0, y1), slice(x0, x1))
    q[s_] = membrane(np.where(src[..., None], q, 0)[s_], hole[s_], src[s_]) * hole[s_][..., None] + q[s_] * ~hole[s_][..., None]
    u = cv2.GaussianBlur(cv2.dilate(F, el(3)).astype(np.float32), (0, 0), 1.0)[..., None]
    raw = load(i).astype(np.float32)
    q = np.where(hole[..., None], q * np.clip(u * 2, 0, 1) + raw * (1 - np.clip(u * 2, 0, 1)), q)
    lens = ndi.binary_fill_holes(F > 0) & (F == 0)
    d = cv2.distanceTransform(lens.astype(np.uint8), cv2.DIST_L2, 5)
    low = sm((474 - yy) / 22)  # below the bar: only what is seen through the lenses, fading out under the rims
    m = (
        sm((xx - 436) / 26)
        * sm((816 - xx) / 26)
        * sm((yy - 236) / 26)
        * np.maximum(
            sm((ymid[None] + 5 - yy) / 9),
            np.where(
                cv2.dilate(lens.astype(np.uint8), el(6)) > 0, sm((cv2.distanceTransform(cv2.dilate(lens.astype(np.uint8), el(6)), cv2.DIST_L2, 5) - 1) / 5), 0
            )
            * low,
        )
    )
    bar = (yy < ymid[None] + 30) & (xx > 440) & (xx < 812) & ~((xx > 585) & (xx < 665) & (yy > ymid[None] + 5))
    m = np.where(bar & hole & (yy > ymid[None] - 6), np.maximum(m, sm((xx - 436) / 26) * sm((816 - xx) / 26)), m)
    m = np.where(cv2.dilate(F, el(1)) > 0, cv2.GaussianBlur(m, (0, 0), 2), m)
    # eye openings: everything inside the lid curves plus the white of the eye right up to the lashes
    q = rims(i, q)
    lum = q @ np.float32([0.299, 0.587, 0.114])
    op = np.zeros((H, W), np.float32)
    sh = np.zeros((H, W), np.float32)
    ratio = q[..., 2] / np.maximum(q[..., 0], 1)
    white = np.clip((ratio - 0.45) / 0.22, 0, 1) * (lum > 85)
    for e in (0, 1):
        p = poly(i, e, 0.6)
        near = cv2.dilate((p > 0.5).astype(np.uint8), el(4)) > 0
        h_ = np.maximum(p, np.where(near, white, 0))
        h_ = np.maximum(h_, cv2.morphologyEx(h_, cv2.MORPH_CLOSE, el(1)))
        op = np.maximum(op, h_)
        ed = np.where((h_ > 0.5).any(0), (h_ > 0.5).argmax(0), 0)
        ed = np.interp(np.arange(W), np.nonzero(ed)[0], ed[ed > 0])
        ed = ndi.gaussian_filter1d(ed, 2.0)
        sh = np.where(h_ > 0, np.interp(yy - ed[None], [-1, 0, 1.5, 3.5, 5.5, 7.5], [0.6, 0.5, 0.3, 0.15, 0.05, 0]), sh)
    SHC = np.float32([110, 48, 28])
    an = 1 - op * (1 - sh)
    c = (q * (1 - op)[..., None] + SHC * (op * sh)[..., None]) / np.maximum(an, 1e-3)[..., None]
    b = bbox(m, 2)
    x0, y0, x1, y1 = b
    w_, h_ = round((x1 - x0) * S), round((y1 - y0) * S)
    extra["b_" + n] = (np.clip(rs(np.dstack([c[y0:y1, x0:x1], (m * an)[y0:y1, x0:x1] * 255]), w_, h_), 0, 255), b)
    extra["q_" + n] = (
        np.clip(
            rs(
                np.dstack([m[y0:y1, x0:x1] * 0, m[y0:y1, x0:x1] * 0, m[y0:y1, x0:x1] * 0, m[y0:y1, x0:x1] * 255]),
                round((x1 - x0) * 0.36),
                round((y1 - y0) * 0.36),
            ),
            0,
            255,
        ),
        b,
    )
# ---- arms, continued a little beyond the drawing's edge so they can move
B0 = over(Bd["pm"], Bd["a"], 254.0)
ARMS = {13: ("wave", 0.27), 9: ("chai", -0.37), 8: ("phone", -0.41), 11: ("think", -0.39)}
for i, (n, sl) in ARMS.items():
    PB, PR = 80, 100
    c = np.pad(Ar[f"c{i}"].astype(np.float32), ((0, PB), (0, PR), (0, 0)), mode="edge")
    a = np.pad(Ar[f"a{i}"], ((0, PB), (0, PR)))
    if i == 13:  # his raised arm leaves the drawing on the right: continue its outline
        Y, X_ = np.mgrid[0 : H + PB, 0 : W + PR].astype(np.float32)
        edge = 1254 + 0.43 * (Y - 1122)
        r = (X_ >= 1252) & (Y < H)
        a = np.where(r, np.clip(edge - X_ + 0.5, 0, 1) * (Y > 1118), a)
    for y in range(H - 2, H + PB):
        d = sl * (y - (H - 3))
        x = np.arange(W + PR) - d
        x = np.clip(x, 0, W + PR - 1)
        x0 = np.floor(x).astype(int)
        x1 = np.minimum(x0 + 1, W + PR - 1)
        t = (x - x0)[:, None]
        a[y] = a[H - 3][x0] * (1 - t[:, 0]) + a[H - 3][x1] * t[:, 0]
        c[y] = c[H - 3][x0] * (1 - t) + c[H - 3][x1] * t
    b = bbox(a, 3)
    extra["a_" + n] = (crop(c, a, b), b)
    # shadow on the shirt, per colour channel
    C = load(i)
    s0 = Ar[f"s{i}"]
    near = cv2.dilate((np.pad(Ar[f"a{i}"], 90, mode="edge") > 0.02).astype(np.uint8), el(3))[90:-90, 90:-90] > 0
    ok = (s0 > 0.012) & ~near & (Bd["a"] > 0.99)
    w = ok.astype(np.float32)
    r = np.clip(cv2.GaussianBlur(C, (0, 0), 1.5) / np.maximum(cv2.GaussianBlur(B0, (0, 0), 1.5), 6), 0.05, 1)
    w3 = cv2.GaussianBlur(w, (0, 0), 8)
    R = cv2.GaussianBlur(r * w[..., None], (0, 0), 8) / np.maximum(w3, 1e-3)[..., None]
    R = nearest_fill(R, w3 > 0.15)
    lum = np.maximum(1 - R @ np.float32([0.299, 0.587, 0.114]), 0.02)
    k = np.clip(s0 / lum, 0, 1)[..., None]
    R = 1 - (1 - R) * k
    R = cv2.GaussianBlur(R, (0, 0), 4)
    ys, xs = np.nonzero(1 - R.min(-1) > 0.02)
    b = [max(int(xs.min()) - 8, 0), max(int(ys.min()) - 8, 0), min(int(xs.max()) + 9, W), H]
    extra["s_" + n] = mult(R[b[1] : b[3], b[0] : b[2]], b)
# ---- the cup seen from slightly above (holding drawing), laid over the cup of the sipping drawing
from a3_chai import M as SIM

q = cv2.fillPoly(
    np.zeros((H * 4, W * 4), np.uint8),
    [
        np.round(
            (
                np.float32(
                    [
                        (244.8, 780),
                        (247, 771),
                        (258, 763.5),
                        (285, 757.6),
                        (315, 754),
                        (342.5, 753),
                        (370, 754),
                        (395, 757),
                        (424, 763.5),
                        (436, 769.5),
                        (440, 777.5),
                        (439, 787),
                        (435, 797),
                        (425, 801.5),
                        (400, 807.5),
                        (370, 811.5),
                        (342.5, 813),
                        (315, 811.5),
                        (285, 807.5),
                        (262, 801.5),
                        (251, 797.5),
                        (247, 789),
                    ]
                )
                + 0.5
            )
            * 4
            * 16
        ).astype(np.int32)
    ],
    255,
    cv2.LINE_8,
    4,
)
m = cv2.resize(q, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
m = np.minimum(m, 1 - sm((yy - (799 + 0.0) - 14 * np.sqrt(np.clip(1 - ((xx - 342.5) / 96) ** 2, 0, 1)) + 5) / 5))
b = bbox(m, 3)
extra["rim"] = (crop(Ar["c10"].astype(np.float32), m, b, 0.9), b)
simf = lambda p: p @ SIM[:, :2].T + SIM[:, 2]
U = np.sin(np.linspace(-1, 1, 13) * np.pi / 2)
arc = np.sqrt(np.clip(1 - U * U, 0, 1))
st = lambda x, y: np.stack([np.broadcast_to(x, U.shape), y], 1)  # rows: back edge, front lip, bottom of the rim band
R10 = [st(342.3 + 99 * U, 779 - 27 * arc), st(342.3 + 99 * U, 779 + 4 * arc), st(342.3 + 98 * U, 779.5 + 20 * arc), st(343 + 93.5 * U, 797 + 17 * arc)]
R9 = [
    st(515.2 + 96 * U, 608.7 + 3.7 * U - 19.5 * arc),
    st(515.2 + 96 * U, 608.7 + 3.7 * U - 2 * arc),
    st(515.2 + 95 * U, 609 + 3.7 * U + 10.5 * arc),
    st(514.2 + 90 * U, 625 + 5.5 * U + 8.5 * arc),
]
RIM = dict(n=13, uv=np.round(np.concatenate(R10), 2).tolist(), a=np.round(simf(np.concatenate(R10)), 2).tolist(), b=np.round(np.concatenate(R9), 2).tolist())


# ---- shelf packing, two files stacked in one texture
def maxrects(sp, w0, h0, pad=4):
    free = [(0, 0, w0, h0)]
    out = {}
    for k in sorted(sp, key=lambda k: -max(sp[k][0].shape[:2]) * 1e4 - sp[k][0].shape[0] * sp[k][0].shape[1]):
        h, w = [v + pad for v in sp[k][0].shape[:2]]
        c = [(f[1] + h, min(f[2] - w, f[3] - h), f[0], f[1]) for f in free if f[2] >= w and f[3] >= h]
        if not c:
            return None
        _, _, X0, Y0 = min(c)
        out[k] = [X0, Y0, w - pad, h - pad]
        n = []
        for fx, fy, fw, fh in free:
            if X0 >= fx + fw or X0 + w <= fx or Y0 >= fy + fh or Y0 + h <= fy:
                n.append((fx, fy, fw, fh))
                continue
            n += [
                f
                for f in ((fx, fy, X0 - fx, fh), (X0 + w, fy, fx + fw - X0 - w, fh), (fx, fy, fw, Y0 - fy), (fx, Y0 + h, fw, fy + fh - Y0 - h))
                if f[2] > 6 and f[3] > 6
            ]
        free = [
            f
            for i, f in enumerate(n)
            if not any(
                (g[0] <= f[0] and g[1] <= f[1] and g[0] + g[2] >= f[0] + f[2] and g[1] + g[3] >= f[1] + f[3]) and (g != f or j < i)
                for j, g in enumerate(n)
                if j != i
            )
        ]
    return out


def columns(sp, y0):
    area = sum((v[0].shape[0] + 4) * (v[0].shape[1] + 4) for v in sp.values()) / AW
    best = None
    for h in range(int(area) // 8 * 8, AW - y0 + 1, 8):
        best = maxrects(sp, AW, h)
        if best:
            break
    if not best:
        raise SystemExit(f"does not fit: needs at least {area:.0f} rows, has {AW-y0}")
    return {k: [r[0], r[1] + y0, r[2], r[3]] for k, r in best.items()}, y0 + max(r[1] + r[3] for r in best.values()) + 4


r1, y1 = columns(face, 0)
y1 = (y1 + 7) // 8 * 8
r2, y2 = columns(extra, y1)
print("rows face", y1, "extras to", y2)
rect = {**r1, **r2}
T = np.zeros((AW, AW, 4), np.float32)
for k, (x, y, w, h) in rect.items():
    T[y : y + h, x : x + w] = (face.get(k) or extra.get(k))[0]
al = T[..., 3] > 0
T[..., :3] = nearest_fill(T[..., :3], al)
T = np.clip(np.round(T), 0, 255).astype(np.uint8)
y2 = (y2 + 7) // 8 * 8
files = []
for n, (p, q), ql in (("face", (0, y1), 90), ("extras", (y1, y2), 88)):
    Image.fromarray(T[p:q], "RGBA").save(f"{OUT}/{n}.webp", quality=ql, alpha_quality=92, method=6, exact=True)
    files.append([n + ".webp", p, q - p])
    print(n, "KB", os.path.getsize(f"{OUT}/{n}.webp") // 1024)


# ---- numbers
def enc(v, nx=None):
    """integers -> text: 2D prediction residuals, one character each (rare big ones use four). Compresses to about 2 bits per number"""
    v = np.asarray(v, np.int64).ravel()
    n = nx or len(v)
    g = v.reshape(-1, n)
    p = np.zeros_like(g)
    p[:, 1:] += g[:, :-1]
    p[1:] += g[:-1]
    p[1:, 1:] -= g[:-1, :-1]
    r = (g - p).ravel()
    return "".join(chr(79 + x) if abs(x) <= 28 else "~" + "".join(chr(40 + ((x + 32768) // 50**k) % 50) for k in (2, 1, 0)) for x in r.tolist())


Q = lambda a: np.round(np.asarray(a, float) * 4).astype(int)
xy = lambda a, nx: [enc(Q(a)[..., 0], nx), enc(Q(a)[..., 1], nx)]
Rg, Gg, Lm = N("grid_pose"), N("grid_glass"), N("lidmove")
q2 = lambda a: np.round(np.asarray(a, float), 2).tolist()
outl = {
    n: enc(
        np.round(
            cv2.remap(
                P[f"s{i}"],
                (HEAD.VX + (Rg[str(i)][..., 0] if i != 13 else 0)).astype(np.float32),
                (HEAD.VY + (Rg[str(i)][..., 1] if i != 13 else 0)).astype(np.float32),
                cv2.INTER_LINEAR,
                borderValue=-40,
            )
            * 2
        ).astype(int),
        HEAD.nx,
    )
    for n, i in zip("CRLUD", POSES)
}


def zone(X, extra_mask=None, box=None):
    """cut a displacement field to the grid rows/columns where it does something"""
    act = np.abs(X).max(-1) > 0.12
    if box is not None:
        act |= (HEAD.VX > box[0] - 9) & (HEAD.VX < box[2] + 9) & (HEAD.VY > box[1] - 9) & (HEAD.VY < box[3] + 9)
    j, i = np.nonzero(act)
    a = [int(i.min()), int(j.min()), int(i.max()) + 1, int(j.max()) + 1]
    Y = X[a[1] : a[3], a[0] : a[2]]
    return dict(z=a, d=xy(Y, a[2] - a[0]))


eye = []
for e in (0, 1):
    c = {i: (Ld[str(i)][e][0][0] + Ld[str(i)][e][0][-1]) / 2 for i in POSES}
    w = {i: np.linalg.norm(Ld[str(i)][e][0][-1] - Ld[str(i)][e][0][0]) for i in POSES}
    eye.append(
        dict(
            iris=[531.1, 405.7] if e == 0 else [718.5, 408.0],
            mid=q2(c[13]),
            d={n: q2(c[i] - c[13]) for n, i in zip("RLUD", POSES[1:])},
            w={n: round(float(w[i] / w[13]), 3) for n, i in zip("RLUD", POSES[1:])},
        )
    )
allsp = {**face, **extra}
rig = dict(
    size=W,
    atlas=AW,
    files=files,
    sprites={k: [*rect[k], *[round(float(v), 2) for v in allsp[k][1]]] for k in rect},
    head=dict(x=q2(HEAD.gx), y=q2(HEAD.gy), d={n: xy(Rg[str(i)], HEAD.nx) for n, i in zip("RLUD", POSES[1:])}, outline=outl),
    glass=dict(x=q2(GLASS.gx), y=q2(GLASS.gy), d={n: xy(Gg[str(i)], GLASS.nx) for n, i in zip("RLUD", POSES[1:])}),
    lids=dict(idx=enc(Lm["idx"]), up={n: enc(Q(Lm[f"u{i}"])) for n, i in zip("CRLUD", POSES)}, lo={n: enc(Q(Lm[f"l{i}"])) for n, i in zip("CRLUD", POSES)}),
    temples=dict(l={n: QL[i] for n, i in zip("CRLUD", POSES)}, r={n: QR[i] for n, i in zip("CRLUD", POSES)}),
    eyes=eye,
    mouths={n: zone(Mo[i], box=(455, 480, 795, 740)) for i, n in MOUTHS.items()},
    looks=dict(wow=zone(Ex["7"], box=(430, 230, 822, 480)), hmm=zone(Ex["11"], box=(430, 230, 822, 480)), read=zone(N("look")["read"])),
    chai=dict(sim=np.round(SIM, 6).tolist(), rim=RIM),
)
s = json.dumps(rig, separators=(",", ":"))
open(f"{OUT}/rig.json", "w").write(s)
import gzip

print("rig KB", len(s) // 1024, "gzip", len(gzip.compress(s.encode())) // 1024)
