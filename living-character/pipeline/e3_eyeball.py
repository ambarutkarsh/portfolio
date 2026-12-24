"""Eyeball parts from the drawings: iris sprite (#7), complete sclera, lid-attached shadow, eye holes for the face textures."""

from common import *
from m3_head import el

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
Ld = dict(np.load(f"{SP}/work/lids.npz").items())
IRIS7 = [(531.3, 403.6), (717.0, 404.4)]
R7 = 18.6


def poly(i, e, grow=0.0, ss=8):
    """anti-aliased coverage of the eye opening e in pose i"""
    p = np.r_[Ld[str(i)][e][0], Ld[str(i)][e][1][::-1]]
    x0, y0 = p.min(0).astype(int) - 14
    x1, y1 = p.max(0).astype(int) + 15
    m = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    cv2.fillPoly(m, [np.round((p - [x0, y0] + 0.5) * ss * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
    if grow:
        k = int(abs(grow) * ss)
        m = (cv2.dilate if grow > 0 else cv2.erode)(m, el(k))
    a = cv2.resize(m, None, fx=1 / ss, fy=1 / ss, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    out = np.zeros((H, W), np.float32)
    out[y0:y1, x0:x1] = a
    return out


def upper_depth(i, e):
    """distance below the upper lid line, for the soft lid shadow on the eyeball"""
    u = Ld[str(i)][e][0]
    return yy - np.interp(np.arange(W), u[:, 0], u[:, 1])[None]


LASH = 2.2  # painted lash line below the lid curve that stays part of the lid


def lines(i, e):
    u, l = Ld[str(i)][e]
    c = np.arange(W, dtype=np.float32)
    return (
        np.interp(c, u[:, 0], u[:, 1])[None].astype(np.float32),
        np.interp(c, l[:, 0], l[:, 1])[None].astype(np.float32),
        float(min(u[0, 0], u[-1, 0])),
        float(max(u[0, 0], u[-1, 0])),
    )


IRISX = {13: (531.1, 718.5), 16: None, 17: None, 15: None, 14: None}


def irisx(i, e, rgb):
    """centre column of the painted iris: the darkest 30 px wide window inside the opening"""
    up, lo, x0, x1 = lines(i, e)
    m = (yy > up + 4) & (yy < lo - 1) & (xx > x0 + 4) & (xx < x1 - 4)
    g = rgb @ np.float32([0.299, 0.587, 0.114])
    c = np.where(m, g, 0).sum(0) / np.maximum(m.sum(0), 1)
    c = np.where(m.sum(0) > 1, c, 160.0)
    k = np.convolve(c, np.ones(31) / 31, "same")
    r = np.arange(W)
    k[(r < x0 + 8) | (r > x1 - 8)] = 1e3
    return int(np.argmin(k))


def rims(i, rgb):
    """lower rim: where the iris was painted against it, continue the rim from both sides so nothing stays behind when the eye moves"""
    out = rgb.copy()
    for e in (0, 1):
        up, lo, x0, x1 = lines(i, e)
        cx = irisx(i, e, rgb)
        L, R_ = int(max(cx - 25, x0 + 7)), int(min(cx + 25, x1 - 7))
        off = np.arange(-4, 3.01, 0.5)
        prof = lambda c: np.stack([[np.interp(lo[0, c] + o, np.arange(H), out[:, c, k]) for k in range(3)] for o in off])
        pl, pr = np.mean([prof(c) for c in range(L - 3, L + 1)], 0), np.mean([prof(c) for c in range(R_, R_ + 4)], 0)
        new = out.copy()
        for c in range(L + 1, R_):
            t = (c - L) / (R_ - L)
            t = t * t * (3 - 2 * t)
            p = pl * (1 - t) + pr * t
            ys = np.arange(int(lo[0, c]) - 1, int(lo[0, c]) + 5)
            o = ys - lo[0, c]
            for k in range(3):
                v = np.interp(o, off, p[:, k])
                w = np.clip((3.0 - o) / 1.5, 0, 1)
                new[ys, c, k] = out[ys, c, k] * (1 - w) + v * w
        out = new
    return out


def holes(i, rgb, al):
    """open the eye in a face texture. The painted lash line, the lower rim and the corners stay on the lids; the soft shadow under the
    upper lid becomes a translucent shade, so whatever the eyeball does behind it is lit like the drawing."""
    out = rims(i, rgb)
    a = al.copy()
    for e in (0, 1):
        up, lo, x0, x1 = lines(i, e)
        du, dl = yy - up, lo - yy
        cor = np.clip((xx - x0 - 2) / 4, 0, 1) * np.clip((x1 - xx - 2) / 4, 0, 1)
        m = np.clip(du - LASH + 0.5, 0, 1) * np.clip(dl + 0.3, 0, 1) * cor * ((xx > x0) & (xx < x1))
        sh = np.interp(du, [0, 2.2, 3, 4, 5, 6, 7, 8.5], [1, 1, 0.6, 0.44, 0.28, 0.14, 0.06, 0]).astype(np.float32)
        shade = np.float32([20, 10, 8])
        rim = 0.35 * np.clip(1 - dl / 2.2, 0, 1)
        sh = 1 - (1 - sh) * (1 - rim)  # and a hint of contact shade at the lower lid
        an = 1 - m + m * sh
        col = (out * (1 - m)[..., None] + shade * (m * sh)[..., None]) / np.maximum(an, 1e-3)[..., None]
        k = m > 0
        out = np.where(k[..., None], col, out)
        a = np.where(k, a * an, a)
    return out, a


SCL = [240, 221, 212]


def sclera():
    """white of the eye: centre and rim colours measured on the drawings (#16, #11, #7, #15), smooth falloff between them"""
    gx, gy = np.meshgrid(np.arange(-62, 63.0), np.arange(-44, 45.0))
    q = np.sqrt((gx / 40) ** 2 + ((gy - 1) / 21) ** 2)
    t = np.clip((q - 0.25) / 0.85, 0, 1)
    t = (t * t * (3 - 2 * t))[..., None]
    return (np.float32(SCL) * (1 - t) + np.float32(SCL) * np.float32([0.85, 0.72, 0.68]) * t).astype(np.float32)


if __name__ == "__main__":
    a7 = load(7)
    parts = []
    SC = sclera()
    for e in (0, 1):
        cx, cy = IRIS7[e]
        r = np.hypot(xx - cx, yy - cy)
        ap = poly(7, e, -1.0) > 0.98
        iris_a = np.clip(R7 - r + 0.5, 0, 1)
        # the lids clip the very top/bottom of the iris even here: mirror from the visible half
        I = a7.copy()
        vis = (r < R7 + 1) & ap
        miss = (r < R7 + 1.5) & ~ap
        my = np.clip(np.round(2 * cy - yy), 0, H - 1).astype(int)
        I = np.where(miss[..., None], nearest_fill(a7, ap & (r < R7 - 1)), I)
        S = SC if e == 0 else SC[:, ::-1]
        ib = (slice(int(cy) - 24, int(cy) + 25), slice(int(cx) - 24, int(cx) + 25))
        parts.append((S, I[ib], iris_a[ib], (cx - int(cx), cy - int(cy))))
        print("iris mean", a7[(r < R7 - 2) & ap].mean(0).round(0))
    a13 = load(13)
    for c in ((531.1, 405.7), (718.5, 408)):
        r = np.hypot(xx - c[0], yy - c[1])
        print("base iris mean", a13[(r < 9)].mean(0).round(0))
    np.savez_compressed(
        f"{SP}/work/eyeball.npz", S0=parts[0][0], S1=parts[1][0], I0=parts[0][1], I1=parts[1][1], A0=parts[0][2], A1=parts[1][2], f0=parts[0][3], f1=parts[1][3]
    )
    v = []
    for S, I, A, f in parts:
        c = S.copy()
        h, w = c.shape[:2]
        y, x = h // 2 - 24, w // 2 - 24
        c[y : y + 49, x : x + 49] = c[y : y + 49, x : x + 49] * (1 - A[..., None]) + I * A[..., None]
        v += [S, c]
    for i in (13, 16):
        B = load(i)
        o, al = holes(i, B, np.ones((H, W), np.float32))
        g = over(o * al[..., None], al, np.float32([0, 170, 90]))
        x = 469 if i == 13 else 530
        v.append(g[360:449, x : x + 125])
    c0 = a7[360:449, 469:594]
    v.append(c0)
    c1 = a13[360:449, 469:594]
    v.append(c1)
    save("ball.png", cv2.resize(np.hstack(v), None, fx=2.6, fy=2.6, interpolation=cv2.INTER_CUBIC))
