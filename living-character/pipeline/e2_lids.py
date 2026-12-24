"""Matched eyelid landmarks: 11 stations on the upper and lower lid of each eye, all poses."""

from common import *
from e1_eyes import seg, C0, C1

Z = 2.64
# true corners read off the close-up sheet: (sheet column, row) -> (left eye L,R),(right eye L,R)
S = {
    13: (0, 0, (50, 108), (272, 124), (380, 125), (603, 113)),
    16: (1, 0, (722, 109), (942, 124), (1042, 118), (1250, 104)),
    17: (2, 0, (1380, 102), (1587, 120), (1692, 126), (1910, 122)),
    15: (0, 1, (68, 322), (268, 333), (385, 335), (590, 327)),
    14: (1, 1, (708, 311), (932, 316), (1027, 316), (1258, 309)),
    7: (2, 1, (1368, 292), (1585, 312), (1690, 312), (1902, 293)),
    8: (1, 2, (732, 507), (941, 522), (1020, 520), (1248, 522)),
    11: (2, 2, (1350, 470), (1578, 500), (1683, 510), (1909, 491)),
}
T = np.linspace(0, 1, 11)


def curves(i):
    out = []
    for e, (C, o) in enumerate(((C0, 2), (C1, 4))):
        c = C[i]
        s, m, (x0, y0) = seg(i, c)
        col, row = S[i][:2]
        X0, Y0 = 655 * col + 327 * e, 190 * row
        l, r = [np.array([x0 + (p[0] - X0) / Z, y0 + (p[1] - Y0) / Z]) for p in (S[i][o], S[i][o + 1])]
        xs = np.arange(m.shape[1])
        any_ = m.any(0)
        top = np.where(any_, m.argmax(0), np.nan) / 4 + y0
        bot = np.where(any_, m.shape[0] - 1 - m[::-1].argmax(0), np.nan) / 4 + y0
        X = xs / 4 + x0
        t = (X - l[0]) / (r[0] - l[0])
        ok = any_ & (t > 0.1) & (t < 0.9)
        base = l[1] + (r[1] - l[1]) * t
        res = []
        for y in (top, bot):
            # corner-pinned smooth curve: t(1-t)*poly
            B = np.stack([t * (1 - t) * t**k for k in range(4)], 1)[ok]
            q = y[ok] - base[ok]
            w = np.ones(len(q))
            for _ in range(8):
                co = np.linalg.lstsq(B * w[:, None], q * w, rcond=None)[0]
                e_ = np.abs(B @ co - q)
                w = 1 / np.maximum(1, e_ / 0.4)
            res.append(np.stack([l[0] + (r[0] - l[0]) * T, l[1] + (r[1] - l[1]) * T + np.stack([T * (1 - T) * T**k for k in range(4)], 1) @ co], 1))
        out.append(res)
    return np.float32(out)  # eye, (upper,lower), 11, xy


def closed():
    a = []
    for pts in (
        [(462, 430.5), (478.9, 436.3), (503.5, 439.6), (528.1, 437.0), (556, 432.4)],
        [(650, 432.6), (673.8, 440.5), (704.1, 444.6), (730.6, 442.4), (753, 436.6)],
    ):
        p = np.float32(pts)
        xs = p[0, 0] + (p[-1, 0] - p[0, 0]) * T
        y = np.interp(xs, p[:, 0], p[:, 1])
        co = np.polyfit(p[:, 0] - p[2, 0], p[:, 1], 3)
        y = np.polyval(co, xs - p[2, 0])
        a.append([np.stack([xs, y - 1.0], 1), np.stack([xs, y + 1.4], 1)])
    return np.float32(a)


if __name__ == "__main__":
    K = {i: curves(i) for i in S}
    K[9] = closed()
    np.savez(f"{SP}/work/lids.npz", **{str(k): v for k, v in K.items()})
    t = []
    for i in (13, 16, 17, 15, 14, 7, 9, 8, 11):
        r = []
        a = load(i)
        for e, C in enumerate((C0, C1)):
            c = C[i]
            x0, y0 = int(c[0] - 62), int(c[1] - 36)
            v = cv2.resize(a[y0 : y0 + 72, x0 : x0 + 124], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            v = np.ascontiguousarray(np.clip(v, 0, 255).astype(np.uint8))
            for u, cl in ((0, (0, 255, 60)), (1, (0, 160, 255))):
                p = ((K[i][e][u] - [x0, y0] + 0.5) * 4 * 8).astype(np.int32)
                cv2.polylines(v, [p], False, cl, 2, cv2.LINE_AA, 3)
            r.append(v)
        v = np.hstack(r)
        cv2.putText(v, str(i), (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 0, 0), 3)
        t.append(v.astype(np.float32))
    save("es.png", cv2.resize(np.vstack([np.hstack(t[k : k + 3]) for k in (0, 3, 6)]), None, fx=0.66, fy=0.66, interpolation=cv2.INTER_AREA))
