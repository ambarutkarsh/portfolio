"""Closed eyelids of drawing 9, brought into the resting head's frame and matched in tone: a patch that finishes a blink."""

from common import *
from e3_eyeball import poly

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
L = dict(np.load(f"{SP}/work/lids.npz").items())
P = dict(np.load(f"{SP}/work/plates3.npz").items())
base = P["c13"].astype(np.float32)
C9 = load(9)
S = dict(np.load(f"{SP}/work/sift.npz").items())["9"]
out = np.zeros((H, W, 3), np.float32)
A = np.zeros((H, W), np.float32)
for e in (0, 1):
    b = L["13"][e]
    m9 = L["9"][e].mean(0)
    mb = (b[0] + b[1]) / 2
    c = (b[0][0] + b[0][-1]) / 2
    s = S[(np.abs(S[:, 0] - c[0]) < 75) & (np.abs(S[:, 1] - c[1]) < 60)]
    print("matches near eye", e, len(s))
    src = np.r_[np.float32([mb[0], mb[-1]]), s[:, :2]]
    dst = np.r_[np.float32([m9[0], m9[-1]]), s[:, 2:4]]
    w = np.r_[np.full(2, 40.0), np.full(len(s), 1.0)]
    B = np.c_[src, np.ones(len(src))]
    M = np.zeros((2, 3))
    # similarity transform: keeps the drawn shape of the closed eye
    X = np.zeros((2 * len(src), 4))
    X[0::2] = np.c_[src[:, 0], -src[:, 1], np.ones(len(src)), np.zeros(len(src))]
    X[1::2] = np.c_[src[:, 1], src[:, 0], np.zeros(len(src)), np.ones(len(src))]
    r = dst.reshape(-1)
    ww = np.repeat(w, 2)
    q = np.linalg.lstsq(X * ww[:, None], r * ww, rcond=None)[0]
    print(
        "  scale",
        round(float(np.hypot(q[0], q[1])), 3),
        "rot",
        round(float(np.degrees(np.arctan2(q[1], q[0]))), 2),
        "corner err",
        np.abs((X @ q - r)[:4]).round(1),
    )
    mx = q[0] * xx - q[1] * yy + q[2]
    my = q[1] * xx + q[0] * yy + q[3]
    w9 = cv2.remap(C9, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC)
    rr = np.sqrt(((xx - c[0]) / 49) ** 2 + ((yy - c[1] - 4) / 22) ** 2)
    a = np.clip((1 - rr) / 0.26, 0, 1)
    a = a * a * (3 - 2 * a)
    lum = lambda q: q @ np.float32([0.299, 0.587, 0.114])
    skin = lambda q: (lum(q) > 112) & (q[..., 0] - q[..., 2] > 55)
    op = poly(13, e, 6) > 0
    k = ((rr < 1.25) & skin(base) & skin(w9) & ~op).astype(np.float32)
    d = base - w9
    lo = cv2.GaussianBlur(d * k[..., None], (0, 0), 24) / np.maximum(cv2.GaussianBlur(k, (0, 0), 24), 1e-3)[..., None]
    print("  tone", lo[int(c[1]), int(c[0])].round(1))
    out = np.where((a > 0)[..., None], np.clip(w9 + lo, 0, 255), out)
    A = np.maximum(A, a)
np.savez_compressed(f"{SP}/work/closed.npz", c=out, a=A)
v = base * (1 - A[..., None]) + out * A[..., None]
c = (slice(355, 460), slice(455, 800))
save(
    "closed.png",
    cv2.resize(np.vstack([np.hstack([base[c], v[c]]), np.hstack([load(9)[368:473, 430:775], out[c]])]), None, fx=2.6, fy=2.6, interpolation=cv2.INTER_CUBIC),
)
