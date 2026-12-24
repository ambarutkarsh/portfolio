from common import *
from s2_neck import beardline, lum

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
ss = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
src = {i: load(i) for i in (18, 13, 15, 16, 17, 14, 2, 6)}
ref = src[18]


def headmask(i):
    """soft 'is this pixel free of head/beard/chin-shadow' weight for the neck+collar area"""
    b = beardline(src[i])
    xs = np.array(sorted(b))
    ys = np.array([b[x] for x in xs], np.float32)
    ys = cv2.GaussianBlur(ys[None], (0, 0), 4)[0]
    line = np.interp(np.arange(W), xs, ys)
    # extrapolate the jaw upwards past the collar, along the measured slope
    line[: xs[0]] = ys[0] - (xs[0] - np.arange(xs[0])) * 1.35
    line[xs[-1] :] = ys[-1] - (np.arange(xs[-1], W) - xs[-1]) * 1.35
    return line


lines = {i: headmask(i) for i in src}
free = {i: ss((yy - lines[i][None, :] - 10) / 34) for i in src}


# ---- colour match every source to the reference with a very low frequency gain
def match(a, w):
    v = (w > 0.98) & (free[18] > 0.98) & (lum(a) > 60) & (lum(ref) > 60) & (yy > 700) & (lum(a) < 246) & (lum(ref) < 246)
    v &= ~((xx > 880) & (yy < 1300) & False)
    s = 90
    num = cv2.GaussianBlur(np.where(v[..., None], ref, 0), (0, 0), s)
    den = cv2.GaussianBlur(np.where(v[..., None], a, 0), (0, 0), s)
    g = (num + 1e-3) / (den + 1e-3)
    wv = cv2.GaussianBlur(v.astype(np.float32), (0, 0), s)
    g = np.where(wv[..., None] > 1e-3, g, 1)
    g = cv2.GaussianBlur(np.clip(g, 0.9, 1.1), (0, 0), 30)
    return a * g


M = {i: match(src[i], free[i]) for i in (15, 16, 17, 14)}
# ---- left from 16, right from 17
t = ss((xx - 560) / 140)[..., None]
wl = free[16][..., None] * (1 - t)
wr = free[17][..., None] * t
neckbox = ss((xx - 500) / 16) * ss((760 - xx) / 16)
wc = (free[15] * neckbox)[..., None] * 0.6
wsum = wl + wr + wc
comp = (M[16] * wl + M[17] * wr + M[15] * wc) / np.maximum(wsum, 1e-4)
known = wsum[..., 0] > 0.35
# below the collar the two plates are fully visible: plain split
body = np.where((yy > 940)[..., None], M[16] * (1 - t) + M[17] * t, comp)
known |= yy > 940
# ---- neck colour model for the part no drawing ever shows (always behind the beard)
nk = known & (xx > 482) & (xx < 778) & (yy > 690) & (yy < 930) & (yy < 930 - abs(xx - 630) * 1.05 - 8) & (body[..., 2] < 150) & (body[..., 0] > 170)
X = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x**3, x**4], -1)
u = lambda x: (x - 630) / 160
v = lambda y: (y - 800) / 120
A = X(u(xx[nk]), v(yy[nk]))
coef, *_ = np.linalg.lstsq(A, body[nk], rcond=None)
ycl = np.maximum(yy, 700.0)  # do not let the quadratic run away upwards
model = (X(u(xx), v(ycl)) @ coef).astype(np.float32)
model *= (1 - 0.10 * ss((735 - yy) / 110))[..., None]
print("neck model rms", np.sqrt(((A @ coef - body[nk]) ** 2).mean(0)))
save("body_known.png", np.where(known[..., None], body, np.float32([255, 0, 255])))
np.savez_compressed(
    f"{SP}/work/body_stage.npz", body=body.astype(np.float32), known=known, model=model, lines=np.stack([lines[i] for i in (18, 13, 15, 16, 17, 14)])
)
b = (400, 560, 860, 960)
v1 = np.where(known[..., None], body, np.float32([255, 0, 255]))[b[1] : b[3], b[0] : b[2]]
v2 = np.clip(model, 0, 255)[b[1] : b[3], b[0] : b[2]]
v3 = ref[b[1] : b[3], b[0] : b[2]]
save("body_view.png", cv2.resize(np.hstack([v3, v1, v2]), None, fx=1.4, fy=1.4))
