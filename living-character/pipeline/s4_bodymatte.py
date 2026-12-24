"""Clean, complete body (shirt + collar + full neck column) as a premultiplied layer."""

from common import *
from s2_neck import lum, beardline

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
ss = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
z = dict(np.load(f"{SP}/work/body_stage.npz").items())
body = z["body"].copy()
known = z["known"]
XL, XR, YT = 471.0, 788.5, 556
XRT = 781.7  # right neck edge above the collar, measured on #17
# --- the look-up drawing shows the neck right up to its own beard: use those pixels as they are
a15 = load(15)
b = beardline(a15)
xs = np.array(sorted(b))
ys = cv2.GaussianBlur(np.array([b[x] for x in xs], np.float32)[None], (0, 0), 3)[0]
line = np.interp(np.arange(W), xs, ys)
line[: xs[0]] = ys[0]
line[xs[-1] :] = ys[-1]
inneck = (xx > XL + 5) & (xx < XR - 5)
# low-frequency tone match of #15 to the composite, measured where both are known
v = known & inneck & (yy > line[None] + 45) & (yy < 930) & (body[..., 2] < 150) & (lum(body) > 95) & (a15[..., 2] < 150) & (lum(a15) > 95)
gain = np.stack([np.median(body[..., c][v] / np.maximum(a15[..., c][v], 1)) for c in range(3)])
print("gain #15->body", gain.round(3))
N15 = np.clip(a15 * gain, 0, 255)
GAP = 17  # stay clear of stray beard hairs
w15 = ss((yy - line[None] - GAP) / 10) * (1 - ss((yy - line[None] - 60) / 40)) * inneck
F = body * (1 - w15[..., None]) + N15 * w15[..., None]
# --- above that: continue the skin tone straight up (never visible, always behind the beard)
edge = np.clip(line + GAP + 12, 0, H - 1).astype(int)
cols = np.stack([F[edge[x] : edge[x] + 8, x].mean(0) for x in range(W)]).astype(np.float32)
cols[: int(XL) + 12] = cols[int(XL) + 12]
cols[int(XR) - 12 :] = cols[int(XR) - 12]
cols = cv2.GaussianBlur(cols[:, None], (1, 0), sigmaX=0.01, sigmaY=9)[:, 0] if False else ndi.gaussian_filter1d(cols, 9, axis=0)
up = ss((edge[None] + 4 - yy) / 16)
shade = (1 - 0.12 * ss((edge[None] - yy) / 150))[..., None]
xre = XRT + np.maximum(yy - 668, 0) * 0.088  # the neck leans outwards below the collar top
F = np.where(((xx > XL) & (xx < np.minimum(xre, XR)) & (yy < edge[None] + 4))[..., None], F * (1 - up[..., None]) + cols[None] * shade * up[..., None], F)
known2 = known | ((xx > XL) & (xx < np.minimum(xre, XR)) & (yy > YT) & (yy < 840))
C = np.where(known2[..., None], F, 254.0)
for y in range(YT, 672):
    C[y] = 254
    xr = XRT
    a = np.clip(np.minimum(np.arange(W) - XL + 0.5, xr - np.arange(W) + 0.5), 0, 1)[:, None]
    s = F[y].copy()
    s[: int(XL) + 7] = F[y, int(XL) + 7]
    s[int(xr) - 9 :] = F[y, int(xr) - 9]
    C[y] = s * a + 254 * (1 - a)
C[:YT] = 254
stray = (yy < 690) & ((xx < XL - 3) | (xx > XRT + 3))
C[stray & (yy < 676)] = 254
# --- alpha against the white plate
B = np.full_like(C, 254.0)
d = np.abs(C - 254).max(-1)
fg = ndi.binary_opening(d > 22, iterations=1)
lab, n = ndi.label(fg)
sz = ndi.sum(fg, lab, range(1, n + 1))
fg = lab == (1 + int(np.argmax(sz)))
fg = ndi.binary_fill_holes(fg)
solid = ndi.binary_erosion(fg, iterations=5, border_value=1)
maybe = ndi.binary_dilation(fg, iterations=3) & ~solid
_, a = matte_known_bg(C, B, solid, maybe)
# the outline of the shirt is a hard edge: keep its sub-pixel position, drop the milky band the
# low shirt/paper contrast would leave, and paint it with the colour from just inside
a = np.clip((cv2.GaussianBlur(a, (0, 0), 0.8) - 0.5) * 1.9 + 0.5, 0, 1)
a[ndi.binary_erosion(fg, iterations=4, border_value=1)] = 1
core = ndi.binary_erosion(fg, iterations=4, border_value=1)
E = nearest_fill(C, core)
E = np.where(core[..., None], C, cv2.GaussianBlur(E, (0, 0), 1.5))
pm = (E * a[..., None]).astype(np.float32)
a = a.astype(np.float32)
np.savez_compressed(f"{SP}/work/body_layer.npz", pm=pm, a=a)
if __name__ == "__main__":
    t = [over(pm, a, bg)[540:1000, 380:880] for bg in ((255, 255, 255), (24, 26, 32))]
    t.append(load(15)[540:1000, 380:880])
    t.append(load(13)[540:1000, 380:880])
    save("body_check.png", np.hstack(t))
