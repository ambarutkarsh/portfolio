"""Soft shadow the jaw throws on neck and collar, as a multiply map (white = no effect), extended under the beard so it can move with the jaw."""

from common import *
from m3_head import el

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
bl = dict(np.load(f"{SP}/work/body_layer.npz").items())
B = over(bl["pm"], bl["a"], 254.0)
hd = dict(np.load(f"{SP}/work/head_13.npz").items())
ha = hd["a"]
R = []
for i in (13, 18, 10):
    C = load(i)
    g = cv2.GaussianBlur(C, (0, 0), 1.2) / np.maximum(cv2.GaussianBlur(B, (0, 0), 1.2), 4)
    R.append(g)
R = np.median(np.stack(R), 0)
ok = (cv2.dilate((ha > 0.01).astype(np.uint8), el(5)) == 0) & (bl["a"] > 0.99) & (yy > 690) & (yy < 960) & (xx > 430) & (xx < 830)
sk = B[..., 0] - B[..., 2] > 60
ok &= (R.min(-1) > 0.35) & (R.max(-1) < 1.25)
w = ok.astype(np.float32)
bl2 = lambda q, s: cv2.GaussianBlur(q * w[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)[..., None]
m = bl2(R, 7)
full = nearest_fill(m, cv2.GaussianBlur(w, (0, 0), 7) > 0.12)
full = cv2.GaussianBlur(full, (0, 0), 6)
print("ratio below the chin, centre column 625:", [full[y, 625].round(2).tolist() for y in range(760, 900, 20)])
print("neck left/right 740:", full[740, 500].round(2), full[740, 760].round(2), "collar", full[760, 450].round(2))
base = np.median(full[880:940, 560:680], (0, 1))
q = np.clip(full / np.maximum(base, 0.5), 0, 1)
fall = np.clip((900 - yy) / 110, 0, 1) * np.clip((xx - 452) / 40, 0, 1) * np.clip((806 - xx) / 40, 0, 1)
fall = fall * fall * (3 - 2 * fall)
q = 1 - (1 - q) * fall[..., None]
q = np.where((yy < 742)[..., None], np.repeat(q[742:743], H, 0), q)
top = np.clip((yy - 560) / 80, 0, 1)
q = 1 - (1 - q) * top[..., None]
np.savez_compressed(f"{SP}/work/chin.npz", m=q[560:912, 440:820].astype(np.float32), box=[440, 560, 820, 912])
v = B * q
v = v * (1 - ha[..., None]) + hd["F"] * ha[..., None] if "F" in hd else v
c = (slice(560, 960), slice(400, 860))
d = lambda a, b: np.repeat(np.abs(a - b).max(-1, keepdims=True) * 4, 3, -1)
C = load(18)
save("chin.png", np.hstack([C[c], v[c], q[c] * 255, np.clip(d(v, C), 0, 255)[c], np.clip(d(B * (1 - ha[..., None]) + hd["F"] * ha[..., None], C), 0, 255)[c]]))
