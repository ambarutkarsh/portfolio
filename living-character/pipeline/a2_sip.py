"""Relate the hand+cup of the holding drawing (10) to the sipping drawing (9), and the open palms of 13 and 12."""

from common import *

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
Z = dict(np.load(f"{SP}/work/arms.npz").items())


def comp(i, bg=(120, 130, 150)):
    a = Z[f"a{i}"][..., None]
    return Z[f"c{i}"].astype(np.float32) * a + np.float32(bg) * (1 - a)


def match(A, B, ma, mb):
    s = cv2.SIFT_create(8000, contrastThreshold=0.008)
    g = lambda q: cv2.cvtColor(q.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    ka, da = s.detectAndCompute(g(A), ma.astype(np.uint8) * 255)
    kb, db = s.detectAndCompute(g(B), mb.astype(np.uint8) * 255)
    m = [p for p, q in cv2.BFMatcher().knnMatch(da, db, k=2) if p.distance < 0.8 * q.distance]
    return np.float32([ka[p.queryIdx].pt for p in m]), np.float32([kb[p.trainIdx].pt for p in m])


A, B = comp(10), comp(9)
hand = lambda i, y: (Z[f"a{i}"] > 0.9) & (yy < y)
p, q = match(A, B, hand(10, 1060), hand(9, 900))
M, inl = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=6, maxIters=20000)
inl = inl.ravel() > 0
r = np.linalg.norm(p[inl] @ M[:, :2].T + M[:, 2] - q[inl], axis=1)
print(
    "hold->sip matches",
    len(p),
    "inliers",
    inl.sum(),
    "scale",
    np.hypot(M[0, 0], M[1, 0]).round(3),
    "rot",
    np.degrees(np.arctan2(M[1, 0], M[0, 0])).round(1),
    "residual",
    r.mean().round(2),
    r.max().round(1),
)
T, _ = cv2.estimateAffine2D(p[inl], q[inl], ransacReprojThreshold=5)
print("affine", T.round(3).tolist())
w = cv2.warpAffine(B, np.float32(M), (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=(120, 130, 150))
c = (slice(740, 1130), slice(90, 460))
d = np.abs(w - A).mean(-1)
print("hand diff after similarity", d[hand(10, 1060)].mean().round(1))
save("sip.png", cv2.resize(np.hstack([A[c], w[c], np.repeat(d[..., None] * 3, 3, -1)[c]]), None, fx=1.5, fy=1.5))
np.savez(f"{SP}/work/sip.npz", M=M, T=T)
C = load(12)
m12 = (yy < 880) & (xx > 1254 * 0.68) & (np.abs(C - 254).max(-1) > 30)
p, q = match(comp(13), C, hand(13, 880), m12)
M2, inl = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=6, maxIters=20000)
inl = inl.ravel() > 0
print("wave 13->12 inliers", inl.sum(), "rot", np.degrees(np.arctan2(M2[1, 0], M2[0, 0])).round(1), "scale", np.hypot(M2[0, 0], M2[1, 0]).round(3))
R = M2[:, :2]
fix = np.linalg.solve(np.eye(2) - R, M2[:, 2])
print("rotation centre", fix.round(0))
