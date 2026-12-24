"""Split the glasses layer: frame front (with rim light + shadow) and the two side arms, extended under the hinge."""

from common import *
from m3_head import GF, el
from marks import AP

Z = dict(np.load(f"{SP}/work/glass.npz").items())
out = {}
KEEP = {13: (), 16: (1, 2), 17: (0, 2), 15: (), 14: ()}  # arm fragments seen through / behind the frame stay with the frame picture
for i in (13, 16, 17, 15, 14):
    pm, al = Z[f"p{i}"], Z[f"a{i}"]
    f = GF["front13"].astype(np.float32)
    f = f if i == 13 else cv2.warpPerspective(f, GF[f"H{i}"], (W, H))
    C = load(i) if i != 15 else load(15)
    # keep the true frame edge: anything navy & solid right next to the registered front is frame
    fm = cv2.dilate((f > 0.5).astype(np.uint8), el(1))
    fs = cv2.GaussianBlur(fm.astype(np.float32), (0, 0), 0.7)
    arm = np.zeros((H, W), np.uint8)
    side = [np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)]
    for k, q in enumerate(AP[i]):
        if k in KEEP[i]:
            continue
        cv2.fillPoly(arm, [np.int32(q)], 1)
        cv2.fillPoly(side[0 if np.mean([p[0] for p in q]) < np.nonzero((f > 0.5).any(0))[0].mean() else 1], [np.int32(q)], 1)
    m = np.where(cv2.dilate(arm, el(3)) > 0, fs, 1)
    out[f"fp{i}"] = pm * m[..., None]
    out[f"fa{i}"] = al * m
    for s, n in enumerate("lr"):
        a = side[s]
        vis = (a > 0) & (fm == 0) & (al > 0.35)
        vis = cv2.morphologyEx(vis.astype(np.uint8), cv2.MORPH_OPEN, el(2))
        lab, n_ = ndi.label(vis)
        vis = (lab == (1 + int(np.argmax(ndi.sum(vis, lab, range(1, n_ + 1)))))) if n_ else vis > 0
        if not vis.any():
            out[f"{n}p{i}"] = np.zeros_like(pm)
            out[f"{n}a{i}"] = np.zeros_like(al)
            continue
        e = al * cv2.GaussianBlur(cv2.dilate(vis.astype(np.uint8), el(1)).astype(np.float32), (0, 0), 0.6) * (fm == 0)
        core = vis & (al > 0.9)
        ext = (cv2.dilate(vis.astype(np.uint8), np.ones((5, 23), np.uint8) if i in (13, 16, 17) else np.ones((23, 5), np.uint8)) > 0) & (
            fm > 0
        )  # continue under the hinge
        F = nearest_fill(np.where((al > 0.02)[..., None], pm / np.maximum(al, 0.02)[..., None], 0), core)
        A = np.where(ext, 1.0, e).astype(np.float32)
        out[f"{n}p{i}"] = (np.where(vis[..., None], np.where((al > 0.02)[..., None], pm / np.maximum(al, 0.02)[..., None], F), F) * A[..., None]).astype(
            np.float32
        )
        out[f"{n}a{i}"] = A
np.savez_compressed(f"{SP}/work/glass3.npz", **{k: v.astype(np.float32) for k, v in out.items()})
o = {13: (0, 0), 16: (50, 0), 17: (-40, 0), 15: (0, -40), 14: (0, 55)}
t = []
bg = np.float32((120, 200, 160))
for i in (13, 16, 17, 15, 14):
    v = np.full((H, W, 3), bg, np.float32)
    for n in "lr":
        v = v * (1 - out[f"{n}a{i}"][..., None]) + out[f"{n}p{i}"]
    t.append(v[330 + o[i][1] : 480 + o[i][1], 350 + o[i][0] : 910 + o[i][0]])
    v = np.full((H, W, 3), bg, np.float32)
    v = v * (1 - out[f"fa{i}"][..., None]) + out[f"fp{i}"]
    t.append(v[330 + o[i][1] : 480 + o[i][1], 350 + o[i][0] : 910 + o[i][0]])
save("arms.png", np.vstack([np.hstack(t[k : k + 2]) for k in range(0, 10, 2)]))
