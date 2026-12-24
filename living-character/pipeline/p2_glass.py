"""Glasses as their own premultiplied layer in every pose (frame, side arms, rim highlight, contact shadow)."""

from common import *
from m3_head import headcomp, el, GF
from marks import AP
from e1_eyes import C0, C1

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def layer(i):
    Z = np.load(f"{SP}/work/plates.npz")
    P, pa = Z[f"c{i}"].astype(np.float32), Z[f"a{i}"]
    B = P * pa[..., None] + 254 * (1 - pa[..., None])
    C = headcomp(i)[0] if i == 15 else load(i)
    f = GF["front13"].astype(np.float32)
    f = f if i == 13 else cv2.warpPerspective(f, GF[f"H{i}"], (W, H))
    f = (f > 0.5).astype(np.uint8)
    arms = np.zeros((H, W), np.uint8)
    for q in AP[i]:
        cv2.fillPoly(arms, [np.int32(q)], 1)
    d = np.abs(C - B).max(-1)
    near = cv2.dilate(f, el(2 if i == 13 else 4)) | arms
    q = cv2.GaussianBlur(C, (0, 0), 0.7)
    brown = (
        (q[..., 2] - q[..., 0] < -7) & ((q @ np.float32([0.299, 0.587, 0.114])) < 115) & (cv2.erode(f, el(1)) == 0) & (cv2.erode(arms, el(1)) == 0)
    )  # brow and hair strands
    brown |= (arms > 0) & (f == 0) & (q[..., 0] - q[..., 2] > 70) & ((q @ np.float32([0.299, 0.587, 0.114])) > 118)  # the top of the ear is not glasses
    seg = (d > 42) & (near > 0) & ~((C.min(-1) > 200) & (d < 120)) & ~brown  # the pale rim line is handled as a highlight
    L = C @ np.float32([0.299, 0.587, 0.114])
    seg &= (L < 175) | (cv2.erode(f, el(2)) > 0)
    seg |= cv2.erode(f, el(3)) > 0
    seg |= (cv2.erode(arms, el(2)) > 0) & (d > 14)
    seg = cv2.morphologyEx(seg.astype(np.uint8), cv2.MORPH_CLOSE, el(3))
    seg = cv2.morphologyEx(seg, cv2.MORPH_OPEN, el(1)) > 0
    lab, n = ndi.label(seg)
    if n:
        sz = ndi.sum(seg, lab, range(1, n + 1))
        seg = np.isin(lab, 1 + np.nonzero(sz > 60)[0])
    solid = ndi.binary_erosion(seg, iterations=1)
    F = nearest_fill(C, solid)
    D = B - F
    an = np.clip(((B - C) * D).sum(-1) / np.maximum((D * D).sum(-1), 1), 0, 1)
    am = np.maximum((B - C) / np.maximum(B, 1), (C - B) / np.maximum(255 - B, 1)).max(-1).clip(0, 1)  # least alpha that reproduces the drawing exactly
    am = np.where(d < 5, 0, am * np.clip((d - 5) / 6, 0, 1))
    band = cv2.dilate(seg.astype(np.uint8), el(2)) > 0
    fr = (f > 0) | (seg & (cv2.dilate(f, el(4)) > 0))
    dist = cv2.distanceTransform((~fr).astype(np.uint8), cv2.DIST_L2, 5)
    r = np.nonzero(f.any(1))[0]
    t = (yy - r[0]) / (r[-1] - r[0])
    reach = np.where(t > 0.42, 13.0, 5.0)  # contact shadow: under the rims and along the nose only
    ws = np.clip((reach - dist) / 5, 0, 1)
    lu = B @ np.float32([0.299, 0.587, 0.114])
    skin = cv2.erode(((lu > 118) & (B[..., 0] - B[..., 2] > 45)).astype(np.uint8), el(1)) > 0
    ws = cv2.GaussianBlur((ws * skin * (cv2.dilate(arms, el(3)) == 0)).astype(np.float32), (0, 0), 1.5)
    dark = np.clip((B - C) / np.maximum(B, 1), 0, 1).max(-1)
    hi = ((C - B) / np.maximum(255 - B, 1)).min(-1).clip(0, 1)
    sh = cv2.GaussianBlur(np.where((lu > 118), np.minimum(dark, 0.55), 0).astype(np.float32), (0, 0), 1.6) * ws  # smooth shadow
    rim = np.where((dist < 7) & (t > 0.1), np.clip(hi * 1.12 - 0.012, 0, 1), 0)  # crisp highlight on the lens edge
    for c in (C0[i], C1[i]):
        e = ((xx - c[0]) / 52) ** 2 + ((yy - c[1] + 2) / 25) ** 2
        k = np.clip((e - 1) * 3, 0, 1)
        sh = sh * k
        rim = rim * k
    edge = np.where(band, an, 0)
    al = np.where(solid, 1, np.maximum(edge, np.maximum(sh, rim))).astype(np.float32)
    al[al < 0.012] = 0
    # premultiplied colour: exact where glass is, a dark warm tint for the shadow, white for the rim light
    ex = np.clip(C - (1 - al[..., None]) * B, 0, 255 * al[..., None])
    pm = np.where(solid[..., None], C, ex)
    only = (~band) & (rim < sh)
    pm = np.where(only[..., None], cv2.GaussianBlur(ex, (0, 0), 1.6), pm)
    pm = np.clip(pm, 0, 255 * al[..., None])
    # whatever is left over belongs to the face: put it back into the plate so that plate+glasses == drawing
    B2 = (C - pm) / np.maximum(1 - al, 0.12)[..., None]
    k = np.clip((0.75 - al) / 0.35, 0, 1)[..., None]
    head = pa > 0.98
    df = np.clip(np.where((al > 0.02)[..., None], B2, C) - B, -60, 60)
    w = (k[..., 0] * head).astype(np.float32)
    lo = (
        cv2.GaussianBlur(df * w[..., None], (0, 0), 4) / np.maximum(cv2.GaussianBlur(w, (0, 0), 4), 0.05)[..., None]
    )  # skin: only the smooth part, no ghost lines
    sk = cv2.GaussianBlur(((dist < 18) & skin & (cv2.dilate(arms, el(2)) == 0)).astype(np.float32), (0, 0), 2)[..., None]
    P2 = np.where(head[..., None], B + (lo * sk + df * (1 - sk)) * k, P)
    return pm.astype(np.float32), al.astype(np.float32), np.clip(P2, 0, 255).astype(np.float32)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ids = [13, 16, 17, 15, 14]
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(layer, ids)))
    np.savez_compressed(f"{SP}/work/glass.npz", **{f"p{i}": R[i][0].astype(np.float32) for i in ids}, **{f"a{i}": R[i][1] for i in ids})
    Z = np.load(f"{SP}/work/plates.npz")
    np.savez_compressed(f"{SP}/work/plates2.npz", **{f"c{i}": R[i][2].astype(np.uint8) for i in ids}, **{f"a{i}": Z[f"a{i}"] for i in ids})
    o = {13: (0, 0), 16: (50, 0), 17: (-40, 0), 15: (0, -40), 14: (0, 55)}
    t = []
    for bg in ((120, 200, 160),):
        for i in ids:
            v = over(R[i][0], R[i][1], np.float32(bg))
            t.append(v[330 + o[i][1] : 530 + o[i][1], 350 + o[i][0] : 910 + o[i][0]])
    Z = np.load(f"{SP}/work/plates2.npz")
    B = Z["c13"] * Z["a13"][..., None] + 254 * (1 - Z["a13"][..., None])
    rec = over(R[13][0], R[13][1], B)
    err = np.abs(rec - load(13))
    m = Z["a13"] > 0.98
    print("rest pose reconstruction error (mean,max) inside head:", err[m].mean().round(3), err[m].max().round(1))
    t.append(np.clip(err * 8, 0, 255)[330:530, 350:910])
    save("glass.png", np.vstack([np.hstack(t[k : k + 2]) for k in (0, 2, 4)]))
    t = [
        (Z[f"c{i}"] * Z[f"a{i}"][..., None] + np.float32([24, 26, 32]) * (1 - Z[f"a{i}"][..., None]))[
            310 + o[i][1] : 530 + o[i][1], 350 + o[i][0] : 910 + o[i][0]
        ]
        for i in ids
    ]
    save("plates.png", np.vstack([np.hstack(t[:2]), np.hstack(t[2:4]), np.hstack([t[4], t[0]])]))
