"""Lens rims: split a narrow band along the frame into skin (face plate), glint (white, on the glasses) and frame edge (dark, on the glasses)."""

from p4_finish import *

LUM = np.float32([0.299, 0.587, 0.114])
WH = np.float32([255, 250, 243])


def rim(i):
    P = dict(np.load(f"{SP}/work/plates3.npz").items())
    G = dict(np.load(f"{SP}/work/glass4.npz").items())
    C = load(i).astype(np.float32)
    p = P[f"c{i}"].astype(np.float32)
    al = P[f"a{i}"]
    fp, fa = G[f"fp{i}"].copy(), G[f"fa{i}"].copy()
    f = front(i).astype(np.uint8)
    lens = ndi.binary_fill_holes(f) & (f == 0)
    lens = cv2.erode(cv2.dilate(lens.astype(np.uint8), el(1)), el(1)) > 0
    lens &= f == 0
    do = cv2.distanceTransform(1 - f, cv2.DIST_L2, 5)
    di = cv2.distanceTransform(f, cv2.DIST_L2, 5)
    band = lens & (do <= 5.5)
    outer = (~lens) & (f == 0) & (do <= 4.6) & (al > 0.98)
    # far side of a turned head: hair and ear seen through (and beside) the lens belong to the face, only the temple itself belongs to the glasses
    Z = ((xx > 832) & (xx < 900) if i == 16 else (xx > 355) & (xx < 422) if i == 17 else np.zeros((H, W), bool)) & (yy > 366) & (yy < 470)
    T = (
        aapoly([(845, 384.5), (855, 379.5), (858.5, 386), (860, 397.5), (855, 401.5), (845.5, 406), (842, 401), (841.5, 388)])
        if i == 16
        else np.zeros((H, W), np.float32)
    )
    tm = cv2.dilate((T > 0.02).astype(np.uint8), el(2)) > 0
    if i in (16, 17):
        inl = lens & (do > 1.5) & Z & ~tm
        wh = np.clip((C.min(-1) - 222) / 22, 0, 1)
        wh = np.where(cv2.dilate((wh > 0.9).astype(np.uint8), el(1)) > 0, wh, 0)
        al = np.where(inl, 1 - wh, al)
        p = np.where((inl & (wh < 0.5))[..., None], C, p)
        o = (~lens) & (f == 0) & (do > 2.2) & Z & (al > 0.98) & ~(np.maximum(G[f"la{i}"], G[f"ra{i}"]) > 0.02)
        p = np.where(o[..., None], C, p)
        core = al > 0.9
        p = np.where((core | ~Z)[..., None], p, nearest_fill(p, core))
        P[f"a{i}"] = al
    deep = lens & (do > 5.5) & (al > 0.98) & ~tm
    p = np.where(deep[..., None], C, p)  # further inside a lens nothing is glasses: take the drawing itself
    side = np.maximum(G[f"la{i}"], G[f"ra{i}"]) > 0.02
    outer &= ~cv2.dilate(side.astype(np.uint8), el(2)).astype(bool)
    skin = lambda q: (q[..., 0] - q[..., 2] > 60) & (q @ LUM > 105)
    # bare skin under band and frame edge, from clean pixels on both sides
    hole = (band | outer | ((f > 0) & (di <= 3.5))) & (al > 0.5)
    src = ~hole & (al > 0.98)
    y0, y1, x0, x1 = 300, 560, 330, 930
    s = (slice(y0, y1), slice(x0, x1))
    S = p.copy()
    S[s] = cv2.inpaint(
        np.where(hole[s][..., None], nearest_fill(p[s], src[s]), p[s]).clip(0, 255).astype(np.uint8), (hole[s]).astype(np.uint8), 4, cv2.INPAINT_NS
    )
    S = np.where((hole & skin(cv2.GaussianBlur(S, (0, 0), 2)))[..., None], cv2.GaussianBlur(S, (0, 0), 1.2), S)
    keep = (
        outer
        & ~cv2.erode(skin(cv2.GaussianBlur(p, (0, 0), 1.5)).astype(np.uint8), el(1)).astype(bool)
        & (cv2.dilate((~skin(cv2.GaussianBlur(p, (0, 0), 1.5)) & (do > 1)).astype(np.uint8), el(2)) > 0)
        & (np.abs(cv2.GaussianBlur(p, (0, 0), 1.5) @ LUM - S @ LUM) > 12)
    )  # hair and brows next to the frame stay as drawn
    S = np.where(keep[..., None], p, S)
    zone = (band | outer) & ~keep
    K = nearest_fill(C, di > 2.2)
    dl = (C - S) @ LUM
    h = np.clip(((C - S) * (WH - S)).sum(-1) / np.maximum(((WH - S) ** 2).sum(-1), 1), 0, 1)
    d = np.clip(((S - C) * (S - K)).sum(-1) / np.maximum(((S - K) ** 2).sum(-1), 1), 0, 1)
    fade = np.clip((5.5 - do) / 2, 0, 1) * np.where(lens, 1, np.clip((4.6 - do) / 1.2, 0, 1))
    ah = np.where(dl > 2, h, 0) * fade
    ad = np.where(dl < -2, d, 0) * fade
    a = np.maximum(ah, ad)
    c = np.where((ah > ad)[..., None], WH, K)
    fp = np.where(zone[..., None], c * a[..., None], fp)
    fa = np.where(zone, a, fa)
    far = lens & (do > 5.5)
    fp[far] = 0
    fa = np.where(far, 0, fa)
    zz = Z & ((~lens) & (do > 4.6))
    fp[zz] = 0
    fa = np.where(zz, 0, fa)
    fp = fp * (1 - T[..., None])
    fa = fa * (1 - T)
    # the soft contact shadow below the frame: no crumbs
    sh = (~lens) & (f == 0) & (do > 4.6) & ~side
    q = cv2.medianBlur((fa * 255).astype(np.uint8), 5).astype(np.float32) / 255
    sm = np.where(q > 0.03, cv2.GaussianBlur(np.minimum(fa, q + 0.05), (0, 0), 1.0), 0)
    r = np.where(fa > 0.02, sm / np.maximum(fa, 0.02), 0)
    r = np.clip(r, 0, 1)
    fp = np.where(sh[..., None], fp * r[..., None], fp)
    fa = np.where(sh, fa * r, fa)
    v = S * al[..., None] + 254 * (1 - al[..., None])
    for k in "lr":
        v = over(G[f"{k}p{i}"], G[f"{k}a{i}"], v)
    v = over(fp.astype(np.float32), fa.astype(np.float32), v)
    m = (do < 14) & (al > 0.98)
    e = np.abs(v - C).max(-1)[m]
    return S.clip(0, 255), al.astype(np.float32), fp.astype(np.float32), fa.astype(np.float32), v, (e.mean().round(2), (e > 25).mean().round(4)), T


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ids = (13, 16, 17, 15, 14)
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(rim, ids)))
    P = dict(np.load(f"{SP}/work/plates3.npz").items())
    G = dict(np.load(f"{SP}/work/glass4.npz").items())
    for i in ids:
        P[f"c{i}"] = np.round(R[i][0]).astype(P[f"c{i}"].dtype)
        P[f"a{i}"] = R[i][1]
        G[f"fp{i}"], G[f"fa{i}"] = R[i][2], R[i][3]
        print(i, "near frame: mean error, share >25", R[i][5])
    np.savez_compressed(f"{SP}/work/temple.npz", a=R[16][6], c=load(16))
    np.savez_compressed(f"{SP}/work/plates4.npz", **P)
    np.savez_compressed(f"{SP}/work/glass5.npz", **G)
    v = []
    for i, (x, y) in {13: (395, 350), 16: (440, 350), 17: (395, 350), 15: (395, 300)}.items():
        c = (slice(y, y + 150), slice(x, x + 215))
        g = over(R[i][2], R[i][3], np.float32([70, 160, 110]))
        v.append(np.hstack([R[i][4][c], load(i)[c], g[c], R[i][0][c]]))
    save("rim.png", cv2.resize(np.vstack(v), None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC))
