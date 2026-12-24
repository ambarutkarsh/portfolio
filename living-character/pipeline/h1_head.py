"""Cut the head (hair, face, ears, beard, glasses) out of every pose. Also recover the soft chin shadow."""

from common import *
from s2_neck import lum, beardline

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
ss = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
bl = dict(np.load(f"{SP}/work/body_layer.npz").items())
BW = over(bl["pm"], bl["a"], 254.0)
BA = bl["a"]
XL, XRT = 471.0, 781.7


def jaw(i, a):
    b = beardline(a)
    xs = np.array(sorted(b))
    ys = np.array([b[x] if b[x] is not None else np.nan for x in xs], np.float32)
    if i in (9, 11):  # hand/cup in front of the beard: borrow the base jaw, shifted
        b0 = beardline(load(13))
        y0 = np.array([b0[x] for x in xs], np.float32)
        ys = np.where(xs > 660, ys, np.nan)
        ok = ~np.isnan(ys)
        ys = np.where(ok, ys, y0 + np.nanmedian((ys - y0)[ok & (xs > 690)]))
    ys = ndi.median_filter(ys, 9)
    ys = ndi.gaussian_filter1d(ys, 3)
    l = np.interp(np.arange(W), xs, ys)
    l[: xs[0]] = ys[0] - (xs[0] - np.arange(xs[0])) * 1.45
    l[xs[-1] :] = ys[-1] - (np.arange(xs[-1], W) - xs[-1]) * 1.45
    return l


def shadow(i, a, line):
    """ratio image/body on the visible neck: the contact shadow the jaw throws"""
    vis = (
        (yy > line[None] + 16)
        & (xx > XL + 8)
        & (xx < np.minimum(XRT + np.maximum(yy - 668, 0) * 0.088, 788.5) - 7)
        & (yy < 928 - abs(xx - 630) * 1.05)
        & (yy < 900)
    )
    vis &= (a[..., 0] > 120) & (a[..., 2] < 170)
    r = np.where(vis, lum(a) / np.maximum(lum(BW), 1), 1)
    # smooth, normalised
    w = vis.astype(np.float32)
    rs = cv2.GaussianBlur(r * w, (0, 0), 5) / np.maximum(cv2.GaussianBlur(w, (0, 0), 5), 1e-3)
    rs = nearest_fill(np.where(vis, rs, 1)[..., None].astype(np.float32), vis)[..., 0]
    return np.clip(cv2.GaussianBlur(rs, (0, 0), 4), 0.45, 1.06), vis


def cut(i):
    a = load(i)
    line = jaw(i, a)
    S, vis = shadow(i, a, line)
    neck = (BA > 0.5) & (xx > XL - 1) & (xx < np.minimum(XRT + np.maximum(yy - 668, 0) * 0.088, 788.5) + 1) & (yy < 930)
    B = BW * np.where(neck, cv2.GaussianBlur(np.where(neck, S, 1).astype(np.float32), (0, 0), 1), 1)[..., None]
    d = np.abs(a - B).max(-1)
    lower = line[None]  # nothing of the head lives below the jaw line + strands
    off = cv2.dilate((BA > 0.02).astype(np.uint8), np.ones((5, 5))) == 0  # outside the shirt there is only paper
    fg = (d > 26) & ((yy < lower + 13) | off) & (yy < 860)
    if i == 13:
        fg &= ~((xx > 850) & (yy > 596))  # waving hand
    if i == 10:
        fg &= ~((xx < 430) & (yy > 600))
    if i == 8:
        fg &= ~((xx < 425) & (yy > 640))
    fg = ndi.binary_opening(fg, iterations=1)
    lab, n = ndi.label(fg)
    fg = lab == lab[380, 640]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    cl = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    fg |= cl & (yy > 640) & (yy < lower - 3) & ~off  # beard in front of the dark inside of the collar
    fg = ndi.binary_fill_holes(fg)
    solid = ndi.binary_erosion(fg, iterations=4)
    # along the jaw only real beard is solid; stray hairs are solved as partial coverage
    solid &= (yy < lower - 5) | (d > 90) | off
    solid = ndi.binary_opening(solid, iterations=1) | (ndi.binary_erosion(fg, iterations=7) & ((yy < lower - 5) | off))
    maybe = ndi.binary_dilation(fg, iterations=4) & ~solid
    pm, al = matte_known_bg(a, B, solid, maybe, 1.2)
    al[al < 0.05] = 0
    # crispen a little: the outline is a hard rendered edge, not hair wisps
    e = (yy < lower - 30) | off
    al2 = np.clip((al - 0.08) / 0.86, 0, 1)
    al = np.where(e, al2, al)
    core = ndi.binary_erosion(al > 0.97, iterations=1)
    E = nearest_fill(a, core)
    E = np.where(core[..., None], a, E)
    F = np.where((al > 0.97)[..., None], a, np.where(al[..., None] > 0.02, 0.35 * np.clip(pm / np.maximum(al[..., None], 0.02), 0, 255) + 0.65 * E, E))
    return F.astype(np.float32), al.astype(np.float32), S.astype(np.float32), line.astype(np.float32), vis


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ids = [13, 14, 16, 17, 7, 8, 18]
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(cut, ids)))
    for i, (F, al, S, l, v) in R.items():
        np.savez_compressed(f"{SP}/work/head_{i}.npz", F=F.astype(np.uint8), a=al, S=S, line=l)
    t = []
    for i in (13, 14, 16, 17):
        F, al, *_ = R[i]
        t.append(over(F * al[..., None], al, (24, 26, 32))[5:850, 320:940])
    save("heads_dark.png", cv2.resize(np.hstack(t), None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA))
