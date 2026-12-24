"""Mouth shapes: how the lower face moves from the resting drawing to every mouth drawing, plus a feathered mouth picture for each."""

from common import *
from mesh import *
from m2_flow import dis, gray, warp
from m3_head import el
from h1_head import jaw

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
# corner L, corner R, upper lip top (quarter, centre, quarter), lip gap (upper edge, lower edge), lower lip bottom (quarter, centre, quarter), goatee top
LM = {
    13: [
        (535.8, 560.5),
        (723.6, 559.8),
        (579.7, 556),
        (624.5, 557.4),
        (670.6, 555),
        (624.5, 572.6),
        (624.5, 572.6),
        (579.7, 587.7),
        (624.5, 595.3),
        (670.6, 587.7),
        (624.5, 603),
    ],
    18: [(541.2, 563.5), (714, 564), (579, 559.8), (624, 557.4), (670, 559.2), (624, 571), (624, 584.7), (579, 587.7), (624, 596.2), (670, 587.7), (624, 603)],
    4: [
        (543.3, 570.5),
        (710, 570.5),
        (579.7, 562.3),
        (624.5, 560.5),
        (670.6, 560.5),
        (624.5, 574.4),
        (624.5, 597.7),
        (579.7, 614.4),
        (624.5, 619.8),
        (670.6, 614.4),
        (624.5, 625),
    ],
    6: [(536.7, 559), (718.5, 559), (579, 556.2), (624, 556.8), (670, 556.2), (624, 569), (624, 590.8), (579, 606.8), (624, 612.9), (670, 606.8), (624, 617.4)],
    3: [
        (546.4, 565.3),
        (708.5, 566),
        (579.7, 556.2),
        (624.5, 553.8),
        (670.6, 554.7),
        (624.5, 568.3),
        (624.5, 598.6),
        (579.7, 613.8),
        (624.5, 620.5),
        (670.6, 613.8),
        (624.5, 626),
    ],
    5: [
        (538.2, 562.3),
        (715.5, 563.2),
        (579, 556.2),
        (624, 556.2),
        (670, 556.2),
        (624, 567.7),
        (624, 608.3),
        (579, 624.4),
        (624, 631.4),
        (670, 624.4),
        (624, 636.5),
    ],
    2: [
        (558.5, 575.3),
        (693.3, 575.3),
        (590, 563.2),
        (624.5, 555.6),
        (655.3, 561.7),
        (624.5, 573.8),
        (624.5, 594.4),
        (590, 616.2),
        (624.5, 626.2),
        (655.3, 616.8),
        (624.5, 626.8),
    ],
    1: [
        (568.5, 579.8),
        (679, 580.8),
        (594.4, 563.2),
        (623, 560.2),
        (647.8, 563.2),
        (623, 576.8),
        (623, 586.5),
        (594.4, 604),
        (623, 611.7),
        (647.8, 604),
        (623, 613.8),
    ],
    19: [
        (564.5, 576.8),
        (688.2, 576.8),
        (593.4, 562.6),
        (623.3, 559.5),
        (653.3, 561),
        (623.3, 585.3),
        (623.3, 585.3),
        (593.4, 609.5),
        (623.3, 619.2),
        (653.3, 609.5),
        (623.3, 620.2),
    ],
    7: [(574.5, 595), (671.5, 595), (597.2, 571.7), (623, 567.7), (644, 570), (623, 591.4), (623, 605), (597.2, 629.2), (623, 636.8), (644, 629.2), (623, 637)],
}
IDS = (18, 6, 5, 4, 3, 2, 1, 19, 7)
ZONE = lambda x, y: np.clip((y - 503) / 22, 0, 1) * np.clip((x - 424) / 40, 0, 1) * np.clip((828 - x) / 40, 0, 1)  # what a mouth can move at all


def solve(v):
    a, b = load(13), load(v)
    L0, L1 = np.float32(LM[13]), np.float32(LM[v])
    L1 = L1.copy()
    mid = (L1[5] + L1[6]) / 2
    L1[5] = L1[6] = mid
    j0, j1 = jaw(13, a), jaw(v, b)
    # first guess: landmarks + jaw line, thin-plate like
    xs = np.arange(490, 770, 20)
    J = np.stack([xs, j0[xs]], 1).astype(np.float32)
    JD = np.stack([np.zeros(len(xs)), (j1 - j0)[xs]], 1).astype(np.float32)
    top = np.float32([(x, y) for x in range(330, 930, 40) for y in (380, 430, 470, 495)])
    side = np.float32([(x, y) for y in range(500, 660, 20) for x in (405, 425, 828, 848)])
    HP = np.r_[L0, J, top, side]
    HD = np.r_[L1 - L0, JD, top * 0, side * 0]
    hw = np.r_[np.full(11, 60.0), np.full(len(J), 30.0), np.full(len(top) + len(side), 20.0)]
    X = fit(HP.astype(float), HD.astype(float), np.full(len(HP), 1.0), bend=8.0, hard=(HP.astype(float), HD.astype(float), hw))
    from p1_plates import dense

    inner = np.zeros((H, W), np.uint8)
    q = np.float32([L0[0], L0[2], L0[3], L0[4], L0[1], L0[9], L0[8], L0[7]])
    cv2.fillPoly(inner, [np.int32(q)], 1)
    inner = cv2.dilate(inner, el(7)) > 0  # lips: landmarks only
    ok = (yy > 505) & (yy < j0[None] - 4) & (xx > 440) & (xx < 815) & ~inner
    g0 = gray(a)
    for s in (9, 6):
        Dn = dense(X)
        f = dis(g0, gray(warp(b, Dn)), finest=1)
        m = np.linalg.norm(f, axis=2, keepdims=True)
        f *= np.minimum(1, 8 / np.maximum(m, 1e-3))
        w = ok.astype(np.float32)
        fs = cv2.GaussianBlur(f * w[..., None], (0, 0), s) / (cv2.GaussianBlur(w, (0, 0), s) + 0.05)[..., None]
        T = Dn + fs
        py, px = np.nonzero(ok & ((xx.astype(int) % 6 == 0) & (yy.astype(int) % 6 == 0)))
        P = np.stack([px, py], 1).astype(float)
        d = T[py, px].astype(float)
        X = fit(P, d, np.full(len(P), 3.0), bend=120.0, hard=(HP.astype(float), HD.astype(float), hw))
    X = X * ZONE(VX, VY)[..., None]
    Jm = jac(np.stack([VX, VY], -1) + X)
    e0 = np.abs(a - b).mean(-1)[ok].mean()
    e1 = np.abs(warp(b, dense(X)) - a).mean(-1)[ok].mean()
    return X.astype(np.float32), float(Jm.min()), e0, e1, float((j1 - j0)[600:650].mean())


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(IDS, ex.map(solve, IDS)))
    for v in IDS:
        print(v, "min cell", round(R[v][1], 2), "beard diff", round(R[v][2], 1), "->", round(R[v][3], 1), "jaw drop", round(R[v][4], 1))
    np.savez_compressed(f"{SP}/work/mouth.npz", **{str(v): R[v][0] for v in IDS})
