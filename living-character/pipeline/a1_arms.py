"""Cut the arms (hand, prop, sleeve) out of the drawings: traced outline -> snapped to the drawn edge -> soft matte + clean colours."""

from common import *
from m3_head import el
import warnings

warnings.filterwarnings("ignore")
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
bl = dict(np.load(f"{SP}/work/body_layer.npz").items())
BW = over(bl["pm"], bl["a"], 254.0)
BA = bl["a"]
E = W - 1
PTS = {
    13: [
        (1048.3, E, 1),
        (1040, 1222, 1),
        (1032.2, 1189, 1),
        (1025.3, 1158, 1),
        (1021.7, 1128, 1),
        (1019.7, 1107, 1),
        (1008.6, 1080.5, 1),
        (1004.4, 1061, 1),
        (1003.9, 1042, 1),
        (1005.8, 1019, 1),
        (1000, 1000, 1),
        (992, 963, 1),
        (981, 915),
        (989, 895),
        (976, 850),
        (962, 838),
        (925, 800),
        (900, 765),
        (880, 715),
        (858, 665),
        (851, 640),
        (858, 622),
        (876, 619),
        (895, 628),
        (915, 650),
        (932, 680),
        (943, 700),
        (955, 660),
        (956, 600),
        (959, 520),
        (966, 475),
        (980, 465),
        (999, 467),
        (1006, 490),
        (1005, 560),
        (1010, 612),
        (1020, 560),
        (1028, 480),
        (1035, 450),
        (1050, 440),
        (1068, 443),
        (1076, 462),
        (1068, 540),
        (1061, 615),
        (1075, 570),
        (1088, 505),
        (1098, 475),
        (1112, 466),
        (1130, 474),
        (1134, 495),
        (1122, 560),
        (1103, 643),
        (1125, 585),
        (1140, 545),
        (1160, 529),
        (1180, 536),
        (1184, 555),
        (1168, 610),
        (1148, 665),
        (1138, 720),
        (1132, 770),
        (1118, 805),
        (1114, 830),
        (1121, 856),
        (1138, 860),
        (1168, 919),
        (1179, 974),
        (1190, 986),
        (1209, 1015),
        (1213, 1037),
        (E, 1125),
        (E, E),
    ],
    10: [
        (244.7, 774),
        (250, 796.5),
        (254, 814),
        (217.6, 814),
        (188, 826),
        (154, 854),
        (143, 879),
        (141, 902),
        (128, 926),
        (127, 940.6),
        (134, 967),
        (139, 1002),
        (141, 1033),
        (124.7, 1044.7),
        (117.6, 1058),
        (100, 1099),
        (70.6, 1149.4),
        (58.8, 1170),
        (29.4, 1193.5),
        (5.9, 1231.8),
        (0, 1240.6),
        (0, E),
        (228, E),
        (230.6, 1226),
        (247, 1173),
        (264.7, 1131.8),
        (265.9, 1120),
        (261.8, 1103.5),
        (273.5, 1084.7),
        (275.3, 1049.4),
        (288, 1036.5),
        (305.9, 1031.8),
        (341, 1020),
        (353, 1005),
        (353, 989.4),
        (360, 978.8),
        (365.9, 973),
        (388, 967),
        (395, 955),
        (395.9, 943.5),
        (408.8, 908),
        (420.6, 855),
        (432, 802),
        (439.4, 790.6),
        (440, 774),
        (423.5, 764),
        (382, 755),
        (341, 753),
        (294, 756.5),
        (258.8, 764.7),
    ],
    8: [
        (187, 708.8),
        (191, 694),
        (205.9, 676.5),
        (347, 673.5),
        (370.6, 682.4),
        (385, 703),
        (411.8, 808.8),
        (424.7, 885.3),
        (435, 900),
        (439, 914.7),
        (436.5, 932),
        (441, 956),
        (458.8, 970.6),
        (460.6, 988),
        (453, 1001.8),
        (441, 1026.5),
        (429, 1035),
        (411.8, 1038),
        (410.6, 1053),
        (400, 1064.7),
        (353, 1082),
        (305.9, 1100),
        (303, 1120.6),
        (288, 1141),
        (276.4, 1148, 1),
        (277.8, 1160.6, 1),
        (272.2, 1177, 1),
        (258.3, 1207.8, 1),
        (245.8, 1238, 1),
        (238.9, E, 1),
        (11, E, 1),
        (20, 1245.8, 1),
        (29.7, 1236, 1),
        (39.4, 1222, 1),
        (47.8, 1205.6, 1),
        (56, 1190, 1),
        (67.2, 1180.6, 1),
        (76.9, 1175, 1),
        (79.7, 1162.5, 1),
        (86.7, 1152.8, 1),
        (100.6, 1130.6, 1),
        (114.4, 1104, 1),
        (122.8, 1086, 1),
        (131, 1075, 1),
        (147, 1066.5),
        (151.8, 1056),
        (150, 1003),
        (153, 944),
        (167.6, 897),
        (205.9, 844),
        (211.8, 820.6),
        (197, 756),
        (188, 720.6),
    ],
    9: [
        (420.7, 604.8),
        (426, 629),
        (386, 625.5),
        (365.5, 632.4),
        (338, 649.7),
        (303.4, 673.8),
        (289.7, 711.7),
        (275.9, 732.4),
        (272.4, 760),
        (264, 835.9),
        (256.6, 858),
        (238, 858.6),
        (224, 870.3),
        (200, 904.8, 1),
        (169, 953, 1),
        (169, 966, 1),
        (152, 987, 1),
        (143, 1000, 1),
        (133, 1016.7, 1),
        (119.4, 1029, 1),
        (108.3, 1043, 1),
        (100.6, 1059.7, 1),
        (99.4, 1071.7, 1),
        (91.7, 1079, 1),
        (79, 1086, 1),
        (65.3, 1100, 1),
        (55.6, 1113.9, 1),
        (48.6, 1129, 1),
        (36, 1147, 1),
        (23.6, 1163.9, 1),
        (12.5, 1182, 1),
        (0, 1203, 1),
        (0, E, 1),
        (240, E, 1),
        (266, 1183.9, 1),
        (285.6, 1143.9, 1),
        (299.4, 1118.9, 1),
        (309.2, 1094, 1),
        (317.5, 1066, 1),
        (320.3, 1056.4, 1),
        (327.2, 1049.4, 1),
        (332.8, 1032.8, 1),
        (346.7, 1002, 1),
        (357.8, 980, 1),
        (366, 960.6, 1),
        (367, 946.7, 1),
        (362, 934, 1),
        (355, 932.4),
        (375.9, 918.6),
        (393, 898),
        (396.6, 870),
        (413.8, 849.7),
        (469, 839),
        (507, 830),
        (513.8, 815),
        (510, 801),
        (544.8, 798),
        (551.7, 780.7),
        (572.4, 718.6),
        (598.6, 642.8),
        (610, 615),
        (607, 604.8),
        (565.5, 594.5),
        (482.8, 589),
        (434.5, 591),
    ],
    11: [
        (585.9, 657),
        (589.5, 670),
        (584, 686),
        (569, 701),
        (545, 713),
        (528, 728),
        (533.5, 734),
        (534, 746),
        (532, 760),
        (545, 763),
        (556.5, 772),
        (562.5, 792),
        (564, 807),
        (574, 821.8),
        (575, 845),
        (580, 868.8),
        (578, 892),
        (571, 910),
        (565, 927.6),
        (541.8, 942),
        (521, 939),
        (515, 927.6),
        (506, 957),
        (483, 992),
        (459, 1018.8),
        (441.8, 1028.8),
        (428, 1055, 1),
        (439.7, 1071.7, 1),
        (436, 1085.6, 1),
        (416.7, 1124.4, 1),
        (400, 1156.4, 1),
        (391.7, 1177.2, 1),
        (387.5, 1180, 1),
        (380.6, 1202, 1),
        (369.4, 1227, 1),
        (359.7, E, 1),
        (92, E, 1),
        (139.6, 1199, 1),
        (155.7, 1178.6, 1),
        (177, 1150, 1),
        (191.4, 1128.6, 1),
        (198.6, 1112.5, 1),
        (209.3, 1100, 1),
        (220, 1085.7, 1),
        (236, 1076.8, 1),
        (239.6, 1067.9, 1),
        (262.9, 1032, 1),
        (284.3, 1000, 1),
        (297.6, 983.5),
        (306.5, 979.4),
        (317, 983.5),
        (335.9, 951),
        (350.6, 898),
        (362, 857),
        (380, 801),
        (388.8, 780.6),
        (406.5, 765.9),
        (441.8, 727.6),
        (468, 702),
        (506.5, 680.6),
        (550.6, 654),
        (571, 648.8),
    ],
}


def edges(a):
    g = cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    g[..., 0] = cv2.createCLAHE(2.5, (12, 12)).apply(g[..., 0])
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.1)
    return np.sqrt(sum(cv2.Sobel(g[..., c], 5, 1, 0) ** 2 + cv2.Sobel(g[..., c], 5, 0, 1) ** 2 for c in range(3)))


def livewire(a, pts, rad=5):
    """cheapest path along strong edges between the traced points (Dijkstra in a corridor around each segment)"""
    from skimage.graph import route_through_array

    G = edges(a)
    n = np.percentile(G, 97)
    cost = 1 / (0.03 + np.clip(G / n, 0, 1))
    P = []
    soft = [len(p) > 2 for p in pts]
    raw = np.float64([p[:2] for p in pts])
    N = len(pts)
    for x, y, *z in pts:
        x, y = int(round(x)), int(round(y))
        if x <= 0 or y >= E or x >= E or z:
            P.append((x, y))
            continue
        y0, y1, x0, x1 = max(y - rad, 0), min(y + rad + 1, H), max(x - rad, 0), min(x + rad + 1, W)
        w = G[y0:y1, x0:x1] * np.exp(-((yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2) / (2 * (rad * 0.55) ** 2))
        j = np.unravel_index(np.argmax(w), w.shape)
        P.append((x0 + j[1], y0 + j[0]))
    out = []
    for k in range(len(P)):
        p, q = P[k], P[(k + 1) % len(P)]
        if soft[k] and soft[(k + 1) % N]:  # Catmull-Rom through the traced points
            a_, b_ = raw[k], raw[(k + 1) % N]
            m0 = (b_ - raw[k - 1]) / 2 if soft[k - 1] and not (raw[k - 1][1] >= E and a_[1] >= E) else b_ - a_
            n2 = raw[(k + 2) % N]
            m1 = (n2 - a_) / 2 if soft[(k + 2) % N] and not (n2[1] >= E and b_[1] >= E) else b_ - a_
            n = max(int(np.hypot(*(b_ - a_))), 1)
            u = np.arange(n)[:, None] / n
            out += [tuple(r) for r in (2 * u**3 - 3 * u**2 + 1) * a_ + (u**3 - 2 * u**2 + u) * m0 + (-2 * u**3 + 3 * u**2) * b_ + (u**3 - u**2) * m1]
            continue
        if (p[1] >= E and q[1] >= E) or (p[0] <= 0 and q[0] <= 0) or (p[0] >= E and q[0] >= E):
            out += [p]
            continue
        m = 9
        x0, x1 = max(min(p[0], q[0]) - m, 0), min(max(p[0], q[0]) + m + 1, W)
        y0, y1 = max(min(p[1], q[1]) - m, 0), min(max(p[1], q[1]) + m + 1, H)
        c = cost[y0:y1, x0:x1].copy()
        d = np.array([q[0] - p[0], q[1] - p[1]], float)
        L = max(np.hypot(*d), 1)
        off = np.abs((xx[y0:y1, x0:x1] - p[0]) * d[1] - (yy[y0:y1, x0:x1] - p[1]) * d[0]) / L
        c = c * (1 + (off / 6) ** 2)
        r, _ = route_through_array(c, (p[1] - y0, p[0] - x0), (q[1] - y0, q[0] - x0), fully_connected=True, geometric=True)
        out += [(b + x0, a_ + y0) for a_, b in r[:-1]]
    q = np.float32(out)
    t = q.copy()
    for k in (-2, -1, 1, 2):
        t += np.roll(q, k, 0)
    t /= 5
    edge = (q[:, 0] <= 1) | (q[:, 0] >= E - 1) | (q[:, 1] >= E - 1)
    t[edge] = q[edge]
    far = np.linalg.norm(t - q, axis=1) > 2
    t[far] = q[far]
    return t


def cut(i):
    from pymatting import estimate_alpha_cf, estimate_foreground_ml

    a = load(i)
    c = livewire(a, PTS[i])
    ss = 4
    m = np.zeros((H * ss, W * ss), np.uint8)
    cv2.fillPoly(m, [np.round((c + 0.5) * ss * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    pad = np.pad(m, 8, mode="edge")
    er = cv2.erode((pad > 0.98).astype(np.uint8), el(3))[8:-8, 8:-8] > 0
    di = cv2.dilate((pad > 0.02).astype(np.uint8), el(3))[8:-8, 8:-8] > 0
    ys, xs = np.nonzero(di)
    y0, y1, x0, x1 = max(ys.min() - 14, 0), min(ys.max() + 15, H), max(xs.min() - 14, 0), min(xs.max() + 15, W)
    s = (slice(y0, y1), slice(x0, x1))
    tri = np.where(er, 1.0, np.where(di, 0.5, 0.0))[s]
    im = a[s].astype(np.float64) / 255
    al = estimate_alpha_cf(im, tri, laplacian_kwargs={"epsilon": 1e-5}).astype(np.float32)
    # contrast at the edge decides: where sleeve meets shirt in nearly the same blue the traced outline is the better matte
    F = nearest_fill(a[s], er[s])
    B = nearest_fill(a[s], ~di[s])
    con = cv2.GaussianBlur(np.abs(F - B).max(-1), (0, 0), 3)
    k = np.clip((con - 45) / 45, 0, 1)
    al = al * k + m[s] * (1 - k)
    al = np.clip((al - 0.04) / 0.92, 0, 1)
    # against the plain white backdrop the matte is known exactly (narrow gaps between fingers)
    hd = (yy < (860 if i == 13 else 600))[s]
    if i == 13:
        d = 254 - cv2.GaussianBlur(F, (0, 0), 1.5)
        kn = ((254 - a[s]) * d).sum(-1) / np.maximum((d * d).sum(-1), 1)
        kn = np.clip((kn - 0.06) / 0.86, 0, 1)
        al = np.where(hd & ~cv2.erode(er[s].astype(np.uint8), el(4)).astype(bool), np.minimum(al, kn), al)
    fg = estimate_foreground_ml(im, al.astype(np.float64)).astype(np.float32) * 255
    out = np.zeros((H, W), np.float32)
    out[s] = al
    col = a.copy()
    col[s] = fg
    # soft shadow the arm throws on the shirt, as darkening of the body behind it
    lu = lambda q: q @ np.float32([0.299, 0.587, 0.114])
    near = cv2.dilate((np.pad(m, 120, mode="edge") > 0.5).astype(np.uint8), el(3))[120:-120, 120:-120] > 0
    dist = cv2.distanceTransform((np.pad(m, 120, mode="edge") < 0.5).astype(np.uint8), cv2.DIST_L2, 5)[120:-120, 120:-120]
    ok = (BA > 0.99) & ~near & (dist < 130) & (yy > 800) & (np.abs(lu(a) - lu(BW)) < 110)
    r = np.where(ok, np.clip(lu(a) / np.maximum(lu(BW), 1), 0.35, 1), 1).astype(np.float32)
    w = ok.astype(np.float32)
    sm = cv2.GaussianBlur((1 - r) * w, (0, 0), 9) / np.maximum(cv2.GaussianBlur(w, (0, 0), 9), 0.02)
    sm = nearest_fill(sm[..., None], w > 0)[..., 0] if w.any() else sm
    fall = np.clip(1 - dist / 95, 0, 1)
    sh = np.clip(cv2.GaussianBlur(sm * fall * fall * (3 - 2 * fall), (0, 0), 5) - 0.02, 0, 0.6) * (BA > 0) * np.clip((yy - 820) / 60, 0, 1)
    return col.clip(0, 255).astype(np.uint8), out, sh.astype(np.float32), c


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ids = (13, 10, 8, 9, 11)
    with ProcessPoolExecutor(4) as ex:
        R = dict(zip(ids, ex.map(cut, ids)))
    np.savez_compressed(f"{SP}/work/arms.npz", **{f"c{i}": R[i][0] for i in ids}, **{f"a{i}": R[i][1] for i in ids}, **{f"s{i}": R[i][2] for i in ids})
    t = []
    for i in ids:
        c, al, sh, p = R[i]
        v = np.full((H, W, 3), (60, 150, 110), np.float32)
        v = v * (1 - sh[..., None])
        v = v * (1 - al[..., None]) + c.astype(np.float32) * al[..., None]
        x0 = 640 if i == 13 else 0
        t.append(v[440:1254, x0 : x0 + 614])
    save("cut.png", cv2.resize(np.hstack(t), None, fx=0.72, fy=0.72, interpolation=cv2.INTER_AREA))
