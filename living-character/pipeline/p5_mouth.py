"""Feathered mouth pictures. The mask is defined on the resting face and travels with the deformation, so the seam always sits in the beard."""

from common import *
from mesh import *
from p1_plates import inverse
from m5_mouth import IDS

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
R = dict(np.load(f"{SP}/work/mouth.npz").items())


def mask(x, y):
    r = (np.abs((x - 625) / 160) ** 2.6 + np.abs((y - 608) / 122) ** 2.6) ** (1 / 2.6)
    m = np.clip((1 - r) / 0.2, 0, 1)
    m = m * m * (3 - 2 * m)
    t = np.clip((y - 490) / 16, 0, 1)
    return (m * t * t * (3 - 2 * t)).astype(np.float32)


def patch(v):
    E = inverse(R[str(v)])
    return mask(xx + E[..., 0], yy + E[..., 1])


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as ex:
        M = dict(zip(IDS, ex.map(patch, IDS)))
    np.savez_compressed(f"{SP}/work/mouthmask.npz", **{str(v): M[v] for v in IDS})
    from p1_plates import dense

    b = load(13)
    t = []
    for v in (5, 2, 7):  # half-way frames, the hardest moment
        X = R[str(v)]
        f = load(v) * M[v][..., None]
        ib = inverse(X * 0.5)
        iv = inverse(X * 0.5)  # mid geometry -> base
        B = cv2.remap(b, xx + ib[..., 0], yy + ib[..., 1], cv2.INTER_LINEAR)
        D = dense(X)
        bx, by = xx + ib[..., 0], yy + ib[..., 1]
        dx = cv2.remap(D, bx, by, cv2.INTER_LINEAR)
        V = cv2.remap(load(v), bx + dx[..., 0], by + dx[..., 1], cv2.INTER_LINEAR)
        m = mask(bx, by)[..., None] * 0.5
        mid = B * (1 - m) + V * m
        full = None
        ifl = inverse(X)
        Bf = cv2.remap(b, xx + ifl[..., 0], yy + ifl[..., 1], cv2.INTER_LINEAR)
        mf = M[v][..., None]
        full = Bf * (1 - mf) + load(v) * mf
        c = (slice(480, 810), slice(400, 850))
        t.append(np.hstack([b[c], mid[c], full[c], load(v)[c]]))
    save("mid.png", np.vstack(t))
