"""Eyelid closing as a displacement on the head mesh, solved separately for every drawn head pose."""

from common import *
from mesh import *

L = dict(np.load(f"{SP}/work/lids.npz").items())
R = dict(np.load(f"{SP}/work/grid_pose.npz").items())
POSES = [13, 16, 17, 15, 14]


def curve(p, x):
    # quadratic extrapolation is not wanted: hold the end values
    return np.interp(x, p[:, 0], p[:, 1])


def closed_line():
    """closed lid line of drawing 9, relative to the eye corners: (t along the eye, offset below the corner chord)"""
    out = []
    for e in (0, 1):
        m = L["9"][e].mean(0)
        a, b = m[0], m[-1]
        w = np.linalg.norm(b - a)
        d = (b - a) / w
        n = np.array([-d[1], d[0]])
        t = (m - a) @ d / w
        o = (m - a) @ n / w
        out.append((t, o))
    return out


K = closed_line()


def move(i):
    """per vertex: displacement of upper-lid skin and of lower-lid skin when the eye closes completely (pose space)"""
    V = np.stack([VX, VY], -1) + (R[str(i)] if i != 13 else 0)
    up = np.zeros((NY, NX, 2), np.float32)
    lo = np.zeros((NY, NX, 2), np.float32)
    for e in (0, 1):
        u, l = L[str(i)][e]
        a, b = (u[0] + l[0]) / 2, (u[-1] + l[-1]) / 2
        w = np.linalg.norm(b - a)
        d = (b - a) / w
        n = np.array([-d[1], d[0]])
        t, o = K[e]
        k = a + d * w * t[:, None] + n * (w * o)[:, None]
        # closed line in this pose; it must lie between the lids
        x = V[..., 0]
        y = V[..., 1]
        U, Lo, Kk = curve(u, x), curve(l, x), curve(k, x)
        Kk = np.clip(Kk, U + 0.45 * (Lo - U), Lo + 1.5)
        # nothing moves beyond the corners
        s = (x - a[0]) / (b[0] - a[0])
        cx = np.clip(np.minimum(s + 0.16, 1.16 - s) / 0.16, 0, 1)
        cx = cx * cx * (3 - 2 * cx)
        over = 1.6
        hU = 20.0
        hL = 13.0
        mid = (U + Lo) / 2
        fu = np.where(y <= U, np.clip(1 - (U - y) / hU, 0, 1) ** 1.35 * (Kk + over - U), np.where(y < mid, Kk + over - y, 0))
        fl = np.where(y >= Lo, -np.clip(1 - (y - Lo) / hL, 0, 1) ** 1.2 * (Lo - Kk + over * 0.4), np.where(y >= mid, Kk - over * 0.4 - y, 0))
        near = (x > min(a[0], b[0]) - 14) & (x < max(a[0], b[0]) + 14) & (y > U - hU) & (y < Lo + hL)
        up[..., 1] += np.where(near, fu * cx, 0)
        lo[..., 1] += np.where(near, fl * cx, 0)
    return up, lo


if __name__ == "__main__":
    M = {i: move(i) for i in POSES}
    act = np.any([np.abs(M[i][0]) + np.abs(M[i][1]) > 0.05 for i in POSES], axis=0).any(-1)
    idx = np.nonzero(act.ravel())[0]
    np.savez_compressed(
        f"{SP}/work/lidmove.npz",
        idx=idx,
        **{f"u{i}": M[i][0].reshape(-1, 2)[idx, 1] for i in POSES},
        **{f"l{i}": M[i][1].reshape(-1, 2)[idx, 1] for i in POSES},
    )
    print("vertices", len(idx), "max closing", {i: round(float(np.abs(M[i][0]).max()), 1) for i in POSES})
