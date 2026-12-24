"""Lids lowered to read a phone (drawing 8), as displacement of the resting eyes. The head turn itself comes from the rig."""

from common import *
from mesh import *

L = dict(np.load(f"{SP}/work/lids.npz").items())
A = dict(np.load(f"{SP}/work/grid_pose.npz").items())
b = L["13"].reshape(-1, 2)
ev = lambda F, p: bary(p.astype(float)) @ F.reshape(-1, 2)
q = lambda a, b, t: (a - b) / 2 * t + (a + b) / 2 * t * t


def look(yaw, pitch):
    r = (b + q(ev(A["16"], b), ev(A["17"], b), yaw) + q(ev(A["15"], b), ev(A["14"], b), pitch)).reshape(2, 2, 11, 2)
    c = L["8"].reshape(2, 2, 11, 2) - r
    d = (c - c[:, :, [0, -1]].mean((1, 2), keepdims=True)).reshape(-1, 2)
    an = np.float32(
        [(x, y) for x in range(330, 930, 24) for y in (60, 120, 180, 240, 300, 335, 362)]
        + [(x, y) for x in range(330, 930, 24) for y in (452, 480, 520, 560)]
        + [(x, y) for y in range(380, 450, 20) for x in (380, 420, 445, 595, 625, 655, 810, 840, 870)]
    ).astype(float)
    P = np.r_[b, an]
    D = np.r_[d, an * 0]
    w = np.r_[np.full(len(b), 60.0), np.full(len(an), 20.0)]
    return fit(P, D, np.full(len(P), 0.1), bend=6.0, hard=(P, D, w)).astype(np.float32), d


X, d = look(-0.2, -0.25)
print("miss px", np.sqrt(((ev(X, b) - d) ** 2).mean(0)).round(2), "min cell", jac(HEAD.pos() + X).min().round(2))
np.savez_compressed(f"{SP}/work/look.npz", read=X)
