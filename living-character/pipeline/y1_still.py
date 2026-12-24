"""The resting picture (first paint, no WebGL, reduced motion) and its blurred silhouette for the shadow."""

import sys, numpy as np, os
from PIL import Image
from scipy import ndimage as ndi

src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGBA")
a = np.asarray(im).astype(np.float32)
print(im.size, "alpha max", a[..., 3].max())
# colours below nearly transparent edges: extend them outwards so compression cannot tint the outline
al = a[..., 3]
idx = ndi.distance_transform_edt(al < 200, return_distances=False, return_indices=True)
near = al < 30
rgb = np.where(near[..., None], a[..., :3][tuple(idx)], a[..., :3])
far = ndi.distance_transform_edt(al < 1) > 6
rgb[far] = 0
Image.fromarray(np.dstack([rgb, al]).clip(0, 255).astype(np.uint8), "RGBA").save(f"{out}/still.webp", quality=88, method=6, alpha_quality=95, exact=False)
# drop-shadow(0 26px 44px) at 440 px, on a box that is 35 % larger on every side
n = 100
s = np.asarray(Image.fromarray(al.astype(np.uint8)).resize((n, n), Image.BOX)).astype(np.float32)
m = round(n * 0.35)
box = np.zeros((n + 2 * m, n + 2 * m), np.float32)
box[m : m + n, m : m + n] = s
sh = ndi.shift(ndi.gaussian_filter(box, 44 / 440 * n, truncate=6), (26 / 440 * n, 0), order=1)
Image.fromarray(np.dstack([np.zeros((*sh.shape, 3)), sh]).clip(0, 255).round().astype(np.uint8), "RGBA").save(f"{out}/shadow.webp", lossless=True, method=6)
print(
    "edge of the shadow",
    sh[0].max(),
    sh[-1].max(),
    sh[:, 0].max(),
    "KB",
    [round(os.path.getsize(f"{out}/{f}") / 1024, 1) for f in ("still.webp", "shadow.webp")],
)
