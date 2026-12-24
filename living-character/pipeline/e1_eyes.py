"""Eyelid contours in every pose: corners + upper and lower lid curves of both eyes."""

from common import *

C0 = {13: (531, 405), 7: (531, 405), 8: (516, 418), 9: (503, 419), 11: (531, 404), 14: (533, 470), 15: (533, 357), 16: (594, 404), 17: (484, 406)}
C1 = {13: (718, 405), 7: (719, 405), 8: (706, 418), 9: (693, 419), 11: (718, 404), 14: (720, 470), 15: (719, 357), 16: (775, 404), 17: (672, 406)}


def seg(i, c, rx=62, ry=36):
    a = load(i)
    x0, y0 = int(c[0] - rx), int(c[1] - ry)
    s = cv2.resize(a[y0 : y0 + 2 * ry, x0 : x0 + 2 * rx], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(np.clip(s, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    yy, xx = np.mgrid[0 : s.shape[0], 0 : s.shape[1]]
    e = ((xx / 4 - rx) / 54.0) ** 2 + ((yy / 4 - ry) / 27.0) ** 2
    eye = (chroma < 25) & (e < 1)
    eye = cv2.morphologyEx(eye.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    eye = cv2.morphologyEx(eye, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    lab_, n = ndi.label(eye)
    if n == 0:
        return s, eye > 0, (x0, y0)
    sz = ndi.sum(eye, lab_, range(1, n + 1))
    return s, lab_ == (1 + int(np.argmax(sz))), (x0, y0)


if __name__ == "__main__":
    t = []
    for i in (13, 16, 17, 15, 14, 7, 9, 8, 11):
        r = []
        for c in (C0[i], C1[i]):
            s, m, o = seg(i, c)
            ed = m & ~ndi.binary_erosion(m, iterations=2)
            v = s.copy()
            v[ed] = (0, 255, 60)
            r.append(v)
        v = np.ascontiguousarray(np.clip(np.hstack(r), 0, 255).astype(np.uint8))
        cv2.putText(v, str(i), (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 0, 0), 3)
        t.append(v.astype(np.float32))
    save("es.png", cv2.resize(np.vstack([np.hstack(t[k : k + 3]) for k in (0, 3, 6)]), None, fx=0.66, fy=0.66, interpolation=cv2.INTER_AREA))
