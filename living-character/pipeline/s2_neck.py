from common import *

lum = lambda a: (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])


def beardline(a, x0=496, x1=766, y_start=880, thr=95):
    L = cv2.GaussianBlur(lum(a), (0, 0), 1.2)
    out = {}
    for x in range(x0, x1):
        ys = None
        # neck V narrows: start just above the shirt opening on this column
        ymax = int(min(y_start, 930 - abs(x - 630) * 1.05))
        for y in range(ymax, 560, -1):
            if L[y, x] < thr:
                ys = y
                break
        out[x] = ys
    return out


if __name__ == "__main__":
    for i in (18, 13, 15, 14, 16, 17, 7, 8, 9, 11):
        b = beardline(load(i))
        xs = [500, 520, 550, 580, 610, 630, 650, 680, 710, 740, 760]
        print(i, [b[x] for x in xs])
