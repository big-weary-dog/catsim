"""Draw tracked keypoints on a segment video. usage: overlay.py SEG.mp4 TRACK.h5 OUT.jpg [frame ...]
Draws a 6-frame strip with the skeleton lines used for the features and every keypoint's name in debug mode."""
import sys, cv2, numpy as np
from common import load, LEGS

COL = {"FL": (0, 0, 255), "FR": (255, 0, 0), "HL": (0, 165, 255), "HR": (200, 200, 0)}


def draw(img, xy, lk, i, names=False, th=0.3):
    for leg, pts in LEGS.items():
        P = [xy[p][i] for p in pts]
        for a, b in zip(P[:-1], P[1:]):
            cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), COL[leg], 2)
        for p in P:
            cv2.circle(img, tuple(map(int, p)), 4, COL[leg], -1)
    sp = [xy[k][i] for k in ("tail_base", "back_base", "back_middle", "neck_base", "neck_end", "nose")]
    for a, b in zip(sp[:-1], sp[1:]):
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (0, 255, 0), 2)
    if names:
        for k, v in xy.items():
            cv2.circle(img, tuple(map(int, v[i])), 3, (255, 0, 255), -1)
            cv2.putText(img, k.replace("front_", "F").replace("back_", "B")[:14], tuple(map(int, v[i] + 4)), 0, .4, (255, 0, 255), 1)


if __name__ == "__main__":
    seg, h5, out = sys.argv[1:4]
    fr = [int(a) for a in sys.argv[4:]]
    xy, lk = load(h5)
    c = cv2.VideoCapture(seg)
    n = int(c.get(7))
    fr = fr or list(np.linspace(0, n - 1, 6).astype(int))
    ims = []
    for i in fr:
        c.set(1, i); ok, f = c.read()
        draw(f, xy, lk, i, names=len(fr) <= 2)
        cv2.putText(f, str(i), (8, 24), 0, .8, (0, 0, 255), 2); ims.append(f)
    s = 640 / ims[0].shape[1]
    ims = [cv2.resize(f, None, fx=s, fy=s) for f in ims]
    rows = [np.hstack(ims[r:r + 2]) for r in range(0, len(ims) - 1, 2)] if len(ims) > 1 else ims
    cv2.imwrite(out, np.vstack(rows))
