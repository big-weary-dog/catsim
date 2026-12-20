"""Overlay sheet of several clips: one row per clip, N frames each, skeleton overlaid.
usage: sheet.py OUT.jpg N SEG1.mp4 TRACK1.h5 A1 B1 [SEG2.mp4 TRACK2.h5 A2 B2 ...]   (A..B = frame range)"""
import sys, cv2, numpy as np
from common import load
from overlay import draw

out, n = sys.argv[1], int(sys.argv[2]); a = sys.argv[3:]; rows = []
for k in range(0, len(a), 4):
    seg, h5, f0, f1 = a[k], a[k + 1], int(a[k + 2]), int(a[k + 3])
    xy, lk = load(h5); c = cv2.VideoCapture(seg); ims = []
    for i in np.linspace(f0, f1, n).astype(int):
        c.set(1, i); ok, f = c.read(); draw(f, xy, lk, i)
        ims.append(cv2.resize(f, (480, int(480 * f.shape[0] / f.shape[1]))))
    h = max(i.shape[0] for i in ims)
    ims = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 0, cv2.BORDER_CONSTANT) for i in ims]
    rows.append(np.hstack(ims))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
