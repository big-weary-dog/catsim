"""The walk prior's features: sagittal segment angles, from body points, the same way for every source.

One function (`sagittal_angles`) turns named body points into angles; the motion clips (AiM3D, `aim3d.py`),
side-view video tracks and the simulated cat all go through it, so the discriminator compares like with like.
Every angle is in the sagittal plane (forward, up) of the trunk's heading, radians:

- `trunk_pitch`: the trunk line, from the hips' centre to the shoulders' centre, above the horizontal (nose up
  positive). Hip and shoulder joints are the trunk's ends every source agrees on (the clips' SMAL spine runs
  well below them, the plant's along its back);
- `spine_1..5`: each segment of the spine's polyline (pelvis, four spine points, withers) against that line;
- per leg (LF RF LH RH), each segment against that line: fore `upper` (shoulder to elbow) and `forearm` (elbow
  to paw: the plant has no wrist hinge, so the forearm and paw are one segment on both sides); hind `thigh`
  (hip to knee), `shank` (knee to hock) and `foot` (hock to paw).

Nothing lateral (step width, roll, yaw), no head, neck or tail and no paw velocities: the clips' 10 Hz SMAL
fits are not trusted there (see the AiM3D report). The window the discriminator sees (`window`) is `WINDOW`
frames at `HZ` of the angles and of their finite-difference velocities (Escontrela et al. 2022's joint-space
state), made from `WINDOW + 1` frames after the same low-pass (`lowpass`) on both sides. Without the
velocities a discriminator over 3 frames scored a held clip-like pose as real (a policy learned to stand still
in mid-stride).

Points: a dict of arrays, numpy or torch, shape (..., 3) with Y up, or (..., 2) as (forward, up) in the image
plane (a side view; the forward sign is taken from hips to shoulders, so a cat facing left is fine):

    pelvis, withers: (..., d); spine: (..., 4, d) between them, pelvis first;
    LF, RF: (..., 3, d) shoulder, elbow, paw;  LH, RH: (..., 4, d) hip, knee, hock, paw.

`mirror` swaps left and right, which in the sagittal plane is a swap of the leg columns.
"""

import math

HZ = 10.0
WINDOW = 4
LEGS = ("LF", "RF", "LH", "RH")
FORE = ("upper", "forearm")
HIND = ("thigh", "shank", "foot")
NAMES = (["trunk_pitch"] + [f"spine_{i}" for i in range(1, 6)]
         + [f"{l}_{s}" for l in LEGS for s in (FORE if l[1] == "F" else HIND)])
# The angles the walk prior's discriminator sees: those whose AiM3D tier C 5-95 % range the 31-body cat can
# reach (`aim3d/ceiling.py`). Dropped: `trunk_pitch` (the clips spread over -28..9 degrees, their ground's slope
# and the SMAL root's fit; the plant walks a flat floor within its +-10 degree pitch constraint) and `spine_1`,
# `spine_2`, `spine_5` (the SMAL spine dips 10 cm under the hip-shoulder line, so its first, second and last
# segments sit 40-60 degrees from anything the plant's back can bend to).
# Also dropped: the fore `forearm` and hind `foot` angles. Each is reachable alone, but not with the leg's other
# angles: the clips' elbow and hock are straighter than the plant's forearm and tarsus hinges allow, so the
# plant's best fit to a clip frame (`gpu-learn/rsi.py`) misses them by 17 and 23 degrees (median), and a
# discriminator told the clips from those best fits every time (held-out accuracy 1.00; 0.21 without them).
# Whether the plant's ranges or the SMAL template is wrong there is open.
REACHABLE = [n for n in NAMES if n not in ("trunk_pitch", "spine_1", "spine_2", "spine_5")]
USED = [n for n in REACHABLE if not n.endswith(("_forearm", "_foot"))]


def _lib(x):
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return torch
    except ImportError:
        pass
    import numpy

    return numpy


def _wrap(a, lib):
    return lib.remainder(a + math.pi, 2 * math.pi) - math.pi


def sagittal_angles(pts):
    """(..., len(NAMES)) angles, radians, from the points described in the module's doc."""
    pel, wit = pts["pelvis"], pts["withers"]
    lib = _lib(pel)
    d = pel.shape[-1]
    hip = 0.5 * (pts["LH"][..., 0, :] + pts["RH"][..., 0, :])
    sho = 0.5 * (pts["LF"][..., 0, :] + pts["RF"][..., 0, :])
    if d == 3:
        f = sho - hip
        hx, hz = f[..., 0], f[..., 2]
        ln = lib.sqrt(hx * hx + hz * hz) + 1e-9
        hx, hz = hx / ln, hz / ln

        def sag(p):  # (forward, up)
            e = (...,) + (None,) * (p.ndim - pel.ndim)
            return p[..., 0] * hx[e] + p[..., 2] * hz[e], p[..., 1]
    else:
        sign = lib.sign(sho[..., 0] - hip[..., 0])
        sign = lib.where(sign == 0, lib.ones_like(sign), sign)

        def sag(p):
            e = (...,) + (None,) * (p.ndim - pel.ndim)
            return p[..., 0] * sign[e], p[..., 1]

    def ang(a, b):
        af, au = sag(a)
        bf, bu = sag(b)
        return lib.arctan2(bu - au, bf - af)

    trunk = ang(hip, sho)
    chain = lib.concatenate([pel[..., None, :], pts["spine"], wit[..., None, :]], -2)
    out = [trunk]
    for i in range(5):
        out.append(_wrap(ang(chain[..., i, :], chain[..., i + 1, :]) - trunk, lib))
    for leg in LEGS:
        p = pts[leg]
        for i in range(p.shape[-2] - 1):
            out.append(_wrap(ang(p[..., i, :], p[..., i + 1, :]) - trunk, lib))
    return lib.stack(out, -1)


def mirror_index():
    """Column order of the left-right mirror of `NAMES`."""
    swap = {"LF": "RF", "RF": "LF", "LH": "RH", "RH": "LH"}
    out = []
    for n in NAMES:
        leg = n.split("_")[0]
        out.append(NAMES.index(n.replace(leg, swap[leg], 1)) if leg in swap else NAMES.index(n))
    return out


def mirror(x):
    """Left and right swapped, (..., len(NAMES))."""
    return x[..., mirror_index()]


def lowpass(x, axis=0):
    """The matched low-pass at `HZ`: a [1, 2, 1] / 4 binomial along `axis`, the ends held (numpy)."""
    import numpy as np

    x = np.moveaxis(np.asarray(x, dtype=np.float64), axis, 0)
    p = np.concatenate([x[:1], x, x[-1:]], 0)
    y = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return np.moveaxis(y, 0, axis)


def window(frames):
    """The discriminator's window from `WINDOW + 1` consecutive low-passed frames (..., WINDOW + 1, F), oldest
    first: the last `WINDOW` frames' angles, then their velocities (rad/s, backward differences), (..., 2 ·
    WINDOW · F). Numpy or torch."""
    lib = _lib(frames)
    a = frames[..., 1:, :]
    v = (frames[..., 1:, :] - frames[..., :-1, :]) * HZ
    n = frames.shape[:-2] + (WINDOW * frames.shape[-1],)
    return lib.concatenate([a.reshape(n), v.reshape(n)], -1)


def windows(x):
    """(T − WINDOW, 2 · WINDOW · F) windows (`window`) of consecutive frames of a (T, F) sequence."""
    import numpy as np

    t = x.shape[0] - WINDOW
    if t <= 0:
        return np.zeros((0, 2 * WINDOW * x.shape[1]))
    return window(np.stack([x[i:i + t] for i in range(WINDOW + 1)], 1))


def motion_deg(w, f):
    """Mean within-window angle change, degrees: |angle now − angle 0.2 s before| of windows (..., 2 · WINDOW ·
    f), averaged over the f angles (and the leading axes); the tier C clips give 7.1. The 0.3 G stop rule's
    measure of a statue."""
    a = w[..., : WINDOW * f]
    d = abs(a[..., (WINDOW - 1) * f:] - a[..., (WINDOW - 3) * f:(WINDOW - 2) * f])
    return float(d.mean()) * 180.0 / math.pi
