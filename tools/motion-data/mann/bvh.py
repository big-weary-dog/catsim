"""A BVH reader with forward kinematics: joint and end-site world positions (and rotations) per frame.

    names, parents, P, R, hz = load(path)   # P (T, J, 3) in the file's units, R (T, J, 3, 3)

End sites are joints named `<parent>_end`. Euler channels are applied in the file's channel order (intrinsic).
"""

import numpy as np


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    one, zero = np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        m = [[one, zero, zero], [zero, c, -s], [zero, s, c]]
    elif axis == "Y":
        m = [[c, zero, s], [zero, one, zero], [-s, zero, c]]
    else:
        m = [[c, -s, zero], [s, c, zero], [zero, zero, one]]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def load(path):
    tok = open(path).read().split()
    names, parents, offsets, channels = [], [], [], []
    stack, i = [], 0
    while tok[i] != "MOTION":
        t = tok[i]
        if t in ("ROOT", "JOINT"):
            names.append(tok[i + 1])
            parents.append(stack[-1] if stack else -1)
            i += 2
        elif t == "End":
            names.append(names[stack[-1]] + "_end")
            parents.append(stack[-1])
            channels.append([])
            i += 2
        elif t == "{":
            stack.append(len(names) - 1)
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            offsets.append([float(x) for x in tok[i + 1:i + 4]])
            i += 4
        elif t == "CHANNELS":
            n = int(tok[i + 1])
            channels.append(tok[i + 2:i + 2 + n])
            i += 2 + n
        else:
            i += 1
    nf = int(tok[i + 2])
    dt = float(tok[i + 5])
    data = np.array(tok[i + 6:], float).reshape(nf, -1)
    J = len(names)
    P = np.zeros((nf, J, 3))
    R = np.zeros((nf, J, 3, 3))
    col = 0
    off = np.array(offsets)
    for j in range(J):
        ch = channels[j]
        local = np.broadcast_to(np.eye(3), (nf, 3, 3)).copy()
        trans = np.broadcast_to(off[j], (nf, 3)).copy()
        for c in ch:
            v = data[:, col]
            col += 1
            if c.endswith("position"):
                trans[:, "XYZ".index(c[0])] = v
            else:
                local = local @ _rot(c[0], v)
        p = parents[j]
        if p < 0:
            P[:, j], R[:, j] = trans, local
        else:
            P[:, j] = P[:, p] + np.einsum("tij,tj->ti", R[:, p], trans)
            R[:, j] = R[:, p] @ local
    return names, parents, P, R, 1.0 / dt
