"""AiM3D (Kirin) cat walks as the walk prior's real data: tier C clips to sagittal-angle windows.

The clips are the 9 tier C walks of the AiM3D report (fleet hub `reports/aim3d-walks/REPORT.md`: at least one
full foot cycle on every paw, mean speed ≥ 0.1 m/s, a caption that says walk and none of stands, rotates, eats,
runs, trots, walks backward, plays, rolls, crouches). Each clip's `new_joints.npy` is (T, 34, 3) at 10 Hz, Y up,
the 34-joint SMAL order of the report §2. Frames where the cat is not walking (its body speed, `speed`, over a 1 s moving
average under `MIN_SPEED`, e.g. the best clip's sit at the end) are cut; that rule is on speed only, never on
the literature bands the exam scores. Every window is kept twice, as filmed and mirrored.

    python clips.py <clips dir> --out <file.npz>

Writes `windows` (N, 2 · WINDOW · len(USED), float32: the discriminator's, `features.window`), `frames` (filtered per-frame angles,
every one of `NAMES`, of every kept run, concatenated), `names`, `used` and per-clip window counts; prints per-angle 5–95 % ranges in degrees.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import features  # noqa: E402

CLIPS = ["3-1mrnSq4rM_001_001", "7ZeWVh2CYtI_005_001", "8dqJxe4virw_152_001", "rhUSXegw6NY_007_004",
         "dprcPoZDx-4_006_001", "rhUSXegw6NY_006_002", "rhUSXegw6NY_001_002", "rhUSXegw6NY_001_003",
         "B8Lw2EOikKA_059_001"]
MIN_SPEED = 0.1  # m/s, the report's tier B floor
SHOULDER_HIP_M = 0.32  # the report's scale: shoulder to hip distance (cat-reference)
# SMAL joints (report §2): pelvis 0, spine 1-4, withers 5; FL 6-9, FR 10-13 (shoulder, elbow, wrist, paw);
# RL 16-19, RR 20-23 (hip, knee, hock, paw). Left is +X facing +Z.
J = {"pelvis": 0, "spine": [1, 2, 3, 4], "withers": 5, "LF": [6, 7, 9], "RF": [10, 11, 13],
     "LH": [16, 17, 18, 19], "RH": [20, 21, 22, 23]}


def points(j):
    return {k: j[:, v] for k, v in J.items()}


def speed(j):
    """Per frame, the body centre's speed over the floor, m/s (1 s moving average, scaled by SHOULDER_HIP_M)."""
    sh = 0.5 * (j[:, 6] + j[:, 10])
    hip = 0.5 * (j[:, 16] + j[:, 20])
    scale = SHOULDER_HIP_M / np.median(np.linalg.norm(sh - hip, axis=1))
    c = 0.5 * (j[:, 0] + j[:, 5]) * scale
    v = np.linalg.norm(np.diff(c[:, [0, 2]], axis=0), axis=1) * features.HZ
    v = np.concatenate([v[:1], v])
    k = int(features.HZ)
    return np.convolve(np.pad(v, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def runs(mask):
    """(start, end) of each run of True."""
    out, s = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and s is None:
            s = i
        elif not m and s is not None:
            out.append((s, i))
            s = None
    return out


def raw_runs(clips_dir):
    """Per clip: list of (raw (T, F) angles, (T,) body speed m/s) walking runs, unfiltered."""
    out = {}
    for c in CLIPS:
        j = np.load(os.path.join(clips_dir, c, "new_joints.npy")).astype(np.float64)
        a = features.sagittal_angles(points(j))
        v = speed(j)
        out[c] = [(a[s:e], v[s:e]) for s, e in runs(v >= MIN_SPEED) if e - s >= features.WINDOW + 3]
    return out


def load(clips_dir):
    """Per clip: list of filtered (T, F) angle runs."""
    return {c: [features.lowpass(a) for a, _ in rs] for c, rs in raw_runs(clips_dir).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    per = load(a.clips)
    used = [features.NAMES.index(n) for n in features.USED]
    wins, frames, counts = [], [], {}
    for c, rs in per.items():
        n = 0
        for r in rs:
            # Trim the filter's held ends.
            r = r[1:-1]
            frames.append(r)
            for x in (r, features.mirror(r)):
                w = features.windows(x[:, used])
                wins.append(w)
                n += len(w)
        counts[c] = n
    W = np.concatenate(wins).astype(np.float32)
    Fr = np.concatenate(frames)
    np.savez(a.out, windows=W, frames=Fr, names=np.array(features.NAMES), used=np.array(features.USED),
             counts=json.dumps(counts))
    lo, hi = np.percentile(np.degrees(Fr), [5, 95], axis=0)
    print(json.dumps({"windows": len(W), "frames": len(Fr), "seconds": len(Fr) / features.HZ, "counts": counts,
                      "range_deg": {n: [round(float(x), 1), round(float(y), 1)]
                                    for n, x, y in zip(features.NAMES, lo, hi)}}, indent=1))


if __name__ == "__main__":
    main()
