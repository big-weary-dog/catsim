"""The walk prior's reference-state init: AiM3D tier C walk frames as start states of the 31-body cat.

Each clip frame (raw, unfiltered: `clips.raw_runs`, as filmed and mirrored) becomes one start:

- hinges: the sagittal hinges (`FIT`: the five spine pitches; per leg scapula, humerus, forearm or femur, tibia,
  tarsus) by a damped Gauss-Newton fit of the plant's `features.REACHABLE` angles to the frame's, within the joint
  limits and the policy's PD target range (stand ± `RANGE_RAD`), the three dropped spine segments held near the
  stand's; every other hinge at the stand;
- root: pitched about the side axis so the lowest fore and lowest hind paws are level, then lowered so the lowest
  paw sits where the stand's does; yaw as the spawn's;
- velocities: the hinges' from the low-passed clip's angle rates through the fit's Jacobian, the root's the
  clip's body speed along the cat's heading; no angular rate;
- the discriminator's history: the plant's `features.USED` angles at the fits of the frame and its `HIST - 1`
  preceding raw frames (the plant's, not the clip's: the clip's history ending in the plant's frame would jump by
  the fit's error, a false rate in the newest window).

    python rsi.py <clips dir> --model <model.json> --out <starts.npz>

Writes `qpos`, `qvel` (N, nq/nv, MuJoCo's order), `speed` (N, m/s), `hist` (N, HIST, len(USED); `clip_hist` the
clip's own), `resid_deg` (N, len(REACHABLE)), `outside` (N: whether the fit within the joint limits alone, before
the PD range bound, puts a hinge beyond the stand ± `RANGE_RAD`) and prints the fit's per-angle errors and the
shares at the bounds and outside the PD range.
"""

import argparse
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "motion-data"))
sys.path.insert(0, os.path.join(HERE, "..", "motion-data", "aim3d"))
import clips  # noqa: E402
import features  # noqa: E402
import mjcf  # noqa: E402
from prior import LEGS, PLANT  # noqa: E402

HIST = features.WINDOW + 3  # raw frames `prior.filtered_windows` reads, the newest the start's own
RANGE_RAD = 0.8  # gpu_env.RANGE_RAD (not imported: gpu_env needs a GPU)
FIT = (["lumbar_1.pitch", "lumbar_2.pitch", "lumbar_3.pitch", "thorax_1.pitch", "thorax_2.pitch"]
       + [f"{j}_{s}" for s in "lr" for j in ("scapula", "humerus", "forearm", "femur", "tibia", "tarsus")])
HELD = ["spine_1", "spine_2", "spine_5"]  # dropped from the features: held near the stand's, weight HELD_W
HELD_W = 0.3


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qrot(q, v):
    w, u = q[0], q[1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Plant:
    def __init__(self, model_json):
        spec = json.load(open(model_json))
        self.m = mujoco.MjModel.from_xml_string(mjcf.build(spec, 1.0 / (spec["physics_hz"] * spec["substeps"])))
        self.d = mujoco.MjData(self.m)
        L = spec["links"]
        body_of = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, l["name"]) for l in L]
        for i in reversed(range(len(L))):
            if body_of[i] < 0:
                body_of[i] = body_of[next(c for c, l in enumerate(L) if l["parent"] == i)]
        idx = {l["name"]: i for i, l in enumerate(L)}
        self.body = lambda n: body_of[idx[n]]
        self.paws = [(body_of[p["link"]], np.array(p["paw"])) for p in spec["paws"]]
        jnt = {L[i]["name"]: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, L[i]["name"])
               for i in range(len(L)) if L[i]["parent"] is not None}
        self.qadr = np.array([self.m.jnt_qposadr[jnt[n]] for n in FIT])
        self.vadr = np.array([self.m.jnt_dofadr[jnt[n]] for n in FIT])
        self.lo = np.array([L[idx[n]]["lo"] for n in FIT])
        self.hi = np.array([L[idx[n]]["hi"] for n in FIT])
        self.x_stand = np.array([L[idx[n]]["stand"] for n in FIT])
        # The fit's bounds: the joint limits within the policy's PD target range, so every start can be held.
        self.lim_lo, self.lim_hi = self.lo, self.hi
        self.lo = np.maximum(self.lo, self.x_stand - RANGE_RAD)
        self.hi = np.minimum(self.hi, self.x_stand + RANGE_RAD)
        mujoco.mj_resetData(self.m, self.d)
        for n in jnt:
            self.d.qpos[self.m.jnt_qposadr[jnt[n]]] = L[idx[n]]["stand"]
        self.q0 = self.d.qpos.copy()
        self.used = [features.NAMES.index(n) for n in features.REACHABLE]  # the fit's targets
        self.feat = [features.NAMES.index(n) for n in features.USED]  # the discriminator's
        self.held = [features.NAMES.index(n) for n in HELD]
        a, pts = self.angles(self.x_stand)
        self.a_stand = a
        self.paw_y0 = min(p[-1][1] for k, p in pts.items() if k in LEGS)

    def pose(self, x, root=None):
        self.d.qpos[:] = self.q0 if root is None else root
        self.d.qpos[self.qadr] = x
        mujoco.mj_kinematics(self.m, self.d)

    def points(self):
        xp, xq = self.d.xpos, self.d.xquat
        out = {"pelvis": xp[self.body(PLANT["pelvis"])].copy(), "withers": xp[self.body(PLANT["withers"])].copy(),
               "spine": np.stack([xp[self.body(n)] for n in PLANT["spine"]])}
        for leg, (pb, off) in zip(LEGS, self.paws):
            out[leg] = np.stack([xp[self.body(n)] for n in PLANT[leg][:-1]] + [xp[pb] + qrot(xq[pb], off)])
        return out

    def angles(self, x):
        self.pose(x)
        pts = self.points()
        return features.sagittal_angles(pts), pts

    def resid(self, x, tgt):
        a, _ = self.angles(x)
        return np.r_[wrap(a[self.used] - tgt[self.used]), HELD_W * wrap(a[self.held] - self.a_stand[self.held])]

    def fit(self, tgt, x, iters=30):
        for _ in range(iters):
            r, J = self.resid(x, tgt), self.jac(x, tgt)
            dx = np.linalg.solve(J.T @ J + 1e-3 * np.eye(len(x)), -J.T @ r)
            x = np.clip(x + dx, self.lo, self.hi)
            if np.abs(dx).max() < 1e-5:
                break
        return x, self.jac(x, tgt)

    def fit_limits(self, tgt, x):
        """The fit within the joint limits alone (the PD range bound lifted)."""
        lo, hi = self.lo, self.hi
        self.lo, self.hi = self.lim_lo, self.lim_hi
        try:
            return self.fit(tgt, x)[0]
        finally:
            self.lo, self.hi = lo, hi

    def jac(self, x, tgt, e=1e-5):
        r = self.resid(x, tgt)
        J = np.zeros((len(r), len(x)))
        for k in range(len(x)):
            xe = x.copy()
            xe[k] += e
            J[:, k] = (self.resid(xe, tgt) - r) / e
        return J

    def place(self, x, v):
        """qpos, qvel with the hinges `x` (rates `v`), the paws level and grounded, moving at the clip speed."""
        self.pose(x)
        pts = self.points()
        pel = pts["pelvis"]
        fore = min((pts[l][-1] for l in ("LF", "RF")), key=lambda p: p[1])
        hind = min((pts[l][-1] for l in ("LH", "RH")), key=lambda p: p[1])
        sho = 0.5 * (pts["LF"][0] + pts["RF"][0])
        hip = 0.5 * (pts["LH"][0] + pts["RH"][0])
        fwd = (sho - hip) * np.array([1, 0, 1])
        fwd /= np.linalg.norm(fwd)
        side = np.cross(np.array([0.0, 1.0, 0.0]), fwd)  # left of the heading
        # Pitch about `side` through the pelvis so the two lowest paws are level.
        df = fore - hind
        th = np.arctan2(df[1], df @ fwd)  # the fore paw's rise over the hind's along the heading
        q_rot = np.r_[np.cos(th / 2), np.sin(th / 2) * side]  # nose down by th when th > 0
        root = self.q0.copy()
        root[3:7] = qmul(q_rot, self.q0[3:7])
        root[0:3] = pel + qrot(q_rot, self.q0[0:3] - pel)
        self.pose(x, root)
        low = min(p[-1][1] for k, p in self.points().items() if k in LEGS)
        root[1] += self.paw_y0 - low
        self.pose(x, root)
        qvel = np.zeros(self.m.nv)
        qvel[self.vadr] = v
        return self.d.qpos.copy(), qvel, float(np.degrees(th))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = Plant(a.model)
    Q, V, S, H, C, R, OUT, PITCH, AT = [], [], [], [], [], [], [], [], []
    for c, rs in clips.raw_runs(a.clips).items():
        for raw, speed in rs:
            for A in (raw, features.mirror(raw)):
                Sm = features.lowpass(A)
                x = P.x_stand.copy()
                fitted = []
                for t in range(len(A)):
                    x, J = P.fit(A[t], x)
                    a_fit, _ = P.angles(x)
                    fitted.append(a_fit[P.feat])
                    if t < HIST - 1:
                        continue
                    t0, t1 = max(t - 1, 0), min(t + 1, len(A) - 1)
                    rate = wrap(Sm[t1] - Sm[t0]) * features.HZ / (t1 - t0)
                    v = np.linalg.lstsq(J[:len(P.used)], rate[P.used], rcond=None)[0]
                    q, qv, pitch = P.place(x, v)
                    fwd = P.points()
                    sho = 0.5 * (fwd["LF"][0] + fwd["RF"][0])
                    hip = 0.5 * (fwd["LH"][0] + fwd["RH"][0])
                    h = (sho - hip) * np.array([1, 0, 1])
                    qv[0:3] = speed[t] * h / np.linalg.norm(h)
                    Q.append(q), V.append(qv), S.append(speed[t]), PITCH.append(pitch)
                    H.append(np.array(fitted[t - HIST + 1:t + 1]))
                    C.append(A[t - HIST + 1:t + 1][:, P.feat])
                    R.append(np.degrees(wrap(a_fit[P.used] - A[t][P.used])))
                    OUT.append(bool((np.abs(P.fit_limits(A[t], x) - P.x_stand) > RANGE_RAD).any()))
                    AT.append((x <= P.lo + 1e-4) | (x >= P.hi - 1e-4))
    Q, V, S, H, C, R, OUT, PITCH, AT = map(np.array, (Q, V, S, H, C, R, OUT, PITCH, AT))
    np.savez(a.out, qpos=Q.astype(np.float32), qvel=V.astype(np.float32), speed=S.astype(np.float32),
             hist=H.astype(np.float32), clip_hist=C.astype(np.float32), resid_deg=R.astype(np.float32), outside=OUT, pitch_deg=PITCH,
             used=np.array(features.USED), fit=np.array(FIT))
    w = np.abs(R).max(1)
    print(json.dumps({
        "starts": len(Q), "speed_m_s_p5_50_95": np.percentile(S, [5, 50, 95]).round(3).tolist(),
        "fit_abs_err_deg_median_p90": {n: [round(float(np.median(np.abs(R[:, i]))), 1),
                                           round(float(np.percentile(np.abs(R[:, i]), 90)), 1)]
                                       for i, n in enumerate(features.REACHABLE)},
        "share_every_angle_within_3_5_10_deg": [round(float((w < k).mean()), 3) for k in (3, 5, 10)],
        "share_outside_pd_range": round(float(OUT.mean()), 3),
        "share_hinge_at_bound": {n: round(float(AT[:, k].mean()), 3) for k, n in enumerate(FIT)
                                 if AT[:, k].mean() > 0.01},
        "root_pitch_deg_p5_50_95": np.percentile(PITCH, [5, 50, 95]).round(1).tolist(),
        "hinge_rate_deg_s_p50_p90_max": [round(float(np.degrees(np.percentile(np.abs(V[:, P.vadr]), 50))), 0),
                                         round(float(np.degrees(np.percentile(np.abs(V[:, P.vadr]), 90))), 0),
                                         round(float(np.degrees(np.abs(V[:, P.vadr]).max())), 0)],
    }, indent=1))


if __name__ == "__main__":
    main()
