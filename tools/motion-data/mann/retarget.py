"""MANN dog motion capture (Zhang, Starke et al. 2018) retargeted to the 31-body cat, cut into labelled clips.

    python tools/motion-data/mann/retarget.py <MotionCapture dir> --out tools/motion-data/library \
        [--model <model.json>] [--skills walk,trot,canter,stand] [--files D1_001_KAN01_001,...] [--jobs 8]

Per BVH file (60 Hz, cm, Y up):

1. Scale and time. Lengths scale by limb length: the root, the trunk and the hind paws by the hind leg's ratio
   (cat hip -> stifle -> hock -> paw over the dog's UpLeg -> Leg -> Foot -> end, `S_HIND` about 0.64), the fore
   paws by the fore leg's (cat scapula pivot -> shoulder -> elbow -> paw over Shoulder -> Arm -> ForeArm -> Hand ->
   end, about 0.61; the scapula counts, as its swing is part of the fore paw's reach). Time
   scales by the square root of the hind ratio (dynamic similarity: equal Froude number, so a scaled walk keeps
   the dog's duty and phases and its cadence rises by 1/sqrt(s)). The dog is resampled at the cat's 60 Hz.
2. Contacts. A dog paw is down while its end site is within `DOWN_CM` of that paw's floor level (its 2nd
   percentile over the file) and moving slower than `STILL_CM_S`; runs shorter than 3 frames are dropped.
3. Targets, all following the dog's heading:
   - the pelvis at the dog's hip midpoint (scaled), turned as the dog's pelvis (Hips -> Spine1, UpLeg L -> R)
     turns away from its quiet-stance pitch; the withers (scapula pivots) where the cat's rest back, turned with
     that pelvis, puts them once swung as the dog's hip -> withers line swings against its pelvis (the back's
     bend); the front thorax turned as the dog's chest (Spine1 -> Neck, Arm L -> R), the head as the dog's (Head -> Head_end); the tail's points swung by the dog tail's direction
     against the pelvis;
   - each paw at the cat girdle's midpoint plus the dog paw's offset from its own girdle midpoint, scaled by
     that limb's ratio, but across the girdle scaled so the dog's median step width becomes the cat's
     (`cat-reference.json` walk step_width_m: the dog walks wider for its size); the elbow, stifle and hock the same way at a
     small weight (the dog's segment proportions are not the cat's);
   - a planted paw (a dog contact) held where it landed: its mean target over the stance run, on the floor
     (y = the paw's radius); through swing the offset this adds blends from the last stance's to the next's, so
     there is no jump at touchdown or lift-off and no stance slip.
4. IK: every frame, the whole cat (free root and 58 hinges) by damped Gauss-Newton on those targets, with
   MuJoCo's Jacobians, joint limits enforced, pulled weakly to the stand angles and to the last frame.
5. Labels and clips: per LH stride, the gait from the footfall phases and duty (walk: lateral sequence, LF
   0.1-0.45 and RH 0.35-0.65 after LH, duty over 0.5; trot: the diagonal pairs within 0.12 of a stride; pace:
   the lateral pairs; canter: neither and duty under 0.5); stand, sit and lie from the girdle heights while the
   dog stays put. Runs of the same label make a clip (at least 2 strides or 1 s, at most `MAX_S`).

Each clip is one JSON in walk-ref.json's per-frame format (`root_pos`, `root_quat` w x y z, `hinges` in the
plant's order, `hinge_rates`, `root_vel`, `root_angvel`, `paws`, `paw_targets`, `stance` LF RF LH RH, `head`,
`nose_down_deg`, `trunk_pitch_deg`, `phase`), `meta` with the skill, speed, source frames and scales, the
cat facing -Z at its start and starting at x = z = 0.
"""

import argparse
import glob
import json
import math
import os
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "track"))
sys.path.insert(0, os.path.join(ROOT, "tools", "gpu-learn"))
import bvh  # noqa: E402
import walkref  # noqa: E402

HZ = 60.0
LEGS = ("LF", "RF", "LH", "RH")
DOG_PAW = {"LF": "LeftHand_end", "RF": "RightHand_end", "LH": "LeftFoot_end", "RH": "RightFoot_end"}
DOG_MID = {"LF": "LeftForeArm", "RF": "RightForeArm", "LH": "LeftLeg", "RH": "RightLeg"}  # elbow, stifle
DOG_LOW = {"LH": "LeftFoot", "RH": "RightFoot"}  # hock
CAT_MID = {"LF": "forearm_l", "RF": "forearm_r", "LH": "tibia_l", "RH": "tibia_r"}
CAT_LOW = {"LH": "tarsus_l", "RH": "tarsus_r"}
DOG_GIRDLE = {"F": ("LeftShoulder", "RightShoulder"), "H": ("LeftUpLeg", "RightUpLeg")}
CAT_GIRDLE = {"F": ("scapula_l", "scapula_r"), "H": ("femur_l", "femur_r")}
DOWN_CM = 3.5
STILL_CM_S = 70.0
MAX_S = 12.0
PAD = 4
# The cat's step width (left-right paw centres, m), `cat-reference.json` gaits.walk step_width_m mid-band: the dog
# walks wider for its size, so the lateral offsets scale to this instead of by limb length.
_WALK = json.load(open(os.path.join(ROOT, "assets", "reference", "cat-reference.json")))["gaits"]["walk"]
CAT_WIDTH = {"F": sum(_WALK["step_width_m"]["fore"]) / 2, "H": sum(_WALK["step_width_m"]["hind"]) / 2}
TAIL = ["tail_%d" % i for i in range(2, 7)]
# Target weights (per m of position error, per rad of orientation error).
W = {"paw_stance": 60.0, "paw_swing": 20.0, "mid": 3.0, "pelvis_pos": 30.0, "withers": 10.0, "pelvis_rot": 3.0, "chest_rot": 2.0,
     "head_rot": 1.0, "head_pos": 3.0, "tail": 1.0, "rest": 0.15, "prev": 0.3}


# --- the dog --------------------------------------------------------------------------------------------------
def frame_from(fwd, left):
    """Rotation matrix (columns: right, up, back; the cat's +x, +y, +z) of a segment pointing fwd with left."""
    b = -fwd / np.linalg.norm(fwd, axis=-1, keepdims=True)
    r = -left - (np.einsum("...i,...i->...", -left, b)[..., None]) * b
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    u = np.cross(b, r)
    return np.stack([r, u, b], -1)


def yaw_of(R):
    """Heading angle (about +Y) of rotation matrices whose -Z is forward."""
    f = -R[..., :, 2]
    return np.arctan2(-f[..., 0], -f[..., 2])


def roty(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.moveaxis(np.array([[c, z, s], [z, o, z], [-s, z, c]]), (0, 1), (-2, -1))


def rotx(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.moveaxis(np.array([[o, z, z], [z, c, -s], [z, s, c]]), (0, 1), (-2, -1))


class Dog:
    def __init__(self, path):
        self.names, _, P, _, self.hz = bvh.load(path)
        self.P = P / 100.0  # m
        self.j = {n: i for i, n in enumerate(self.names)}
        self.floor = {leg: float(np.percentile(self.p(DOG_PAW[leg])[:, 1], 2)) for leg in LEGS}
        self.ground = float(np.median(list(self.floor.values())))

    def p(self, name):
        return self.P[:, self.j[name]]

    def mid(self, pair):
        return 0.5 * (self.p(pair[0]) + self.p(pair[1]))

    def contacts(self):
        out = np.zeros((len(self.P), 4), bool)
        for k, leg in enumerate(LEGS):
            x = self.p(DOG_PAW[leg])
            v = np.zeros(len(x))
            v[1:-1] = np.linalg.norm(x[2:, [0, 2]] - x[:-2, [0, 2]], axis=1) * self.hz / 2
            out[:, k] = (x[:, 1] - self.floor[leg] < DOWN_CM / 100) & (v < STILL_CM_S / 100)
        return clean(out, 3)


def clean(c, n):
    """Drop runs (of either value) shorter than n frames."""
    c = c.copy()
    for k in range(c.shape[1]):
        for val in (True, False):
            t = 0
            while t < len(c):
                if c[t, k] == val:
                    e = t
                    while e < len(c) and c[e, k] == val:
                        e += 1
                    if e - t < n and t > 0 and e < len(c):
                        c[t:e, k] = not val
                    t = e
                else:
                    t += 1
    return c


def runs(x):
    """(start, end) of each True run of a 1-D bool array."""
    out, t = [], 0
    while t < len(x):
        if x[t]:
            e = t
            while e < len(x) and x[e]:
                e += 1
            out.append((t, e))
            t = e
        else:
            t += 1
    return out


# --- the cat --------------------------------------------------------------------------------------------------
class Cat(walkref.Ref):
    def __init__(self, model):
        super().__init__(model)
        self.nv = self.m.nv
        self.set_root(np.zeros(3), np.array([1.0, 0, 0, 0]))
        self.fk()
        self.rest = {n: self.pos(n) for n in [*CAT_GIRDLE["F"], *CAT_GIRDLE["H"], "humerus_l", "humerus_r", *CAT_MID.values(),
                                               *CAT_LOW.values(), "pelvis", "head", "tail_1", *TAIL]}
        self.rest_paw = {leg: self.paw_pos(leg) for leg in LEGS}
        self.hip_mid0 = 0.5 * (self.rest["femur_l"] + self.rest["femur_r"])
        self.sho_mid0 = 0.5 * (self.rest["scapula_l"] + self.rest["scapula_r"])
        L = lambda a, b: float(np.linalg.norm(a - b))
        self.len_hind = (L(self.rest["femur_l"], self.rest["tibia_l"]) + L(self.rest["tibia_l"], self.rest["tarsus_l"])
                         + L(self.rest["tarsus_l"], self.rest_paw["LH"]))
        self.len_fore = (L(self.rest["scapula_l"], self.rest["humerus_l"]) + L(self.rest["humerus_l"], self.rest["forearm_l"])
                         + L(self.rest["forearm_l"], self.rest_paw["LF"]))
        self.hinge_q = np.array([self.qadr[n] for n in self.names])
        self.hinge_v = np.array([self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                                 for n in self.names])
        self.lo_v = np.array([self.lo[n] for n in self.names])
        self.hi_v = np.array([self.hi[n] for n in self.names])
        self.stand_v = np.array([self.stand[n] for n in self.names])
        self.bid = lambda n: self.body_of[self.idx[n]]

    def jac_point(self, body, point):
        jp = np.zeros((3, self.nv))
        mujoco.mj_jac(self.m, self.d, jp, None, point, body)
        return jp

    def jac_rot(self, body):
        jr = np.zeros((3, self.nv))
        mujoco.mj_jacBody(self.m, self.d, None, jr, body)
        return jr

    def xmat(self, name):
        return self.d.xmat[self.bid(name)].reshape(3, 3).copy()


def swing_from(u0, u):
    """The smallest rotations taking unit vector u0 to the unit vectors u (T, 3)."""
    out = np.broadcast_to(np.eye(3), (len(u), 3, 3)).copy()
    for t, v in enumerate(u):
        ax = np.cross(u0, v)
        sa, ca = np.linalg.norm(ax), float(u0 @ v)
        if sa > 1e-9:
            ax = ax / sa
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            out[t] = np.eye(3) + sa * K + (1 - ca) * K @ K
    return out


def in_frame(F, v):
    """Unit vectors v (T, 3) in the frames F (T, 3, 3), and their median direction."""
    u = np.einsum("tji,tj->ti", F, v)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u0 = np.median(u, 0)
    return u, u0 / np.linalg.norm(u0)


def rotvec(R):
    """Axis-angle vector of a rotation matrix."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-6:
        return 0.5 * v
    return a / (2 * math.sin(a)) * v


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


def solve(cat, T, q0, iters=8):
    """One frame's IK: T holds this frame's targets. Returns the qpos."""
    m, d = cat.m, cat.d
    q = q0.copy()
    prev = q0.copy()
    for it in range(iters):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        rows, res = [], []

        def point(body, p_world, target, w):
            rows.append(w * cat.jac_point(body, p_world))
            res.append(w * (target - p_world))

        for leg in LEGS:
            link, off = cat.paw[leg]
            b = cat.body_of[link]
            p = d.xpos[b] + walkref.qrot(d.xquat[b], off)
            point(b, p, T["paw"][leg], T["w_paw"][leg])
            point(cat.bid(CAT_MID[leg]), d.xpos[cat.bid(CAT_MID[leg])].copy(), T["mid"][leg], W["mid"])
            if leg in CAT_LOW:
                point(cat.bid(CAT_LOW[leg]), d.xpos[cat.bid(CAT_LOW[leg])].copy(), T["low"][leg], W["mid"])
        hip = 0.5 * (d.xpos[cat.bid("femur_l")] + d.xpos[cat.bid("femur_r")])
        rows.append(W["pelvis_pos"] * 0.5 * (cat.jac_point(cat.bid("femur_l"), d.xpos[cat.bid("femur_l")].copy())
                                             + cat.jac_point(cat.bid("femur_r"), d.xpos[cat.bid("femur_r")].copy())))
        res.append(W["pelvis_pos"] * (T["hip"] - hip))
        wl, wr = d.xpos[cat.bid("scapula_l")].copy(), d.xpos[cat.bid("scapula_r")].copy()
        rows.append(W["withers"] * 0.5 * (cat.jac_point(cat.bid("scapula_l"), wl) + cat.jac_point(cat.bid("scapula_r"), wr)))
        res.append(W["withers"] * (T["withers"] - 0.5 * (wl + wr)))
        point(cat.bid("head"), d.xpos[cat.bid("head")].copy(), T["head_pos"], W["head_pos"])
        for name, key in (("pelvis", "pelvis_rot"), ("thorax_2", "chest_rot"), ("head", "head_rot")):
            b = cat.bid(name)
            Rcur = d.xmat[b].reshape(3, 3)
            rows.append(W[key] * cat.jac_rot(b))
            res.append(W[key] * rotvec(T[name] @ Rcur.T))
        for n, tgt in zip(TAIL, T["tail"]):
            point(cat.bid(n), d.xpos[cat.bid(n)].copy(), tgt, W["tail"])
        J = np.concatenate(rows)
        r = np.concatenate(res)
        # Regularisers on the hinges: to the stand angles and to the previous frame.
        n = len(cat.names)
        Jr = np.zeros((2 * n, cat.nv))
        Jr[np.arange(n), cat.hinge_v] = W["rest"]
        Jr[n + np.arange(n), cat.hinge_v] = W["prev"]
        rr = np.concatenate([W["rest"] * (cat.stand_v - q[cat.hinge_q]), W["prev"] * (prev[cat.hinge_q] - q[cat.hinge_q])])
        J = np.concatenate([J, Jr])
        r = np.concatenate([r, rr])
        # Box constraints by an active set: a hinge the step would push past a limit is held at that limit and
        # the step is solved again over the rest.
        free = np.ones(cat.nv, bool)
        qh = q[cat.hinge_q]
        for _ in range(4):
            Jf = J[:, free]
            dq = np.zeros(cat.nv)
            fixed = ~free
            rf = r - J[:, fixed] @ dq_fixed if fixed.any() else r
            dq[free] = np.linalg.solve(Jf.T @ Jf + 1e-4 * np.eye(free.sum()), Jf.T @ rf)
            if fixed.any():
                dq[fixed] = dq_fixed
            new = qh + dq[cat.hinge_v]
            out = ((new < cat.lo_v) | (new > cat.hi_v)) & free[cat.hinge_v]
            if not out.any():
                break
            free[cat.hinge_v[out]] = False
            dfix = np.zeros(cat.nv)
            dfix[cat.hinge_v] = np.where(free[cat.hinge_v], 0.0, np.clip(new, cat.lo_v, cat.hi_v) - qh)
            dq_fixed = dfix[~free]
        mujoco.mj_integratePos(m, q, dq, 1.0)
        q[cat.hinge_q] = np.clip(q[cat.hinge_q], cat.lo_v, cat.hi_v)
        if np.abs(dq).max() < 1e-5:
            break
    return q


# --- one file -------------------------------------------------------------------------------------------------
def scales(cat, dog):
    L = lambda a, b: np.linalg.norm(dog.p(a)[0] - dog.p(b)[0])
    hind = L("LeftUpLeg", "LeftLeg") + L("LeftLeg", "LeftFoot") + L("LeftFoot", "LeftFoot_end")
    fore = L("LeftShoulder", "LeftArm") + L("LeftArm", "LeftForeArm") + L("LeftForeArm", "LeftHand") + L("LeftHand", "LeftHand_end")
    return cat.len_hind / hind, cat.len_fore / fore


def resample(x, n_out, ratio):
    """x sampled at dog frames; values at cat frames k (dog time k * ratio frames)."""
    t = np.arange(n_out) * ratio
    i0 = np.clip(np.floor(t).astype(int), 0, len(x) - 2)
    a = (t - i0).reshape(-1, *[1] * (x.ndim - 1))
    return x[i0] * (1 - a) + x[i0 + 1] * a


def pitch_of(F):
    """The pitch (rad, about the segment's right axis, + = nose up) of segment frames F."""
    return np.arctan2(-F[:, 1, 2], np.hypot(F[:, 0, 2], F[:, 2, 2]))


def retarget_file(cat, path, dref):
    """The whole file retargeted. Returns a dict of per-cat-frame arrays."""
    dog = Dog(path)
    s_h, s_f = scales(cat, dog)
    # Cat time = dog time * sqrt(s_h): each cat frame (1/60 s) advances the dog by 1/sqrt(s_h) of its frames.
    step = 1.0 / math.sqrt(s_h)
    n = int((len(dog.P) - 1) / step)
    P = resample(dog.P, n, step)
    dog_c = dog.contacts()
    idx = np.clip(np.round(np.arange(n) * step).astype(int), 0, len(dog.P) - 1)
    C = dog_c[idx]
    j = dog.j
    g = lambda name: P[:, j[name]]
    gm = lambda pair: 0.5 * (g(pair[0]) + g(pair[1]))
    hipm, shom = gm(DOG_GIRDLE["H"]), gm(DOG_GIRDLE["F"])
    Fp = frame_from(g("Spine1") - g("Hips"), g("LeftUpLeg") - g("RightUpLeg"))
    Fc = frame_from(g("Neck") - g("Spine1"), g("LeftArm") - g("RightArm"))
    Fh = frame_from(g("Head_end") - g("Head"), g("LeftArm") - g("RightArm"))
    # Heading: start facing -Z at x = z = 0.
    yaw = yaw_of(Fp)
    Y0 = roty(-np.full(1, np.median(yaw[: max(1, int(0.5 * HZ))])))[0]
    origin = hipm[0].copy()
    origin[1] = dog.ground

    def world(x):  # dog positions -> cat world (heading normalised, floor at 0), unscaled
        return (x - origin) @ Y0.T

    Fp, Fc, Fh = Y0 @ Fp, Y0 @ Fc, Y0 @ Fh
    hipm_w, shom_w = world(hipm), world(shom)
    T_hip = hipm_w * s_h
    # Segment rotations relative to the dog's own quiet stance (their pitch there removed).
    pit = dref["pitch"]
    Rp = Fp @ rotx(-np.full(n, pit["pelvis"]))
    Rc = Fc @ rotx(-np.full(n, pit["chest"]))
    Rh = Fh @ rotx(-np.full(n, pit["head"]))
    # Cat girdle midpoints at the target pelvis pose.
    # The cat's withers (scapula pivots' midpoint): its rest offset from the hips, turned with the pelvis and then
    # swung as the dog's hip -> withers line swings in its pelvis frame away from that line's median (the back's
    # bend), so the fore paws are placed from where the dog's shoulders are, not where a rigid trunk would be.
    u, u0 = in_frame(Fp, shom_w - hipm_w)
    Rb = swing_from(u0, u)
    sho_cat = T_hip + np.einsum("tij,tjk,k->ti", Rp, Rb, cat.sho_mid0 - cat.hip_mid0)
    out_paw, out_mid, out_low = {}, {}, {}
    lat = {}
    for leg in LEGS:
        kind = leg[1]
        s = s_h if kind == "H" else s_f
        base_d = hipm_w if kind == "H" else shom_w
        base_c = T_hip if kind == "H" else sho_cat
        # Across the girdle (its right axis), the offset scales to the cat's step width instead (`WIDTH`).
        right = (Fp if kind == "H" else Fc)[:, :, 0]
        lat[kind] = CAT_WIDTH[kind] / (s * dref["width"][kind])

        def scaled(x):
            v = s * (world(x) - base_d)
            return base_c + v + (lat[kind] - 1) * np.einsum("ti,ti->t", v, right)[:, None] * right

        out_paw[leg] = scaled(g(DOG_PAW[leg]))
        out_mid[leg] = scaled(g(DOG_MID[leg]))
        if leg in DOG_LOW:
            out_low[leg] = scaled(g(DOG_LOW[leg]))
    # Planted paws: held on the floor at the run's mean; swing offsets blended between the neighbouring stances.
    r_paw = {leg: cat.paw_r[leg] for leg in LEGS}
    tgt = {}
    for k, leg in enumerate(LEGS):
        raw = out_paw[leg]
        off = np.full((n, 3), np.nan)
        for a, b in runs(C[:, k]):
            pin = raw[a:b].mean(0)
            pin[1] = r_paw[leg]
            off[a:b] = pin - raw[a:b]
        # Swing: linear blend of the offsets at its ends (vertical offset blended too, then the paw kept >= r).
        have = ~np.isnan(off[:, 0])
        if have.any():
            t = np.arange(n)
            for c in range(3):
                off[:, c] = np.interp(t, t[have], off[have, c])
        else:
            off[:] = 0.0
            off[:, 1] = r_paw[leg] - np.percentile(raw[:, 1], 2)
        p = raw + off
        p[:, 1] = np.maximum(p[:, 1], r_paw[leg])
        tgt[leg] = p
    # Head joint: the cat shoulder midpoint plus the dog's shoulder-to-head vector, scaled by the hind ratio.
    T_head = sho_cat + s_h * (world(g("Head")) - shom_w)
    # Tail: the cat's rest tail turned with the dog tail's direction against its pelvis.
    u, u0 = in_frame(Fp, world(g("Tail1_end")) - world(g("Tail")))
    Rt = swing_from(u0, u)
    tails = []
    for t in range(n):
        base = T_hip[t] + Rp[t] @ (cat.rest["tail_1"] - cat.hip_mid0)
        tails.append([base + Rp[t] @ Rt[t] @ (cat.rest[nm] - cat.rest["tail_1"]) for nm in TAIL])
    # IK, frame by frame, warm-started.
    q = np.zeros(cat.m.nq)
    q[3] = 1.0
    q[cat.hinge_q] = cat.stand_v
    q[:3] = T_hip[0] - (cat.hip_mid0 - cat.rest["pelvis"])
    Q = np.zeros((n, cat.m.nq))
    for t in range(n):
        T = {"paw": {leg: tgt[leg][t] for leg in LEGS},
             "w_paw": {leg: W["paw_stance"] if C[t, k] else W["paw_swing"] for k, leg in enumerate(LEGS)},
             "mid": {leg: out_mid[leg][t] for leg in LEGS}, "low": {leg: out_low[leg][t] for leg in DOG_LOW},
             "hip": T_hip[t], "withers": sho_cat[t], "pelvis": Rp[t], "thorax_2": Rc[t], "head": Rh[t], "head_pos": T_head[t],
             "tail": tails[t]}
        q = solve(cat, T, q, iters=20 if t == 0 else 10)
        Q[t] = q
    hv = np.gradient(T_hip[:, [0, 2]], axis=0) * HZ
    speed = np.linalg.norm(hv, axis=1)
    return {"Q": Q, "C": C, "tgt": tgt, "s_h": s_h, "s_f": s_f, "lat": lat, "step": step, "n": n, "speed": speed,
            "dog_frames": np.arange(n) * step, "hip_h": hipm_w[:, 1], "sho_h": shom_w[:, 1],
            "yaw": yaw_of(Fp)}


# --- labels ---------------------------------------------------------------------------------------------------
def touchdowns(c):
    return [a for a, b in runs(c) if a > 0]


def circ(x):
    return min(x % 1, 1 - x % 1)


def gait_of(ph, duty):
    """A stride's gait from the LF, RF, RH touchdown phases after LH (mod 1) and the mean duty."""
    if circ(ph["RF"]) < 0.12 and circ(ph["RH"] - 0.5) < 0.12 and circ(ph["LF"] - 0.5) < 0.12:
        return "trot"
    if circ(ph["LF"]) < 0.12 and circ(ph["RH"] - 0.5) < 0.12 and circ(ph["RF"] - 0.5) < 0.12:
        return "pace"
    if 0.1 < ph["LF"] < 0.45 and 0.35 < ph["RH"] < 0.65 and duty > 0.45:
        return "walk"
    if duty < 0.5 and circ(ph["RH"]) < 0.3 and circ(ph["RF"] - ph["LF"]) < 0.4:
        # Hind pair close, fore pair close: canter when one diagonal (the trailing hind and the other fore)
        # lands together, else gallop.
        return "canter" if min(circ(ph["RF"]), circ(ph["LF"] - ph["RH"])) < 0.1 else "gallop"
    return "other"


# A stride is a jump, not a gait, when a paw target rises above JUMP_PAW_M, the pelvis pitches nose up past
# JUMP_PITCH_DEG (outside a stride: only above 0.5 m/s), the cat's root rises more than
# JUMP_RISE_M above its 2 s running median, or no paw is down for longer than JUMP_AIR_S. The largest of each among
# the batch-1 gallops were 0.19 m, 0.055 m and 0.12 s; a jump the dog takes inside a run reaches 0.58 m, 0.32 m, 0.47 s.
# A rear before a jump shows first as the pelvis pitching nose up past JUMP_PITCH_DEG (a gallop stays within about 15).
JUMP_PAW_M, JUMP_RISE_M, JUMP_AIR_S, JUMP_PITCH_DEG = 0.20, 0.08, 0.2, 25.0


def label(res, stand_h):
    """Per cat frame label, and per-stride gait details."""
    C, n = res["C"], res["n"]
    lab = np.array(["none"] * n, dtype=object)
    paw_y = np.max([res["tgt"][leg][:, 1] for leg in LEGS], axis=0)
    root_y = res["Q"][:, 1]
    R = np.zeros(9)
    pitch = np.zeros(n)
    for t in range(n):
        mujoco.mju_quat2Mat(R, res["Q"][t, 3:7])
        # + = nose up: the height of the pelvis's forward axis (-Z), whichever way the dog faces.
        pitch[t] = math.degrees(math.asin(np.clip(-R[5], -1, 1)))
    w = int(2 * HZ)
    base = np.array([np.median(root_y[max(0, t - w // 2):t + w // 2 + 1]) for t in range(n)])
    sp = np.convolve(res["speed"], np.ones(31) / 31, "same")
    td = {leg: touchdowns(C[:, k]) for k, leg in enumerate(LEGS)}
    strides = []
    lh = td["LH"]
    for a, b in zip(lh, lh[1:]):
        T = b - a
        if T < 8 or T > 120:
            continue
        ph = {}
        for leg in ("LF", "RF", "RH"):
            # The one touchdown in the window a quarter stride early, as a phase in [-0.25, 0.75), then mod 1.
            x = [t for t in td[leg] if a - T / 4 <= t < b - T / 4]
            if len(x) != 1:
                break
            ph[leg] = ((x[0] - a) / T) % 1.0
        if len(ph) != 3:
            continue
        duty = float(C[a:b].mean())
        air = max([e - s for s, e in runs(~C[a:b].any(1))] or [0]) / HZ
        if (paw_y[a:b].max() > JUMP_PAW_M or (root_y[a:b] - base[a:b]).max() > JUMP_RISE_M or air > JUMP_AIR_S
                or pitch[a:b].max() > JUMP_PITCH_DEG):
            strides.append((a, b, "jump", ph, duty))
            lab[a:b] = "jump"
            continue
        g = gait_of(ph, duty)
        strides.append((a, b, g, ph, duty))
        lab[a:b] = g
    # Frames outside any stride (a take-off after the last one): a paw up high, or the root up with no paw down
    # (the root rising with paws down is a get-up, not a jump).
    # The pitch test only while moving faster than a walk (a sitting pelvis pitches nose up too).
    lab[(paw_y > JUMP_PAW_M) | ((root_y - base > JUMP_RISE_M) & ~C.any(1)) | ((pitch > JUMP_PITCH_DEG) & (sp > 0.5))] = "jump"
    hip_r = res["hip_h"] / stand_h["hip"]
    sho_r = res["sho_h"] / stand_h["sho"]
    still = (sp < 0.04 / 0.6) & (C.all(1) | (hip_r < 0.75))
    for t in range(n):
        if lab[t] != "none" and lab[t] != "other":
            continue
        if not still[t]:
            continue
        if hip_r[t] > 0.85 and sho_r[t] > 0.85 and C[t].all():
            lab[t] = "stand"
        elif hip_r[t] < 0.65 and sho_r[t] > 0.75:
            lab[t] = "sit"
        elif hip_r[t] < 0.6 and sho_r[t] < 0.6:
            lab[t] = "lie"
    return lab, strides


def clips_of(lab, strides, skills):
    out = []
    t, n = 0, len(lab)
    while t < n:
        g = lab[t]
        e = t
        while e < n and lab[e] == g:
            e += 1
        if g in skills:
            gait = g in ("walk", "trot", "pace", "canter", "gallop")
            k = sum(1 for s in strides if s[0] >= t and s[1] <= e)
            if (gait and k >= 2) or (not gait and e - t >= HZ):
                m = int(MAX_S * HZ)
                for a in range(t, e, m):
                    b = min(e, a + m)
                    if b - a >= HZ or (gait and b - a >= 30):
                        # A few frames either side, so the first and last strides' touchdowns are inside the clip.
                        # The padding stops at a jump frame.
                        a0, b1 = a, b
                        while a0 > max(0, a - PAD) and lab[a0 - 1] != "jump":
                            a0 -= 1
                        while b1 < min(n, b + PAD) and lab[b1] != "jump":
                            b1 += 1
                        out.append((g, a0, b1))
        t = e
    return out


# --- writing --------------------------------------------------------------------------------------------------
def clip_json(cat, res, src, skill, a, b, strides):
    Q = res["Q"][a:b].copy()
    C = res["C"][a:b]
    # Start facing -Z at x = z = 0: turn and move by the clip's first pelvis heading.
    R0 = np.zeros(9)
    mujoco.mju_quat2Mat(R0, Q[0, 3:7])
    psi = float(yaw_of(R0.reshape(3, 3)))
    Ry = roty(np.array(-psi))
    o = Q[0, :3].copy()
    o[1] = 0.0
    qy = mat2quat(Ry)
    frames = []
    for t in range(len(Q)):
        q = Q[t].copy()
        q[:3] = Ry @ (q[:3] - o)
        qq = np.zeros(4)
        mujoco.mju_mulQuat(qq, qy, q[3:7])
        q[3:7] = qq / np.linalg.norm(qq)
        Q[t] = q
    tg = {leg: (res["tgt"][leg][a:b] - o) @ Ry.T for leg in LEGS}
    for t in range(len(Q)):
        cat.q[:] = Q[t]
        cat.fk()
        R = cat.xmat("pelvis")
        frames.append({
            "root_pos": Q[t, :3].tolist(), "root_quat": Q[t, 3:7].tolist(),
            "hinges": Q[t, cat.hinge_q].tolist(),
            "paws": [cat.paw_pos(leg).tolist() for leg in LEGS],
            "paw_targets": [tg[leg][t].tolist() for leg in LEGS],
            "head": cat.pos("head").tolist(), "nose_down_deg": cat.nose_down(),
            "stance": [bool(x) for x in C[t]],
            # + = nose up: the height of the pelvis's forward axis (-Z), so a clip that turns does not wrap.
            "trunk_pitch_deg": math.degrees(math.asin(np.clip(-R[1, 2], -1, 1))),
        })
    dt = 1 / HZ
    H = Q[:, cat.hinge_q]
    dH = np.gradient(H, dt, axis=0)
    dP = np.gradient(Q[:, :3], dt, axis=0)
    W_ = np.zeros((len(Q), 3))
    for t in range(len(Q)):
        t0, t1 = max(0, t - 1), min(len(Q) - 1, t + 1)
        v = np.zeros(3)
        mujoco.mju_subQuat(v, Q[t1, 3:7], Q[t0, 3:7])  # body frame
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, Q[t, 3:7])
        W_[t] = R.reshape(3, 3) @ v / ((t1 - t0) * dt)
    # Stride phase: since the last LH touchdown, of that stride.
    lh = [x for x in touchdowns(C[:, 2])]
    for t, f in enumerate(frames):
        f["hinge_rates"] = dH[t].tolist()
        f["root_vel"] = dP[t].tolist()
        f["root_angvel"] = W_[t].tolist()
        prev = [x for x in lh if x <= t]
        nxt = [x for x in lh if x > t]
        f["phase"] = (t - prev[-1]) / (nxt[0] - prev[-1]) if prev and nxt else None
    st = [s for s in strides if s[0] >= a and s[1] <= b]
    dist = float(np.linalg.norm(Q[-1, [0, 2]] - Q[0, [0, 2]]))
    path = float(np.linalg.norm(np.diff(Q[:, [0, 2]], axis=0), axis=1).sum())
    dur = (len(Q) - 1) / HZ
    yaw = np.unwrap(res["yaw"][a:b])
    meta = {
        "skill": skill, "source": "MANN dog mocap (Zhang, Starke, Komura, Saito 2018), CC BY-NC 4.0, retargeted",
        "file": os.path.basename(src), "dog_frames": [float(res["dog_frames"][a]), float(res["dog_frames"][b - 1])],
        "hz": HZ, "frames": len(Q), "seconds": round(dur, 3),
        "speed_mps": round(path / dur, 3) if dur > 0 else 0.0, "net_speed_mps": round(dist / dur, 3) if dur else 0.0,
        "turn_deg_s": round(math.degrees(float(yaw[-1] - yaw[0])) / dur, 1) if dur else 0.0,
        "strides": len(st),
        "stride_hz": round(float(np.median([HZ / (s[1] - s[0]) for s in st])), 3) if st else None,
        "duty": round(float(np.mean([s[4] for s in st])), 3) if st else None,
        "footfall_phase": ({leg: round(float(np.median([s[3][leg] for s in st])), 3) for leg in ("LF", "RF", "RH")}
                           if st else None),
        "scale_hind": round(res["s_h"], 4), "scale_fore": round(res["s_f"], 4),
        "time_scale": round(math.sqrt(res["s_h"]), 4),
        "lateral_scale": {k: round(v, 3) for k, v in res["lat"].items()},
        "legs": list(LEGS), "quat": "w x y z", "forward": "-z", "loop": False,
        "phase": "since the last LH touchdown, of that stride (null outside a full stride)",
        "retarget": "tools/motion-data/mann/retarget.py",
    }
    return {"meta": meta, "hinges": cat.names, "frames": frames}


def speed_tag(v):
    return f"{int(round(v * 100)):03d}cms"


_CAT = None


def _init(model):
    global _CAT
    _CAT = Cat(model)


def work(args):
    path, out, skills, dref = args
    cat = _CAT
    res = retarget_file(cat, path, dref)
    lab, strides = label(res, dref["height"])
    base = os.path.splitext(os.path.basename(path))[0]
    written = []
    for skill, a, b in clips_of(lab, strides, skills):
        d = clip_json(cat, res, path, skill, a, b, strides)
        name = f"{skill}_{speed_tag(d['meta']['speed_mps'])}_{base}_{a:05d}"
        d["meta"]["name"] = name
        os.makedirs(os.path.join(out, skill), exist_ok=True)
        fn = os.path.join(out, skill, name + ".json")
        with open(fn, "w") as f:
            json.dump(d, f, separators=(",", ":"))
        written.append({"name": name, "skill": skill, "path": os.path.relpath(fn, out), **{
            k: d["meta"][k] for k in ("seconds", "speed_mps", "net_speed_mps", "turn_deg_s", "strides", "stride_hz",
                                      "duty", "footfall_phase", "file")}})
    counts = {}
    for x in lab:
        counts[x] = counts.get(x, 0) + 1
    return base, written, {k: round(v / HZ, 1) for k, v in counts.items()}


def dog_reference(files):
    """The dog's quiet-stance segment pitches and girdle heights over all files (frames with all four paws
    down and the hips still), and its step width (fore, hind: the left-right paw distance across the girdle
    while both are planted and the hips move faster than 0.3 m/s)."""
    pit = {"pelvis": [], "chest": [], "head": []}
    hh, sh = [], []
    wid = {"F": [], "H": []}
    for f in files:
        dog = Dog(f)
        C = dog.contacts()
        hip = dog.mid(DOG_GIRDLE["H"])
        v = np.zeros(len(hip))
        v[1:-1] = np.linalg.norm(hip[2:, [0, 2]] - hip[:-2, [0, 2]], axis=1) * dog.hz / 2
        g = dog.p
        Fs = {"pelvis": frame_from(g("Spine1") - g("Hips"), g("LeftUpLeg") - g("RightUpLeg")),
              "chest": frame_from(g("Neck") - g("Spine1"), g("LeftArm") - g("RightArm")),
              "head": frame_from(g("Head_end") - g("Head"), g("LeftArm") - g("RightArm"))}
        for kind, (a, b), F in (("F", (0, 1), Fs["chest"]), ("H", (2, 3), Fs["pelvis"])):
            both = C[:, a] & C[:, b] & (v > 0.3)
            d = g(DOG_PAW[LEGS[a]]) - g(DOG_PAW[LEGS[b]])
            wid[kind] += np.abs(np.einsum("ti,ti->t", d, F[:, :, 0]))[both].tolist()
        sel = C.all(1) & (v < 0.03)
        if sel.sum() < 30:
            continue
        for k, F in Fs.items():
            pit[k] += pitch_of(F[sel]).tolist()
        hh += (hip[sel, 1] - dog.ground).tolist()
        sh += (dog.mid(DOG_GIRDLE["F"])[sel, 1] - dog.ground).tolist()
    # Stand: the upper half of the heights (the dog also sits and lies with four paws down).
    hh, sh = np.array(hh), np.array(sh)
    up = hh > np.percentile(hh, 50)
    return {"pitch": {k: float(np.median(np.array(v)[up])) for k, v in pit.items()},
            "height": {"hip": float(np.median(hh[up])), "sho": float(np.median(sh[up]))},
            "width": {k: float(np.median(v)) for k, v in wid.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "library"))
    ap.add_argument("--model", default=os.environ.get("GPU_CAT_MODEL31", os.path.join(ROOT, ".scratch", "gpu31",
                                                                                         "model.json")))
    ap.add_argument("--skills", default="walk,trot,canter,gallop,stand")
    ap.add_argument("--files", default="")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, "*.bvh")))
    dref = dog_reference(files)
    # The cat's stand heights in the dog's units, scaled per file in `label` through the ratios.
    print(json.dumps({"dog_reference": dref}), flush=True)
    if a.files:
        keep = set(a.files.split(","))
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in keep]
    skills = set(a.skills.split(","))
    os.makedirs(a.out, exist_ok=True)
    jobs = [(f, a.out, skills, dref) for f in files]
    index, seconds = [], {}
    with Pool(a.jobs, initializer=_init, initargs=(a.model,)) as pool:
        for base, written, counts in pool.imap_unordered(work, jobs):
            index += written
            for k, v in counts.items():
                seconds[k] = round(seconds.get(k, 0) + v, 1)
            print(json.dumps({"file": base, "clips": len(written), "label_s": counts}), flush=True)
    index.sort(key=lambda x: x["name"])
    ip = os.path.join(a.out, "index.json")
    old = json.load(open(ip)) if os.path.exists(ip) else {"clips": []}
    keep_old = [c for c in old["clips"] if c["skill"] not in skills or c.get("source", "mann") != "mann"]
    for c in index:
        c["source"] = "mann"
    json.dump({"clips": sorted(keep_old + index, key=lambda x: x["name"]), "mann_label_seconds": seconds},
              open(ip, "w"), indent=1)
    print(json.dumps({"clips": len(index), "label_seconds": seconds}))


if __name__ == "__main__":
    main()
