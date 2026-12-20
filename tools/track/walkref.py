"""One clean walk stride of the 31-body cat, built from the published reference, for tracking (DeepMimic-style).

The stride runs on the GPU env's own gait clock (`tools/gpu-learn/gpu_env.py` `gait`): at the speed whose stride
lasts exactly `FRAMES` control steps at 60 Hz (0.553 m/s, 1.304 Hz), touchdowns LH 0, LF 0.25, RH 0.5, RF 0.75
of the stride and the env's duty factors (fore 0.719, hind 0.663). Everything is a periodic function of that
phase, so the stride loops without a seam: frame `FRAMES` is frame 0 moved forward by one stride length.

What sets what (`assets/reference/`):
- limb joints: the walk curves of `cat-gait-angles.json` (scapula, shoulder, elbow; hip, knee, ankle), each
  time-warped from its sources' duty (fore 0.63, hind 0.62) to the env's, stance onto stance and swing onto swing.
  The plant has no carpus, MCP or MTP joint: their curves are written into the output as recorded, and the
  forearm and tarsus links run from elbow and hock to the paw. The elbow and ankle are compared on those links
  with a fixed offset from Day & Jayne 2007's midstance segment angles (`ELBOW_OFFSET`, `ANKLE_OFFSET`);
- the paws, which the joints must reach (`least squares`, joint curves weighted by their published sd): planted
  with zero slip through stance at `cat-reference.json` gaits.walk step_width_m (fore 33.5, hind 26.5 mm between
  the left and right paw centres) and a swing that lifts `paw_clearance_m` (20 mm) at mid-swing, minimum-jerk
  forward;
- the root: forward at the stride's speed, the pelvis bobbing 15 mm peak to peak twice a stride
  (`com_vertical_pp_m` hindquarters 10-20 mm; its phase `BOB_PEAK`), pitched by the `trunk_pitch` curve; its
  mean height and pitch and each girdle's paw placement are the ones whose joints best fit the curves (`fit`),
  with the hip and shoulder heights inside their stance bands and the register over `REGISTER_MIN`;
- head, neck, spine and tail: the published entries are placeholders (head pitch a flat -20 deg, spine 0-4 deg [E],
  tail no number), so the means are held (head 20 deg nose-down in space, yaw and roll zero; spine and tail at the
  stand angles) and only what the side-view video tracks show phase-locked to the LH touchdown is added on top
  (`headtail.py` -> `headtail-curves.json`, deviations from the stride mean): the head's height in space (the
  neck's two pitch joints solve for it), the head's nose-down pitch in space, the back's flexion (split over
  the three lumbar pitch joints, the pelvis turning the other way so the shoulders keep the trunk_pitch curve's pose) and the tail's angle to the trunk (the first tail pitch joint). A channel with
  no phase-locked harmonic stays at its placeholder. Head pitch and spine flexion keep their measured phase
  and shape but are scaled to the published 3 and 4 deg peak to peak (the measured ones are larger).

    python tools/track/walkref.py --model <model.json> --out tools/track/walk-ref.json

The model is the exporter's (`catsim-gpu-export --body 31 model`), as `GPU_CAT_MODEL31` names it for the GPU env.

The output (JSON): `meta`, the hinge names in the plant's order, and per frame the root's position and
rotation (w x y z), every hinge angle, their rates (periodic central differences), each paw's and the head's
world position, the stance flags (LF RF LH RH) and the published curves at that frame's phase.
"""

import argparse
import json
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "gpu-learn"))
import mjcf  # noqa: E402

HZ = 60.0
FRAMES = 46  # control steps per stride: 1.304 Hz
LEGS = ("LF", "RF", "LH", "RH")
OFFSET = {"LF": 0.25, "RF": 0.75, "LH": 0.0, "RH": 0.5}  # gpu_env.gait, the walk
# Day & Jayne 2007 midstance (cat-reference.json rest_pose segment angles): the radius at 8 deg and the
# metacarpus (37 mm, the carpus height) at 11 deg put the paw 0.86 deg further forward than the radius, so the
# elbow measured to the paw reads 0.86 deg more open than the published elbow; the metatarsus (67 mm) at 13 deg
# and flat digits (11 mm) put it 8.8 deg further forward than the metatarsus, so the ankle reads 8.8 deg more
# closed. The published angle = the angle to the paw + offset.
ELBOW_OFFSET = -0.86
ANKLE_OFFSET = 8.8
# The hip curve's pelvis line (iliac crest -> hip), deg above the trunk's forward horizontal: with Day & Jayne's
# femur at 33 deg (footfall) and 13 deg (midstance) forward of vertical, the curve's 64.3 and 81.8 deg give 7.3
# and 4.8 deg; their mean.
PELVIS_LINE_DEG = 6.0
BOB_PP = 0.015
# The pelvis bob's peak, stride phase (its second peak half a stride later): hind midstance would be 0.33, but
# with the trunk_pitch curve that leaves the withers 10 mm peak to peak, under walk_shoulder_bob_pp (15-30 mm);
# 0.25 is the nearest phase that puts it inside (21.5 mm).
BOB_PEAK = 0.25
# The register (hind print ahead of the same side's fore print, of a stride) the fit keeps at or above: the
# walk_register band's floor (-0.05) with a margin.
REGISTER_MIN = -0.03
NOSE_DOWN_DEG = 20.0
HEADTAIL = os.path.join(HERE, "headtail-curves.json")
LUMBAR = ("lumbar_1.pitch", "lumbar_2.pitch", "lumbar_3.pitch")
NECK = ("neck_1.pitch", "neck_2.pitch")
# The fitted mean trunk pitch stays within this of rest, deg, so the stride keeps inside the env's +-10 deg
# trunk pitch band (its rear-to-front origins sit 2.5 deg nose-up at rest, the curve adds +-3).
PITCH0_MAX = 4.0
# The hip and shoulder joints' mean heights stay in cat-reference.json's stance_hip_height and
# stance_shoulder_joint_height bands, m: left free, the curves (more flexed than Day & Jayne's, whose midstance
# puts them at 0.236 and 0.196) crouch the cat to 0.21 and 0.17 for a small gain in fit.
HIP_BAND = (0.22, 0.25)
SHOULDER_BAND = (0.17, 0.20)
PAW_W = 0.0005  # m per unit residual: the paws' weight against the curves' sd
CHAINS = {"F": ("scapula", "fore_carrier", "humerus", "forearm"), "H": ("hind_carrier", "femur", "tibia", "tarsus")}
CURVES = {"F": ("scapula", "shoulder", "elbow"), "H": ("hip", "knee", "ankle")}


def gait_clock():
    f = HZ / FRAMES
    v = (f / 1.85) ** (1 / 0.59)  # gpu_env.stride_hz inverted
    return v, f, {"F": 0.943 - 0.172 * f, "H": 0.888 - 0.173 * f}


def included(a, b, c):
    u, w = a - b, c - b
    return math.degrees(math.acos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1)))


def qx(deg):
    h = math.radians(deg) / 2
    return np.array([math.cos(h), math.sin(h), 0.0, 0.0])


def qrot(q, v):
    w, u = q[0], q[1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Ref:
    def __init__(self, model_path):
        spec = json.load(open(model_path))
        self.spec = spec
        L = spec["links"]
        self.links = L
        self.m = mujoco.MjModel.from_xml_string(mjcf.build(spec, 1 / 480))
        self.d = mujoco.MjData(self.m)
        self.hinges = [i for i, l in enumerate(L) if l["parent"] is not None]
        self.names = [L[i]["name"] for i in self.hinges]
        jid = {n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.names}
        self.qadr = {n: int(self.m.jnt_qposadr[j]) for n, j in jid.items()}
        self.lo = {L[i]["name"]: L[i]["lo"] for i in self.hinges}
        self.hi = {L[i]["name"]: L[i]["hi"] for i in self.hinges}
        self.stand = {L[i]["name"]: L[i]["stand"] for i in self.hinges}
        body_of = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, l["name"]) for l in L]
        for i in reversed(range(len(L))):
            if body_of[i] < 0:
                body_of[i] = body_of[next(c for c, l in enumerate(L) if l["parent"] == i)]
        self.body_of = body_of
        self.idx = {l["name"]: i for i, l in enumerate(L)}
        self.paw = {leg: (p["link"], np.array(p["paw"])) for leg, p in zip(LEGS, spec["paws"])}
        self.paw_r = {leg: next(s["radius"] for s in L[p["link"]]["shapes"] if s["paw"] is not None)
                      for leg, p in zip(LEGS, spec["paws"])}
        head = self.idx["head"]
        skull = np.array(next(s for s in L[head]["shapes"] if s["kind"] == "capsule")["b"])
        self.skull = skull / np.linalg.norm(skull)
        ga = json.load(open(os.path.join(ROOT, "assets", "reference", "cat-gait-angles.json")))["gaits"]["walk"]
        self.curves = ga["joints"]
        self.src_duty = {"F": ga["duty"]["fore"], "H": ga["duty"]["hind"]}
        self.walk = json.load(open(os.path.join(ROOT, "assets", "reference", "cat-reference.json")))["gaits"]["walk"]
        self.v, self.f, self.duty = gait_clock()
        self.ht = {k: v["mean"] for k, v in json.load(open(HEADTAIL))["curves"].items() if v["locked"]}
        self.head_y0 = 0.0
        self.q = np.zeros(self.m.nq)
        self.q[3] = 1.0
        for n in self.names:
            self.q[self.qadr[n]] = self.stand[n]
        # The girdle joints (shoulder: the humerus's origin; hip: the femur's), forward of the root at rest.
        self.set_root(np.zeros(3), np.array([1.0, 0, 0, 0]))
        self.fk()
        self.girdle_z = {leg: self.pos(("humerus_" if leg[1] == "F" else "femur_") + self.side(leg))[2]
                         for leg in LEGS}

    # --- kinematics --------------------------------------------------------------------------------------
    @staticmethod
    def side(leg):
        return "l" if leg[0] == "L" else "r"

    def set_root(self, p, q):
        self.q[:3], self.q[3:7] = p, q

    def fk(self):
        self.d.qpos[:] = self.q
        mujoco.mj_kinematics(self.m, self.d)

    def pos(self, name):
        return self.d.xpos[self.body_of[self.idx[name]]].copy()

    def rot(self, name):
        return self.d.xquat[self.body_of[self.idx[name]]].copy()

    def paw_pos(self, leg):
        link, off = self.paw[leg]
        b = self.body_of[link]
        return self.d.xpos[b] + qrot(self.d.xquat[b], off)

    def nose_down(self):
        return math.degrees(-math.asin(np.clip(qrot(self.rot("head"), self.skull)[1], -1, 1)))

    def angles(self, leg):
        """The published joint angles of a leg (deg) at the pose now."""
        s = self.side(leg)
        if leg[1] == "F":
            dors, sho, elb = self.pos("scapula_" + s), self.pos("humerus_" + s), self.pos("forearm_" + s)
            paw = self.paw_pos(leg)
            v = dors - sho
            return np.array([math.degrees(math.atan2(v[2], v[1])), included(dors, sho, elb),
                             included(sho, elb, paw) + ELBOW_OFFSET])
        hip, knee, hock = self.pos("femur_" + s), self.pos("tibia_" + s), self.pos("tarsus_" + s)
        paw = self.paw_pos(leg)
        a = math.radians(PELVIS_LINE_DEG)
        crest = hip + qrot(self.rot("pelvis"), np.array([0.0, math.sin(a), -math.cos(a)]))
        return np.array([included(crest, hip, knee), included(hip, knee, hock),
                         included(knee, hock, paw) + ANKLE_OFFSET])

    # --- the published curves ----------------------------------------------------------------------------
    def own_phase(self, leg, ph):
        return (ph - OFFSET[leg]) % 1.0

    def curve(self, name, q, kind):
        """A curve's mean and sd at a limb's own env phase q (0 = touchdown), time-warped to the env's duty."""
        c = self.curves[name]
        d_env, d_src = self.duty[kind], self.src_duty[kind]
        s = q / d_env * d_src if q < d_env else d_src + (q - d_env) / (1 - d_env) * (1 - d_src)
        x = np.linspace(0, 1, len(c["mean"]))
        return float(np.interp(s, x, c["mean"])), float(np.interp(s, x, c["sd"]))

    def dev(self, name, ph):
        """The measured stride curve `name` (deviation from its mean) at stride phase ph; 0 for a channel with no
        phase-locked harmonic."""
        c = self.ht.get(name)
        if c is None:
            return 0.0
        n = len(c)
        x = (ph % 1.0) * n
        i = int(x) % n
        return c[i] + (x - int(x)) * (c[(i + 1) % n] - c[i])

    def trunk_pitch(self, ph):
        c = self.curves["trunk_pitch"]
        return float(np.interp(ph, np.linspace(0, 1, len(c["mean"])), c["mean"]))

    # --- the targets -------------------------------------------------------------------------------------
    def root_at(self, ph, y0, pitch0=0.0, cycles=0):
        t = (ph + cycles) / self.f
        bob = 0.5 * BOB_PP * math.cos(4 * math.pi * (ph - BOB_PEAK))
        # The back's measured flexion turns the pelvis the other way from the lumbar joints (set_back), so the shoulder
        # girdle keeps the pose the trunk_pitch curve gives it and the paws stay reachable (the plant's shoulder is
        # at its scapula limit in stance; the other way round the forelegs miss by 13 mm).
        return np.array([0.0, y0 + bob, -self.v * t]), qx(pitch0 + self.trunk_pitch(ph) + self.dev("spine_flex_deg", ph))

    def stance(self, leg, ph):
        return self.own_phase(leg, ph) < self.duty[leg[1]]

    def paw_target(self, leg, ph, c, cycles=0):
        """Where the paw is: planted through stance `c` m ahead of its girdle joint at mid-stance."""
        kind = leg[1]
        d, T = self.duty[kind], 1 / self.f
        q = self.own_phase(leg, ph)
        t_now = (ph + cycles) * T
        t_td = t_now - q * T  # this stride's touchdown
        L = self.v * T
        z_mid = -self.v * (t_td + 0.5 * d * T) + self.girdle_z[leg] - c  # forward is -z
        w = self.walk["step_width_m"]["fore" if kind == "F" else "hind"]
        x = (-0.5 if leg[0] == "L" else 0.5) * 0.5 * (w[0] + w[1])
        r = self.paw_r[leg]
        if q < d:
            return np.array([x, r, z_mid])
        u = (q - d) / (1 - d)
        s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        lift = self.walk["paw_clearance_m"]["value"] * 64 * u ** 3 * (1 - u) ** 3
        return np.array([x, r + lift, z_mid - L * s])

    def shoulder_height(self, y0, pitch0):
        """The shoulder joint's height with the root at y0 and pitched pitch0 (deg), the curve's pitch at 0."""
        self.set_root(np.array([0.0, y0, 0.0]), qx(pitch0))
        self.fk()
        return float(self.pos("humerus_l")[1])

    def register(self, c):
        """The hind print ahead of the same side's fore print before it, of a stride (+ = hind ahead)."""
        lf = self.paw_target("LF", OFFSET["LF"], c["F"])
        lh = self.paw_target("LH", 0.0, c["H"], cycles=1)
        return -(lh[2] - lf[2]) / (self.v / self.f)

    # --- the solve ---------------------------------------------------------------------------------------
    def residual(self, leg, x, target, ph):
        kind = leg[1]
        for n, v in zip(self.chain(leg), x):
            self.q[self.qadr[n]] = v
        self.fk()
        q = self.own_phase(leg, ph)
        r = [(self.paw_pos(leg) - target) / PAW_W]
        ang = self.angles(leg)
        for a, name in zip(ang, CURVES[kind]):
            m, sd = self.curve(name, q, kind)
            r.append([(a - m) / sd])
        return np.concatenate(r)

    def chain(self, leg):
        return [n + "_" + self.side(leg) for n in CHAINS[leg[1]]]

    def solve_leg(self, leg, x, target, ph, iters=12):
        names = self.chain(leg)
        lo = np.array([self.lo[n] for n in names])
        hi = np.array([self.hi[n] for n in names])
        lam = 1e-3
        r = self.residual(leg, x, target, ph)
        cost = r @ r
        for _ in range(iters):
            J = np.zeros((len(r), len(x)))
            for j in range(len(x)):
                xp = x.copy()
                xp[j] += 1e-5
                J[:, j] = (self.residual(leg, xp, target, ph) - r) / 1e-5
            A = J.T @ J
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
            xn = np.clip(x + step, lo, hi)
            rn = self.residual(leg, xn, target, ph)
            if rn @ rn < cost:
                x, r, cost, lam = xn, rn, rn @ rn, lam * 0.3
                if np.abs(step).max() < 1e-7:
                    break
            else:
                lam *= 10
        self.residual(leg, x, target, ph)
        return x, cost

    def set_back(self, ph):
        """Spine flexion (arched = front end nose-down, shared by the lumbar joints) and the tail's angle."""
        for n in LUMBAR:
            self.q[self.qadr[n]] = self.stand[n] - math.radians(self.dev("spine_flex_deg", ph)) / len(LUMBAR)
        self.q[self.qadr["tail_1.pitch"]] = self.stand["tail_1.pitch"] - math.radians(self.dev("tail_deg", ph))

    def head_mean_y(self, y0, pitch0):
        """Mean height of the head joint over the stride with the neck at its stand angles."""
        ys = []
        for k in range(FRAMES):
            ph = k / FRAMES
            p, q = self.root_at(ph, y0, pitch0)
            self.set_root(p, q)
            self.set_back(ph)
            for n in NECK:
                self.q[self.qadr[n]] = self.stand[n]
            self.fk()
            ys.append(self.pos("head")[1])
        return float(np.mean(ys))

    def pose_frame(self, k, y0, pitch0, c, xs, cycles=0):
        """Frame k's pose (into self.q): the root, back, tail, neck and head, every leg solved (warm-started from xs)."""
        ph = k / FRAMES
        p, q = self.root_at(ph, y0, pitch0, cycles)
        self.set_root(p, q)
        self.set_back(ph)
        # The neck's pitch joints (equal shares) put the head joint at its mean height plus the measured curve.
        want = self.head_y0 + self.dev("head_height_m", ph)
        if "head_height_m" in self.ht:
            x = 0.0
            for _ in range(4):
                for n in NECK:
                    self.q[self.qadr[n]] = self.stand[n] + x
                self.fk()
                e = self.pos("head")[1] - want
                for n in NECK:
                    self.q[self.qadr[n]] = self.stand[n] + x + 1e-3
                self.fk()
                x -= e / ((self.pos("head")[1] - want - e) / 1e-3)
            for n in NECK:
                self.q[self.qadr[n]] = self.stand[n] + x
        else:
            for n in NECK:
                self.q[self.qadr[n]] = self.stand[n]
        self.q[self.qadr["head.pitch"]] = self.stand["head.pitch"]
        self.fk()
        self.q[self.qadr["head.pitch"]] += math.radians(self.nose_down() - NOSE_DOWN_DEG - self.dev("head_nose_down_deg", ph))
        costs = {}
        for leg in LEGS:
            xs[leg], costs[leg] = self.solve_leg(leg, xs[leg], self.paw_target(leg, ph, c[leg[1]], cycles), ph)
        return costs

    def init_x(self, leg):
        return np.array([self.stand[n] for n in self.chain(leg)])

    def cycle(self, y0, pitch0, c, legs=LEGS, passes=2):
        """Every frame's leg solutions, two passes around the stride (the second warm-started by the first)."""
        xs = {leg: self.init_x(leg) for leg in LEGS}
        out = []
        for pss in range(passes):
            out = []
            for k in range(FRAMES):
                ph = k / FRAMES
                p, q = self.root_at(ph, y0, pitch0)
                self.set_root(p, q)
                cost = 0.0
                for leg in legs:
                    xs[leg], cst = self.solve_leg(leg, xs[leg], self.paw_target(leg, ph, c[leg[1]]), ph)
                    cost += cst
                out.append(({leg: xs[leg].copy() for leg in legs}, cost))
        return out


def fit(ref, start=None, rounds=3):
    """The root's mean height and pitch and each girdle's paw placement whose joints best fit the curves:
    coordinate descent over the four, each on a grid that halves every round (the left legs; the right ones
    are their mirror half a stride later)."""
    p = dict(start or {"y0": 0.228, "pitch0": 0.0, "F": 0.0, "H": 0.0})
    steps = {"y0": 0.006, "pitch0": 2.0, "F": 0.015, "H": 0.015}

    def cost(q):
        c = {"F": q["F"], "H": q["H"]}
        gap = max(0.0, REGISTER_MIN - ref.register(c))
        return sum(x[1] for x in ref.cycle(q["y0"], q["pitch0"], c, legs=("LF", "LH"), passes=1)) + 1e6 * gap ** 2

    best = cost(p)
    for _ in range(rounds):
        for key in ("y0", "pitch0", "F", "H"):
            for sgn in (1, -1):
                while True:
                    q = dict(p)
                    q[key] += sgn * steps[key]
                    if abs(q["pitch0"]) > PITCH0_MAX or not HIP_BAND[0] <= q["y0"] <= HIP_BAND[1]:
                        break
                    if not SHOULDER_BAND[0] <= ref.shoulder_height(q["y0"], q["pitch0"]) <= SHOULDER_BAND[1]:
                        break
                    c = cost(q)
                    if c >= best:
                        break
                    p, best = q, c
            steps[key] /= 2
    p["cost"] = best
    return p


def build(ref, params):
    y0, pitch0, c = params["y0"], params["pitch0"], {"F": params["F"], "H": params["H"]}
    ref.head_y0 = ref.head_mean_y(y0, pitch0)
    xs = {leg: ref.init_x(leg) for leg in LEGS}
    for k in range(FRAMES):  # warm-up pass
        ref.pose_frame(k, y0, pitch0, c, xs)
    frames = []
    for k in range(FRAMES):
        ph = k / FRAMES
        costs = ref.pose_frame(k, y0, pitch0, c, xs)
        ref.fk()
        f = {
            "phase": ph,
            "root_pos": ref.q[:3].tolist(), "root_quat": ref.q[3:7].tolist(),
            "hinges": [float(ref.q[ref.qadr[n]]) for n in ref.names],
            "paws": [ref.paw_pos(leg).tolist() for leg in LEGS],
            "paw_targets": [ref.paw_target(leg, ph, c[leg[1]]).tolist() for leg in LEGS],
            "head": ref.pos("head").tolist(), "nose_down_deg": ref.nose_down(),
            "stance": [bool(ref.stance(leg, ph)) for leg in LEGS],
            "angles": {leg: dict(zip(CURVES[leg[1]], ref.angles(leg).round(2).tolist())) for leg in LEGS},
            "curves": {leg: {n: ref.curve(n, ref.own_phase(leg, ph), leg[1])
                             for n in CURVES[leg[1]] + (("carpus", "mcp") if leg[1] == "F" else ("mtp",))}
                       for leg in LEGS},
            "trunk_pitch_deg": pitch0 + ref.trunk_pitch(ph),
            "cost": {k_: round(float(v), 3) for k_, v in costs.items()},
        }
        frames.append(f)
    # Rates: periodic central differences (the root's forward motion carried across the seam).
    T = 1 / HZ
    H = np.array([f["hinges"] for f in frames])
    dH = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) / (2 * T)
    P = np.array([f["root_pos"] for f in frames])
    L = ref.v / ref.f
    nxt, prv = np.roll(P, -1, 0), np.roll(P, 1, 0)
    nxt[-1, 2] -= L
    prv[0, 2] += L
    dP = (nxt - prv) / (2 * T)
    Q = np.array([f["root_quat"] for f in frames])
    pitch = 2 * np.arctan2(Q[:, 1], Q[:, 0])
    dpitch = (np.roll(pitch, -1) - np.roll(pitch, 1)) / (2 * T)
    for f, h, p, w in zip(frames, dH, dP, dpitch):
        f["hinge_rates"] = h.tolist()
        f["root_vel"] = p.tolist()
        f["root_angvel"] = [float(w), 0.0, 0.0]
    meta = {
        "speed_mps": ref.v, "stride_hz": ref.f, "frames": FRAMES, "hz": HZ, "stride_length_m": L,
        "duty": ref.duty, "touchdown_phase": OFFSET, "legs": list(LEGS),
        "root_height_m": y0, "root_pitch_mean_deg": pitch0, "paw_ahead_of_girdle_at_midstance_m": c,
        "step_width_m": {k: sum(ref.walk["step_width_m"][k]) / 2 for k in ("fore", "hind")},
        "paw_clearance_m": ref.walk["paw_clearance_m"]["value"], "pelvis_bob_pp_m": BOB_PP,
        "nose_down_deg": NOSE_DOWN_DEG, "elbow_offset_deg": ELBOW_OFFSET, "ankle_offset_deg": ANKLE_OFFSET,
        "pelvis_line_deg": PELVIS_LINE_DEG,
        "held": "means: head 20 deg nose-down in space, spine and tail at the stand angles (the published head, "
                "spine and tail entries are placeholders); channels without a phase-locked harmonic are held "
                "entirely",
        "headtail": {k: {"pp": v["pp"], "strides": v["strides"], "locked": v["locked"]}
                     for k, v in json.load(open(HEADTAIL))["curves"].items()},
        "no_joint": "carpus, mcp (fore) and mtp (hind) curves are recorded in `curves`; the plant has no such joint",
        "quat": "w x y z", "forward": "-z",
    }
    return {"meta": meta, "hinges": ref.names, "frames": frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("GPU_CAT_MODEL31", os.path.join(ROOT, ".scratch", "gpu31",
                                                                                         "model.json")))
    ap.add_argument("--out", default=os.path.join(HERE, "walk-ref.json"))
    ap.add_argument("--params", default="", help="JSON {y0, F, H}: skip the fit")
    a = ap.parse_args()
    ref = Ref(a.model)
    params = json.loads(a.params) if a.params else fit(ref)
    print(json.dumps({"fit": params}), flush=True)
    out = build(ref, params)
    with open(a.out, "w") as f:
        json.dump(out, f)
    worst = max(max(fr["cost"].values()) for fr in out["frames"])
    miss = max(np.linalg.norm(np.array(fr["paws"]) - np.array(fr["paw_targets"]), axis=1).max() for fr in out["frames"])
    print(json.dumps({"out": a.out, "worst_leg_cost": worst, "worst_paw_miss_mm": round(1000 * miss, 2)}))


if __name__ == "__main__":
    main()
