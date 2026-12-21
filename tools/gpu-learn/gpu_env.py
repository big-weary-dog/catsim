"""learned-walk's env (src/physcat/learn/env.rs, the `physcat-learn-env` server) on MuJoCo Warp: the same
observation and action (18-body: 87 and 34; `--body 31`: 251 and 116), reward terms, resets and ends, served
through the same `Envs` interface as
learned-walk's `tools/learn/train.py`, so its PPO, eval and play scripts run on the GPU env unchanged
(`run_learn.py` swaps their `Envs` for this one).

Goals and courses (`--goals`, `--course`, `--goal-arc`) and `--speed-hold` are the Rust env's, drawn from this
env's own generator (so the same seed gives other goals than the Rust env's). `--sweeps` is the ABA solve's and is ignored here. The torque self-check (`C`) is exact by
construction (the env boxes every torque at its cap), so it reports the worst delivered/cap ratio (≤ 1) and no
over-cap steps; outside forces are 0 (only `qfrc_applied` at the hinges is ever written).

`--round-cone`: the friction cone is round, as the game solver's; without it MuJoCo's default pyramid, which grips
0.71 as much on the diagonal (engine gap, `docs/battery.md`).

Domain randomisation (`--dr`, this env's own; per world, drawn at each reset):
- floor friction uniform in `--friction` (as the Rust env; combined with each shape's own by avian's average);
- every body's mass and inertia × U(1 − m, 1 + m), `--dr-mass m`;
- contact stiffness: solref time constant × U(1/s, s), `--dr-stiff s`;
- action latency: the action applied 0 to `--dr-latency n` physics substeps late (480 Hz), per world;
- motor strength: every hinge's Hill caps × U(1 − s, 1 + s), `--dr-motor s` (any run, not only `--dr`).

Terrain (`--terrain p`): a share p of resets lays static boxes about the spawn, each world its own: `STEPS`
platforms (tops 2-6 cm) to step up onto and down off, and `ROUGH` tiles (tops 0.5-1.5 cm) as roughness. `--rough-mm lo hi`
draws the tiles' tops in [lo, hi] mm instead. The rest keep the flat floor (the boxes parked far away).

Slopes (`--slope p g`): a share p of resets tilts the floor plane itself into an incline of grade U(0, g)
rising toward a uniform direction, through a point 0.2 m × grade below the spawn (so the cat lands on it);
those worlds lay no terrain boxes. Gravity stays along -Y, as on the game's ramps. Measures of height (the trunk-height band and the fall,
the `height` term, the imitation's pelvis-height kernel) and the observed trunk height are over the ground
under the trunk, as the game's (`walk.rs` `observe`); so are the body-touch and clearance lines and the swing
paws' clearance (each shape over the ground under it), and the trunk's pitch and roll bands are over the
incline's own pitch and roll along the trunk's heading.

Standing (`--stop-p p`): each draw of the asked speed (`--speeds`, at reset and at each `--speed-hold`) is 0
with chance p. At speed 0 the gait table asks every paw to stand (`contact_ok`, `stance_speed`, `swing_load`
and the stance constraints read it so), no heading or goal is asked of the cat (`heading` 1, `reached` 0, no
head yaw allowed for the turn), the imitation kernels score the stand clip (`imitate.Ref.set_stand`), and no
reset starts on the stride (RSI). The gait clock runs on at the game's rate for speed 0, as in the game.

Pushes (`--push v s_min s_max`, any run): every U(s_min, s_max) s each world's root gets a horizontal velocity
change of U(0, v) m/s in a random direction. The start noise (`noise`, rad) can be changed between steps; it
applies at the next reset.

Constraints (`Envs.cons`, n × 23, each ≤ 0 when kept; read by `cat_train.py`, `info["constraints"]` names them):
a non-paw shape under the touch line (by how many mm); each paw's stride-averaged load under `LOAD_MIN`; each
paw's stance and swing over `PHASE_MAX_STRIDES` stride periods; trunk height, pitch and roll outside their
bands; the lowest link without a paw (hocks, elbows, trunk, head, tail) under `CLEAR_MIN` (mm; `--clear-mm`
for a training margin); the head's angular rate in space (pitch, yaw, roll in the trunk's heading frame) over
`HEAD_RATE_MAX` (yaw also allowed the turn to the goal), its carriage in space (the skull's nose-down angle)
outside `CARRIAGE`, and its yaw and roll on the front trunk link from rest over `NECK_MAX` (the 31-body only;
always kept on the 18-body). No torque
constraint: every torque is already boxed at its Hill cap, and a muscle at its cap is normal
use. Measured before resets, so a world's last step counts.
"""

import json
import math
import os
import sys

import mujoco
import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imitate  # noqa: E402
import sim  # noqa: E402
from exam_measures import back_points, back_shape  # noqa: E402

DEV = sim.DEV
DECIMATION = 4
RANGE_RAD = 0.8
# The tarsus's range (walk.rs `TARSUS_RANGE_RAD`): wide enough for the reference walk's hock at its joint limit
# (-0.91 rad, stand 0.02).
TARSUS_RANGE_RAD = 0.95
HOLD_DAMPING_S = 0.03
SWING_S = 0.15
REACH_M = 0.15
# The constraint measures (`Envs.cons`, one column each, satisfied at ≤ 0) for Constraints as Terminations
# (`cat_train.py`): non-paw floor contact; per paw (LF RF LH RH) its load averaged over a stride under its
# floor, its stance and its swing over their longest; the trunk's height, pitch and roll outside their bands;
# the lowest link without a paw under the exam's 5 mm line; the head's rate in space and its angle on the trunk,
# each axis over its limit.
LEGS = ["LF", "RF", "LH", "RH"]
CONS = (["touch"] + [f"load_{l}" for l in LEGS] + [f"stance_{l}" for l in LEGS] + [f"swing_{l}" for l in LEGS]
        + ["height", "pitch", "roll", "clearance"]
        + [f"head_rate_{a}" for a in ("pitch", "yaw", "roll")] + ["head_carriage", "neck_yaw", "neck_roll"])
LOAD_MIN = 0.15            # body weights, each paw, averaged over a stride [E]
PHASE_MAX_STRIDES = 1.5    # stance and swing each at most this many stride periods
HEIGHT_BAND = (0.85, 1.10)  # × standing height [E]; `--height-min` sets the floor per run (the reference walk
# carries its trunk at 0.83-0.88)
PITCH_MAX = math.radians(10.0)  # [E]
ROLL_MAX = math.radians(8.0)    # [E]
CLEAR_MIN = 0.005  # m: the exam's "no body on floor" line for links without a paw (learned-walk's eval.py);
# `--clear-mm` trains with a margin over it
# The head held steady (Zubair et al. 2016, "Head movement during walking in the cat", Neuroscience 332, cats at
# 0.5–0.65 m/s): its angular rate in space, pitch yaw roll, rad/s: pitch's maximal 20–50 °/s; roll from its
# 1.5–3° oscillation at the ~3 Hz step [E]; yaw has no number there, and steering needs it [E].
HEAD_RATE_MAX = tuple(math.radians(x) for x in (50.0, 60.0, 30.0))
# The head's carriage in space, the skull's nose-down angle (its capsule's axis; 28° at rest), centre and half
# width, rad: the paper's 10–30° nose-down while walking, 5° more each side [E]. In space, not on the trunk: the
# band is the cat's, and a trunk-relative one let c6b carry its nose 63° down once its trunk pitched.
CARRIAGE = (math.radians(20.0), math.radians(15.0))
# The head on the trunk (front trunk link), from rest, yaw and roll, rad: roll from the paper's 0 ± 10° in
# space; yaw [E].
NECK_MAX = tuple(math.radians(x) for x in (15.0, 10.0))
# The head's yaw rate in space may also turn the cat toward its goal: the heading error spread over this, s [E].
TURN_S = 1.0
DOWN = 0.05
# Terrain boxes, half extents (x, y, z) m, fixed per box (the placement is per world): platforms and tiles,
# each 5 cm deep below its top, so a top of h puts the box's centre at h - 0.05.
_TG = np.random.default_rng(5)
STEPS = [(x, 0.05, z) for x, z in _TG.uniform(0.3, 0.8, (6, 2))]
ROUGH = [(x, 0.05, z) for x, z in _TG.uniform(0.08, 0.2, (12, 2))]
STEP_TOP = (0.02, 0.06)
ROUGH_TOP = (0.005, 0.015)
TERRAIN_R = 3.5  # m: box centres within this of the spawn
SLOPE_LIFT = 0.2  # m: the incline passes this × its grade under the spawn
TERMS = ["vx", "vz", "height", "up", "power", "act_rate", "yaw_rate", "saturated", "contact_ok", "speed_ask",
         "slip", "air", "heading", "stance_speed", "swing_load", "reached", "body_touch", "over_cap",
         "paw_width", "swing_cap", "pitch_track", "back_dip", "back_rise", "imit_pose", "imit_vel", "imit_paw",
         "imit_root"]
TRACK = ["paw_width", "swing_cap", "pitch_track", "back_dip", "back_rise"]
IMIT = TERMS[-4:]
# Tracking toward the published walk (exp kernels, each in [0, 1], 1 on target; rewarded by the stage's weights
# of the same names, 0 by default). `paw_width`: each loaded paw's lateral offset, across the asked heading, from
# its girdle's midline (pelvis or front thorax link origin) against half `gaits.walk.step_width_m` (fore, hind;
# the band's middle); `swing_cap`: each paw off the floor, its lowest point's height over `paw_clearance_m`;
# `pitch_track`: the trunk line's pitch about its stride mean (an EMA over a stride period) against
# `cat-gait-angles.json` walk trunk_pitch at the clock's LH phase; `back_dip`, `back_rise`: the back line's dip
# at the withers and rise over the loin (`exam_measures.back_shape`) against `body_shape.measures` (their values).
# Imitation (`--imitate <walk-ref.json>`, `imitate.py`): `IMIT`, DeepMimic's four kernels against the reference
# stride at the clock's phase (0 without a reference); `--rsi p` starts that share of resets on the reference
# at the drawn clock phase (reference state initialisation), the rest from the stand; `--imit-scale k` multiplies
# every kernel's scale.
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "reference")
_REF = json.load(open(os.path.join(REF, "cat-reference.json")))
_WALK = _REF["gaits"]["walk"]
PAW_HALF = tuple(0.25 * sum(_WALK["step_width_m"][k]) for k in ("fore", "fore", "hind", "hind"))  # LF RF LH RH
PAW_HALF_SIGMA = 0.04  # m; `--paw-sigma-mm` sets it per run
CLEARANCE = _WALK["paw_clearance_m"]["value"]
CLEARANCE_SIGMA = 0.04
PITCH_CURVE = json.load(open(os.path.join(REF, "cat-gait-angles.json")))["gaits"]["walk"]["joints"]["trunk_pitch"]
PITCH_SIGMA = math.radians(PITCH_CURVE["sd"][0])
_SHAPE = _REF["body_shape"]["measures"]
BACK_DIP = (_SHAPE["back_dip_at_withers_m"]["value"], 0.006)  # target, kernel width, m
BACK_RISE = (_SHAPE["back_rise_over_loin_m"]["value"], 0.01)
SCRATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".scratch")
# The exporter's model (`catsim-gpu-export [--body 31] model`): `GPU_CAT_MODEL`, or `GPU_CAT_MODEL31` with
# `--body 31`, else the scratch copies.
MODEL = os.environ.get("GPU_CAT_MODEL", os.path.join(SCRATCH, "gpu", "model.json"))
MODEL31 = os.environ.get("GPU_CAT_MODEL31", os.path.join(SCRATCH, "gpu31", "model.json"))


def stride_hz(v):
    return 1.85 * torch.clamp(v, min=0.05) ** 0.59


def gait(v):
    """env.rs `gait`, batched: (f, offsets (N,4), duties (N,4)); legs LF, RF, LH, RH."""
    n = v.shape[0]
    walk = v < 1.05
    trot = (v >= 1.05) & (v < 2.0)
    f_w = stride_hz(v)
    f_t = v / (0.64 + 0.16 * (v - 1.5))
    f_a = torch.clamp(2.8 + 0.3 * (v - 2.0), max=4.0)
    f = torch.where(walk, f_w, torch.where(trot, f_t, f_a))
    off = torch.empty(n, 4, device=v.device)
    off[:] = torch.tensor([0.75, 0.5, 0.0, 0.11], device=v.device)
    off[v < 2.5] = torch.tensor([0.5, 0.75, 0.0, 0.0], device=v.device)
    off[trot] = torch.tensor([0.52, 0.02, 0.0, 0.5], device=v.device)
    off[walk] = torch.tensor([0.25, 0.75, 0.0, 0.5], device=v.device)
    da = torch.clamp(0.42 - 0.08 * (v - 2.0), min=0.25)
    fore = torch.where(walk, 0.943 - 0.172 * f_w, torch.where(trot, 0.54 - 0.15 * (v - 1.5), da))
    hind = torch.where(walk, 0.888 - 0.173 * f_w, torch.where(trot, 0.49 - 0.15 * (v - 1.5), da))
    duty = torch.stack([fore, fore, hind, hind], -1)
    return f, off, duty


def arg(extra, name, default):
    if name in extra:
        return float(extra[extra.index(name) + 1])
    return default


def pair(extra, name):
    if name in extra:
        i = extra.index(name)
        return float(extra[i + 1]) / 1000.0, float(extra[i + 2]) / 1000.0
    return None


def rot(q, v):
    return sim.qmul_vec(q, v)


def qmul(a, b):
    """Quaternion products a ⊗ b (w, x, y, z)."""
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat([aw * bw - (av * bv).sum(-1, keepdim=True),
                      aw * bv + bw * av + torch.cross(av, bv, dim=-1)], -1)


def qinv(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


class Envs:
    """`train.Envs`'s interface on MuJoCo Warp. Arrays in and out are numpy, as the Rust server's."""

    def __init__(self, n, threads=0, seed=1, binary=None, extra=()):
        extra = list(extra)
        self.n = n
        self.episode = int(arg(extra, "--episode", 600))
        self.noise = arg(extra, "--noise", 30) / 1000.0
        self.tau = arg(extra, "--tau-ms", 0) / 1000.0
        # How near the floor a non-paw shape counts as touching it, m (the ABA env's 0.5 mm by default). The
        # ABA's paws sink about 1 mm deeper while walking than MuJoCo's, so training here with a margin
        # (1.5 mm) keeps the limb capsules off the ABA's floor.
        self.touch_m = arg(extra, "--touch-mm", 0.5) / 1000.0
        self.height_min = arg(extra, "--height-min", HEIGHT_BAND[0])
        self.clear_m = arg(extra, "--clear-mm", CLEAR_MIN * 1000.0) / 1000.0
        self.paw_sigma = arg(extra, "--paw-sigma-mm", PAW_HALF_SIGMA * 1000.0) / 1000.0
        self.friction = pair(extra, "--friction") or (1.0, 1.0)
        self.speeds = pair(extra, "--speeds")
        self.speed_hold = pair(extra, "--speed-hold")
        self.goal_range = pair(extra, "--goals")
        self.course_len = int(arg(extra, "--course", 0))
        self.goal_arc = math.radians(arg(extra, "--goal-arc", 360))
        self.dr = "--dr" in extra
        self.dr_mass = arg(extra, "--dr-mass", 0.0)
        self.dr_stiff = arg(extra, "--dr-stiff", 1.0)
        self.dr_latency = int(arg(extra, "--dr-latency", 0))
        self.ref_path = extra[extra.index("--imitate") + 1] if "--imitate" in extra else None
        self.rsi = arg(extra, "--rsi", 0.0)
        self.imit_scale = arg(extra, "--imit-scale", 1.0)
        self.stop_p = arg(extra, "--stop-p", 0.0)
        self.dr_motor = arg(extra, "--dr-motor", 0.0)
        self.terrain_p = arg(extra, "--terrain", 0.0)
        self.rough_top = pair(extra, "--rough-mm") or ROUGH_TOP
        if "--slope" in extra:
            i = extra.index("--slope")
            self.slope = (float(extra[i + 1]), float(extra[i + 2]))
        else:
            self.slope = None
        if "--push" in extra:
            i = extra.index("--push")
            self.push = tuple(float(x) for x in extra[i + 1:i + 4])
        else:
            self.push = None
        self.gen = torch.Generator(device=DEV)
        self.gen.manual_seed(int(seed) * 7919 + 17)
        batch = ["geom_friction", "geom_solref", "body_mass", "body_inertia"]
        terrain = STEPS + ROUGH if self.terrain_p > 0 else []
        # Contact softness: MuJoCo's solref (time constant s, damping ratio), `GPU_CAT_SOLREF` "0.005 1".
        solref = tuple(float(x) for x in os.environ.get("GPU_CAT_SOLREF", "0.005 1").split())
        body31 = int(arg(extra, "--body", 18)) == 31
        cat = sim.Cat(MODEL31 if body31 else MODEL, n, batch=batch, solref=solref, terrain=terrain,
                      nconmax_per_world=48 if terrain else 24,
                      cone="elliptic" if "--round-cone" in extra else "pyramidal")
        self.cat = cat
        spec = cat.spec
        L = spec["links"]
        H = len(cat.hinges)
        self.H = H
        self.no, self.na = 10 + 2 * H + 4 + 2 + H + 1 + 2 + H, 2 * H
        self.nk = len(TERMS)
        hz = spec["physics_hz"]
        self.dt_ctrl = DECIMATION / hz
        self.subs = DECIMATION * cat.substeps
        self.h = cat.h
        paws = [None] * len(L)
        for p in spec["paws"]:
            r = next(s["radius"] for s in L[p["link"]]["shapes"] if s["paw"] is not None)
            paws[p["link"]] = [*p["paw"], r]
        self.info = {
            "obs": self.no, "act": self.na, "terms": TERMS, "dt": self.dt_ctrl, "envs": n,
            "episode": self.episode, "bodies": len(L), "names": [l["name"] for l in L],
            "hinges": [L[i]["name"] for i in cat.hinges],
            "parents": [-1 if l["parent"] is None else l["parent"] for l in L],
            "paws": paws, "coms": [[c - o for c, o in zip(l["com"], l["origin"])] for l in L],
            "engine": "mujoco_warp", "constraints": CONS, "body": 31 if body31 else 18,
            "mirror": [L[i].get("mirror", 1.0) for i in cat.hinges],
            "trunk": [spec.get("rear", 0), spec.get("front", 1)], "paw_links": [p["link"] for p in spec["paws"]],
        }
        self.rear, self.front = spec.get("rear", 0), spec.get("front", 1)
        self.head = next((i for i, l in enumerate(L) if l["name"] == "head"), None)
        # The head's limits now (`HEAD_RATE_MAX`, the carriage's half width, `NECK_MAX`); a trainer may loosen
        # them and ramp them in.
        self.head_lim = torch.tensor(HEAD_RATE_MAX + CARRIAGE[1:] + NECK_MAX, device=DEV)
        if self.head is not None:
            skull = next(sh for sh in L[self.head]["shapes"] if sh["kind"] == "capsule")["b"]
            self.skull = torch.nn.functional.normalize(torch.tensor(skull, device=DEV), dim=0)
        self.stand = cat.stand
        self.range = torch.tensor([TARSUS_RANGE_RAD if L[i]["name"].startswith("tarsus") else RANGE_RAD
                                   for i in cat.hinges], device=DEV)
        self.k0 = cat.k
        # Paws: link, paw centre and com from the origin (rest axes).
        self.paw_link = [p["link"] for p in spec["paws"]]
        self.paw_off = torch.tensor([p["paw"] for p in spec["paws"]], device=DEV, dtype=torch.float32)
        self.paw_com = torch.tensor([p["com"] for p in spec["paws"]], device=DEV, dtype=torch.float32)
        # Non-paw shapes for body_touch: per geom, capsule or sphere, and whether its link carries a paw.
        mjm = cat.mjm
        self.np_geoms, self.np_caps, self.np_carries = [], [], []
        for g in range(mjm.ngeom):
            b = mjm.geom_bodyid[g]
            if b == 0 or cat.paw_lut[g].item() >= 0:
                continue
            link = next(i for i, l in enumerate(L) if cat.body_of[i] == b and l["mass"] > 0)
            self.np_geoms.append(g)
            self.np_caps.append(mjm.geom_type[g] == 3)
            self.np_carries.append(any(s["paw"] is not None for s in L[link]["shapes"]))
        self.np_geoms = torch.tensor(self.np_geoms, device=DEV)
        self.np_caps = torch.tensor(self.np_caps, device=DEV)
        self.np_carries = torch.tensor(self.np_carries, device=DEV)
        self.geom_size = torch.tensor(mjm.geom_size, device=DEV, dtype=torch.float32)[self.np_geoms]
        self.geom_xpos = wp.to_torch(cat.d.geom_xpos)
        self.geom_xquat = wp.to_torch(cat.d.geom_xquat)
        # DR bases: each geom's own friction (from the combined-with-1.0 export: own = 2c − 1), solref,
        # masses and inertias.
        self.own_fric = 2.0 * torch.tensor(mjm.geom_friction[:, 0], device=DEV, dtype=torch.float32) - 1.0
        self.solref0 = torch.tensor(mjm.geom_solref, device=DEV, dtype=torch.float32)
        self.mass0 = torch.tensor(mjm.body_mass, device=DEV, dtype=torch.float32)
        self.inertia0 = torch.tensor(mjm.body_inertia, device=DEV, dtype=torch.float32)
        self.fric_t = wp.to_torch(cat.m.geom_friction)
        self.solref_t = wp.to_torch(cat.m.geom_solref)
        self.mass_t = wp.to_torch(cat.m.body_mass)
        if terrain:
            # A static geom's world position is MuJoCo Warp's data, set once and never recomputed from the
            # model's geom_pos, so each world's boxes are placed there.
            self.tgeoms = torch.tensor(cat.terrain_geoms, device=DEV)
            self.thalf = torch.tensor(terrain, device=DEV, dtype=torch.float32)
            self.tpos_t = wp.to_torch(cat.d.geom_xpos)
            self.tpark = self.tpos_t[0, self.tgeoms].clone()
        self.inertia_t = wp.to_torch(cat.m.body_inertia)
        z = lambda *s: torch.zeros(*s, device=DEV)
        # Each world's incline (`--slope`): grade, uphill direction (x, z) and height at the spawn; 0 is flat.
        self.sl_g, self.sl_u, self.sl_y0 = z(n), z(n, 2), z(n)
        if self.slope is not None:
            self.floor = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            self.floor_q0 = self.geom_xquat[0, self.floor].clone()
        self.t = torch.zeros(n, dtype=torch.long, device=DEV)
        self.push_at = torch.full((n,), 2 ** 62, dtype=torch.long, device=DEV)
        self.last = z(n, self.na)
        self.active = z(n, self.na)
        self.phase = z(n)
        self.v_ask = torch.full((n,), 0.4, device=DEV)
        self.ask_speed = 0.4
        self.air = z(n, 4)
        self.was_down = torch.ones(n, 4, dtype=torch.bool, device=DEV)
        self.latency = torch.zeros(n, dtype=torch.long, device=DEV)
        self.queue = z(max(self.dr_latency, 0) + 1, n, self.na)
        self.worst = 0.0
        self.checked = 0
        self.steps = 0
        self.touch_steps = 0
        self.clearance = math.inf
        self.loads = z(n, 4)
        self.rows = torch.arange(n, device=DEV)
        self.a_in = z(n, self.na)
        self.out_power, self.out_sat, self.out_worst = z(n), z(n), z(n)
        self.stance_t = z(n, 4)
        self.load_avg = torch.full((n, 4), 0.25, device=DEV)
        self.cons = z(n, len(CONS))
        self.graph = None
        # Goals: the asked one (x, z; NaN with none), its index, how many reached, and the course's first
        # max(course, 1) goals as drawn; the asked speed's next draw (control step, `--speed-hold`).
        self.goal = torch.full((n, 2), math.nan, device=DEV)
        self.goal_i = torch.zeros(n, dtype=torch.long, device=DEV)
        self.reached = torch.zeros(n, dtype=torch.long, device=DEV)
        self.course_xz = torch.full((n, max(self.course_len, 1), 2), math.nan, device=DEV)
        self.speed_until = torch.full((n,), 2 ** 62, dtype=torch.long, device=DEV)
        # Tracking terms: paw radii, the back line's points, the pitch curve and each env's stride-mean pitch.
        self.paw_r = torch.tensor([paws[l][3] for l in self.paw_link], device=DEV)
        self.paw_half = torch.tensor(PAW_HALF, device=DEV)
        bp = back_points(L)
        self.back_link = [i for i, _ in bp]
        self.back_off = torch.tensor(np.array([o for _, o in bp]), device=DEV, dtype=torch.float32)
        self.pitch_curve = torch.tensor(np.radians(PITCH_CURVE["mean"]), device=DEV, dtype=torch.float32)
        self.pitch_mean = z(n)
        self.ref = imitate.Ref(self.ref_path, self.info["hinges"], DEV, self.imit_scale) if self.ref_path else None
        if self.ref is not None:
            assert imitate.phase_ok(self.ref.meta), "the reference is not on the env's walk clock"
            self.ref.set_stand(cat.stand, *cat.rest_root, cat.rest_paws)

    # --- helpers ---------------------------------------------------------------------------------------
    def _u(self, *shape):
        return torch.rand(*shape, device=DEV, generator=self.gen)

    def _states(self):
        c = self.cat
        c.forward()
        self.loads = c.paw_loads()
        a0, q0 = c.body(self.rear)
        a1, q1 = c.body(self.front)
        v0, _ = c.com_vel(self.rear)
        v1, w1 = c.com_vel(self.front)
        return a0, a1, q1, (v0 + v1) * 0.5, w1

    def _draw_speed(self, m):
        """`m` asked speeds: uniform in `--speeds`, or 0 with chance `--stop-p`."""
        lo, hi = self.speeds
        v = lo + (hi - lo) * self._u(m)
        return torch.where(self._u(m) < self.stop_p, torch.zeros_like(v), v)

    def _terrain(self, idx):
        """Lays each world in `idx` its terrain (with chance `--terrain`, else parks it): boxes centred uniform
        in a disc of `TERRAIN_R` about the spawn, clear of the spawn, their tops drawn in their ranges."""
        m, k = idx.numel(), len(self.tgeoms)
        pos = self.tpark.expand(m, k, 3).clone()
        on = (self._u(m) < self.terrain_p) & (self.sl_g[idx] == 0)
        ns = len(STEPS)
        r_lo, r_hi = self.rough_top
        top = torch.cat([STEP_TOP[0] + (STEP_TOP[1] - STEP_TOP[0]) * self._u(m, ns),
                         r_lo + (r_hi - r_lo) * self._u(m, k - ns)], 1)
        clear = self.thalf[:, [0, 2]].norm(dim=1) + 0.4  # the box's corner 0.4 m from the spawn at least
        r = clear + (TERRAIN_R - clear).clamp(min=0) * self._u(m, k).sqrt()
        a = 2 * math.pi * self._u(m, k)
        x0, z0 = self.cat.qpos0[0], self.cat.qpos0[2]
        laid = torch.stack([x0 + r * torch.sin(a), top - self.thalf[:, 1], z0 - r * torch.cos(a)], -1)
        pos[on] = laid[on]
        self.tpos_t[idx.unsqueeze(1), self.tgeoms.unsqueeze(0)] = pos

    def _slope(self, idx):
        """Tilts each world in `idx`'s floor plane (with chance `--slope`'s p, else levels it): grade U(0, g)
        rising toward a uniform direction, through the point `SLOPE_LIFT` × grade under the spawn."""
        m = idx.numel()
        p, g_max = self.slope
        g = g_max * self._u(m) * (self._u(m) < p).float()
        a = 2 * math.pi * self._u(m)
        self.lay_slope(idx, g, torch.sin(a), -torch.cos(a))

    def lay_slope(self, idx, g, ux, uz):
        """Tilts the floor of each world in `idx` to grade g (m) rising toward (ux, uz), each a tensor of m."""
        m = idx.numel()
        self.sl_g[idx], self.sl_u[idx], self.sl_y0[idx] = g, torch.stack([ux, uz], 1), -SLOPE_LIFT * g
        # The plane's normal (local z) from +Y, tilted by atan(g) about (−uz, 0, ux): (−ux, 1, −uz) × sin, cos.
        h = 0.5 * torch.atan(g)
        q = torch.stack([torch.cos(h), -uz * torch.sin(h), torch.zeros_like(h), ux * torch.sin(h)], 1)
        self.geom_xquat[idx, self.floor] = qmul(q, self.floor_q0.expand(m, 4))
        x0, z0 = self.cat.qpos0[0], self.cat.qpos0[2]
        self.geom_xpos[idx, self.floor] = torch.stack([x0.expand(m), -SLOPE_LIFT * g, z0.expand(m)], 1)

    def ground(self, xz):
        """The ground's height under floor points xz (N × ... × 2, per world): the highest terrain top over it,
        else the floor's (the world's incline, 0 when flat)."""
        shape = xz.shape[:-1]
        p = xz.reshape(self.n, -1, 2)
        x0, z0 = self.cat.qpos0[0], self.cat.qpos0[2]
        h = self.sl_y0[:, None] + self.sl_g[:, None] * ((p[..., 0] - x0) * self.sl_u[:, None, 0]
                                                        + (p[..., 1] - z0) * self.sl_u[:, None, 1])
        if self.terrain_p > 0:
            c = self.tpos_t[:, None, self.tgeoms]
            inside = ((p[..., None, 0] - c[..., 0]).abs() <= self.thalf[:, 0]) & \
                     ((p[..., None, 1] - c[..., 2]).abs() <= self.thalf[:, 2])
            top = c[..., 1] + self.thalf[:, 1]
            h = torch.maximum(h, torch.where(inside, top, torch.full_like(top, -math.inf)).max(-1).values)
        return h.reshape(shape)

    def _reset(self, mask):
        idx = mask.nonzero().squeeze(-1)
        m = idx.numel()
        if m == 0:
            return
        c = self.cat
        c.reset(mask, noise=self.noise, gen=self.gen)
        self.t[idx] = 0
        self.last[idx] = 0
        self.active[idx] = 0
        self.queue[:, idx] = 0
        self.phase[idx] = self._u(m)
        if self.speeds is not None:
            self.v_ask[idx] = self._draw_speed(m)
        else:
            self.v_ask[idx] = self.ask_speed
        lo, hi = self.friction
        f = lo + (hi - lo) * self._u(m)
        self.fric_t[idx, :, 0] = (self.own_fric.unsqueeze(0) + f.unsqueeze(1)) * 0.5
        if self.dr:
            ms = 1.0 + self.dr_mass * (2 * self._u(m, self.mass0.shape[0]) - 1)
            self.mass_t[idx] = self.mass0 * ms
            self.inertia_t[idx] = self.inertia0 * ms.unsqueeze(-1)
            s = self.dr_stiff ** (2 * self._u(m) - 1)
            self.solref_t[idx, :, 0] = self.solref0[:, 0] * s.unsqueeze(1)
            self.latency[idx] = torch.randint(0, self.dr_latency + 1, (m,), device=DEV, generator=self.gen)
        if self.dr_motor > 0:
            c.strength[idx] = (1.0 + self.dr_motor * (2 * self._u(m) - 1)).unsqueeze(1)
        if self.slope is not None:
            self._slope(idx)
        if self.terrain_p > 0:
            self._terrain(idx)
        self.air[idx] = 0
        self.stance_t[idx] = 0
        self.load_avg[idx] = 0.25
        self.was_down[idx] = True
        self.speed_until[idx] = self._hold(self.t[idx])
        self.push_at[idx] = self._next_push(self.t[idx])
        self.goal_i[idx] = 0
        self.reached[idx] = 0
        self.goal[idx] = math.nan
        self.course_xz[idx] = math.nan
        if self.goal_range is not None:
            a0, _ = c.body(self.rear)
            a1, _ = c.body(self.front)
            at = ((a0 + a1) * 0.5)[idx]
            frm = at[:, [0, 2]]
            bearing = torch.zeros(m, device=DEV)
            for i in range(max(self.course_len, 1)):
                to = self._draw_goal(frm, bearing)
                self.course_xz[idx, i] = to
                bearing = torch.atan2(to[:, 0] - frm[:, 0], -(to[:, 1] - frm[:, 1]))
                frm = to
            self.goal[idx] = self.course_xz[idx, 0]
        if self.ref is not None and self.rsi > 0:
            self._rsi(idx)

    def _rsi(self, idx):
        """Reference state initialisation: a share `--rsi` of the reset worlds start on the reference at their
        drawn clock phase, its rates scaled to the asked speed's clock; the rest, and every world asked to
        stand, keep the stand."""
        idx = idx[(self._u(idx.numel()) < self.rsi) & (self.v_ask[idx] > 0)]
        if idx.numel() == 0:
            return
        c = self.cat
        f, _, _ = gait(self.v_ask[idx])
        xz = c.qpos0[[0, 2]].expand(idx.numel(), 2)
        qr, qdr, th, thd = imitate.rsi_state(self.ref, self.phase[idx], f / self.ref.f_ref, xz)
        q, v = c.qpos[idx], c.qvel[idx]
        q[:, :7], v[:, :6] = qr, qdr
        q[:, c.qadr], v[:, c.vadr] = th.clamp(c.lo, c.hi), thd
        c.qpos[idx], c.qvel[idx] = q, v

    def _hold(self, t):
        """The control step to draw the asked speed again at: a hold drawn in `--speed-hold` from `t`, or never."""
        if self.speeds is None or self.speed_hold is None:
            return torch.full_like(t, 2 ** 62)
        lo, hi = self.speed_hold
        s = lo + (hi - lo) * self._u(t.numel())
        return t + torch.clamp(torch.round(s / self.dt_ctrl), min=1).long()

    def _draw_goal(self, frm, facing):
        """A goal `--goals` (m, uniform) from `frm` (N × [x, z]), its bearing uniform within the arc of `facing`
        (bearings from −Z towards +X, rad)."""
        lo, hi = self.goal_range
        m = frm.shape[0]
        d = lo + (hi - lo) * self._u(m)
        a = facing + self.goal_arc * (self._u(m) - 0.5)
        return frm + torch.stack([torch.sin(a), -torch.cos(a)], 1) * d.unsqueeze(1)

    def _asked(self, at):
        """The asked heading on the floor (unit x, z): to the asked goal, else the start's (−Z)."""
        d = self.goal - at[:, [0, 2]]
        ln = torch.hypot(d[:, 0], d[:, 1])
        ok = torch.isfinite(ln) & (ln > 0)
        d = d / torch.where(ok, ln, torch.ones_like(ln)).unsqueeze(1)
        return torch.where(ok.unsqueeze(1), d, torch.tensor([0.0, -1.0], device=DEV))

    def _reach(self, at, fwd):
        """Moves each env on to its next goal if the asked one is reached; whether it was."""
        dist = torch.hypot(self.goal[:, 0] - at[:, 0], self.goal[:, 1] - at[:, 2])
        hit = torch.isfinite(dist) & (dist <= REACH_M)
        if not bool(hit.any()):
            return hit
        idx = hit.nonzero().squeeze(-1)
        self.reached[idx] += 1
        self.goal_i[idx] += 1
        if self.course_len == 0:
            facing = torch.atan2(fwd[idx, 0], -fwd[idx, 2])
            self.goal[idx] = self._draw_goal(self.goal[idx], facing)
        else:
            i = self.goal_i[idx]
            nxt = self.course_xz[idx, i.clamp(max=self.course_len - 1)]
            self.goal[idx] = torch.where((i < self.course_len).unsqueeze(1), nxt, torch.full_like(nxt, math.nan))
        return hit

    def _obs(self, st):
        a0, a1, q1, v, w = st
        at = (a0 + a1) * 0.5
        inv = qinv(q1)
        g = rot(inv, torch.tensor([0.0, -1.0, 0.0], device=DEV).expand_as(at))
        vb = rot(inv, v)
        wb = rot(inv, w)
        th, thd = self.cat.angles()
        p = self.phase * 2 * math.pi
        fwd = a1 - a0
        ln = torch.clamp(torch.hypot(fwd[:, 0], fwd[:, 2]), min=1e-9)
        d = self._asked(at)
        dx, dz = d[:, 0], d[:, 1]
        o = torch.cat([
            g, vb, wb * 0.3, ((at[:, 1] - self.ground(at[:, [0, 2]]) - self.cat.stand_height) * 10.0).unsqueeze(1),
            th - self.stand, thd * 0.1, self.loads.clamp(max=2.0),
            torch.stack([torch.sin(p), torch.cos(p)], 1), self.last[:, :self.H], self.v_ask.unsqueeze(1),
            torch.stack([(dx * fwd[:, 2] - dz * fwd[:, 0]) / ln, (dx * fwd[:, 0] + dz * fwd[:, 2]) / ln], 1),
            self.last[:, self.H:],
        ], 1)
        return o

    def _body_touch(self):
        g = self.np_geoms
        xp = self.geom_xpos[:, g]
        r = self.geom_size[:, 0]
        hl = self.geom_size[:, 1]
        q = self.geom_xquat[:, g]  # w x y z
        axis_y = 2.0 * (q[..., 2] * q[..., 3] - q[..., 0] * q[..., 1])  # world y of the geom's local z axis
        low = xp[..., 1] - r - torch.where(self.np_caps, hl * axis_y.abs(), torch.zeros_like(axis_y)) \
            - self.ground(xp[..., [0, 2]])
        depth = self.touch_m - low.min(1).values  # > 0: how far the lowest shape is under the touch line
        clear = torch.where(self.np_carries, torch.full_like(low, math.inf), low).min(1).values
        return depth > 0, clear, depth

    # --- protocol --------------------------------------------------------------------------------------
    def speed(self, v):
        self.ask_speed = float(v)

    def speed_now(self, v):
        self.v_ask[:] = float(v)

    def reset(self):
        self._reset(torch.ones(self.n, dtype=torch.bool, device=DEV))
        return self._obs(self._states()).cpu().numpy()

    def _substeps(self):
        """One control step's physics substeps from `a_in`, into `out_power`, `out_sat`, `out_worst`. Only
        in-place updates of fixed tensors, so it can be captured as one CUDA graph."""
        c, H, a = self.cat, self.H, self.a_in
        follow = 1.0 - math.exp(-self.h / self.tau) if self.tau > 0 else 1.0
        self.out_power.zero_(), self.out_sat.zero_(), self.out_worst.zero_()
        for _ in range(self.subs):
            # Latency: the action applied this many substeps late (a queue of the last ones).
            if self.dr_latency > 0:
                self.queue.copy_(torch.roll(self.queue, 1, 0))
                self.queue[0] = a
                a_now = self.queue[self.latency, self.rows]
            else:
                a_now = a
            self.active += (a_now - self.active) * follow
            eq = torch.maximum(torch.minimum(self.stand + self.range * self.active[:, :H], c.hi), c.lo)
            k = self.k0 * (1.0 + 0.75 * self.active[:, H:])
            c.apply(c.pd(eq, k, k * HOLD_DAMPING_S))
            c.step()
            _, w = c.angles()
            self.out_power += (c.tau * w).abs().sum(1)
            torch.maximum(self.out_worst, c.ratio.max(1).values, out=self.out_worst)
            self.out_sat += c.capped.float().sum(1)
        self.out_power /= self.subs

    def _capture(self):
        """`_substeps` as one CUDA graph: one launch per control step in place of hundreds."""
        return sim.capture(self._substeps, [self.active, self.queue, *self.cat.state()])

    def _next_push(self, t):
        if self.push is None:
            return torch.full_like(t, 2 ** 62)
        _, lo, hi = self.push
        return t + ((lo + (hi - lo) * self._u(t.numel())) / self.dt_ctrl).long().clamp(min=1)

    def _shove(self):
        """Pushes due now: a horizontal velocity change at the root (its free joint's world-frame dofs 0 and 2)."""
        if self.push is None:
            return
        due = self.t >= self.push_at
        if not bool(due.any()):
            return
        idx = due.nonzero().squeeze(-1)
        m = idx.numel()
        dv = self.push[0] * self._u(m)
        ang = 2 * math.pi * self._u(m)
        self.cat.qvel[idx, 0] += dv * torch.cos(ang)
        self.cat.qvel[idx, 2] += dv * torch.sin(ang)
        self.push_at[idx] = self._next_push(self.t[idx])

    def step_t(self, actions):
        """One control step on tensors: returns obs, terms, flags (torch, on the GPU)."""
        c = self.cat
        a = torch.as_tensor(actions, device=DEV, dtype=torch.float32).clamp(-1, 1)
        H = self.H
        self.a_in.copy_(a)
        self._shove()
        if self.graph is None and os.environ.get("GPU_CAT_GRAPH", "1") == "1":
            self.graph = self._capture()
        if self.graph is not None:
            self.graph.replay()
        else:
            self._substeps()
        power, sat, worst = self.out_power, self.out_sat, self.out_worst
        self.worst = max(self.worst, float(worst.max()))
        sat /= self.subs * H
        st = self._states()
        touch, clear, depth = self._body_touch()
        self.touch_steps += int(touch.sum())
        self.clearance = min(self.clearance, float(clear.min()))
        rate = ((a - self.last) ** 2).sum(1)
        self.last = a
        self.t += 1
        if self.speeds is not None and self.speed_hold is not None:
            due = self.t >= self.speed_until
            if bool(due.any()):
                idx = due.nonzero().squeeze(-1)
                self.v_ask[idx] = self._draw_speed(idx.numel())
                self.speed_until[idx] = self._hold(self.t[idx])
        f, off, duty = gait(self.v_ask)
        self.phase = torch.frac(self.phase + f * self.dt_ctrl)
        a0, a1, q1, vel, w1 = st
        at = (a0 + a1) * 0.5
        up = rot(q1, torch.tensor([0.0, 1.0, 0.0], device=DEV).expand_as(at))[:, 1]
        d = self._asked(at)
        dx, dz = d[:, 0], d[:, 1]
        vx, vz = dx * vel[:, 0] + dz * vel[:, 2], dx * vel[:, 2] - dz * vel[:, 0]
        g = self.ground(at[:, [0, 2]])
        height = (at[:, 1] - g) / c.stand_height
        still = self.v_ask <= 0  # asked to stand: the gait table's stand, every paw down
        loads = self.loads
        ph = torch.frac(self.phase.unsqueeze(1) - off + 1.0)
        stance = (ph < duty) | still.unsqueeze(1)
        swing_max = (1.0 - duty) / f.unsqueeze(1)
        down = loads > DOWN
        ok = (stance == down).float().sum(1) * 0.25
        # Paw speeds: the paw link's com velocity plus ω × (R·(paw − com)).
        vp = []
        for leg, link in enumerate(self.paw_link):
            v, w = c.com_vel(link)
            _, q = c.body(link)
            r = rot(q, (self.paw_off[leg] - self.paw_com[leg]).expand_as(v))
            vp.append(v + torch.cross(w, r, dim=-1))
        vp = torch.stack(vp, 1)
        hs = torch.hypot(vp[..., 0], vp[..., 2])
        stance_speed = (hs * stance).sum(1)
        swing_load = (loads.clamp(max=1.0) * ~stance).sum(1)
        slip = (hs * down).sum(1)
        td = down & ~self.was_down
        air = ((torch.minimum(self.air, swing_max) - SWING_S) * td).sum(1)
        # The constraint measures before this step's resets (`CONS`), from the stride's own period.
        period = (1.0 / f).unsqueeze(1)
        stance_t = torch.where(down, self.stance_t + self.dt_ctrl, torch.zeros_like(self.stance_t))
        self.load_avg += (loads - self.load_avg) * torch.clamp(self.dt_ctrl / period, max=1.0)
        fwd_t = a1 - a0
        pitch = torch.atan2(fwd_t[:, 1], torch.hypot(fwd_t[:, 0], fwd_t[:, 2]))
        side = rot(q1, torch.tensor([1.0, 0.0, 0.0], device=DEV).expand_as(at))
        roll = torch.asin(side[:, 1].clamp(-1, 1))
        # Over the incline's own pitch and roll along the trunk (0 on the flat).
        incline = lambda v: torch.atan(self.sl_g * (self.sl_u[:, 0] * v[:, 0] + self.sl_u[:, 1] * v[:, 2])
                                       / torch.hypot(v[:, 0], v[:, 2]).clamp(min=1e-9))
        pitch_band, roll_band = pitch - incline(fwd_t), roll - incline(side)
        if self.head is not None:
            _, qh = c.body(self.head)
            _, wh = c.com_vel(self.head)
            hf = torch.nn.functional.normalize(fwd_t * torch.tensor([1.0, 0.0, 1.0], device=DEV), dim=1)
            hs = torch.stack([-hf[:, 2], torch.zeros_like(hf[:, 0]), hf[:, 0]], 1)  # horizontal, across
            head_rate = torch.stack([(wh * hs).sum(1), wh[:, 1], (wh * hf).sum(1)], 1).abs()
            qr = qmul(qinv(q1), qh)  # the head in the front trunk link's frame; identity at rest
            qr = torch.where(qr[:, :1] < 0, -qr, qr)
            vn = qr[:, 1:].norm(dim=1, keepdim=True)
            rv = 2.0 * torch.atan2(vn, qr[:, :1]) * qr[:, 1:] / vn.clamp(min=1e-9)  # x pitch, y yaw, z roll
            # Turning to the goal: the heading error over TURN_S more yaw rate allowed.
            turn = torch.acos(((dx * fwd_t[:, 0] + dz * fwd_t[:, 2])
                               / torch.hypot(fwd_t[:, 0], fwd_t[:, 2]).clamp(min=1e-9)).clamp(-1, 1)) / TURN_S
            head_rate[:, 1] = (head_rate[:, 1] - torch.where(still, torch.zeros_like(turn), turn)).clamp(min=0.0)
            nose = rot(qh, self.skull.expand(self.n, 3))
            rv[:, 0] = -torch.asin(nose[:, 1].clamp(-1, 1)) - CARRIAGE[0]  # the carriage's slot: nose-down, in space
            head_c = torch.cat([head_rate, rv.abs()], 1) - self.head_lim
        else:
            head_c = torch.full((self.n, 6), -1.0, device=DEV)
        self.cons = torch.cat([
            depth.unsqueeze(1) * 1000.0,  # mm
            LOAD_MIN - self.load_avg,
            torch.where(still.unsqueeze(1), torch.full_like(stance_t, -1.0), stance_t - PHASE_MAX_STRIDES * period),
            torch.where(down, torch.zeros_like(self.air), self.air + self.dt_ctrl) - PHASE_MAX_STRIDES * period,
            torch.maximum(self.height_min - height, height - HEIGHT_BAND[1]).unsqueeze(1),
            (pitch_band.abs() - PITCH_MAX).unsqueeze(1),
            (roll_band.abs() - ROLL_MAX).unsqueeze(1),
            ((self.clear_m - clear) * 1000.0).unsqueeze(1),
            head_c,
        ], 1)
        self.stance_t = stance_t
        self.air = torch.where(down, torch.zeros_like(self.air), self.air + self.dt_ctrl)
        self.was_down = down
        # Tracking toward the published walk (`TERMS`' last five).
        lat_ax = torch.stack([-dz, torch.zeros_like(dx), dx], 1)
        paw_p = []
        for leg, link in enumerate(self.paw_link):
            p, q = c.body(link)
            paw_p.append(p + rot(q, self.paw_off[leg].expand_as(p)))
        paw_p = torch.stack(paw_p, 1)
        mid = torch.stack([a1, a1, a0, a0], 1)
        lat = ((paw_p - mid) * lat_ax.unsqueeze(1)).sum(-1).abs()
        k_w = torch.exp(-((lat - self.paw_half) / self.paw_sigma) ** 2)
        nd = down.float().sum(1)
        paw_width = torch.where(nd > 0, (k_w * down).sum(1) / nd.clamp(min=1), torch.zeros_like(nd))
        over = (paw_p[..., 1] - self.ground(paw_p[..., [0, 2]]) - self.paw_r - CLEARANCE).clamp(min=0)
        k_c = torch.exp(-(over / CLEARANCE_SIGMA) ** 2)
        ns = (~down).float().sum(1)
        swing_cap = torch.where(ns > 0, (k_c * ~down).sum(1) / ns.clamp(min=1), torch.ones_like(ns))
        self.pitch_mean = torch.where(self.t == 1, pitch,
                                      self.pitch_mean + (pitch - self.pitch_mean) * (self.dt_ctrl / period[:, 0]).clamp(max=1.0))
        want = self.pitch_curve[(self.phase * (len(self.pitch_curve) - 1)).round().long()]
        pitch_track = torch.exp(-((pitch - self.pitch_mean - want) / PITCH_SIGMA) ** 2)
        bpts = []
        for link, off_b in zip(self.back_link, self.back_off):
            p, q = c.body(link)
            bpts.append(p + rot(q, off_b.expand_as(p)))
        dip, rise = back_shape(torch.stack(bpts, 1))
        back_dip = torch.exp(-((dip - BACK_DIP[0]) / BACK_DIP[1]) ** 2)
        back_rise = torch.exp(-((rise - BACK_RISE[0]) / BACK_RISE[1]) ** 2)
        self.back_mm = (dip * 1000.0, rise * 1000.0)
        if self.ref is not None:
            rp, rq = c.body(0)
            rp = rp - torch.stack([torch.zeros_like(g), g, torch.zeros_like(g)], 1)
            imit = self.ref.terms(self.phase, f / self.ref.f_ref, *c.angles(), rp, rq, paw_p, stand=still)
        else:
            imit = torch.zeros(self.n, len(IMIT), device=DEV)
        fwd = a1 - a0
        heading = (dx * fwd[:, 0] + dz * fwd[:, 2]) / torch.clamp(torch.hypot(fwd[:, 0], fwd[:, 2]), min=1e-9)
        heading = torch.where(still, torch.ones_like(heading), heading)
        reached = self._reach(at, fwd).float() if self.goal_range is not None else torch.zeros_like(vx)
        reached = reached * ~still
        terms = torch.stack([vx, vz, height, up, power, rate, w1[:, 1], sat, ok, self.v_ask, slip, air, heading,
                             stance_speed, swing_load, reached, touch.float(),
                             torch.zeros_like(vx), paw_width, swing_cap, pitch_track, back_dip, back_rise], 1)
        terms = torch.cat([terms, imit], 1)
        self.checked += self.n * H * self.subs
        self.steps += self.n
        fallen = (height < 0.6) | (up < 0.6) | ~torch.isfinite(at).all(1)
        trunc = ~fallen & (self.t >= self.episode)
        ended = fallen | trunc
        if ended.any():
            self._reset(ended)
            st = self._states()
        obs = self._obs(st)
        flags = torch.stack([fallen.float(), trunc.float()], 1)
        return obs, terms, flags

    def step(self, actions):
        o, t, f = self.step_t(actions)
        return o.cpu().numpy(), t.cpu().numpy(), f.cpu().numpy()

    def check(self):
        out = np.array([self.worst, 0, self.checked, self.steps, 0, 0, 0, 0, 0, self.touch_steps,
                        self.clearance], dtype=np.float32)
        self.worst, self.checked, self.steps, self.touch_steps, self.clearance = 0.0, 0, 0, 0, math.inf
        return out

    def goals(self):
        """Each env's asked goal: [x, z, index, reached]; x, z NaN with none."""
        g = torch.cat([self.goal, self.goal_i.unsqueeze(1).float(), self.reached.unsqueeze(1).float()], 1)
        return g.cpu().numpy()

    def course(self, length):
        """Each env's course goals (N × length × [x, z]), NaN where not drawn."""
        out = torch.full((self.n, length, 2), math.nan, device=DEV)
        k = min(length, self.course_xz.shape[1])
        out[:, :k] = self.course_xz[:, :k]
        return out.cpu().numpy()

    def gait(self):
        f, off, duty = gait(self.v_ask)
        return torch.cat([f.unsqueeze(1), off, duty], 1).cpu().numpy()

    def pose(self):
        c = self.cat
        c.forward()
        bs = torch.tensor(c.body_of, device=DEV)
        p = c.xpos[:, bs]
        q = c.xquat[:, bs]
        return torch.cat([p, q[..., 1:], q[..., :1]], -1).cpu().numpy()

    def close(self):
        pass
