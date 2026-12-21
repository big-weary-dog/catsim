"""The cat (18 or 31 bodies) on MuJoCo Warp, many worlds at once, driven as the ABA engine drives it.

`Cat(model_json, nworld)` builds the MJCF from the exporter's JSON (`mjcf.py`), puts it on the GPU and keeps
torch views of MuJoCo Warp's arrays. Each physics substep (480 Hz, as the ABA's 240 Hz × 2 substeps) the hinge
torques are the caller's law, boxed by the Hill caps read from the exporter's tables at the hinge's angle and
rate (bilinear, the ABA's own table spacing), and enter through `qfrc_applied` at the hinges only: nothing acts
on the root but gravity and contacts. A failure on the GPU is an error; there is no CPU fallback.

`strength` (N × 1, all 1 by default) scales every hinge's caps per world (motor strength randomisation). `terrain`
(half extents, m, one box each) adds static boxes on the floor (`mjcf.build`, `terrain_geoms` their geom ids);
a world places them by writing their `geom_xpos` (static geoms' world poses are data, set once).
"""

import json
import math
import os
import sys

import numpy as np
import torch
import warp as wp
import mujoco
import mujoco_warp as mjw

sys.path.insert(0, os.path.dirname(__file__))
import mjcf  # noqa: E402

DEV = "cuda:0"


def qmul_vec(q, v):
    """Rotate v by quaternions q (w, x, y, z), batched on the last axis."""
    w, x, y, z = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]
    u = torch.cat([x, y, z], -1)
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


class Caps:
    """Each hinge's Hill caps (down, up) at full activation, bilinear in angle and asinh(rate) nodes."""

    def __init__(self, links, hinges):
        tabs = [links[i]["caps"] for i in hinges]
        na = max(len(t["down"]) for t in tabs)
        nr = len(tabs[0]["down"][0])
        down = torch.zeros(len(hinges), na, nr)
        up = torch.zeros(len(hinges), na, nr)
        for j, t in enumerate(tabs):
            d, u = torch.tensor(t["down"]), torch.tensor(t["up"])
            down[j, : d.shape[0]] = d
            up[j, : u.shape[0]] = u
            down[j, d.shape[0]:] = d[-1]
            up[j, u.shape[0]:] = u[-1]
        self.table = torch.stack([down, up], -1).to(DEV)  # (H, na, nr, 2)
        self.theta0 = torch.tensor([t["theta0"] for t in tabs], device=DEV)
        self.step = torch.tensor([t["theta_step"] for t in tabs], device=DEV)
        self.amax = torch.tensor([len(t["down"]) - 1 for t in tabs], device=DEV, dtype=torch.float32)
        c = tabs[0]
        self.rate_scale, self.rate_step, self.rate_nodes = c["rate_scale"], c["rate_step"], c["rate_nodes"]
        self.nr = nr
        self.hidx = torch.arange(len(hinges), device=DEV)

    def __call__(self, theta, rate):
        """theta, rate: (N, H). Returns (down, up), each (N, H), N·m ≥ 0."""
        a = ((theta - self.theta0) / self.step).clamp(min=0.0)
        a = torch.minimum(a, self.amax)
        r = (torch.asinh(rate / self.rate_scale) / self.rate_step + self.rate_nodes).clamp(0.0, self.nr - 1.0)
        a0 = torch.minimum(a.floor(), self.amax - 1).long()
        r0 = r.floor().clamp(max=self.nr - 2).long()
        fa, fr = (a - a0).unsqueeze(-1), (r - r0).unsqueeze(-1)
        h = self.hidx.expand_as(a0)
        T = self.table
        c00, c01 = T[h, a0, r0], T[h, a0, r0 + 1]
        c10, c11 = T[h, a0 + 1, r0], T[h, a0 + 1, r0 + 1]
        v = (c00 * (1 - fr) + c01 * fr) * (1 - fa) + (c10 * (1 - fr) + c11 * fr) * fa
        return v[..., 0], v[..., 1]


class Cat:
    def __init__(self, model_json, nworld, armature=True, solref=(0.005, 1.0), solimp=(0.95, 0.99, 0.001),
                 iterations=20, ls_iterations=20, nconmax_per_world=24, njmax_per_world=120, batch=(),
                 terrain=(), cone="pyramidal"):
        self.spec = json.load(open(model_json)) if isinstance(model_json, str) else model_json
        spec = self.spec
        self.n = nworld
        self.h = 1.0 / (spec["physics_hz"] * spec["substeps"])
        self.substeps = spec["substeps"]
        xml = mjcf.build(spec, self.h, solref=solref, solimp=solimp, armature=armature, terrain=terrain, cone=cone)
        xml = xml.replace('iterations="20" ls_iterations="10"',
                          f'iterations="{iterations}" ls_iterations="{ls_iterations}"')
        self.xml = xml
        self.mjm = mujoco.MjModel.from_xml_string(xml)
        mjd = mujoco.MjData(self.mjm)
        links = spec["links"]
        self.links = links
        self.hinges = [i for i, l in enumerate(links) if l["parent"] is not None]
        # Each link's MuJoCo body: a massless axis link's is the body below it that carries its joint.
        self.body_of = [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, l["name"]) for l in links]
        for i in reversed(range(len(links))):
            if self.body_of[i] < 0:
                self.body_of[i] = self.body_of[next(c for c, l in enumerate(links) if l["parent"] == i)]
        jid = [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_JOINT, links[i]["name"]) for i in self.hinges]
        self.qadr = torch.tensor([self.mjm.jnt_qposadr[j] for j in jid], device=DEV)
        self.vadr = torch.tensor([self.mjm.jnt_dofadr[j] for j in jid], device=DEV)
        self.stand = torch.tensor([links[i]["stand"] for i in self.hinges], device=DEV)
        self.lo = torch.tensor([links[i]["lo"] for i in self.hinges], device=DEV)
        self.hi = torch.tensor([links[i]["hi"] for i in self.hinges], device=DEV)
        self.k = torch.tensor([links[i]["k"] for i in self.hinges], device=DEV)
        self.caps = Caps(links, self.hinges)
        self.mass = spec["mass"]
        self.weight = spec["mass"] * spec["gravity"]
        self.stand_height = spec["stand_height"]
        # Spawn: the root's pose, hinges at their standing angles.
        mjd.qpos[self.qadr.cpu().numpy()] = self.stand.cpu().numpy()
        mujoco.mj_forward(self.mjm, mjd)
        self.qpos0 = torch.tensor(mjd.qpos, device=DEV, dtype=torch.float32)
        self.terrain_geoms = [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, f"terrain{i}")
                              for i in range(len(terrain))]
        paw_geoms = {}
        for g in range(self.mjm.ngeom):
            name = mujoco.mj_id2name(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.endswith(".paw"):
                link = next(i for i, l in enumerate(links) if l["name"] == name[: -len(".paw")])
                leg = next(s["paw"] for s in links[link]["shapes"] if s["paw"] is not None)
                paw_geoms[g] = leg
        lut = torch.full((self.mjm.ngeom,), -1, dtype=torch.long)
        for g, leg in paw_geoms.items():
            lut[g] = leg
        self.paw_lut = lut.to(DEV)
        self.paw_body = torch.tensor([self.body_of[p["link"]] for p in spec["paws"]], device=DEV)
        self.paw_off = torch.tensor([p["paw"] for p in spec["paws"]], device=DEV)
        # The spawn's (rest) root pose and paw centres, world: the stand clip of the imitation (`imitate.Ref`).
        f = lambda x: torch.tensor(np.asarray(x), device=DEV, dtype=torch.float32)
        rb = self.body_of[0]
        pb = self.paw_body.cpu().numpy()
        self.rest_root = (f(mjd.xpos[rb]), f(mjd.xquat[rb]))
        self.rest_paws = f(mjd.xpos[pb]) + qmul_vec(f(mjd.xquat[pb]), self.paw_off)
        # Fields listed in `batch` get one copy per world (domain randomisation writes them per world).
        self.m = mjw.put_model(self.mjm, batch_sizes={f: nworld for f in batch} or None)
        self.d = mjw.put_data(self.mjm, mjd, nworld=nworld, nconmax=nconmax_per_world,
                              njmax=njmax_per_world)
        t = wp.to_torch
        d = self.d
        self.qpos, self.qvel = t(d.qpos), t(d.qvel)
        self.qfrc = t(d.qfrc_applied)
        self.xpos, self.xquat = t(d.xpos), t(d.xquat)
        self.xipos, self.subtree_com = t(d.xipos), t(d.subtree_com)
        self.cvel = t(d.cvel)
        self.nacon = t(d.nacon)
        self.con_geom = t(d.contact.geom)
        self.con_world = t(d.contact.worldid)
        self.naconmax = d.naconmax
        self.con_ids = wp.array(np.arange(self.naconmax, dtype=np.int32), dtype=wp.int32, device=DEV)
        self.con_force = wp.zeros(self.naconmax, dtype=wp.spatial_vectorf, device=DEV)
        self.con_force_t = t(self.con_force)
        self.tau = torch.zeros(nworld, len(self.hinges), device=DEV)
        self.capped = torch.zeros(nworld, len(self.hinges), device=DEV, dtype=torch.bool)
        self.strength = torch.ones(nworld, 1, device=DEV)

    # --- state -----------------------------------------------------------------------------------------
    def reset(self, mask=None, noise=0.0, gen=None):
        """Worlds in `mask` (all when None) back to the spawn, hinges ± `noise` rad uniform."""
        idx = torch.arange(self.n, device=DEV) if mask is None else mask.nonzero().squeeze(-1)
        if idx.numel() == 0:
            return
        q = self.qpos0.expand(idx.numel(), -1).clone()
        if noise > 0:
            u = torch.rand(idx.numel(), len(self.hinges), device=DEV, generator=gen) * 2 - 1
            q[:, self.qadr] = (self.stand + noise * u).clamp(self.lo, self.hi)
        self.qpos[idx] = q
        self.qvel[idx] = 0.0
        self.qfrc[idx] = 0.0

    def angles(self):
        return self.qpos[:, self.qadr], self.qvel[:, self.vadr]

    # --- stepping --------------------------------------------------------------------------------------
    def apply(self, tau):
        """Hinge torques (N, H), boxed by the Hill caps at the angle and rate now, into qfrc_applied."""
        th, w = self.angles()
        down, up = self.caps(th, w)
        down, up = down * self.strength, up * self.strength
        boxed = torch.maximum(torch.minimum(tau, up), -down)
        self.capped = boxed != tau
        self.tau = boxed
        cap = torch.where(boxed >= 0, up, down)
        # Delivered over cap where the torque was decided (≤ 1 by construction), for the self-check.
        self.ratio = torch.where(boxed.abs() > 1e-3, boxed.abs() / cap.clamp(min=1e-9), torch.zeros_like(cap))
        self.qfrc[:, self.vadr] = boxed

    def pd(self, theta_eq, k, c):
        """The ABA's implicit law as an explicit one with damping c + h·k (its armature is in the MJCF)."""
        th, w = self.angles()
        return k * (theta_eq - th) - (c + self.h * k) * w

    def step(self):
        mjw.step(self.m, self.d)

    def state(self):
        """The tensors a step changes that a captured graph's warm-up must not leave changed."""
        return [self.qpos, self.qvel, self.qfrc, wp.to_torch(self.d.qacc_warmstart), wp.to_torch(self.d.time)]

    def forward(self):
        """Kinematics, contacts and their forces at the state now (for measures)."""
        mjw.forward(self.m, self.d)

    # --- measures (after `forward`) -----------------------------------------------------------------------
    def body(self, link):
        b = self.body_of[link]
        return self.xpos[:, b], self.xquat[:, b]

    def com_vel(self, link):
        """Velocity of link's centre of mass, world (cvel is about the tree's subtree com)."""
        b = self.body_of[link]
        cv = self.cvel[:, b]
        w, v = cv[:, :3], cv[:, 3:]
        return v + torch.cross(w, self.xipos[:, b] - self.subtree_com[:, self.body_of[0]], dim=-1), w

    def com(self):
        return self.subtree_com[:, self.body_of[0]]

    def paw_loads(self):
        """Each paw sphere's floor force along +Y, in body weights (N, 4)."""
        mjw.contact_force(self.m, self.d, self.con_ids, True, self.con_force)
        n = int(self.nacon[0].item()) if self.nacon.numel() == 1 else int(self.nacon.sum().item())
        loads = torch.zeros(self.n * 4, device=DEV)
        if n:
            g = self.con_geom[:n]
            leg = torch.maximum(self.paw_lut[g[:, 0]], self.paw_lut[g[:, 1]])
            ok = leg >= 0
            fy = self.con_force_t[:n, 1].abs()
            idx = self.con_world[:n].long() * 4 + leg.clamp(min=0)
            loads.index_add_(0, idx[ok], fy[ok])
        return loads.view(self.n, 4) / self.weight


def capture(fn, state):
    """`fn` (torch ops and MuJoCo Warp launches, in-place updates of fixed tensors only) as one CUDA graph:
    torch's capture, with Warp launched on torch's stream and its allocations joined to the capture. `fn`
    runs twice to warm up and once to capture; the tensors in `state` are put back after. Returns the
    graph (`.replay()` runs it)."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    saved = [x.clone() for x in state]
    with torch.cuda.stream(side), wp.ScopedStream(wp.stream_from_torch(side)):
        for _ in range(2):
            fn()  # warm-up: loads every kernel and torch's buffers
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    ws = wp.stream_from_torch(side)
    with wp.ScopedStream(ws, sync_enter=False, sync_exit=False), \
            torch.cuda.graph(g, stream=side, capture_error_mode="thread_local"):
        wp.capture_begin(stream=ws, external=True)
        fn()
        wp.capture_end(stream=ws)
    for x, v in zip(state, saved):
        x.copy_(v)
    return g


def pitch_roll(q):
    """Pitch (nose up +) and roll of rotations q (w, x, y, z): the cat faces −Z, Y up."""
    f = qmul_vec(q, torch.tensor([0.0, 0.0, -1.0], device=q.device).expand_as(q[..., 1:]))
    r = qmul_vec(q, torch.tensor([1.0, 0.0, 0.0], device=q.device).expand_as(q[..., 1:]))
    return torch.asin(f[..., 1].clamp(-1, 1)), torch.asin(r[..., 1].clamp(-1, 1))


def open_loop_torque(cat, t):
    """The exporter's `open_loop_torque`: a quarter of each hinge group's mean strength, per hinge its own
    frequency and phase. Group means are k / 7.9 (the hold's k is 7.9 × the mean)."""
    j = torch.arange(len(cat.hinges), device=DEV, dtype=torch.float32)
    amp = 0.25 * cat.k / 7.9
    return amp * torch.sin(2 * math.pi * (1.5 + 0.1 * j) * t + 0.7 * j)
