"""learned-walk's env (src/physcat/learn/env.rs, the `physcat-learn-env` server) on MuJoCo Warp: the same
observation (87), action (34), reward terms, resets and ends, served through the same `Envs` interface as
learned-walk's `tools/learn/train.py`, so its PPO, eval and play scripts run on the GPU env unchanged
(`run_learn.py` swaps their `Envs` for this one).

Not ported: goals and courses (`--goals`, `--course`, `--goal-arc`), `--speed-hold`: asking for them is an
error. `--sweeps` is the ABA solve's and is ignored here. The torque self-check (`C`) is exact by
construction (the env boxes every torque at its cap), so it reports the worst delivered/cap ratio (≤ 1) and no
over-cap steps; outside forces are 0 (only `qfrc_applied` at the hinges is ever written).

Domain randomisation (`--dr`, this env's own; per world, drawn at each reset):
- floor friction uniform in `--friction` (as the Rust env; combined with each shape's own by avian's average);
- every body's mass and inertia × U(1 − m, 1 + m), `--dr-mass m`;
- contact stiffness: solref time constant × U(1/s, s), `--dr-stiff s`;
- action latency: the action applied 0 to `--dr-latency n` physics substeps late (480 Hz), per world.
"""

import math
import os
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402

DEV = sim.DEV
DECIMATION = 4
RANGE_RAD = 0.8
HOLD_DAMPING_S = 0.03
SWING_S = 0.15
DOWN = 0.05
TERMS = ["vx", "vz", "height", "up", "power", "act_rate", "yaw_rate", "saturated", "contact_ok", "speed_ask",
         "slip", "air", "heading", "stance_speed", "swing_load", "reached", "body_touch", "over_cap"]
MODEL = os.environ.get("GPU_CAT_MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "..", "..", ".scratch", "gpu", "model.json"))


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


def qinv(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


class Envs:
    """`train.Envs`'s interface on MuJoCo Warp. Arrays in and out are numpy, as the Rust server's."""

    def __init__(self, n, threads=0, seed=1, binary=None, extra=()):
        extra = list(extra)
        for bad in ("--goals", "--course", "--goal-arc", "--speed-hold"):
            assert bad not in extra, f"gpu_env: {bad} is not ported"
        self.n = n
        self.episode = int(arg(extra, "--episode", 600))
        self.noise = arg(extra, "--noise", 30) / 1000.0
        self.tau = arg(extra, "--tau-ms", 0) / 1000.0
        # How near the floor a non-paw shape counts as touching it, m (the ABA env's 0.5 mm by default). The
        # ABA's paws sink about 1 mm deeper while walking than MuJoCo's, so training here with a margin
        # (1.5 mm) keeps the limb capsules off the ABA's floor.
        self.touch_m = arg(extra, "--touch-mm", 0.5) / 1000.0
        self.friction = pair(extra, "--friction") or (1.0, 1.0)
        self.speeds = pair(extra, "--speeds")
        self.dr = "--dr" in extra
        self.dr_mass = arg(extra, "--dr-mass", 0.0)
        self.dr_stiff = arg(extra, "--dr-stiff", 1.0)
        self.dr_latency = int(arg(extra, "--dr-latency", 0))
        self.gen = torch.Generator(device=DEV)
        self.gen.manual_seed(int(seed) * 7919 + 17)
        batch = ["geom_friction", "geom_solref", "body_mass", "body_inertia"]
        # Contact softness: MuJoCo's solref (time constant s, damping ratio), `GPU_CAT_SOLREF` "0.005 1".
        solref = tuple(float(x) for x in os.environ.get("GPU_CAT_SOLREF", "0.005 1").split())
        cat = sim.Cat(MODEL, n, batch=batch, solref=solref)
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
            "engine": "mujoco_warp",
        }
        self.stand = cat.stand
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
            link = cat.body_of.index(b)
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
        self.inertia_t = wp.to_torch(cat.m.body_inertia)
        z = lambda *s: torch.zeros(*s, device=DEV)
        self.t = torch.zeros(n, dtype=torch.long, device=DEV)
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
        self.graph = None

    # --- helpers ---------------------------------------------------------------------------------------
    def _u(self, *shape):
        return torch.rand(*shape, device=DEV, generator=self.gen)

    def _states(self):
        c = self.cat
        c.forward()
        self.loads = c.paw_loads()
        a0, q0 = c.body(0)
        a1, q1 = c.body(1)
        v0, _ = c.com_vel(0)
        v1, w1 = c.com_vel(1)
        return a0, a1, q1, (v0 + v1) * 0.5, w1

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
            lo, hi = self.speeds
            self.v_ask[idx] = lo + (hi - lo) * self._u(m)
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
        self.air[idx] = 0
        self.was_down[idx] = True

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
        dx, dz = 0.0, -1.0
        o = torch.cat([
            g, vb, wb * 0.3, ((at[:, 1] - self.cat.stand_height) * 10.0).unsqueeze(1),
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
        low = xp[..., 1] - r - torch.where(self.np_caps, hl * axis_y.abs(), torch.zeros_like(axis_y))
        touch = (low < self.touch_m).any(1)
        clear = torch.where(self.np_carries, torch.full_like(low, math.inf), low).min(1).values
        return touch, clear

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
            eq = torch.maximum(torch.minimum(self.stand + RANGE_RAD * self.active[:, :H], c.hi), c.lo)
            k = self.k0 * (1.0 + 0.75 * self.active[:, H:])
            c.apply(c.pd(eq, k, k * HOLD_DAMPING_S))
            c.step()
            _, w = c.angles()
            self.out_power += (c.tau * w).abs().sum(1)
            torch.maximum(self.out_worst, c.ratio.max(1).values, out=self.out_worst)
            self.out_sat += c.capped.float().sum(1)
        self.out_power /= self.subs

    def _capture(self):
        """`_substeps` as a CUDA graph (torch's capture, MuJoCo Warp launched on torch's stream): one launch
        per control step in place of hundreds."""
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        saved = [x.clone() for x in self._graph_state()]
        with torch.cuda.stream(side), wp.ScopedStream(wp.stream_from_torch(side)):
            for _ in range(2):
                self._substeps()  # warm-up: loads every kernel and torch's buffers
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        ws = wp.stream_from_torch(side)
        with wp.ScopedStream(ws, sync_enter=False, sync_exit=False), \
                torch.cuda.graph(g, stream=side, capture_error_mode="thread_local"):
            wp.capture_begin(stream=ws, external=True)  # Warp's allocations join torch's capture
            self._substeps()
            wp.capture_end(stream=ws)
        for x, v in zip(self._graph_state(), saved):
            x.copy_(v)  # undo the warm-up and capture steps
        return g

    def _graph_state(self):
        c = self.cat
        return [self.active, self.queue, c.qpos, c.qvel, c.qfrc, wp.to_torch(c.d.qacc_warmstart),
                wp.to_torch(c.d.time)]

    def step_t(self, actions):
        """One control step on tensors: returns obs, terms, flags (torch, on the GPU)."""
        c = self.cat
        a = torch.as_tensor(actions, device=DEV, dtype=torch.float32).clamp(-1, 1)
        H = self.H
        self.a_in.copy_(a)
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
        touch, clear = self._body_touch()
        self.touch_steps += int(touch.sum())
        self.clearance = min(self.clearance, float(clear.min()))
        rate = ((a - self.last) ** 2).sum(1)
        self.last = a
        self.t += 1
        f, off, duty = gait(self.v_ask)
        self.phase = torch.frac(self.phase + f * self.dt_ctrl)
        a0, a1, q1, vel, w1 = st
        at = (a0 + a1) * 0.5
        up = rot(q1, torch.tensor([0.0, 1.0, 0.0], device=DEV).expand_as(at))[:, 1]
        dx, dz = 0.0, -1.0
        vx, vz = dx * vel[:, 0] + dz * vel[:, 2], dx * vel[:, 2] - dz * vel[:, 0]
        height = at[:, 1] / c.stand_height
        loads = self.loads
        ph = torch.frac(self.phase.unsqueeze(1) - off + 1.0)
        stance = ph < duty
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
        self.air = torch.where(down, torch.zeros_like(self.air), self.air + self.dt_ctrl)
        self.was_down = down
        fwd = a1 - a0
        heading = (dx * fwd[:, 0] + dz * fwd[:, 2]) / torch.clamp(torch.hypot(fwd[:, 0], fwd[:, 2]), min=1e-9)
        terms = torch.stack([vx, vz, height, up, power, rate, w1[:, 1], sat, ok, self.v_ask, slip, air, heading,
                             stance_speed, swing_load, torch.zeros_like(vx), touch.float(),
                             torch.zeros_like(vx)], 1)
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
