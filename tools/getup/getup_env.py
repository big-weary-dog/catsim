"""Fall recovery (get-up) on tools/gpu-learn's 31-body env: `gpu_env.Envs` subclassed, not edited, so the cat,
its observation and action (251 in, 116 out), the activation lag, the Hill-capped drives, domain randomisation
and the CaT constraint measures are the walk's. A get-up policy is therefore a CATWALK1 file the game's plant
runs exactly as it runs the walk (Lee et al. 2019, ANYmal recovery; Peng et al. 2018, DeepMimic get-up).

What changes:

- Starts (`--pool-p p`, `--pool <npz>`, `--drop-m h`): a share p of resets start from a recorded walk fall (the
  shipped walk pushed, on random friction, at the moment its trunk crossed the fall limits: `fall_pool.py`),
  the rest are drops: a uniformly random orientation (a share `--upright-p` only turned about the vertical: the
  start curriculum that lets the policy meet standing early on), each hinge a random blend from its stand angle towards a
  uniform draw in its range, the lowest shape 0 to h m (0.5) above the floor, at rest.
- Ends: no fall ends an episode (the fall is the start); only the time limit (`--episode`, control steps) or a
  non-finite state does.
- Terms: the walk's `TERMS` plus `GETUP` (below), which `train_getup.py`'s reward reads.
- Constraints: the walk's measures, live only once the cat has stood in an episode (lying down breaks every
  one of them by definition). The trainer runs with all of them off (`run.sh`'s `--skip`): with them on,
  standing was the only state CaT could end, and the policy learned to lie down again (g3, 20 Dec). The
  torque caps stay, and stable standing is the success test itself.
- Standing (`standing`): trunk up vector over `UP_MIN` from vertical, trunk height over `HEIGHT_MIN` of
  standing, every paw carrying over `LOAD_MIN` body weights, no other shape on the floor, trunk speed under
  `SPEED_MAX`. A get-up succeeds when the cat starts standing within `WITHIN_S` and stays standing `HOLD_S`.

`check()` also appends one JSON line per call to `--getup-log <path>`: the episodes ended since the last call,
their success rate and the mean time to the start of the successful stand.
"""

import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gpu-learn"))
import gpu_env  # noqa: E402
from gpu_env import DEV, rot  # noqa: E402

GETUP = ["g_up", "g_height", "g_paws", "g_standing"]
TERMS = gpu_env.TERMS + GETUP
UP_MIN = 0.9          # cos of 26° trunk tilt
HEIGHT_MIN = 0.85     # × standing trunk height (the walk's height band floor)
LOAD_MIN = 0.05       # body weights on each paw
SPEED_MAX = 0.25      # m/s, trunk
WITHIN_S = 3.0
HOLD_S = 1.0
# The fall limits the walk's tests and the battery use, and the game hands over at.
FALL_HEIGHT, FALL_UP = 0.6, 0.6
# Paws under the body: each paw's horizontal offset from its girdle (the front or rear trunk link's origin) in
# the trunk's heading frame against its offset standing (kernel width, m), times how far under the girdle it is
# against standing (full credit at `PAW_DEPTH` of it).
PAW_SIGMA = 0.08
PAW_DEPTH = 0.8


def _opt(extra, name, default=None):
    return extra[extra.index(name) + 1] if name in extra else default


def random_quat(m, gen):
    """Uniform random rotations (w, x, y, z), Shoemake's method."""
    u = torch.rand(m, 3, device=DEV, generator=gen)
    a, b = torch.sqrt(1 - u[:, 0]), torch.sqrt(u[:, 0])
    t1, t2 = 2 * math.pi * u[:, 1], 2 * math.pi * u[:, 2]
    return torch.stack([b * torch.cos(t2), a * torch.sin(t1), a * torch.cos(t1), b * torch.sin(t2)], 1)


class GetupEnvs(gpu_env.Envs):
    def __init__(self, n, threads=0, seed=1, binary=None, extra=()):
        extra = list(extra)
        super().__init__(n, threads, seed, binary, extra)
        self.drop_m = gpu_env.arg(extra, "--drop-m", 0.5)
        self.pool_p = gpu_env.arg(extra, "--pool-p", 0.0)
        self.upright_p = gpu_env.arg(extra, "--upright-p", 0.0)
        pool = _opt(extra, "--pool")
        if pool and self.pool_p > 0:
            z = np.load(pool)
            self.pool_q = torch.tensor(z["qpos"], device=DEV, dtype=torch.float32)
            self.pool_v = torch.tensor(z["qvel"], device=DEV, dtype=torch.float32)
        else:
            self.pool_q = None
            self.pool_p = 0.0
        self.log_path = _opt(extra, "--getup-log")
        # Collecting walk falls (`fall_pool.py`): episodes end at the fall limits, the state there is kept.
        self.collect = False
        self.collected_q, self.collected_v = [], []
        self.info["terms"] = TERMS
        self.nk = len(TERMS)
        c = self.cat
        # Every shape of the cat, for the drop's lowest point.
        mjm = c.mjm
        geoms = [g for g in range(mjm.ngeom) if mjm.geom_bodyid[g] != 0]
        self.all_geoms = torch.tensor(geoms, device=DEV)
        self.all_caps = torch.tensor([mjm.geom_type[g] == 3 for g in geoms], device=DEV)
        self.all_size = torch.tensor(mjm.geom_size[geoms], device=DEV, dtype=torch.float32)
        z = lambda *s: torch.zeros(*s, device=DEV)
        self.stood = torch.zeros(n, dtype=torch.bool, device=DEV)
        self.run = torch.zeros(n, dtype=torch.long, device=DEV)
        self.success_at = torch.full((n,), -1, dtype=torch.long, device=DEV)
        self.from_pool = torch.zeros(n, dtype=torch.bool, device=DEV)
        self.standing = torch.zeros(n, dtype=torch.bool, device=DEV)
        self.fallen_now = torch.zeros(n, dtype=torch.bool, device=DEV)
        self.g_terms = z(n, len(GETUP))
        # Each paw's standing offset from its girdle (forward, across, down), from the spawn's pose.
        c.forward()
        self.paw_stand = self._paw_offsets()[0].clone()
        self._defer = False
        self.ended_eps = []  # (success, time to stand s or nan, from pool)
        self.within = round(WITHIN_S / self.dt_ctrl)
        self.hold = round(HOLD_S / self.dt_ctrl)

    # --- starts --------------------------------------------------------------------------------------------
    def _lowest(self):
        """Each world's lowest point of any shape, m (after `forward`)."""
        g = self.all_geoms
        xp, q = self.geom_xpos[:, g], self.geom_xquat[:, g]
        r, hl = self.all_size[:, 0], self.all_size[:, 1]
        axis_y = 2.0 * (q[..., 2] * q[..., 3] - q[..., 0] * q[..., 1])
        low = xp[..., 1] - r - torch.where(self.all_caps, hl * axis_y.abs(), torch.zeros_like(axis_y))
        return low.min(1).values

    def _reset(self, mask):
        if self._defer:
            return
        super()._reset(mask)
        idx = mask.nonzero().squeeze(-1)
        m = idx.numel()
        if m == 0:
            return
        self.stood[idx] = False
        self.run[idx] = 0
        self.success_at[idx] = -1
        if self.collect:
            return
        c = self.cat
        q, v = c.qpos[idx].clone(), c.qvel[idx].clone()
        pool = self._u(m) < self.pool_p
        self.from_pool[idx] = pool
        if bool(pool.any()):
            k = torch.randint(0, self.pool_q.shape[0], (int(pool.sum()),), device=DEV, generator=self.gen)
            q[pool], v[pool] = self.pool_q[k], self.pool_v[k]
            # At the start's place on the floor (the walk may have wandered off it).
            q[pool, 0], q[pool, 2] = c.qpos0[0], c.qpos0[2]
        drop = ~pool
        nd = int(drop.sum())
        if nd:
            qd = q[drop]
            quat = random_quat(nd, self.gen)
            yaw = math.pi * (2 * self._u(nd) - 1)
            turn = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.zeros_like(yaw)], 1)
            upright = (self._u(nd) < self.upright_p).unsqueeze(1)
            qd[:, 3:7] = torch.where(upright, turn, quat)
            s = self._u(nd, 1)
            u = c.lo + (c.hi - c.lo) * self._u(nd, len(c.hinges))
            qd[:, c.qadr] = (c.stand + s * (u - c.stand)).clamp(c.lo, c.hi)
            qd[:, 1] = 1.0
            q[drop] = qd
            v[drop] = 0.0
        c.qpos[idx], c.qvel[idx] = q, v
        if nd:
            c.forward()
            low = self._lowest()[idx]
            lift = torch.where(drop, self.drop_m * self._u(m) - low, torch.zeros_like(low))
            c.qpos[idx, 1] += lift

    def _paw_offsets(self):
        """Each paw's offset from its girdle in the trunk's heading frame: (N, 4, [forward, across, down]), m."""
        c = self.cat
        a0, _ = c.body(self.rear)
        a1, _ = c.body(self.front)
        f = a1 - a0
        f = torch.nn.functional.normalize(f * torch.tensor([1.0, 0.0, 1.0], device=DEV), dim=1)
        side = torch.stack([-f[:, 2], torch.zeros_like(f[:, 0]), f[:, 0]], 1)
        out = []
        for leg, link in enumerate(self.paw_link):
            p, q = c.body(link)
            d = p + rot(q, self.paw_off[leg].expand_as(p)) - (a1 if leg < 2 else a0)
            out.append(torch.stack([(d * f).sum(1), (d * side).sum(1), -d[:, 1]], 1))
        return torch.stack(out, 1)

    # --- stepping ------------------------------------------------------------------------------------------
    def step_t(self, actions):
        self._defer = True
        try:
            obs, terms, _ = super().step_t(actions)
        finally:
            self._defer = False
        c = self.cat
        names = gpu_env.TERMS
        up, height = terms[:, names.index("up")], terms[:, names.index("height")]
        a0, _ = c.body(self.rear)
        a1, _ = c.body(self.front)
        v0, _ = c.com_vel(self.rear)
        v1, _ = c.com_vel(self.front)
        speed = ((v0 + v1) * 0.5).norm(dim=1)
        off = self._paw_offsets()
        err = (off[..., :2] - self.paw_stand[:, :2]).norm(dim=-1)
        depth = (off[..., 2] / (PAW_DEPTH * self.paw_stand[:, 2])).clamp(0, 1)
        paws = (torch.exp(-(err / PAW_SIGMA) ** 2) * depth).mean(1)
        touch = terms[:, names.index("body_touch")] > 0
        standing = ((up > UP_MIN) & (height > HEIGHT_MIN) & (self.loads > LOAD_MIN).all(1) & ~touch
                    & (speed < SPEED_MAX))
        self.standing = standing
        self.fallen_now = (height < FALL_HEIGHT) | (up < FALL_UP)
        self.stood |= standing
        self.run = torch.where(standing, self.run + 1, torch.zeros_like(self.run))
        start = self.t - self.run  # the control step the current stand began
        ok = (self.success_at < 0) & (self.run >= self.hold) & (start <= self.within)
        self.success_at = torch.where(ok, start, self.success_at)
        # The constraints only once the cat has stood this episode.
        self.cons = torch.where(self.stood.unsqueeze(1), self.cons, torch.full_like(self.cons, -1.0))
        self.g_terms = torch.stack([up, height, paws, standing.float()], 1)
        terms = torch.cat([terms, self.g_terms], 1)
        bad = ~torch.isfinite(c.qpos).all(1)
        trunc = self.t >= self.episode
        ended = bad | trunc
        if self.collect:
            fell = self.fallen_now & ~bad & (self.t > 30)
            if bool(fell.any()):
                self.collected_q.append(c.qpos[fell].clone())
                self.collected_v.append(c.qvel[fell].clone())
            ended = ended | self.fallen_now
        if bool(ended.any()):
            e = ended.nonzero().squeeze(-1)
            succ = (self.success_at[e] >= 0).tolist()
            tts = (self.success_at[e].float() * self.dt_ctrl).tolist()
            for s, t, p in zip(succ, tts, self.from_pool[e].tolist()):
                self.ended_eps.append((s, t if s else math.nan, p))
            self._reset(ended)
            obs = self._obs(self._states())
        flags = torch.stack([bad.float(), (trunc & ~bad).float()], 1)
        return obs, terms, flags

    def check(self):
        out = super().check()
        if self.log_path and self.ended_eps:
            e = np.array(self.ended_eps, dtype=np.float64)
            rec = {"episodes": len(e), "success": float(e[:, 0].mean()),
                   "success_drop": float(e[e[:, 2] == 0, 0].mean()) if (e[:, 2] == 0).any() else None,
                   "success_pool": float(e[e[:, 2] == 1, 0].mean()) if (e[:, 2] == 1).any() else None,
                   "time_to_stand_s": float(np.nanmean(e[:, 1])) if e[:, 0].any() else None}
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        self.ended_eps = []
        return out
