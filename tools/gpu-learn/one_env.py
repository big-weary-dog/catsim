"""One command-conditioned policy for walk, stop, stand and get-up (DeepMimic multi-clip with fallen starts, as
in ASE and CARL): `gpu_env.Envs` with the walk-stop's speed-conditioned clips (the stand clip at asked speed 0,
the walk reference above), plus a share of episodes that start fallen, so the get-up is learned by the same
network rather than a second policy joined by a switch.

Starts (`--fallen-p p`, `--pool <npz>`, `--pool-share s`, `--drop-m h`, `--upright-p u`): each reset is the
walk's own (the stand, or the reference at a random phase, RSI) except a share p, which starts fallen: a share s
of those from a recorded walk fall (`tools/getup/fall_pool.py`), the rest dropped 0 to h m from a random pose
and orientation (a share u only turned about the vertical). The drops and the pool are `getup_env`'s, reused.
`--fallen-ramp q k` raises the fallen share linearly from p to q over the first k control steps (a curriculum
for a run resumed from a walking policy).

Until a fallen-start cat first stands (`getup_env`'s standing test):
- no fall ends its episode (it starts fallen), only the time limit or a non-finite state;
- every CaT constraint is off (the walk's posture and stride constraints break by definition while lying, and
  with them on the get-up policy learned to lie down: getup report, g3/g4);
- the reward is the get-up's (`one_train.getup_reward`: upright, height, paws under the body) in place of the
  walk's (flag term `getting_up`).
From the first stand on it is a walk episode like any other: the walk's reward and constraints, and a fall ends
it. A walk start counts as stood from its first step.

`check()` appends one JSON line per call to `--getup-log <path>`: the fallen-start episodes ended since the last
call, the share that stood (within the episode, and within `getup_env.WITHIN_S`), and the mean time to stand.
"""

import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "getup"))
import getup_env  # noqa: E402
import gpu_env  # noqa: E402
from gpu_env import DEV  # noqa: E402

TERMS = getup_env.TERMS + ["getting_up"]


class OneEnvs(getup_env.GetupEnvs):
    def __init__(self, n, threads=0, seed=1, binary=None, extra=()):
        extra = list(extra)
        self.fallen_p0 = self.fallen_p = gpu_env.arg(extra, "--fallen-p", 0.0)
        i = extra.index("--fallen-ramp") if "--fallen-ramp" in extra else None
        self.fallen_ramp = (float(extra[i + 1]), int(extra[i + 2])) if i is not None else None
        self.calls = 0
        share = gpu_env.arg(extra, "--pool-share", 0.5)
        # The get-up env draws pool against drop per fallen start with its own `--pool-p`.
        extra = [*extra, "--pool-p", str(share)]
        self.fallen_start = torch.zeros(n, dtype=torch.bool, device=DEV)
        self.stand_t = torch.full((n,), -1, dtype=torch.long, device=DEV)
        self.fallen_eps = []  # (stood, within WITHIN_S, time to stand s or nan, from pool)
        super().__init__(n, threads, seed, binary, extra)
        self.info["terms"] = TERMS
        self.nk = len(TERMS)

    def _reset(self, mask):
        if self._defer:
            return
        idx = mask.nonzero().squeeze(-1)
        m = idx.numel()
        if m == 0:
            return
        fallen = self._u(m) < self.fallen_p
        walk = torch.zeros_like(mask)
        walk[idx[~fallen]] = True
        down = torch.zeros_like(mask)
        down[idx[fallen]] = True
        # A walk start: the walk env's own reset (stand or RSI).
        super(getup_env.GetupEnvs, self)._reset(walk)
        # A fallen start: the get-up env's (the walk env's reset, then a drop or a pool fall over it).
        getup_env.GetupEnvs._reset(self, down)
        self.fallen_start[idx] = fallen
        self.stood[idx] = ~fallen
        self.stand_t[idx] = -1

    def step_t(self, actions):
        if self.fallen_ramp:
            q, k = self.fallen_ramp
            self.fallen_p = self.fallen_p0 + (q - self.fallen_p0) * min(1.0, self.calls / max(1, k))
        self.calls += 1
        self._defer = True
        try:
            obs, terms, flags = super(getup_env.GetupEnvs, self).step_t(actions)
        finally:
            self._defer = False
        c = self.cat
        names = gpu_env.TERMS
        up, height = terms[:, names.index("up")], terms[:, names.index("height")]
        v0, _ = c.com_vel(self.rear)
        v1, _ = c.com_vel(self.front)
        speed = ((v0 + v1) * 0.5).norm(dim=1)
        off = self._paw_offsets()
        err = (off[..., :2] - self.paw_stand[:, :2]).norm(dim=-1)
        depth = (off[..., 2] / (getup_env.PAW_DEPTH * self.paw_stand[:, 2])).clamp(0, 1)
        paws = (torch.exp(-(err / getup_env.PAW_SIGMA) ** 2) * depth).mean(1)
        touch = terms[:, names.index("body_touch")] > 0
        standing = ((up > getup_env.UP_MIN) & (height > getup_env.HEIGHT_MIN)
                    & (self.loads > getup_env.LOAD_MIN).all(1) & ~touch & (speed < getup_env.SPEED_MAX))
        getting_up = ~self.stood  # this step was still the get-up's
        first = getting_up & standing
        self.stand_t = torch.where(first, self.t, self.stand_t)
        self.stood |= standing
        self.standing = standing
        self.cons = torch.where(getting_up.unsqueeze(1), torch.full_like(self.cons, -1.0), self.cons)
        self.g_terms = torch.stack([up, height, paws, standing.float()], 1)
        terms = torch.cat([terms, self.g_terms, getting_up.float().unsqueeze(1)], 1)
        bad = ~torch.isfinite(c.qpos).all(1)
        fell = ((flags[:, 0] > 0) & ~getting_up) | bad
        trunc = ~fell & (self.t >= self.episode)
        ended = fell | trunc
        if bool(ended.any()):
            e = ended.nonzero().squeeze(-1)
            e = e[self.fallen_start[e]]
            if e.numel():
                st = self.stand_t[e]
                within = (st >= 0) & (st <= self.within)
                for s, w, t, p in zip((st >= 0).tolist(), within.tolist(), (st.float() * self.dt_ctrl).tolist(),
                                      self.from_pool[e].tolist()):
                    self.fallen_eps.append((s, w, t if s else math.nan, p))
            self._reset(ended)
            obs = self._obs(self._states())
        flags = torch.stack([fell.float(), trunc.float()], 1)
        return obs, terms, flags

    def check(self):
        out = super(getup_env.GetupEnvs, self).check()
        if self.log_path and self.fallen_eps:
            e = np.array(self.fallen_eps, dtype=np.float64)
            rec = {"fallen_p": round(self.fallen_p, 4), "fallen_episodes": len(e), "stood": float(e[:, 0].mean()), "stood_within": float(e[:, 1].mean()),
                   "stood_drop": float(e[e[:, 3] == 0, 1].mean()) if (e[:, 3] == 0).any() else None,
                   "stood_pool": float(e[e[:, 3] == 1, 1].mean()) if (e[:, 3] == 1).any() else None,
                   "time_to_stand_s": float(np.nanmean(e[:, 2])) if e[:, 0].any() else None}
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        self.fallen_eps = []
        return out
