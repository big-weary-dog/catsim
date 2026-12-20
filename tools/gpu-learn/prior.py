"""The walk prior on the GPU env: AMP (Peng et al. 2021) over sagittal segment angles.

The cat's features are `tools/motion-data/features.py`'s `sagittal_angles`, from the link origins and paw
centres (`PLANT` maps the function's points to links), the same function the clips go through. They are taken
every control step and kept in a history; a window is `features.window` of `features.WINDOW + 1` frames `1 / features.HZ`
apart, each low-passed with the clips' [1, 2, 1] / 4 filter at that rate (so the newest filtered frame is one
frame old): their angles and finite-difference velocities.

The discriminator (MLP 256-128, ELU) is trained each iteration with the least-squares loss (real → 1, policy →
−1), a gradient penalty of `GP` on the real windows, and a replay buffer of past policy windows (half of each
policy batch). The style reward is max(0, 1 − ¼ (D − 1)²).

    amp = Amp(envs, "<tierC.npz>")    # after Envs(...)
    amp.reset(mask)                   # worlds that were reset (fills their history with the new pose)
    w = amp.step()                    # after each env step: this step's windows (n × 2·WINDOW·F)
    r = amp.style(w)                  # style reward per world
    amp.update(batch_windows)         # once per iteration, the rollout's windows
"""

import os
import sys

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "motion-data"))
import features  # noqa: E402

# The points of `features.sagittal_angles` on the 31-body cat: link names (their origins, the hinges), "paw"
# for the leg's paw centre.
PLANT = {
    "pelvis": "pelvis", "spine": ["lumbar_1", "lumbar_2", "lumbar_3", "thorax_1"], "withers": "thorax_2",
    "LF": ["humerus_l", "forearm_l", "paw"], "RF": ["humerus_r", "forearm_r", "paw"],
    "LH": ["femur_l", "tibia_l", "tarsus_l", "paw"], "RH": ["femur_r", "tibia_r", "tarsus_r", "paw"],
}
LEGS = ("LF", "RF", "LH", "RH")
GP = 10.0
REPLAY = 1_000_000
LR = 1e-4


def qrot(q, v):
    """Rotate v by quaternions q (w, x, y, z), batched."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


class PlantPoints:
    """Link origins and paw centres of the 31-body cat, from MuJoCo's body poses, as `features` points."""

    def __init__(self, spec, body_of, dev):
        L = spec["links"]
        idx = {l["name"]: i for i, l in enumerate(L)}
        self.body = lambda name: body_of[idx[name]]
        paws = {}
        for leg, p in zip(LEGS, spec["paws"]):  # the spec's paws are LF RF LH RH
            paws[leg] = (body_of[p["link"]], torch.tensor(p["paw"], device=dev, dtype=torch.float32))
        self.paws = paws

    def __call__(self, xpos, xquat):
        """xpos (n, bodies, 3), xquat (n, bodies, 4: w x y z) → the dict `features.sagittal_angles` takes."""
        b = self.body
        out = {"pelvis": xpos[:, b(PLANT["pelvis"])], "withers": xpos[:, b(PLANT["withers"])],
               "spine": xpos[:, [b(x) for x in PLANT["spine"]]]}
        for leg in LEGS:
            pb, off = self.paws[leg]
            paw = xpos[:, pb] + qrot(xquat[:, pb], off.expand(xpos.shape[0], 3))
            pts = [xpos[:, b(x)] for x in PLANT[leg][:-1]] + [paw]
            out[leg] = torch.stack(pts, 1)
        return out


def filtered_windows(hist, stride):
    """(n, 2·WINDOW·F) from a history (n, H, F), newest last: `features.window` of WINDOW + 1 low-passed frames
    `stride` steps apart."""
    k = features.WINDOW + 1
    frames = [hist[:, -1 - stride * j] for j in range(k + 2)][::-1]  # k + 2 raw frames, oldest first
    lp = [0.25 * frames[i] + 0.5 * frames[i + 1] + 0.25 * frames[i + 2] for i in range(k)]
    return features.window(torch.stack(lp, 1))


class Amp:
    def __init__(self, envs, data, dev="cuda", seed=1):
        self.envs = envs
        self.dev = dev
        cat = envs.cat
        self.points = PlantPoints(cat.spec, cat.body_of, dev)
        self.stride = max(1, round(1.0 / (features.HZ * envs.dt_ctrl)))
        self.hlen = self.stride * (features.WINDOW + 2) + 1
        self.used = torch.tensor([features.NAMES.index(n) for n in features.USED], device=dev)
        self.F = len(features.USED)
        d = np.load(data)
        assert list(d["used"]) == list(features.USED), "the data's features are not this features.py's"
        real = torch.tensor(d["windows"], device=dev)
        self.real = real
        self.mean, self.std = real.mean(0), real.std(0) + 1e-3
        self.dim = real.shape[1]
        torch.manual_seed(seed)
        self.disc = nn.Sequential(nn.Linear(self.dim, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                                  nn.Linear(128, 1)).to(dev)
        self.opt = torch.optim.Adam(self.disc.parameters(), lr=LR)
        self.hist = torch.zeros(envs.n, self.hlen, self.F, device=dev)
        self.buf = torch.zeros(REPLAY, self.dim, device=dev)
        self.buf_n, self.buf_at = 0, 0
        self.reset(torch.ones(envs.n, dtype=torch.bool, device=dev))

    def frame(self):
        c = self.envs.cat
        c.forward()
        return features.sagittal_angles(self.points(c.xpos, c.xquat))[:, self.used]

    def reset(self, mask):
        """Fills the history of the worlds in `mask` with their current pose (the clips' held ends)."""
        if bool(mask.any()):
            f = self.frame()
            self.hist[mask] = f[mask].unsqueeze(1).expand(-1, self.hlen, -1)
            self.seed_rsi(mask, f)

    def seed_rsi(self, mask, f):
        """Worlds in `mask` the env just started from a clip frame (`gpu_env --rsi`): their history from the start's
        preceding frames (10 Hz, linear between them at the control rate), the newest the plant's own."""
        fresh = getattr(self.envs, "rsi_fresh", None)
        if fresh is None:
            return
        m = mask & fresh
        if not bool(m.any()):
            return
        h = self.envs.rsi_hist[self.envs.rsi_k[m]]  # (k, HIST, F), oldest first, the newest the start's
        back = torch.arange(self.hlen - 1, -1, -1, device=self.dev, dtype=torch.float32) / self.stride
        at = (h.shape[1] - 1 - back).clamp(min=0)  # frame time of each history slot, oldest slot first
        i0 = at.floor().long().clamp(max=h.shape[1] - 2)
        w = (at - i0).view(1, -1, 1)
        self.hist[m] = h[:, i0] * (1 - w) + h[:, i0 + 1] * w
        self.hist[m, -1] = f[m]

    def step(self, ended=None):
        """After an env step (whose resets already ran): push this step's frame; refill the reset worlds."""
        f = self.frame()
        self.hist = torch.roll(self.hist, -1, 1)
        self.hist[:, -1] = f
        if ended is not None and bool(ended.any()):
            self.hist[ended] = f[ended].unsqueeze(1).expand(-1, self.hlen, -1)
            self.seed_rsi(ended, f)
        return filtered_windows(self.hist, self.stride)

    def d(self, w):
        return self.disc((w - self.mean) / self.std).squeeze(-1)

    @torch.no_grad()
    def style(self, w):
        return (1.0 - 0.25 * (self.d(w) - 1.0) ** 2).clamp(min=0.0)

    def update(self, fake, epochs=5, batch=4096):
        """One iteration's discriminator training on the rollout's windows (T·n, dim); returns stats."""
        fake = fake.reshape(-1, self.dim)
        stats = {"d_real": 0.0, "d_fake": 0.0, "gp": 0.0, "acc": 0.0}
        n = 0
        for _ in range(epochs):
            ri = torch.randint(0, self.real.shape[0], (batch,), device=self.dev)
            fi = torch.randint(0, fake.shape[0], (batch,), device=self.dev)
            pol = fake[fi]
            if self.buf_n > 0:
                bi = torch.randint(0, self.buf_n, (batch // 2,), device=self.dev)
                pol = torch.cat([pol[: batch - batch // 2], self.buf[bi]], 0)
            real = self.real[ri].clone().requires_grad_(True)
            dr = self.d(real)
            df = self.d(pol)
            grad = torch.autograd.grad(dr.sum(), real, create_graph=True)[0]
            gp = (grad ** 2).sum(-1).mean()
            loss = ((dr - 1) ** 2).mean() + ((df + 1) ** 2).mean() + 0.5 * GP * gp
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            stats["d_real"] += float(dr.mean())
            stats["d_fake"] += float(df.mean())
            stats["gp"] += float(gp)
            stats["acc"] += 0.5 * (float((dr > 0).float().mean()) + float((df < 0).float().mean()))
            n += 1
        # The replay buffer: a random share of this iteration's windows.
        k = min(fake.shape[0], 16384)
        add = fake[torch.randint(0, fake.shape[0], (k,), device=self.dev)]
        i = (self.buf_at + torch.arange(k, device=self.dev)) % REPLAY
        self.buf[i] = add
        self.buf_at = (self.buf_at + k) % REPLAY
        self.buf_n = min(REPLAY, self.buf_n + k)
        return {k_: round(v / n, 4) for k_, v in stats.items()}

    def state_dict(self):
        return {"disc": self.disc.state_dict(), "opt": self.opt.state_dict()}

    def load_state_dict(self, sd):
        self.disc.load_state_dict(sd["disc"])
        self.opt.load_state_dict(sd["opt"])

