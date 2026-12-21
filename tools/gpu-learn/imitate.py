"""Motion imitation of one reference walk stride (DeepMimic, Peng et al. 2018, "DeepMimic: Example-Guided Deep
Reinforcement Learning of Physics-Based Character Skills", ACM TOG 37(4)): whole-pose tracking terms and
reference state initialisation.

The reference (`walk-ref-headtail.json` in the fleet's baselines: track-ref's stride with #171's measured head,
neck and spine curves; `--imitate <file>` in the env's args) is one seamless stride on the env's gait clock at
60 Hz: the pelvis's pose and every hinge's angle and rate per frame, and the paw centres. It is read at the env's
clock phase (so its timing follows the asked speed: the clock runs at the game's stride frequency for that speed,
and rates scale by it over the reference's) in the cat's own heading frame (yaw removed: the cat walks to goals
in any direction). Its stride length is the reference's at every speed: below 0.553 m/s its stance paws sweep
faster than the body moves (0.30 m/s at an asked 0.2). Scaling the fore-aft limb hinges about their means to
shorten it sinks the stance paw up to 20 mm into the floor at 0.2 m/s, so a shorter stride needs a retarget (IK).

The four kernels, each in [0, 1] and 1 on the reference (DeepMimic's eq. 5-8). Their scales are set so that the
first round's best from-scratch imitation walk (f8h6s it1410, on the Rust env at 0.553 m/s, every hinge but the
tail at weight 1) scores about 0.6-0.7 on each, so each still pays for getting closer. The first round's
scales, set on c7c's warm start, left f8h6s's rate kernel flat (0.007) and its paw and pelvis-height kernels
saturated (0.85, 0.98): its pelvis bobbed 29 mm (the reference 15) and its hind landed with a one-step jolt that
unloaded the other hind paw in late stance (a re-tap at every hind touchdown), at no cost in reward.

- pose: exp(-0.6 sum_j w_j dq_j^2), every hinge's angle error and the pelvis's tilt (its rotation with the yaw
  removed, the angle between the two); every hinge and the tilt weigh 1 but the tail, `TAIL_W` (its curve is
  still a placeholder);
- vel: exp(-0.003 sum_j w_j dqd_j^2), the hinge rates, same weights;
- paw: exp(-100 sum_e |dp_e|^2), each paw centre from the pelvis, in the heading frame (m);
- root: exp(-20000 dh^2), the pelvis's height (m).

The reward mixes them as the paper does (0.65, 0.1, 0.15, 0.1; `MIX`).

The stand clip (`Ref.set_stand`): the plant's stand pose (the spawn, from `cat-reference.json` through the
exporter) held still, every rate 0. A world asked for speed 0 is scored against it instead of the stride, with
the same kernels (multi-clip imitation conditioned on the asked speed).
"""

import json
import math

import torch

TAIL_W = 0.1
SCALE = {"pose": 0.6, "vel": 0.003, "paw": 100.0, "root": 20000.0}
MIX = {"pose": 0.65, "vel": 0.1, "paw": 0.15, "root": 0.1}
NAMES = list(MIX)


def qmul(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat([aw * bw - (av * bv).sum(-1, keepdim=True),
                      aw * bv + bw * av + torch.cross(av, bv, dim=-1)], -1)


def qinv(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def rot(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def heading(q):
    """The yaw-only rotation of q (w, x, y, z), the cat facing -Z: about +Y, taking -Z to q's forward on the floor."""
    f = rot(q, torch.tensor([0.0, 0.0, -1.0], device=q.device).expand_as(q[..., 1:]))
    psi = torch.atan2(f[..., 0], -f[..., 2])
    z = torch.zeros_like(psi)
    return torch.stack([torch.cos(-psi / 2), z, torch.sin(-psi / 2), z], -1)


def local(root_pos, root_quat, paws):
    """Paw centres (..., 4, 3) from the pelvis in its heading frame, and the pelvis's tilt (heading removed)."""
    hq = qinv(heading(root_quat))
    rel = rot(hq.unsqueeze(-2).expand(*paws.shape[:-1], 4), paws - root_pos.unsqueeze(-2))
    return rel, qmul(hq, root_quat)


class Ref:
    def __init__(self, path, hinge_names, device="cpu", sharp=1.0):
        d = json.load(open(path))
        assert d["hinges"] == list(hinge_names), "the reference's hinges are not this model's"
        fr = d["frames"]
        t = lambda k: torch.tensor([f[k] for f in fr], dtype=torch.float32, device=device)
        self.meta = d["meta"]
        self.f_ref = float(d["meta"]["stride_hz"])
        self.n = len(fr)
        self.hinges, self.rates = t("hinges"), t("hinge_rates")
        self.root_pos, self.root_quat = t("root_pos"), t("root_quat")
        self.root_vel, self.root_angvel = t("root_vel"), t("root_angvel")
        self.paws_world = t("paws")
        self.paws, self.tilt = local(self.root_pos, self.root_quat, self.paws_world)
        self.w = torch.tensor([TAIL_W if n.startswith("tail") else 1.0 for n in hinge_names], device=device)
        self.device = device
        self.scale = {k: v * sharp for k, v in SCALE.items()}

    def set_stand(self, hinges, root_pos, root_quat, paws_world):
        """The stand clip: hinge angles (H,), root pose and paw centres (4 × 3), world, held still."""
        paws, tilt = local(root_pos.unsqueeze(0), root_quat.unsqueeze(0), paws_world.unsqueeze(0))
        self.stand = {"hinges": hinges, "rates": torch.zeros_like(hinges), "height": root_pos[1],
                      "paws": paws[0], "tilt": tilt[0]}

    def _ix(self, phase):
        x = torch.frac(phase) * self.n
        i0 = x.floor().long() % self.n
        return i0, (i0 + 1) % self.n, (x - x.floor()).unsqueeze(-1)

    def at(self, phase):
        """The reference at clock phases (N,): hinges, rates, pelvis height, paws (heading frame), tilt,
        pelvis quat, its world linear and angular velocity (per reference second)."""
        i0, i1, a = self._ix(phase)
        lerp = lambda x: x[i0] * (1 - a.view(-1, *[1] * (x.dim() - 1))) + x[i1] * a.view(-1, *[1] * (x.dim() - 1))
        nq = lambda q: q / q.norm(dim=-1, keepdim=True)
        q1 = torch.where(((self.root_quat[i0] * self.root_quat[i1]).sum(-1, keepdim=True) < 0),
                         -self.root_quat[i1], self.root_quat[i1])
        t1 = torch.where(((self.tilt[i0] * self.tilt[i1]).sum(-1, keepdim=True) < 0), -self.tilt[i1], self.tilt[i1])
        return {"hinges": lerp(self.hinges), "rates": lerp(self.rates), "height": lerp(self.root_pos[:, 1]),
                "paws": lerp(self.paws), "tilt": nq(self.tilt[i0] * (1 - a) + t1 * a),
                "quat": nq(self.root_quat[i0] * (1 - a) + q1 * a), "vel": lerp(self.root_vel),
                "angvel": lerp(self.root_angvel)}

    def terms(self, phase, rate_scale, th, thd, root_pos, root_quat, paws, stand=None):
        """The four kernels (N, 4: pose, vel, paw, root) of a state against the reference at `phase`, its rates
        times `rate_scale` (the clock's frequency over the reference's); against the stand clip where `stand`
        (N, bool). `root_pos`'s height is over the ground under the cat."""
        r = self.at(phase)
        if stand is not None:
            for k, v in self.stand.items():
                m = stand.view(-1, *[1] * (r[k].dim() - 1))
                r[k] = torch.where(m, v, r[k])
            rate_scale = torch.where(stand, torch.zeros_like(rate_scale), rate_scale)
        paw_l, tilt = local(root_pos, root_quat, paws)
        dot = (tilt * r["tilt"]).sum(-1).abs().clamp(max=1.0)
        d_tilt = 2.0 * torch.acos(dot)
        pose = (self.w * (th - r["hinges"]) ** 2).sum(-1) + d_tilt ** 2
        vel = (self.w * (thd - r["rates"] * rate_scale.unsqueeze(-1)) ** 2).sum(-1)
        paw = ((paw_l - r["paws"]) ** 2).sum((-1, -2))
        root = (root_pos[:, 1] - r["height"]) ** 2
        return torch.stack([torch.exp(-self.scale[k] * x) for k, x in zip(NAMES, (pose, vel, paw, root))], -1)

    def reward(self, k):
        return sum(MIX[n] * k[..., i] for i, n in enumerate(NAMES))


def rsi_state(ref, phase, rate_scale, xz):
    """Reference state initialisation: the free joint's qpos (7) and qvel (6, MuJoCo's: linear in the world,
    angular in the body) and the hinges' angles and rates at `phase`, placed at floor point `xz` (N, 2)."""
    r = ref.at(phase)
    s = rate_scale.unsqueeze(-1)
    pos = torch.stack([xz[:, 0], r["height"], xz[:, 1]], -1)
    q = r["quat"]
    w_body = rot(qinv(q), r["angvel"] * s)
    return (torch.cat([pos, q], -1), torch.cat([r["vel"] * s, w_body], -1),
            r["hinges"], r["rates"] * s)


def phase_ok(meta):
    """The reference's clock is the env's walk clock (LH at 0, LF 0.25, RH 0.5, RF 0.75)."""
    t = meta["touchdown_phase"]
    return all(math.isclose(t[k], v) for k, v in {"LH": 0.0, "LF": 0.25, "RH": 0.5, "RF": 0.75}.items())
