"""The imitation reward's checks before any training, all on the CPU (`imitate.py`):

1. FK: the reference's qpos through plain MuJoCo on the exporter's model gives back its paw centres;
2. ranking: the reward's kernels on the reference replayed kinematically, on a statue (the cat standing, zero
   action) and on a policy (`--policy`, e.g. c7c), both on learned-walk's Rust env (the exam's: 20 cats, the
   checkpoint's mean action, straight on), read at the env's clock phase;
3. PD tracking: plain MuJoCo, from reference state initialisation at several phases, each hinge's PD law at
   the env's stiffest (k × 1.75, damping k × `HOLD_DAMPING_S` + h·k) toward the reference's angle and rate,
   torques boxed by the Hill caps; how long each start stays up (the env's fall: height under 0.6 of standing
   or the front trunk's up under 0.6) and its reward meanwhile.

    python imitate_check.py <walk-ref.json> --policy <ckpt> --env-args "..." [--model model.json]

Prints one JSON object.
"""

import argparse
import json
import math
import os
import sys

import mujoco
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim  # noqa: E402

sim.DEV = "cpu"
import imitate  # noqa: E402
import mjcf  # noqa: E402
from gpu_env import HOLD_DAMPING_S, RANGE_RAD, TARSUS_RANGE_RAD, stride_hz  # noqa: E402
from run_learn import learn_dir  # noqa: E402

sys.path.insert(1, learn_dir())
from train import ActorCritic, Envs, load_net  # noqa: E402


class CpuCat:
    """The env's MJCF on plain MuJoCo, one world."""

    def __init__(self, spec):
        self.spec = spec
        L = spec["links"]
        self.h = 1.0 / (spec["physics_hz"] * spec["substeps"])
        xml = mjcf.build(spec, self.h, solref=(0.005, 1.0), solimp=(0.95, 0.99, 0.001), armature=True)
        self.m = mujoco.MjModel.from_xml_string(xml.replace('ls_iterations="10"', 'ls_iterations="20"'))
        self.d = mujoco.MjData(self.m)
        self.hinges = [i for i, l in enumerate(L) if l["parent"] is not None]
        self.names = [L[i]["name"] for i in self.hinges]
        body = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, l["name"]) for l in L]
        for i in reversed(range(len(L))):
            if body[i] < 0:
                body[i] = body[next(c for c, l in enumerate(L) if l["parent"] == i)]
        self.body = body
        jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, L[i]["name"]) for i in self.hinges]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([self.m.jnt_dofadr[j] for j in jid])
        g = lambda k: np.array([L[i][k] for i in self.hinges])
        self.stand, self.lo, self.hi, self.k = g("stand"), g("lo"), g("hi"), g("k")
        self.range = np.array([TARSUS_RANGE_RAD if n.startswith("tarsus") else RANGE_RAD for n in self.names])
        self.caps = sim.Caps(L, self.hinges)
        self.paw_body = [body[p["link"]] for p in spec["paws"]]
        self.paw_off = np.array([p["paw"] for p in spec["paws"]])
        self.rear, self.front = spec.get("rear", 0), spec.get("front", 1)

    def set(self, qroot, qdroot, th, thd):
        d = self.d
        d.qpos[:7], d.qvel[:6] = qroot, qdroot
        d.qpos[self.qadr], d.qvel[self.vadr] = th, thd
        mujoco.mj_forward(self.m, d)

    def paws(self):
        d = self.d
        out = []
        for b, o in zip(self.paw_body, self.paw_off):
            q = torch.tensor(d.xquat[b], dtype=torch.float32)
            out.append(d.xpos[b] + imitate.rot(q, torch.tensor(o, dtype=torch.float32)).numpy())
        return np.array(out)

    def state(self):
        d = self.d
        return (d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy(), d.xpos[self.body[0]].copy(),
                d.xquat[self.body[0]].copy(), self.paws())

    def fallen(self):
        d = self.d
        at = 0.5 * (d.xpos[self.body[self.rear]] + d.xpos[self.body[self.front]])
        q = torch.tensor(d.xquat[self.body[self.front]], dtype=torch.float32)
        up = imitate.rot(q, torch.tensor([0.0, 1.0, 0.0]))[1].item()
        return at[1] / self.spec["stand_height"] < 0.6 or up < 0.6


def terms(ref, phase, scale, th, thd, rp, rq, paws):
    T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    k = ref.terms(T(phase), T(scale), T(th), T(thd), T(rp), T(rq), T(paws))
    return k, ref.reward(k)


def summary(k, r):
    k, r = torch.cat(k), torch.cat(r)
    return {"reward": round(float(r.mean()), 4), **{n: round(float(k[:, i].mean()), 4)
                                                     for i, n in enumerate(imitate.NAMES)}}


def rust_run(ckpt, a, ref, info_out):
    """Kernels on learned-walk's Rust env: the policy's mean action, or zero (a statue) without one."""
    envs = Envs(a.envs, 4, 101, extra=a.env_args.split() + ["--noise", "100"])
    info = envs.info
    nh = len(info["hinges"])
    assert info["hinges"] == a.names, "the Rust env's hinges are not the reference's"
    stand = np.array(a.spec_stand)
    paws = info["paw_links"]
    off = np.array([info["paws"][i][:3] for i in paws])
    net, speed = None, 0.4
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        net = ActorCritic(envs.no, envs.na)
        load_net(net, ck["net"])
        speed = ck["stage"]["speed"]
    envs.speed(speed)
    obs = envs.reset()
    alive = np.ones(a.envs, bool)
    ks, rs = [], []
    scale = float(stride_hz(torch.tensor(speed))) / ref.f_ref
    for t in range(int(a.seconds * 60)):
        pose = envs.pose()  # x y z qx qy qz qw per link
        th = obs[:, 10:10 + nh] + stand
        thd = obs[:, 10 + nh:10 + 2 * nh] * 10.0
        s, c = obs[:, 14 + 2 * nh], obs[:, 15 + 2 * nh]
        phase = (np.arctan2(s, c) / (2 * math.pi)) % 1.0
        rq = np.concatenate([pose[:, 0, 6:7], pose[:, 0, 3:6]], 1)
        pq = np.concatenate([pose[:, paws, 6:7], pose[:, paws, 3:6]], 2)
        pw = pose[:, paws, :3] + imitate.rot(torch.tensor(pq, dtype=torch.float32),
                                             torch.tensor(off, dtype=torch.float32).expand(len(pose), 4, 3)).numpy()
        if t >= 60:  # the first second is the start from standing
            k, r = terms(ref, phase[alive], np.full(alive.sum(), scale), th[alive], thd[alive], pose[alive, 0, :3],
                         rq[alive], pw[alive])
            ks.append(k), rs.append(r)
        if net is None:
            act = np.zeros((a.envs, envs.na), np.float32)
        else:
            with torch.no_grad():
                act = net.dist(torch.tensor(obs)).mean.clamp(-1, 1).numpy()
        obs, _, flags = envs.step(act)
        alive &= ~(flags[:, 0] > 0)
    envs.close()
    info_out["falls"] = int((~alive).sum())
    return summary(ks, rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--policy", default="")
    ap.add_argument("--env-args", default="")
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--hold", type=float, default=4.0, help="PD tracking: seconds per start")
    ap.add_argument("--model", default=os.environ.get("GPU_CAT_MODEL31", os.path.join(HERE, "..", "..", ".scratch",
                                                                                         "gpu31", "model.json")))
    a = ap.parse_args()
    spec = json.load(open(a.model))
    cat = CpuCat(spec)
    ref = imitate.Ref(a.ref, cat.names)
    a.names = cat.names
    a.spec_stand = cat.stand.tolist()
    out = {"phase_clock_ok": imitate.phase_ok(ref.meta)}

    # 1. FK of the reference's frames against its own paw centres.
    miss = 0.0
    for i in range(ref.n):
        cat.set(np.r_[ref.root_pos[i].numpy(), ref.root_quat[i].numpy()], np.zeros(6), ref.hinges[i].numpy(),
                np.zeros(len(cat.names)))
        miss = max(miss, float(np.abs(cat.paws() - ref.paws_world[i].numpy()).max()))
    out["fk_worst_paw_miss_mm"] = round(1000 * miss, 2)
    eq_out = (ref.hinges - torch.tensor(cat.stand, dtype=torch.float32)).abs().max(0).values
    out["ref_outside_action_range"] = [cat.names[j] for j in range(len(cat.names)) if eq_out[j] > cat.range[j]]

    # 2. Ranking: the replay (its own FK paws), a statue and the policy on the Rust env.
    ks, rs = [], []
    for i in range(ref.n):
        cat.set(np.r_[ref.root_pos[i].numpy(), ref.root_quat[i].numpy()], np.zeros(6), ref.hinges[i].numpy(),
                ref.rates[i].numpy())
        th, thd, rp, rq, pw = cat.state()
        k, r = terms(ref, [i / ref.n], [1.0], th[None], thd[None], rp[None], rq[None], pw[None])
        ks.append(k), rs.append(r)
    out["replay"] = summary(ks, rs)
    inf = {}
    out["statue"] = rust_run("", a, ref, inf)
    out["statue"]["falls"] = inf["falls"]
    if a.policy:
        out["policy"] = rust_run(a.policy, a, ref, inf)
        out["policy"]["falls"] = inf["falls"]

    # 3. PD tracking from reference state initialisation.
    caps = cat.caps
    k = cat.k * 1.75
    c = k * HOLD_DAMPING_S + cat.h * k
    sub = spec["substeps"] * 4
    starts = []
    for p0 in np.arange(8) / 8:
        qr, qdr, th0, thd0 = imitate.rsi_state(ref, torch.tensor([p0]), torch.tensor([1.0]),
                                               torch.zeros(1, 2))
        cat.set(qr[0].numpy(), qdr[0].numpy(), th0[0].numpy(), thd0[0].numpy())
        t_up, ks, rs = a.hold, [], []
        for step in range(int(a.hold * 60)):
            ph = (p0 + ref.f_ref * (step + 1) / 60.0) % 1.0
            for s in range(sub):
                pt = (p0 + ref.f_ref * (step * sub + s) * cat.h) % 1.0
                r = ref.at(torch.tensor([pt]))
                eq = np.clip(r["hinges"][0].numpy(), np.maximum(cat.lo, cat.stand - cat.range),
                             np.minimum(cat.hi, cat.stand + cat.range))
                th, w = cat.d.qpos[cat.qadr], cat.d.qvel[cat.vadr]
                tau = k * (eq - th) - c * (w - r["rates"][0].numpy())
                down, up = caps(torch.tensor(th[None], dtype=torch.float32), torch.tensor(w[None], dtype=torch.float32))
                cat.d.qfrc_applied[cat.vadr] = np.clip(tau, -down[0].numpy(), up[0].numpy())
                mujoco.mj_step(cat.m, cat.d)
            th, thd, rp, rq, pw = cat.state()
            kk, rr = terms(ref, [ph], [1.0], th[None], thd[None], rp[None], rq[None], pw[None])
            ks.append(kk), rs.append(rr)
            if cat.fallen():
                t_up = (step + 1) / 60.0
                break
        starts.append({"phase": float(p0), "up_s": round(t_up, 2), "fwd_m": round(float(-cat.d.qpos[2]), 3),
                       **summary(ks, rs)})
    out["pd_tracking"] = starts
    out["pd_min_up_s"] = min(s["up_s"] for s in starts)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
