"""PPO (Schulman 2017, legged-gym style: Rudin 2021) for physcat's learned walk, on CUDA.

Steps many headless ABA cats through `physcat-learn-env` (src/physcat/learn/env.rs) over a pipe. The
policy sets each hinge's PD equilibrium and stiffness; the engine caps every torque by the Hill caps.
The reward is forward speed, upright, alive, energy, smoothness and a soft style prior (the walk's contact
pattern from `gaits.walk`); nothing tracks joint angles.

    tools/learn/.venv/bin/python tools/learn/train.py --out <dir> [--envs 512] [--iters 100000]
"""

import argparse
import json
import os
import struct
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def env_binary():
    # The shared build folder's release binary has one name for every checkout, so another checkout's build
    # can replace it under a run: `tools/learn/build-env.sh` keeps this checkout's own copy, used first.
    own = os.environ.get("PHYSCAT_LEARN_ENV") or os.path.join(ROOT, ".scratch", "bin", "physcat-learn-env")
    if os.path.exists(own):
        return own
    target = os.environ.get("CARGO_TARGET_DIR")
    if not target:
        # The shared build folder (.cargo/config.toml); the env binary lands in its release dir.
        cfg = open(os.path.join(ROOT, ".cargo", "config.toml")).read()
        for line in cfg.splitlines():
            if line.strip().startswith("target-dir"):
                target = line.split("=", 1)[1].strip().strip('"')
        target = target or os.path.join(ROOT, "target")
        if not os.path.isabs(target):
            target = os.path.join(ROOT, target)
    return os.path.join(target, "release", "physcat-learn-env")


class Envs:
    """The Rust env server: raw little-endian f32 arrays over its stdin and stdout."""

    def __init__(self, n, threads, seed, binary=None, extra=()):
        self.p = subprocess.Popen(
            [binary or env_binary(), "--envs", str(n), "--threads", str(threads), "--seed", str(seed), *extra],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.info = json.loads(self.p.stdout.readline())
        self.n, self.no, self.na = n, self.info["obs"], self.info["act"]
        self.nk = len(self.info["terms"])

    def _read(self, count):
        b = self.p.stdout.read(4 * count)
        return np.frombuffer(b, dtype="<f4").copy()

    def _send(self, cmd, payload=b""):
        self.p.stdin.write(cmd + payload)
        self.p.stdin.flush()

    def reset(self):
        self._send(b"R")
        return self._read(self.n * self.no).reshape(self.n, self.no)

    def step(self, actions):
        self._send(b"S", np.ascontiguousarray(actions, dtype="<f4").tobytes())
        obs = self._read(self.n * self.no).reshape(self.n, self.no)
        terms = self._read(self.n * self.nk).reshape(self.n, self.nk)
        flags = self._read(self.n * 2).reshape(self.n, 2)
        return obs, terms, flags

    def check(self):
        self._send(b"C")
        return self._read(11)

    def course(self, length):
        """Each env's course goals (N × length × [x, z])."""
        self._send(b"K")
        return self._read(self.n * length * 2).reshape(self.n, length, 2)

    def gait(self):
        """The gait each env's clock asks for: [stride Hz, touchdown phase LF RF LH RH, duty LF RF LH RH]."""
        self._send(b"W")
        return self._read(self.n * 9).reshape(self.n, 9)

    def speed_now(self, v):
        """Sets every env's asked speed now, within the episode."""
        self._send(b"V", struct.pack("<f", v))

    def goals(self):
        """Each env's asked goal: [x, z, index, reached]; x, z NaN with none."""
        self._send(b"G")
        return self._read(self.n * 4).reshape(self.n, 4)

    def pose(self):
        self._send(b"P")
        return self._read(self.n * self.info["bodies"] * 7).reshape(self.n, -1, 7)

    def speed(self, v):
        self._send(b"F", struct.pack("<f", v))

    def close(self):
        self.p.stdin.close()
        self.p.wait()


class Normaliser(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        m, v, c = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = m - self.mean
        tot = self.count + c
        self.mean += d * c / tot
        self.var = (self.var * self.count + v * c + d * d * self.count * c / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-5, 5)


def mlp(i, o, h=(512, 256, 128)):
    layers, d = [], i
    for w in h:
        layers += [nn.Linear(d, w), nn.ELU()]
        d = w
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def mirror_maps(info, dev):
    """The left-right mirror (x → −x) of an observation and an action, as (index, sign) pairs: obs_m =
    obs[:, i] * sign. Hinges swap side by name (`_l` ↔ `_r`): the body mirrors its ab/adduction axes per
    side, so no limb hinge angle changes sign; a midline yaw or roll hinge's does (the env's `mirror` signs;
    the 18-body's one midline hinge is a pitch). In the trunk frame gravity's and velocity's x flip, the angular
    velocity's y and z (a pseudovector); paws swap LF ↔ RF, LH ↔ RH; swapping sides is half a stride on the
    clock (offsets LH 0, LF ¼, RH ½, RF ¾), so its sin and cos flip; the heading's sin flips."""
    names = info["hinges"]
    swap = lambda n: n[:-2] + {"_l": "_r", "_r": "_l"}[n[-2:]] if n[-2:] in ("_l", "_r") else n
    hp = [names.index(swap(n)) for n in names]
    nh = len(names)
    ms = info.get("mirror", [1.0] * nh)
    hs = [ms[j] for j in hp]
    idx = list(range(10))
    sign = [-1, 1, 1, -1, 1, 1, 1, -1, -1, 1]
    for base in (10, 10 + nh):
        idx += [base + j for j in hp]
        sign += hs
    b = 10 + 2 * nh
    idx += [b + j for j in (1, 0, 3, 2)]
    sign += [1] * 4
    idx += [b + 4, b + 5]
    sign += [-1, -1]
    b += 6
    idx += [b + j for j in hp]
    sign += hs
    b += nh
    idx += [b, b + 1, b + 2]
    sign += [1, -1, 1]
    b += 3
    idx += [b + j for j in hp]
    sign += [1] * nh
    assert len(idx) == info["obs"], (len(idx), info["obs"])
    ai = hp + [nh + j for j in hp]
    assert len(ai) == info["act"]
    t = lambda x: torch.tensor(x, device=dev)
    # The equilibrium half turns with its hinge; the stiffness half is a magnitude and doesn't.
    return (t(idx), t(sign).float()), (t(ai), t(hs + [1.0] * nh).float())


def load_net(net, sd):
    """Loads a checkpoint's weights into `net`, which may observe more than it did: new inputs (at the end)
    start normalised as N(0, 1) and with zero weights into the first layers, so the policy acts as before."""
    own = net.state_dict()
    for k, v in sd.items():
        if own[k].shape != v.shape:
            pad = own[k].clone()
            if k == "norm.mean":
                pad.zero_()
            elif k == "norm.var":
                pad.fill_(1.0)
            else:
                pad.zero_()
            pad[tuple(slice(0, d) for d in v.shape)] = v
            sd[k] = pad
    net.load_state_dict(sd)


LOG_STD_MIN = -5.0
LOG_STD_MAX = 0.0  # log(1.0): standard continuous-control PPO bound (CleanRL / Huang et al. 2022)
ENT_COEF = 0.003


def entropy_coef(mean_std, start_std, base=ENT_COEF):
    """Entropy bonus coefficient: drops to 0 once mean action std exceeds its starting value."""
    return 0.0 if mean_std > start_std else base


def sample_action(d):
    """One PPO action: the Gaussian's raw sample (what the log-prob and the update use) and the env's copy,
    clamped to [-1, 1]. Taking the log-prob at the clamped point instead biases every update whose action hit
    the bound (the density at ±1 stands in for the tail's mass): warm-started walks collapsed within 40-200
    iterations with it (op2 ablations, 2026-12-21)."""
    act = d.sample()
    return act, act.clamp(-1.0, 1.0)


class ActorCritic(nn.Module):
    def __init__(self, no, na):
        super().__init__()
        self.norm = Normaliser(no)
        self.actor = mlp(no, na)
        self.critic = mlp(no, 1)
        self.log_std = nn.Parameter(torch.full((na,), -1.6))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def std(self):
        return self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()

    def clamp_log_std(self):
        with torch.no_grad():
            self.log_std.clamp_(LOG_STD_MIN, LOG_STD_MAX)

    def dist(self, obs):
        mu = self.actor(self.norm(obs))
        return torch.distributions.Normal(mu, self.std().expand_as(mu))

    def value(self, obs):
        return self.critic(self.norm(obs)).squeeze(-1)


# Reward weights over the env's terms (dt-scaled below).
def reward(terms, names, stage):
    t = {n: terms[:, i] for i, n in enumerate(names)}
    v_ask = t["speed_ask"]
    # Speed: a narrow peak at the asked speed, and a linear pull up to it so standing still has a gradient.
    # The speed match's width grows with the asked speed (`track_rel` × v*, at least 0.25 m/s): a fixed
    # 0.25 m/s gives no gradient at all to a cat asked 1.5 m/s going 0.35 (r18).
    width = torch.clamp(stage.get("track_rel", 0.0) * v_ask, min=0.25)
    track = torch.exp(-((t["vx"] - v_ask) / width) ** 2)
    pull = torch.minimum(t["vx"].clamp(min=-0.2), v_ask) / v_ask.clamp(min=0.1)
    upright = torch.clamp((t["up"] - 0.6) / 0.4, 0, 1)
    height = torch.exp(-((t["height"] - 0.95) / 0.12) ** 2)
    r = (
        1.0 * track
        + stage.get("pull", 0.0) * pull
        + 0.5 * upright
        + 0.5 * height
        + 0.5  # alive
        - 1.0 * t["vz"].abs()
        - 0.2 * t["yaw_rate"].abs()
        - 0.02 * t["power"]
        - stage.get("rate", 0.05) * t["act_rate"]
        - stage.get("slip", 1.0) * t["slip"]
        + stage.get("air", 3.0) * t["air"]
        + stage.get("heading", 0.5) * (t["heading"] - 1.0)
        - stage.get("periodic", 0.0) * (t["stance_speed"] + t["swing_load"])
        + stage["style"] * t["contact_ok"]
        + stage.get("reach", 0.0) * t["reached"]
        - stage.get("cap", 0.0) * t["over_cap"]
        - stage.get("touch", 0.0) * t["body_touch"]
    )
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--norm-count", type=float, default=1e6, help="cap on a resumed normaliser's sample count")
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--hours", type=float, default=23.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", default="")
    ap.add_argument("--episode", type=float, default=10.0, help="episode length, s")
    ap.add_argument("--env-args", default="", help="more env options, e.g. '--tau-ms 20 --friction 600 1200'")
    ap.add_argument("--stage", default="", help="JSON stage to start from (overrides the checkpoint's)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA is required (the owner's rule): no CPU fallback"
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)

    envs = Envs(a.envs, a.threads, a.seed, extra=("--episode", str(round(a.episode * 60)), *a.env_args.split()))
    names = envs.info["terms"]
    mo, ma = mirror_maps(envs.info, dev)
    # The asked speed's place in the observation (after the clock and the last action's equilibria).
    nh = len(envs.info["hinges"])
    speed_at = 10 + 2 * nh + 4 + 2 + nh
    dt = envs.info["dt"]
    net = ActorCritic(envs.no, envs.na).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    lr = 3e-4
    # Curriculum: stand (asked speed 0) until episodes last, then walk at 0.4 m/s.
    stage = {"name": "stand", "speed": 0.0, "style": 0.0}
    start_it = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        load_net(net, ck["net"])
        stage = ck["stage"]
        start_it = ck.get("it", 0)
        # A resumed normaliser's count (tens of millions) would barely move on a new stage's inputs (a new
        # speed range, goals): weigh what it has seen as at most `--norm-count` samples (the audit of 18 Dec).
        net.norm.count.clamp_(max=a.norm_count)
    net.clamp_log_std()
    start_std = float(net.std().mean().item())
    if a.stage:
        stage = json.loads(a.stage)
    envs.speed(stage["speed"])
    obs = torch.tensor(envs.reset(), device=dev)

    n, T = a.envs, a.horizon
    ep_len = np.zeros(n)
    ep_ret = np.zeros(n)
    ep_dist = np.zeros(n)
    done_lens, done_rets, done_speeds, done_falls = [], [], [], []
    best_walk = 0.0
    best_score = 0.0
    log = open(os.path.join(a.out, "train.jsonl"), "a")
    t_start = time.time()
    env_time = 0.0
    gamma, lam = stage.get("gamma", 0.99), 0.95

    for it in range(start_it, a.iters):
        if time.time() - t_start > a.hours * 3600:
            break
        B_obs = torch.zeros(T, n, envs.no, device=dev)
        B_act = torch.zeros(T, n, envs.na, device=dev)
        B_logp = torch.zeros(T, n, device=dev)
        B_mu = torch.zeros(T, n, envs.na, device=dev)
        B_val = torch.zeros(T, n, device=dev)
        B_rew = torch.zeros(T, n, device=dev)
        B_done = torch.zeros(T, n, device=dev)
        with torch.no_grad():
            for s in range(T):
                d = net.dist(obs)
                act, act_env = sample_action(d)
                B_obs[s], B_act[s], B_logp[s] = obs, act, d.log_prob(act).sum(-1)
                B_mu[s] = d.mean
                B_val[s] = net.value(obs)
                t0 = time.time()
                o2, terms, flags = envs.step(act_env.cpu().numpy())
                env_time += time.time() - t0
                terms_t = torch.tensor(terms, device=dev)
                flags_t = torch.tensor(flags, device=dev)
                r = reward(terms_t, names, stage) * dt * 10.0
                # Time-outs bootstrap from the value (Rudin 2021); falls end the return.
                r = r + gamma * B_val[s] * flags_t[:, 1]
                B_rew[s] = r
                B_done[s] = (flags_t[:, 0] + flags_t[:, 1]).clamp(max=1)
                obs = torch.tensor(o2, device=dev)
                ep_len += 1
                ep_ret += r.cpu().numpy()
                ep_dist += terms[:, names.index("vx")] * dt
                for e in np.nonzero(flags[:, 0] + flags[:, 1])[0]:
                    done_lens.append(ep_len[e])
                    done_rets.append(ep_ret[e])
                    done_speeds.append(ep_dist[e] / (ep_len[e] * dt))
                    done_falls.append(flags[e, 0])
                    ep_len[e] = ep_ret[e] = ep_dist[e] = 0
            last_val = net.value(obs)
        adv = torch.zeros_like(B_rew)
        gae = torch.zeros(n, device=dev)
        for s in reversed(range(T)):
            nv = last_val if s == T - 1 else B_val[s + 1]
            nd = 1.0 - B_done[s]
            delta = B_rew[s] + gamma * nv * nd - B_val[s]
            gae = delta + gamma * lam * nd * gae
            adv[s] = gae
        ret = adv + B_val
        fmu = B_mu.reshape(T * n, -1)
        fo, fa, fl, fv, fr, fad = (
            B_obs.reshape(T * n, -1),
            B_act.reshape(T * n, -1),
            B_logp.reshape(-1),
            B_val.reshape(-1),
            ret.reshape(-1),
            adv.reshape(-1),
        )
        fad = (fad - fad.mean()) / (fad.std() + 1e-8)
        mb = T * n // 4
        kl_mean = 0.0
        old_std = net.std().detach().clone()
        for _ in range(5):
            perm = torch.randperm(T * n, device=dev)
            for k in range(4):
                idx = perm[k * mb : (k + 1) * mb]
                d = net.dist(fo[idx])
                logp = d.log_prob(fa[idx]).sum(-1)
                ratio = torch.exp(logp - fl[idx])
                pg = -torch.min(ratio * fad[idx], ratio.clamp(0.8, 1.2) * fad[idx]).mean()
                v = net.value(fo[idx])
                v_clip = fv[idx] + (v - fv[idx]).clamp(-0.2, 0.2)
                vl = torch.max((v - fr[idx]) ** 2, (v_clip - fr[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                ent_c = entropy_coef(float(net.std().mean().item()), start_std)
                loss = pg + 1.0 * vl - ent_c * ent
                if stage.get("mirror", 0.0) > 0:
                    # Symmetry loss (Yu, Turk and Liu 2018): the mean action of the mirrored state, mirrored
                    # back, should be this state's. Only for the symmetric gaits (walk, trot: asked below
                    # 2 m/s), whose mirror is half a stride on the clock; a half-bound's or gallop's mirror is
                    # the other lead, which the clock doesn't encode.
                    o_m = fo[idx][:, mo[0]] * mo[1]
                    mu_m = net.dist(o_m).mean[:, ma[0]] * ma[1]
                    sym = (fo[idx][:, speed_at] < 2.0).float()
                    err = ((mu_m - d.mean) ** 2).sum(-1)
                    loss = loss + stage["mirror"] * (err * sym).sum() / sym.sum().clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                net.clamp_log_std()
                with torch.no_grad():
                    # The Gaussians' KL, old to new (the std is shared across states).
                    sd_old, sd = old_std, net.std()
                    kl = (
                        torch.log(sd / sd_old)
                        + (sd_old**2 + (fmu[idx] - d.mean) ** 2) / (2 * sd**2)
                        - 0.5
                    ).sum(-1).mean().item()
                    kl_mean += kl / 20
                    # Adaptive learning rate on the KL (Rudin 2021).
                    if kl > 0.02:
                        lr = max(1e-5, lr / 1.5)
                    elif kl < 0.005 and kl > 0.0:
                        lr = min(1e-3, lr * 1.5)
                    for g in opt.param_groups:
                        g["lr"] = lr

        # The normaliser moves only between iterations, so the rollout's action means and log-probabilities
        # stay those the update starts from (updating it mid-rollout showed as KL ≈ 0.02 at any lr).
        with torch.no_grad():
            net.norm.update(fo)
        if it % 10 == 0 and done_lens:
            L = np.array(done_lens[-2000:])
            S = np.array(done_speeds[-2000:])
            F = np.array(done_falls[-2000:])
            R = np.array(done_rets[-2000:])
            # A walk: the whole 10 s without falling at a mean forward speed of at least 0.3 m/s.
            walked = L * dt * (S >= 0.3)
            best_walk = max(best_walk, float(walked.max()))
            chk = envs.check()
            rec = {
                "it": it,
                "time_h": (time.time() - t_start) / 3600,
                "stage": stage["name"],
                "ep_len_s": float(L.mean() * dt),
                "ep_ret": float(R.mean()),
                "fall_rate": float(F.mean()),
                "mean_speed": float(S.mean()),
                "walked_10s_share": float(((L * dt >= 9.99) & (S >= 0.3)).mean()),
                "best_walk_s": best_walk,
                "score": float((L * dt * np.clip(S / 0.4, 0, 1)).mean()),
                "std": float(net.std().detach().mean()),
                "std_max": float(net.std().detach().max()),
                "lr": lr,
                "speed_ask": stage["speed"],
                "kl": kl_mean,
                "steps_per_s": (it - start_it + 1) * T * n / (time.time() - t_start),
                "env_share": env_time / (time.time() - t_start),
                "worst_tau_over_cap": float(chk[0]),
                "hinge_steps_over_cap": int(chk[1]),
                "hinge_steps_checked": int(chk[2]),
                "over_cap_unboxed": int(chk[4]),
                "gpu_mem_mb": torch.cuda.memory_allocated() / 1e6,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            # Curriculum: once standing episodes run their 10 s, ask for the walk.
            # Then raise the asked speed 0.05 m/s at a time while the episodes keep up with it.
            if stage["name"] == "stand" and L.mean() * dt > 8.0 and it > 50:
                stage = {"name": "walk", "speed": 0.2, "style": 0.3, "pull": 1.0}
                envs.speed(stage["speed"])
                done_lens.clear(), done_rets.clear(), done_speeds.clear(), done_falls.clear()
            elif (
                stage["name"] == "walk"
                and stage["speed"] < 0.4 - 1e-6
                and len(L) >= 500
                and L.mean() * dt > 8.0
                and S.mean() > 0.8 * stage["speed"]
            ):
                stage = dict(stage, speed=round(stage["speed"] + 0.05, 3))
                envs.speed(stage["speed"])
                done_lens.clear(), done_rets.clear(), done_speeds.clear(), done_falls.clear()
            ck = {"net": net.state_dict(), "stage": stage, "it": it, "info": envs.info}
            torch.save(ck, os.path.join(a.out, "last.pt"))
            # The best policy so far: recent episodes' seconds survived, weighted by speed up to 0.4 m/s.
            score = float((L * dt * np.clip(S / 0.4, 0, 1)).mean())
            if stage["name"] == "walk" and score > best_score:
                best_score = score
                ck["score"] = score
                torch.save(ck, os.path.join(a.out, "best.pt"))
    envs.close()


if __name__ == "__main__":
    main()
