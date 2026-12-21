"""PPO with Constraints as Terminations (CaT; Chane-Sane et al. 2024, arXiv 2403.18765) on the GPU env.

Learned-walk's network, mirror loss and checkpoint loader (`tools/learn/train.py`, imported, not copied) and
their reward with every weight in the stage (`DEFAULTS`) with the paper's change to PPO: each control step's constraint measures (`gpu_env.CONS`, ≤ 0
satisfied) give a termination probability

    δ = max_i p_i^max · clip(c_i⁺ / c_i^max, 0, 1),   c_i⁺ = max(0, c_i),

c_i^max the running (EMA) 99th percentile of c_i⁺ over the batch's violating steps (the paper's batch maximum
let rare spawn and push transients set the scale, so ordinary violations were nearly free). The reward, made non-negative (+ `--shift`, then ≥ 0), is
scaled by 1 − δ, and δ is a soft done in the advantage (GAE): it cuts the return without resetting the env.
Hard constraints (`--hard`, none by default) have p^max = 1; soft ones ramp from 0.05 to 0.25 over
`--ramp-iters` (the paper's schedule). A warm start already breaks some constraints often (the 31-body walk
brushes the floor in 9–15 % of steps), and a hard one there cuts every return short; so all are soft unless
asked. `--head-from q` ramps the head's limits themselves: each starts at the q quantile of where the policy holds its
head in the first rollout and tightens to the cited limit over `--ramp-iters`, so δ stays small while a
head-swinging walk learns to hold it still. `--critic-iters` trains only the critic at first, since a resumed critic has not seen the shifted,
scaled reward; the observation normaliser is frozen then too (the first, spawn-heavy rollouts would move the
frozen policy's inputs). Falls and time-outs end episodes as in learned-walk's trainer.

    python cat_train.py --out <dir> --resume <ckpt> --stage '<json>' --env-args "..." [--hours h]

With the stage's `imitate` weight (and `--imitate <walk-ref.json>` in `--env-args`) the reward adds that weight
times DeepMimic's imitation reward (`imitate.py`: 0.65 pose + 0.1 rate + 0.15 paw + 0.1 pelvis height kernels);
without `--resume` such a stage trains from scratch on itself (no stand stage first), as DeepMimic does.

The walk prior's arm (`--prior <clips.npz>`, `prior.py`): the reward is 0.35 · task + 0.65 · style + 1.5, task
the mean of the speed match (`track`) and the heading to the goal ((1 + cos) / 2), style the AMP
discriminator's. Without `--resume` it starts from scratch on learned-walk's stand stage (their reward at speed
0) until episodes last 0.8 of their length (their 8 s of 10), saves `stand.pt` and the stand's windows (`stand_style` in the log scores them with
the discriminator of the time), then trains the `--stage` given. `--cut-clock` holds the gait clock's two
inputs' weights at 0 (actor and critic), so the policy cannot read the clock on either engine. `--limits P R`
adds two soft constraints: the power (W) and action rate (the env's terms) over P and R. `--max-steps` ends the
run; `--min-style S` stops it at `--style-check` steps when the mean style reward is not S above the stand's,
and `--min-speed` at `--speed-check` steps when the walk's speed is under that share of the asked one.

Writes `train.jsonl` (learned-walk's record plus `cat`: per constraint the share of steps violating it, its
c^max and p^max, and the mean δ), `last.pt` and `best.pt` in learned-walk's checkpoint format (their eval
and play scripts read them).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpu_env  # noqa: E402
import imitate  # noqa: E402
import prior  # noqa: E402
from run_learn import learn_dir  # noqa: E402

sys.path.insert(1, learn_dir())
from train import ActorCritic, entropy_coef, load_net, mirror_maps, sample_action  # noqa: E402

# Every reward weight is the stage's; a weight the stage leaves out is learned-walk's (`train.reward`, where
# upright, height, alive, vz, yaw_rate and power are fixed), so their stages score the same here. Penalties are
# given as positive weights.
DEFAULTS = {"track": 1.0, "pull": 0.0, "upright": 0.5, "height": 0.5, "alive": 0.5, "vz": 1.0, "yaw_rate": 0.2,
            "power": 0.02, "rate": 0.05, "slip": 1.0, "air": 3.0, "heading": 0.5, "periodic": 0.0, "reach": 0.0,
            "cap": 0.0, "touch": 0.0, "imitate": 0.0, **{k: 0.0 for k in gpu_env.TRACK}}


def reward(terms, names, stage):
    t = {n: terms[:, i] for i, n in enumerate(names)}
    w = {k: stage.get(k, v) for k, v in DEFAULTS.items()}
    v_ask = t["speed_ask"]
    width = torch.clamp(stage.get("track_rel", 0.0) * v_ask, min=0.25)
    track = torch.exp(-((t["vx"] - v_ask) / width) ** 2)
    pull = torch.minimum(t["vx"].clamp(min=-0.2), v_ask) / v_ask.clamp(min=0.1)
    upright = torch.clamp((t["up"] - 0.6) / 0.4, 0, 1)
    height = torch.exp(-((t["height"] - 0.95) / 0.12) ** 2)
    return (
        w["track"] * track
        + w["pull"] * pull
        + w["upright"] * upright
        + w["height"] * height
        + w["alive"]
        - w["vz"] * t["vz"].abs()
        - w["yaw_rate"] * t["yaw_rate"].abs()
        - w["power"] * t["power"]
        - w["rate"] * t["act_rate"]
        - w["slip"] * t["slip"]
        + w["air"] * t["air"]
        + w["heading"] * (t["heading"] - 1.0)
        - w["periodic"] * (t["stance_speed"] + t["swing_load"])
        + clip_reward(t, stage, w)
        + w["reach"] * t["reached"]
        - w["cap"] * t["over_cap"]
        - w["touch"] * t["body_touch"]
        + sum(w[k] * t[k] for k in gpu_env.TRACK if w[k])
    )


def clip_reward(t, stage, w):
    """The clip's reward: the gait table's footfalls (`style` × contact_ok) plus the imitation (`imitate` ×
    DeepMimic's mix). With the stage's `gate` ({"rel", "min", "norm"}) it is conditioned on the command:
    multiplied by the speed match exp(-((vx - v) / σ)²), σ = max(rel · v, min), and divided by the reference's
    own share of it at that command (`norm`: [[v, share], ...], interpolated; at speed 0 the stand clip held,
    zero action from the spawn). So the reference walk at any asked speed
    and the stand at 0 score the same, and a cat standing (or creeping) when asked to walk keeps almost none
    of it. `reward_check.py` measures the reference's shares."""
    imit = sum(imitate.MIX[k[len("imit_"):]] * t[k] for k in gpu_env.IMIT)
    r = stage["style"] * t["contact_ok"] + w["imitate"] * imit
    g = stage.get("gate")
    if not g:
        return r
    v = t["speed_ask"]
    sigma = torch.clamp(g["rel"] * v, min=g["min"])
    k = torch.exp(-((t["vx"] - v) / sigma) ** 2)
    return r * k / gate_norm(v, g.get("norm", []))


def gate_norm(v, table):
    """The reference's share of the gated clip reward at asked speeds v, from `table` ([[v, share], ...] by v):
    a point at v = 0 is the stand's (else 1); the walk's (v > 0) are linear between the others and held past
    their ends (1 with none)."""
    stand = table[0][1] if table and table[0][0] == 0 else 1.0
    walk = [p for p in table if p[0] > 0]
    if not walk:
        return torch.where(v > 0, torch.ones_like(v), torch.full_like(v, stand))
    xs = torch.tensor([p[0] for p in walk], device=v.device)
    ys = torch.tensor([p[1] for p in walk], device=v.device)
    vc = v.clamp(min=float(xs[0]), max=float(xs[-1])).contiguous()
    hi = torch.searchsorted(xs, vc, right=True).clamp(max=len(xs) - 1)
    lo = (hi - 1).clamp(min=0)
    a = ((vc - xs[lo]) / (xs[hi] - xs[lo]).clamp(min=1e-9)).clamp(0, 1)
    return torch.where(v > 0, ys[lo] + (ys[hi] - ys[lo]) * a, torch.full_like(v, stand))


def prior_reward(terms, names, style):
    """The prior arm's reward: 0.35 · task + 0.65 · style + alive 1.5 (the design's mix, fixed)."""
    t = {n: terms[:, i] for i, n in enumerate(names)}
    track = torch.exp(-((t["vx"] - t["speed_ask"]) / 0.25) ** 2)
    task = 0.5 * (track + 0.5 * (1.0 + t["heading"]))
    return 0.35 * task + 0.65 * style + 1.5


STAND = {"name": "stand", "speed": 0.0, "style": 0.0}
REF_Q = 0.99  # c^max's batch quantile among the violating steps
EMA = 0.95  # c^max's decay per iteration [E: the paper gives no value in its main text]
EXAM_RESULT_FIELDS = ("items", "gait_error", "falls", "speed", "duty", "touchdown_phase", "heading_deg", "sideways_m")


def exam_result_key(rec):
    """Comparable summary of an exam.jsonl record's outcome (ignoring metadata like it/std/ep_ret)."""
    if not isinstance(rec, dict) or "items" not in rec:
        return None
    return {k: rec.get(k) for k in EXAM_RESULT_FIELDS}


def consecutive_identical_exams(exam_jsonl, min_it=0):
    """Return a stop reason if the last two exam records (>= min_it) have identical exam results."""
    if not exam_jsonl or not os.path.exists(exam_jsonl):
        return None
    recs = []
    try:
        with open(exam_jsonl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "items" in r and r.get("it", -1) >= min_it:
                    recs.append(r)
    except OSError:
        return None
    if len(recs) >= 2 and exam_result_key(recs[-1]) == exam_result_key(recs[-2]):
        return f"health: two consecutive identical exam results (it {recs[-2].get('it')} and {recs[-1].get('it')})"
    return None


def run_score(L, S, R, dt, kind="speed"):
    """best.pt's score over the last episodes: `speed` (default) seconds lasted times the speed's share of
    0.4 m/s; `ret` the mean episode return, the trained objective (for command-conditioned runs with stops,
    where the speed score falls as stopping is learned)."""
    if kind == "ret":
        return float(np.mean(R))
    return float((L * dt * np.clip(S / 0.4, 0, 1)).mean())


def check_health(mean_std, start_std, now, last_best_t, exam_jsonl=None, *,
                 max_std_mult=2.0, stale_best_h=1.0, min_exam_it=0):
    """Return a stop reason when the run is unhealthy, else None."""
    if start_std > 0 and mean_std > max_std_mult * start_std:
        return f"health: mean std {mean_std:.4f} > {max_std_mult:g}x start {start_std:.4f}"
    if stale_best_h > 0 and (now - last_best_t) >= stale_best_h * 3600.0:
        return f"health: best.pt unchanged for {(now - last_best_t) / 3600:.2f} h (limit {stale_best_h:g} h)"
    if exam_jsonl:
        return consecutive_identical_exams(exam_jsonl, min_it=min_exam_it)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", default="", help="checkpoint to start from (none: from scratch, the stand first)")
    ap.add_argument("--stage", default="", help="JSON stage (the reward weights); else the checkpoint's")
    ap.add_argument("--episode", type=float, default=30.0, help="episode length, s")
    ap.add_argument("--env-args", default="")
    ap.add_argument("--norm-count", type=float, default=1e6)
    ap.add_argument("--shift", type=float, default=0.0, help="added to the reward before it is clipped at 0")
    ap.add_argument("--p-soft", type=float, nargs=2, default=(0.05, 0.25), help="soft p^max ramp: start end")
    ap.add_argument("--ramp-iters", type=int, default=1500)
    ap.add_argument("--skip", default="", help="comma-separated constraint name prefixes left out (p^max = 0), "
                    "e.g. to continue a run made before they existed")
    ap.add_argument("--hard", default="", help="comma-separated constraints with p^max = 1 (default: none)")
    ap.add_argument("--noise-ramp", type=float, nargs=2, default=None, metavar=("FROM", "TO"),
                    help="start noise per hinge, mrad, ramped over --ramp-iters (the exam starts at 100)")
    ap.add_argument("--head-from", type=float, default=None, metavar="Q",
                    help="start each head limit at this quantile of the first rollout's head measures (when "
                         "looser than the cited limit) and tighten it to the cited one over --ramp-iters")
    ap.add_argument("--head-p", type=float, default=1.0,
                    help="the head and neck constraints' p^max as a share of the soft one (six of them bind at once)")
    ap.add_argument("--prior", default="", help="the walk prior's clip windows (.npz): the prior arm")
    ap.add_argument("--cut-clock", action="store_true", help="the gait clock's inputs weigh nothing")
    ap.add_argument("--limits", type=float, nargs=2, default=None, metavar=("POWER", "RATE"))
    ap.add_argument("--max-steps", type=float, default=float("inf"))
    ap.add_argument("--min-style", type=float, default=None)
    ap.add_argument("--style-check", type=float, default=0.5e9)
    ap.add_argument("--min-speed", type=float, default=None)
    ap.add_argument("--speed-check", type=float, default=1.0e9)
    ap.add_argument("--critic-iters", type=int, default=0,
                    help="first iterations train the critic only (a resumed critic meets a new reward)")
    ap.add_argument("--stale-best-h", type=float, default=1.0,
                    help="health stop: hours without best.pt improving (<= 0 disables)")
    ap.add_argument("--score", choices=("speed", "ret"), default="speed",
                    help="best.pt's score (and the frozen-best health stop's): speed (seconds lasted x speed "
                         "share of 0.4 m/s) or ret (mean episode return)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    envs = gpu_env.Envs(a.envs, seed=a.seed,
                        extra=("--episode", str(round(a.episode * 60)), *a.env_args.split()))
    info = envs.info
    names, cons = info["terms"], list(info["constraints"])
    if a.limits:
        cons += ["power", "act_rate"]
    hard_names = {h for h in a.hard.split(",") if h}
    assert hard_names <= set(cons), hard_names - set(cons)
    hard = torch.tensor([c in hard_names for c in cons], device=dev)
    skip = torch.tensor([any(c.startswith(x) for x in a.skip.split(",") if x) for c in cons], device=dev)
    mo, ma = mirror_maps(info, dev)
    nh = len(info["hinges"])
    speed_at = 10 + 2 * nh + 4 + 2 + nh
    dt = info["dt"]
    net = ActorCritic(envs.no, envs.na).to(dev)
    clock = [10 + 2 * nh + 4, 10 + 2 * nh + 5]

    def cut_clock():
        if a.cut_clock:
            with torch.no_grad():
                net.actor[0].weight[:, clock] = 0.0
                net.critic[0].weight[:, clock] = 0.0

    ck = torch.load(a.resume, map_location=dev, weights_only=False) if a.resume else {}
    if ck:
        load_net(net, ck["net"])
        net.norm.count.clamp_(max=a.norm_count)
    net.clamp_log_std()
    start_std = float(net.std().mean().item())
    cut_clock()
    stage = json.loads(a.stage) if a.stage else ck["stage"]
    walk_stage = stage
    if not ck and not stage.get("imitate"):  # imitation starts on its stage, from the reference (RSI)
        stage = dict(STAND)
    start_it = ck.get("it", 0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    lr = 1e-4
    amp = prior.Amp(envs, a.prior, seed=a.seed) if a.prior else None
    if amp is not None and "amp" in ck:
        amp.load_state_dict(ck["amp"])
    stand_w = ck.get("stand_windows")
    stand_w = stand_w.to(dev) if stand_w is not None else None
    env_steps = ck.get("env_steps", 0)
    speeds = envs.speeds
    if stage["name"] == "stand":
        envs.speeds = None
    envs.speed(stage["speed"])
    obs = envs.reset_t() if hasattr(envs, "reset_t") else torch.tensor(envs.reset(), device=dev)
    n, T, K = a.envs, a.horizon, len(cons)
    gamma, lam = stage.get("gamma", 0.99), 0.95
    c_max = None
    head_cols = [i for i, c in enumerate(cons) if c.startswith(("head_", "neck_"))]
    head_end = envs.head_lim.clone()
    head_start = None
    ep_len = torch.zeros(n, device=dev)
    ep_ret = torch.zeros(n, device=dev)
    ep_dist = torch.zeros(n, device=dev)
    done_lens, done_rets, done_speeds, done_falls = [], [], [], []
    best_score = 0.0 if a.score == "speed" else -float("inf")
    log = open(os.path.join(a.out, "train.jsonl"), "a")
    t_start, env_time = time.time(), 0.0
    last_best_t = t_start
    exam_jsonl = os.path.join(a.out, "exam.jsonl")
    viol, delta_sum, clipped, steps = torch.zeros(K, device=dev), 0.0, 0.0, 0
    style_sum, ratio_sum, amp_stats, stop = 0.0, 0.0, {}, None
    track_cols = [names.index(k) for k in gpu_env.TRACK + gpu_env.IMIT if k in names]
    track_sum = torch.zeros(len(track_cols), device=dev)
    back_sum = torch.zeros(2, device=dev)
    for it in range(start_it, 10**9):
        if time.time() - t_start > a.hours * 3600 or env_steps >= a.max_steps or stop:
            break
        k = it - start_it
        p_soft = a.p_soft[0] + (a.p_soft[1] - a.p_soft[0]) * min(1.0, k / max(1, a.ramp_iters))
        if a.noise_ramp:
            n0, n1 = a.noise_ramp
            envs.noise = (n0 + (n1 - n0) * min(1.0, k / max(1, a.ramp_iters))) / 1000.0
        p_max = torch.where(hard, torch.ones(K, device=dev), torch.full((K,), p_soft, device=dev))
        p_max = torch.where(skip, torch.zeros_like(p_max), p_max)
        p_max[head_cols] *= a.head_p
        B_obs = torch.zeros(T, n, envs.no, device=dev)
        B_act = torch.zeros(T, n, envs.na, device=dev)
        B_logp, B_val, B_rew, B_done = (torch.zeros(T, n, device=dev) for _ in range(4))
        B_mu = torch.zeros(T, n, envs.na, device=dev)
        B_con = torch.zeros(T, n, K, device=dev)
        B_r, B_to = torch.zeros(T, n, device=dev), torch.zeros(T, n, device=dev)
        B_w = torch.zeros(T, n, amp.dim, device=dev) if amp is not None else None
        with torch.no_grad():
            for s in range(T):
                d = net.dist(obs)
                act, act_env = sample_action(d)
                B_obs[s], B_act[s], B_logp[s], B_mu[s] = obs, act, d.log_prob(act).sum(-1), d.mean
                B_val[s] = net.value(obs)
                t0 = time.time()
                o2, terms, flags = envs.step_t(act_env)
                env_time += time.time() - t0
                con = envs.cons
                if a.limits:
                    lim = torch.stack([terms[:, names.index("power")] - a.limits[0],
                                       terms[:, names.index("act_rate")] - a.limits[1]], 1)
                    con = torch.cat([con, lim], 1)
                B_con[s] = con
                if amp is not None:
                    B_w[s] = amp.step((flags[:, 0] + flags[:, 1]) > 0)
                if amp is not None and stage["name"] != "stand":
                    sty = amp.style(B_w[s])
                    style_sum += float(sty.mean()) / T
                    v = terms[:, names.index("speed_ask")]
                    ratio_sum += float((terms[:, names.index("vx")] / v.clamp(min=0.05)).mean()) / T
                    r = prior_reward(terms, names, sty) * dt * 10.0
                else:
                    r = reward(terms, names, stage) * dt * 10.0
                B_r[s] = r
                if track_cols:
                    track_sum += terms[:, track_cols].mean(0) / T
                    back_sum += torch.stack([x.median() for x in envs.back_mm]) / T
                B_to[s] = flags[:, 1]
                B_done[s] = (flags[:, 0] + flags[:, 1]).clamp(max=1)
                ep_len += 1
                ep_ret += r
                ep_dist += terms[:, names.index("vx")] * dt
                ended = (flags[:, 0] + flags[:, 1]) > 0
                if bool(ended.any()):
                    e = ended.nonzero().squeeze(-1)
                    done_lens += ep_len[e].tolist()
                    done_rets += ep_ret[e].tolist()
                    done_speeds += (ep_dist[e] / (ep_len[e] * dt)).tolist()
                    done_falls += flags[e, 0].tolist()
                    ep_len[e] = ep_ret[e] = ep_dist[e] = 0
                obs = o2
            last_val = net.value(obs)
            if a.head_from is not None:
                if head_start is None:  # the measures themselves: the constraint plus the limit it was read at
                    m = (B_con[..., head_cols] + envs.head_lim).reshape(-1, len(head_cols))
                    head_start = torch.maximum(torch.quantile(m[torch.randperm(m.shape[0], device=dev)[:100000]],
                                                              a.head_from, dim=0), head_end)
                envs.head_lim = head_start + (head_end - head_start) * min(1.0, (k + 1) / max(1, a.ramp_iters))
            # CaT: the constraints' termination probability per step, from c^max over this batch.
            c_pos = B_con.clamp(min=0)
            # The scale: each constraint's 99th percentile among its violating steps (the paper takes the
            # batch maximum, which a few spawn or push transients set, so ordinary violations got a tiny δ).
            flat = c_pos.reshape(-1, K)
            batch_ref = torch.zeros(K, device=dev) if c_max is None else c_max.clone()
            for j in range(K):
                v = flat[:, j][flat[:, j] > 0]
                if v.numel() > 0:
                    batch_ref[j] = torch.quantile(v[torch.randperm(v.numel(), device=dev)[:100000]], REF_Q)
            c_max = batch_ref.clone() if c_max is None else EMA * c_max + (1 - EMA) * batch_ref
            delta = (p_max * (c_pos / c_max.clamp(min=1e-6)).clamp(0, 1)).max(-1).values
            r_pos = (B_r + a.shift).clamp(min=0)
            clipped += float(((B_r + a.shift) < 0).float().mean())
            B_rew = r_pos * (1 - delta) + gamma * B_val * B_to
            B_done = torch.maximum(B_done, delta)
            viol += (B_con > 0).float().mean((0, 1))
            delta_sum += float(delta.mean())
            steps += 1
        env_steps += T * n
        if amp is not None and stage["name"] != "stand":
            amp_stats = amp.update(B_w)
        adv = torch.zeros_like(B_rew)
        gae = torch.zeros(n, device=dev)
        for s in reversed(range(T)):
            nv = last_val if s == T - 1 else B_val[s + 1]
            nd = 1.0 - B_done[s]
            dl = B_rew[s] + gamma * nv * nd - B_val[s]
            gae = dl + gamma * lam * nd * gae
            adv[s] = gae
        ret = adv + B_val
        fo, fa, fl, fv, fr, fad = (B_obs.reshape(T * n, -1), B_act.reshape(T * n, -1), B_logp.reshape(-1),
                                   B_val.reshape(-1), ret.reshape(-1), adv.reshape(-1))
        fmu = B_mu.reshape(T * n, -1)
        fad = (fad - fad.mean()) / (fad.std() + 1e-8)
        mb = T * n // 4
        kl_mean = 0.0
        old_std = net.std().detach().clone()
        for _ in range(5):
            perm = torch.randperm(T * n, device=dev)
            for j in range(4):
                idx = perm[j * mb:(j + 1) * mb]
                d = net.dist(fo[idx])
                ratio = torch.exp(d.log_prob(fa[idx]).sum(-1) - fl[idx])
                pg = -torch.min(ratio * fad[idx], ratio.clamp(0.8, 1.2) * fad[idx]).mean()
                v = net.value(fo[idx])
                v_clip = fv[idx] + (v - fv[idx]).clamp(-0.2, 0.2)
                vl = torch.max((v - fr[idx]) ** 2, (v_clip - fr[idx]) ** 2).mean()
                ent_c = entropy_coef(float(net.std().mean().item()), start_std)
                loss = pg + vl - ent_c * d.entropy().sum(-1).mean()
                if k < a.critic_iters:
                    loss = vl
                elif stage.get("mirror", 0.0) > 0:
                    mu_m = net.dist(fo[idx][:, mo[0]] * mo[1]).mean[:, ma[0]] * ma[1]
                    sym = (fo[idx][:, speed_at] < 2.0).float()
                    err = ((mu_m - d.mean) ** 2).sum(-1)
                    loss = loss + stage["mirror"] * (err * sym).sum() / sym.sum().clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                net.clamp_log_std()
                cut_clock()
                with torch.no_grad():
                    sd = net.std()
                    kl = (torch.log(sd / old_std) + (old_std**2 + (fmu[idx] - d.mean) ** 2) / (2 * sd**2)
                          - 0.5).sum(-1).mean().item()
                    kl_mean += kl / 20
                    lr = max(1e-5, lr / 1.5) if kl > 0.02 else min(1e-3, lr * 1.5) if 0 < kl < 0.005 else lr
                    for g in opt.param_groups:
                        g["lr"] = lr
        if k >= a.critic_iters:  # the inputs stay put while the critic catches up
            with torch.no_grad():
                net.norm.update(fo)
        if it % 10 == 0 and done_lens:
            L, S = np.array(done_lens[-2000:]), np.array(done_speeds[-2000:])
            F, R = np.array(done_falls[-2000:]), np.array(done_rets[-2000:])
            score = run_score(L, S, R, dt, a.score)
            if stage["name"] == "stand" and amp is not None and L.mean() > 0.8 * envs.episode and it - start_it > 50:
                # The stand is done: keep it and its windows (the style check's floor), then the walk.
                torch.save({"net": net.state_dict(), "stage": stage, "it": it, "info": info},
                           os.path.join(a.out, "stand.pt"))
                w = B_w.reshape(-1, amp.dim)
                stand_w = w[torch.randperm(w.shape[0], device=dev)[:20000]].clone()
                stage = walk_stage
                envs.speeds = speeds
                envs.speed(stage["speed"])
                obs = torch.as_tensor(envs.reset(), device=dev)
                amp.reset(torch.ones(n, dtype=torch.bool, device=dev))
                done_lens, done_rets, done_speeds, done_falls = [], [], [], []
            chk = envs.check()
            std_t = net.std().detach()
            std_mean, std_max = float(std_t.mean()), float(std_t.max())
            rec = {
                "it": it, "time_h": (time.time() - t_start) / 3600, "stage": stage["name"],
                "ep_len_s": float(L.mean() * dt), "ep_ret": float(R.mean()), "fall_rate": float(F.mean()),
                "mean_speed": float(S.mean()), "score": score, "std": std_mean, "std_max": std_max,
                "lr": lr, "speed_ask": stage["speed"], "kl": kl_mean,
                "steps_per_s": (it - start_it + 1) * T * n / (time.time() - t_start),
                "env_share": env_time / (time.time() - t_start), "worst_tau_over_cap": float(chk[0]),
                "body_touch_steps": int(chk[9]),
                "track": {**{k: round(float(x) / 10, 4) for k, x in zip(gpu_env.TRACK + gpu_env.IMIT, track_sum)},
                          "back_dip_mm": round(float(back_sum[0]) / 10, 2),
                          "back_rise_mm": round(float(back_sum[1]) / 10, 2)} if track_cols else None,
                "env_steps": env_steps,
                "amp": None if amp is None or stage["name"] == "stand" else {
                    **amp_stats, "style": round(style_sum / 10, 4), "speed_ratio": round(ratio_sum / 10, 3),
                    "stand_style": None if stand_w is None else round(float(amp.style(stand_w).mean()), 4)},
                "cat": {
                    "p_soft": p_soft, "head_lim": [round(float(x), 3) for x in envs.head_lim],
                    "delta": delta_sum / steps, "reward_clipped": clipped / steps,
                    "violation": {c: round(float(x), 4) for c, x in zip(cons, viol / steps)},
                    "c_max": {c: round(float(x), 4) for c, x in zip(cons, c_max)},
                },
            }
            viol.zero_()
            delta_sum, clipped, steps = 0.0, 0.0, 0
            ck = {"net": net.state_dict(), "stage": stage, "it": it, "info": info, "env_steps": env_steps}
            if amp is not None:
                ck["amp"] = amp.state_dict()
                ck["stand_windows"] = stand_w
            torch.save(ck, os.path.join(a.out, "last.pt"))
            if score > best_score:
                best_score = score
                last_best_t = time.time()
                ck["score"] = score
                torch.save(ck, os.path.join(a.out, "best.pt"))
            if rec["amp"] is not None:
                m = rec["amp"]  # each check once, when its step count is reached
                if a.min_style is not None and env_steps >= a.style_check and m["stand_style"] is not None:
                    rec["style_check"] = m["style"] - m["stand_style"]
                    if m["style"] < m["stand_style"] + a.min_style:
                        stop = f"style {m['style']} under the stand's {m['stand_style']} + {a.min_style}"
                    a.style_check = float("inf")
                if a.min_speed is not None and env_steps >= a.speed_check:
                    rec["speed_check"] = m["speed_ratio"]
                    if m["speed_ratio"] < a.min_speed:
                        stop = f"speed {m['speed_ratio']} of the asked, under {a.min_speed}"
                    a.speed_check = float("inf")
            if stop is None:
                stop = check_health(std_mean, start_std, time.time(), last_best_t, exam_jsonl,
                                    stale_best_h=a.stale_best_h, min_exam_it=start_it)
            if stop:
                rec["stopped"] = stop
                with open(os.path.join(a.out, "stopped.txt"), "w") as sf:
                    sf.write(stop + "\n")
            style_sum = ratio_sum = 0.0
            track_sum.zero_()
            back_sum.zero_()
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        elif it % 10 == 0:
            std_mean = float(net.std().detach().mean())
            stop = check_health(std_mean, start_std, time.time(), last_best_t, exam_jsonl,
                                stale_best_h=a.stale_best_h, min_exam_it=start_it)
            if stop:
                rec = {"it": it, "time_h": (time.time() - t_start) / 3600, "std": std_mean,
                       "std_max": float(net.std().detach().max()), "stopped": stop}
                with open(os.path.join(a.out, "stopped.txt"), "w") as sf:
                    sf.write(stop + "\n")
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
    envs.close()


if __name__ == "__main__":
    main()
