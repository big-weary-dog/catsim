"""Statue-vs-walker check: what the trainer's own reward (`one_train.reward`, the stage's weights) pays per step
for walking against standing, term by term, at a few asked speeds. No training.

Scenarios (each `--envs` cats, the training env's args with pushes, terrain, slopes and DR removed, flat, straight
on unless `--goals` stays in; the first `--settle` s are not scored, then `--seconds` are):

- `ref`: the reference walk played kinematically: each control step the cat is put on the reference at its clock
  phase (the asked speed's clock, as reference state initialisation does) and driven toward the reference's
  angles at full stiffness for the step; scored after it, as the trainer scores;
- `zero`: the stand pose held (zero action): a statue;
- `pol@k`: the policy (`--policy`, its mean action) told an asked speed of k × the scored ask: `pol@1` is the
  walker, `pol@0` the policy's own learned stand scored as if asked to walk.

The ask the world is scored at is `v`; v = 0 scores against the stand clip. Prints one markdown table: per scenario
and ask, each weighted term's mean per step (the trainer's code with every other weight 0, so they sum to the
total), the total, the mean forward speed and the falls, and the clip reward's share of its most (`cat_train.clip_reward`
ungated by `gate.norm`; the `ref` rows' shares are what `gate.norm` tabulates).

    LEARN_DIR=<tools/learn> python reward_check.py --policy <ckpt> --stage '<json>' --env-args "..." [--asks 0 0.2 0.4]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import one_env  # noqa: E402
import gpu_env  # noqa: E402
import imitate  # noqa: E402
import one_train  # noqa: E402
from run_learn import learn_dir  # noqa: E402

sys.path.insert(1, learn_dir())
import train  # noqa: E402

DROP = {"--push": 3, "--terrain": 1, "--slope": 2, "--rough-mm": 2, "--dr": 0, "--dr-mass": 1, "--dr-motor": 1,
        "--dr-stiff": 1, "--dr-latency": 1, "--speeds": 2, "--speed-hold": 2, "--stop-p": 1, "--rsi": 1}


def strip(args, goals):
    out, i = [], 0
    drop = dict(DROP, **({} if goals else {"--goals": 2, "--goal-arc": 1}))
    while i < len(args):
        if args[i] in drop:
            i += 1 + drop[args[i]]
        else:
            out.append(args[i])
            i += 1
    return out


def components(terms, names, stage):
    """Each weighted term of the trainer's reward alone (every other weight 0); they sum to the reward."""
    keys = [k for k, v in stage.items() if isinstance(v, (int, float)) and k in one_train.cat_train.DEFAULTS
            and v] + ["style"]
    base = {k: 0.0 for k in one_train.cat_train.DEFAULTS}
    out = {}
    for k in dict.fromkeys(keys):
        st = {**base, "style": 0.0, k: stage[k]}
        for extra in ("track_rel", "gate"):
            if extra in stage:
                st[extra] = stage[extra]
        out[k] = one_train.reward(terms, names, st)
    # The clip reward's share of its most (`style` + `imitate`): what `gate.norm` tabulates for the reference.
    w = {k: stage.get(k, v) for k, v in one_train.cat_train.DEFAULTS.items()}
    t = {n: terms[:, i] for i, n in enumerate(names)}
    g = stage.get("gate")
    raw = {**stage, "gate": {**g, "norm": []}} if g else stage
    out["share"] = one_train.cat_train.clip_reward(t, raw, w) / (stage["style"] + w["imitate"])
    return out


def run(a, stage, net, dev, mode, v, k):
    extra = ["--episode", str(10 ** 6), "--noise", "30", *strip(a.env_args.split(), a.goals)]
    envs = one_env.OneEnvs(a.envs, seed=a.seed, extra=extra)
    names = envs.info["terms"]
    nh = len(envs.info["hinges"])
    speed_at = 10 + 2 * nh + 4 + 2 + nh
    envs.speed(v)
    obs = torch.as_tensor(envs.reset(), device=dev, dtype=torch.float32)
    envs.speed_now(v)
    dt = envs.dt_ctrl
    n_settle, n_score = round(a.settle / dt), round(a.seconds / dt)
    alive = torch.ones(a.envs, dtype=torch.bool, device=dev)
    sums, total, speed, steps = {}, 0.0, 0.0, 0
    H = envs.H
    for s in range(n_settle + n_score):
        if mode == "ref":
            c = envs.cat
            f, _, _ = gpu_env.gait(envs.v_ask)
            q0 = c.qpos.clone()
            qr, qdr, th, thd = imitate.rsi_state(envs.ref, envs.phase, f / envs.ref.f_ref, q0[:, [0, 2]])
            # Its target: the reference one control step on.
            nxt = envs.ref.at(envs.phase + f * dt)["hinges"]
            q, qd = c.qpos.clone(), c.qvel.clone()
            q[:, :7], qd[:, :6] = qr, qdr
            q[:, c.qadr], qd[:, c.vadr] = th.clamp(c.lo, c.hi), thd
            c.qpos[:], c.qvel[:] = q, qd
            act = torch.ones(a.envs, envs.na, device=dev)
            act[:, :H] = ((nxt - envs.stand) / envs.range).clamp(-1, 1)
            envs.active[:] = act
            envs.last[:] = act
        elif mode == "zero":
            act = torch.zeros(a.envs, envs.na, device=dev)
        else:
            o = obs.clone()
            o[:, speed_at] = k * v
            with torch.no_grad():
                act = net.dist(o).mean.clamp(-1, 1)
        o, t, flags = envs.step_t(act)
        obs = o
        alive &= ~(flags[:, 0] > 0)
        if s < n_settle:
            continue
        comp = components(t, names, stage)
        m = alive.float()
        for key, x in comp.items():
            sums[key] = sums.get(key, 0.0) + float((x * m).sum())
        total += float((one_train.reward(t, names, stage) * m).sum())
        speed += float((t[:, names.index("vx")] * m).sum())
        steps += float(m.sum())
    envs.close()
    steps = max(steps, 1.0)
    row = {key: x / steps for key, x in sums.items()}
    row.update(total=total / steps, speed=speed / steps, falls=int((~alive).sum()))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--env-args", required=True)
    ap.add_argument("--asks", type=float, nargs="+", default=[0.0, 0.2, 0.4])
    ap.add_argument("--ks", type=float, nargs="+", default=[1.0, 0.5, 0.0])
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--goals", action="store_true", help="keep the training's goals (else straight on, -Z)")
    ap.add_argument("--only", default="", help="one scenario kind: ref, zero or pol")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda")
    stage = json.loads(a.stage)
    ck = torch.load(a.policy, map_location=dev, weights_only=False)
    probe = one_env.OneEnvs(2, seed=1, extra=["--episode", "100", *strip(a.env_args.split(), a.goals)])
    net = train.ActorCritic(probe.no, probe.na).to(dev)
    probe.close()
    train.load_net(net, ck["net"])
    rows = []
    for v in a.asks:
        scen = [("ref", 1.0)] if v > 0 else []
        scen += [("zero", 0.0)] + [("pol", k) for k in a.ks if v > 0 or k == 1.0]
        for mode, k in [x for x in scen if not a.only or x[0] == a.only]:
            r = run(a, stage, net, dev, mode, v, k)
            r.update(scenario=mode if mode != "pol" else f"pol@{k:g}", ask=v)
            rows.append(r)
            print(json.dumps(r), file=sys.stderr, flush=True)
    keys = [k for k in rows[0] if k not in ("scenario", "ask", "total", "speed", "falls", "share")]
    head = ["ask", "scenario", "speed m/s", "falls", *keys, "total", "clip share"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([f"{r['ask']:g}", r["scenario"], f"{r['speed']:.3f}", str(r["falls"]),
                                         *[f"{r[k]:.2f}" for k in keys], f"**{r['total']:.2f}**", f"{r['share']:.3f}"]) + " |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt + "\n\n" + "\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
