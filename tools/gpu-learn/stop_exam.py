"""Start/stop exam: does the cat stand still when asked for speed 0, and start and stop without falling?

N cats (each its own start noise) run the checkpoint's mean action, heading straight (-Z, no goals): first a
stand at speed 0 for `--stop` s from the spawn, then `--cycles` times a walk at `--speed` for `--walk` s and a
stop for `--stop` s. Measures, per cat, the trunk's (the two trunk links' mean origin) horizontal drift:

- `stand_drift_cm`: over the first stand, its whole length;
- `stop_drift_cm`: over each stop after its first `--settle` s (the cat has stopped), the worst stop;
- `stop_dist_cm`: how far the trunk went from each stop command to the end of that stop (the halt's length);
- `walk_speed`: the mean speed over the walks' last half;

and falls (a fallen cat is out from then on). The pass (the walk-stop brief's kill rule): 0 falls, and every
cat's stand and settled stop drift under `--drift-cm`.

Runs on the Rust env (the game's ABA engine, `PHYSCAT_LEARN_ENV`) by default, `--gpu` on the GPU env.

`--battery` (GPU env only) runs the capability battery's start/stop row instead (`tools/battery`, `docs/battery.md`),
so the same exam can be read on both engines: each cat from the spawn does 10 × (a walk at `--speed` for a time
drawn 1–4 s each cycle, its own draws, then 3 s at 0). A cat passes when every cycle goes over 0.15 m/s over the
walk's second half and under 0.05 m/s over the stop's second half, and it never falls.

    LEARN_DIR=<tools/learn> python stop_exam.py <ckpt.pt> [--envs 10] [--cycles 10] [--out f.json]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_learn import learn_dir  # noqa: E402

sys.path.insert(1, learn_dir())
import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--walk", type=float, default=4.0, help="each walk, s")
    ap.add_argument("--stop", type=float, default=5.0, help="each stop (and the first stand), s")
    ap.add_argument("--settle", type=float, default=1.0, help="s after the stop command before drift counts")
    ap.add_argument("--drift-cm", type=float, default=5.0)
    ap.add_argument("--noise", type=int, default=30, help="start noise per hinge, mrad")
    ap.add_argument("--env-args", default="--body 31 --tau-ms 20 --friction 600 1200 --touch-mm 1.5")
    ap.add_argument("--gpu", action="store_true", help="the GPU env (MuJoCo Warp) in place of the Rust env")
    ap.add_argument("--battery", action="store_true", help="the battery's start/stop row (with --gpu)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    if a.battery:
        return battery(a, ck, dev)
    dt = 4 / 240.0
    n_stop, n_walk, n_settle = (int(round(x / dt)) for x in (a.stop, a.walk, a.settle))
    total = n_stop + a.cycles * (n_walk + n_stop)
    extra = ("--episode", str(total + 10), "--noise", str(a.noise), *a.env_args.split())
    if a.gpu:
        import gpu_env
        envs = gpu_env.Envs(a.envs, seed=a.seed, extra=extra)
    else:
        envs = train.Envs(a.envs, a.threads, a.seed, extra=extra)
    info = envs.info
    rear, front = info["trunk"]
    net = train.ActorCritic(envs.no, envs.na).to(dev)
    train.load_net(net, ck["net"])
    envs.speed(0.0)
    obs = torch.as_tensor(envs.reset(), device=dev, dtype=torch.float32)

    def trunk():
        p = envs.pose()
        return (p[:, rear, :3] + p[:, front, :3]) * 0.5

    def run(steps, v):
        """Steps at asked speed v; the trunk's floor point (x, z) at each step, (steps, n, 2)."""
        nonlocal obs
        envs.speed_now(v)
        xs = []
        for _ in range(steps):
            with torch.no_grad():
                act = net.dist(obs).mean.clamp(-1, 1)
            o, _, flags = envs.step(act.cpu().numpy())
            fell = (flags[:, 0] > 0) & alive
            t_fall[fell] = t[0] * dt
            alive[:] &= ~fell
            t[0] += 1
            xs.append(trunk()[:, [0, 2]])
            obs = torch.as_tensor(o, device=dev, dtype=torch.float32)
        return np.array(xs)

    n = a.envs
    alive = np.ones(n, bool)
    t_fall = np.full(n, np.nan)
    t = [0]
    start = trunk()[:, [0, 2]]
    x = run(n_stop, 0.0)
    stand_drift = np.where(alive, np.linalg.norm(x[-1] - start, axis=1), np.nan)
    stop_drift, stop_dist, walk_speed = [], [], []
    for _ in range(a.cycles):
        x = run(n_walk, a.speed)
        h = n_walk // 2
        walk_speed.append(np.linalg.norm(x[-1] - x[h], axis=1) / ((n_walk - 1 - h) * dt))
        at_stop = x[-1]
        x = run(n_stop, 0.0)
        ok = alive.copy()
        # The worst excursion from where it settled, not only the end point: a slow creep or a sway.
        settled = np.linalg.norm(x[n_settle:] - x[n_settle], axis=2).max(0)
        stop_drift.append(np.where(ok, settled, np.nan))
        stop_dist.append(np.where(ok, np.linalg.norm(x[-1] - at_stop, axis=1), np.nan))
    envs.close()
    sd, sp, ws = np.array(stop_drift) * 100, np.array(stop_dist) * 100, np.array(walk_speed)
    worst = np.nanmax(sd, axis=0) if np.isfinite(sd).any() else np.full(n, np.nan)
    falls = int((~alive).sum())
    stand_cm = stand_drift * 100
    out = {
        "checkpoint": a.checkpoint, "engine": "gpu" if a.gpu else "rust", "cats": n, "cycles": a.cycles,
        "speed": a.speed, "falls": falls, "fall_at_s": [round(float(x), 2) for x in t_fall[np.isfinite(t_fall)]],
        "stand_drift_cm": {"max": round(float(np.nanmax(stand_cm)), 2), "median": round(float(np.nanmedian(stand_cm)), 2)},
        "stop_drift_cm": {"max": round(float(np.nanmax(worst)), 2), "median": round(float(np.nanmedian(sd)), 2),
                          "p90": round(float(np.nanpercentile(sd, 90)), 2)},
        "stop_dist_cm": {"median": round(float(np.nanmedian(sp)), 1), "max": round(float(np.nanmax(sp)), 1)},
        "walk_speed": round(float(np.nanmean(ws)), 3),
    }
    out["pass"] = bool(falls == 0 and out["stand_drift_cm"]["max"] < a.drift_cm
                       and out["stop_drift_cm"]["max"] < a.drift_cm)
    s = json.dumps(out)
    print(s)
    if a.out:
        with open(a.out, "w") as f:
            f.write(s + "\n")


def battery(a, ck, dev):
    """The battery's start/stop row on the GPU env: per cat its own drawn walk times (the asked speed per world)."""
    import gpu_env
    assert a.gpu, "--battery runs on the GPU env"
    dt = 4 / 240.0
    n, cycles, stop = a.envs, 10, int(round(3.0 / dt))
    rng = np.random.default_rng(a.seed)
    walks = np.round(rng.uniform(1.0, 4.0, (n, cycles)) / dt).astype(int)
    # Each cat's schedule: per step its asked speed, and the cycle's walk and stop windows' ends.
    plan = [np.concatenate([np.r_[np.full(w, a.speed), np.zeros(stop)] for w in walks[i]]) for i in range(n)]
    total = max(len(p) for p in plan)
    asks = np.zeros((total, n), np.float32)
    for i, p in enumerate(plan):
        asks[:len(p), i] = p
    extra = ("--episode", str(total + 10), "--noise", str(a.noise), *a.env_args.split())
    envs = gpu_env.Envs(n, seed=a.seed, extra=extra)
    rear, front = envs.info["trunk"]
    net = train.ActorCritic(envs.no, envs.na).to(dev)
    train.load_net(net, ck["net"])
    envs.speed(0.0)
    obs = torch.as_tensor(envs.reset(), device=dev, dtype=torch.float32)
    alive = np.ones(n, bool)
    xs = np.zeros((total + 1, n, 2))
    p = envs.pose()
    xs[0] = ((p[:, rear, :3] + p[:, front, :3]) * 0.5)[:, [0, 2]]
    for s in range(total):
        envs.v_ask[:] = torch.as_tensor(asks[s], device=envs.v_ask.device)
        with torch.no_grad():
            act = net.dist(obs).mean.clamp(-1, 1)
        o, _, flags = envs.step(act.cpu().numpy())
        alive &= ~(flags[:, 0] > 0)
        p = envs.pose()
        xs[s + 1] = ((p[:, rear, :3] + p[:, front, :3]) * 0.5)[:, [0, 2]]
        obs = torch.as_tensor(o, device=dev, dtype=torch.float32)
    envs.close()
    ok = np.zeros(n, int)
    for i in range(n):
        t = 0
        for w in walks[i]:
            h, hs = w // 2, stop // 2
            going = np.linalg.norm(xs[t + w] - xs[t + h], axis=-1)[i] / ((w - h) * dt)
            t += w
            stopped = np.linalg.norm(xs[t + stop] - xs[t + hs], axis=-1)[i] / ((stop - hs) * dt)
            t += stop
            ok[i] += int(going > 0.15 and stopped < 0.05)
    passed = alive & (ok == cycles)
    out = {"checkpoint": a.checkpoint, "engine": "gpu", "exam": "battery start/stop", "cats": n,
           "pass": int(passed.sum()), "falls": int((~alive).sum()), "cycles_ok_mean": round(float(ok.mean()), 2)}
    s = json.dumps(out)
    print(s)
    if a.out:
        with open(a.out, "w") as f:
            f.write(s + "\n")


if __name__ == "__main__":
    main()
