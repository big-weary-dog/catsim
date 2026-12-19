"""Waypoint courses: each of N cats follows its own course of 4–6 goals, each 0.5–5 m from the last in any
direction (behind too). The env asks the heading to the next goal (the waypoint follower) and moves on once
the cat's trunk is within 0.15 m of it. Every course stays on the env's floor (a 100 m square about the
start): it ends within 30 m, and the env draws each goal at least 2 m inside the floor's edge.

    tools/learn/.venv/bin/python tools/learn/course.py <checkpoint.pt> [--envs 20] [--seconds 90]
        [--out .scratch/course] [--env-args '--tau-ms 20']

Reports per course the goals reached, the time to finish, whether the cat fell, and the engine self-check
(torque over Hill cap on every substep, outside forces); writes course.json and a top-down trace of every
course (course-top.png), and the poses of course 0 (course-tape.json) for drawing.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import ActorCritic, Envs, load_net  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4, help="env threads: a judge runs on a few cores")
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--speed", type=float, default=0.4)
    ap.add_argument("--out", default=".scratch/course")
    ap.add_argument("--env-args", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    ck = torch.load(a.checkpoint, map_location=dev)
    dt = 4 / 240.0
    steps = int(round(a.seconds / dt))
    n = a.envs
    rng = np.random.default_rng(a.seed)
    # Course lengths 4–6: one env process per length (the env draws every course of a process the same length).
    lengths = rng.integers(4, 7, n)
    results, tracks, goals_all, tape = [None] * n, [None] * n, [None] * n, []
    chk_all = []
    for L in sorted(set(lengths.tolist())):
        ids = [i for i in range(n) if lengths[i] == L]
        envs = Envs(
            len(ids),
            a.threads,
            a.seed + L,
            extra=("--episode", str(steps + 10), "--goals", "500", "5000", "--course", str(L), *a.env_args.split()),
        )
        net = ActorCritic(envs.no, envs.na).to(dev)
        load_net(net, ck["net"])
        envs.speed(a.speed)
        obs = torch.tensor(envs.reset(), device=dev)
        envs.check()
        m = len(ids)
        # The whole course, drawn by the env at reset.
        seen = [[(float(x), float(z)) for x, z in c] for c in envs.course(L)]
        alive = np.ones(m, bool)
        t_fall = np.full(m, np.inf)
        t_done = np.full(m, np.inf)
        track = [[] for _ in range(m)]
        # Goals reached while on course: a fallen cat is reset by the env, and its next episode isn't this one.
        got = np.zeros(m, int)
        for t in range(steps):
            g = envs.goals()
            got = np.where(alive & (t_done == np.inf), g[:, 3].astype(int), got)
            for k in range(m):
                if alive[k] and g[k, 3] >= L and t_done[k] == np.inf:
                    t_done[k] = t * dt
            pose = envs.pose()
            rear, front = envs.info.get("trunk", [0, 1])
            trunk = (pose[:, rear, :3] + pose[:, front, :3]) / 2
            for k in range(m):
                if alive[k] and t_done[k] == np.inf:
                    track[k].append((float(trunk[k, 0]), float(trunk[k, 2])))
            if 0 in ids:
                k0 = ids.index(0)
                if alive[k0] and t % 2 == 0:
                    tape.append(pose[k0].tolist())
            if np.all((~alive) | (t_done < np.inf)):
                break
            with torch.no_grad():
                act = net.dist(obs).mean.clamp(-1, 1)
            o, terms, flags = envs.step(act.cpu().numpy())
            # A fall counts until the course is finished (finished cats walk on until all are).
            fell = (flags[:, 0] > 0) & alive & (t_done == np.inf)
            t_fall[fell] = (t + 1) * dt
            alive &= ~fell
            obs = torch.tensor(o, device=dev)
        chk = envs.check()
        chk_all.append(chk)
        envs.close()
        for k, i in enumerate(ids):
            reached = int(got[k])
            results[i] = {
                "goals": int(L),
                "reached": reached,
                "finished": bool(t_done[k] < np.inf),
                "time_s": round(float(t_done[k]), 2) if t_done[k] < np.inf else None,
                "fell_at_s": round(float(t_fall[k]), 2) if t_fall[k] < np.inf else None,
                "path_m": round(float(sum(math.dist(p, q) for p, q in zip(track[k], track[k][1:]))), 2),
            }
            tracks[i], goals_all[i] = track[k], seen[k]
    chk = np.array(chk_all)
    summary = {
        "checkpoint": a.checkpoint,
        "it": ck.get("it"),
        "courses": n,
        "asked_speed": a.speed,
        "reach_radius_m": 0.15,
        "goals_total": int(sum(r["goals"] for r in results)),
        "goals_reached": int(sum(r["reached"] for r in results)),
        "reach_rate": round(sum(r["reached"] for r in results) / sum(r["goals"] for r in results), 3),
        "courses_finished": int(sum(r["finished"] for r in results)),
        "mean_finish_time_s": round(float(np.mean([r["time_s"] for r in results if r["finished"]] or [np.nan])), 1),
        "falls": int(sum(r["fell_at_s"] is not None for r in results)),
        "worst_tau_over_cap": float(chk[:, 0].max()),
        "substeps_over_1_02_cap": int(chk[:, 1].sum()),
        "outside_forces_applied": int(chk[:, 5].sum()),
        "lowest_non_paw_link_over_floor_m": round(float(chk[:, 10].min()), 4),
        "env_args": a.env_args,
    }
    print(json.dumps(summary, indent=1))
    json.dump({"summary": summary, "courses": results, "goals": goals_all}, open(f"{a.out}/course.json", "w"), indent=1)
    json.dump({"dt": 2 * dt, "goals": goals_all[0], "frames": tape}, open(f"{a.out}/course-tape.json", "w"))
    draw_top(tracks, goals_all, results, f"{a.out}/course-top.png")


def draw_top(tracks, goals, results, path):
    """Every course from above, in a grid: the trunk's path, the goals (numbered; filled once reached)."""
    cols = 5
    rows = math.ceil(len(tracks) / cols)
    S = 300
    img = Image.new("RGB", (cols * S, rows * S), (250, 250, 250))
    d = ImageDraw.Draw(img)
    for i, (tr, gs, r) in enumerate(zip(tracks, goals, results)):
        ox, oy = (i % cols) * S, (i // cols) * S
        pts = tr + gs
        xs, zs = [p[0] for p in pts], [p[1] for p in pts]
        cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
        span = max(max(xs) - min(xs), max(zs) - min(zs), 1.0) * 1.15
        sc = (S - 20) / span

        def px(p):
            return (ox + S / 2 + (p[0] - cx) * sc, oy + S / 2 + (p[1] - cz) * sc)

        d.rectangle([ox, oy, ox + S - 1, oy + S - 1], outline=(200, 200, 200))
        if len(tr) > 1:
            d.line([px(p) for p in tr], fill=(40, 40, 40), width=2)
        for j, g in enumerate(gs):
            x, y = px(g)
            rr = max(0.15 * sc, 3)
            fill = (90, 160, 90) if j < r["reached"] else None
            d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=(40, 120, 40), fill=fill, width=2)
            d.text((x + rr + 2, y - 6), str(j + 1), fill=(0, 0, 0))
        if tr:
            x, y = px(tr[0])
            d.rectangle([x - 3, y - 3, x + 3, y + 3], fill=(200, 60, 60))
        label = f"#{i} {r['reached']}/{r['goals']}" + (f" {r['time_s']}s" if r["finished"] else "") + (
            f" FELL {r['fell_at_s']}s" if r["fell_at_s"] else ""
        )
        d.text((ox + 6, oy + 4), label, fill=(0, 0, 0))
        d.text((ox + 6, oy + S - 16), f"1 m = {sc:.0f} px", fill=(120, 120, 120))
    img.save(path)


if __name__ == "__main__":
    main()
