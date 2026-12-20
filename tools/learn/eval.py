"""Evaluates a checkpoint honestly: N cats (each its own start noise) run its mean action for --seconds.

    tools/learn/.venv/bin/python tools/learn/eval.py <checkpoint.pt> [--envs 20] [--seconds 30] [--out f.json]

Per cat: seconds before a fall, distance along the start heading, mean speed, sideways drift, final
heading; per paw: duty factor, touchdowns and real steps (swings lifting the paw over 5 mm) a second,
slip while loaded. With the gait table's walk duty and stride frequency at the asked speed to compare, and
the engine self-check (worst torque over Hill cap, substeps over cap, outside forces applied). The footfall
phases leave out re-taps (a touchdown after less than one of the gait table's swings in the air);
`touchdowns_per_s` counts every touchdown.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from play import rotate  # noqa: E402
from train import ActorCritic, Envs, load_net  # noqa: E402

LEGS = ["LF", "RF", "LH", "RH"]


def circ(x):
    """The distance of a phase difference from 0, in strides (0 to 0.5)."""
    x = x % 1.0
    return min(x, 1.0 - x)


def touchdowns(d, min_air=0):
    """A paw's touchdowns (step indices) in its loaded flags `d`, leaving out re-taps: a touchdown after less
    than `min_air` steps off the floor (the paw lifting and landing again inside one swing) is not a step."""
    td = np.flatnonzero((~d[:-1]) & d[1:]) + 1
    if min_air <= 0 or not len(td):
        return td
    lo = np.flatnonzero(d[:-1] & (~d[1:])) + 1
    keep = []
    for t in td:
        before = lo[lo < t]
        keep.append(not len(before) or t - before[-1] >= min_air)
    return td[np.array(keep, bool)]


def footfall_phase(down, t_fall, dt, min_air=(0, 0, 0, 0)):
    """Each leg's touchdown as a fraction of the LH stride it falls in (LH = 0), the circular mean over every
    stride of every cat before it fell; None for a leg that never touched down inside one. Touchdowns after
    less than `min_air[leg]` steps in the air are re-taps (`touchdowns`) and do not count."""
    sums = np.zeros((4, 2))
    for e in range(down.shape[1]):
        T = int(round(t_fall[e] / dt))
        d = down[:T, e]
        tds = [touchdowns(d[:, k], min_air[k]) for k in range(4)]
        lh = tds[LEGS.index("LH")]
        for t0, t1 in zip(lh, lh[1:]):
            for k in range(4):
                for t in tds[k][(tds[k] >= t0) & (tds[k] < t1)]:
                    ang = 2 * np.pi * (t - t0) / (t1 - t0)
                    sums[k] += (np.cos(ang), np.sin(ang))
    out = {}
    for k, l in enumerate(LEGS):
        c, s_ = sums[k]
        out[l] = None if c == 0 and s_ == 0 else round(float(np.arctan2(s_, c) / (2 * np.pi) % 1.0), 3)
    return out


def swing_steps(table, dt):
    """One swing of each leg at the gait table's stride (`Envs.gait` row: Hz, 4 touchdown phases, 4 duties), in
    control steps: an air gap shorter than this before a touchdown is a re-tap, not a step."""
    return [int((1.0 - table[5 + k]) / table[0] / dt) for k in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4, help="env threads: a judge runs on a few cores")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out", default="")
    ap.add_argument("--env-args", default="", help="more env options, e.g. '--tau-ms 20 --friction 600 600'")
    ap.add_argument("--sweeps", type=int, default=30, help="the solve's sweeps (the engine ships 30)")
    ap.add_argument("--noise", type=int, default=30, help="start noise per hinge, mrad (uniform ±)")
    ap.add_argument("--speed", type=float, default=None, help="asked speed, m/s (default: the checkpoint's)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    ck = torch.load(a.checkpoint, map_location=dev)
    dt = 4 / 240.0
    steps = int(round(a.seconds / dt))
    envs = Envs(a.envs, a.threads, a.seed, extra=("--episode", str(steps + 10), "--noise", str(a.noise), "--sweeps", str(a.sweeps), *a.env_args.split()))
    assert abs(envs.info["dt"] - dt) < 1e-9
    info = envs.info
    names = info["terms"]
    net = ActorCritic(envs.no, envs.na).to(dev)
    load_net(net, ck["net"])
    v_ask = a.speed if a.speed is not None else ck["stage"]["speed"]
    envs.speed(v_ask)
    obs = torch.tensor(envs.reset(), device=dev)
    # The gait the clock asks for at this speed: stride Hz, touchdown phases and duties (LEGS order).
    table = envs.gait()[0]
    envs.check()
    # The paw loads follow trunk (10), hinge angles and rates (2 per hinge) in the observation.
    load_at = 10 + 2 * len(info["hinges"])
    paw_segs = info.get("paw_links") or [i for i, p in enumerate(info["paws"]) if p]
    offs = [np.array(info["paws"][i][:3]) for i in paw_segs]
    n = a.envs
    alive = np.ones(n, bool)
    t_fall = np.full(n, a.seconds)
    dist = np.zeros(n)
    side = np.zeros(n)
    loads, heights, slips, headings = [], [], [], []
    start = envs.pose()
    for t in range(steps):
        with torch.no_grad():
            act = net.dist(obs).mean.clamp(-1, 1)
        o, terms, flags = envs.step(act.cpu().numpy())
        fell = (flags[:, 0] > 0) & alive
        t_fall[fell] = (t + 1) * dt
        alive &= ~fell
        pose = envs.pose()
        dist += np.where(alive, terms[:, names.index("vx")] * dt, 0)
        side += np.where(alive, terms[:, names.index("vz")] * dt, 0)
        heights.append(
            np.array([[(pose[e, i, :3] + rotate(pose[e, i, 3:], offs[k]))[1] for k, i in enumerate(paw_segs)] for e in range(n)])
        )
        loads.append(o[:, load_at : load_at + 4])
        slips.append(terms[:, names.index("slip")])
        headings.append(terms[:, names.index("heading")])
        obs = torch.tensor(o, device=dev)
    chk = envs.check()
    envs.close()
    L = np.array(loads)  # T × n × 4
    Hh = np.array(heights)
    down = L > 0.05
    per = []
    for e in range(n):
        T = int(round(t_fall[e] / dt))
        legs = {}
        for k in range(4):
            d = down[:T, e, k]
            h = Hh[:T, e, k] - Hh[:T, e, k].min() if T else np.zeros(1)
            touch = int(((~d[:-1]) & d[1:]).sum()) if T > 1 else 0
            steps5, peak, up = 0, 0.0, False
            for s in range(T):
                if not d[s]:
                    peak, up = max(peak, h[s]), True
                elif up:
                    steps5 += int(peak > 0.005)
                    peak, up = 0.0, False
            legs[LEGS[k]] = {
                "duty": round(float(d.mean()) if T else 0, 3),
                "touchdowns_per_s": round(touch / max(t_fall[e], 1e-9), 2),
                "steps_per_s": round(steps5 / max(t_fall[e], 1e-9), 2),
            }
        per.append(
            {
                "seconds": round(float(t_fall[e]), 2),
                "fell": bool(t_fall[e] < a.seconds),
                "distance_m": round(float(dist[e]), 3),
                "mean_speed": round(float(dist[e] / max(t_fall[e], 1e-9)), 3),
                "sideways_m": round(float(side[e]), 3),
                "final_heading_deg": round(float(np.degrees(np.arccos(np.clip(headings[T - 1][e], -1, 1)))) if T else 0, 1),
                "legs": legs,
            }
        )
    f = float(table[0])
    phase = footfall_phase(down, t_fall, dt, swing_steps(table, dt))
    summary = {
        "checkpoint": a.checkpoint,
        "it": ck.get("it"),
        "asked_speed": v_ask,
        "cats": n,
        "seconds_each": a.seconds,
        "start_noise_rad": a.noise / 1000,
        "solve_sweeps": a.sweeps,
        "env_args": a.env_args,
        "falls": int(sum(p["fell"] for p in per)),
        "mean_seconds": round(float(np.mean([p["seconds"] for p in per])), 2),
        "mean_distance_m": round(float(np.mean([p["distance_m"] for p in per])), 2),
        "mean_speed": round(float(np.mean([p["mean_speed"] for p in per])), 3),
        "mean_abs_sideways_m": round(float(np.mean([abs(p["sideways_m"]) for p in per])), 3),
        "mean_final_heading_deg": round(float(np.mean([p["final_heading_deg"] for p in per])), 1),
        "duty": {l: round(float(np.mean([p["legs"][l]["duty"] for p in per])), 3) for l in LEGS},
        "touchdowns_per_s": {l: round(float(np.mean([p["legs"][l]["touchdowns_per_s"] for p in per])), 2) for l in LEGS},
        "steps_per_s": {l: round(float(np.mean([p["legs"][l]["steps_per_s"] for p in per])), 2) for l in LEGS},
        "table_stride_hz": round(f, 2),
        "table_duty": {l: round(float(table[5 + k]), 3) for k, l in enumerate(LEGS)},
        "touchdown_phase": phase,
        "table_touchdown_phase": {l: round(float(table[1 + k]), 3) for k, l in enumerate(LEGS)},
        "mean_loaded_paw_slip_mps_sum": round(float(np.mean(slips)), 3),
        "worst_tau_over_cap": float(chk[0]),
        "substeps_over_1_02_cap": int(chk[1]),
        "substeps_over_cap_unboxed": int(chk[4]),
        "hinge_substeps_checked": int(chk[2]),
        "outside_forces_applied": int(chk[5]),
        "substeps_at_sweep_limit": int(chk[6]),
        "substeps_at_relinearise_limit": int(chk[7]),
        "worst_solve_residual": float(chk[8]),
        "control_steps_with_non_paw_floor_contact": int(chk[9]),
        "control_steps": int(chk[3]),
        "lowest_non_paw_link_over_floor_m": round(float(chk[10]), 4),
    }
    # The plan's pass criterion (designs/catsim-physcat-learned-walk.md); run with --noise 100.
    stride = summary["table_stride_hz"]
    summary["pass"] = {
        "no_falls": summary["falls"] == 0,
        "speed": summary["mean_speed"] >= 0.75 * v_ask,
        "heading_20deg": summary["mean_final_heading_deg"] <= 20.0,
        "every_leg_steps": min(summary["steps_per_s"].values()) >= 0.85 * stride,
        "no_body_on_floor": summary["lowest_non_paw_link_over_floor_m"] >= 0.005
        and summary["control_steps_with_non_paw_floor_contact"] < 0.01 * n * steps,
        "torque_and_forces": summary["worst_tau_over_cap"] <= 1.02 and summary["outside_forces_applied"] == 0,
        "start_noise_0_1": a.noise >= 100,
    }
    summary["passes"] = all(summary["pass"].values())
    # The owner's per-gait additions (18 Dec): the gait the clock asks for at this speed, against the table.
    summary["gait"] = {
        # Per gait: each leg's touchdown within 0.1 stride of the table's (the footfall order), its duty
        # within 0.1 of the table's.
        "footfall_order": all(
            phase[l] is not None and circ(phase[l] - summary["table_touchdown_phase"][l]) <= 0.1 for l in LEGS
        ),
        "duty": all(abs(summary["duty"][l] - summary["table_duty"][l]) <= 0.1 for l in LEGS),
    }
    summary["passes_with_gait"] = summary["passes"] and all(summary["gait"].values())
    print(json.dumps(summary, indent=1))
    if a.out:
        json.dump({"summary": summary, "cats": per}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
