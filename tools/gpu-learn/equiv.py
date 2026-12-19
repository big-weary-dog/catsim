"""Equivalence check: the same 2 s from the same spawn in the ABA engine (the exporter's traces) and on MuJoCo
Warp, for the PD stand, the open-loop torque run and the stand with half that torque added. Reports COM, trunk pitch/roll, hinge angles and paw
contact timing in both, and their gaps; writes a JSON summary and a plot.

    python equiv.py <model.json> <trace dir with stand.json, torque.json, standtorque.json> --out <dir>
"""

import argparse
import json
import math
import os

import numpy as np
import torch

import sim

DOWN = 0.05  # a paw is down above this share of body weight (the learned-walk env's)
LEGS = ["LF", "RF", "LH", "RH"]


def rust_series(path):
    rows = json.load(open(path))["rows"]
    q1 = torch.tensor([[r["rot1"][3], *r["rot1"][:3]] for r in rows])
    p, ro = sim.pitch_roll(q1)
    return {
        "t": np.array([r["t"] for r in rows]),
        "com": np.array([r["com"] for r in rows]),
        "trunk": np.array([r["trunk"] for r in rows]),
        "pitch": p.numpy(),
        "roll": ro.numpy(),
        "loads": np.array([r["loads"] for r in rows]),
        "q": np.array([r["q"] for r in rows])[:, 1:],
    }


def gpu_series(model, scenario, steps, **kw):
    cat = sim.Cat(model, 1, armature=(scenario != "torque"), **kw)
    cat.reset()
    out = {k: [] for k in ["t", "com", "trunk", "pitch", "roll", "loads", "q"]}

    def record(t):
        cat.forward()
        a0, _ = cat.body(cat.spec.get("rear", 0))
        a1, r1 = cat.body(cat.spec.get("front", 1))
        p, ro = sim.pitch_roll(r1)
        out["t"].append(t)
        out["com"].append(cat.com()[0].tolist())
        out["trunk"].append(((a0 + a1) * 0.5)[0].tolist())
        out["pitch"].append(p[0].item())
        out["roll"].append(ro[0].item())
        out["loads"].append(cat.paw_loads()[0].tolist())
        out["q"].append(cat.angles()[0][0].tolist())

    record(0.0)
    c = cat.k * cat.spec["hold_damping_s"]
    for s in range(steps):
        for sub in range(cat.substeps):
            t = (s * cat.substeps + sub) * cat.h
            if scenario == "stand":
                tau = cat.pd(cat.stand.expand(1, -1), cat.k, c)
            elif scenario == "standtorque":
                eq = cat.stand + 0.5 * sim.open_loop_torque(cat, t) / cat.k
                tau = cat.pd(eq.unsqueeze(0), cat.k, c)
            else:
                tau = sim.open_loop_torque(cat, t).unsqueeze(0)
            cat.apply(tau)
            cat.step()
        record((s + 1) * cat.h * cat.substeps)
    return {k: np.array(v) for k, v in out.items()}


def events(t, loads):
    """Per paw: (time, 'down'|'up') changes of contact."""
    down = loads > DOWN
    ev = []
    for leg in range(4):
        e = []
        for i in range(1, len(t)):
            if down[i, leg] != down[i - 1, leg]:
                e.append((round(float(t[i]), 4), "down" if down[i, leg] else "up"))
        ev.append(e)
    return ev


def compare(a, b):
    n = min(len(a["t"]), len(b["t"]))
    d = {}
    com = np.linalg.norm(a["com"][:n] - b["com"][:n], axis=1)
    d["com_gap_m"] = {"max": float(com.max()), "at_1s": float(com[n // 2]), "at_2s": float(com[n - 1])}
    d["com_y_m"] = {"aba_2s": float(a["com"][n - 1, 1]), "gpu_2s": float(b["com"][n - 1, 1]),
                    "aba_min": float(a["com"][:n, 1].min()), "gpu_min": float(b["com"][:n, 1].min())}
    for k in ["pitch", "roll"]:
        g = np.degrees(np.abs(a[k][:n] - b[k][:n]))
        d[f"{k}_gap_deg"] = {"max": float(g.max()), "at_2s": float(g[n - 1]),
                             "aba_2s": float(np.degrees(a[k][n - 1])), "gpu_2s": float(np.degrees(b[k][n - 1]))}
    qg = np.degrees(np.abs(a["q"][:n] - b["q"][:n]))
    d["hinge_gap_deg"] = {"rms": float(np.sqrt((qg ** 2).mean())), "max": float(qg.max()),
                          "rms_at_2s": float(np.sqrt((qg[n - 1] ** 2).mean()))}
    da, db = a["loads"][:n] > DOWN, b["loads"][:n] > DOWN
    d["contact_agree_share"] = {LEGS[l]: float((da[:, l] == db[:, l]).mean()) for l in range(4)}
    d["load_mean_bw"] = {"aba": a["loads"][:n].mean(0).round(3).tolist(),
                         "gpu": b["loads"][:n].mean(0).round(3).tolist()}
    ea, eb = events(a["t"][:n], a["loads"][:n]), events(b["t"][:n], b["loads"][:n])
    d["contact_events"] = {LEGS[l]: {"aba": ea[l][:8], "gpu": eb[l][:8]} for l in range(4)}
    return d


def plot(a, b, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for s, style, lab in [(a, "-", "ABA"), (b, "--", "MuJoCo Warp")]:
        ax[0].plot(s["t"], s["com"][:, 1], style, label=f"{lab} COM y")
        ax[1].plot(s["t"], np.degrees(s["pitch"]), style, label=f"{lab} pitch")
        ax[1].plot(s["t"], np.degrees(s["roll"]), style, label=f"{lab} roll")
        ax[2].plot(s["t"], s["com"][:, 2] - s["com"][0, 2], style, label=f"{lab} COM z (fwd −)")
        ax[2].plot(s["t"], s["com"][:, 0] - s["com"][0, 0], style, label=f"{lab} COM x")
    for leg in range(4):
        for s, off, c in [(a, 0.0, "k"), (b, 0.35, "r")]:
            down = s["loads"][:, leg] > DOWN
            ax[3].fill_between(s["t"], leg + off, leg + off + 0.3, where=down, color=c, step="post")
    ax[3].set_yticks([l + 0.3 for l in range(4)], LEGS)
    ax[3].set_title("paw down: black ABA, red MuJoCo Warp")
    for x in ax[:3]:
        x.legend(fontsize=7)
    ax[0].set_title(title)
    ax[3].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("traces")
    ap.add_argument("--out", required=True)
    ap.add_argument("--solref", type=float, nargs=2, default=[0.005, 1.0])
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--ls-iterations", type=int, default=10)
    ap.add_argument("--scenarios", nargs="+", default=["stand", "torque", "standtorque"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = {"solref": args.solref, "iterations": args.iterations}
    scens = args.scenarios
    for scen in scens:
        a = rust_series(os.path.join(args.traces, f"{scen}.json"))
        steps = len(a["t"]) - 1
        b = gpu_series(args.model, scen, steps, solref=tuple(args.solref), iterations=args.iterations,
                       ls_iterations=args.ls_iterations)
        report[scen] = compare(a, b)
        plot(a, b, f"{scen}: ABA vs MuJoCo Warp", os.path.join(args.out, f"equiv-{scen}.png"))
    json.dump(report, open(os.path.join(args.out, "equiv.json"), "w"), indent=1)
    for scen in scens:
        r = report[scen]
        print(scen, "com gap max %.4f m, 2s %.4f m" % (r["com_gap_m"]["max"], r["com_gap_m"]["at_2s"]),
              "| com y 2s aba %.4f gpu %.4f" % (r["com_y_m"]["aba_2s"], r["com_y_m"]["gpu_2s"]),
              "| pitch gap max %.1f° roll gap max %.1f°" % (r["pitch_gap_deg"]["max"], r["roll_gap_deg"]["max"]),
              "| hinge rms %.1f°" % r["hinge_gap_deg"]["rms"],
              "| contact agree", r["contact_agree_share"], "| loads", r["load_mean_bw"])


if __name__ == "__main__":
    main()
