"""Measure-only exam lines on the Rust env: what the exam's items do not see.

The exam's cats (20 × 30 s, seed 101, start noise 0.1 rad, the checkpoint's mean action, learned-walk's Rust env
through their `train.Envs`), read every control step from the link poses (`Envs.pose`) and paw loads:

- head: its angular rate in space (pitch, yaw, roll about the trunk's horizontal heading frame; median and
  90th percentile, °/s) and its carriage (the skull's nose-down angle below the horizontal, median and 10th–90th
  percentile, °), against Zubair et al. 2016 (pitch rate ≤ 20–50 °/s, carriage 10–30° nose-down);
- step width: the lateral distance between the left and right paws of a pair while both are loaded, across the
  trunk's heading, median, fore and hind (mm), against the reference 32–35 fore, 25–28 hind
  (`assets/reference/cat-reference.json`, gaits.walk);
- swing paw clearance: each swing's highest paw lift over that paw's loaded height, median and 95th percentile,
  fore and hind (mm);
- the share of hinge-steps at their Hill cap (the env's `saturated` term);
- three walk checks from the literature, measured, not trained on (`literature`, each with `in_band`): the
  footfall sequence LH, LF, RH, RF (`gaits.walk.sequence`), the LF and RH touchdown phases in an LH stride
  both inside `checks` walk_LF_phase and walk_RH_phase, and the pelvis's vertical peak-to-peak in a stride (its
  origin, the hip; each LH stride's range after removing the stride's straight trend, median) against
  walk_com_bob_pp; a touchdown after less than one of the gait table's swings in the air is a re-tap and starts
  no stride (`eval.touchdowns`);
- the back's line against `body_shape.measures` back_dip_at_withers_m and back_rise_over_loin_m (`back_shape`,
  median, mm): its points (`back_points`) are the lumbar and front-thorax link origins, a mid-thorax point and the
  withers (the scapulae's dorsal pivots), measured across the sacrum-withers chord;
- the back's sagittal angles, not counted: the walk prior's sagittal angles (`tools/motion-data/features.py`) of the trunk
  line and the five spine segments, mean and 5–95 % range, degrees, against walk_spine_pitch_pp (5°).

    python exam_measures.py <ckpt> --env-args "..." [--model <exporter model.json>]

Prints one JSON object. Fallen cats count until they fall.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_learn import learn_dir  # noqa: E402

sys.path.insert(1, learn_dir())
from eval import footfall_phase, swing_steps, touchdowns  # noqa: E402
from train import ActorCritic, Envs, load_net  # noqa: E402

import prior  # noqa: E402
from prior import features  # noqa: E402

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "reference", "cat-reference.json")

DOWN = 0.05  # body weights: a paw loaded (the env's own line)


def rot(q, v):
    """Rotate v by quaternions q (x, y, z, w; the env's order), batched."""
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def back_points(links):
    """The back line's points as (link index, offset in the link's rest axes), sacrum first, withers last:
    the lumbar and front-thorax link origins, a mid-thorax point on the rest line from the front thorax to the
    withers, and the withers (the scapulae's dorsal pivots, midline). `links` is the exporter model's."""
    idx = {l["name"]: i for i, l in enumerate(links)}
    o = {n: np.array(links[idx[n]]["origin"], float) for n in idx}
    t2 = o["thorax_2"]
    wit = 0.5 * (o["scapula_l"] + o["scapula_r"])
    wit[0] = 0.0
    t1 = o["thorax_1"]
    mid = t1 + (wit - t1) * (t2[2] - t1[2]) / (wit[2] - t1[2])
    pts = [(idx[n], np.zeros(3)) for n in ("lumbar_1", "lumbar_2", "lumbar_3", "thorax_1")]
    return pts + [(idx["thorax_2"], mid - t2), (idx["thorax_2"], wit - t2)]


def back_shape(p):
    """(dip at the withers, rise over the loin), m, from back points p (..., k, 3), sacrum first, withers
    last, Y up (`cat-reference.json` body_shape): each point's height above the sacrum-withers chord (across
    it, in its vertical plane); the dip is the deepest point under it in the front 40 % (negative: none, the
    back humps there), the rise the highest over it in the rear 60 %. numpy or torch."""
    s, w = p[..., :1, :], p[..., -1:, :]
    c = w - s
    cc = (c * c).sum(-1)
    t = ((p - s) * c).sum(-1) / cc
    off = p - s - t[..., None] * c
    up = -c[..., 1:2] * c / cc[..., None]  # world up minus its part along the chord
    up[..., 1] += 1.0
    up = up / ((up * up).sum(-1)[..., None] ** 0.5)
    h = (off * up).sum(-1)[..., 1:-1]
    t = t[..., 1:-1]
    big = 1.0
    dip = (-h - big * (t < 0.6)).max(-1)
    rise = (h - big * (t >= 0.6)).max(-1)
    dip = dip.values if hasattr(dip, "values") else dip
    rise = rise.values if hasattr(rise, "values") else rise
    return dip, rise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--env-args", default="")
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--noise", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", default=os.environ.get("GPU_CAT_MODEL31", os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", ".scratch", "gpu31", "model.json")))
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    envs = Envs(a.envs, a.threads, a.seed, extra=a.env_args.split() + ["--noise", str(a.noise)])
    info = envs.info
    names = info["names"]
    head = names.index("head")
    rear, front = info["trunk"]
    paws = info["paw_links"]  # LF RF LH RH
    off = np.array([info["paws"][i][:3] for i in paws])
    model = json.load(open(a.model))
    skull = np.array(next(s for s in model["links"][head]["shapes"] if s["kind"] == "capsule")["b"])
    skull /= np.linalg.norm(skull)
    nh = len(info["hinges"])
    net = ActorCritic(envs.no, envs.na)
    load_net(net, ck["net"])
    net.eval()
    envs.speed(ck["stage"]["speed"])
    obs = torch.tensor(envs.reset())
    dt = info["dt"]
    swing = swing_steps(envs.gait()[0], dt)
    n, steps = a.envs, int(a.seconds / dt)
    alive = np.ones(n, bool)
    rates, carriage, widths = [], [], {"fore": [], "hind": []}
    lift = {"fore": [], "hind": []}
    sat = []
    q_prev = None
    base = np.full((n, 4), np.nan)  # each paw's loaded height
    top = np.full((n, 4), -np.inf)  # this swing's highest
    was = np.ones((n, 4), bool)
    t_fall = np.full(n, a.seconds)
    downs, pelvis, backs = [], [], []
    pts = prior.PlantPoints(model, list(range(len(model["links"]))), "cpu")
    back = [features.NAMES.index(x) for x in ["trunk_pitch"] + [f"spine_{i}" for i in range(1, 6)]]
    bp = back_points(model["links"])
    bp_link = [i for i, _ in bp]
    bp_off = np.array([o for _, o in bp])
    dips, rises = [], []
    for t in range(steps):
        pose = envs.pose()
        pelvis.append(pose[:, names.index("pelvis"), 1])
        pt = torch.tensor(pose)
        f = features.sagittal_angles(pts(pt[..., :3], torch.cat([pt[..., 6:], pt[..., 3:6]], -1))).numpy()
        backs.append(np.degrees(f[alive][:, back]))
        dip, rise = back_shape(pose[:, bp_link, :3] + rot(pose[:, bp_link, 3:], bp_off[None]))
        dips.append(dip[alive])
        rises.append(rise[alive])
        q_h = pose[:, head, 3:]
        fwd = pose[:, front, :3] - pose[:, rear, :3]
        hf = fwd * np.array([1.0, 0.0, 1.0])
        hf /= np.linalg.norm(hf, axis=1, keepdims=True)
        hs = np.stack([-hf[:, 2], np.zeros(n), hf[:, 0]], 1)
        if q_prev is not None:
            # The head's rate in space from this step's rotation: q_now ⊗ q_prev⁻¹ as a rotation vector over dt.
            x1, y1, z1, w1 = q_h.T
            x0, y0, z0, w0 = (-q_prev[:, 0], -q_prev[:, 1], -q_prev[:, 2], q_prev[:, 3])
            d = np.stack([w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0, w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0,
                          w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0, w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0], 1)
            d[d[:, 3] < 0] *= -1
            vn = np.linalg.norm(d[:, :3], axis=1, keepdims=True)
            w = 2 * np.arctan2(vn, d[:, 3:]) * d[:, :3] / np.maximum(vn, 1e-12) / dt
            r = np.degrees(np.abs(np.stack([(w * hs).sum(1), w[:, 1], (w * hf).sum(1)], 1)))
            rates.append(r[alive])
        q_prev = q_h.copy()
        nose = rot(q_h, skull[None])
        carriage.append(np.degrees(-np.arcsin(np.clip(nose[:, 1], -1, 1)))[alive])
        loads = obs[:, 10 + 2 * nh:14 + 2 * nh].numpy()
        down = loads > DOWN
        downs.append(down)
        p = pose[:, paws, :3] + rot(pose[:, paws, 3:], off[None])
        lat = (p * hs[:, None, :]).sum(2)
        for pair, (lft, rgt) in (("fore", (0, 1)), ("hind", (2, 3))):
            both = down[:, lft] & down[:, rgt] & alive
            widths[pair] += (np.abs(lat[both, lft] - lat[both, rgt]) * 1000).tolist()
        y = p[..., 1]
        td = down & ~was & alive[:, None]
        for k in range(4):
            sel = td[:, k] & np.isfinite(top[:, k]) & ~np.isnan(base[:, k])
            lift["fore" if k < 2 else "hind"] += ((top[sel, k] - base[sel, k]) * 1000).tolist()
        base = np.where(down, np.where(np.isnan(base), y, 0.9 * base + 0.1 * y), base)
        top = np.where(down, -np.inf, np.maximum(top, y))
        was = down
        with torch.no_grad():
            act = net.dist(obs).mean.clamp(-1, 1)
        o, terms, flags = envs.step(act.numpy())
        sat += terms[alive, info["terms"].index("saturated")].tolist()
        t_fall[(flags[:, 0] > 0) & alive] = (t + 1) * dt
        alive &= ~(flags[:, 0] > 0)
        obs = torch.tensor(o)
    envs.close()
    r = np.concatenate(rates)
    c = np.concatenate(carriage)

    def q(x, p):
        return round(float(np.percentile(x, p)), 1) if len(x) else None

    ref = json.load(open(REF))
    chk = {c["id"]: c for c in ref["checks"]}
    shape = ref["body_shape"]["measures"]
    D, P = np.array(downs), np.array(pelvis)
    phase = footfall_phase(D, t_fall, dt, swing)
    bob = []
    for e in range(n):
        T = int(round(t_fall[e] / dt))
        lh = touchdowns(D[:T, e, 2], swing[2])
        for t0, t1 in zip(lh, lh[1:]):
            y = P[t0:t1 + 1, e]
            y = y - np.linspace(y[0], y[-1], len(y))
            bob.append(float(y.max() - y.min()))
    bob_mm = round(1000 * float(np.median(bob)), 1) if bob else None
    ph = [phase[l] for l in ("LF", "RH", "RF")]
    band = lambda c, x: x is not None and chk[c]["min"] <= x <= chk[c]["max"]
    lit = {
        "footfall_order": {"phase_LF_RH_RF": ph, "in_band": all(x is not None for x in ph) and 0 < ph[0] < ph[1] < ph[2] < 1},
        "phase_LF_RH": {"LF": phase["LF"], "RH": phase["RH"],
                        "bands": [[chk[c]["min"], chk[c]["max"]] for c in ("walk_LF_phase", "walk_RH_phase")],
                        "in_band": band("walk_LF_phase", phase["LF"]) and band("walk_RH_phase", phase["RH"])},
        "pelvis_bob_mm": {"value": bob_mm, "band": [1000 * chk["walk_com_bob_pp"]["min"], 1000 * chk["walk_com_bob_pp"]["max"]],
                          "in_band": band("walk_com_bob_pp", None if bob_mm is None else bob_mm / 1000)},
    }
    B = np.concatenate(backs)

    out = {
        "it": ck.get("it"),
        "head_rate_deg_s": {ax: {"median": q(r[:, i], 50), "p90": q(r[:, i], 90)}
                            for i, ax in enumerate(("pitch", "yaw", "roll"))},
        "head_nose_down_deg": {"median": q(c, 50), "p10": q(c, 10), "p90": q(c, 90)},
        "step_width_mm": {k: q(v, 50) for k, v in widths.items()},
        "swing_clearance_mm": {k: {"median": q(v, 50), "p95": q(v, 95)} for k, v in lift.items()},
        "share_at_cap": round(float(np.mean(sat)), 4) if sat else None,
        "literature": lit,
        "literature_in_band": sum(int(v["in_band"]) for v in lit.values()),
        "back_deg": {x: {"mean": round(float(B[:, i].mean()), 1), "p5_95": [q(B[:, i], 5), q(B[:, i], 95)]}
                     for i, x in enumerate(["trunk_pitch"] + [f"spine_{i}" for i in range(1, 6)])},
        "back_shape_mm": {"dip_at_withers": round(1000 * float(np.median(np.concatenate(dips))), 1),
                          "rise_over_loin": round(1000 * float(np.median(np.concatenate(rises))), 1),
                          "band_dip": [1000 * x for x in shape["back_dip_at_withers_m"]["range"]],
                          "band_rise": [1000 * x for x in shape["back_rise_over_loin_m"]["range"]]},
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
