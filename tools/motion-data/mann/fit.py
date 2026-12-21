"""Does a clip fit the cat? Per clip, two answers by measurement.

    python tools/motion-data/mann/fit.py <clip.json ...> --out <dir> [--model <model.json>]

1. Cat bands: the replay check's rows (`exam.py`, unchanged) that are out of band, each with how far: the distance past
   the nearer band edge, in the row's unit and in band widths.
2. Can the 31-body plant follow the poses: replaying each frame's root and hinges through MuJoCo,
   - joint limits: frames with a hinge within 1 deg of its limit (per hinge; the share of frames with any);
   - paw reach: the planted paw's distance from the paw target the clip asked for (stance frames), p95 and max;
   - foot skate: per stance run, the planted paw's largest horizontal drift from where it touched down (median, max);
   - ground penetration: the deepest floor contact per frame (MuJoCo's contact distance after a position pass), for
     the paw shapes and for any other shape, and the share of frames where a non-paw shape touches the floor.
Verdict: the plant follows a clip when the paw reach p95 is <= 2 mm, the skate <= 3 mm (the slip band), the paw
penetration <= 3 mm and no other shape touches the floor; its bands are close when no row is more than one band
width out (a row with no value counts as far). A clip fits when both hold.
Writes `<dir>/fit.json` (everything) and `<dir>/fit.md` (one row per clip).
"""
import argparse, json, math, os, sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exam  # noqa: E402

LIM = math.radians(1.0)


def runs(x):
    return exam.runs(list(x))


def kinematics(ref, data):
    m, d = ref.m, ref.d
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    paw_bodies = {ref.body_of[ref.paw[leg][0]] for leg in exam.LEGS}
    F, names = data["frames"], data["hinges"]
    lo = np.array([ref.lo[n] for n in names]); hi = np.array([ref.hi[n] for n in names])
    H = np.array([f["hinges"] for f in F])
    at = (H <= lo + LIM) | (H >= hi - LIM)
    per = {n: round(float(at[:, i].mean()), 3) for i, n in enumerate(names) if at[:, i].any()}
    paws, pen_paw, pen_body, body_touch = [], [], [], []
    touched = {}
    for f in F:
        ref.set_root(np.array(f["root_pos"]), np.array(f["root_quat"]))
        for n, v in zip(names, f["hinges"]):
            ref.q[ref.qadr[n]] = v
        d.qpos[:] = ref.q
        mujoco.mj_fwdPosition(m, d)
        pp, pb, touch = 0.0, 0.0, False
        for c in d.contact[:d.ncon]:
            if floor not in (c.geom1, c.geom2):
                continue
            g = c.geom2 if c.geom1 == floor else c.geom1
            depth = max(0.0, -float(c.dist))
            if m.geom_bodyid[g] in paw_bodies:
                pp = max(pp, depth)
            else:
                pb = max(pb, depth); touch = touch or c.dist < 0.002
                if c.dist < 0.002:
                    bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))
                    touched[bn] = max(touched.get(bn, 0.0), depth)
        pen_paw.append(pp); pen_body.append(pb); body_touch.append(touch)
        paws.append([ref.paw_pos(leg) for leg in exam.LEGS])
    P = np.array(paws); T = np.array([f["paw_targets"] for f in F]); S = np.array([f["stance"] for f in F], bool)
    miss = np.linalg.norm(P - T, axis=2)[S] if S.any() else np.zeros(1)
    slip = []
    for j in range(4):
        for a, b in runs(S[:, j]):
            if b - a > 1:
                dd = P[a:b, j][:, [0, 2]] - P[a, j][[0, 2]]
                slip.append(float(np.hypot(dd[:, 0], dd[:, 1]).max()))
    top = sorted(per.items(), key=lambda kv: -kv[1])[:4]
    return {"limit_frames_any": round(float(at.any(1).mean()), 3), "limit_hinges": len(per), "limit_top": top,
            "reach_p95_mm": round(1000 * float(np.percentile(miss, 95)), 1), "reach_max_mm": round(1000 * float(miss.max()), 1),
            "skate_median_mm": round(1000 * float(np.median(slip)), 1) if slip else None,
            "skate_max_mm": round(1000 * float(max(slip)), 1) if slip else None,
            "pen_paw_max_mm": round(1000 * max(pen_paw), 1), "pen_body_max_mm": round(1000 * max(pen_body), 1),
            "body_touch_frames": round(float(np.mean(body_touch)), 3),
            "body_touch_bodies": {k: round(1000 * v, 1) for k, v in sorted(touched.items(), key=lambda kv: -kv[1])}}


def tile(data, cycles=4):
    """A one-period loop (the reference walk: phase 0 .. 1 - 1/n) repeated `cycles` times, moved on by its own
    travel each period, so the per-stride rows have whole strides to measure."""
    F = data["frames"]
    n = len(F)
    if "phase" not in F[0] or F[0]["phase"] != 0.0 or abs(F[-1]["phase"] - (n - 1) / n) > 1e-6:
        return data
    D = (np.array(F[-1]["root_pos"]) - np.array(F[0]["root_pos"])) * n / (n - 1)
    D[1] = 0.0
    out = []
    for c in range(cycles):
        for f in F:
            g = dict(f)
            g["root_pos"] = (np.array(f["root_pos"]) + c * D).tolist()
            for k in ("paw_targets", "paws"):
                g[k] = (np.array(f[k]) + c * D).tolist()
            g["phase"] = f["phase"] + c
            out.append(g)
    return {**data, "frames": out, "meta": {**data["meta"], "tiled_cycles": cycles}}


def excess(r):
    lo, hi = r["band"] if isinstance(r["band"], list) else (None, None)
    v = r["value"]
    if r["in_band"] or lo is None or not isinstance(v, (int, float)):
        return None, None
    e = v - hi if v > hi else v - lo
    return round(float(e), 3), round(float(e / max(hi - lo, 1e-9)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--skill", default="", help="skill for clips without meta.skill (the reference walk)")
    ap.add_argument("--model", default=os.environ.get("GPU_CAT_MODEL31", os.path.join(exam.ROOT, ".scratch", "gpu31",
                                                                                        "model.json")))
    a = ap.parse_args()
    exam._init(a.model)
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, "fit.json")
    res = {r["name"]: r for r in (json.load(open(outp)) if os.path.exists(outp) else [])}
    for p in a.clips:
        data = tile(json.load(open(p)))
        meta = data["meta"]
        name = meta.get("name") or os.path.splitext(os.path.basename(p))[0]
        meta.setdefault("name", name); meta.setdefault("skill", a.skill or "walk")
        meta.setdefault("seconds", round((len(data["frames"]) - 1) / meta["hz"], 3))
        ex = exam.check_data(data) if hasattr(exam, "check_data") else None
        if ex is None:
            tmp = os.path.join(a.out, "_clip.json"); json.dump(data, open(tmp, "w")); ex = exam.check(tmp); os.remove(tmp)
        out_rows = []
        for r in ex["table"]:
            e, w = excess(r)
            if not r["in_band"]:
                out_rows.append({"measure": r["measure"], "value": r["value"], "band": r["band"], "excess": e, "widths": w})
        res[name] = {"name": name, "skill": meta["skill"], "speed_mps": round(meta["speed_mps"], 3),
                     "seconds": meta["seconds"], "rows": ex["rows"], "rows_out": len(out_rows), "out": out_rows,
                     "kin": kinematics(exam._REF, data)}
        print(name, len(out_rows), "/", ex["rows"], res[name]["kin"]["limit_frames_any"], flush=True)
    rows = sorted(res.values(), key=lambda r: (r["skill"], r["speed_mps"]))
    for r in rows:
        k = r["kin"]
        r["follows"] = bool(k["reach_p95_mm"] <= 2 and (k["skate_max_mm"] or 0) <= 3 and k["pen_paw_max_mm"] <= 3
                            and k["body_touch_frames"] == 0)
        far = [x["measure"].split(",")[0] for x in r["out"] if x["widths"] is None or abs(x["widths"]) > 1]
        r["bands_close"], r["far"] = not far, far
        r["fits"] = r["follows"] and r["bands_close"]
    json.dump(rows, open(outp, "w"), indent=1)
    with open(os.path.join(a.out, "fit.md"), "w") as f:
        f.write("| clip | skill | m/s | rows out | worst rows (widths past band) | frames at a limit | hinges at limits "
                "(share of frames) | reach p95/max mm | skate med/max mm | penetration paw/body mm | body on floor | follows "
                "| bands close | fits |\n" + "|---" * 14 + "|\n")
        for r in rows:
            k = r["kin"]
            worst = sorted((x for x in r["out"] if x["widths"] is not None), key=lambda x: -abs(x["widths"]))[:3]
            ws = "; ".join(f"{x['measure'].split(',')[0]} {x['value']} ({x['widths']:+})" for x in worst)
            ns = [x["measure"].split(",")[0] for x in r["out"] if x["widths"] is None]
            if ns:
                ws += ("; " if ws else "") + ", ".join(ns)
            lt = ", ".join(f"{n} {v}" for n, v in k["limit_top"])
            f.write(f"| {r['name']} | {r['skill']} | {r['speed_mps']} | {r['rows_out']}/{r['rows']} | {ws} | "
                    f"{k['limit_frames_any']} | {lt} | {k['reach_p95_mm']}/{k['reach_max_mm']} | "
                    f"{k['skate_median_mm']}/{k['skate_max_mm']} | {k['pen_paw_max_mm']}/{k['pen_body_max_mm']} | "
                    f"{k['body_touch_frames']} {' '.join(k['body_touch_bodies'])} | {'yes' if r['follows'] else 'no'} | "
                    f"{'yes' if r['bands_close'] else 'no'} | {'yes' if r['fits'] else 'no'} |\n")


if __name__ == "__main__":
    main()
