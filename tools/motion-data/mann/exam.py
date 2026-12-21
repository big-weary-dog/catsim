"""Replay check of library clips: each clip's poses through `tools/gpu-learn/exam_measures.py`, judged against
the published bands for its skill.

    python tools/motion-data/mann/exam.py <library dir> [--skills walk,trot] [--jobs 1] [--model <model.json>]

Per clip, exam_measures runs unchanged with its env and policy swapped for a replay of the clip
(`tools/track/ref_exam.py`'s replay, one cat, the clip played once from its first frame; a paw is loaded while
the clip plants it). The measures it does not take come from the same poses per stride (LH touchdown to LH
touchdown): stride frequency and length, duty, swing time, stance slip, withers and head bob, head pitch and
spine pitch peak to peak, the girdle heights, the trot's diagonal sync and the gallop's pair separations; for
stand, the quiet-stance heights and joint angles.

Bands (`assets/reference/cat-reference.json` checks): walk rows as `ref_exam.py`'s table, with the stride
frequency and length bands (published at 0.6 m/s) moved to the clip's speed along the reference's cadence law
(f = 1.85 v^0.59, so f x (v/0.6)^0.59 and length x (v/0.6)^0.41); trot, canter and gallop rows from their
checks; stand rows from the quiet-stance checks; pace has no published cat band, so only the gait-free rows
(slip, step width) count. A clip is in band when every row is.

Writes `<library>/exam/<name>.json` per clip and `<library>/exam.json` (every clip's rows and verdict) and
`<library>/exam.md` (one line per clip).
"""

import argparse
import glob
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "track"))
sys.path.insert(0, os.path.join(ROOT, "tools", "gpu-learn"))
import ref_exam  # noqa: E402
import walkref  # noqa: E402

REF = json.load(open(os.path.join(ROOT, "assets", "reference", "cat-reference.json")))
CHK = {c["id"]: c for c in REF["checks"]}
LEGS = walkref.LEGS


class ClipPlayer(ref_exam.Player):
    """A clip's poses at control step k (held at its last frame after the end)."""

    def __init__(self, ref, data):
        self.ref, self.data = ref, data
        self.F = data["frames"]
        self.n = len(self.F)

    def set(self, k):
        f = self.F[min(k, self.n - 1)]
        r = self.ref
        r.set_root(np.array(f["root_pos"]), np.array(f["root_quat"]))
        for name, v in zip(self.data["hinges"], f["hinges"]):
            r.q[r.qadr[name]] = v
        r.fk()
        return f


class ClipReplay(ref_exam.Replay):
    """ref_exam's replay, one cat from frame 0, with the gait table exam_measures asks for (`Envs.gait`):
    the clip's stride frequency and duties, so its re-tap line is one of the clip's swings."""

    def __init__(self, player, n, info_src):
        super().__init__(player, n, info_src)
        self.start = [0] * n

    def gait(self):
        m = self.p.data["meta"]
        hz = m.get("stride_hz") or 1.0
        S = np.array([f["stance"] for f in self.p.F], float)
        duty = S.mean(0)
        row = [hz, 0.25, 0.75, 0.0, 0.5, *duty]
        # A swing shorter than a third of the clip's is a re-tap (exam_measures uses the gait table's whole swing).
        row[5:] = [1 - (1 - d) / 3 for d in duty]
        return np.array([row] * self.n, np.float32)


def runs(x):
    out, t = [], 0
    while t < len(x):
        if x[t]:
            e = t
            while e < len(x) and x[e]:
                e += 1
            out.append((t, e))
            t = e
        else:
            t += 1
    return out


def measures(player, ref, data):
    F, meta = data["frames"], data["meta"]
    n = len(F)
    dt = 1 / meta["hz"]
    paws, pel, wit, head, nose, hipy, shoy, spine, ang = [], [], [], [], [], [], [], [], []
    for k in range(n):
        player.set(k)
        paws.append([ref.paw_pos(leg) for leg in LEGS])
        pel.append(ref.pos("pelvis")[1])
        wit.append(0.5 * (ref.pos("scapula_l")[1] + ref.pos("scapula_r")[1]))
        head.append(ref.pos("head")[1])
        nose.append(ref.nose_down())
        hipy.append(0.5 * (ref.pos("femur_l")[1] + ref.pos("femur_r")[1]))
        shoy.append(0.5 * (ref.pos("humerus_l")[1] + ref.pos("humerus_r")[1]))
        q0, q1 = ref.rot("pelvis"), ref.rot("thorax_2")
        # The back's bend: thorax_2's pitch against the pelvis's, about the pelvis's own right axis.
        w = walkref.qrot(np.array([q0[0], -q0[1], -q0[2], -q0[3]]), walkref.qrot(q1, np.array([0, 0, -1.0])))
        spine.append(math.degrees(math.atan2(w[1], -w[2])))
        ang.append({leg: ref.angles(leg) for leg in LEGS})
    paws = np.array(paws)
    st = np.array([f["stance"] for f in F])
    v = meta["speed_mps"]
    out = {"speed_mps": v, "frames": n}
    # Slip: per stance run (cut ones too), the paw's largest horizontal distance from where it touched down.
    slip = []
    for j in range(4):
        for a, b in runs(st[:, j]):
            if b - a > 1:
                d = paws[a:b, j][:, [0, 2]] - paws[a, j][[0, 2]]
                slip.append(float(np.hypot(d[:, 0], d[:, 1]).max()))
    out["slip_max_m"] = round(max(slip), 4) if slip else None
    lh = [a for a, b in runs(st[:, 2]) if a > 0]
    strides = [(a, b) for a, b in zip(lh, lh[1:])]
    out["strides"] = len(strides)
    if strides:
        T = np.array([b - a for a, b in strides]) * dt
        out["stride_hz"] = round(float(np.median(1 / T)), 3)
        out["stride_length_m"] = round(float(v / out["stride_hz"]), 3)
        duty = np.array([st[a:b].mean(0) for a, b in strides]).mean(0)
        out["duty"] = dict(zip(LEGS, duty.round(3).tolist()))
        out["swing_s"] = {"fore": round(float((1 - duty[:2].mean()) / out["stride_hz"]), 3),
                          "hind": round(float((1 - duty[2:].mean()) / out["stride_hz"]), 3)}

        def pp(x):
            x = np.array(x)
            r = []
            for a, b in strides:
                y = x[a:b + 1] - np.linspace(x[a], x[min(b, n - 1)], b + 1 - a)
                r.append(float(np.ptp(y)))
            return round(float(np.median(r)), 4)

        out["pelvis_bob_pp_m"] = pp(pel)
        out["withers_bob_pp_m"] = pp(wit)
        out["head_vertical_pp_m"] = pp(head)
        out["head_pitch_pp_deg"] = pp(nose)
        out["spine_pitch_pp_deg"] = pp(spine)
        # Touchdown phases in each LH stride (circular, mod 1).
        tds = {j: [a for a, b in runs(st[:, j]) if a > 0] for j in range(4)}
        ph = {leg: [] for leg in LEGS}
        for a, b in strides:
            for j, leg in enumerate(LEGS):
                ph[leg] += [((t - a) / (b - a)) % 1 for t in tds[j] if a - (b - a) / 4 <= t < b - (b - a) / 4]
        cm = lambda x: (round(float(np.arctan2(np.mean(np.sin(2 * np.pi * np.array(x))),
                                                np.mean(np.cos(2 * np.pi * np.array(x)))) / (2 * np.pi) % 1), 3)
                        if x else None)
        out["phase"] = {leg: cm(ph[leg]) for leg in LEGS}
        circ = lambda x: None if x is None else round(min(x % 1, 1 - x % 1), 3)
        p = out["phase"]
        out["trot_diagonal_sync"] = max(circ(p["RF"]), circ((p["LF"] or 0) - (p["RH"] or 0))) \
            if None not in (p["RF"], p["LF"], p["RH"]) else None
        out["hind_sep"] = circ(p["RH"]) if p["RH"] is not None else None
        out["fore_sep"] = circ(p["RF"] - p["LF"]) if None not in (p["RF"], p["LF"]) else None
    out["hip_height_m"] = round(float(np.mean(hipy)), 4)
    out["shoulder_joint_height_m"] = round(float(np.mean(shoy)), 4)
    out["withers_height_m"] = round(float(np.mean(wit)), 4)
    out["nose_down_deg"] = round(float(np.median(nose)), 1)
    A = {leg: np.array([a[leg] for a in ang]) for leg in LEGS}
    out["stance_angles_deg"] = {"elbow": round(float(np.median(np.r_[A["LF"][:, 2], A["RF"][:, 2]])), 1),
                                "stifle": round(float(np.median(np.r_[A["LH"][:, 1], A["RH"][:, 1]])), 1),
                                "hock": round(float(np.median(np.r_[A["LH"][:, 2], A["RH"][:, 2]])), 1)}
    return out


def mm(x):
    return None if x is None else round(1000 * x, 1)


def rows_for(skill, em, ex):
    rows = []

    def row(name, value, lo, hi, src):
        rows.append({"measure": name, "value": value, "band": [round(lo, 4), round(hi, 4)],
                     "in_band": bool(value is not None and lo <= value <= hi), "source": src})

    def c(i):
        return CHK[i]["min"], CHK[i]["max"]

    sw = REF["gaits"]["walk"]["step_width_m"]
    slip = ex["slip_max_m"]
    row("stance slip, m", slip, *c("foot_slip_stance"), "foot_slip_stance")
    v = ex["speed_mps"]
    if skill in ("walk", "pace"):
        row("step width fore, mm (exam)", em["step_width_mm"]["fore"], 1000 * sw["fore"][0], 1000 * sw["fore"][1],
            "gaits.walk.step_width_m")
        row("step width hind, mm (exam)", em["step_width_mm"]["hind"], 1000 * sw["hind"][0], 1000 * sw["hind"][1],
            "gaits.walk.step_width_m")
    if skill == "walk":
        lit = em["literature"]
        ph = lit["footfall_order"]["phase_LF_RH_RF"]
        rows.append({"measure": "footfall order LH LF RH RF (phases LF/RH/RF)", "value": ph, "band": "0 < LF < RH < RF < 1",
                     "in_band": bool(lit["footfall_order"]["in_band"]), "source": "gaits.walk.sequence"})
        row("LF touchdown phase", ph[0], *c("walk_LF_phase"), "walk_LF_phase")
        row("RH touchdown phase", ph[1], *c("walk_RH_phase"), "walk_RH_phase")
        k = (max(v, 0.05) / 0.6)
        lo, hi = c("walk_frequency_at_0.6")
        row("stride frequency, Hz (band at this speed)", ex.get("stride_hz"), lo * k ** 0.59, hi * k ** 0.59,
            "walk_frequency_at_0.6 x (v/0.6)^0.59")
        lo, hi = c("walk_stride_length_at_0.6")
        row("stride length, m (band at this speed)", ex.get("stride_length_m"), lo * k ** 0.41, hi * k ** 0.41,
            "walk_stride_length_at_0.6 x (v/0.6)^0.41")
        d = ex.get("duty") or {}
        row("hind duty", d.get("LH"), *c("walk_duty_hind"), "walk_duty_hind")
        row("fore - hind duty", round(d["LF"] - d["LH"], 3) if d else None, *c("walk_duty_fore_minus_hind"),
            "walk_duty_fore_minus_hind")
        row("swing, fore, s", (ex.get("swing_s") or {}).get("fore"), *c("walk_swing_s"), "walk_swing_s")
        lo, hi = c("walk_paw_clearance")
        row("swing clearance fore, mm (exam)", em["swing_clearance_mm"]["fore"]["median"], 1000 * lo, 1000 * hi,
            "walk_paw_clearance")
        row("swing clearance hind, mm (exam)", em["swing_clearance_mm"]["hind"]["median"], 1000 * lo, 1000 * hi,
            "walk_paw_clearance")
        lo, hi = c("walk_com_bob_pp")
        row("pelvis bob, mm (exam)", lit["pelvis_bob_mm"]["value"], 1000 * lo, 1000 * hi, "walk_com_bob_pp")
        lo, hi = c("walk_shoulder_bob_pp")
        row("withers bob, mm", mm(ex.get("withers_bob_pp_m")), 1000 * lo, 1000 * hi, "walk_shoulder_bob_pp")
        lo, hi = c("walk_head_vertical_pp")
        row("head vertical, mm", mm(ex.get("head_vertical_pp_m")), 1000 * lo, 1000 * hi,
            "walk_head_vertical_pp")
        row("head pitch p-p, deg", ex.get("head_pitch_pp_deg"), *c("walk_head_pitch_pp"), "walk_head_pitch_pp")
        cd = REF["gaits"]["walk"]["head"]["carriage_nose_down_deg"]
        row("nose-down, deg (exam median)", em["head_nose_down_deg"]["median"], cd[0], cd[1],
            "gaits.walk.head.carriage_nose_down_deg")
        row("spine pitch p-p, deg", ex.get("spine_pitch_pp_deg"), *c("walk_spine_pitch_pp"), "walk_spine_pitch_pp")
    if skill == "trot":
        d = ex.get("duty") or {}
        row("duty (mean of four)", round(float(np.mean(list(d.values()))), 3) if d else None, *c("trot_duty"),
            "trot_duty")
        row("diagonal sync, of a stride", ex.get("trot_diagonal_sync"), *c("trot_diagonal_sync"), "trot_diagonal_sync")
        row("stride frequency, Hz", ex.get("stride_hz"), *c("trot_frequency"), "trot_frequency")
        cv = REF["gaits"]["trot"]["com_vertical_pp_m"]
        row("pelvis bob, m", ex.get("pelvis_bob_pp_m"), cv[0], cv[1], "gaits.trot.com_vertical_pp_m")
    if skill in ("canter", "gallop"):
        d = ex.get("duty") or {}
        row("duty (mean of four)", round(float(np.mean(list(d.values()))), 3) if d else None, *c("gallop_duty"),
            "gallop_duty")
        row("stride frequency, Hz", ex.get("stride_hz"), *c("gallop_frequency"), "gallop_frequency")
        row("hind pair separation, of a stride", ex.get("hind_sep"), *c("gallop_hind_sep"), "gallop_hind_sep")
        row("fore pair separation, of a stride", ex.get("fore_sep"), *c("gallop_fore_sep"), "gallop_fore_sep")
        row("pelvis bob, m", ex.get("pelvis_bob_pp_m"), *c("gallop_com_bob_pp"), "gallop_com_bob_pp")
        row("spine pitch p-p, deg", ex.get("spine_pitch_pp_deg"), *c("gallop_spine_pitch_pp"), "gallop_spine_pitch_pp")
    if skill == "stand":
        row("hip height, m", ex["hip_height_m"], *c("stance_hip_height"), "stance_hip_height")
        row("shoulder joint height, m", ex["shoulder_joint_height_m"], *c("stance_shoulder_joint_height"),
            "stance_shoulder_joint_height")
        a = ex["stance_angles_deg"]
        row("elbow, deg", a["elbow"], *c("stance_elbow_deg"), "stance_elbow_deg")
        row("stifle, deg", a["stifle"], *c("stance_stifle_deg"), "stance_stifle_deg")
        row("hock, deg", a["hock"], *c("stance_hock_deg"), "stance_hock_deg")
    return rows


_REF = None
_MODEL = None


def _init(model):
    global _REF, _MODEL
    _REF, _MODEL = walkref.Ref(model), model


def check(path):
    data = json.load(open(path))
    ref = _REF
    player = ClipPlayer(ref, data)
    ref_exam.Replay = ClipReplay
    n = len(data["frames"])
    em = ref_exam.exam_measures(player, ref, _MODEL, n=1, seconds=(n - 1) / data["meta"]["hz"])
    ex = measures(player, ref, data)
    rows = rows_for(data["meta"]["skill"], em, ex)
    return {"name": data["meta"]["name"], "skill": data["meta"]["skill"], "speed_mps": data["meta"]["speed_mps"],
            "seconds": data["meta"]["seconds"], "in_band": all(r["in_band"] for r in rows),
            "rows_in_band": sum(r["in_band"] for r in rows), "rows": len(rows), "table": rows,
            "exam_measures": em, "extra": ex}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("library")
    ap.add_argument("--skills", default="")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--model", default=os.environ.get("GPU_CAT_MODEL31", os.path.join(ROOT, ".scratch", "gpu31",
                                                                                         "model.json")))
    a = ap.parse_args()
    skills = set(a.skills.split(",")) if a.skills else None
    paths = sorted(p for p in glob.glob(os.path.join(a.library, "*", "*.json"))
                   if os.path.basename(os.path.dirname(p)) != "exam"
                   and (skills is None or os.path.basename(os.path.dirname(p)) in skills))
    od = os.path.join(a.library, "exam")
    os.makedirs(od, exist_ok=True)
    allp = os.path.join(a.library, "exam.json")
    results = {r["name"]: r for r in (json.load(open(allp))["clips"] if os.path.exists(allp) else [])}
    # Serial by default: a 12-worker pool hung (every worker idle) on a full run; one clip takes under a second.
    if a.jobs > 1:
        pool = Pool(a.jobs, initializer=_init, initargs=(a.model,))
        it = pool.imap_unordered(check, paths)
    else:
        _init(a.model)
        pool, it = None, map(check, paths)
    for r in it:
        json.dump(r, open(os.path.join(od, r["name"] + ".json"), "w"), indent=1)
        results[r["name"]] = {k: r[k] for k in ("name", "skill", "speed_mps", "seconds", "in_band",
                                                "rows_in_band", "rows")}
        results[r["name"]]["failed"] = [x["measure"] for x in r["table"] if not x["in_band"]]
    if pool is not None:
        pool.close()
    clips = sorted(results.values(), key=lambda x: x["name"])
    json.dump({"clips": clips}, open(allp, "w"), indent=1)
    with open(os.path.join(a.library, "exam.md"), "w") as f:
        f.write("| clip | skill | m/s | s | rows in band | in band | out of band |\n|---|---|---|---|---|---|---|\n")
        for c in clips:
            f.write(f"| {c['name']} | {c['skill']} | {c['speed_mps']} | {c['seconds']} | {c['rows_in_band']}/{c['rows']} "
                    f"| {'yes' if c['in_band'] else 'no'} | {'; '.join(c['failed'])} |\n")
    by = {}
    for c in clips:
        b = by.setdefault(c["skill"], [0, 0])
        b[0] += c["in_band"]
        b[1] += 1
    print(json.dumps({"in_band_by_skill": {k: f"{v[0]}/{v[1]}" for k, v in by.items()}}))


if __name__ == "__main__":
    main()
