"""The reference stride (`walkref.py`'s JSON) judged kinematically, against the published bands.

1. The exam's own measures: `tools/gpu-learn/exam_measures.py` runs unchanged, with its env and policy swapped
   for `Replay`, which plays the stride from several start phases (a paw is loaded, 0.3 body weights, while the
   reference plants it). Footfall order and phases, step width, swing clearance, pelvis bob, head rate and
   nose-down carriage and the back's shape come from there.
2. What those measures leave out, from the same replayed poses: stride frequency and length, duty, swing time,
   register, stance slip, peak paw height, withers and head bob, head pitch and spine flex peak to peak, girdle
   heights, and each joint's share of frames inside its published curve's band (mean +- sd).
3. A pose tape (`--tape`) for the game's `tape-side` and `tape-34` scenes.

    python tools/track/ref_exam.py tools/track/walk-ref.json --model <model.json> --out <dir> [--tape-s 10]

Writes <out>/exam.json and <out>/exam.md (a table: measure, reference, band, in band) and <out>/ref-tape.json.
"""

import argparse
import contextlib
import io
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "gpu-learn"))
import walkref  # noqa: E402

LOAD = 0.3  # body weights on a planted paw in the replay (the exam's line is 0.05)


class Player:
    """Poses of the stride at any control step: frame k % FRAMES, moved forward a stride per cycle."""

    def __init__(self, ref, data):
        self.ref, self.data = ref, data
        self.F = data["frames"]
        self.n = len(self.F)
        self.L = data["meta"]["stride_length_m"]

    def set(self, k):
        f = self.F[k % self.n]
        r = self.ref
        p = np.array(f["root_pos"])
        p[2] -= self.L * (k // self.n)
        r.set_root(p, np.array(f["root_quat"]))
        for name, v in zip(self.data["hinges"], f["hinges"]):
            r.q[r.qadr[name]] = v
        r.fk()
        return f

    def pose(self):
        """(links, 7): origin and rotation x y z w, as the env's `pose`."""
        r = self.ref
        b = r.body_of
        return np.concatenate([r.d.xpos[b], r.d.xquat[b][:, 1:], r.d.xquat[b][:, :1]], 1)


class Replay:
    """exam_measures' env: n cats replaying the stride, each from its own start frame."""

    def __init__(self, player, n, info_src):
        self.p = player
        self.n = n
        self.start = [(i * 7) % player.n for i in range(n)]
        self.k = 0
        self.info = info_src
        nh = len(info_src["hinges"])
        self.no, self.na = 10 + 2 * nh + 4 + 2 + nh + 1 + 2 + nh, 2 * nh
        self.nh = nh

    def speed(self, v):
        pass

    def _obs(self):
        o = np.zeros((self.n, self.no), np.float32)
        for i, s in enumerate(self.start):
            f = self.p.F[(s + self.k) % self.p.n]
            o[i, 10 + 2 * self.nh:14 + 2 * self.nh] = [LOAD if x else 0.0 for x in f["stance"]]
        return o

    def reset(self):
        self.k = 0
        return self._obs()

    def pose(self):
        out = []
        for s in self.start:
            self.p.set(s + self.k)
            out.append(self.p.pose())
        return np.array(out, np.float32)

    def step(self, act):
        self.k += 1
        terms = np.zeros((self.n, len(self.info["terms"])), np.float32)
        return self._obs(), terms, np.zeros((self.n, 2), np.float32)

    def close(self):
        pass


def env_info(ref):
    """The Rust env's `info` as exam_measures reads it, from the model."""
    L = ref.links
    paws = [None] * len(L)
    for p in ref.spec["paws"]:
        r = next(s["radius"] for s in L[p["link"]]["shapes"] if s["paw"] is not None)
        paws[p["link"]] = [*p["paw"], r]
    return {"names": [l["name"] for l in L], "hinges": ref.names, "trunk": [ref.spec.get("rear", 0),
                                                                          ref.spec.get("front", 1)],
            "paw_links": [p["link"] for p in ref.spec["paws"]], "paws": paws, "dt": 1 / walkref.HZ,
            "terms": ["saturated"]}


def exam_measures(player, ref, model, n=4, seconds=30.0):
    import exam_measures as em

    info = env_info(ref)

    class Net:
        def __init__(self, no, na):
            self.na = na

        def eval(self):
            pass

        def dist(self, obs):
            return type("D", (), {"mean": torch.zeros(obs.shape[0], self.na)})()

    em.Envs = lambda n_, threads, seed, extra=(): Replay(player, n_, info)
    em.ActorCritic = Net
    em.load_net = lambda net, sd: None
    em.torch = type("T", (), {"load": staticmethod(lambda *a, **k: {"stage": {"speed": player.data["meta"]["speed_mps"]},
                                                                    "net": {}, "it": "reference"}),
                              "tensor": staticmethod(torch.tensor), "no_grad": staticmethod(torch.no_grad),
                              "cat": staticmethod(torch.cat)})
    argv = sys.argv
    sys.argv = ["exam_measures.py", "reference", "--envs", str(n), "--seconds", str(seconds), "--model", model]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            em.main()
    finally:
        sys.argv = argv
    return json.loads(buf.getvalue().strip().splitlines()[-1])


def extra_measures(player, ref, data):
    """The measures exam_measures does not take, over one stride (it repeats exactly)."""
    meta, F = data["meta"], data["frames"]
    n = len(F)
    dt = 1 / walkref.HZ
    legs = walkref.LEGS
    P, paws, pel, wit, head, nose, hipy, shoy, spine = [], [], [], [], [], [], [], [], []
    for k in range(2 * n):  # two strides, for stance runs across the seam
        player.set(k)
        paws.append([ref.paw_pos(l) for l in legs])
        pel.append(ref.pos("pelvis")[1])
        wit.append(ref.pos("thorax_2")[1])
        head.append(ref.pos("head")[1])
        nose.append(ref.nose_down())
        hipy.append(ref.pos("femur_l")[1])
        shoy.append(ref.pos("humerus_l")[1])
        q0, q1 = ref.rot("pelvis"), ref.rot("thorax_2")
        spine.append(math.degrees(2 * math.atan2(q1[1], q1[0]) - 2 * math.atan2(q0[1], q0[0])))
    paws = np.array(paws)
    st = np.array([f["stance"] for f in F] * 2)
    out = {}
    duty = st[:n].mean(0)
    out["duty"] = dict(zip(legs, duty.round(3).tolist()))
    out["stride_hz"] = meta["stride_hz"]
    out["stride_length_m"] = meta["stride_length_m"]
    out["swing_s"] = {k: round((1 - duty[i]) / meta["stride_hz"], 3) for k, i in (("fore", 0), ("hind", 2))}
    # Slip: per stance run, the paw's largest horizontal distance from where it touched down.
    slip = []
    for j in range(4):
        k = 0
        while k < 2 * n - 1:
            if st[k, j] and (k == 0 or not st[k - 1, j]):
                e = k
                while e < 2 * n and st[e, j]:
                    e += 1
                if e < 2 * n:
                    d = paws[k:e, j, [0, 2]] - paws[k, j, [0, 2]]
                    slip.append(float(np.hypot(d[:, 0], d[:, 1]).max()))
                k = e
            else:
                k += 1
    out["slip_max_m"] = round(max(slip), 5)
    r = np.array([ref.paw_r[l] for l in legs])
    out["peak_paw_height_m"] = {"fore": round(float((paws[:n, :2, 1] - r[:2]).max()), 4),
                                "hind": round(float((paws[:n, 2:, 1] - r[2:]).max()), 4)}
    # Register: the hind print's fore-aft position minus the same side's fore print's before it, of a stride.
    tds = {j: [k for k in range(1, 2 * n) if st[k, j] and not st[k - 1, j]] for j in range(4)}
    lf = tds[0][0]
    lh = min(k for k in tds[2] if k >= lf)
    out["register_frac"] = round(float(-(paws[lh, 2, 2] - paws[lf, 0, 2]) / meta["stride_length_m"]), 3)
    pp = lambda x: round(float(np.ptp(np.array(x[:n]))), 4)
    out["pelvis_bob_pp_m"] = pp(pel)
    out["withers_bob_pp_m"] = pp(wit)
    out["head_vertical_pp_m"] = pp(head)
    out["head_pitch_pp_deg"] = pp(nose)
    out["nose_down_deg"] = round(float(np.mean(nose[:n])), 2)
    out["spine_pitch_pp_deg"] = pp(spine)
    out["hip_height_m"] = round(float(np.mean(hipy[:n])), 4)
    out["shoulder_joint_height_m"] = round(float(np.mean(shoy[:n])), 4)
    out["step_width_m"] = {"fore": round(float(np.abs(paws[:n, 0, 0] - paws[:n, 1, 0]).mean()), 4),
                           "hind": round(float(np.abs(paws[:n, 2, 0] - paws[:n, 3, 0]).mean()), 4)}
    # Joints against their curves' bands (mean +- sd), the left legs (the right are their mirror).
    joints = {}
    for leg in ("LF", "LH"):
        for name in walkref.CURVES[leg[1]]:
            a = np.array([f["angles"][leg][name] for f in F])
            m = np.array([f["curves"][leg][name][0] for f in F])
            s = np.array([f["curves"][leg][name][1] for f in F])
            z = (a - m) / s
            joints[name] = {"in_band_share": round(float((np.abs(z) <= 1).mean()), 2),
                            "within_2sd_share": round(float((np.abs(z) <= 2).mean()), 2),
                            "worst_sd": round(float(np.abs(z).max()), 2),
                            "range": [round(float(a.min()), 1), round(float(a.max()), 1)],
                            "published_range": [round(float(m.min()), 1), round(float(m.max()), 1)]}
    out["joints"] = joints
    return out


def table(em, ex, ref_json):
    chk = {c["id"]: c for c in ref_json["checks"]}
    w = ref_json["gaits"]["walk"]
    rows = []

    def row(name, value, lo, hi, src):
        ok = bool(value is not None and lo <= value <= hi)
        rows.append({"measure": name, "reference": value, "band": [lo, hi], "in_band": ok, "source": src})

    def c(id_):
        return chk[id_]["min"], chk[id_]["max"]

    lit = em["literature"]
    ph = lit["footfall_order"]["phase_LF_RH_RF"]
    rows.append({"measure": "footfall order LH LF RH RF (phases LF/RH/RF)", "reference": ph, "band": "0 < LF < RH < RF < 1",
                 "in_band": bool(lit["footfall_order"]["in_band"]), "source": "gaits.walk.sequence"})
    row("LF touchdown phase", ph[0], *c("walk_LF_phase"), "walk_LF_phase")
    row("RH touchdown phase", ph[1], *c("walk_RH_phase"), "walk_RH_phase")
    row("stride frequency, Hz", round(ex["stride_hz"], 3), *c("walk_frequency_at_0.6"), "walk_frequency_at_0.6")
    row("stride length, m", round(ex["stride_length_m"], 3), *c("walk_stride_length_at_0.6"), "walk_stride_length_at_0.6")
    row("hind duty", ex["duty"]["LH"], *c("walk_duty_hind"), "walk_duty_hind")
    row("fore - hind duty", round(ex["duty"]["LF"] - ex["duty"]["LH"], 3), *c("walk_duty_fore_minus_hind"),
        "walk_duty_fore_minus_hind")
    row("swing, fore, s", ex["swing_s"]["fore"], *c("walk_swing_s"), "walk_swing_s")
    sw = w["step_width_m"]
    row("step width fore, mm (exam)", em["step_width_mm"]["fore"], 1000 * sw["fore"][0], 1000 * sw["fore"][1],
        "gaits.walk.step_width_m")
    row("step width hind, mm (exam)", em["step_width_mm"]["hind"], 1000 * sw["hind"][0], 1000 * sw["hind"][1],
        "gaits.walk.step_width_m")
    row("register, of a stride", ex["register_frac"], *c("walk_register"), "walk_register")
    row("stance slip, m", ex["slip_max_m"], *c("foot_slip_stance"), "foot_slip_stance")
    lo, hi = c("walk_paw_clearance")
    row("swing clearance fore, mm (exam)", em["swing_clearance_mm"]["fore"]["median"], 1000 * lo, 1000 * hi,
        "walk_paw_clearance")
    row("swing clearance hind, mm (exam)", em["swing_clearance_mm"]["hind"]["median"], 1000 * lo, 1000 * hi,
        "walk_paw_clearance")
    lo, hi = c("walk_com_bob_pp")
    row("pelvis bob, mm (exam)", lit["pelvis_bob_mm"]["value"], 1000 * lo, 1000 * hi, "walk_com_bob_pp")
    lo, hi = c("walk_shoulder_bob_pp")
    row("withers bob, mm", round(1000 * ex["withers_bob_pp_m"], 1), 1000 * lo, 1000 * hi, "walk_shoulder_bob_pp")
    lo, hi = c("walk_head_vertical_pp")
    row("head vertical, mm", round(1000 * ex["head_vertical_pp_m"], 1), 1000 * lo, 1000 * hi, "walk_head_vertical_pp")
    row("head pitch p-p, deg", round(ex["head_pitch_pp_deg"], 2), *c("walk_head_pitch_pp"), "walk_head_pitch_pp")
    cd = w["head"]["carriage_nose_down_deg"]
    row("nose-down, deg (exam median)", em["head_nose_down_deg"]["median"], cd[0], cd[1],
        "gaits.walk.head.carriage_nose_down_deg")
    row("head pitch rate p90, deg/s (exam)", em["head_rate_deg_s"]["pitch"]["p90"], 0, 50, "Zubair2016 (gpu_env HEAD_RATE_MAX)")
    row("spine flex p-p, deg", round(ex["spine_pitch_pp_deg"], 2), *c("walk_spine_pitch_pp"), "walk_spine_pitch_pp")
    hs = chk.get("stance_hip_height"), chk.get("stance_shoulder_joint_height")
    if hs[0]:
        row("hip height (walk mean), m", ex["hip_height_m"], hs[0]["min"], hs[0]["max"], "stance_hip_height")
    if hs[1]:
        row("shoulder joint height (walk mean), m", ex["shoulder_joint_height_m"], hs[1]["min"], hs[1]["max"],
            "stance_shoulder_joint_height")
    for name, j in ex["joints"].items():
        rows.append({"measure": f"{name} in its curve's band (mean +- sd), share of the stride",
                     "reference": j["in_band_share"], "band": "1.0", "in_band": bool(j["in_band_share"] >= 0.9),
                     "source": f"cat-gait-angles walk {name}; within 2 sd {j['within_2sd_share']}, worst "
                               f"{j['worst_sd']} sd, range {j['range']} vs {j['published_range']}"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--model", default=os.environ.get("GPU_CAT_MODEL31", os.path.join(ROOT, ".scratch", "gpu31",
                                                                                         "model.json")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tape-s", type=float, default=10.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = json.load(open(a.ref))
    ref = walkref.Ref(a.model)
    player = Player(ref, data)
    em = exam_measures(player, ref, a.model)
    ex = extra_measures(player, ref, data)
    ref_json = json.load(open(os.path.join(ROOT, "assets", "reference", "cat-reference.json")))
    rows = table(em, ex, ref_json)
    json.dump({"exam_measures": em, "extra": ex, "table": rows}, open(os.path.join(a.out, "exam.json"), "w"), indent=1)
    with open(os.path.join(a.out, "exam.md"), "w") as f:
        f.write("| measure | reference stride | published band | in band | source |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['measure']} | {r['reference']} | {r['band']} | {'yes' if r['in_band'] else 'NO'} | "
                    f"{r['source']} |\n")
    # The tape: every third control step (20 fps), as play.py writes them.
    frames = []
    for k in range(0, int(a.tape_s * walkref.HZ), 3):
        player.set(k)
        frames.append(player.pose().tolist())
    json.dump({"dt": 3 / walkref.HZ, "goals": [], "frames": frames}, open(os.path.join(a.out, "ref-tape.json"), "w"))
    print(open(os.path.join(a.out, "exam.md")).read())
    print(json.dumps({"in_band": sum(r["in_band"] for r in rows), "of": len(rows)}))


if __name__ == "__main__":
    main()
