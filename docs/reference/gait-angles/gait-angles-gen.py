"""Builds assets/reference/cat-gait-angles.json and the comparison plots from sources.json.

Usage: python3 docs/reference/gait-angles/gait-angles-gen.py assets/reference/cat-gait-angles.json [plot-dir]

sources.json holds every source's curves (see extract.py, which builds it from the papers
and data files). This script only combines them, so it needs nothing but python3 and its
output is byte-for-byte reproducible (tests/gait_angles.rs checks that). With plot-dir it
also writes one SVG per gait comparing the sources with the combined band.

Confidence: M = one measured source's own mean and SD; D = combined from several measured
or digitised sources; E = estimate (time-warped, offset-aligned or no curve found).
"""
import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
N = 51
GRID = [i / (N - 1) for i in range(N)]

# Trot timing used to warp walk curves for joints with no trot recording [E]: the middle of the
# reference trot duty range (0.34-0.56, cat-reference.json gaits.trot) and close to Halbertsma's
# Fig. 3D stride (0.56) and Fig. 4D (about 0.5).
TROT_DUTY = 0.50

EXTRA_SOURCES = {
    "CatReference": "assets/reference/cat-reference.json (rest_pose.joints_deg.neck_atlanto_occipital: head carried "
                    "10-30 deg nose-down while walking, Zubair2016; gaits.trot.duty_factor)",
    "Rivers2014": "Rivers TJ, Sirota MG, Guttentag AI, Ogorodnikov DA, Shah NA, Beloozerova IN (2014) Gaze shifts and "
                  "fixations dominate gaze behavior of walking cats. Neuroscience 275:477-499. PMC4169884 (head pitch "
                  "and roll only as figures, Fig. 4C-D; walking 0.55-0.59 m/s; text gives no amplitudes)",
}

CONVENTIONS = {
    "phase": "fraction of that limb's stride, 0 = its touchdown, 51 points every 0.02 (first and last both touchdown). "
             "Place the limbs with cat-reference.json gaits.<gait>.footfall_phase. Trunk and head curves are phased on a "
             "hindlimb touchdown",
    "angle": "degrees; included joint angle, 180 = straight, smaller = flexed (as cat-reference.json rest_pose). "
             "carpus, mcp and mtp: > 180 = dorsiflexed (hyperextended, toes bent up)",
    "scapula": "tilt of the shoulder-joint -> dorsal-scapula line from vertical in the sagittal plane, + = dorsal border "
               "behind the glenoid (cat-reference.json scapula_spine_from_vertical; midstance 15-25)",
    "hip": "included angle between the pelvis line (iliac crest -> hip joint) and the femur",
    "trunk_pitch": "pelvis pitch about its stride mean, + = nose-up",
    "trunk_roll": "roll about the trunk's long axis, + = left side down",
    "head_pitch": "head pitch from horizontal, - = nose-down",
    "band": "lo/hi = mean -+ sd. sd combines the sources' own cycle-to-cycle SD (root-mean-square) with the spread "
            "between sources (their SD about the mean), so it covers cats, speeds and marker sets",
}

LIMB = {"scapula": "fore", "shoulder": "fore", "elbow": "fore", "carpus": "fore", "mcp": "fore",
        "hip": "hind", "knee": "hind", "ankle": "hind", "mtp": "hind",
        "trunk_pitch": "trunk", "trunk_roll": "trunk", "head_pitch": "head"}
ORDER = list(LIMB)

# Published single values for comparison (not used in the curves): phase -> angle, catsim convention.
POINTS = {
    "Lecomte2021": {
        "cite": "Lecomte CG, Audet J, Harnie J, Frigon A (2021) A validation of supervised deep learning for gait analysis "
                "in the cat. Front Neuroinform 15:712623, Table (Expresso values, mean +- SD; 4 cats, treadmill 0.4-1.0 m/s "
                "pooled). Hip uses a different pelvis marker, so it sits ~25 deg above these curves",
        "walk": {"hip": [[0, 92.2, 11.5], ["lo", 135.2, 13.7]], "knee": [[0, 115.0, 6.4], ["lo", 118.4, 11.5]],
                 "ankle": [[0, 115.1, 10.1], ["lo", 139.3, 12.8]]},
    },
    "DayJayne2007": {
        "cite": "Day LM, Jayne BC (2007) J Exp Biol 210:642-654, footfall and midstance values as in cat-reference.json "
                "rest_pose (walking)",
        "walk": {"elbow": [[0, 129, None], ["mid", 127, None]], "carpus": [[0, 184, None], ["mid", 176, None]],
                 "knee": [[0, 130, None], ["mid", 115, None]], "ankle": [[0, 118, None], ["mid", 114, None]]},
    },
}


def mean_of(v):
    return sum(v) / len(v)


def shift(curve, d):
    return [x + d for x in curve]


def warp(vals, duty_from, duty_to):
    out = []
    for p in GRID:
        q = p / duty_to * duty_from if p <= duty_to else duty_from + (p - duty_to) / (1 - duty_to) * (1 - duty_from)
        x = q * (N - 1)
        i = min(int(x), N - 2)
        f = x - i
        out.append(vals[i] * (1 - f) + vals[i + 1] * f)
    return out


def combine(members):
    """members: list of (mean[N], sd[N] or None). Returns (mean, sd)."""
    k = len(members)
    mean, sd = [], []
    for i in range(N):
        vals = [m[i] for m, _ in members]
        mu = sum(vals) / k
        between = sum((v - mu) ** 2 for v in vals) / (k - 1) if k > 1 else 0.0
        within = [s[i] ** 2 for _, s in members if s is not None]
        w = sum(within) / len(within) if within else 0.0
        mean.append(mu)
        sd.append(math.sqrt(between + w))
    return mean, sd


def r1(v):
    return [round(x, 1) for x in v]


def build(src):
    cur = {(c["gait"], c["joint"], c["source"]): c for c in src["curves"]}

    def c(g, j, s):
        return cur[(g, j, s)]

    out_gaits = {}
    plots = {}

    # ---------------- walk ----------------
    walk = {}
    pw = {}
    for j in ("scapula", "shoulder", "elbow", "carpus", "mcp"):
        cc = c("walk", j, "Rahmati2025")
        walk[j] = dict(mean=cc["mean"], sd=cc["sd"], conf="M", src=["Rahmati2025"],
                       method=f"Rahmati2025 mean and SD over 211 cycles of 7 cats; {cc['note']}")
        pw[j] = [("Rahmati2025 (7 cats, 211 cycles)", cc["mean"])]

    absolute = ["Prilutsky_Ted046", "Halbertsma1983_fig10D", "Halbertsma1983_fig11D"]
    for j in ("hip", "knee", "ankle"):
        mem = [(c("walk", j, s)["mean"], c("walk", j, s)["sd"]) for s in absolute]
        ref = mean_of(combine(mem)[0])
        z = c("walk", j, "Halbertsma1983_fig3B")
        off = ref - mean_of(z["mean"])
        mem.append((shift(z["mean"], off), None))
        m, s = combine(mem)
        walk[j] = dict(mean=m, sd=s, conf="D", src=["Prilutsky_Ted046", "Halbertsma1983"],
                       method="mean of four walking curves at the same touchdown phase: Prilutsky Ted_046 (0.64 m/s, one "
                              "stride), Halbertsma Fig. 10D (0.86 m/s, cat SN, 8 cycles), Fig. 11D (0.81 m/s, cat SI, 15 "
                              f"cycles) and Fig. 3B (0.57 m/s, cat ZW, one stride; its offset shifted by {off:+.1f} deg to "
                              "the other three's stride mean because cat ZW's traces sit 20-40 deg from the other cats' "
                              "in both of its panels). sd = between-curve spread with the figures' own SD")
        pw[j] = [("Prilutsky Ted_046 0.64 m/s", c("walk", j, "Prilutsky_Ted046")["mean"]),
                 ("Halbertsma 10D 0.86 m/s", c("walk", j, "Halbertsma1983_fig10D")["mean"]),
                 ("Halbertsma 11D 0.81 m/s", c("walk", j, "Halbertsma1983_fig11D")["mean"]),
                 (f"Halbertsma 3B 0.57 m/s ({off:+.0f} deg)", shift(z["mean"], off))]

    mtp = c("walk", "mtp", "Prilutsky_Ted046")
    walk["mtp"] = dict(mean=mtp["mean"], sd=c("walk", "mcp", "Rahmati2025")["sd"], conf="E",
                       src=["Prilutsky_Ted046", "Rahmati2025"],
                       method="mean: Prilutsky Ted_046, one measured stride (0.64 m/s); sd: borrowed from the forelimb "
                              "MCP's measured SD (Rahmati2025) at the same phase, as no hindlimb MTP SD was found [E]")
    pw["mtp"] = [("Prilutsky Ted_046 0.64 m/s", mtp["mean"])]

    tp = c("walk", "trunk_pitch", "Prilutsky_Ted046")["mean"]
    half = N // 2  # 25 steps = 0.5 stride
    sym = [(tp[i] + tp[(i + half) % (N - 1)]) / 2 for i in range(N)]
    sym[-1] = sym[0]
    walk["trunk_pitch"] = dict(
        mean=sym, sd=[3.0] * N, conf="E", src=["Prilutsky_Ted046"],
        method="Prilutsky Ted_046 pelvis inclination (one stride, right side markers) averaged with itself half a stride "
               "later, keeping the part that repeats each step (pitch must, by left-right symmetry); the removed "
               "once-per-stride part (+-8 deg) is taken as one-sided marker motion. sd 3 deg flat [E]: one stride only")
    pw["trunk_pitch"] = [("Prilutsky pelvis raw", tp), ("symmetrised", sym)]
    walk["trunk_roll"] = dict(
        mean=[0.0] * N, sd=[3.0] * N, conf="E", src=[],
        method="no measured cat trunk-roll curve was found in open sources; flat 0 with a 3 deg band is a placeholder [E]")
    pw["trunk_roll"] = []
    walk["head_pitch"] = dict(
        mean=[-20.0] * N, sd=[5.0] * N, conf="E", src=["CatReference", "Rivers2014"],
        method="flat at -20 deg with sd 5 (so mean +-2 sd = the 10-30 deg nose-down carriage in cat-reference.json, "
               "Zubair2016). Rivers2014 shows head pitch oscillating with the steps (Fig. 4C-D) but gives no amplitude [E]")
    pw["head_pitch"] = []
    out_gaits["walk"] = dict(
        speed_mps=[0.57, 0.86], target_speed_mps=[0.4, 0.8], duty={"fore": 0.63, "hind": 0.62},
        note="sources span 0.57-0.86 m/s (Rahmati2025's speed is not stated; its 0.69 s cycle implies ~0.65 m/s); "
             "Halbertsma found joint amplitudes change linearly with cycle duration, so slower walking has smaller "
             "excursions than these means", joints=walk)
    plots["walk"] = pw

    # ---------------- trot ----------------
    trot = {}
    pt = {}
    e4 = c("trot", "elbow", "Halbertsma1983_fig4D")
    trot["elbow"] = dict(mean=e4["mean"], sd=e4["sd"], conf="D", src=["Halbertsma1983"],
                         method="Halbertsma Fig. 4D digitised (cat FR, treadmill 2.1 m/s, ~10 strides superimposed): "
                                "bundle middle and half-height / 1.5 as SD. Forelimb touchdown = elbow maximum before "
                                "the stance yield, half a stride after the hindlimb's (diagonal pairs)")
    pt["elbow"] = [("Halbertsma 4D 2.1 m/s", e4["mean"]), ("walk mean", walk["elbow"]["mean"])]
    s4 = c("trot", "scapula", "Halbertsma1983_fig4D")
    off = mean_of(walk["scapula"]["mean"]) - mean_of(s4["mean"])
    trot["scapula"] = dict(mean=shift(s4["mean"], off), sd=s4["sd"], conf="E", src=["Halbertsma1983", "Rahmati2025"],
                           method="shape and excursion: Halbertsma Fig. 4D (2.1 m/s); its scapula angle is on a "
                                  f"different marker basis, so its stride mean is shifted by {off:+.1f} deg to the walk "
                                  "mean (Rahmati2025) [E: mean posture assumed unchanged from walk]")
    pt["scapula"] = [("Halbertsma 4D (offset)", shift(s4["mean"], off)), ("walk mean", walk["scapula"]["mean"])]
    for j in ("hip", "knee"):
        a = c("trot", j, "Halbertsma1983_fig4D")
        b = c("trot", j, "Halbertsma1983_fig3D")
        o = mean_of(a["mean"]) - mean_of(b["mean"])
        m, s = combine([(a["mean"], a["sd"]), (shift(b["mean"], o), None)])
        trot[j] = dict(mean=m, sd=s, conf="D", src=["Halbertsma1983"],
                       method="mean of Halbertsma Fig. 4D (cat FR, treadmill 2.1 m/s, ~10 strides) and Fig. 3D (cat ZW, "
                              f"overground 2.4 m/s, one stride, offset {o:+.1f} deg to Fig. 4D's stride mean), aligned "
                              "at hindlimb touchdown")
        pt[j] = [("Halbertsma 4D 2.1 m/s", a["mean"]), (f"Halbertsma 3D 2.4 m/s ({o:+.0f} deg)", shift(b["mean"], o)),
                 ("walk mean", walk[j]["mean"])]
    b = c("trot", "ankle", "Halbertsma1983_fig3D")
    o = mean_of(walk["ankle"]["mean"]) - mean_of(b["mean"])
    trot["ankle"] = dict(mean=shift(b["mean"], o), sd=walk["ankle"]["sd"], conf="E", src=["Halbertsma1983"],
                         method="shape: Halbertsma Fig. 3D (cat ZW, overground 2.4 m/s, one stride); stride mean shifted "
                                f"by {o:+.1f} deg to the walk ankle's (cat ZW's traces are offset, see walk hip); sd from "
                                "the walk ankle [E]")
    pt["ankle"] = [(f"Halbertsma 3D ({o:+.0f} deg)", shift(b["mean"], o)), ("walk mean", walk["ankle"]["mean"])]
    for j in ("shoulder", "carpus", "mcp", "mtp"):
        wd = c("walk", "shoulder", "Rahmati2025")["duty"] if LIMB[j] == "fore" else c("walk", "hip", "Prilutsky_Ted046")["duty"]
        m = warp(walk[j]["mean"], wd, TROT_DUTY)
        s = [1.5 * x for x in warp(walk[j]["sd"], wd, TROT_DUTY)]
        trot[j] = dict(mean=m, sd=s, conf="E", src=walk[j]["src"],
                       method=f"no open trot recording found: the walk curve time-warped so stance (duty {wd:.2f}) "
                              f"becomes duty {TROT_DUTY:.2f}, swing likewise; sd = 1.5 x walk sd [E]")
        pt[j] = [("walk mean", walk[j]["mean"]), ("warped", m)]
    for j in ("trunk_pitch", "trunk_roll", "head_pitch"):
        trot[j] = dict(walk[j], conf="E",
                       method="no trot recording found; the walk entry is reused [E]. " + walk[j]["method"])
        pt[j] = []
    out_gaits["trot"] = dict(
        speed_mps=[2.1, 2.4], duty={"fore": TROT_DUTY, "hind": TROT_DUTY},
        note="the open trot data are fast trots (Halbertsma 2.1 and 2.4 m/s); the reference trot range is 1.0-2.2 m/s "
             "(cat-reference.json). Elbow, hip and knee are digitised; the rest are estimates",
        joints=trot)
    plots["trot"] = pt

    # ---------------- assemble ----------------
    sources = dict(src["sources"])
    sources.update({k: {"cite": v} for k, v in EXTRA_SOURCES.items()})
    sources.update({k: {"cite": v["cite"]} for k, v in POINTS.items()})
    out = {"schema": 1,
           "generated": "docs/reference/gait-angles/gait-angles-gen.py from docs/reference/gait-angles/sources.json",
           "conventions": CONVENTIONS, "sources": sources, "gaits": {}}
    for g, gd in out_gaits.items():
        joints = {}
        for j in ORDER:
            e = gd["joints"][j]
            m, s = e["mean"], e["sd"]
            joints[j] = {"limb": LIMB[j], "conf": e["conf"], "src": e["src"], "method": e["method"],
                         "mean": r1(m), "lo": r1([a - b for a, b in zip(m, s)]), "hi": r1([a + b for a, b in zip(m, s)]),
                         "sd": r1(s)}
            duty = gd["duty"]["fore" if LIMB[j] == "fore" else "hind"]
            pts = []
            for name, pv in POINTS.items():
                for ph, val, sd in pv.get(g, {}).get(j, []):
                    phase = {"lo": duty, "mid": duty / 2}.get(ph, ph)
                    x = phase * (N - 1)
                    i = min(int(x), N - 2)
                    here = m[i] + (m[i + 1] - m[i]) * (x - i)
                    pts.append({"src": name, "event": {0: "touchdown", "lo": "lift-off", "mid": "midstance"}[ph],
                                "phase": round(phase, 3), "value": val, "sd": sd, "curve_mean": round(here, 1)})
            if pts:
                joints[j]["compared"] = pts
        meta = {k: v for k, v in gd.items() if k != "joints"}
        out["gaits"][g] = dict(meta, joints=joints)
    return out, plots


# ---------------- plots ----------------
COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]


def path(X, Y, vals):
    return "M" + " L".join(f"{X(p):.1f} {Y(v):.1f}" for p, v in zip(GRID, vals))


def svg(gait, entry, lines):
    pw, ph, cols = 300, 215, 3
    rows = (len(ORDER) + cols - 1) // cols
    W, H = pw * cols + 20, ph * rows + 60
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="10">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="10" y="18" font-size="14">cat {gait}: joint angles over the stride (0 = touchdown); grey band = '
         f'mean -+ sd, black = mean, colours = sources</text>']
    for k, j in enumerate(ORDER):
        e = entry["joints"][j]
        x0, y0 = 10 + (k % cols) * pw, 30 + (k // cols) * ph
        allv = e["lo"] + e["hi"] + [v for _, l in lines[j] for v in l]
        lo, hi = math.floor(min(allv) / 10) * 10, math.ceil(max(allv) / 10) * 10
        if hi - lo < 20:
            hi += 10
            lo -= 10
        ix, iy, iw, ih = x0 + 32, y0 + 16, pw - 45, ph - 85

        def X(p):
            return ix + p * iw

        def Y(v):
            return iy + ih - (v - lo) / (hi - lo) * ih

        o.append(f'<text x="{ix}" y="{y0 + 10}" font-size="11">{j} [{e["conf"]}]</text>')
        o.append(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="none" stroke="#999"/>')
        for t in range(lo, hi + 1, 10 if hi - lo <= 80 else 20):
            o.append(f'<text x="{ix - 3}" y="{Y(t) + 3:.1f}" text-anchor="end">{t}</text>')
        for p in (0, 0.5, 1):
            o.append(f'<text x="{X(p):.1f}" y="{iy + ih + 11}" text-anchor="middle">{p:g}</text>')
        duty = entry["duty"]["fore" if LIMB[j] == "fore" else "hind"]
        if LIMB[j] in ("fore", "hind"):
            o.append(f'<line x1="{X(duty):.1f}" y1="{iy}" x2="{X(duty):.1f}" y2="{iy + ih}" stroke="#bbb" '
                     f'stroke-dasharray="3,3"/>')
        band = [f"{X(p):.1f},{Y(v):.1f}" for p, v in zip(GRID, e["hi"])] + \
               [f"{X(p):.1f},{Y(v):.1f}" for p, v in reversed(list(zip(GRID, e["lo"])))]
        o.append(f'<polygon points="{" ".join(band)}" fill="#ddd"/>')
        for n, (label, l) in enumerate(lines[j]):
            o.append(f'<path d="{path(X, Y, l)}" fill="none" stroke="{COLORS[n % 5]}" stroke-width="1.2"/>')
            o.append(f'<text x="{ix}" y="{iy + ih + 23 + 10 * n}" fill="{COLORS[n % 5]}">'
                     f'{label}</text>')
        o.append(f'<path d="{path(X, Y, e["mean"])}" fill="none" stroke="black" stroke-width="2"/>')
        for q in e.get("compared", []):
            shape = "#000" if q["src"] == "Lecomte2021" else "#888"
            if q["sd"]:
                o.append(f'<line x1="{X(q["phase"]):.1f}" y1="{Y(q["value"] - q["sd"]):.1f}" x2="{X(q["phase"]):.1f}" '
                         f'y2="{Y(q["value"] + q["sd"]):.1f}" stroke="{shape}"/>')
            o.append(f'<rect x="{X(q["phase"]) - 3:.1f}" y="{Y(q["value"]) - 3:.1f}" width="6" height="6" '
                     f'fill="white" stroke="{shape}" stroke-width="1.5"/>')
    o.append(f'<text x="10" y="{H - 8}">dashed line: lift-off (duty). Squares: Lecomte 2021 (black, +-SD) and Day and Jayne 2007 (grey) single values. Sources and methods: '
             f'assets/reference/cat-gait-angles.json, docs/reference/gait-angles/README.md</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with open(os.path.join(HERE, "sources.json")) as f:
        src = json.load(f)
    out, plots = build(src)
    text = json.dumps(out, indent=1, ensure_ascii=False)
    # One line per number array keeps the file readable and diffable.
    text = re.sub(r"\[\s*(-?[\d.]+(?:,\s*-?[\d.]+)*)\s*\]",
                  lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", text)
    with open(sys.argv[1], "w") as f:
        f.write(text + "\n")
    if len(sys.argv) > 2:
        os.makedirs(sys.argv[2], exist_ok=True)
        for g in out["gaits"]:
            with open(os.path.join(sys.argv[2], f"{g}.svg"), "w") as f:
                f.write(svg(g, out["gaits"][g], plots[g]))


if __name__ == "__main__":
    main()
