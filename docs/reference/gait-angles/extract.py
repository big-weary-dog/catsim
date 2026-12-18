"""Extract per-source cat joint-angle curves into sources.json.

Usage: python3 docs/reference/gait-angles/extract.py <cache-dir>

Downloads the open sources into <cache-dir> (pinned URLs, checked by sha256), reads
the numeric ones directly and digitises the figure panels of Halbertsma (1983), then
writes docs/reference/gait-angles/sources.json: every source's curves, phase-shifted so
that 0 is the limb's touchdown, on a 2% grid (51 points, 0 and 1 are both touchdown),
in the catsim convention (see README.md). Needs python3 and poppler's pdftoppm; no
numpy. gait-angles-gen.py turns sources.json into the reference file.

Digitising: each Halbertsma panel is rendered at 600 dpi with pdftoppm (grayscale),
and in each pixel column the dark pixels inside the panel's band are found. Angles come
from the panel's own calibration bracket (its two end ticks, e.g. 150 and 50 deg). For
the averaged curves (Fig. 10D, 11D) the trace centre is the mean and the trace's
thickness beyond the plain line width (slope-corrected) is the +-SD drawn as dotted
lines. For the superimposed strides of Fig. 4D the centre is the middle of the bundle
and the bundle's half-height over 1.5 is taken as one SD (the range of ~10 normal
strides spans about 3 SD). For the single strides of Fig. 3 the topmost dark run is the
trace (the author's phase labels and dashed event lines sit below it). Touchdown is
where the author marks it (x-hind toe extremum, dashed lines) or, where the figure has
no toe trace, the feature named in the panel spec below.
"""
import hashlib, json, math, os, struct, subprocess, sys, urllib.request, zipfile, ast

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import mat5  # noqa: E402

N = 51  # 2% grid
GRID = [i / (N - 1) for i in range(N)]

FB = "https://raw.githubusercontent.com/smarahmati/Cat-FullBody-Neuromechanics/d6afa4190e600ceb9aa7bbd371b6f94b467a26cc/Data/Experimental_Reference_Data/"
RA = ("https://raw.githubusercontent.com/smarahmati/CatForelimbNeuromechanics/dfa303466c43712df74bbffa518e9cb7ab19688f/"
      "Codes/A)%20Muscle%20length%20and%20moment%20arm/A2%20-%20Computation%20of%20muscle%20length%20and%20moment%20arm/")
FILES = {
    "halbertsma1983.pdf": ("https://repository.tudelft.nl/file/File_ccd28bb0-3eaa-4fed-b37d-98d758c1aa56",
                           "d8335df43a1e4090638afb448988796dbd1f01f1532acb57824072f58a9ba5a5"),
    "MotionData.mat": (RA + "MotionData.mat",
                       "2831ab06b6216650a31f8aa21e320df96840c76eef29dd19913727eedf908660"),
    "hindlimb_forelimb_reference_cycles.npz": (FB + "hindlimb_forelimb_reference_cycles.npz",
                                               "9dfba2c1e7325d774336fac3486ff8ecc967198d2f4b51824ca39130685f5b2a"),
}

SOURCES = {
    "Rahmati2025": {
        "cite": "Rahmati SM, Klishko AN, Martin RS, Bunderson NE, Meslie JA, Nichols TR, Rybak IA, Frigon A, Burkholder TJ, "
                "Prilutsky BI (2025) Role of forelimb morphology in muscle sensorimotor functions during locomotion in the cat. "
                "J Physiol 603:447-487 (preprint bioRxiv 10.1101/2024.07.11.603106, PMC11275737)",
        "data": RA + "MotionData.mat (GitHub smarahmati/CatForelimbNeuromechanics, BSD-3-Clause), struct MotionData.GenericCat.Angles",
        "what": "overground walking at self-selected speed, 7 cats, 211 forelimb cycles (Vicon 120 Hz); mean and SD over all cycles; "
                "cycle 0.69 s, duty 0.63-0.64 (speed not stated; Halbertsma's stride-frequency law gives ~0.65 m/s)",
        "read": "numeric data file",
    },
    "Prilutsky_Ted046": {
        "cite": "Prilutsky lab cat hindlimb walking trial Ted_046 (cat Stella, intact, right hindlimb), as published in "
                "Rahmati SM (2026) Cat Full-Body Neuromechanics v1.1.0, GitHub smarahmati/Cat-FullBody-Neuromechanics (MIT); "
                "recording methods as Farrell et al. 2014 / Klishko et al. 2014 (Vicon 120 Hz, overground walkway)",
        "data": FB + "hindlimb_forelimb_reference_cycles.npz (joint_q side RH, pelvis_angle); native-to-anatomical conversion "
                "from the repo's simulation_comparison_plots.py: hip = -q, knee = 180 + q, ankle = 180 - q, MTP = 180 - q (deg)",
        "what": "one measured stride, overground walking, stride 0.437 m in 0.683 s (0.64 m/s), duty 0.66",
        "read": "numeric data file",
    },
    "Halbertsma1983": {
        "cite": "Halbertsma JM (1983) The stride cycle of the cat: the modelling of locomotion by computerized analysis of "
                "automatic recordings. Acta Physiol Scand Suppl 521:1-75",
        "data": FILES["halbertsma1983.pdf"][0] + " (TU Delft repository scan); figures digitised by extract.py",
        "what": "Fig. 10D: cat SN, treadmill walk 0.86 m/s, mean +-SD of 8 cycles (hip, knee, ankle). Fig. 11D: cat SI, 0.81 m/s, "
                "15 cycles. Fig. 3B: cat ZW, overground walk 0.57 m/s, one stride. Fig. 3D: cat ZW, overground trot 2.4 m/s "
                "(accelerating 2.3-2.6), one stride. Fig. 4D: cat FR, treadmill trot 2.1 m/s, ~10 superimposed strides "
                "(scapula, elbow, hip, knee). Marker set: iliac crest, hip, knee, ankle, toe; two scapular-spine markers, "
                "elbow, wrist (television system, 60 Hz)",
        "read": "PDF read; figures digitised at 600 dpi (about +-2 deg from print and calibration-tick width)",
    },
}


def fetch(cache):
    os.makedirs(cache, exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = os.path.join(cache, name)
        if not os.path.exists(path):
            req = urllib.request.Request(url, headers={"User-Agent": "catsim-gait-angles"})
            with urllib.request.urlopen(req) as r, open(path, "wb") as f:
                f.write(r.read())
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if got != sha:
            sys.exit(f"{name}: sha256 {got} != pinned {sha}")


# ---------- helpers ----------
def periodic_interp(vals, p):
    """vals sampled at 0..1 inclusive (len n); p in [0, 1]."""
    n = len(vals) - 1
    x = (p % 1.0) * n
    i = min(int(x), n - 1)
    f = x - i
    return vals[i] * (1 - f) + vals[i + 1] * f


def rephase(vals, td):
    """Shift a cycle sampled from some event so that phase 0 is touchdown at fraction td."""
    return [periodic_interp(vals, p + td) for p in GRID]


def warp(vals, duty_from, duty_to):
    """Time-warp a touchdown-phased cycle so that its stance lasts duty_to instead of duty_from."""
    out = []
    for p in GRID:
        q = p / duty_to * duty_from if p <= duty_to else duty_from + (p - duty_to) / (1 - duty_to) * (1 - duty_from)
        out.append(periodic_interp(vals, q))
    return out


def rnd(v):
    return None if v is None else round(v, 2)


def load_npz(path):
    z = zipfile.ZipFile(path)
    out = {}
    for n in z.namelist():
        b = z.read(n)
        ver = b[6]
        hl = struct.unpack("<H", b[8:10])[0] if ver == 1 else struct.unpack("<I", b[8:12])[0]
        off = 10 if ver == 1 else 12
        h = ast.literal_eval(b[off:off + hl].decode())
        if h["descr"] != "<f8":
            continue
        cnt = 1
        for s in h["shape"]:
            cnt *= s
        out[n[:-4]] = (h["shape"], list(struct.unpack("<" + "d" * cnt, b[off + hl:off + hl + 8 * cnt])))
    return out


# ---------- digitiser ----------
def render(pdf, page, x, y, w, h, dpi=600):
    b = subprocess.run(["pdftoppm", "-r", str(dpi), "-f", str(page), "-l", str(page), "-x", str(x), "-y", str(y),
                        "-W", str(w), "-H", str(h), "-gray", pdf], capture_output=True, check=True).stdout
    parts = b.split(b"\n", 3)
    W, H = map(int, parts[1].split())
    return W, parts[3]


def runs(W, px, x, y0, y1, thr=110):
    out, start = [], None
    for y in range(y0, y1):
        dark = px[y * W + x] < thr
        if dark and start is None:
            start = y
        if not dark and start is not None:
            out.append((start, y - 1))
            start = None
    if start is not None:
        out.append((start, y1 - 1))
    return out


def trace(W, px, x0, x1, y0, y1, mode):
    d = {}
    for x in range(x0, x1):
        r = runs(W, px, x, y0, y1)
        if not r:
            continue
        if mode == "top":
            a, b = r[0]
        else:
            a, b = r[0][0], r[-1][1]
        d[x] = ((a + b) / 2, a, b)
    return d


def panel_curve(d, y_hi, y_lo, v_hi, v_lo, x_td, period, mode):
    degpx = (v_hi - v_lo) / (y_lo - y_hi)
    xs = sorted(d)
    sdx = {}
    if mode == "span":
        th = []
        for x in xs:
            s = (d[x + 3][0] - d[x - 3][0]) / 6 if (x - 3 in d and x + 3 in d) else 0.0
            th.append((x, d[x][2] - d[x][1] + 1, math.sqrt(1 + s * s)))
        w0 = sorted(t / f for _, t, f in th)[len(th) // 10]
        sdx = {x: max(0.0, (t - w0 * f) / 2) * degpx for x, t, f in th}
    elif mode == "bundle":
        sdx = {x: (d[x][2] - d[x][1]) / 2 / 1.5 * degpx for x in xs}
    mean, sd = [], []
    for p in GRID:
        vals, sds = [], []
        for k in range(-3, 4):
            x = round(x_td + (p + k) * period)
            if x in d:
                vals.append(v_hi - (d[x][0] - y_hi) * degpx)
                if x in sdx:
                    sds.append(sdx[x])
        if not vals:
            raise SystemExit(f"no trace at phase {p} (x_td {x_td}, period {period}, x {sorted(d)[0]}..{sorted(d)[-1]})")
        mean.append(sum(vals) / len(vals))
        sd.append(sum(sds) / len(sds) if sds else None)
    return mean, (sd if mode != "top" else None)


def extreme(d, x0, x1, want):
    """x of the highest (want='max' angle = smallest y) or lowest trace point within [x0, x1)."""
    pts = [(d[x][0], x) for x in range(x0, x1) if x in d]
    return (min(pts) if want == "max" else max(pts))[1]


# Panel specs: page, crop (x, y, w, h) at 600 dpi, trace x-range, mode, and per joint
# (band y0, y1, bracket top y, bracket bottom y, top value, bottom value).
PANELS = {
    "fig10D": dict(page=34, crop=(2400, 1900, 900, 800), xr=(100, 700), mode="span", td=230, period=365,
                   td_note="x-hind toe maxima (touchdown) at x=230 and 595 px; lift-off (toe minimum) at 455",
                   joints={"hip": (280, 456, 308, 448, 150, 50), "knee": (456, 615, 462, 608, 150, 50),
                           "ankle": (615, 785, 622, 780, 150, 50)}),
    "fig11D": dict(page=35, crop=(2400, 2550, 900, 1350), xr=(60, 655), mode="span", td=193, period=367,
                   td_note="x-hind toe maxima at x=193 and 560 px; lift-off at 419",
                   joints={"hip": (180, 372, 208, 364, 150, 50), "knee": (372, 536, 380, 530, 150, 50),
                           "ankle": (536, 700, 541, 693, 150, 50)}),
    "fig3B": dict(page=23, crop=(1900, 450, 1600, 1400), xr=(420, 1345), mode="top", td=660, period=618,
                  td_note="author's dashed SW/SU lines: touchdown x=660 and 1278 px, lift-off 1062",
                  joints={"hip": (40, 272, 52, 258, 150, 50), "knee": (300, 495, 281, 486, 150, 50),
                          "ankle": (538, 725, 505, 716, 150, 50)}),
    "fig3D": dict(page=23, crop=(1900, 1900, 1600, 1500), xr=(415, 1355), mode="top", td=645, period=490,
                  td_note="author's dashed SW/SU lines: touchdown x=645 and 1135 px, lift-off 918",
                  joints={"hip": (150, 395, 178, 383, 150, 50), "knee": (395, 620, 404, 611, 150, 50),
                          "ankle": (674, 862, 632, 831, 150, 50)}),
    "fig4D": dict(page=24, crop=(1750, 1850, 1800, 1700), xr=(415, 1655), mode="bundle", td=None, period=None,
                  td_note="no toe trace: period = spacing of the two knee swing minima; hindlimb touchdown = knee maximum "
                          "that ends E1 and precedes the E2 yield (Halbertsma's definition of E2 onset); forelimb "
                          "touchdown = elbow maximum that precedes the stance yield",
                  joints={"scapula": (150, 470, 180, 455, 115, 60), "elbow": (520, 812, 534, 802, 145, 80),
                          "hip": (870, 1150, 883, 1147, 135, 80), "knee": (1215, 1497, 1226, 1496, 130, 75)}),
}


def digitise(pdf):
    out = {}
    for name, sp in PANELS.items():
        W, px = render(pdf, sp["page"], *sp["crop"])
        traces = {j: trace(W, px, sp["xr"][0], sp["xr"][1], b[0], b[1], sp["mode"]) for j, b in sp["joints"].items()}
        tds = {}
        if name == "fig4D":
            k = traces["knee"]
            m1, m2 = extreme(k, 600, 800, "min"), extreme(k, 1150, 1350, "min")
            period = m2 - m1
            tds["hind"] = extreme(k, m1 + 60, m1 + 200, "max")
            tds["fore"] = extreme(traces["elbow"], tds["hind"] + period // 2 - 60, tds["hind"] + period // 2 + 60, "max")
            sp = dict(sp, period=period)
            sp["td_note"] += f" (found: knee minima at x={m1},{m2}; hind touchdown x={tds['hind']}; fore x={tds['fore']})"
        for j, (y0, y1, yt, yb, vt, vb) in sp["joints"].items():
            td = sp["td"] if sp["td"] is not None else tds["fore" if j in ("scapula", "elbow") else "hind"]
            mean, sd = panel_curve(traces[j], yt, yb, vt, vb, td, sp["period"], sp["mode"])
            out[(name, j)] = (mean, sd, sp["td_note"])
    return out


# ---------- build ----------
def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, ".cache")
    fetch(cache)
    curves = []

    def add(gait, joint, source, mean, sd, sd_kind, conf, note, **extra):
        c = {"gait": gait, "joint": joint, "source": source, "conf": conf, "sd_kind": sd_kind, "note": note}
        c.update(extra)
        c["mean"] = [rnd(v) for v in mean]
        c["sd"] = None if sd is None else [rnd(v) for v in sd]
        curves.append(c)

    # Rahmati 2025 forelimb walking (cycle starts at swing onset).
    g = mat5.loadmat(os.path.join(cache, "MotionData.mat"))["MotionData"]["GenericCat"]
    ang, duty = g["Angles"], g["DutyFactor"]
    fore = [("scapula", "AngScap", "PhiScap", lambda v: v - 90.0,
             "source: angle from the forward horizontal to the shoulder-joint -> mid-dorsal-scapula line (lab frame); "
             "catsim: tilt of that line from vertical, + = dorsal border behind the glenoid (source - 90)"),
            ("shoulder", "AngShou", "AngleShoulder", lambda v: v, "scapula-humerus included angle"),
            ("elbow", "AngElbow", "AngleElbow", lambda v: v, "humerus-forearm included angle"),
            ("carpus", "AngWrist", "AngleWrist", lambda v: 360.0 - v,
             "source measures the dorsal side (palmar flexion > 180); catsim = 360 - source, so > 180 = dorsiflexed"),
            ("mcp", "AngMc", "AngleMC", lambda v: 360.0 - v,
             "source measures the dorsal side; catsim = 360 - source, so > 180 = dorsiflexed (toes bent up)")]
    for joint, key, dkey, conv, note in fore:
        td = 1.0 - duty[dkey]
        m = rephase([conv(v) for v in ang[key]["Total"]], td)
        s = rephase(ang["STD" + key]["Total"], td)
        add("walk", joint, "Rahmati2025", m, s, "SD across 211 cycles of 7 cats", "M",
            f"{note}; touchdown at {td:.3f} of the source cycle (1 - its duty)", speed_mps=0.65, duty=round(duty[dkey], 3))

    # Prilutsky Ted_046 hindlimb (cycle starts at swing onset).
    z = load_npz(os.path.join(cache, "hindlimb_forelimb_reference_cycles.npz"))
    q = z["joint_q"][1]
    td = z["swing_fraction"][1][1]
    hind = [("hip", 0, -1, 0.0, lambda v: v, "pelvis (iliac crest-hip) to femur included angle"),
            ("knee", 1, 1, 180.0, lambda v: v, "femur-tibia included angle"),
            ("ankle", 2, -1, 180.0, lambda v: v, "tibia-metatarsus included angle"),
            ("mtp", 3, -1, 180.0, lambda v: 360.0 - v,
             "source measures the dorsal side; catsim = 360 - source, so > 180 = dorsiflexed (toes bent up)")]
    for joint, j, sign, off, conv, note in hind:
        v = [conv(off + sign * math.degrees(q[t * 16 + 1 * 4 + j])) for t in range(101)]
        add("walk", joint, "Prilutsky_Ted046", rephase(v, td), None, "single stride", "M",
            f"{note}; touchdown at {td:.3f} of the source cycle", speed_mps=0.64, duty=round(1 - td, 3))
    pel = [math.degrees(v) for v in z["pelvis_angle"][1]]
    pm = sum(pel[:-1]) / 100
    add("walk", "trunk_pitch", "Prilutsky_Ted046", rephase([v - pm for v in pel], td), None, "single stride", "M",
        f"pelvis (iliac crest-hip line) inclination minus its stride mean ({pm:.1f} deg); + = cranial end up (nose-up); "
        "phase = right hindlimb touchdown; skin-marker pelvis, so it includes some marker slide", speed_mps=0.64,
        mean_inclination_deg=round(pm, 2))

    # Halbertsma 1983 digitised panels.
    dig = digitise(os.path.join(cache, "halbertsma1983.pdf"))
    meta = {"fig10D": ("walk", 0.86, "8-cycle mean +-SD (dotted), cat SN, treadmill"),
            "fig11D": ("walk", 0.81, "15-cycle mean +-SD (dotted), cat SI, treadmill"),
            "fig3B": ("walk", 0.57, "one stride, cat ZW, overground"),
            "fig3D": ("trot", 2.4, "one stride, cat ZW, overground, accelerating 2.3-2.6 m/s"),
            "fig4D": ("trot", 2.1, "~10 superimposed strides, cat FR, treadmill")}
    for (fig, joint), (mean, sd, tdn) in sorted(dig.items()):
        gait, v, what = meta[fig]
        kind = {"fig10D": "SD (dotted lines, from trace thickness)", "fig11D": "SD (dotted lines, from trace thickness)",
                "fig4D": "bundle half-height / 1.5"}.get(fig, "single stride")
        note = f"Halbertsma 1983 {fig}: {what}; touchdown: {tdn}"
        if joint == "scapula":
            note += ("; Halbertsma's scapula angle rises through stance where Rahmati's falls, so it is measured from the "
                     "caudal side: kept here as 180 - value - 90 (tilt from vertical); its offset is not comparable "
                     "across marker sets")
            mean = [90.0 - v for v in mean]
        add(gait, joint, f"Halbertsma1983_{fig}", mean, sd, kind, "D", note, speed_mps=v)

    out = {"schema": 1, "grid": "phase 0..1 step 0.02, 0 = touchdown of that limb", "sources": SOURCES,
           "panels": {k: {kk: vv for kk, vv in v.items() if kk in ("page", "crop", "xr", "mode", "td", "period", "joints")}
                      for k, v in PANELS.items()},
           "curves": curves}
    path = os.path.join(HERE, "sources.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=False)
        f.write("\n")
    print(f"wrote {path}: {len(curves)} curves")


if __name__ == "__main__":
    main()
