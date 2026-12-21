"""Table of per-clip gait metrics next to the cat-reference.json walk values. usage: summarize.py FEAT_DIR [REFERENCE.json]"""
import sys, glob, json
d = sys.argv[1]
ref = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "assets/reference/cat-reference.json"))["gaits"]["walk"]
rows = []
for p in sorted(glob.glob(f"{d}/*.json")):
    M = json.load(open(p))
    if "error" in M:
        rows.append(f"| {M['name']} | fail | {M['dur_real_s']:.1f} | | | | | | | | | | cat hardly in view |"); continue
    fq = M["cadence_hz"]
    fl = set(M.get("flagged", []))   # neck_base withers fallback: L- or trunk-line values not measured on this clip
    f = lambda x, n=2, k=None: "flag" if k in fl else "-" if x is None else f"{x:.{n}f}"
    dh = (0.888 - 0.173 * fq) if fq else None; df = (0.943 - 0.172 * fq) if fq else None
    ph = M.get("phase_after_" + M["phase_ref_paw"], {})
    rows.append(f"| {M['name']} | {'PASS' if M['pass'] else 'fail'} | {M['dur_real_s']:.1f} | {M['fps_real']:.0f} | {f(fq)} | {f(M['speed_implied_mps'])} | "
                f"{M['footfall_order']} | {f(M['duty_sweep'].get('HL'))}/{f(M['duty_sweep'].get('FL'))} ({f(dh)}/{f(df)}) | {f(M['duty_height'].get('HL'), k='duty_height')} | "
                f"{f(M.get('pelvis_bob_cm'), 1, 'pelvis_bob_cm')} | {f(M['trunk_pitch_pp_deg'], 1, 'trunk_pitch_pp_deg')} | {M["L_drift_p5_p95_pct"][0]:+.0f}/{M["L_drift_p5_p95_pct"][1]:+.0f}% ({M["L_p5_p95_pct"][0]:+.0f}/{M["L_p5_p95_pct"][1]:+.0f}) | "
                f"{[k for k, v in M['checks'].items() if not v] or ''}{' withers=' + M['withers_kp'] + ' x' + f(M['withers_ratio']) if M.get('withers_kp', 'back_base') != 'back_base' else ''} |")
print("| clip | pass | s | real fps | cadence Hz | implied v m/s | footfall (phase after ref hind; ref 0.20/0.50/0.70) | duty hind/fore sweep (ref formula) | duty height HL | pelvis bob cm (ref 0.8-2.5) | trunk pitch p-p deg (ref 0-5) | L p5/p95 | failed checks |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
