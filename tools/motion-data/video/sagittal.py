"""Sagittal feature tracks + gait metrics from a SuperAnimal-Quadruped track of a side-view cat.

usage: sagittal.py TRACK.h5 NAME FPS A B [--ts TIME_SCALE] [--pel KEYPOINT] [--out DIR]
  A..B = frame range (inclusive) of the segment inside the tracked video.
  TIME_SCALE = real seconds per video second (slow-motion footage: e.g. 0.2 for 5x slowed down).
Writes DIR/NAME.npz (feature track, see README.md) and DIR/NAME.json (metrics, pass/fail checks).
"""
import json, sys, argparse
import numpy as np
from scipy.signal import savgol_filter, find_peaks
from common import load, LEGS

REF_SH = 0.32  # m, shoulder-hip distance of the reference cat (the aim3d-walks report used the same)
POINTS = ["pelvis", "spine_mid", "withers", "neck_base", "neck_end", "nose", "tail_base", "tail_end"] + \
    [f"{leg}_{j}" for leg in LEGS for j in ("prox", "mid", "paw")]


def interp_nan(a, maxgap=4):
    a = a.copy()
    for k in range(a.shape[1]):
        ok = ~np.isnan(a[:, k])
        if ok.sum() < 2:
            continue
        idx = np.arange(len(a))
        filled = np.interp(idx, idx[ok], a[ok, k])
        # only fill gaps up to maxgap frames
        gap = np.zeros(len(a), bool); run = 0
        for i in range(len(a)):
            run = 0 if ok[i] else run + 1
            gap[i] = run
        runs = np.zeros(len(a), int); r = 0
        for i in range(len(a)):
            r = 0 if ok[i] else r + 1; runs[i] = r
        for i in range(len(a) - 2, -1, -1):  # propagate run length backward over the gap
            if not ok[i] and not ok[i + 1]: runs[i] = max(runs[i], runs[i + 1])
        a[~ok & (runs <= maxgap), k] = filled[~ok & (runs <= maxgap)]
    return a


def pick_withers(xy, lk, sel, pel, thr=0.3, both=0.6, min_frames=10):
    """Withers keypoint for this segment, and |pelvis-kp| / |pelvis-back_base| (None if not measured on the clip).

    back_base (top of the shoulders) is the withers; on dark cats the model hardly sees it (mean likelihood ~0.23),
    so below `thr` fall back to neck_base, ~0.2 L further forward. The ratio is the median over frames where
    back_base, neck_base and the pelvis all have likelihood >= `both`, and needs `min_frames` of them."""
    if np.mean(lk["back_base"][sel]) >= thr:
        return "back_base", 1.0, None
    ok = (lk["back_base"][sel] >= both) & (lk["neck_base"][sel] >= both) & (lk[pel][sel] >= both)
    pe, bb, nb = (xy[k][sel][ok] for k in (pel, "back_base", "neck_base"))
    n = int(ok.sum())
    r = float(np.median(np.linalg.norm(nb - pe, axis=1) / np.linalg.norm(bb - pe, axis=1))) if n >= min_frames else None
    return "neck_base", r, n


def build(xy, lk, a, b, fps, pel="back_end", thr=0.3, withers="back_base"):
    sel = slice(a, b + 1)
    mp = {"pelvis": pel, "spine_mid": "back_middle", "withers": withers, "neck_base": "neck_base", "neck_end": "neck_end", "nose": "nose",
          "tail_base": "tail_base", "tail_end": "tail_end"}
    for leg, (p, m, w) in LEGS.items():
        mp[f"{leg}_prox"], mp[f"{leg}_mid"], mp[f"{leg}_paw"] = p, m, w
    P = np.zeros((b - a + 1, len(POINTS), 2)); C = np.zeros((b - a + 1, len(POINTS)))
    for j, n in enumerate(POINTS):
        p = xy[mp[n]][sel].copy(); c = lk[mp[n]][sel]
        p[c < thr] = np.nan
        P[:, j], C[:, j] = p, c
    flat = interp_nan(P.reshape(len(P), -1)).reshape(P.shape)
    win = max(5, int(round(0.2 * fps)) | 1)
    sm = np.where(np.isnan(flat), np.nan, flat)
    for j in range(len(POINTS)):
        ok = ~np.isnan(sm[:, j, 0])
        if ok.sum() > win:
            sm[ok, j] = savgol_filter(sm[ok, j], win, 2, axis=0)
    return sm, C


# values that depend on L, or on the pelvis-withers line, when the withers is the neck_base fallback (see pick_withers)
L_SCALED = ["hip_height_L", "pelvis_bob_cm", "duty_height", "npz:pos", "npz:pelvis_height"]
LINE = ["trunk_pitch_mean_deg", "trunk_pitch_pp_deg", "withers_bob_cm", "npz:pitch_deg", "npz:seg_angle_deg"]


def analyse(P, C, fps, ts, name, withers=("back_base", 1.0, None)):
    T = len(P); ix = {n: i for i, n in enumerate(POINTS)}
    # heading: flip x so the cat walks to +x; image y points down -> up
    sgn = np.sign(np.nanmedian(P[:, ix["withers"], 0] - P[:, ix["pelvis"], 0]))
    Q = P.copy(); Q[..., 0] *= sgn; Q[..., 1] *= -1
    # SuperAnimal-Quadruped has no withers/pelvis keypoints; from the overlays: back_base is the top of the shoulders
    # (it coincides with neck_end), back_end coincides with tail_base (the rump). pelvis = back_end, withers = back_base,
    # L = |withers - pelvis| (the pelvis-to-withers distance, the brief's normaliser).
    pel, wit = Q[:, ix["pelvis"]], Q[:, ix["withers"]]
    wk, ratio, n_both = withers
    Lt = np.linalg.norm(wit - pel, axis=1) / (ratio or 1.0); L = np.nanmedian(Lt)   # fallback: back to a back_base-length L
    cen = (pel + wit) / 2
    wl = max(3, int(round(fps)) | 1)   # 1 s moving average: perspective / distance drift, not stride-rate keypoint jitter
    Ls = np.convolve(np.pad(Lt, wl // 2, mode="edge"), np.ones(wl) / wl, "valid")
    pos = (Q - pel[:, None, :]) / Ls[:, None, None]         # body-frame (forward, up), origin pelvis, axes horizontal / vertical
    pitch = np.degrees(np.arctan2(wit[:, 1] - pel[:, 1], wit[:, 0] - pel[:, 0]))
    ang = {}
    for leg in LEGS:
        pr, mi, pw = (Q[:, ix[f"{leg}_{j}"]] for j in ("prox", "mid", "paw"))
        for nm, (u, v) in {"upper": (pr, mi), "lower": (mi, pw)}.items():
            d = v - u
            ang[f"{leg}_{nm}"] = np.degrees(np.arctan2(d[:, 1], d[:, 0])) - pitch   # relative to the trunk, 0 = along trunk to the front, -90 = perpendicular down
    # ground: low envelope of the four paws (5th percentile over a 1 s window)
    paws = [Q[:, ix[f"{l}_paw"], 1] for l in LEGS]
    low = np.nanmin(np.array(paws), axis=0)
    w1 = max(3, int(fps * ts * 0 + fps))
    ground = np.array([np.nanpercentile(low[max(0, i - w1 // 2): i + w1 // 2 + 1], 5) for i in range(T)])
    hgt = (pel[:, 1] - ground) / Ls
    # paw fore-aft in the body frame (projection on heading, centre = mean pelvis/withers)
    fa = {l: (Q[:, ix[f"{l}_paw"], 0] - cen[:, 0]) / Ls for l in LEGS}
    M = {"name": name, "frames": T, "fps_video": fps, "time_scale": ts, "fps_real": fps / ts, "dur_real_s": T / fps * ts,
         "shoulder_hip_px": float(L), "L_cv": float(np.nanstd(Lt) / L), "L_p5_p95_pct": [float(np.nanpercentile(Lt, 5) / L * 100 - 100), float(np.nanpercentile(Lt, 95) / L * 100 - 100)],
         "L_drift_p5_p95_pct": [float(np.nanpercentile(Ls, 5) / L * 100 - 100), float(np.nanpercentile(Ls, 95) / L * 100 - 100)],
         "withers_kp": wk, "withers_ratio": ratio, "withers_ratio_frames": n_both,
         "flagged": [] if wk == "back_base" else LINE + ([] if ratio else L_SCALED),
         "mean_core_conf": float(np.mean(C[:, [ix[k] for k in ("pelvis", "withers", "FL_paw", "FR_paw", "HL_paw", "HR_paw")]]))}
    # touchdown / liftoff by zig-zag extrema
    ev = {}
    for l in LEGS:
        x = np.nan_to_num(fa[l], nan=np.nanmedian(fa[l]))
        s = savgol_filter(x, max(5, int(round(0.12 * fps)) | 1), 2)
        # dominant period from the autocorrelation (video frames), then zig-zag extrema one half period apart at least
        z = s - s.mean(); ac = np.correlate(z, z, "full")[len(z) - 1:]; lo_lag = max(2, int(0.3 * fps / ts * ts)); hi_lag = max(lo_lag + 2, len(z) // 2)
        pk, _ = find_peaks(ac[lo_lag:hi_lag]); seg_ac = ac[lo_lag:hi_lag]; good = [p for p in pk if seg_ac[p] >= 0.6 * seg_ac[pk].max()] if len(pk) else []; per_f = lo_lag + (good[0] if good else int(0.8 * fps))   # first strong peak
        rng = np.percentile(s, 95) - np.percentile(s, 5)
        prom = max(0.1, 0.25 * rng)
        td, _ = find_peaks(s, prominence=prom, distance=max(2, int(0.5 * per_f)))
        lo, _ = find_peaks(-s, prominence=prom, distance=max(2, int(0.5 * per_f)))
        ev[l] = (td, lo)
    per, duty, cyc = {}, {}, {}
    for l, (td, lo) in ev.items():
        d = np.diff(td) / fps * ts
        per[l] = float(np.median(d)) if len(d) else None; cyc[l] = int(len(d))
        ds = []
        for i in range(len(td) - 1):
            nxt = lo[(lo > td[i]) & (lo < td[i + 1])]
            if len(nxt): ds.append((nxt[0] - td[i]) / (td[i + 1] - td[i]))
        duty[l] = float(np.median(ds)) if ds else None
    M["cycles"] = cyc; M["period_s"] = per; M["duty_sweep"] = duty
    ps = [v for v in per.values() if v]
    M["period_med_s"] = float(np.median(ps)) if ps else None
    M["cadence_hz"] = 1 / M["period_med_s"] if ps else None
    M["speed_implied_mps"] = float((M["cadence_hz"] / 1.85) ** (1 / 0.59)) if ps else None
    M["stride_len_implied_m"] = float(0.54 * M["speed_implied_mps"] ** 0.41) if ps else None
    # height-based duty: fraction of time the paw is within 0.1 L of the ground line (second estimate, camera must be level)
    M["duty_height"] = {l: float(np.nanmean((Q[:, ix[f"{l}_paw"], 1] - ground) / Ls < 0.1)) for l in LEGS}
    # phase relative to the hind paw with more cycles; others by label
    A = max(("HL", "HR"), key=lambda l: len(ev[l][0])); M["phase_ref_paw"] = A
    ph = {}
    for l in LEGS:
        if l == A: continue
        v = []
        for k in range(len(ev[A][0]) - 1):
            t0, t1 = ev[A][0][k], ev[A][0][k + 1]
            m = ev[l][0][(ev[l][0] >= t0) & (ev[l][0] < t1)]
            if len(m): v.append((m[0] - t0) / (t1 - t0))
        ph[l] = float(np.median(v)) if v else None
    M["phase_after_" + A] = ph
    order = sorted([(0.0, A)] + [(p, l) for l, p in ph.items() if p is not None])
    M["footfall_order"] = " ".join(f"{l}@{p:.2f}" for p, l in order)
    # bob: pelvis height minus a one-stride moving average, 2-98 percentile range
    if M["period_med_s"]:
        w = max(3, int(round(M["period_med_s"] / ts * fps)) | 1)
        if T > w:
            mav = np.convolve(np.pad(hgt, w // 2, mode="edge"), np.ones(w) / w, "valid")
            r = (hgt - mav)[w // 2: -(w // 2)]
            M["pelvis_bob_cm"] = float((np.nanpercentile(r, 98) - np.nanpercentile(r, 2)) * REF_SH * 100)
            wr = (wit[:, 1] - np.convolve(np.pad(wit[:, 1], w // 2, mode="edge"), np.ones(w) / w, "valid"))[w // 2: -(w // 2)] / Ls[w // 2: -(w // 2)]
            M["withers_bob_cm"] = float((np.nanpercentile(wr, 98) - np.nanpercentile(wr, 2)) * REF_SH * 100)
    M["trunk_pitch_mean_deg"] = float(np.nanmean(pitch)); M["trunk_pitch_pp_deg"] = float(np.nanpercentile(pitch, 98) - np.nanpercentile(pitch, 2))
    M["hip_height_L"] = float(np.nanmedian(hgt))
    # checks: >=2 full strides on every paw, steady body length, near/far legs separable (paired-paw phase 0.3..0.7)
    def pair(a_, b_):
        v = []
        for k in range(len(ev[a_][0]) - 1):
            t0, t1 = ev[a_][0][k], ev[a_][0][k + 1]
            m = ev[b_][0][(ev[b_][0] >= t0) & (ev[b_][0] < t1)]
            if len(m): v.append((m[0] - t0) / (t1 - t0))
        return float(np.median(v)) if v else None
    M["phase_HL_HR"], M["phase_FL_FR"] = pair("HL", "HR"), pair("FL", "FR")
    ok_ph = lambda x: x is not None and 0.3 <= x <= 0.7
    ck = {"strides>=2_all_paws": all(c >= 2 for c in cyc.values()),
          "length_drift_20pct": max(abs(M["L_drift_p5_p95_pct"][0]), abs(M["L_drift_p5_p95_pct"][1])) <= 20,
          "far_near_separable": ok_ph(M["phase_HL_HR"]) and ok_ph(M["phase_FL_FR"]),
          "conf>=0.5": M["mean_core_conf"] >= 0.5}
    M["checks"] = ck; M["pass"] = all(ck.values())
    feat = dict(points=np.array(POINTS), pos=pos.astype(np.float32), pitch_deg=pitch.astype(np.float32),
                seg_names=np.array(list(ang)), seg_angle_deg=np.stack(list(ang.values()), 1).astype(np.float32),
                pelvis_height=hgt.astype(np.float32), conf=C.astype(np.float32),
                t_real=(np.arange(T) / fps * ts).astype(np.float32), shoulder_hip_px=Ls.astype(np.float32), fps_real=fps / ts, flipped=bool(sgn < 0))
    return feat, M


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("h5"); ap.add_argument("name"); ap.add_argument("fps", type=float)
    ap.add_argument("a", type=int); ap.add_argument("b", type=int); ap.add_argument("--ts", type=float, default=1.0)
    ap.add_argument("--pel", default="back_end"); ap.add_argument("--out", default="out")
    o = ap.parse_args()
    import os; os.makedirs(o.out, exist_ok=True)
    xy, lk = load(o.h5)
    wk = pick_withers(xy, lk, slice(o.a, o.b + 1), o.pel)
    P, C = build(xy, lk, o.a, o.b, o.fps, o.pel, withers=wk[0])
    try:
        feat, M = analyse(P, C, o.fps, o.ts, o.name, wk)
    except ValueError as e:  # cat not (or hardly) in view: record the failure instead of a track
        json.dump({"name": o.name, "pass": False, "error": f"no usable track: {e}", "dur_real_s": (o.b - o.a + 1) / o.fps * o.ts}, open(f"{o.out}/{o.name}.json", "w"))
        print("fail: no usable track"); sys.exit(0)
    np.savez_compressed(f"{o.out}/{o.name}.npz", **feat)
    json.dump(M, open(f"{o.out}/{o.name}.json", "w"), indent=1)
    print(json.dumps({k: M[k] for k in ("name", "dur_real_s", "cadence_hz", "footfall_order", "pelvis_bob_cm", "checks", "pass") if k in M}, indent=0))
