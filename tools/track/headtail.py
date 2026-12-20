"""Head, neck, spine and tail curves of one walk stride, measured from the side-view cat video tracks.

Input: the three clips that passed the video-walk checks (`video-tracks/*.npz`, from tools/motion-data/video:
SuperAnimal-Quadruped, body-frame positions in units of the pelvis-to-withers length L, axes horizontal / vertical).
Per clip: HL touchdowns (the reference stride's phase 0) from the left hind paw's fore-aft position, the same zig-zag
extremum rule as sagittal.py; each stride from one HL touchdown to the next, resampled to PHASES points. Per
quantity the stride mean (and linear drift) is removed, the strides of all clips averaged, and the mean curve kept to
only the harmonics (1 to HARMONICS) whose phase is locked to the touchdown across strides (see phase_locked).

    python tools/track/headtail.py [--out tools/track/headtail-curves.json]

Quantities (phase 0 = LH touchdown, curve = deviation from the stride mean):
- head_height_m   neck_base height above the ground line (the head joint's place), x 0.32 m per L
- head_nose_down_deg   neck_base -> nose below horizontal, in space (scaled to the published 3 deg p-p)
- neck_chord_deg  neck_end (withers) -> neck_base, above horizontal, in space
- spine_flex_deg  pelvis->spine_mid minus spine_mid->withers segment angle (+ = back arched, convex up; scaled to the published 4 deg p-p); clips with
                  spine_mid confidence < 0.5 (qhex) left out
- tail_deg        pelvis(tail base) -> tail_end angle relative to the trunk (+ = tail up); only the chord is tracked
"""

import argparse
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASES = 46
HARMONICS = 3
SH = 0.32  # m per L: the video report's pelvis-to-withers length of the reference cat
# Published peak-to-peak amplitudes (cat-reference.json gaits.walk: head.pitch_pp_deg 3, spine.sagittal_flex_pp_deg
# [0, 4]). The video's measured amplitudes are above them (jitter, and the tracked landmarks are not the published
# head-in-space or vertebral angles), so a measured curve keeps its phase and shape and is scaled down to the
# published value when it exceeds it. Head height (published 15 mm) is already inside its band: not scaled.
PUBLISHED_PP = {"head_nose_down_deg": 3.0, "spine_flex_deg": 4.0}
SPINE_CONF = 0.5
TAIL_CONF = 0.4


def smooth(x, n):
    """Moving average over n (odd) samples, edges held."""
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(x, n // 2, mode="edge"), k / k.sum(), "valid")


def find_peaks(s, prominence, distance):
    """Local maxima at least `prominence` above the higher of the two valleys either side, tallest first, `distance` apart."""
    cand = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] > s[i + 1]]
    keep = []
    for i in cand:
        l = i
        while l > 0 and s[l - 1] <= s[i]:
            l -= 1
        r = i
        while r < len(s) - 1 and s[r + 1] <= s[i]:
            r += 1
        base = max(s[l:i + 1].min(), s[i:r + 1].min())
        if s[i] - base >= prominence:
            keep.append(i)
    keep.sort(key=lambda i: -s[i])
    out = []
    for i in keep:
        if all(abs(i - j) >= distance for j in out):
            out.append(i)
    return np.array(sorted(out), int), None


def touchdowns(pos, pts, fps):
    """HL touchdown frames: HL paw furthest forward in the body frame (centre = mid pelvis-withers)."""
    ix = {n: i for i, n in enumerate(pts)}
    x = pos[:, ix["HL_paw"], 0] - 0.5 * pos[:, ix["withers"], 0]
    x = np.nan_to_num(x, nan=np.nanmedian(x))
    s = smooth(x, max(5, int(round(0.12 * fps)) | 1))
    z = s - s.mean()
    ac = np.correlate(z, z, "full")[len(z) - 1:]
    lo = max(2, int(0.3 * fps))
    seg = ac[lo:max(lo + 2, len(z) // 2)]
    pk, _ = find_peaks(seg, 0.0, 1)
    good = [p for p in pk if seg[p] >= 0.6 * seg[pk].max()] if len(pk) else []
    per = lo + (good[0] if good else int(0.8 * fps))
    prom = max(0.1, 0.25 * (np.percentile(s, 95) - np.percentile(s, 5)))
    td, _ = find_peaks(s, prominence=prom, distance=max(2, int(0.5 * per)))
    return td


def ang(v):
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def wrap(a):
    return (a + 180) % 360 - 180


def features(d):
    pts = [str(p) for p in d["points"]]
    ix = {n: i for i, n in enumerate(pts)}
    P = d["pos"].astype(float)
    g = lambda n: P[:, ix[n]]
    conf = {n: float(np.nanmean(d["conf"][:, ix[n]])) for n in pts[:8]}
    out = {
        "head_height_m": SH * (d["pelvis_height"].astype(float) + g("neck_base")[:, 1]),
        "head_nose_down_deg": wrap(-ang(g("nose") - g("neck_base"))),
        "neck_chord_deg": wrap(ang(g("neck_base") - g("neck_end"))),
        "spine_flex_deg": wrap(ang(g("spine_mid") - g("pelvis")) - ang(g("withers") - g("spine_mid"))),
        "tail_deg": wrap(ang(g("tail_end") - g("pelvis")) - d["pitch_deg"].astype(float)),
    }
    return out, conf, pts


def stride_curves(x, td):
    """Each stride (HL touchdown to the next) resampled to PHASES points, mean and linear drift removed."""
    out = []
    ph = np.arange(PHASES) / PHASES
    for a, b in zip(td[:-1], td[1:]):
        t = np.arange(a, b + 1)
        seg = x[a:b + 1]
        ok = ~np.isnan(seg)
        if ok.sum() < 0.8 * len(seg):
            continue
        seg = np.interp(t, t[ok], seg[ok])
        r = np.interp(a + ph * (b - a), t, seg)
        r = r - np.linspace(0, seg[-1] - seg[0], PHASES, endpoint=False)  # drift to zero across the stride
        out.append(r - r.mean())
    return out


def r95(n):
    """95th percentile of the resultant length of n random phases (Rayleigh: P(R > r) = exp(-n r^2))."""
    return math.sqrt(-math.log(0.05) / n)


def phase_locked(strides):
    """The harmonics 1..HARMONICS of the strides that are locked to the HL touchdown.

    Per harmonic the strides' phasors are averaged; the mean's length over the mean length is R (1 = every stride
    has the same phase). A harmonic is kept only if R exceeds what random phases reach 95 % of the time, with the
    coherent amplitude (the mean phasor), so the jitter of a few px and the strides' own timing noise average out
    instead of filling the curve. Returns the curve (PHASES points) and a per-harmonic table.
    """
    n = len(strides)
    F = np.array([np.fft.rfft(s) / PHASES * 2 for s in strides])[:, 1:HARMONICS + 1]
    mean = F.mean(0)
    R = np.abs(mean) / np.abs(F).mean(0)
    keep = R > r95(n)
    t = np.arange(PHASES) / PHASES
    curve = sum(np.abs(mean[k]) * np.cos(2 * np.pi * (k + 1) * t + np.angle(mean[k])) for k in range(HARMONICS) if keep[k])
    curve = np.zeros(PHASES) + curve
    table = [{"harmonic": k + 1, "R": round(float(R[k]), 3), "amp": round(float(np.abs(mean[k])), 5),
              "amp_per_stride_mean": round(float(np.abs(F[:, k]).mean()), 5),
              "phase_deg": round(float(np.degrees(np.angle(mean[k]))), 1), "kept": bool(keep[k])}
             for k in range(HARMONICS)]
    return curve, table, r95(n)


def build(feat_dir):
    clips = {}
    for p in sorted(glob.glob(os.path.join(feat_dir, "*.npz"))):
        name = os.path.basename(p)[:-4]
        d = np.load(p, allow_pickle=True)
        fps = float(d["fps_real"])
        feats, conf, pts = features(d)
        td = touchdowns(d["pos"].astype(float), pts, fps)
        clips[name] = (feats, conf, td, fps)
    res = {}
    for q in ("head_height_m", "head_nose_down_deg", "neck_chord_deg", "spine_flex_deg", "tail_deg"):
        allv, per = [], {}
        for name, (feats, conf, td, fps) in clips.items():
            if q == "spine_flex_deg" and conf["spine_mid"] < SPINE_CONF:
                continue
            if q == "tail_deg" and conf["tail_end"] < TAIL_CONF:
                continue
            s = stride_curves(feats[q], td)
            per[name] = len(s)
            allv += s
        curve, table, thr = phase_locked(allv)
        raw = float(np.ptp(curve))
        k = min(1.0, PUBLISHED_PP[q] / raw) if q in PUBLISHED_PP and raw > 0 else 1.0
        curve = curve * k
        res[q] = {"mean": curve.round(5).tolist(), "pp": float(np.ptp(curve)), "measured_pp": raw, "scale": round(k, 4), "strides": len(allv),
                  "strides_per_clip": per, "R_threshold_95": round(thr, 3), "harmonics": table,
                  "locked": any(h["kept"] for h in table)}
    return {"phases": PHASES, "harmonics": HARMONICS, "scale_m_per_L": SH, "phase0": "LH touchdown",
            "clips": {n: {"fps": c[3], "HL_touchdowns": len(c[2]), "conf": {k: round(v, 2) for k, v in c[1].items()}}
                      for n, c in clips.items()}, "curves": res,
            "doc": __doc__.split("Quantities")[1].strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=os.path.join(HERE, "video-tracks"))
    ap.add_argument("--out", default=os.path.join(HERE, "headtail-curves.json"))
    a = ap.parse_args()
    out = build(a.feat)
    json.dump(out, open(a.out, "w"), indent=1)
    for q, v in out["curves"].items():
        print(q, "strides", v["strides"], "pp", round(v["pp"], 4), "locked", v["locked"],
              [(h["harmonic"], h["R"], h["amp"], h["kept"]) for h in v["harmonics"]], "thr", v["R_threshold_95"])


if __name__ == "__main__":
    main()
