"""Gallop measures from AcinoSet's FTE 3D cheetah reconstructions, in the same terms as mann/exam.py's gallop rows.

usage: curves.py ACINO_DIR --out DIR
Reads every */fte_pw/fte.pickle under ACINO_DIR and writes
DIR/acinoset-gallop.json (one row per trial) and DIR/acinoset-gallop.png (measures against Froude number).

Pickles are loaded with an unpickler that only admits numpy arrays and dtypes.
Markers in the order AcinoSet's FTE stacks them (src/FTE.ipynb): l/r eye, nose, neck_base, spine, tail_base,
tail mid, tail tip, then shoulder/hip, knee, ankle for l_front, r_front, l_back, r_back.
Frame rate: the raw videos are 90 fps for the 2017 sessions and 120 fps for 2019 (read from the files with ffmpeg). There is no paw marker, and the ankle (wrist, hock) keeps
moving at 0.15-0.3 of body speed through stance, so stance length (duty) is not measured: the stance fraction moved
from 0.12 to 0.21 with the speed threshold. Timing is keyed to the one dip per cycle in each ankle's forward speed
(mid-stance), which does not depend on a threshold: stride frequency and the pair separations come from those dips.
Only straight trials count (body path no more than STRAIGHT longer than its chord), so pitch is well defined.
Cat-equivalent speed is Froude-matched: v_cat = v * sqrt(h_cat / h), h = hip height above the lowest ankle.
"""
import argparse, glob, json, os, pickle
import numpy as np

M = {k: i for i, k in enumerate(
    ["l_eye", "r_eye", "nose", "neck_base", "spine", "tail_base", "tail1", "tail2",
     "l_shoulder", "l_front_knee", "l_front_ankle", "r_shoulder", "r_front_knee", "r_front_ankle",
     "l_hip", "l_back_knee", "l_back_ankle", "r_hip", "r_back_knee", "r_back_ankle"])}
LEGS = ["LF", "RF", "LH", "RH"]  # exam.py's order
ANK = [M["l_front_ankle"], M["r_front_ankle"], M["l_back_ankle"], M["r_back_ankle"]]
DIP_V = 0.7  # a dip must fall below this fraction of body speed
STRAIGHT = 1.03
H_CAT = 0.26  # m, cat hip height (cat-reference stance_hip_height centre)


def safe_load(path):
    class U(pickle.Unpickler):
        def find_class(self, m, n):
            if m.split(".")[0] == "numpy" and n in ("_reconstruct", "ndarray", "dtype", "scalar"):
                return super().find_class(m, n)
            raise pickle.UnpicklingError(f"blocked {m}.{n}")
    with open(path, "rb") as f:
        return U(f).load()


def runs(b):
    out, a = [], None
    for i, x in enumerate(b):
        if x and a is None:
            a = i
        if not x and a is not None:
            out.append((a, i)); a = None
    if a is not None:
        out.append((a, len(b)))
    return out


def fps_of(d):
    return 120.0 if "/2019_" in d else 90.0 if "/2017_" in d else None


def dips(x, lim):
    """Frames of local minima of x below lim, at most one per run below lim."""
    out = []
    for a, b in runs(x < lim):
        if a > 0 and b < len(x):
            out.append(a + int(np.argmin(x[a:b])))
    return out


def trial(path, fps_default, root):
    d = os.path.dirname(path)
    P = np.array(safe_load(path)["positions"], float)  # (n, 20, 3), metres, z up
    fps = fps_of(d) or fps_default
    dt = 1 / fps
    n = len(P)
    body = P[:, [M["neck_base"], M["spine"], M["tail_base"]]].mean(1)
    fwd = body[-1, :2] - body[0, :2]
    dist = float(np.linalg.norm(fwd)); fwd /= max(dist, 1e-9)
    v = dist / ((n - 1) * dt)
    ax = lambda X: X[..., 0] * fwd[0] + X[..., 1] * fwd[1]  # forward coordinate
    av = np.gradient(ax(P[:, ANK]), dt, axis=0)  # (n, 4) ankle forward speed
    path_len = float(np.linalg.norm(np.diff(body[:, :2], axis=0), axis=1).sum())
    ground = float(np.percentile(P[:, ANK, 2], 2))
    hip = P[:, [M["l_hip"], M["r_hip"]]].mean(1)
    sho = P[:, [M["l_shoulder"], M["r_shoulder"]]].mean(1)
    h = float(hip[:, 2].mean() - ground)
    tb, nb = P[:, M["tail_base"]], P[:, M["neck_base"]]
    spine = np.degrees(np.arctan2(nb[:, 2] - tb[:, 2], ax(nb) - ax(tb)))
    # back flexion: angle at the spine marker between tail_base and neck_base (180 = straight)
    sp = P[:, M["spine"]]
    u, w = tb - sp, nb - sp
    flex = np.degrees(np.arccos(np.clip((u * w).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(w, axis=1), -1, 1)))
    out = {"trial": os.path.relpath(os.path.dirname(d), root), "straight": path_len <= STRAIGHT * dist,
           "fps": fps, "frames": n, "seconds": round(n * dt, 3), "speed_mps": round(v, 2),
           "hip_height_m": round(h, 3), "froude": round(v * v / (9.81 * h), 2),
           "cat_speed_mps": round(v * np.sqrt(H_CAT / h), 2)}
    tds = {j: dips(av[:, j], DIP_V * v) for j in range(4)}
    lh = tds[2]
    strides = list(zip(lh, lh[1:]))
    out["strides"] = len(strides)
    if not strides:
        return out
    T = np.array([b - a for a, b in strides]) * dt
    f = float(np.median(1 / T))
    out["stride_hz"] = round(f, 3)
    out["stride_length_m"] = round(v / f, 3)
    out["stride_length_hips"] = round(v / f / h, 2)
    out["cat_stride_hz"] = round(f * np.sqrt(h / H_CAT), 2)  # Froude-matched: frequency scales as sqrt(g/h)

    def pp(x):
        r = []
        for a, b in strides:
            y = x[a:b + 1] - np.linspace(x[a], x[min(b, n - 1)], b + 1 - a)
            r.append(float(np.ptp(y)))
        return round(float(np.median(r)), 4)

    out["pelvis_bob_pp_m"] = pp(hip[:, 2])
    out["pelvis_bob_pp_hips"] = round(out["pelvis_bob_pp_m"] / h, 3)
    out["withers_bob_pp_m"] = pp(sho[:, 2])
    out["spine_pitch_pp_deg"] = pp(spine)
    out["back_flex_pp_deg"] = pp(flex)
    ph = {leg: [] for leg in LEGS}
    for a, b in strides:
        for j, leg in enumerate(LEGS):
            ph[leg] += [((t - a) / (b - a)) % 1 for t in tds[j] if a - (b - a) / 4 <= t < b - (b - a) / 4]
    cm = lambda x: (round(float(np.arctan2(np.mean(np.sin(2 * np.pi * np.array(x))),
                                            np.mean(np.cos(2 * np.pi * np.array(x)))) / (2 * np.pi) % 1), 3)
                    if x else None)
    p = {leg: cm(ph[leg]) for leg in LEGS}
    out["phase"] = p
    circ = lambda x: round(min(x % 1, 1 - x % 1), 3)
    out["hind_sep"] = circ(p["RH"]) if p["RH"] is not None else None
    out["fore_sep"] = circ(p["RF"] - p["LF"]) if None not in (p["RF"], p["LF"]) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=None, help="frame rate for sessions not dated 2017 or 2019")
    a = ap.parse_args()
    rows, skipped = [], []
    for p in sorted(glob.glob(os.path.join(a.root, "**", "fte_pw", "fte.pickle"), recursive=True)):
        if fps_of(os.path.dirname(p)) is None and a.fps is None:
            skipped.append(p); continue
        rows.append(trial(p, a.fps, a.root))
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "acinoset-gallop.json"), "w"), indent=1)
    plot(rows, os.path.join(a.out, "acinoset-gallop.png"))
    print(len(rows), "trials,", sum(r["strides"] > 0 and r["straight"] for r in rows), "straight with a full stride;", len(skipped), "skipped (no fps)")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in rows if r["strides"] and r["straight"]]
    if not rows:
        return
    x = np.array([r["cat_speed_mps"] for r in rows])
    ms = [("cat_stride_hz", "stride frequency, Hz (cat-scaled)", (2.5, 4.0)), ("hind_sep", "hind pair separation", (0.06, 0.16)), ("fore_sep", "fore pair separation", (0.18, 0.30)),
          ("pelvis_bob_pp_hips", "pelvis bob / hip height", None), ("spine_pitch_pp_deg", "spine pitch p-p, deg", (20, 45)),
          ("back_flex_pp_deg", "back flexion p-p, deg", None)]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (k, t, band) in zip(axs.flat, ms):
        y = np.array([r.get(k) if r.get(k) is not None else np.nan for r in rows], float)
        ax.scatter(x, y, s=12)
        if band:
            ax.axhspan(*band, color="g", alpha=0.12, label="cat band (cat-reference)")
            ax.legend(fontsize=7)
        ax.set_title(t, fontsize=9); ax.set_xlabel("cat-equivalent speed, m/s (Froude)", fontsize=8)
    fig.suptitle(f"AcinoSet FTE cheetah trials ({len(rows)} straight, with a full stride), Froude-scaled to a {H_CAT} m hip cat")
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


if __name__ == "__main__":
    main()
