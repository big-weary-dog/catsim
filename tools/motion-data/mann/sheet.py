"""Contact sheet of a library clip: the 31-body cat drawn from the clip's own poses.

    python tools/motion-data/mann/sheet.py <clip.json> [...] --out <dir> [--model <model.json>]

One PNG per clip (`<name>.png`): two side-view rows of the cat at 10 evenly spaced frames, seen from its left in its own heading frame
(near-side legs dark, stance paws filled),
a top view of the paw prints and the pelvis path, the four paws' heights over time with the planted runs
shaded, and the pelvis height, trunk pitch and nose-down angle. The poses come from the clip's root and hinges
through the cat's forward kinematics, the same way the replay check reads them.
"""

import argparse
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "track"))
sys.path.insert(0, os.path.join(ROOT, "tools", "gpu-learn"))
import walkref  # noqa: E402

COL = {"LF": "tab:blue", "RF": "tab:cyan", "LH": "tab:red", "RH": "tab:orange"}


def pose(ref, f, hinges):
    ref.set_root(np.array(f["root_pos"]), np.array(f["root_quat"]))
    for n, v in zip(hinges, f["hinges"]):
        ref.q[ref.qadr[n]] = v
    ref.fk()
    L = ref.links
    segs = []
    for i, l in enumerate(L):
        if l["parent"] is None:
            continue
        a = ref.d.xpos[ref.body_of[l["parent"]]]
        b = ref.d.xpos[ref.body_of[i]]
        if np.linalg.norm(a - b) > 1e-6:
            segs.append((a.copy(), b.copy(), l["name"]))
    paws = {leg: ref.paw_pos(leg) for leg in walkref.LEGS}
    for leg, (link, _) in ref.paw.items():
        segs.append((ref.d.xpos[ref.body_of[link]].copy(), paws[leg], "paw_" + leg))
    head = ref.pos("head")
    nose = head + walkref.qrot(ref.rot("head"), ref.skull * 0.06)
    segs.append((head, nose, "nose"))
    return segs, paws


def draw(ref, path, out):
    d = json.load(open(path))
    F, H, meta = d["frames"], d["hinges"], d["meta"]
    n = len(F)
    fig = plt.figure(figsize=(18, 15))
    gs = fig.add_gridspec(5, 10, height_ratios=[1.4, 1.4, 1.1, 1, 1])
    picks = np.linspace(0, n - 1, 10).round().astype(int)
    for c, k in enumerate(picks):
        ax = fig.add_subplot(gs[c // 5, 2 * (c % 5):2 * (c % 5) + 2])
        segs, paws = pose(ref, F[k], H)
        # Seen from the cat's left, in its heading frame (forward to the right).
        o = np.array(F[k]["root_pos"])
        fw = walkref.qrot(np.array(F[k]["root_quat"]), np.array([0.0, 0.0, -1.0]))
        fw[1] = 0.0
        fw /= np.linalg.norm(fw)
        X = lambda p: float((p - o) @ fw)
        for a, b, name in segs:
            near = "_l" in name or name.endswith("LF") or name.endswith("LH")
            col = "k" if not any(s in name for s in ("_l", "_r", "paw_")) else ("0.2" if near else "0.6")
            ax.plot([X(a), X(b)], [a[1], b[1]], color=col, lw=1.6 if near else 1.0)
        for j, leg in enumerate(walkref.LEGS):
            p = paws[leg]
            ax.plot(X(p), p[1], "o", ms=5, color=COL[leg], mfc=COL[leg] if F[k]["stance"][j] else "none")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(-0.02, 0.42)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([] if c % 5 else [0, 0.2, 0.4])
        ax.set_title(f"{k / meta['hz']:.2f} s", fontsize=8)
    # Top view: pelvis path and paw positions (stance frames only).
    ax = fig.add_subplot(gs[2, :4])
    R = np.array([f["root_pos"] for f in F])
    ax.plot(R[:, 0], -R[:, 2], color="k", lw=1, label="pelvis")
    P = np.array([f["paws"] for f in F])
    S = np.array([f["stance"] for f in F])
    for j, leg in enumerate(walkref.LEGS):
        ax.plot(P[S[:, j], j, 0], -P[S[:, j], j, 2], ".", ms=2, color=COL[leg], label=leg)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("top view: pelvis path, planted paws (m; forward up)", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    # Footfall diagram.
    ax = fig.add_subplot(gs[2, 4:])
    t = np.arange(n) / meta["hz"]
    for j, leg in enumerate(walkref.LEGS):
        ax.fill_between(t, j + 0.1, j + 0.9, where=S[:, j], color=COL[leg], step="mid")
    ax.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax.set_yticklabels(walkref.LEGS)
    ax.set_xlim(0, t[-1])
    ax.set_title("planted (stance) per paw", fontsize=9)
    ax = fig.add_subplot(gs[3, :])
    for j, leg in enumerate(walkref.LEGS):
        ax.plot(t, 1000 * (P[:, j, 1] - ref.paw_r[leg]), color=COL[leg], lw=1, label=leg)
    ax.set_ylabel("paw height, mm")
    ax.set_xlim(0, t[-1])
    ax.legend(fontsize=7, ncol=4)
    ax = fig.add_subplot(gs[4, :])
    ax.plot(t, 1000 * R[:, 1], color="k", label="pelvis height, mm")
    ax2 = ax.twinx()
    ax2.plot(t, [f["trunk_pitch_deg"] for f in F], color="tab:green", label="trunk pitch, deg (+ nose up)")
    ax2.plot(t, [f["nose_down_deg"] for f in F], color="tab:purple", label="nose-down, deg")
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("s")
    ax.legend(fontsize=7, loc="upper left")
    ax2.legend(fontsize=7, loc="upper right")
    st = meta.get("strides")
    fig.suptitle(f"{meta.get('name', os.path.basename(path))}: {meta['skill']}, {meta['speed_mps']} m/s, "
                 f"{meta['seconds']} s, {st} strides, stride {meta.get('stride_hz')} Hz, duty {meta.get('duty')}, "
                 f"turn {meta.get('turn_deg_s')} deg/s  (source {meta['file']})", fontsize=10)
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, (meta.get("name") or os.path.splitext(os.path.basename(path))[0]) + ".png")
    fig.savefig(fn, dpi=70)
    plt.close(fig)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("GPU_CAT_MODEL31", os.path.join(ROOT, ".scratch", "gpu31",
                                                                                         "model.json")))
    a = ap.parse_args()
    ref = walkref.Ref(a.model)
    for p in a.clips:
        print(draw(ref, p, a.out))


if __name__ == "__main__":
    main()
