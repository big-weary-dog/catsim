"""Contact strips of the screener's kept segments, to pick the moving cats by eye before the tracker runs.

usage: strips.py SCREEN_DIR [SCREEN_DIR ...] --out DIR [--per 8] [--rows 8]
One row per segment: --per frames evenly across it, labelled `id t0-t1 travel`; --rows rows per image.
Writes DIR/strips_NN.png and DIR/strips.tsv (image, row, id, t0, t1).
"""
import argparse, glob, json, os, subprocess
import numpy as np
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def grab(ff, path, t, w=240):
    p = subprocess.run([ff, "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", "-vf", f"scale={w}:-2",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    n = len(p.stdout)
    if not n:
        return None
    h = n // (w * 3)
    return np.frombuffer(p.stdout, np.uint8).reshape(h, w, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=8); ap.add_argument("--rows", type=int, default=8)
    a = ap.parse_args()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    segs = []
    for d in a.dirs:
        for l in open(os.path.join(d, "screen.jsonl")):
            r = json.loads(l)
            files = glob.glob(os.path.join(d, "keep", r["id"] + ".*"))
            for s in r.get("segments") or []:
                if files:
                    segs.append((r["id"], files[0], s))
    os.makedirs(a.out, exist_ok=True)
    idx = open(os.path.join(a.out, "strips.tsv"), "w")
    for i0 in range(0, len(segs), a.rows):
        chunk = segs[i0:i0 + a.rows]
        fig, axs = plt.subplots(len(chunk), a.per, figsize=(2.4 * a.per, 1.6 * len(chunk)), squeeze=False)
        for r, (vid, path, s) in enumerate(chunk):
            for c in range(a.per):
                t = s["t0"] + (s["t1"] - s["t0"]) * (c + 0.5) / a.per
                im = grab(ff, path, t)
                ax = axs[r, c]
                ax.axis("off")
                if im is not None:
                    ax.imshow(im)
                if c == 0:
                    ax.set_title(f"{r}: {vid} {s['t0']}-{s['t1']} s, travel {s['travel']}", fontsize=7, loc="left")
            idx.write(f"strips_{i0 // a.rows:02d}.png\t{r}\t{vid}\t{s['t0']}\t{s['t1']}\n")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"strips_{i0 // a.rows:02d}.png"), dpi=80)
        plt.close(fig)
    print(len(segs), "segments")


if __name__ == "__main__":
    main()
