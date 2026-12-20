"""A pose tape (`ref_exam.py`'s, or `tools/learn/play.py`'s for the 31-body cat) drawn as a stick figure, side
and front views together, orthographic and to scale, following the trunk: for judging paw width, paw
paths and the head and back without the skinned mesh. Several tapes go side by side (one column each).

    python tools/track/stick.py <out.gif> <tape.json> [<tape.json> ...] --model <model.json> [--labels a b]

Writes <out.gif> (the tapes' rate) and <out>-sheet.png (a frame every 0.5 s, the first 4 s).
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw

W, H, S = 520, 240, 650.0  # px per panel, px per m


def rot(q, v):
    """Rotate v by q (x y z w)."""
    u, w = np.array(q[:3]), q[3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def panel(frame, model, view, label):
    img = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    L = model["links"]
    P = np.array([f[:3] for f in frame])
    root = (P[0] + P[15]) / 2 if len(P) > 15 else P[0]
    ground = H - 40

    def px(p):
        if view == "side":  # from the cat's right: forward (-z) to the right
            return (W / 2 + (-(p[2] - root[2])) * S, ground - p[1] * S)
        return (W / 2 - (p[0] - root[0]) * 2 * S, ground - p[1] * S)  # from the front (across x2): the cat's right on our left

    d.line([(0, ground), (W, ground)], fill=(160, 160, 160))
    if view == "front":  # 10 mm ticks around the centre line
        for k in range(-5, 6):
            x = W / 2 + k * 0.01 * 2 * S
            d.line([(x, ground), (x, ground + (8 if k % 5 == 0 else 4))], fill=(120, 120, 120))
    paws = {p["link"]: p["paw"] for p in model["paws"]}
    order = sorted(range(len(L)), key=lambda i: (P[i][0] if view == "side" else -P[i][2]))
    for i in order:
        l = L[i]
        left = l["name"].endswith("_l")
        col = (40, 90, 200) if left else (200, 70, 40) if l["name"].endswith("_r") else (40, 40, 40)
        if l["parent"] is not None:
            d.line([px(P[l["parent"]]), px(P[i])], fill=col, width=3)
        if i in paws:
            p = P[i] + rot(frame[i][3:], np.array(paws[i]))
            d.line([px(P[i]), px(p)], fill=col, width=3)
            x, y = px(p)
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col)
        if l["name"] == "head":
            b = next(s for s in l["shapes"] if s["kind"] == "capsule")["b"]
            p = P[i] + rot(frame[i][3:], np.array(b))
            d.line([px(P[i]), px(p)], fill=(0, 0, 0), width=5)
        if l["name"] == "tail_6":
            b = l["shapes"][-1]["b"]
            p = P[i] + rot(frame[i][3:], np.array(b))
            d.line([px(P[i]), px(p)], fill=col, width=3)
    d.text((6, 6), f"{label} ({view})", fill=(0, 0, 0))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("tapes", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    model = json.load(open(a.model))
    tapes = [json.load(open(t)) for t in a.tapes]
    labels = a.labels or [os.path.basename(t) for t in a.tapes]
    dt = tapes[0]["dt"]
    n = min(min(len(t["frames"]) for t in tapes), int(a.seconds / dt))
    frames = []
    for k in range(n):
        im = Image.new("RGB", (W * len(tapes), 2 * H), (255, 255, 255))
        for j, (t, lab) in enumerate(zip(tapes, labels)):
            im.paste(panel(t["frames"][k], model, "side", lab), (W * j, 0))
            im.paste(panel(t["frames"][k], model, "front", lab), (W * j, H))
        frames.append(im)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=round(1000 * dt), loop=0)
    picks = frames[: int(4.0 / dt): max(1, round(0.5 / dt))]
    sheet = Image.new("RGB", (frames[0].width * 2, frames[0].height * ((len(picks) + 1) // 2)), (255, 255, 255))
    for i, f in enumerate(picks):
        sheet.paste(f, ((i % 2) * f.width, (i // 2) * f.height))
    sheet.save(os.path.splitext(a.out)[0] + "-sheet.png")


if __name__ == "__main__":
    main()
