"""Runs a trained policy on one cat (its mean action, no noise) and draws a side-view clip.

    tools/learn/.venv/bin/python tools/learn/play.py <checkpoint.pt> --out <dir> [--seconds 10] [--seed 7]

Writes <dir>/<name>.gif (20 fps), <dir>/<name>-sheet.png (a frame every 0.5 s) and prints a JSON summary:
seconds before a fall (or the full run), distance, mean forward speed, and the torque/cap self-check.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import ActorCritic, Envs  # noqa: E402

W, H, SCALE = 640, 360, 900.0  # px, px per m


def rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def draw(poses, info, cam_x, label):
    img = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    ground_y = H - 60

    def px(p):
        # Side view from the cat's right: forward (−z) to the right, up is up.
        return (W / 2 + (-p[2] - cam_x) * SCALE, ground_y - p[1] * SCALE)

    d.line([(0, ground_y), (W, ground_y)], fill=(120, 120, 120), width=2)
    first = math.floor(cam_x - W / 2 / SCALE)
    for k in range(int(first * 10), int((cam_x + W / 2 / SCALE) * 10) + 2):
        x = W / 2 + (k / 10 - cam_x) * SCALE
        d.line([(x, ground_y), (x, ground_y + (12 if k % 10 == 0 else 6))], fill=(120, 120, 120), width=1)
    parents, coms, paws, names = info["parents"], info["coms"], info["paws"], info["names"]
    at = poses[:, :3]
    rot = poses[:, 3:]
    children = {i: [j for j, p in enumerate(parents) if p == i] for i in range(len(parents))}
    order = sorted(range(len(parents)), key=lambda i: 0 if names[i].endswith("_l") else 1)
    for i in order:
        colour = (90, 90, 140) if names[i].endswith("_l") else (40, 40, 40)
        width = 9 if i < 2 else 5
        ends = [at[c] for c in children[i]] or [at[i] + rotate(rot[i], 2 * np.array(coms[i]))]
        for e in ends:
            d.line([px(at[i]), px(e)], fill=colour, width=width)
        if paws[i]:
            c = at[i] + rotate(rot[i], np.array(paws[i][:3]))
            r = paws[i][3] * SCALE
            x, y = px(c)
            d.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=2)
    d.text((8, 8), label, fill=(0, 0, 0))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="clip")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    ck = torch.load(a.checkpoint, map_location=dev)
    envs = Envs(1, 1, a.seed)
    info = envs.info
    net = ActorCritic(envs.no, envs.na).to(dev)
    net.load_state_dict(ck["net"])
    net.eval()
    envs.speed(ck["stage"]["speed"])
    obs = torch.tensor(envs.reset(), device=dev)
    envs.check()
    dt = info["dt"]
    frames, sheet = [], []
    dist, t, fell = 0.0, 0, False
    start = envs.pose()
    every = max(1, round(1 / (20 * dt)))
    cam = -start[0, 2]
    while t * dt < a.seconds:
        pose = envs.pose()
        cam = 0.9 * cam + 0.1 * (-(pose[0, 2] + pose[1, 2]) / 2)
        if t % every == 0:
            frames.append(draw(pose, info, cam, f"{a.name}  t={t * dt:4.1f}s  x={dist:5.2f}m"))
        with torch.no_grad():
            act = net.dist(obs).mean.clamp(-1, 1)
        o, terms, flags = envs.step(act.cpu().numpy())
        t += 1
        if flags[0, 0] or flags[0, 1]:
            fell = bool(flags[0, 0])
            break
        dist = float(-(envs.pose()[0, 2] - start[0, 2]))
        obs = torch.tensor(o, device=dev)
    chk = envs.check()
    envs.close()
    frames[0].save(
        os.path.join(a.out, f"{a.name}.gif"), save_all=True, append_images=frames[1:], duration=50, loop=0
    )
    picks = frames[:: max(1, len(frames) // 10)][:10]
    page = Image.new("RGB", (W * 2, H * ((len(picks) + 1) // 2)), (255, 255, 255))
    for k, f in enumerate(picks):
        page.paste(f, ((k % 2) * W, (k // 2) * H))
    page.save(os.path.join(a.out, f"{a.name}-sheet.png"))
    out = {
        "seconds": t * dt,
        "fell": fell,
        "distance_m": dist,
        "mean_speed": dist / max(t * dt, 1e-9),
        "worst_tau_over_cap": float(chk[0]),
        "hinge_steps_over_cap": int(chk[1]),
        "hinge_steps_checked": int(chk[2]),
        "checkpoint_it": ck.get("it"),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
