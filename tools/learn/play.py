"""Runs a trained policy on one cat (its mean action, no noise) and draws a side-view clip.

    tools/learn/.venv/bin/python tools/learn/play.py <checkpoint.pt> --out <dir> [--seconds 10] [--seed 7]
        [--speed v] [--env-args '--body 31 --tau-ms 20'] [--device cpu]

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
from train import ActorCritic, Envs, load_net  # noqa: E402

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
        # A leaf ends at its paw centre if it has one (not twice its centre of mass, which drew the legs
        # through the floor beside the paw), else at twice its centre of mass (the head, the tail).
        tip = np.array(paws[i][:3]) if paws[i] else 2 * np.array(coms[i])
        ends = [at[c] for c in children[i]] or [at[i] + rotate(rot[i], tip)]
        for e in ends:
            d.line([px(at[i]), px(e)], fill=colour, width=width)
        if paws[i]:
            c = at[i] + rotate(rot[i], np.array(paws[i][:3]))
            r = paws[i][3] * SCALE
            x, y = px(c)
            d.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=2)
    d.text((8, 8), label, fill=(0, 0, 0))
    return img


def gait_stats(paws, loads, trunk, dt, names):
    """Each paw's duty factor, touchdowns, and slip (its horizontal speed while loaded); the trunk's
    heading drift and sideways offset. Loads are each paw's ground force over body weight (env obs)."""
    down = loads > 0.05
    vel = np.zeros_like(paws)
    vel[1:] = (paws[1:] - paws[:-1]) / dt
    horiz = np.hypot(vel[..., 0], vel[..., 2])
    out = {}
    for k in range(paws.shape[1]):
        d = down[1:, k]
        touch = int(((~down[:-1, k]) & down[1:, k]).sum())
        # Real steps: swings whose paw rises over 5 mm above its lowest point.
        h = paws[:, k, 1] - paws[:, k, 1].min()
        steps, peak, up = 0, 0.0, False
        for t in range(len(h)):
            if not down[t, k]:
                peak, up = max(peak, h[t]), True
            elif up:
                steps += int(peak > 0.005)
                peak, up = 0.0, False
        out[f"leg{k}"] = {
            "steps_over_5mm": steps,
            "duty": round(float(down[:, k].mean()), 3),
            "touchdowns": touch,
            "stance_slip_mps": round(float(horiz[1:, k][d].mean()) if d.any() else 0.0, 4),
            "swing_lift_mm": round(float((paws[:, k, 1].max() - paws[:, k, 1].min()) * 1000), 1),
        }
    fwd = trunk[:, 1, :3] - trunk[:, 0, :3]
    yaw = np.degrees(np.arctan2(fwd[:, 0], -fwd[:, 2]))
    out["heading_drift_deg"] = round(float(yaw[-1] - yaw[0]), 1)
    out["sideways_m"] = round(float(trunk[-1, 0, 0] - trunk[0, 0, 0]), 3)
    out["legs"] = "LF RF LH RH"
    return out


def draw_gait(loads, dt, path):
    """A footfall diagram: one bar per leg (LF, RF, LH, RH), dark while its paw is loaded."""
    n = len(loads)
    img = Image.new("RGB", (max(n, 200) + 60, 4 * 22 + 30), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for k, name in enumerate(["LF", "RF", "LH", "RH"]):
        d.text((4, 8 + k * 22), name, fill=(0, 0, 0))
        for t in range(n):
            if loads[t, k] > 0.05:
                d.line([(40 + t, 6 + k * 22), (40 + t, 22 + k * 22)], fill=(30, 30, 30))
    for s in range(int(n * dt) + 1):
        x = 40 + s / dt
        d.line([(x, 92), (x, 98)], fill=(0, 0, 0))
        d.text((x - 3, 100), f"{s}", fill=(0, 0, 0))
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="clip")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--speed", type=float, default=None, help="asked speed, m/s (default: the checkpoint's)")
    ap.add_argument("--env-args", default="", help="more env options, e.g. '--body 31 --tau-ms 20'")
    ap.add_argument("--device", default="cuda", help="where the policy runs (cpu leaves the GPU alone)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location=dev)
    envs = Envs(1, 1, a.seed, extra=a.env_args.split())
    info = envs.info
    net = ActorCritic(envs.no, envs.na).to(dev)
    load_net(net, ck["net"])
    net.eval()
    envs.speed(a.speed if a.speed is not None else ck["stage"]["speed"])
    obs = torch.tensor(envs.reset(), device=dev)
    envs.check()
    dt = info["dt"]
    frames, sheet = [], []
    dist, t, fell = 0.0, 0, False
    start = envs.pose()[0]
    every = max(1, round(1 / (20 * dt)))
    cam = -start[info.get("trunk", [0])[0], 2]
    paw_segs = info.get("paw_links") or [i for i, p in enumerate(info["paws"]) if p]
    rear, front = info.get("trunk", [0, 1])
    nh = len(info["hinges"])
    paw_track, loads, trunk, tape = [], [], [], []
    while t * dt < a.seconds:
        pose = envs.pose()[0]
        paw_track.append([pose[i, :3] + rotate(pose[i, 3:], np.array(info["paws"][i][:3])) for i in paw_segs])
        loads.append(obs[0, 10 + 2 * nh : 14 + 2 * nh].cpu().numpy())
        trunk.append(pose[[rear, front]].copy())
        cam = 0.9 * cam + 0.1 * (-(pose[rear, 2] + pose[front, 2]) / 2)
        if t % every == 0:
            frames.append(draw(pose, info, cam, f"{a.name}  t={t * dt:4.1f}s  x={dist:5.2f}m"))
            tape.append(pose.tolist())
        with torch.no_grad():
            act = net.dist(obs).mean.clamp(-1, 1)
        o, terms, flags = envs.step(act.cpu().numpy())
        t += 1
        if flags[0, 0] or flags[0, 1]:
            fell = bool(flags[0, 0])
            break
        dist = float(-(envs.pose()[0][rear, 2] - start[rear, 2]))
        obs = torch.tensor(o, device=dev)
    chk = envs.check()
    envs.close()
    gait = gait_stats(np.array(paw_track), np.array(loads), np.array(trunk), dt, [info["names"][i] for i in paw_segs])
    draw_gait(np.array(loads), dt, os.path.join(a.out, f"{a.name}-gait.png"))
    frames[0].save(
        os.path.join(a.out, f"{a.name}.gif"), save_all=True, append_images=frames[1:], duration=50, loop=0
    )
    # Each body's pose at the clip's frames, for the game view (`--scene tape-side` with CATSIM_TAPE).
    with open(os.path.join(a.out, f"{a.name}-tape.json"), "w") as f:
        json.dump({"dt": every * dt, "goals": [], "frames": tape}, f)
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
        **gait,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
