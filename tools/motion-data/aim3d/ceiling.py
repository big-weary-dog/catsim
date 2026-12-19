"""The walk prior's kinematic check: can the 31-body cat reach the clips' sagittal angles?

Per angle of `features.NAMES`, three ranges in degrees:

- data: the tier C clips' 5–95 % (`clips.py`'s `frames`);
- reach: what the plant's joint limits allow, from `--samples` poses with every hinge uniform in its range
  (MuJoCo kinematics on the exporter's model), as angles about the standing pose's; trunk pitch is the root's,
  free here but held within ±10° by the trainer's pitch constraint;
- hand: a hand-reward walk's 5–95 % (`--hand <ckpt>`: 20 cats × 10 s on the Rust env at the checkpoint's speed).

An angle is kept when the data's 5–95 % lies inside the reach's 0.5–99.5 %. The verdict and the table print as
Markdown.

    python ceiling.py --data tierC.npz --model model.json [--hand ckpt --env-args "..."]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
GPU = os.path.join(HERE, "..", "..", "gpu-learn")
sys.path.insert(0, GPU)
import features  # noqa: E402
import mjcf  # noqa: E402
import prior  # noqa: E402


def reach(model, samples, seed):
    import mujoco

    spec = json.load(open(model))
    m = mujoco.MjModel.from_xml_string(mjcf.build(spec, 1.0 / 480))
    d = mujoco.MjData(m)
    L = spec["links"]
    body_of = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l["name"]) for l in L]
    for i in reversed(range(len(L))):
        if body_of[i] < 0:
            body_of[i] = body_of[next(c for c, l in enumerate(L) if l["parent"] == i)]
    hinges = [i for i, l in enumerate(L) if l["parent"] is not None]
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, L[i]["name"])] for i in hinges]
    lo = np.array([L[i]["lo"] for i in hinges])
    hi = np.array([L[i]["hi"] for i in hinges])
    stand = np.array([L[i]["stand"] for i in hinges])
    rng = np.random.default_rng(seed)
    pos, quat = [], []
    for s in range(samples + 1):
        q = stand if s == 0 else lo + (hi - lo) * rng.random(len(hinges))
        d.qpos[adr] = q
        mujoco.mj_kinematics(m, d)
        pos.append(d.xpos.copy())
        quat.append(d.xquat.copy())
    pts = prior.PlantPoints(spec, body_of, "cpu")
    f = features.sagittal_angles(pts(torch.tensor(np.array(pos), dtype=torch.float32),
                                     torch.tensor(np.array(quat), dtype=torch.float32))).numpy()
    return f[1:], f[0]


def hand(ckpt, env_args, model):
    sys.path.insert(1, os.environ.get("LEARN_DIR", os.path.join(HERE, "..", "..", "learn")))
    from train import ActorCritic, Envs, load_net

    spec = json.load(open(model))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    envs = Envs(20, 4, 101, extra=env_args.split() + ["--noise", "100"])
    net = ActorCritic(envs.no, envs.na)
    load_net(net, ck["net"])
    envs.speed(ck["stage"]["speed"])
    obs = torch.tensor(envs.reset())
    pts = prior.PlantPoints(spec, list(range(len(spec["links"]))), "cpu")
    out = []
    for t in range(int(10 / envs.info["dt"])):
        pose = torch.tensor(envs.pose())
        f = features.sagittal_angles(pts(pose[..., :3], torch.cat([pose[..., 6:], pose[..., 3:6]], -1)))
        out.append(f.numpy())
        with torch.no_grad():
            o, _, _ = envs.step(net.dist(obs).mean.clamp(-1, 1).numpy())
        obs = torch.tensor(o)
    envs.close()
    # Every sixth control step: the clips' 10 Hz, then their low-pass.
    x = np.array(out)[::max(1, round(0.1 / envs.info["dt"]))]
    return features.lowpass(x).reshape(-1, x.shape[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hand", default="")
    ap.add_argument("--env-args", default="--body 31 --tau-ms 20 --friction 600 1200 --touch-mm 1.5")
    a = ap.parse_args()
    data = np.degrees(np.load(a.data)["frames"])
    r, stand = reach(a.model, a.samples, a.seed)
    r, stand = np.degrees(r), np.degrees(stand)
    h = np.degrees(hand(a.hand, a.env_args, a.model)) if a.hand else None
    dlo, dhi = np.percentile(data, [5, 95], axis=0)
    # The reach about the standing angle, wrapped there (a segment may turn past ±180°).
    rel = (r - stand + 180.0) % 360.0 - 180.0
    rlo, rhi = stand + np.percentile(rel, [0.5, 99.5], axis=0)
    print("| angle | data 5–95 % | plant reach | plant stand | hand walk 5–95 % | reachable |")
    print("|---|---|---|---|---|---|")
    keep = []
    for i, n in enumerate(features.NAMES):
        ok = n != "trunk_pitch" and rlo[i] <= dlo[i] and dhi[i] <= rhi[i]
        hs = "–" if h is None else "%.0f..%.0f" % tuple(np.percentile(h[:, i], [5, 95]))
        rs = "free (root)" if n == "trunk_pitch" else "%.0f..%.0f" % (rlo[i], rhi[i])
        print(f"| {n} | {dlo[i]:.0f}..{dhi[i]:.0f} | {rs} | {stand[i]:.0f} | {hs} | {'yes' if ok else 'NO'} |")
        if ok:
            keep.append(n)
    print("\nreachable:", json.dumps(keep))


if __name__ == "__main__":
    main()
