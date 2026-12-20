"""Trains a get-up policy: tools/gpu-learn's PPO with Constraints as Terminations (`cat_train.py`, run as it is)
on `getup_env.GetupEnvs`, with the reward swapped for the get-up's standard terms (Lee et al. 2019):

    r = up · (1 + u)/2 + height · min(h, 1) + paws · p − power · P − rate · Δa²

u the trunk's up vector's height, h the trunk height over standing, p the paws-under-body kernel
(each paw near its standing place under the trunk: `getup_env.PAW_SIGMA`, `PAW_DEPTH`), P the mean mechanical power (W) and Δa² the action rate (the walk's
smoothness term). Weights are the stage's (`DEFAULTS` otherwise).

    python train_getup.py --out <dir> [--resume ckpt] [--stage '<json>'] --env-args "..." [cat_train args]

Without `--resume` it writes a fresh network (`init.pt`, its action noise `--init-std`) and resumes from that,
so cat_train trains this stage from scratch rather than its stand stage. Every other argument is cat_train's.
"""

import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "gpu-learn"))
import getup_env  # noqa: E402
import gpu_env  # noqa: E402
import cat_train  # noqa: E402

DEFAULTS = {"up": 1.0, "height": 1.0, "paws": 1.0, "power": 0.005, "rate": 0.01}
STAGE = {"name": "getup", "speed": 0.3, "style": 0.0, "gamma": 0.99, "mirror": 0.0, **DEFAULTS}


def reward(terms, names, stage):
    t = {n: terms[:, i] for i, n in enumerate(names)}
    w = {k: stage.get(k, v) for k, v in DEFAULTS.items()}
    return (w["up"] * 0.5 * (1.0 + t["g_up"]) + w["height"] * t["g_height"].clamp(0.0, 1.0)
            + w["paws"] * t["g_paws"] - w["power"] * t["power"] - w["rate"] * t["act_rate"])


def main():
    argv = sys.argv[1:]
    get = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    out = get("--out")
    os.makedirs(out, exist_ok=True)
    std = float(get("--init-std", "0.3"))
    if "--init-std" in argv:
        i = argv.index("--init-std")
        del argv[i:i + 2]
    if "--stage" not in argv:
        argv += ["--stage", json.dumps(STAGE)]
    if "--resume" not in argv:
        stage = json.loads(get("--stage"))
        info_env = getup_env.GetupEnvs(1, extra=("--body", "31"))
        net = cat_train.ActorCritic(info_env.no, info_env.na)
        with torch.no_grad():
            net.log_std.fill_(math.log(std))
        init = os.path.join(out, "init.pt")
        torch.save({"net": net.state_dict(), "stage": stage, "it": 0, "info": info_env.info}, init)
        del info_env
        argv += ["--resume", init]
    gpu_env.Envs = getup_env.GetupEnvs
    cat_train.reward = reward
    sys.argv = ["cat_train.py", *argv]
    cat_train.main()


if __name__ == "__main__":
    main()
