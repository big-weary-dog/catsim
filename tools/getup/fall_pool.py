"""Records walk falls for the get-up's starts: the shipped walk (a CATWALK1 file) drives the GPU env's cats,
asked random speeds and goals, pushed hard and often on random floor friction; each time a trunk crosses the
fall limits (`getup_env.FALL_HEIGHT`, `FALL_UP`, where the game hands over) its state is kept.

    python fall_pool.py <walk.bin> <out.npz> [--envs 2048] [--steps 3000] [--env-args "..."]

The pool's states are MuJoCo's (qpos, qvel), on flat ground: the GPU env has no slopes or steps.
"""

import argparse
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import getup_env  # noqa: E402
from getup_env import DEV  # noqa: E402


class BinPolicy:
    """A CATWALK1 file's actor (`walk.rs` `Policy`): normalise, clamp ±5, ELU layers, linear output."""

    def __init__(self, path):
        b = open(path, "rb").read()
        assert b[:8] == b"CATWALK1", path
        at = 8
        u = lambda: struct.unpack_from("<I", b, at)[0]
        obs = u(); at += 8
        f = lambda n: torch.tensor(np.frombuffer(b, "<f4", n, at), device=DEV)
        self.mean = f(obs); at += 4 * obs
        self.std = f(obs); at += 4 * obs
        at += 8
        n = u(); at += 4
        self.layers = []
        for _ in range(n):
            i, o = struct.unpack_from("<II", b, at); at += 8
            w = f(i * o).view(o, i); at += 4 * i * o
            bb = f(o); at += 4 * o
            self.layers.append((w, bb))

    def __call__(self, obs):
        x = ((obs - self.mean) / self.std).clamp(-5, 5)
        for k, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if k < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x.clamp(-1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("walk")
    ap.add_argument("out")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--env-args", default="--body 31 --tau-ms 20 --friction 300 1200 --speeds 200 400 "
                    "--goals 500 5000 --push 1.5 1 3 --dr --dr-mass 0.1 --episode 1200")
    a = ap.parse_args()
    envs = getup_env.GetupEnvs(a.envs, seed=7, extra=a.env_args.split())
    envs.collect = True
    pol = BinPolicy(a.walk)
    obs = torch.as_tensor(envs.reset(), device=DEV)
    with torch.no_grad():
        for s in range(a.steps):
            obs, _, _ = envs.step_t(pol(obs))
            if s % 500 == 0:
                print(s, sum(x.shape[0] for x in envs.collected_q), flush=True)
    q = torch.cat(envs.collected_q).cpu().numpy()
    v = torch.cat(envs.collected_v).cpu().numpy()
    np.savez(a.out, qpos=q, qvel=v)
    print("wrote", a.out, q.shape[0], "falls")


if __name__ == "__main__":
    main()
