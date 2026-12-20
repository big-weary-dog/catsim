"""Writes a trained policy's actor as the flat file the game loads (`--physcat-policy <file>`).

    python tools/learn/export_walk.py <checkpoint.pt> <out.bin> [tilt|quiet] [tau_ms]

Layout, little-endian: b"CATWALK1", u32 obs, u32 act, f32 mean[obs], f32 std[obs] (sqrt(var + 1e-8)), u32 stance (0 tilt, 1 quiet: the
stance the cat stood at in training; c7c it8200 is tilt, trained before #157), u32 tau_ms (the env's `--tau-ms`; c7c trained with 20), u32 layers,
then per layer u32 in, u32 out, f32 weight[out][in], f32 bias[out]. Hidden layers are ELU; the observation is
normalised and clamped to ±5 as the trainer does; the output is the mean action (no noise).
"""

import struct
import sys

import numpy as np
import torch

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = {k: v.numpy().astype("<f4") for k, v in ck["net"].items()}
mean, var = sd["norm.mean"], sd["norm.var"]
layers = [(sd[f"actor.{i}.weight"], sd[f"actor.{i}.bias"]) for i in (0, 2, 4, 6)]
with open(sys.argv[2], "wb") as f:
    f.write(b"CATWALK1")
    f.write(struct.pack("<II", len(mean), layers[-1][0].shape[0]))
    f.write(mean.tobytes())
    f.write(np.sqrt(var + 1e-8).astype("<f4").tobytes())
    f.write(struct.pack("<III", {"tilt": 0, "quiet": 1}[sys.argv[3] if len(sys.argv) > 3 else "quiet"],
                        int(sys.argv[4]) if len(sys.argv) > 4 else 0, len(layers)))
    for w, b in layers:
        f.write(struct.pack("<II", w.shape[1], w.shape[0]))
        f.write(w.tobytes())
        f.write(b.tobytes())
print("wrote", sys.argv[2])
