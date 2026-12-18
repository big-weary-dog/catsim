"""Throughput of the GPU cat: physics and control steps/s at several world counts.

Each control step (60 Hz) is 8 physics substeps (480 Hz, the ABA's 240 Hz × 2), each the Hill-capped PD law
from a random walk of equilibria about the stance, then one `forward` for the observation's measures.
Worlds that fall are reset. `--graph` captures the 8 substeps (law, caps and MuJoCo Warp step) as one CUDA
graph.

    python bench.py <model.json> --worlds 1024 2048 4096 8192 [--graph]
"""

import argparse
import time

import torch
import warp as wp

import sim


def run(model, n, reps, graph):
    cat = sim.Cat(model, n)
    cat.reset(noise=0.03)
    c = cat.k * cat.spec["hold_damping_s"]
    eq = cat.stand.expand(n, -1).clone()

    def control():
        for _ in range(8):
            cat.apply(cat.pd(eq, cat.k, c))
            cat.step()

    control()  # compile kernels
    torch.cuda.synchronize()
    g = None
    if graph:
        with wp.ScopedCapture() as cap:
            control()
        g = cap.graph
    torch.cuda.synchronize()
    t0 = time.time()
    falls = 0
    for _ in range(reps):
        eq.add_(0.02 * torch.randn_like(eq)).clamp_(cat.lo, cat.hi)
        if g is not None:
            wp.capture_launch(g)
        else:
            control()
        cat.forward()
        a0, _ = cat.body(0)
        down = a0[:, 1] < 0.6 * cat.stand_height
        falls += int(down.sum())
        cat.reset(down)
        eq[down] = cat.stand
    torch.cuda.synchronize()
    dt = time.time() - t0
    return n * reps / dt, falls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--worlds", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()
    for n in args.worlds:
        ctrl, falls = run(args.model, n, args.reps, args.graph)
        print(f"worlds {n}: {ctrl:,.0f} control steps/s, {ctrl * 8:,.0f} physics substeps/s "
              f"({ctrl * 4:,.0f} ABA-equivalent 240 Hz steps/s), resets {falls}", flush=True)


if __name__ == "__main__":
    main()
