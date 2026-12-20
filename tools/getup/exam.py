"""Get-up exam: N random falls (drops from random poses and orientations, 0–0.5 m) and N walk falls from the pool,
each one episode of 5 s under the policy's mean action, on the GPU env with no domain randomisation. A success
is `getup_env`'s: standing within 3 s and for 1 s after. Prints one JSON line: success rates and the time to
stand (mean, median, 90th percentile) of the successes.

    python exam.py <ckpt.pt> [--n 100] [--pool <npz>] [--seed 1] [--env-args "..."]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import getup_env  # noqa: E402
import cat_train  # noqa: E402  (getup_env put tools/gpu-learn on the path)


def run(net, n, seed, pool_p, extra):
    e = getup_env.GetupEnvs(n, seed=seed, extra=[*extra, "--episode", "300", "--pool-p", str(pool_p)])
    obs = torch.as_tensor(e.reset(), device=getup_env.DEV)
    with torch.no_grad():
        while len(e.ended_eps) < n:
            obs, _, _ = e.step_t(net.dist(obs).mean.clamp(-1, 1))
    ep = np.array(e.ended_eps[:n], dtype=np.float64)
    t = ep[ep[:, 0] == 1, 1]
    return {"n": n, "success": float(ep[:, 0].mean()),
            "time_to_stand_s": None if t.size == 0 else
            {"mean": round(float(t.mean()), 2), "median": round(float(np.median(t)), 2),
             "p90": round(float(np.percentile(t, 90)), 2)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pool", default="")
    ap.add_argument("--env-args", default="--body 31 --tau-ms 20")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    extra = a.env_args.split()
    probe = getup_env.GetupEnvs(1, extra=extra)
    net = cat_train.ActorCritic(probe.no, probe.na).cuda()
    del probe
    cat_train.load_net(net, ck["net"])
    net.eval()
    out = {"ckpt": os.path.basename(a.ckpt), "it": ck.get("it"), "drops": run(net, a.n, a.seed, 0.0, extra)}
    if a.pool:
        out["walk_falls"] = run(net, a.n, a.seed + 1, 1.0, [*extra, "--pool", a.pool])
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
