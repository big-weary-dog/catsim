"""Trains the one policy (`one_env.OneEnvs`: walk, stop, stand and get-up in one network) with `cat_train.py` run
as it is: PPO with Constraints as Terminations, the Hill-capped drives, the imitation stage and every option of
cat_train's, from scratch unless `--resume` is given.

The reward per step is the walk's (`cat_train.reward`, the stage's weights: imitation of the stand clip at speed
0 and the walk reference above it, plus the task terms) except while a fallen-start cat has not yet stood
(`getting_up`), where it is the get-up's (`getup_reward`, tools/getup's terms and weights):

    r = (1 + u)/2 + min(h, 1) + p − 0.005 · power − 0.01 · Δa²

u the trunk's up vector's height, h its height over standing, p the paws-under-body kernel. Standing hands the
cat to the walk's reward (several times the get-up's at its best), which is what the get-up is for.

    python one_train.py --out <dir> --stage '<json>' --env-args "... --fallen-p 0.3 --pool <npz>" [cat_train args]
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import one_env  # noqa: E402  (puts tools/getup on the path)
import gpu_env  # noqa: E402
import cat_train  # noqa: E402
import train_getup  # noqa: E402

walk_reward = cat_train.reward


def getup_reward(terms, names, stage):
    return train_getup.reward(terms, names, {})


def reward(terms, names, stage):
    g = terms[:, names.index("getting_up")] > 0
    return torch.where(g, getup_reward(terms, names, stage), walk_reward(terms, names, stage))


def main():
    gpu_env.Envs = one_env.OneEnvs
    cat_train.reward = reward
    cat_train.main()


if __name__ == "__main__":
    main()
