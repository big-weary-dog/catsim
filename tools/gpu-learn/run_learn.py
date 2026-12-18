"""Runs one of learned-walk's scripts (tools/learn: train.py, eval.py, play.py) on the GPU env: imports it,
swaps its `Envs` (the Rust env server) for `gpu_env.Envs`, and calls its `main` with the remaining arguments.
Their code runs unchanged.

    python run_learn.py <train|eval|play> [script args...]

`LEARN_DIR` points at the tools/learn to use (default: this checkout's, else learned-walk's worktree).
"""

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def learn_dir():
    for d in (os.environ.get("LEARN_DIR"), os.path.join(ROOT, "tools", "learn"),
              os.path.join(os.path.dirname(ROOT), "learned-walk", "tools", "learn")):
        if d and os.path.exists(os.path.join(d, "train.py")):
            return d
    raise SystemExit("no tools/learn found: set LEARN_DIR")


def main():
    script = sys.argv[1]
    sys.path.insert(0, HERE)
    sys.path.insert(1, learn_dir())
    import gpu_env

    train = importlib.import_module("train")
    train.Envs = gpu_env.Envs
    mod = importlib.import_module(script)
    mod.Envs = gpu_env.Envs
    sys.argv = [f"{script}.py", *sys.argv[2:]]
    mod.main()


if __name__ == "__main__":
    main()
