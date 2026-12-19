# Learned walk tools

The cat's gaits are learned by reinforcement learning (PPO) on physcat's ABA engine. No joint angle is
tracked: the policy sets each hinge's PD equilibrium and stiffness, and the engine caps every torque by the
Hill caps. The pass criterion is in `designs/catsim-physcat-learned-walk.md` (fleet hub).

## Setup

    python3 -m venv tools/learn/.venv
    tools/learn/.venv/bin/pip install torch numpy pillow    # CUDA torch for training
    tools/learn/build-env.sh                                  # builds physcat-learn-env, copies it to .scratch/bin

`physcat-learn-env` (`src/physcat/learn/env.rs`) steps many headless cats in parallel and talks to Python
over stdin/stdout; it prints a JSON header (body tree, observation and action sizes, reward terms) first.
Its options (asked speeds, in-episode speed changes, goals, friction, activation lag) are parsed in its `main`.
`--body 31` steps the 31-body cat (three-axis spine, neck, head and tail with their own passive tissue, on
the game's paw pads) instead
of the 18-body; the observation and action are sized from the body's tree, so a policy is for one body. The tools use this checkout's copy in `.scratch/bin` first, because the
shared build folder holds one release binary for every checkout.

## Tools

All of these run headless. Run training under `heavy`.

| Tool | What it does |
|---|---|
| `train.py --out <dir> --env-args "..." --stage '<json>' [--resume <ckpt>]` | PPO training. The stage JSON sets the reward weights. Writes `last.pt`, `best.pt` and one JSON line per iteration to stdout. |
| `eval.py <ckpt> [--speed v] [--noise mrad] [--sweeps n]` | Straight-walk criterion: 20 cats × 30 s with the mean action. Reports falls, speed, heading, every leg stepping, body off the floor and torque caps, plus `gait` (footfall phase and duty against the gait table). |
| `course.py <ckpt> --out <dir>` | Steering: 20 cats walk random waypoint courses. Writes `course.json`, a top-down trace and `course-tape.json`. |
| `play.py <ckpt> --out <dir> [--speed v] [--env-args "..."] [--device cpu]` | Records one cat to a tape for viewing (`--device cpu` leaves the GPU alone). |
| `frames_gif.py <dir> <scene...>` | Turns rendered tape frames into a GIF and an 8-frame sheet. |

To view a tape in the game's 3D renderer (off screen):

    CATSIM_BODY=glb CATSIM_TAPE=<dir>/course-tape.json cargo run --release --bin catsim -- --scene tape-side --out <o>
    tools/learn/.venv/bin/python tools/learn/frames_gif.py <o> tape-side

The `tape-side` and `tape-34` scenes follow the cat from the side and from the front three-quarter view. A tape from
`--body 31` poses the spine, neck, head and tail from their own links.
