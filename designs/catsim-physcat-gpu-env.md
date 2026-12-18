# physcat GPU env: the 18-body cat on MuJoCo Warp (18 Dec)

Goal: a GPU physics env for the same 18-body cat the learned walk trains on (the shipped ABA engine), at
least 10× faster, so training can scale and a second simulator can make policies more robust. The ABA engine
stays the judge: a policy counts only if it walks there.

Status (18 Dec 15:40): exporter, MJCF, equivalence check and throughput are done. Training on the GPU env has
not started; the coordinator asked for these results first.

## Stack

MuJoCo Warp 4.2.0 (`mujoco_warp`, Warp 1.20.1) and PyTorch 2.16+cu132 on the RTX 4070, in a venv at
`tools/gpu-learn/.venv` (git-ignored). Both installed and ran on the first try. MJX was not tried.

## Pieces (tools/gpu-learn)

- `export/`: a small Rust crate (its own workspace and a copy of the root's lock, so it reuses the shared
  dependency builds) that reads the cat through `catsim::bench` only:
  - `model <out.json>`: the tree as the ABA engine builds it (`Tree::cat`): per link its parent, origin,
    mass, centre of mass, inertia, hinge axis and range, collision shapes (capsules and paw spheres) with
    their friction against the ground (avian's combine), standing angle, hinge group, the stance hold's
    stiffness; the spawn; and per hinge the Hill caps (down, up) at full activation from the engine's own
    cap model (`aba.caps.caps`) on a grid of 1° in angle over the range ±0.05 rad and the engine's own rate
    nodes (asinh spacing, ±90 rad/s).
  - `trace <stand|torque|standtorque> <out.json>`: the ABA engine (`Settings::default()`, 240 Hz × 2
    substeps, Hill caps) for 2 s from the spawn, every physics step's state.
- `mjcf.py`: the MJCF from the JSON. Rust coordinates kept (Y up, gravity −Y, floor top at y = 0); each body
  frame is its link's origin, unrotated at rest, so MuJoCo's hinge angle is the Rust angle and `xpos` is what
  `Aba::states` reports. No self-contact (the ABA has none). Cat geoms carry priority 1 so their combined
  friction is used as is.
- `sim.py`: `Cat(model, nworld)`. Each physics substep (480 Hz) the caller's hinge torques are boxed by the
  Hill caps (bilinear in the exported table at the hinge's angle and rate) and written to `qfrc_applied` at
  the hinges only. No root forces; no CPU fallback (any GPU error stops the run).
- `equiv.py`: the equivalence check. `bench.py`: throughput.

## How the ABA drive is matched

The ABA's PD drive is implicit: τ = k(θ_eq − θ) − (c + h·k)·θ̇⁺ at the substep's end rate. On MuJoCo it is
the explicit law with damping c + h·k plus a joint armature h·(c + h·k) (what the implicit step adds to the
joint's inertia), at the stance hold's gains. The armature is fixed per hinge, so a policy's stiffness scale
(0.25–1.75×) changes the ABA's implicit term but not the armature: a known small mismatch.

## Equivalence (same start, same commands, 2 s; contact solref 0.005 s, solimp 0.95/0.99)

| scenario | COM gap max | COM height at 2 s, ABA / GPU | pitch gap max | roll gap max | hinge gap RMS | paw contact agreement |
|---|---|---|---|---|---|---|
| PD stand (learned-walk's zero action) | 1.4 mm | 0.2235 / 0.2228 m | 0.24° | 0.00° | 0.21° | 100 % all paws; first touchdown 0.067 s in both |
| stand + half the open-loop torque | 1.5 mm | 0.2234 / 0.2226 m | 0.22° | 0.09° | 0.26° | 100 % (paws never lift) |
| open-loop torque alone (cat collapses) | 105 mm | 0.052 / 0.054 m | 15° | 82° | 29° | 79–95 % |

Mean paw loads standing (body weights, LF RF LH RH): ABA 0.271 0.271 0.226 0.226, GPU 0.268 0.268 0.226
0.226. The stiffer solref 0.002 and softer 0.01 give the same picture (stand gaps 1.2 and 2.3 mm).

Honest reading:
- Upright and loaded, the two engines agree to millimetres and fractions of a degree.
- Under pure open-loop torque the cat drops onto its belly in 0.2 s in both (COM height curves overlay to
  0.25 s), and then they diverge: belly, tail and limb capsules sliding on the floor are chaotic, and the
  contact models differ (ABA: rigid PGS contacts with Coulomb friction, erp 0.2; MuJoCo: soft contacts,
  pyramidal cone). MuJoCo's paws also chatter on and off the floor in impacts where the ABA's settle.
- Not yet measured: the walking regime (paws lifting and striking at speed). The transfer eval below is that
  test.

Known modelling gaps:
- Hill caps: the table holds the leg's other joints still (`CapModel::caps`); the engine also slows a
  two-joint muscle by the other joint's rate (`caps_moving`). The engine reads caps at the substep's start
  angle and end rate; the GPU env reads them at the substep's start.
- Armature at fixed stance gains (above).
- No pad model (the ABA default is rigid paws too).

## Throughput (bench.py, 18 Dec 15:35, host load ~20 from the learned-walk trainer, nice 10, 4 CPU threads)

One control step = 8 physics substeps (60 Hz policy, 480 Hz physics, as the ABA's 240 Hz × 2) of the
Hill-capped PD law plus one `forward` for measures; random-walk equilibria, fallen worlds reset.

| worlds | control steps/s | physics substeps/s | vs CPU env (12.3k control steps/s) |
|---|---|---|---|
| 1 024 | 39 300 | 315 000 | 3.2× |
| 2 048 | 85 600 | 685 000 | 7× |
| 4 096 | 166 000 | 1 330 000 | 13.5× |
| 8 192 | 313 000 | 2 500 000 | 25× |

Still near-linear at 8 192, so the GPU is not saturated (Python launch overhead dominates); CUDA-graph
capture and more worlds would go further. Not counted: the PPO update and the reward/observation code.

## Next (not started)

Train learned-walk's reward/obs/action spec with its PPO code on this env, with domain randomisation
(friction, masses, contact stiffness, action latency), and judge every policy on the ABA engine (20 cats ×
30 s, learned-walk's `eval.py` pass criterion). A policy that only walks on MuJoCo does not count.

## Commands

    cd tools/gpu-learn/export && nice -n 10 cargo build          # the binary lands in the shared target dir
    E=/var/tmp/dog/catsim-target/debug/catsim-gpu-export; D=.scratch/gpu
    $E model $D/model.json; for s in stand torque standtorque; do $E trace $s $D/$s.json; done
    tools/gpu-learn/.venv/bin/python tools/gpu-learn/equiv.py $D/model.json $D --out $D/eq
    tools/gpu-learn/.venv/bin/python tools/gpu-learn/bench.py $D/model.json --worlds 1024 2048 4096 8192

The venv: `python3 -m venv --without-pip`, get-pip, then `pip install mujoco mujoco-warp matplotlib` and
`pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132`. MuJoCo Warp's `nconmax` and
`njmax` are per world (passing a total made 1 024 worlds take 4.9 GB of host memory).
