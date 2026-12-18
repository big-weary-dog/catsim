# physcat GPU env: the 18-body cat on MuJoCo Warp (18 Dec)

Goal: a GPU physics env for the same 18-body cat the learned walk trains on (the shipped ABA engine), at
least 10× faster, so training can scale and a second simulator can make policies more robust. The ABA engine
stays the judge: a policy counts only if it walks there.

Status (18 Dec 18:00): exporter, MJCF, equivalence check, throughput, a drop-in env for learned-walk's
trainer, the walking replay, and GPU fine-tunes judged on the ABA are done: g2 passes learned-walk's
whole criterion on the ABA, gait included (below).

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
- `gpu_env.py`: a drop-in for learned-walk's `train.Envs` (the Rust env server): the same observation (87),
  action (34: per hinge an equilibrium and a stiffness scale) and the 18 reward terms of their
  `src/physcat/learn/env.rs`, batched in torch on the GPU. Not ported: goals, courses, the speed hold.
  Extra: domain randomisation (`--dr`, `--dr-mass`, `--dr-stiff`, `--dr-latency`), per world. Contact
  softness from `GPU_CAT_SOLREF`. A control step's 8 substeps run as one captured CUDA graph (torch's
  capture with MuJoCo Warp's launches joined to it); `GPU_CAT_GRAPH=0` runs them eagerly (same results to
  the third decimal).
- `run_learn.py <train|eval|play> args`: runs learned-walk's own script unchanged, its `Envs` swapped for
  the GPU one (`LEARN_DIR` points at their tools/learn).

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
- The walking regime: see the replay below.

Known modelling gaps:
- Hill caps: the table holds the leg's other joints still (`CapModel::caps`); the engine also slows a
  two-joint muscle by the other joint's rate (`caps_moving`). The engine reads caps at the substep's start
  angle and end rate; the GPU env reads them at the substep's start.
- Armature at fixed stance gains (above).
- No pad model (the ABA default is rigid paws too).

## Walking regime: learned-walk's r17 replayed closed-loop (18 Dec)

r17 (`best-it2650.pt`, trained on the ABA only, asked 0.4 m/s) run by learned-walk's `eval.py`, 20 cats ×
30 s, start noise 0.1 rad, unchanged, on each engine:

| | ABA (Rust) | GPU solref 0.005/1 | GPU 0.005/2 | GPU 0.003/1 |
|---|---|---|---|---|
| falls | 0 | 0 | 0 | 0 |
| speed, m/s | 0.398 | 0.405 | 0.407 | 0.406 |
| mean sideways drift, m | 0.057 | 0.157 | 0.174 | 0.180 |
| final heading | 4.0° | 4.3° | 4.2° | 4.2° |
| duty LF RF LH RH | .708 .716 .534 .540 | .678 .692 .530 .540 | .681 .697 .534 .543 | .670 .691 .529 .540 |
| strides/s (all legs) | 1.10–1.11 | 1.10–1.11 | 1.10–1.11 | 1.10–1.11 |
| touchdown phase LF RF LH RH | .24 .73 0 .50 | .21 .71 0 .50 | .21 .72 0 .49 | .19 .72 0 .50 |
| touchdowns/s LF RF LH RH | 1.12 1.13 1.12 1.14 | 1.61 1.34 1.31 1.37 | 1.39 1.30 1.14 1.15 | 1.60 1.28 1.34 1.39 |
| loaded paw slip, m/s | 0.065 | 0.086 | 0.078 | 0.081 |
| control steps with a non-paw link on the floor (of 36 000) | 11 | 612 | 2 058 | 251 |
| learned-walk's pass | yes | no (floor contact) | no | no |

Reading: a policy trained only on the ABA walks on MuJoCo with the same gait: no falls, speed within 2 %,
the same stride rate, footfall order and phases within 0.03 of a stride, duty within 0.03. What differs is
contact: MuJoCo's paws bounce at touchdown (extra touchdowns per second, mostly the left fore), the
cats drift sideways three times as far, and a low link brushes the floor in 1–6 % of steps (the ABA: 11
steps). The ABA → MuJoCo gap in this regime is small enough to train on MuJoCo and judge on the ABA.

## First GPU training, judged on the ABA (18 Dec)

g1: r17 fine-tuned by learned-walk's `train.py` unchanged on the GPU env, 4 096 worlds, 1 h (2 570
iterations), 30 s episodes, `--tau-ms 20 --friction 600 1200` (note: r17 was trained without the 20 ms
action filter; the fine-tune adopted it), DR: mass ±10 %, contact stiffness ×½–×2, latency 0–4 substeps.
Judged by learned-walk's `eval.py`, 20 cats × 30 s, start noise 0.1 rad:

| | ABA: r17 | ABA: g1 last (it 5220), its env args | GPU: g1 last, same args |
|---|---|---|---|
| falls | 0 | 0 | 0 |
| speed, m/s | 0.398 | 0.394 | 0.394 |
| heading | 4.0° | 0.4° | 0.4° |
| sideways drift, m | 0.057 | 0.048 | – |
| duty LF RF LH RH (table .76 .76 .70 .70) | .71 .72 .53 .54 | .75 .76 .65 .65 | .75 .75 .66 .66 |
| touchdown phase LF RF LH RH (table .25 .75 0 .5) | .24 .73 0 .50 | .24 .74 0 .50 | – |
| footfall order / duty criteria | pass / fail | pass / pass | – |
| steps with a non-paw link on the floor (of 36 000) | 11 | 873 | – |
| learned-walk's pass | yes | no: body on floor | |

Reading: an hour of GPU training moved the walk on the ABA where the reward pointed (duty now within the
table's tolerance, heading 0.4°) and it transferred with the same gait: the GPU and ABA numbers agree to
0.01. What did not transfer: a low link brushing the floor, which MuJoCo's soft contact lets through more
cheaply than the ABA's. Without the 20 ms filter the fine-tuned policy falls on both engines (18–19 of 20):
it is the filter, not the engine. The early checkpoint (it 2880) still passes on the ABA without the
filter (0 falls, 0.424 m/s, 0.9°).

g2: g1 fine-tuned 30 min more (2 270 iterations, 160 000 steps/s) with the GPU env's floor-touch line
at 1.5 mm (`--touch-mm 1.5`; the ABA env's is 0.5 mm). On the GPU, g1 kept its limb capsules above 1 mm
in 99.8 % of steps yet touched the ABA's 0.5 mm line in 2.4 %: walking, the ABA's paws sink about 1 mm
deeper than MuJoCo's (standing, both engines put the capsules 1.7–2.2 mm up). Judged on the ABA, 20 cats ×
30 s, `--tau-ms 20 --friction 600 1200`: 0 falls, 0.334 m/s, heading 1.0°, drift 0.039 m, duty .75 .75
.68 .68, touchdown phases .249 .751 0 .498, body on floor 2 of 36 000 steps: every learned-walk criterion
passes, gait included. The cost: speed 0.334 against the 0.4 asked (r17 0.398).

## Throughput (bench.py, 18 Dec 15:35, host load ~20 from the learned-walk trainer, nice 10, 4 CPU threads)

One control step = 8 physics substeps (60 Hz policy, 480 Hz physics, as the ABA's 240 Hz × 2) of the
Hill-capped PD law plus one `forward` for measures; random-walk equilibria, fallen worlds reset.

| worlds | control steps/s | physics substeps/s | vs CPU env (12.3k control steps/s) |
|---|---|---|---|
| 1 024 | 39 300 | 315 000 | 3.2× |
| 2 048 | 85 600 | 685 000 | 7× |
| 4 096 | 166 000 | 1 330 000 | 13.5× |
| 8 192 | 313 000 | 2 500 000 | 25× |

Still near-linear at 8 192, so the GPU is not saturated (Python launch overhead dominates). Not counted:
the PPO update and the reward/observation code.

In training (learned-walk's PPO, 4 096 worlds, everything counted): 77 000 control steps/s eagerly (env 75 %
of the time), 189 000 with the substeps captured as a CUDA graph (env 51 %): 15× the CPU env's 12 300.

## Next

- Win back the speed (0.334 → 0.4) without losing the floor margin.
- Keep every policy judged on the ABA engine (20 cats × 30 s, learned-walk's `eval.py`); a policy that only
  walks on MuJoCo does not count.

## Plan: the 31-body cat (spine, neck, tail; not started)

The 31-body tree is already public through `catsim::bench` (`Tree::anatomy31`, `Tree::anatomy31_slung`,
`AbaCat::new` with per-link groups), and the cap model takes any tree, so the exporter needs no new engine
API. The steps:

1. Exporter: `--tree cat|anatomy31|anatomy31_slung`. Build `AbaCat::new(tree, settings, spawn, angles,
   groups)` with the groups and settings `Live::on31` uses (Hill caps, `Pad::cat`), the spawn from the
   engine's stance. Write every link as now, plus `slide`, and the tree's `springs`.
2. MJCF: a multi-axis joint is a chain of massless links at one origin; in MuJoCo it is one body carrying
   several joints in chain order (pitch, yaw, roll; the sling's three slides then yaw, roll, pitch), which
   is the same kinematics without zero-mass bodies. Slides become `slide` joints.
3. Loop-closing springs (muscles between bodies, pull only, `Spring`): torch forces each substep (point
   forces at their ends through `xfrc_applied`), explicit where the engine is implicit; tendons over joints
   become MuJoCo fixed tendons only if they are two-sided, else the same torch path.
4. Pads: the engine's Hunt–Crossley pad (F = K·δⁿ·(1 + 1.5·α·δ̇)) has no MuJoCo equal. First cut: paw
   solref in direct form (−stiffness, −damping) matched to the pad's stiffness at standing load, and the
   equivalence check reports the paw-load and compression gap. If that gap is large, the paw force moves to
   torch as for springs.
5. Equivalence and walking replay as for the 18-body cat: the stand, open-loop torque, and a 31-body
   policy from body31 replayed on both engines.
6. Throughput is the point here (the 31-body CPU env is about 3× slower). The 18-body env runs at 86 000
   control steps/s with 4 096 worlds while training, 75 % of it in the env, and bench.py shows it limited by
   Python's kernel launches, not the GPU. The substep loop is now one CUDA graph (189 000 steps/s in
   training); next, 8 192+ worlds and the observation/reward code in the graph too. A bigger tree costs more GPU
   time per step but the same number of launches, so the speed-up over CPU should grow with the tree.

## Commands

    cd tools/gpu-learn/export && nice -n 10 cargo build          # the binary lands in the shared target dir
    E=/var/tmp/dog/catsim-target/debug/catsim-gpu-export; D=.scratch/gpu
    $E model $D/model.json; for s in stand torque standtorque; do $E trace $s $D/$s.json; done
    tools/gpu-learn/.venv/bin/python tools/gpu-learn/equiv.py $D/model.json $D --out $D/eq
    tools/gpu-learn/.venv/bin/python tools/gpu-learn/bench.py $D/model.json --worlds 1024 2048 4096 8192

The venv: `python3 -m venv --without-pip`, get-pip, then `pip install mujoco mujoco-warp matplotlib` and
`pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132`. MuJoCo Warp's `nconmax` and
`njmax` are per world (passing a total made 1 024 worlds take 4.9 GB of host memory).
