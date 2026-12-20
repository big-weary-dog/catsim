# physcat GPU env: the cat on MuJoCo Warp (18 Dec)

Goal: a GPU physics env for the same cat (the 31-body since 18 Dec evening; first the 18-body) the learned walk trains on (the shipped ABA engine), at
least 10× faster, so training can scale and a second simulator can make policies more robust. The ABA engine
stays the judge: a policy counts only if it walks there.

Status (18 Dec 18:00): exporter, MJCF, equivalence check, throughput, a drop-in env for learned-walk's
trainer, the walking replay, and GPU fine-tunes judged on the ABA are done: g2 passes learned-walk's
whole criterion on the ABA, gait included (below). The 31-body cat (spine, neck, tail): exported, matched
to the ABA within a millimetre standing, and it trains on the GPU env (section below). The GPU env is now the
only trainer (owner, 18 Dec).

## Stack

MuJoCo Warp 4.2.0 (`mujoco_warp`, Warp 1.20.1) and PyTorch 2.16+cu132 on the RTX 4070, in a venv at
`tools/gpu-learn/.venv` (git-ignored). Both installed and ran on the first try. MJX was not tried.

## Pieces (tools/gpu-learn)

- `export/`: a small Rust crate (its own workspace and a copy of the root's lock, so it reuses the shared
  dependency builds) that reads the cat through `catsim::bench` only:
  - `[--body 31] model <out.json>`: the tree as the ABA engine builds it (`Tree::cat`, or with `--body 31`
    the 31-body as learned-walk's env builds it): per link its parent, origin,
    mass, centre of mass, inertia, hinge axis and range, collision shapes (capsules and paw spheres) with
    their friction against the ground (avian's combine), standing angle, hinge group, slide or hinge, mirror sign, the stance hold's
    stiffness; the spawn; and per hinge the Hill caps (down, up) at full activation from the engine's own
    cap model (`aba.caps.caps`) on a grid of 1° in angle over the range ±0.05 rad and the engine's own rate
    nodes (asinh spacing, ±90 rad/s).
  - `trace <stand|torque|standtorque> <out.json>`: the ABA engine (`Settings::default()`, 240 Hz × 2
    substeps, Hill caps) for 2 s from the spawn, every physics step's state.
- `mjcf.py`: the MJCF from the JSON. A massless axis link (the 31-body's multi-axis joints) folds its joint
  into the child body, so MuJoCo gets one body with several joints in chain order. Rust coordinates kept (Y up, gravity −Y, floor top at y = 0); each body
  frame is its link's origin, unrotated at rest, so MuJoCo's hinge angle is the Rust angle and `xpos` is what
  `Aba::states` reports. No self-contact (the ABA has none). Cat geoms carry priority 1 so their combined
  friction is used as is.
- `sim.py`: `Cat(model, nworld)`. Each physics substep (480 Hz) the caller's hinge torques are boxed by the
  Hill caps (bilinear in the exported table at the hinge's angle and rate) and written to `qfrc_applied` at
  the hinges only. No root forces; no CPU fallback (any GPU error stops the run).
- `equiv.py`: the equivalence check. `bench.py`: throughput.
- `gpu_env.py`: a drop-in for learned-walk's `train.Envs` (the Rust env server): the same observation (87),
  action (34: per hinge an equilibrium and a stiffness scale) and the 18 reward terms of their
  `src/physcat/learn/env.rs`, batched in torch on the GPU, for either body (`--body 31` in the env args:
  observation 251, action 116), with goals, courses and the speed hold (`--goals`, `--course`, `--goal-arc`,
  `--speed-hold`).
  Extra: domain randomisation (`--dr`, `--dr-mass`, `--dr-stiff`, `--dr-latency`), per world. Contact
  softness from `GPU_CAT_SOLREF`. A control step's 8 substeps run as one captured CUDA graph (torch's
  capture with MuJoCo Warp's launches joined to it); `GPU_CAT_GRAPH=0` runs them eagerly (same results to
  the third decimal).
- `cat_train.py`: learned-walk's PPO (their network and mirror maps, imported) with Constraints as
  Terminations on the GPU env's constraint measures (below); its own reward (learned-walk's terms, every
  weight in the stage; the defaults are learned-walk's, so their stages give the same reward); checkpoints in
  their format. Five more terms track the published walk with exp kernels, each weight 0 unless the stage
  sets it: `paw_width` (each loaded paw's offset from its girdle's midline, across the asked heading, against
  half of `gaits.walk.step_width_m`), `swing_cap` (a swinging paw's height over `paw_clearance_m`),
  `pitch_track` (the trunk's pitch about its stride mean against `cat-gait-angles.json` trunk_pitch at the
  clock's LH phase), `back_dip` and `back_rise` (the back line against `body_shape.measures`). Their means and
  the back line in mm go into `train.jsonl` as `track`.
- `exam_watch.py <run>`: judges a run while it trains: every 20 min it snapshots `last.pt` and runs
  learned-walk's exam on the Rust env (20 cats × 30 s, noise 0.1 rad, 7 pass items and 2 gait items), keeps
  the snapshot passing most items (ties: lower gait error) as `exam-best.pt`, and stops the trainer when the
  exam passes or after 3 snapshots without a gain. `best.pt` (seconds × speed) is blind to gait; use
  `exam-best.pt`. Each exam also runs `exam_measures.py`, and its numbers go into `exam.jsonl` and the log line.
  `--nose LO HI` counts the head's median nose-down carriage inside that band as one more item, for the
  ranking and for a pass.
- `exam_measures.py <ckpt>`: what the exam's items do not see, on the same Rust env, cats and noise: the
  head's rate in space (pitch, yaw, roll about the trunk's heading; median and p90) and its nose-down carriage,
  step width fore and hind (left to right paw across the heading while both are loaded; reference 32–35 and
  25–28 mm), swing paw clearance fore and hind, the back line's dip at the withers and rise over the loin
  (against `body_shape.measures`), and the share of hinge-steps at their Hill cap. It measures
  only and does not pass or fail anything.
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

- Walk and steer on the 31-body, trained on the GPU only, judged on the Rust 31-body env.
- Keep every policy judged on the ABA engine (20 cats × 30 s, learned-walk's `eval.py`); a policy that only
  walks on MuJoCo does not count.

## The 31-body cat (18 Dec evening)

The exporter builds the 31-body as learned-walk's env does (`Tree::anatomy31_tissue`, limbs at the stance's angles,
the trunk's pelvis and thorax as rear and front, `Pad::cat` in the settings): 59 links (31 bodies and 28
massless axis links), 58 driven joints, 4.0 kg; in MuJoCo 64 dofs and 46 geoms.

Equivalence against the ABA, 2 s from the spawn:

| | stand | stand + half the open-loop torque |
|---|---|---|
| COM gap max | 0.6 mm | 0.5 mm |
| pitch / roll gap max | 0.4° / 0.0° | 0.4° / 0.0° |
| hinge gap RMS | 0.1° | 0.1° |
| paw contact agreement | 100 % | 99.8–100 % |
| paw loads | within 0.003 body weights | within 0.003 body weights |

The ABA's open-loop torque trace panics on the 31-body (NaN clamp bounds in the constraint solve), so that
scenario is not compared. Not modelled on the GPU: the pad (MuJoCo's soft contact stands in; the ABA's
Hunt–Crossley pad sinks about 0.07 mm under a standing paw's 9.8 N, so both are near rigid).

Passive tissue (the tissue tree, 19 Dec): each joint's spring k about rest, damper c and armature, as the
exporter reports them, are MuJoCo's joint stiffness k, damping c + h·k (the ABA applies them implicitly, as
MuJoCo's Euler integrator does damping) and added armature; 42 of the 58 joints carry tissue (spine, neck,
tail). The stance hold's stiffness now comes from each link's own isometric cap (`link_cap`), as the Rust
env's. Against the Rust tissue tree, 2 s: stand COM gap 0.7 mm, standtorque 0.7 mm, pitch 0.4°, hinge RMS
0.1°, contact 100 %, loads within 0.004 body weights. Without the tissue on the GPU side the gap is 2.9 mm:
the port is what closes it. The 18-body MJCF is byte-identical.

The same policy judged on both tissue trees (learned-walk's `eval.py`, 20 cats × 30 s, noise 0.1 rad,
`--body 31 --tau-ms 20 --friction 600 1200`):

| w31a | Rust: falls, speed, duty LF RF LH RH | GPU: falls, speed, duty |
|---|---|---|
| best (trained on the tree without tissue) | 5, 0.419, .50 .54 .44 .54 | 2, 0.416, .48 .55 .42 .56 |
| last | 20, 0.386 | 20, 0.389 |

The GPU env now ranks policies as the Rust one does; the GPU is 2–3 falls kinder at the margin.

Reward terms on random actions (64 cats × 40 control steps, the same args): every term within a few per cent
of the Rust env's except power (+25 %) and saturation (0.037 against 0.019), the Hill-cap gaps known from the
18-body.

Throughput (bench, physics only): 34 000 / 65 000 / 72 000 control steps/s eagerly at 1 024 / 4 096 / 8 192
worlds; as a CUDA graph about 115 000, saturated from 4 096. In training with learned-walk's PPO (4 096
worlds, everything counted): 55 000–64 000 control steps/s, against the Rust 31-body env's 7 400 (1 024
envs, 16 threads): about 8×.

Training: learned-walk's `train.py` from scratch, `--body 31 --tau-ms 20 --friction 600 1200`, reaches its
walk stage in 90 iterations (2 min); by iteration 150 episodes last 9.8 s of 10 with 6 % falls. Without the
20 ms action filter every episode falls in its first 0.15 s.

## Constraints as Terminations (CaT)

`cat_train.py` follows Chane-Sane et al., "CaT: Constraints as Terminations for Legged Locomotion" (2024):
each constraint i gives c_i ≤ 0 when kept; a step's termination chance δ = max_i p_i^max · clip(c_i⁺ /
c_i^max, 0, 1), c_i^max a running reference (EMA 0.95 per iteration [E]); the reward (made non-negative
by `--shift`, then clipped at 0) is scaled by 1 − δ and δ enters GAE as a soft done. Hard constraints have
p^max = 1; soft ones ramp from 0.05 to 0.25 over 1 500 iterations (the paper's soft range).

Deviation from the paper: c_i^max is the batch's 99th percentile over the violating steps, not its maximum
(since c6). With the maximum, one rare huge violation (a cat tumbling, a clearance of −20 mm) set c^max, and
every ordinary violation then scaled to a δ near zero (the audit's "c^max dilution").

| constraint | limit | kind | source and why |
|---|---|---|---|
| touch | no non-paw shape within 1.5 mm of the floor (measure: mm under that line) | soft (hard cut every return short: see below) | learned-walk's criterion "no body on floor"; 1.5 mm is the GPU's line for the ABA's 0.5 mm (g2 above) |
| load, per paw | stride-averaged load ≥ 0.15 body weights | soft [E] | the standing ABA cat's paws carry 0.23–0.27 each; 0.15 over a stride rules out a leg carried or only tapped down |
| stance, swing, per paw | each phase ≤ 1.5 stride periods | soft | a leg must cycle: no stance held or swing hung for longer than a stride and a half |
| clearance | lowest link without a paw ≥ 5 mm over the floor (measure: mm under); `--clear-mm` sets the line (c6b: 7) | soft | the exam's own "no body on floor" line (learned-walk's `eval.py`); `touch` is the exam's contact count |
| head rate in space, pitch yaw roll | ≤ 50, 60, 30 °/s | soft | Zubair et al. 2016 ("Head movement during walking in the cat", Neuroscience 332, PMC4986613; three cats at 0.5–0.65 m/s): maximal head pitch velocity 20–50 °/s; roll oscillates 1.5–3° per stride, so about 30 °/s at the ~3 Hz step [E]; yaw has no number there and steering to goals needs some [E]. Since c6 the yaw limit is raised by the turn the goal asks (the heading error over 1 s [E]). The audit found a 0.5 m turn at 0.4 m/s is already 46 °/s of body yaw |
| head carriage in space | the skull's nose-down angle 5–35° | soft | the same paper: 10–30° nose-down while walking, 5° more each side [E]. In space, since c6c: c6 used the head's pitch on the trunk (−7° to +20° about rest, where the skull points 28° nose-down), and while that band was ramping in, c6b carried its nose 61–63° down |
| head on trunk, yaw roll | within 15°, 10° of rest | soft | the paper's roll 0 ± 10° (in space); yaw [E]. Head-on-trunk is the owner's ask: the cat must not balance by swinging its head |
| height | trunk 0.85–1.10 × standing height | soft [E] | no cat data in the repo or sources; bounds a crouch or vault |
| pitch | ≤ 10° | soft [E] | as above |
| roll | ≤ 8° | soft [E] | as above |

The gait criteria (duty, footfall phases) stay out of the constraints: they are the judge's. Torque is not one:
the env boxes every torque at its Hill cap (so "delivered ≤ 1.02 × cap" can never be broken), and against the
isometric cap a lengthening or saturated muscle (58 % of w31a's steps) is normal use, which would dominate δ.

On w31b's policy (tree without tissue), the share of steps violating: touch 7.5 %, roll 6.3 %, loads 0.2–0.4 %,
pitch 0.1 %, stance, swing and height 0. On w31a best on the tissue tree: touch 9.3 %, roll 7.3 %, loads
0–2.6 %, height 0.7 %, pitch 0.4 %. On c5's exam-best (before the head constraints): head rate over its limit in 75 % (pitch), 78 % (yaw)
and 99 % (roll) of steps, the head off the trunk's band in 89–100 %: median roll rate about 400 °/s. A standing
cat holds every head measure inside its limit, so this is the walk swinging the head for balance.

## c6: the audit's reward, from c5 (19 Dec)

The reward audit (`reports/reward-audit/reward-audit.md`) weighed every term against the exam, the gait table
and what is cat-like. c6's stage, term by term:

| term | c5 | c6 | why |
|---|---|---|---|
| alive | 0.5 | 1.5 | upright and height folded in. Both were constants (std 0.006 and 0.016) once the pitch, roll and height constraints held posture. CaT needs a non-negative reward to cut |
| upright, height | 0.5, 0.5 | 0 | as above: the pitch, roll and height constraints own them |
| track, pull, vz, heading, reach, act_rate, periodic, style | 1, 1, 1, 2, 30, 0.15, 1, 3 | unchanged | live and not in conflict. pull is the only speed gradient near v\*. periodic's stance half pulls duty up toward the table. style is how the gait table enters (the clock phases change in c7, not here) |
| power | 0.02 | 0.02 | the only effort term. First measure which hinges sit at the cap (now in `exam_measures`) |
| yaw_rate | 0.2 | 0 | conflicts with steering to goals, and penalises the thorax's yaw at stride frequency |
| slip | 1 | 0 | stance_speed and swing_load already cover a planted paw sliding. slip's only distinct effect pays an early lift, one of the terms that held every duty below the table |
| air | 5 | 0 | pays any duty at or below the table and less above it, so with scatter it pushes duty low. contact_ok pays the table's swing timing both ways |
| touch | 1 | 0 | the touch and clearance constraints own it, graded |
| cap | 60 | 0 | dead on the GPU: the env boxes every torque at its cap |
| track_rel | 0.3 | dropped | a no-op at 0.4 m/s (0.3 × 0.4 is under the 0.25 floor) |

Two runs from c5's exam-best (it 5350), 3 h each, with shift 0.3, 50 critic-only iterations, the noise ramp
30 → 150 mrad over 3 000 iterations, and pushes of 0.25 m/s every 2–5 s:

- c6a: the reward cut only. The head and clearance constraints are skipped (`--skip head_,neck_,clearance`),
  so the reward's effect can be read alone.
- c6b: c6a plus the head constraints, their limits ramped from where c5 holds its head (`--head-from 0.9`),
  and the clearance constraint with a 7 mm line. The exam's line is 5 mm, and soft p^max 0.25 will not hold a
  single dip out of 20 cats × 30 s, so training keeps a 2 mm margin, as touch keeps one.

Results so far (exam: 20 cats × 30 s, noise 0.1 rad, the Rust env):

- c6a's exam-best is it 5730: 8/9 items, gait error 0.121, 0 falls, 0.367 m/s. It fails only
  no_body_on_floor. Its head still flails (roll p90 765 °/s). Its watcher stopped it at it 6690 after three
  exams without a gain.
- c6b passes the whole exam at it 7290: 9/9 items, gait error 0.029, 0 falls, 0.377 m/s, duty
  .77/.75/.69/.69 (LF RF LH RH). Its head rate p90 is 61/92/76 °/s pitch/yaw/roll (c5: 476/343/705). Its nose
  is still carried 49° down in space, and its step width is 122 mm fore and 133 mm hind (reference 32–35 and
  25–28; the model's rest stance is itself 80 and 150). Its watcher stopped it on the pass. Before the pass,
  c6b's exams at it 6320–6980 failed only no_falls and no_body_on_floor.
- Every fall and floor touch traced in c6b's and c6c's failing exams (c6b it 6320, 6980; c6c it 7570) came from
  the same event: a cat steering to its goals walks off the side of the exam's floor. Learned-walk's env turned
  the bench ground (20 m × 500 m) so that its length ran along the start heading, so the floor ended at
  x = ±10 m (since then it is a 100 m square about the start, and goals are drawn at least 2 m inside it).
  Both of c6b's falls are at |x| = 10.08 m, the left fore
  paw stepping past the edge. While walking on the floor, no link without a paw comes within 5 mm of it.
- c6c, from c6b's exam-best: the head's carriage measured in space (table above), its limits ramped from the
  policy's 99th percentile over 1 500 iterations, and the head constraints at half the soft p^max (six of them
  bind at once; c6b fell in every episode for about 130 iterations before recovering). Its watcher counts the
  nose band as a tenth item (`--nose 5 35`). It passes at it 7910: 9/9, gait error 0.042, 0 falls, 0.369 m/s,
  duty .75/.75/.68/.68, the nose 32.3° down in space (31.5–33.3), head rate p90 33/51/31 °/s pitch/yaw/roll
  (within Zubair's pitch ≤ 50 and about 30 for roll; yaw has no number there).

## Steering on courses (c7)

The course judge (learned-walk's `course.py`: 20 courses of 4–6 goals, each 0.5–5 m from the last at any
bearing, 90 s; the pass in `catsim-skills-tasks.md` is 18 of 20 finished and 0 falls) on c6b's pass: 15 of 20
finished, 87 of 98 goals, 5 falls. The falls are on hairpins, just after a goal when the next one lies behind;
c6 trained only on goals within ±90° of the heading.

c7s (from c6b's pass) and c7c (from c6c's pass) train on the course's goals: 0.5–5 m, any bearing, with c6c's
head constraints. Their watchers keep the exam and the nose band; each exam snapshot also runs the course judge.

| run, it | exam | nose-down | head rate p90 °/s | courses | goals | falls |
|---|---|---|---|---|---|---|
| c6b pass, 7290 | 9/9, gait error 0.029 | 49° | 61/92/76 | 15/20 | 87/98 | 5 |
| c7s, 7960 | 9/9, 0.026 | 42° (out of band) | 63/68/81 | 19/20 | 97/98 | 1 (a goal past the old floor's edge) |
| c7s, 8290 | 9/9, 0.012 | 38.7° (out of band) | | 20/20 | 98/98 | 0 |
| c6c pass, 7910 | 9/9, 0.042 | 32.3° | 33/51/31 | 17/20 | 90/98 | 0 |
| **c7c, 8200** | **9/9, 0.049, nose in band** | **31.3°** | 59/68/46 | **20/20** | **98/98** | **0** |

c7c at it 8200 meets both bars: the exam with the nose in band, and the course's (≥ 18 of 20 finished, 0
falls), at 0.357 m/s on the exam and a mean course finish of 42.6 s. Its watcher stopped it on the pass. The rows from c7s it 8290 on are judged on the 100 m floor; on it, every
earlier exam repeats and c7s it 7960 finishes all 20 courses. c7s was stopped at it 8810 (7/9, falls).

## Commands

    cd tools/gpu-learn/export && nice -n 10 cargo build          # the binary lands in the shared target dir
    E=/var/tmp/dog/catsim-target/debug/catsim-gpu-export; D=.scratch/gpu
    $E model $D/model.json            # the 31-body: $E --body 31 model (and trace) into .scratch/gpu31
    for s in stand torque standtorque; do $E trace $s $D/$s.json; done
    tools/gpu-learn/.venv/bin/python tools/gpu-learn/equiv.py $D/model.json $D --out $D/eq
    tools/gpu-learn/.venv/bin/python tools/gpu-learn/bench.py $D/model.json --worlds 1024 2048 4096 8192

The venv: `python3 -m venv --without-pip`, get-pip, then `pip install mujoco mujoco-warp matplotlib` and
`pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132`. MuJoCo Warp's `nconmax` and
`njmax` are per world (passing a total made 1 024 worlds take 4.9 GB of host memory).
