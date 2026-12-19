# physcat learned skills: every remaining task, one task interface, a GPU schedule (design, 18 Dec)

Goal: prepare every learned-skill task left in M6 (parts 2–6) so the RTX 4070 trains without pause. Each task
gets a reset distribution, scene, commands, observation, reward terms, termination, and an eval with a written
pass criterion. All of these come from one task interface that the GPU env and the Rust judge share. Then:
how skills compose, the GPU schedule, and the worker split.

This is a design only. Nothing here is built yet.

Read for this: M6.md; `designs/catsim-physcat-learned-walk.md` (hub) and `designs/catsim-physcat-gpu-env.md`;
the gpu-physics and learned-walk hourly logs; the physics and training audits, `critic-learned-walk.md` and
learned-walk's `audit-response.md`; the hand-built righting, landing, get-up, jump and G1 code and gates in
`src/physcat`; `assets/reference/cat-reference.json` (`gaits`, `jump`, `landing`, `righting`).

Tags: [M] measured cat data, [D] derived from measured data, [E] estimate with no cat measurement. These are
the reference file's own confidence tags.

## 0. Facts that shape the plan

1. **The judge is the ABA engine, the trainer is MuJoCo Warp.** g2 was trained on the GPU and passes every
   learned-walk criterion on the ABA (0 falls, gait included). The two engines agree to millimetres when the cat
   is upright and loaded. Once bodies slide on the floor they diverge (open-loop collapse: 105 mm, 82° roll).
   So transfer is proven for walking only. Get-up, falls and landings are exactly the regime where the engines
   disagree. Every task in that regime gets an early transfer check on the ABA (§2, "canary").
2. **The hand-built skills run on the 31-body cat** (`Tree::anatomy31`, Hill caps). This covers righting
   (`righting/mod.rs:336`), landing (`landing/scenes.rs:158`), get-up and jump. Their gates are the bar, so
   "beats the hand-built gate" can only be judged on the 31-body cat. An 18-body result is a first proof, not a
   replacement.
3. **The 18-body cat cannot air-right.** Its spine is one lumbar pitch hinge: no torsion, no neck, no tail.
   Air-righting needs the front and rear halves to counter-rotate (Marey 1894 [M]; front 90° against rear 10°,
   Kane & Scher 1969 [E]). So righting waits for the 31-body cat. Landing an upright drop does not.
4. **The plant's jump ceiling is far under a real cat's.** On the current Hill caps, the best searched
   take-off is 2.0 m/s (vertical 1.9), with a COM rise of 0.19 m (`jump/REPORT.md`, "Both joints' rates").
   Real cats reach 3.43 m/s (2.86–4.11) and a 0.61 m rise [M, Harris & Steudel 2002]. The reference's
   reachable ledge is 1.3 m [E] at that speed. At 2.0 m/s the same sum (rise + stretched COM height + fore
   reach) gives about 0.6 m [E]. So **standing jumps onto 0.6–1.0 m ledges are probably out of this plant's
   reach**, whatever the controller. §2c and §2d say what can still reach them (a run-up for gaps, a wall kick
   for height). They also say what the owner must decide if those fall short (§7, decision 1).
5. **The ABA world is boxes only** (`aba/world.rs:14`, `Obstacle::cuboid`, rotated and tilted boxes tested).
   It has no height fields. So every terrain is a set of boxes, and the height map is sampled from boxes.
6. **The second copies already exist.** `tools/gpu-learn/gpu_env.py` repeats `env.rs`'s `TERMS` list, its
   `stride_hz` and its `gait()` table, written out by hand. §1 removes them.
7. **The machine.** RTX 4070, 12 GB. The desktop holds 1.4 GB, so about 10.5 GB is free. The host has 16
   cores, but host load ran 120–300 while this was written, so CPU time is the contended resource, not GPU
   memory. One training run of the 18-body cat at 4 096 worlds gives 160–189k control steps/s. Its own bench
   is still near-linear at 8 192 worlds, and Python's kernel launches, not the GPU, set the limit there.

## 1. Concept map: one task interface

```
            src/physcat/learn/task/<task>.rs  (Rust: the ONE definition of each task)
            reset · scene/terrain · commands · obs blocks · terms · done · outcome · criterion
                │                         │                              │
       spec JSON (constants, layout,      │ used directly                │ used directly
       terrain raster, criterion)         ▼                              ▼
                │              physcat-learn-env --task <t>      game (part 6): same obs code
                ▼              (CPU env + JUDGE on the ABA)       feeds the exported policy
   tools/gpu-learn/tasks/<t>.py                  ▲
   (torch batched MIRROR; reads every            │ outcome records
    constant from the spec, none written in)     │
                │                         tools/learn/eval.py --task <t>
                ▼                         (the one judge driver: counts outcomes
   tools/learn/train.py (the one PPO;      against the spec's criterion → pass JSON)
   reward weights: tools/learn/stages/<t>/*.json)
                ▲
   tools/gpu-learn/equiv.py --task <t>: torch obs/terms/done == Rust's on the same ABA states (the parity gate)
```

### Why Rust owns the task

The task must run in three places: the GPU env (training), the ABA env (judging and CPU fine-tunes) and the
game (part 6). The game is Rust and so is the judge. If Rust owns the definition, two of the three share code
outright, and the GPU side holds the only other implementation. The GPU side has to be batched torch anyway.
That leaves exactly two implementations of the formulas, which is the minimum. Two rules keep them from
drifting apart:

- **No constant is written twice.** The Rust task writes a spec JSON. The exporter gets a new mode,
  `catsim-gpu-export task <t> <out.json>`, and the env server's header carries the same content. The spec
  holds the obs layout (block names, sizes, mirror signs), the term names, the gait table rows, the reset
  distribution's parameters, the DR ranges, the command ranges, the terrain tiles and their raster, the
  termination thresholds and the criterion. The torch side reads all of it. A literal like `TERMS = [...]`
  or `def gait(v)` in `tools/gpu-learn` is a review FAIL.
- **Parity is gated.** The env server gains `--trace`. It writes ABA states with Rust's obs, terms and done
  flags. `equiv.py --task <t>` loads those states into MuJoCo Warp `Data`, runs the torch mirror and checks
  obs and terms to 1e-4 relative, with done flags identical. A task is not trainable on the GPU until this
  passes. It runs again whenever either side changes.

### Ownership

| piece | owner (file) | used by |
|---|---|---|
| the `Task` trait: `reset(rng) → start`, `scene() → Terrain`, `commands(rng, t)`, `obs(&mut [f32])`, `terms(&mut [f32])`, `done() → Done{fell, ended, timeout}`, `outcome() → Outcome` (per episode), `criterion() → Criterion` | `src/physcat/learn/task/mod.rs` | env server, game |
| the proprioceptive obs core (gravity, trunk velocity and spin, height over the terrain, hinge angles and rates, paw loads, last action) and the height-map block | `src/physcat/learn/obs.rs` | every task, game |
| each task | `src/physcat/learn/task/{walk,gaits,push,getup,fall,jump,parkour}.rs` | env server |
| terrain: tile generator (boxes from a seed and a difficulty), ABA obstacles, height raster (1 cm) and height-map sampler | `src/physcat/learn/terrain.rs` | tasks, exporter, game |
| spec JSON writer | `src/physcat/learn/spec.rs` | env header, exporter |
| env server (generic over `--task`; `--body 18/31`, DR, action filter, honesty checks every substep) | `src/physcat/learn/env.rs` | train, eval |
| honesty checks: torque ≤ 1.02 × Hill cap on every substep, 0 outside forces except a task's declared disturbances, sweep-count rerun | `env.rs` (as now) | every eval |
| the hand-built judges, reused as-is so the bar is the same code (`fall::failures`, `landing::scenes::failures`, `getup::scenes::failures_within`, `jump::measure::Landing::violation`, G1's scene) | their own files; the recovery and jump workers split each skill loop so a policy can drive it (§5) | the task's `outcome()` |
| PPO, curriculum steps, mirror loss | `tools/learn/train.py` (one trainer, both backends) | all |
| reward weights and curriculum per task | `tools/learn/stages/<t>/*.json` | train |
| judge driver: `eval.py --task <t> <ckpt>`. Runs the Rust env, collects `Outcome`s, applies the spec's `Criterion`, writes `pass.json`. Replaces the walk-only pass logic in `eval.py` and `course.py`. | `tools/learn/eval.py` | everyone; the only pass verdict |
| GPU physics (MJCF from the exported tree and terrain, Hill-capped PD, CUDA graph) | `tools/gpu-learn/{mjcf,sim}.py`, `export/` | GPU tasks |
| GPU task mirror (batched reset, obs, terms, done, from the spec) | `tools/gpu-learn/tasks/<t>.py`; `gpu_env.py` becomes the generic `Envs` over them | train |
| parity gate | `tools/gpu-learn/equiv.py --task` | before any GPU run of a task |
| policy in the game (MLP forward from exported weights, fed by `obs.rs`) | `src/physcat/learn/policy.rs` (part 6; check `candle`/`tract` for Bevy-free inference before hand-writing a 3-layer MLP) | game |

Three things are deliberately absent from the GPU side: pass verdicts, eval statistics and gait-table
judgement. The GPU env only trains. A number from the GPU side is never a result.

### What a task declares

| field | meaning |
|---|---|
| reset | a distribution over start states. It is drawn by physics wherever possible (drop a random pose and let it settle), never from authored poses alone. It can also include **hand-off states** recorded from another skill's episodes (§3). |
| scene | flat ground or a terrain tile: a seed, a type and a difficulty level 0–9. |
| commands | per task: asked speed and yaw rate, goal point, target (ledge edge, gap far side, wall). They are resampled within the episode where the task asks for it. |
| obs | the core plus blocks: `clock` (gait phase sin/cos per leg, from the table), `command`, `height_map`. Blocks a task does not use are absent, not zeroed. |
| terms | named per-step quantities (as `env.rs`'s 18 now). The weights live in stage JSON, not in the task. |
| done | fall, a non-paw body touching (where the task forbids it) and timeout. A timeout is bootstrapped, as now. |
| disturbances | pushes the task applies on purpose. They are logged, and they are the only outside forces the honesty check allows. |
| outcome | the per-episode record that `eval.py` counts: success flag plus the measures the criterion names. |
| criterion | e.g. "20 of 20 seeds succeed; 0 falls; torque ≤ 1.02 cap; same at 120 sweeps". The numbers live in the task, are copied into the spec, and are printed in `pass.json`. |

### Height map

Sample points in the trunk's yaw frame cover 0.30 m behind to 0.90 m ahead and ±0.30 m to the side, at
0.04 m spacing: 31 × 16 = 496 points. Each value is the terrain height relative to the trunk, clipped to
[−1.5, +1.5] m. Legged-gym uses 187 points at 0.1 m for a 0.6 m robot. The cat is 0.4 m long and needs to see
edges and gaps to about a paw's width, hence the finer grid. Both sides sample one raster that `terrain.rs`
makes from the boxes, at 1 cm. The torch side does a nearest lookup into the exported raster, so it never
evaluates boxes itself. A wall shows up as a column taller than the clip. The wall kick also gets the
horizontal distance to the nearest wall face along the heading, from the same raster: a 1D ray march. A real
cat uses vision. The game cat has privileged state, so **no teacher–student distillation to depth** is
needed. All three parkour papers spend a whole phase on that step (Zhuang 2023 DAgger to depth; Cheng 2023
phase 2 scandots → depth; Hoeller 2024 perception module). Skipping it is the largest single saving this
plan has over them.

### Terrain on the GPU

Legged-gym's tile field is used: one MJCF with a grid of tiles, rows by difficulty and columns by type, 6 m
apart. Each world's cat spawns at its own tile. Worlds share the model, so every world holds every box, but
the broadphase drops far boxes. A cat that passes its row's success threshold moves up a row and one that
fails moves down (Rudin 2021's game-inspired curriculum). [Risk] Box count against broadphase cost: the jump
task's first proof measures steps/s with the field against flat ground and keeps the field under a 25 % cost.
Per-world geometry, if MuJoCo Warp batches `geom_pos`/`geom_size`, is the fallback.

## 2. The tasks

The common pass core applies to every task: **20 seeds, the deterministic policy on the ABA, torque ≤ 1.02
× Hill cap on every substep, 0 outside forces beyond declared disturbances, and the same verdict at 120
sweeps as at 30.** The GPU settings carry over from g2: 4 096 worlds, DR on mass ±10 %, contact stiffness
×½–×2, latency 0–4 substeps and friction 0.6–1.2, the 20 ms action filter, and the 1.5 mm floor-touch line.

A **canary** is a mandatory check that the GPU training transfers to the ABA. After the first 30 minutes of
any GPU run, the checkpoint is judged on the ABA (the task's eval on 5 seeds). If the GPU's success rate and
the ABA's differ by more than 20 points, the run stops, and the gap is diagnosed before more GPU hours are
spent.

### (a) Gaits: trot, half-bound, rotary gallop, transitions (M6 part 2), 18-body first

Cat data (`gaits` in the reference):

| gait | speed, m/s | stride Hz | duty | footfall phase (LH = 0) | conf |
|---|---|---|---|---|---|
| walk | 0.2–1.1 | 1.85·v^0.59 | fore 0.943−0.172f, hind 0.888−0.173f | LF .25, RF .75, RH .5 | M |
| trot | 1.0–2.2 (walk→trot 1.0–1.1) | 2.2–2.9 | 0.34–0.56 (0.54 fore / 0.49 hind at 1.5) | diagonals, fore 2 % late | M/D |
| half-bound | 1.8–3.5 | (env: 2.8 rising) [E] | 0.25–0.40 | hinds together; LF .5, RF .75 | E (secondary, Wetzel 1977) |
| rotary gallop | 2.5–6.0 (trot→gallop 1.8–3.5, typical 2.5) | 2.5–4.0 | (env: 0.42 → 0.25) [E] | LH 0, RH .11, RF .5, LF .75 | M speeds, E phases |

The phases and duty of the half-bound and the gallop are an unverified secondary summary [E]. The criterion
therefore uses the table's ranges, not point values.

- **Policy.** One speed-conditioned locomotion policy. M6 asks for this, and *Walk These Ways* (Margolis 2023)
  shows one policy holding several gaits under a gait command. It starts from g2, which walks and passes on
  the ABA. Steering (r17's goals) is folded in once goals are ported to the task mirror.
- **Commands.** Asked speed 0–max and yaw rate ±1 rad/s, held for 2–6 s and then redrawn (the existing
  `--speed-hold`). For transitions, a ramp of ±0.5–1.5 m/s².
- **Obs.** The core, plus `clock` (phase and gait from the table at the asked speed, as `env.rs::gait` does
  now) and `command`.
- **Terms.** As learned-walk's 18. `contact_ok`, `stance_speed` and `swing_load` read the table's phase and
  duty at the asked speed. The mirror loss stays off above 2 m/s, because asymmetric gaits are not half-stride
  symmetric (the audit response already says so). There is one new term, `cot` (mechanical power per weight
  per speed), as a small weight. Gait choice is then driven partly by energy, not by the clock alone. Fu 2021
  (energy-emergent gait transitions) is the reference for this.
- **Termination.** As walk: fall, or a non-paw body touching.
- **Pass, per gait.** 20 cats × 30 s at the gait's typical speed (trot 1.5, half-bound 2.2, gallop 3.0, or the
  plant's top speed if lower; see the risk below). Each needs 0 falls, speed ≥ 0.85 × asked, footfall order as
  the table, each leg's touchdown phase within 0.1 stride of the table, duty inside the table's range, and
  stride frequency inside the table's range.
- **Pass, transitions.** 20 cats ramp walk 0.4 → gallop → 0.4 m/s over 10 s each way, 3 cycles. They need 0
  falls, and the gait label (from footfalls, `analysis::metrics::label_gaits`) must change in the table's
  order inside the table's transition speed bands.
- **Risk.** The plant's top speed is unknown. Hind push is about half a real cat's (§0.4), so a gallop above
  about 3 m/s may not exist. The first proof measures it. If the top speed is under 2.5 m/s, the typical
  trot–gallop switch [M], that is raised to the owner and not trained around.
- **Smallest first proof (can start today; no code beyond a stage file).** Trot at 1.5 m/s on the existing
  GPU env (`--speeds 1000 2000`). The stage file holds the trot clock, which the env already switches to above
  1.05 m/s. It resumes from g2 for 2 h, with the canary at 30 min. Pass: trot criterion above on 20 ABA cats.
- **Hours** (at about 100k steps/s each with 3 concurrent runs; see §4): trot 2–3 h. Half-bound and gallop
  4–8 h each, because they are new contact patterns at 3–4 Hz. Transitions 3–5 h. The total is about 15–20
  GPU-hours.

### (b) Recovery (M6 part 3)

#### b1. Pushes while walking or galloping, 18-body then 31-body

- **Data.** Cats keep their balance under 5 cm platform translations while standing [M, Macpherson 1988;
  G1's `p-stand`]. No measured push data exists for walking cats [E].
- **Disturbance.** A trunk velocity change Δv of 0.2–1.0 m/s in any horizontal direction, plus up to ±2 rad/s
  of yaw. It is applied every 2–5 s, a curriculum on its magnitude, and declared to the honesty check. This is
  legged-gym's `push_robots`, the standard choice.
- **Policy.** It is not a new policy: the locomotion policy above trains with this disturbance on (the same
  task with a DR flag). A recovery skill that lives inside locomotion needs no selector.
- **Pass.** Three parts.
  - G1's own scene (`p-stand`: two 5 cm platform translations and a 0.1 BW tow), judged by G1's checks. The
    hand-built controller holds this bar.
  - `p-push-strong` (0.5 m/s pushes standing). The hand-built only measures this one, so passing it is
    "beating" it.
  - New: 20 cats × 30 s walking at 0.4 and trotting at 1.5, a 0.5 m/s push every 3 s from a random direction,
    0 falls, and back to the asked speed within 1.5 s [E].
- **First proof.** Resume the trot run with 0.3 m/s pushes, 1 h. It needs the disturbance field in the task
  mirror, so it comes after task-core.
- **Hours.** 2–4 per tree.

#### b2. Get-up from any pose, 18-body proof, 31-body to beat the gate

- **Data.** No cat get-up timing exists. The hand-built ceiling `MAX_GETUP_S` of 1.5 s is scaled from
  greyhound data [E] (`getup/mod.rs:121`).
- **Reset.** A random pose drawn uniformly in each hinge's range. The cat is given a random orientation and
  dropped from 0.1–0.4 m, then the physics settles it for 1 s. The episode starts after that, so start poses
  are physically lying, not authored. In addition, 20 % of starts come from the 13 `GATED_POSES` and 20 % from
  hand-off states recorded from the fall policy's failed landings (§3).
- **Obs.** The core. Height is over the floor. There is no clock.
- **Terms.** COM height share, trunk up · world up, all four paws loaded, staying still once standing,
  power, action rate, over_cap, and head downward speed above 0.65 m/s (penalised; the hand-built's limit,
  `getup/scenes.rs:33`). `body_touch` is **not** penalised, since lying on the floor is the start.
- **Termination.** Only a 6 s timeout (the hand-built's `RUN_S`), or standing still for 1 s (success).
- **Pass (the hand-built's own judge).** The cat must stand by `failures_within`'s predicate (COM share ≥
  0.85, speed ≤ 0.10, cap ≤ 1.01, overrun ≤ 0.01 rad, head speed ≤ 0.65 m/s) for all 13 gated poses × 20
  seeds, and for 95 % of 200 random-pose starts.
- **Beats the gate.** The same, with the p95 hand-off time under the hand-built's baselines (about 2.9 s side
  and back, 1.4–1.5 s belly, 0.58 s shove-forward). The two measured-only failures must also pass:
  `ShoveSideways` (head into the ground) and twisted-chest postures. Judged on 31-body.
- **Risk.** This is the regime where MuJoCo and the ABA differ most: sliding bodies, chaos. The canary matters
  most here. If it fails, the fallback is training on the CPU ABA env. Get-up episodes are short, so 12k
  steps/s CPU for 6–10 h is feasible.
- **First proof (18-body).** Side-lying (left and right) only, 1 h GPU, canary, then ABA 20 seeds.
- **Hours.** 4–6 (18-body). 4–8 fine-tune (31-body).

#### b3. Righting and landing from 0.5–1.5 m

- **Data.** Drop from 1 m to landing takes 0.333 s (0.324–0.342) [M, Higurashi 2026]. Righting is complete in
  0.25 s (0.2–0.3) [D]. The front half turns 83 ms (72–94) before the rear [M]. Fore paws land first up to
  1.8 m, and the fore-to-hind delay is 60 ms at 1.0 m [M, Wu 2019]. Peak vertical GRF per limb at 30/50/70/90
  cm is in Wang 2019 [M], and the fore plate peak at 1.0 m is 29.4 ± 8.4 N/kg [M, Wu 2019]. The minimum
  righting height is about 0.3 m [E].
- **Split by tree.** Landing from an upright drop is 18-body (first proof). Righting is 31-body only (§0.3).
  One "fall" policy does both: it gets righting starts once the 31-body env exists.
- **Reset.** A drop height of 0.3–1.5 m (curriculum up). Orientation: upright with ±0.25 rad pitch and ±15°
  roll (landing), or any orientation (righting, 31-body), with zero initial angular momentum as in the
  hand-built release. Forward speed 0–1.5 m/s. 20 % of starts land on a ledge top (the hand-built's 0.3 m box).
- **Obs.** The core, plus time since release and height over the terrain (the cat can see the floor).
- **Terms.** Upright at touchdown, fore paws first, the peak paw force over the energy limit
  (1.5·(1 + h/stroke) BW, `fall.rs:194`) as a penalty, sternum and head clearance, standing within 1 s, power
  and over_cap.
- **Termination.** Head or trunk touching (a fail), standing still (success), or 3 s.
- **Pass (the hand-built's judges).** `fall::failures` at 0.5, 0.7, 1.0 and **1.5** m. The hand-built fails
  1.5 m: 14.5 > 13.1 BW, sternum −27 mm, never stood. `landing::scenes::failures` on the flat 0.3–1.0 m and the
  0.5 m ledge scenes. `rolled_landing_stands` at 0–15° roll. Each passes on 20 seeds.
- **Beats the gate.** It passes everything the hand-built passes, plus at least one of the measured-only
  rows: flat 1.5 m, forward landings at 0.5/1.0/1.5 m/s, or the ledge catch. These are 31-body judgements.
- **Risk.** The paws are rigid on the 18-body cat and in MuJoCo, while the 31-body cat has the Hunt–Crossley
  pad (`Pad::cat`). Impact peaks are contact-model-bound (the physics audit: rigid-sphere GRF diverges as h →
  0). So on the 18-body cat only "lands and stands" is judged, and the force criteria are judged on the
  31-body ABA cat with pads. GPU pad modelling is the gpu-env plan's step 4.
- **First proof (18-body).** Upright drops of 0.3–0.7 m: lands and stands, 20 seeds on the ABA. 1–2 h.
- **Hours.** 2–3 for 18-body landing. 6–10 for 31-body righting and landing to 1.5 m.

### (c) Jumps: ledges 0.25–1.0 m, gaps to 1 m (M6 part 4)

- **Data.** Max take-off 3.43 m/s (2.86–4.11) [M, Harris & Steudel 2002]. Launch 0.15 s [M, Zajac 1981].
  Mean hind GRF 3.3 BW [D]. Extension order hip → knee → ankle [M]. Reachable ledge 1.3 m [E].
- **The plant's ceiling (§0.4).** 2.0 m/s take-off on the caps. The bars below are scaled to it. Each one
  above the ceiling is listed as **plant-limited**, so that a failure there is read as a plant limit, not a
  learning failure.

  | target | needs | on this plant |
  |---|---|---|
  | ledge 0.25 m | rise ≈ 0.1 m | yes (the hand-built reaches it from 1 of 3 seeds, but ends hunched) |
  | ledge 0.5 m | rise ≈ 0.2–0.25 m + fore hook-on | borderline [E] |
  | ledge 0.6–1.0 m standing | rise 0.35–0.7 m, 2.6–3.7 m/s | **no**; only with a wall kick (§2d) |
  | gap 0.5 m standing | range 0.4 m at 2.0 m/s and 45° + body reach | yes [E] |
  | gap 1.0 m | run-up ≥ 2.5 m/s horizontal + 1.9 vertical: flight 0.39 s, about 1.0 m + reach | only out of a trot or gallop (needs task a's top speed) |

- **Scene.** Terrain tiles: a ledge of height h (box 1 m wide and 0.6 m deep, as `jump::ledge`), a drop-down
  (the same ledge from on top), and a gap of width w between two platforms, with a 0–3 m run-up. Levels: h
  from 0.15 to 1.0 m in steps of 0.05–0.1 m, w from 0.2 to 1.0 m.
- **Commands.** Asked speed and heading (the policy chooses when to jump; Cheng 2023's unified policy sees the
  obstacle and its own heading command).
- **Obs.** The core, `command` and `height_map`. The locomotion policy's weights are reused, with zero
  weights on the new block at the start (as learned-walk did for heading).
- **Terms.** Progress to the far waypoint (on top of the ledge or across the gap). A paw's horizontal speed
  where it lands (slip). Edge violation: a paw within 5 mm behind the edge (`measure.rs`'s rule). A
  `hunched` penalty once landed (the hand-built's known flaw). Over_cap and power. Hold the term set small, as
  Zhuang 2023 does, and use **soft dynamics first**: penetrable obstacles with a penalty proportional to
  penetration, then hard. This is Zhuang 2023's main trick for exploring jumps and climbs.
- **Termination.** Fall, trunk or head on a box edge, or a time limit of 4 s plus 1 s per m of run-up.
- **Pass.** Per ledge or gap level, 20 seeds: reach the top or the far side with `Landing::violation() == 0`,
  standing un-hunched (spread ≥ 0.8) within 1 s, and 0 falls. The criterion is the highest level passed at 20
  of 20. The hand-built bar is `onto_ledge_25`, met by 1 of 3 seeds and hunched. Learned beats it at 0.25 m
  with 20 of 20 un-hunched (31-body judge).
- **First proof (18-body).** 0.15–0.30 m ledges, standing start, 2 h. It also measures the tile field's
  throughput cost (§1).
- **Hours.** Ledges up to the plant's ceiling 6–10. Gaps with run-up 6–10, after (a)'s trot.

### (d) Wall parkour: wall kick, run-up to a ledge, mixed courses (M6 part 5)

- **Data.** No cat measurement of wall-assisted jumps exists in the reference [E]. Robotics: Cheng 2023
  (Extreme Parkour: one end-to-end policy that chooses its own heading on obstacles, gaps and high climbs; it
  trains in under 20 h on one GPU, including the depth phase). Zhuang 2023 (Robot Parkour Learning: five
  specialist policies, climb, leap, crawl, tilt and run, trained with soft then hard dynamics, then DAgger into
  one vision policy). Hoeller 2024 (ANYmal Parkour: a catalogue of skill policies, walk, jump, climb up and
  down, crouch, trained on single obstacles, plus a navigation module that picks the skill and its target). None of the
  three does a true wall kick. The closest is Extreme Parkour's tilted-ramp walk. This task is new ground.
- **Why it matters here.** On this plant a wall kick is the only route to 0.6–1.0 m ledges (§0.4). The
  horizontal speed from a run-up meets the wall, and one or two hind pushes on the wall face add a second
  vertical impulse. Two pushes from the 0.19 m rise budget give about 0.4 m of rise [E], so a 0.8–0.9 m ledge
  becomes plausible.
- **Scene.** A wall (box 0.1 m thick, 1.5 m tall) beside or in front of a ledge of height h, with a 1–4 m run-up.
  Courses are 3–6 tiles chained from (c) and (d): ledge up, gap, drop down, wall kick to ledge.
- **Obs.** As (c), plus the distance to the wall face (§1).
- **Terms.** As (c). Wall contact is allowed for paws only, and non-paw wall contact is a fail. Progress along
  the course.
- **Pass.** Wall kick: reach a ledge 0.2 m above the plant's standing-jump ceiling (measured in c), 20 of 20.
  Course: 20 random courses of 4 tiles at the level each skill passed alone, ≥ 18 of 20 finished, 0 falls
  (the course is harder than any of its tiles alone).
- **First proof.** Wall beside a 0.5 m ledge, 2 m run-up, 4 h, after (c) passes 0.3 m.
- **Hours.** Wall kick 10–16. Courses 8–12 (fine-tune on mixed tiles).

### (e) The 31-body versions (M6 part 6)

- **Needs.** The body31 work merged (passive spine stiffness wired, muscle groups, and the gimbal pivot guard
  from the physics audit). The 31-body GPU port (gpu-env plan steps 1–5: exporter `--tree`, multi-joint
  bodies, loop springs in torch, pads, equivalence and a walking replay). learned-walk-body31's `--body 31` CPU
  env exists on its branch.
- **Method.** Warm-start each 18-body policy into the 31-body cat. Shared hinges map by name. New axial
  hinges (spine, neck, tail) get zero output weights and start at their stance hold, so the warm start
  behaves as the 18-body policy with a held spine. Then fine-tune on the GPU.
- **Pass.** Each task's criterion above, judged on the 31-body ABA with pads. Recovery and jump must also
  meet their hand-built gate on the same tree ("beats"). Then the in-game check: the policy runs through
  `policy.rs` and `obs.rs` in the game on the off-screen scene path, with the same outcome as the judge on 3
  scenes.
- **Hours.** Per skill 2–6 of fine-tuning at about 40–60k steps/s [E: 31-body per-step GPU cost not yet
  measured; the CPU ratio is about 3×]. About 30 GPU-hours in total.

## 3. Skill composition: specialists plus a rule selector (picked)

| | one multi-skill policy | specialists + selector |
|---|---|---|
| examples | Cheng 2023 (one policy, all obstacles); Margolis 2023 (one policy, many gaits); Rudin 2022 (locomotion and local navigation end to end) | Hoeller 2024 (skill catalogue + navigation selector); Zhuang 2023 (specialists, then distilled into one) |
| transitions | smooth, learned inside one network | the weak point: the next skill starts from states it never saw |
| training | every task in one env and one run; tasks interfere and forget (the run must keep every task in its batch) | runs are independent and parallel: they fit the GPU schedule and the worker split |
| judging | a regression in one skill shows up only in a full eval of all of them | each skill has its own eval and gate, and replaces its hand-built gate on its own |
| obs/action | one obs must cover every task (height map, clocks, commands) | each policy sees only its task's blocks |

**Pick: specialists plus a rule selector.** Each policy family below is itself a multi-skill policy where the
skills share a regime. In those regimes, Margolis and Cheng show one policy works.

1. **Locomotion**: gaits, steering and pushes, later fine-tuned onto terrain, so it also covers jumps and
   parkour. This is Cheng 2023's structure. By the end of part 5 it is one locomotion policy with a height
   map.
2. **Fall**: righting and landing.
3. **Get-up.**

The selector is a rule on state, not learned. With no paw loaded and the COM falling, it picks fall.
With up < 0.6, or height under 0.6 of standing, it picks get-up. Otherwise it picks locomotion. The rule
has a 50 ms hysteresis. Hand-offs are the weak point, and they are handled two ways.

- **Hand-off states go into each receiver's reset distribution.** A fall that ends lying becomes a get-up
  start. A get-up that ends standing becomes a locomotion start at speed 0. A locomotion fall becomes a get-up
  start. These are recorded from the other policy's eval episodes into `tools/learn/handoffs/<from>-<to>.npz`
  and re-recorded after each new pass.
- **Composition has its own eval:** 20 cats, scripted shove, trip and drop sequences, 60 s each. They must end
  standing and walking with 0 timeouts. This is M6 part 3's "carries on".

Distillation into a single student (Zhuang's DAgger step) is kept in reserve. It is used only if the
composition eval fails on hand-offs after the reset fix. It costs one extra run of about 4 h. Three policies
cover what three families need, and nothing here asks for one network.

## 4. GPU schedule

### Capacity

- **VRAM** [E, to measure in step 0]. An 18-body world is about 100 KB of MuJoCo Warp data (23 DoF, contact
  and constraint arrays per world). At 4 096 worlds that is about 0.4 GB, plus about 0.6 GB of CUDA and torch
  context and rollout buffers, so about 1–1.5 GB per run. A 31-body run (about 65 DoF and bigger constraint
  Jacobians) is about 2.5–3 GB. With 10.5 GB free, memory allows 5–6 runs of 18-body or 3 of 31-body.
  **Memory is not the limit.**
- **GPU time.** Separate processes time-slice the GPU. One run at 4 096 worlds is launch-bound: the bench is
  still linear at 8 192. So a second run fills gaps the first leaves, and overlap pays until the GPU is busy.
  The expected total is about 250–300k steps/s across 2–3 runs [E], against 160–189k for one.
- **CPU.** Each trainer holds one core near 100 % (the Python loop and launches) plus Warp's host threads.
  Each ABA judge eval holds 8 threads for 5–90 s (18-body 20 × 30 s about 5 s unloaded; 31-body about 3×; the
  get-up's 260 episodes longer). With host load at 120+ of 16, CPU contention slows a launch-bound trainer
  more than a second GPU run does.
- **Plan: 3 concurrent GPU runs**, nice 10, each pinned to 2 cores. ABA evals go through `heavy`.

**Step 0 (30 min, before the first spawns).** Run `bench.py` at 4 096 worlds with 1, 2, 3 and 4 copies at
once. Record the aggregate steps/s and `nvidia-smi` memory for each. Choose the largest count where the
aggregate still rises by ≥ 15 %. If 2 copies give < 1.3× one, use 2 slots and try CUDA MPS (an owner decision:
a system daemon on the desktop). Every figure below assumes 3 slots at about 100k steps/s each, which is
360M steps per slot-hour.

### Order and hours

| # | task | tree | can start | GPU-h (est.) | depends on |
|---|---|---|---|---|---|
| 0 | capacity bench | – | **today** | 0.5 | – |
| 1 | trot 1.5 m/s from g2 (first proof, a) | 18 | **today** (stage file only) | 2–3 | – |
| 2 | g2 speed fix + steering into the locomotion policy | 18 | **today** (`--speeds`; goals after task-core) | 2 | – |
| 3 | task-core: Task trait, spec, parity gate, walk ported, g2 still passes | – | **today** (CPU work, no GPU) | 0 | – |
| 4 | half-bound and gallop; top-speed measurement | 18 | after 1 | 8–12 | 1 |
| 5 | transitions + pushes (b1) | 18 | after 4, task-core | 5–8 | 3, 4 |
| 6 | landing drops 0.3–0.7 m (b3, first proof) | 18 | after task-core | 2–3 | 3 |
| 7 | get-up (b2, first proof, side lying → any pose) | 18 | after task-core | 4–6 | 3 |
| 8 | terrain tiles + ledges 0.15–0.3 m (c, first proof) | 18 | after task-core + terrain | 2, then 6–10 | 3 |
| 9 | gaps with run-up (c) | 18 | after 4 and 8 | 6–10 | 4, 8 |
| 10 | wall kick (d) | 18 | after 8 | 10–16 | 8 |
| 11 | mixed courses (d) and composition eval (§3) | 18 | after 9 and 10 | 8–12 | 9, 10 |
| 12 | 31-body GPU port (exporter `--tree`, pads, springs, equivalence) | 31 | after body31 merges | 1 (bench, replay) | body31 |
| 13 | righting + landing 0.5–1.5 m (b3), beats `fall_gates` and `landing_gates` | 31 | after 12 | 6–10 | 6, 12 |
| 14 | get-up, beats `getup_gates` (b2) | 31 | after 12 | 4–8 | 7, 12 |
| 15 | locomotion (gaits, pushes, terrain) fine-tuned to 31-body | 31 | after 12 | 10–16 | 5, 11, 12 |
| 16 | jumps and walls on 31-body, beats `onto_ledge_25` | 31 | after 12, 11 | 6–10 | 11, 12 |
| 17 | in-game: `policy.rs` + selector, off-screen scenes | 31 | after 13–16 | 0 | all |

Totals: about 55–85 slot-hours on 18-body and about 30–45 on 31-body, with about 30 % added for reruns.
That is roughly 120 slot-hours, or **about 40 wall-clock hours on 3 slots** if nothing is plant-limited. The
critical path is task-core → terrain → jumps → wall kick → courses. Wall kick and courses together run 18–28
GPU-hours, and they set the end date.

Today, on the 18-body cat, three runs can start: slot 1 runs row 1 (trot), slot 2 runs row 2 (speed and
steering), and slot 3 runs the step-0 bench, then a half-bound pilot at 2.2 m/s (a stage file, existing env).
Rows 6–11 wait for task-core. Rows 12–17 wait for body31's merge and the 31-body GPU port.

Slot rule: no slot idles. When a run waits on a judge or a code change, the slot takes the next row whose
dependencies are met. A run past 1.5× its estimate without its eval improving across two canaries is stopped
and raised.

## 5. Worker split (claims)

Today's live claims: learned-walk owns `src/physcat/learn` and `tools/learn`. gpu-physics owns
`tools/gpu-learn` and is idle, with uncommitted work in its checkout. body31 owns `aba`, `anatomy31`,
`muscle` and `axial`. The split takes over the first two once their owners wrap.

| worker | claims | GPU slot | when |
|---|---|---|---|
| **task-core** | `src/physcat/learn/{mod.rs,env.rs,obs.rs,spec.rs,task/mod.rs,task/walk.rs}`, `tools/learn/{train.py,eval.py,course.py}`, `tools/gpu-learn/{gpu_env.py,equiv.py,tasks/__init__.py,tasks/walk.py}`, `tools/gpu-learn/export` | none (it uses one only for the g2 regression) | first. Done when g2 and r17 reproduce their passes through `--task walk` on both engines and the parity gate passes |
| **gaits** | `src/physcat/learn/task/{gaits,push}.rs`, `tools/gpu-learn/tasks/{gaits,push}.py`, `tools/learn/stages/{gaits,push}/` | 1 (+2 until task-core lands) | today: rows 1, 2, 4, 5, 15 (locomotion part) |
| **recovery** | `src/physcat/learn/task/{getup,fall}.rs`, `tools/gpu-learn/tasks/{getup,fall}.py`, `tools/learn/stages/{getup,fall}/`, `tools/learn/handoffs/`; to make the hand-built judges callable with a policy: `src/physcat/righting/fall.rs`, `src/physcat/landing/scenes.rs`, `src/physcat/getup/scenes.rs` | 2 | after task-core: rows 6, 7, 13, 14, composition eval |
| **terrain-jump** | `src/physcat/learn/{terrain.rs,task/jump.rs,task/parkour.rs}`, `tools/gpu-learn/{terrain.py,tasks/jump.py,tasks/parkour.py}`, `tools/learn/stages/{jump,parkour}/`; the judge split in `src/physcat/jump/measure.rs` | 3 | after task-core: rows 8–11, 16 |
| **gpu31** | `tools/gpu-learn/{mjcf.py,sim.py}`, `tools/gpu-learn/export/src/main.rs` (after task-core hands `export/` over), `designs/catsim-physcat-gpu-env.md` | bench only | after body31 merges: row 12 |
| **game-policy** | `src/physcat/learn/policy.rs`, the selector, game wiring (scope to be raised then) | none | row 17 |

Rules that keep them apart:

- `train.py`, `env.rs`, `obs.rs`, `spec.rs`, `task/mod.rs` and `gpu_env.py` belong to task-core while it
  lives. Afterwards they belong to whoever the coordinator names (one owner). A task worker who needs a
  trainer change (e.g. a new mirror rule) raises it and does not edit.
- A task worker only adds files under its own task names. Shared types grow through a raise to the owner.
- Each worker's shots go to `shots/<worker>/`. Checkpoints go to its own `.scratch/runs/`. A pass checkpoint is
  copied to the hub with its `pass.json`.
- GPU slots are the coordinator's to assign: slot 1 gaits, slot 2 recovery, slot 3 terrain-jump. A worker
  with no run ready lends its slot by `fleetx raise note`.
- The gaits worker starts today on stage files plus the existing env flags, with no code. Its code
  (`task/gaits.rs`) starts after task-core, so it cannot collide with it.

## 6. What could make this wrong

- **Transfer outside walking is unproven** (§0.1). The canaries catch it within 30 minutes per run. If
  get-up or fall transfer fails, those rows move to the CPU env (12k steps/s on 16 threads, already proven to
  train a walk). That costs about 8× the wall time and competes with host load.
- **Plant limits, not learning, may bound gallop speed, ledge height and gap width** (§0.4). Every task
  measures its ceiling in the first proof and raises before training against a wall.
- **The 31-body GPU port is unbuilt.** The pads and the loop-closing springs are the risky part, and the
  whole of part 6 waits on it.
- **The concurrency figure is an estimate** until step 0 runs.
- **Multi-gait interference in one locomotion policy** is possible. Margolis 2023 shows it works with a gait
  command. If it fails, the gait family splits by speed band under the same selector rule, a small change.

## 7. Owner decisions this plan needs

1. **Jump ceiling.** On the current Hill caps the cat takes off at 2.0 m/s against a real cat's 3.43. Ledges
   above about 0.6 m are reachable only by a wall kick, if at all. Options:
   - accept the plant's bars, scaled as §2c's table;
   - ask the muscle-data owner to revisit the [E] hind extensors (`jump/REPORT.md`'s next step 1).
   The plan proceeds on the first option until told otherwise.
2. **CUDA MPS** on the desktop, only if step 0 shows the time-slicing loses more than 30 %.
