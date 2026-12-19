# physcat learned skills: every remaining task on the 31-body cat, one task interface, a GPU schedule (design, 18 Dec)

Goal: prepare every learned-skill task left in M6 (parts 2–6) so the RTX 4070 trains without pause. Each task
gets a reset distribution, scene, commands, observation, reward terms, termination, and an eval with a written
pass criterion. All of these come from one task interface that the GPU env and the Rust judge share. Then:
how skills compose, the GPU schedule, and the worker split.

**Owner decision (18 Dec, via the coordinator): every task trains on the detailed 31-body cat (spine, neck,
tail). Nothing trains on the 18-body cat. The 18-body cat is kept only as a regression check:** g2 and r17
must still pass learned-walk's criterion on the ABA after any shared change.

**Owner decision (18 Dec, later): all training runs on the GPU env (MuJoCo Warp). None runs on the CPU Rust
env. The Rust ABA engine is the judge only.** The Rust env server stays in three roles: the judge, the
source of traces for the parity gate, and the game's obs code. It never feeds PPO.

This is a design only. Nothing here is built yet.

Read for this: M6.md; `designs/catsim-physcat-learned-walk.md` (hub) and `designs/catsim-physcat-gpu-env.md`;
the gpu-physics and learned-walk hourly logs; the physics and training audits, `critic-learned-walk.md` and
learned-walk's `audit-response.md`; the hand-built righting, landing, get-up, jump and G1 code and gates in
`src/physcat`; `assets/reference/cat-reference.json` (`gaits`, `jump`, `landing`, `righting`);
`feat/learned-walk-body31`'s `--body 31` env.

Tags: [M] measured cat data, [D] derived from measured data, [E] estimate with no cat measurement. These are
the reference file's own confidence tags.

## 0. Facts that shape the plan

1. **The judge is the ABA engine, the trainer is MuJoCo Warp.** g2 was trained on the GPU and passes every
   learned-walk criterion on the ABA (18-body, 0 falls, gait included). The two engines agree to millimetres
   when the cat is upright and loaded. Once bodies slide on the floor they diverge (open-loop collapse: 105
   mm, 82° roll). So transfer is proven for 18-body walking only. Get-up, falls and landings are exactly the
   regime where the engines disagree. Every task in that regime gets an early transfer check on the ABA (§2,
   "canary").
2. **There is no 31-body GPU env yet, so it is the critical path.** The gpu-env design's 31-body plan (steps
   1–6) is not built. Its MJCF builder already folds massless axis links into multi-joint bodies. What is still
   missing: the exporter's `--tree`, the Hunt–Crossley paw pad, the loop-closing springs, and equivalence.
   Until that lands, nothing trains at all: the CPU env is the judge only (owner's rule), so the GPU
   sits idle (§4).
3. **The 31-body judge exists on the CPU.** `feat/learned-walk-body31` adds `--body 31` to the env server:
   58 hinges (16 limb, 42 spine, neck, head and tail), observation 251, action 116, the game's compliant paws
   (`Pad::cat`). Under the owner's rule this is the judge, not a trainer. It is about 3× slower per step than
   the 18-body cat (physics audit: 0.89 against 0.28 ms per frame loaded). That is fine for evals: 20 cats ×
   30 s in about 15 s on 8 threads, unloaded.
4. **The hand-built skills run on the 31-body cat** (`Tree::anatomy31`, Hill caps). This covers righting
   (`righting/mod.rs:336`), landing (`landing/scenes.rs:158`), get-up and jump. Every learned skill is judged on
   the same tree with the same judges. "Beats the hand-built gate" is therefore a like-for-like comparison from
   the first proof.
5. **The plant's jump ceiling is far under a real cat's.** On the current Hill caps, the best searched
   take-off on this tree is 2.0 m/s (vertical 1.9), with a COM rise of 0.19 m (`jump/REPORT.md`, "Both joints'
   rates"). Real cats reach 3.43 m/s (2.86–4.11) and a 0.61 m rise [M, Harris & Steudel 2002]. The reference's
   reachable ledge is 1.3 m [E] at that speed. At 2.0 m/s the same sum (rise + stretched COM height + fore
   reach) gives about 0.6 m [E]. So **standing jumps onto 0.6–1.0 m ledges are probably out of this plant's
   reach**, whatever the controller. §2c and §2d say what can still reach them (a run-up for gaps, a wall kick
   for height). They also say what the owner must decide if those fall short (§7, decision 1).
6. **The ABA world is boxes only** (`aba/world.rs:14`, `Obstacle::cuboid`, rotated and tilted boxes tested).
   It has no height fields. So every terrain is a set of boxes, and the height map is sampled from boxes.
7. **The second copies already exist.** `tools/gpu-learn/gpu_env.py` repeats `env.rs`'s `TERMS` list, its
   `stride_hz` and its `gait()` table, written out by hand. §1 removes them.
8. **The machine.** RTX 4070, 12 GB. The desktop holds 1.4 GB, so about 10.5 GB is free. The host has 16
   cores, but host load ran 120–300 while this was written, so CPU time is contended. The 18-body cat at 4 096
   worlds gets 160–189k control steps/s, limited by Python's kernel launches, not the GPU. The 31-body cat
   has 64 DoF against 23, a 116-wide action against 34, and more contacts (spine, tail). It will likely be
   **compute-bound**, not launch-bound, at 40–100k steps/s [E]. That changes how much concurrency pays (§4).

## 1. Concept map: one task interface

```
            src/physcat/learn/task/<task>.rs  (Rust: the ONE definition of each task)
            reset · scene/terrain · commands · obs blocks · terms · done · outcome · criterion
                │                         │                              │
       spec JSON (constants, layout,      │ used directly                │ used directly
       terrain raster, criterion)         ▼                              ▼
                │              physcat-learn-env --task <t> --body 31   game (part 6): same obs code
                ▼              (JUDGE only, on the ABA; no PPO)           feeds the exported policy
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

The task must run in three places: the GPU env (the only trainer), the ABA env (the judge) and the game
(part 6). The game is Rust and so is the judge. If Rust owns the definition, two of the three share code
outright, and the GPU side holds the only other implementation. The GPU side has to be batched torch anyway.
That leaves exactly two implementations of the formulas, which is the minimum. Two rules keep them from
drifting apart:

- **No constant is written twice.** The Rust task writes a spec JSON. The exporter gets a new mode,
  `catsim-gpu-export task <t> --tree anatomy31 <out.json>`, and the env server's header carries the same
  content. The spec holds the obs layout (block names, sizes, mirror signs), the term names, the gait table
  rows, the reset distribution's parameters, the DR ranges, the command ranges, the terrain tiles and their
  raster, the termination thresholds and the criterion. The torch side reads all of it. A literal like
  `TERMS = [...]` or `def gait(v)` in `tools/gpu-learn` is a review FAIL.
- **Parity is gated.** The env server gains `--trace`. It writes ABA states with Rust's obs, terms and done
  flags. `equiv.py --task <t>` loads those states into MuJoCo Warp `Data`, runs the torch mirror and checks
  obs and terms to 1e-4 relative, with done flags identical. A task is not trainable on the GPU until this
  passes. It runs again whenever either side changes.

### Ownership

| piece | owner (file) | used by |
|---|---|---|
| the `Task` trait: `reset(rng) → start`, `scene() → Terrain`, `commands(rng, t)`, `obs(&mut [f32])`, `terms(&mut [f32])`, `done() → Done{fell, ended, timeout}`, `outcome() → Outcome` (per episode), `criterion() → Criterion` | `src/physcat/learn/task/mod.rs` | env server, game |
| the proprioceptive obs core (gravity, trunk velocity and spin, height over the terrain, hinge angles and rates, paw loads, last action) and the height-map block | `src/physcat/learn/obs.rs` | every task, game |
| the action map (policy outputs → each hinge's PD equilibrium and stiffness; full or axial-grouped, §2e) | `src/physcat/learn/obs.rs` (beside the obs, the policy's two ends) | env, game |
| each task | `src/physcat/learn/task/{walk,gaits,push,getup,fall,jump,parkour}.rs` | env server |
| terrain: tile generator (boxes from a seed and a difficulty), ABA obstacles, height raster (1 cm) and height-map sampler | `src/physcat/learn/terrain.rs` | tasks, exporter, game |
| spec JSON writer | `src/physcat/learn/spec.rs` | env header, exporter |
| env server (generic over `--task`; `--body 31`, 18 for regression only; action filter, honesty checks every substep; judge and `--trace` only, never a PPO backend) | `src/physcat/learn/env.rs` | eval, parity gate |
| honesty checks: torque ≤ 1.02 × Hill cap on every substep, 0 outside forces except a task's declared disturbances, sweep-count rerun | `env.rs` (as now) | every eval |
| the hand-built judges, reused as-is so the bar is the same code (`fall::failures`, `landing::scenes::failures`, `getup::scenes::failures_within`, `jump::measure::Landing::violation`, G1's scene) | their own files; the recovery and jump workers split each skill loop so a policy can drive it (§5) | the task's `outcome()` |
| PPO, curriculum steps, mirror loss | `tools/learn/train.py` (one trainer; its backend is the GPU env only, the Rust `Envs` stays for eval) | all |
| reward weights and curriculum per task | `tools/learn/stages/<t>/*.json` | train |
| judge driver: `eval.py --task <t> <ckpt>`. Runs the Rust env, collects `Outcome`s, applies the spec's `Criterion`, writes `pass.json`. Replaces the walk-only pass logic in `eval.py` and `course.py`. | `tools/learn/eval.py` | everyone; the only pass verdict |
| GPU physics for the 31-body tree (MJCF of multi-joint bodies and slides, Hill-capped PD, pads, loop springs, CUDA graph) | `tools/gpu-learn/{mjcf,sim}.py`, `export/` | GPU tasks |
| GPU task mirror (batched reset, obs, terms, done, from the spec) | `tools/gpu-learn/tasks/<t>.py`; `gpu_env.py` becomes the generic `Envs` over them | train |
| parity gate | `tools/gpu-learn/equiv.py --task` | before any GPU run of a task |
| 18-body regression (g2 and r17 pass learned-walk's criterion through `--task walk --body 18`) | `tools/learn/eval.py`, run by whoever changes a shared piece | review of shared changes |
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
| done | fall, a non-paw body touching (where the task forbids it) and timeout. A timeout is bootstrapped, as now. On the 31-body cat, tail links touching the floor are allowed in every task: a tail on the ground is normal cat behaviour. |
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

## 2. The tasks (all on the 31-body cat)

The common pass core applies to every task: **20 seeds, the deterministic policy on the 31-body ABA with
`Pad::cat` paws, torque ≤ 1.02 × Hill cap on every substep, 0 outside forces beyond declared disturbances,
and the same verdict at 120 sweeps as at 30.** The GPU settings carry over from g2: 4 096 worlds, DR on mass
±10 %, contact stiffness ×½–×2 (here also pad stiffness), latency 0–4 substeps and friction 0.6–1.2, the 20 ms
action filter, and the floor-touch margin. The margin was 1.5 mm on the 18-body cat; it is re-measured on the
31-body walk (§2e).

A **canary** is a mandatory check that the GPU training transfers to the ABA. After the first 30 minutes of
any GPU run, the checkpoint is judged on the ABA (the task's eval on 5 seeds). If the GPU's success rate and
the ABA's differ by more than 20 points, the run stops, and the gap is diagnosed before more GPU hours are
spent.

### (e) First: the 31-body base (walk, port, action map)

Every other task warm-starts from a 31-body walk, and all training is on the GPU (owner's rule). So the
31-body GPU env comes first, then a GPU-trained walk judged on the ABA. With no CPU-trained 31-body policy to
replay, the GPU-trained walk is itself the port's transfer proof.

- **The GPU port** (gpu-env plan steps 1–5):
  - exporter `--tree anatomy31`, with groups and spawn as `Live::on31`;
  - MJCF of multi-joint bodies and slides (already built);
  - loop springs as torch point forces;
  - pads in solref direct form, matched to `Pad::cat` at standing load.

  **Equivalence, ABA against GPU, same start and commands:** stand, stand plus half the open-loop torque,
  open-loop torque, and a 0.3 m upright drop under the stance hold. The drop is new: it tests the pad fit on
  impact by comparing paw peak loads and compression, which a stand cannot. **Pass:**
  - stand COM gap ≤ 3 mm and hinge RMS ≤ 0.5° (the 18-body cat got 1.4 mm and 0.21°);
  - paw contact agreement ≥ 95 %;
  - the drop's peak paw load within 20 % [E];
  - the 18-body equivalence unchanged.
- **The walk, on the GPU.** The warm start is g2's limb weights mapped by hinge name, the GPU-trained 18-body
  walk that passes on the ABA. The 42 axial hinges get zero output weights and start at their stance hold, so
  the first policy is g2 with a held spine. It trains with g2's settings: DR, the 20 ms filter, and the
  floor-touch margin re-measured for this tree. **Pass:** learned-walk's criterion on the 31-body ABA (20 × 30 s,
  0 falls, speed ≥ 0.75 × asked, heading within 20°, every leg stepping, no body but paws and tail on the floor,
  caps, 120 sweeps), plus its gait-table targets as g2 met them.
- **Action map: decided by an A/B run side by side in the walk's first proof.** The 116-wide action (58 hinges
  × equilibrium and stiffness) is 3.4× the 18-body's.
  - **(A)** Full per-hinge.
  - **(B)** Axial synergies: each of the spine, neck and tail chains is driven by 3 commands (pitch, yaw,
    roll), spread over its hinges in fixed shares proportional to the stance hold's stiffness. Limbs stay per
    hinge. That gives an action of 16 × 2 + 4 chains × 3 × 2 = 56.

  Each gets 1.5 GPU-h in its own slot. Keep (A) unless (B) passes on the ABA and (A) does not in the same
  budget. The map lives in `obs.rs`, so the game, the judge and the GPU mirror read the same one.
- **Smallest proof:** the walk's ABA pass after the A/B (above). The canary at 30 min is the first sign the port
  transfers.
- **Hours:** port, 6–12 h of worker time with the GPU idle; then 3 GPU-h (A/B in 2 slots, then the winner on to
  its pass).

### (a) Gaits: trot, half-bound, rotary gallop, transitions (M6 part 2)

Cat data (`gaits` in the reference):

| gait | speed, m/s | stride Hz | duty | footfall phase (LH = 0) | conf |
|---|---|---|---|---|---|
| walk | 0.2–1.1 | 1.85·v^0.59 | fore 0.943−0.172f, hind 0.888−0.173f | LF .25, RF .75, RH .5 | M |
| trot | 1.0–2.2 (walk→trot 1.0–1.1) | 2.2–2.9 | 0.34–0.56 (0.54 fore / 0.49 hind at 1.5) | diagonals, fore 2 % late | M/D |
| half-bound | 1.8–3.5 | (env: 2.8 rising) [E] | 0.25–0.40 | hinds together; LF .5, RF .75 | E (secondary, Wetzel 1977) |
| rotary gallop | 2.5–6.0 (trot→gallop 1.8–3.5, typical 2.5) | 2.5–4.0 | (env: 0.42 → 0.25) [E] | LH 0, RH .11, RF .5, LF .75 | M speeds, E phases |

Spine data: in the half-bound the lumbar spine flexes in the gathered phase and extends at hind push-off, with
one epaxial burst per stride [M qualitative, English 1980, van der Meche 1976]. The 31-body spine makes this
learnable, which the 18-body's single hinge could only caricature. The phases and duty of the half-bound and
the gallop are an unverified secondary summary [E]. The criterion therefore uses the table's ranges, not
point values.

- **Policy.** One speed-conditioned locomotion policy. M6 asks for this, and *Walk These Ways* (Margolis 2023)
  shows one policy holding several gaits under a gait command. It starts from the 31-body walk (§2e).
  Steering (r17's goals) is folded in once goals are ported to the task mirror.
- **Commands.** Asked speed 0–max and yaw rate ±1 rad/s, held for 2–6 s and then redrawn (the existing
  `--speed-hold`). For transitions, a ramp of ±0.5–1.5 m/s².
- **Obs.** The core, plus `clock` (phase and gait from the table at the asked speed, as `env.rs::gait` does
  now) and `command`.
- **Terms.** As learned-walk's 18. `contact_ok`, `stance_speed` and `swing_load` read the table's phase and
  duty at the asked speed. The mirror loss stays off above 2 m/s, because asymmetric gaits are not half-stride
  symmetric (the audit response already says so). There is one new term, `cot` (mechanical power per weight
  per speed), as a small weight. Gait choice is then driven partly by energy, not by the clock alone. Fu 2021
  (energy-emergent gait transitions) is the reference for this.
- **Termination.** As walk.
- **Pass, per gait.** 20 cats × 30 s at the gait's typical speed (trot 1.5, half-bound 2.2, gallop 3.0, or the
  plant's top speed if lower; see the risk below). Each needs 0 falls, speed ≥ 0.85 × asked, footfall order as
  the table, each leg's touchdown phase within 0.1 stride of the table, duty inside the table's range, and
  stride frequency inside the table's range.
- **Pass, transitions.** 20 cats ramp walk 0.4 → gallop → 0.4 m/s over 10 s each way, 3 cycles. They need 0
  falls, and the gait label (from footfalls, `analysis::metrics::label_gaits`) must change in the table's
  order inside the table's transition speed bands.
- **Risk.** The plant's top speed is unknown. Hind push is about half a real cat's (§0.5), so a gallop above
  about 3 m/s may not exist. The first proof measures it. If the top speed is under 2.5 m/s, the typical
  trot–gallop switch [M], that is raised to the owner and not trained around.
- **Smallest first proof.** Trot at 1.5 m/s on the 31-body GPU env (`--speeds 1000 2000`, a stage file; the
  env's clock already switches to the trot above 1.05 m/s), from the GPU-proven walk. 3 h, canary at 30 min.
  Pass: the trot criterion on 20 ABA cats.
- **GPU-steps** (§4 turns these into hours): trot 1 G, half-bound and gallop 3 G, transitions 1 G.

### (b) Recovery (M6 part 3)

#### b1. Pushes while walking or galloping

- **Data.** Cats keep their balance under 5 cm platform translations while standing [M, Macpherson 1988;
  G1's `p-stand`]. No measured push data exists for walking cats [E].
- **Disturbance.** A trunk velocity change Δv of 0.2–1.0 m/s in any horizontal direction, plus up to ±2 rad/s
  of yaw. It is applied every 2–5 s, a curriculum on its magnitude, and declared to the honesty check. This is
  legged-gym's `push_robots`, the standard choice.
- **Policy.** It is not a new policy: the locomotion policy trains with this disturbance on (the same task
  with a DR flag). The tail's counter-swing in roll [turning data in the reference, cheetah tail flicks,
  Patel 2016] is available to it on this tree.
- **Pass.** Three parts.
  - G1's own scene (`p-stand`: two 5 cm platform translations and a 0.1 BW tow), judged by G1's checks.
  - `p-push-strong` (0.5 m/s pushes standing). The hand-built only measures this one, so passing it is
    "beating" it.
  - New: 20 cats × 30 s walking at 0.4 and trotting at 1.5, a 0.5 m/s push every 3 s from a random direction,
    0 falls, and back to the asked speed within 1.5 s [E].
- **First proof.** Resume the trot run with 0.3 m/s pushes, 1 h. It needs the disturbance field in the task
  mirror (task-core).
- **GPU-steps:** 1 G.

#### b2. Get-up from any pose

- **Data.** No cat get-up timing exists. The hand-built ceiling `MAX_GETUP_S` of 1.5 s is scaled from
  greyhound data [E] (`getup/mod.rs:121`).
- **Reset.** A random pose drawn uniformly in each hinge's range, spine and tail included. The cat is given a
  random orientation and dropped from 0.1–0.4 m, then the physics settles it for 1 s. The episode starts after
  that, so start poses are physically lying, not authored. In addition, 20 % of starts come from the 13
  `GATED_POSES` and 20 % from hand-off states recorded from the fall policy's failed landings (§3).
- **Obs.** The core. Height is over the floor. There is no clock.
- **Terms.** COM height share, trunk up · world up (pelvis and thorax_2 both, as the hand-built's standing
  predicate), all four paws loaded, staying still once standing, power, action rate, over_cap, and head
  downward speed above 0.65 m/s (penalised; the hand-built's limit, `getup/scenes.rs:33`). `body_touch` is
  **not** penalised, since lying on the floor is the start.
- **Termination.** Only a 6 s timeout (the hand-built's `RUN_S`), or standing still for 1 s (success).
- **Pass (the hand-built's own judge).** The cat must stand by `failures_within`'s predicate (COM share ≥
  0.85, speed ≤ 0.10, cap ≤ 1.01, overrun ≤ 0.01 rad, head speed ≤ 0.65 m/s) for all 13 gated poses × 20
  seeds, and for 95 % of 200 random-pose starts.
- **Beats the gate.** The same, with the p95 hand-off time under the hand-built's baselines (about 2.9 s side
  and back, 1.4–1.5 s belly, 0.58 s shove-forward). The two measured-only failures must also pass:
  `ShoveSideways` (head into the ground) and twisted-chest postures.
- **Risk.** This is the regime where MuJoCo and the ABA differ most: sliding bodies, chaos, now with a tail
  and spine on the floor. The canary matters most here. There is no CPU fallback (owner's rule). If the
  canary fails, the fix is in the GPU env, in this order:
  - widen the contact DR (solref, friction, pad stiffness) until the ABA sits inside the trained range;
  - fit the body capsules' contact to the ABA's on a lying-and-sliding equivalence scene (added to `equiv.py`);
  - train with a margin on the measures the judge reads (the touch-line trick that fixed g1's floor contact).

  If none of these closes the gap, it is raised.
- **First proof.** Side-lying (left and right) only, 1 h GPU, canary, then the ABA on 20 seeds against the
  side-pose baselines (about 2.9 s).
- **GPU-steps:** 2 G.

#### b3. Righting and landing from 0.5–1.5 m

- **Data.** Drop from 1 m to landing takes 0.333 s (0.324–0.342) [M, Higurashi 2026]. Righting is complete in
  0.25 s (0.2–0.3) [D]. The front half turns 83 ms (72–94) before the rear [M]. Fore legs tucked, hind
  extended, then swapped (Marey 1894 [M]). Fore paws land first up to 1.8 m, and the fore-to-hind delay is 60
  ms at 1.0 m [M, Wu 2019]. Peak vertical GRF per limb at 30/50/70/90 cm is in Wang 2019 [M], and the fore
  plate peak at 1.0 m is 29.4 ± 8.4 N/kg [M, Wu 2019]. The minimum righting height is about 0.3 m [E].
- **Policy.** One "fall" policy for righting and landing. The 31-body spine torsion makes air-righting
  possible from the start.
- **Reset.** A drop height of 0.3–1.5 m (curriculum up). Orientation: any. The curriculum goes upright ±15°,
  then on the back (the hand-built's release), then uniform. Initial angular momentum is zero, as in the
  hand-built release. Forward speed 0–1.5 m/s. 20 % of starts land on a ledge top (the hand-built's 0.3 m box).
- **Obs.** The core, plus time since release and height over the terrain (the cat can see the floor).
- **Terms.** Upright at touchdown, fore paws first, the peak paw force over the energy limit
  (1.5·(1 + h/stroke) BW, `fall.rs:194`) as a penalty, sternum and head clearance, standing within 1 s, power
  and over_cap.
- **Termination.** Head or trunk touching (a fail), standing still (success), or 3 s.
- **Pass (the hand-built's judges).** Each of these on 20 seeds:
  - `rights_within_the_reference_time_on_its_muscles`: tilt ≤ 30° by 0.30 s;
  - `fall::failures` at 0.5, 0.7, 1.0 and **1.5** m. The hand-built fails 1.5 m: 14.5 > 13.1 BW, sternum
    −27 mm, never stood;
  - `landing::scenes::failures` on the flat 0.3–1.0 m and the 0.5 m ledge scenes;
  - `rolled_landing_stands` at 0–15° roll.
- **Beats the gate.** It passes everything the hand-built passes, plus at least one of the measured-only
  rows: flat 1.5 m, forward landings at 0.5/1.0/1.5 m/s, or the ledge catch.
- **Risk.** Impact peaks are contact-model-bound. The GPU pad is a solref fit to `Pad::cat` at standing load,
  not Hunt–Crossley, so force criteria are judged only on the ABA, and the policy trains with a force-penalty
  margin [E, set from the first canary's GPU/ABA peak ratio].
- **First proof.** Upright drops of 0.3–0.7 m on the GPU, 2 h: lands and stands, `landing_gates` flat
  0.3–0.7 m on 20 seeds. Then back-release righting at 1.0 m, 2 h, judged by the righting gate.
- **GPU-steps:** 3 G.

### (c) Jumps: ledges 0.25–1.0 m, gaps to 1 m (M6 part 4)

- **Data.** Max take-off 3.43 m/s (2.86–4.11) [M, Harris & Steudel 2002]. Launch 0.15 s [M, Zajac 1981].
  Mean hind GRF 3.3 BW [D]. Extension order hip → knee → ankle [M]. Reachable ledge 1.3 m [E].
- **The plant's ceiling (§0.5).** 2.0 m/s take-off on the caps. The spine's extension may add some speed over
  the hand-built's search; the first proof measures it. Bars above the ceiling are listed as
  **plant-limited**, so that a failure there is read as a plant limit, not a learning failure.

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
  with 20 of 20 un-hunched.
- **First proof.** 0.15–0.30 m ledges, standing start, 3 h. It also measures the tile field's throughput cost
  (§1) and the learned take-off ceiling.
- **GPU-steps:** ledges 3 G, gaps 3 G.

### (d) Wall parkour: wall kick, run-up to a ledge, mixed courses (M6 part 5)

- **Data.** No cat measurement of wall-assisted jumps exists in the reference [E]. Robotics: Cheng 2023
  (Extreme Parkour: one end-to-end policy that chooses its own heading on obstacles, gaps and high climbs; it
  trains in under 20 h on one GPU, including the depth phase). Zhuang 2023 (Robot Parkour Learning: five
  specialist policies, climb, leap, crawl, tilt and run, trained with soft then hard dynamics, then DAgger into
  one vision policy). Hoeller 2024 (ANYmal Parkour: a catalogue of skill policies, walk, jump, climb up and
  down, crouch, trained on single obstacles, plus a navigation module that picks the skill and its target). None of the
  three does a true wall kick. The closest is Extreme Parkour's tilted-ramp walk. This task is new ground.
- **Why it matters here.** On this plant a wall kick is the only route to 0.6–1.0 m ledges (§0.5). The
  horizontal speed from a run-up meets the wall, and one or two hind pushes on the wall face add a second
  vertical impulse. Two pushes from the 0.19 m rise budget give about 0.4 m of rise [E], so a 0.8–0.9 m ledge
  becomes plausible.
- **Scene.** A wall (box 0.1 m thick, 1.5 m tall) beside or in front of a ledge of height h, with a 1–4 m run-up.
  Courses are 3–6 tiles chained from (c) and (d): ledge up, gap, drop down, wall kick to ledge.
- **Obs.** As (c), plus the distance to the wall face (§1).
- **Terms.** As (c). Wall contact is allowed for paws (and the tail) only, and other wall contact is a fail.
  Progress along the course.
- **Pass.** Wall kick: reach a ledge 0.2 m above the plant's standing-jump ceiling (measured in c), 20 of 20.
  Course: 20 random courses of 4 tiles at the level each skill passed alone, ≥ 18 of 20 finished, 0 falls
  (the course is harder than any of its tiles alone).
- **First proof.** Wall beside a 0.5 m ledge, 2 m run-up, 4 h, after (c) passes 0.3 m.
- **GPU-steps:** wall kick 5 G, courses 3 G.

### In the game (M6 part 6)

The policies run through `policy.rs` and `obs.rs` in the game, with the selector (§3), on the off-screen
scene path. The pass is the same outcome as the judge on 3 scenes per skill. There is no retraining step:
every policy is already a 31-body policy.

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

## 4. GPU schedule (31-body)

### Capacity

- **VRAM** [E, measured in step 0]. A 31-body world has 64 DoF, and its constraint rows grow with spine and
  tail contacts (njmax about 300–400 × 64). That is about 0.3–0.5 MB of MuJoCo Warp data per world: about 1.2–2
  GB at 4 096 worlds, plus about 0.8 GB of CUDA and torch context and rollout buffers (obs 251 or more, action
  116). So about 2–3 GB per run, and 3 runs fit in the free 10.5 GB.
- **GPU time.** The 18-body cat was launch-bound: the bench was still linear at 8 192 worlds. The 31-body
  cat does the same number of launches with about 3–8× the arithmetic per world [E]. It is likely
  compute-bound at 4 096 worlds. If so, concurrent runs share a fixed total rather than adding to it. They
  still give parallel progress across workers, which the split needs, at a small context-switch cost.
- **Throughput assumption:** about 80k control steps/s in total across all runs [E] (the planning figure
  below). If step 0 shows 150k, every hour figure shrinks by half.
- **CPU.** Each trainer holds about 1–2 cores (the Python loop, launches, Warp host threads). Each ABA judge
  eval of 20 cats × 30 s on the 31-body cat is about 15 s unloaded on 8 threads; the get-up's 460 episodes are
  several minutes. These go through `heavy`. With host load at 120+ of 16, CPU contention is real.
- **Plan: 3 GPU slots** (nice 10, 2 cores each), unless step 0 shows the total falls by more than 10 % with
  3 runs against 1. Then it is 2 slots, or 1 slot at 8 192 worlds.

**Step 0 (30 min, the moment the exporter writes the 31-body MJCF; pads and springs not needed for this).**
Run `bench.py` on the 31-body cat:
- 2 048, 4 096 and 8 192 worlds, 1 copy;
- then 1, 2 and 3 copies at 4 096.

Record the total steps/s and the `nvidia-smi` memory. Fix the slot count and worlds per run from that. If
the total is under 50k, first move the observation and reward into the CUDA graph (gpu-env plan step 6) and
trim the per-world contact and constraint sizes (nconmax, njmax) before training. CUDA MPS is an owner decision, needed only if 2
copies lose more than 30 % to time-slicing.

### Order and hours

Hours are GPU wall-clock at the planning total (80k steps/s = 290M steps/h), counting only the slot's share
when runs share the GPU. A "G" is 10⁹ control steps.

| # | task | GPU-steps | GPU wall-h at 80k total | can start | depends on |
|---|---|---|---|---|---|
| A | merge `feat/learned-walk-body31` (the 31-body judge: `--body 31` eval) | 0 | 0 | **today** (code) | – |
| B | task-core: Task trait, spec, parity gate, walk ported; 18-body g2/r17 regression passes | 0 | 0 | **today** (code) | – |
| C | 31-body GPU port: exporter `--tree`, pads, springs, equivalence incl. the drop | 0 | 0 | **today** (code); the MJCF stand needs body31's tree work merged | body31 (#144 merged; passive spine stiffness) |
| 0 | step-0 capacity bench | – | 0.5 | when C writes the MJCF | C |
| 1 | 31-body walk from g2's limbs, action-map A/B in 2 slots, judged on the ABA (§2e) | 0.9 G | 3 | after A, C | A, C |
| 2 | trot (a, first proof) | 1 G | 3.5 | after 1 | 1 |
| 3 | fall: drops 0.3–0.7 m, then righting at 1.0 m (b3 first proof) | 1 G | 3.5 | after 1 + B | 1, B |
| 4 | get-up, side poses (b2 first proof) | 0.3 G | 1 | after 1 + B | 1, B |
| 5 | half-bound and gallop; top speed measured | 3 G | 10 | after 2 | 2 |
| 6 | fall to 1.5 m and forward landings; beats `fall_gates`, `landing_gates` | 2 G | 7 | after 3 | 3 |
| 7 | get-up any pose; beats `getup_gates` | 1.7 G | 6 | after 4 | 4 |
| 8 | transitions + pushes (a, b1) | 2 G | 7 | after 5 | 5 |
| 9 | terrain tiles + ledges 0.15–0.3, then to the ceiling (c); beats `onto_ledge_25` | 3 G | 10 | after 2 + terrain | 2, B |
| 10 | gaps with run-up (c) | 3 G | 10 | after 5, 9 | 5, 9 |
| 11 | wall kick (d) | 5 G | 17 | after 9 | 9 |
| 12 | mixed courses (d) + composition eval (§3) | 3 G | 10 | after 10, 11, 6, 7 | all |
| 13 | in-game: `policy.rs` + selector, off-screen scenes | 0 | 0 | after 12 | 12 |

Totals: about 26 G steps, or **about 90 GPU wall-hours at 80k steps/s in total, about 117 h with 30 % for
reruns: about 5 days** of continuous GPU time. Concurrency does not shorten that if the GPU is compute-bound;
it only orders the work. At 150k it is about 2.5 days. The critical path is the GPU port (C) → GPU walk (1) →
trot (2) → ledges (9) → wall kick (11) → courses (12).

**Can start today:** A, B and C, all code. **Nothing trains until C passes its equivalence** (an estimated
6–12 h of worker time). With all training on the GPU and none on the CPU, nothing can fill that gap. To
shorten it:
- C is staffed first;
- step 0 runs on the bare MJCF before pads and springs;
- row 1 is staged (stage files, g2's limb-weight map) while C is built, so it starts the hour C passes.

No training on the 18-body cat, and none on the CPU anywhere. The ABA runs evals (judge), parity traces and
the 18-body regression only.

Slot rule: no slot idles once C lands. When a run waits on a judge or a code change, the slot takes the next
row whose dependencies are met. A run past 1.5× its estimate without its eval improving across two canaries is
stopped and raised.

## 5. Worker split (claims)

Today's live claims: learned-walk owns `src/physcat/learn` and `tools/learn`. gpu-physics owns
`tools/gpu-learn`. body31 owns `aba`, `anatomy31`, `muscle` and `axial`. `feat/learned-walk-body31` (the
`--body 31` env) touches `env.rs`, `train.py` and `eval.py`, so it must merge before task-core starts on them.

| worker | claims | GPU slot | when |
|---|---|---|---|
| **gpu31** (gpu-physics continuing is the natural fit) | `tools/gpu-learn/{export,mjcf.py,sim.py,bench.py}`, `designs/catsim-physcat-gpu-env.md` | step 0, then equivalence runs | **today, first priority** (row C, 0) |
| **walk31** (learned-walk continuing) | merges `feat/learned-walk-body31` (the judge); then stage files `tools/learn/stages/walk31/`, g2's limb-weight map, and the action-map A/B (the map lands in `obs.rs` through task-core) | slots 1 and 2 for row 1 (A/B), then hands them on | **today** (row A; row 1 staged while C is built) |
| **task-core** | `src/physcat/learn/{mod.rs,env.rs,obs.rs,spec.rs,task/mod.rs,task/walk.rs}`, `tools/learn/{train.py,eval.py,course.py}`, `tools/gpu-learn/{gpu_env.py,equiv.py,tasks/__init__.py,tasks/walk.py}`; the exporter's `task` mode by a raise to gpu31 | none | today, after walk31's branch merges (row B) |
| **gaits** | `src/physcat/learn/task/{gaits,push}.rs`, `tools/gpu-learn/tasks/{gaits,push}.py`, `tools/learn/stages/{gaits,push}/` | 1 | after row 1: rows 2, 5, 8 |
| **recovery** | `src/physcat/learn/task/{getup,fall}.rs`, `tools/gpu-learn/tasks/{getup,fall}.py`, `tools/learn/stages/{getup,fall}/`, `tools/learn/handoffs/`; to make the hand-built judges callable with a policy: `src/physcat/righting/{mod.rs,fall.rs}`, `src/physcat/landing/scenes.rs`, `src/physcat/getup/scenes.rs` | 2 | after row 1 + task-core: rows 3, 4, 6, 7; composition eval |
| **terrain-jump** | `src/physcat/learn/{terrain.rs,task/jump.rs,task/parkour.rs}`, `tools/gpu-learn/{terrain.py,tasks/jump.py,tasks/parkour.py}`, `tools/learn/stages/{jump,parkour}/`; the judge split in `src/physcat/jump/measure.rs` | 3 | terrain code after task-core; GPU after row 2: rows 9–12 |
| **game-policy** | `src/physcat/learn/policy.rs`, the selector, game wiring (scope to be raised then) | none | row 13 |

Rules that keep them apart:

- `train.py`, `env.rs`, `obs.rs`, `spec.rs`, `task/mod.rs` and `gpu_env.py` belong to task-core while it
  lives. Afterwards they belong to whoever the coordinator names (one owner). A task worker who needs a
  trainer change (e.g. a new mirror rule) raises it and does not edit.
- A task worker only adds files under its own task names. Shared types grow through a raise to the owner.
- Any change to a shared piece runs the 18-body regression (g2 and r17 on the ABA) before review.
- Each worker's shots go to `shots/<worker>/`. Checkpoints go to its own `.scratch/runs/`. A pass checkpoint is
  copied to the hub with its `pass.json`.
- GPU slots are the coordinator's to assign: slot 1 gaits, slot 2 recovery, slot 3 terrain-jump. A worker
  with no run ready lends its slot by `fleetx raise note`.

## 6. What could make this wrong

- **The 31-body GPU port is unbuilt and gates every GPU hour.** The pads (no MuJoCo equal to Hunt–Crossley)
  and the loop-closing springs are the risky part. If the pad fit leaves a large paw-load gap, the pad force
  moves to torch (gpu-env plan step 4). That adds days, not hours. With no CPU training, a slipped port
  stops all skill work; nothing else can fill the gap.
- **Transfer outside walking is unproven** (§0.1). The canaries catch it within 30 minutes per run. There is
  no CPU fallback: a transfer gap is fixed in the GPU env (contact DR, a lying-and-sliding equivalence scene,
  judge-side margins; §2b2) or raised.
- **Throughput is an estimate.** The 80k planning figure could be off by 2× either way until step 0 runs.
- **The 116-wide action may learn slowly.** The A/B in §2e decides the action map before the GPU line
  starts, and the axial-synergy map (56 wide) is the fallback.
- **The tree's conditioning.** 13 g tail links (300:1 mass against the thorax) and massless axis links. The
  physics audit's gimbal-lock zero pivot at 90° yaw can NaN a training world. The GPU env must reset NaN
  worlds and count them (a rate above 1e-4 per step is raised to body31), and the ABA judge must report any.
- **Plant limits, not learning, may bound gallop speed, ledge height and gap width** (§0.5). Every task
  measures its ceiling in the first proof and raises before training against a wall.
- **Multi-gait interference in one locomotion policy** is possible. Margolis 2023 shows it works with a gait
  command. If it fails, the gait family splits by speed band under the same selector rule, a small change.

## 7. Owner decisions this plan needs

1. **Jump ceiling.** On the current Hill caps the cat takes off at 2.0 m/s against a real cat's 3.43. Ledges
   above about 0.6 m are reachable only by a wall kick, if at all. Options:
   - accept the plant's bars, scaled as §2c's table;
   - ask the muscle-data owner to revisit the [E] hind extensors (`jump/REPORT.md`'s next step 1).
   The plan proceeds on the first option until told otherwise.
2. **Nothing trains until the 31-body port lands** (about 6–12 h of worker time). The owner's two rules
   (31-body only, GPU only) accept this. The plan stages the port, and row 1 is ready the hour it passes.
3. **CUDA MPS** on the desktop, only if step 0 shows the time-slicing loses more than 30 %.
