# physcat learned skills: every remaining task on the 31-body cat, one task interface, a GPU schedule (design, 18 Dec, rev. 2)

Goal: prepare every learned-skill task left in M6 (parts 2–6) so the RTX 4070 trains without pause. Each task
gets a reset distribution, scene, commands, observation, reward terms, termination, and an eval with a written
pass criterion. All of these come from one task interface that the GPU env and the Rust judge share. Then:
how skills compose, the GPU schedule, and the worker split.

**Owner rules (18 Dec, via the coordinator):**
- **Every skill trains on the detailed 31-body cat** (spine, neck, tail), on `Tree::anatomy31_tissue` (#150,
  passive tissue and per-link axial caps) once the GPU env carries it. Nothing trains on the 18-body cat; g2
  and r17 are kept only as a regression check on the ABA after any shared change.
- **All training runs on the GPU env (MuJoCo Warp, `tools/gpu-learn`). None runs on the CPU Rust env. The
  Rust ABA engine is the judge only.** The Rust env server has three roles: the judge, the source of traces
  for the parity gate, and the game's obs code. It never feeds PPO.
- **One owner per piece.** §1's ownership table and §5's claims name exactly one owner for each file.

Revision 2 answers the independent critic (`critic-skills-tasks.md`, 18 Dec). §8 lists each required change
and where it landed, and says where this plan disagrees.

Read for this: M6.md; `designs/catsim-physcat-learned-walk.md` (hub) and `designs/catsim-physcat-gpu-env.md`
(its "31-body cat" section); the gpu-physics and learned-walk hourly logs; `critic-learned-walk.md`,
`critic-skills-tasks.md`; the hand-built righting, landing, get-up, jump and G1 code and gates in
`src/physcat`; `src/physcat/jump/REPORT.md` (capability and sensitivity tables);
`assets/reference/cat-reference.json` (`gaits`, `jump`, `landing`, `righting`).

Tags: [M] measured cat data, [D] derived from measured data, [E] estimate with no cat measurement. These are
the reference file's own confidence tags.

## 0. Facts that shape the plan

1. **The judge is the ABA engine, the trainer is MuJoCo Warp.** g2 (18-body) was trained on the GPU and
   passes every learned-walk criterion on the ABA, gait included. The engines agree to millimetres when the
   cat is upright and loaded. Once bodies slide on the floor they diverge (18-body open-loop collapse: 105 mm,
   82° roll). So transfer is proven for upright walking only. Get-up, falls and landings are where the engines
   disagree; every run there carries the matched transfer check (§2, "transfer check").
2. **The 31-body GPU env exists** (gpu-physics, gpu-env design "The 31-body cat"). 59 links (31 bodies, 28
   massless axis links folded into multi-joint bodies), 58 driven joints, 64 dofs, 46 geoms. Equivalence
   against the ABA over 2 s: COM gap ≤ 0.6 mm, pitch ≤ 0.4°, hinge RMS 0.1°, paw contact agreement
   99.8–100 %, paw loads within 0.003 BW. **Not yet modelled or compared on the GPU:** the paw pad (MuJoCo's
   soft contact stands in for `Pad::cat`), passive tissue, the open-loop torque scene (the ABA's trace panics
   on it: NaN clamp bounds), and any drop or impact.
3. **Throughput is measured, not estimated.** The bench (physics only) gives 65 000 control steps/s eagerly at
   4 096 worlds and about 115 000 as a CUDA graph, saturated from 4 096 worlds, so the 31-body cat is
   compute-bound. **In training with PPO, everything counted: 55 000–64 000 steps/s, planned here as 60 000**
   (216 M steps/h). The host load during that measurement is not recorded, and the trainer ran at `nice`; the
   obs and reward are not yet inside the CUDA graph (gpu-env plan step 6). §4 step 0 re-measures both.
4. **The 31-body walk is training now.** w31a (GPU-trained, judged on the 31-body ABA) walks at 0.407 m/s with
   0 falls, but on a 2-leg diagonal gait, not the table's four-beat walk. w31b fine-tunes it with mirror and
   periodic terms. So the warm start for every other task exists today, and its gait is the open item.
5. **Passive tissue is on main (#150) but not on the GPU.** `Tree::anatomy31_tissue` adds passive tissue and
   per-link axial caps. It changes the plant every policy warm-starts from. §1 makes the tree part of every
   spec and pass record; §4 row T ports it.
6. **The hand-built skills run on the 31-body cat** (`Tree::anatomy31`, Hill caps): righting
   (`righting/mod.rs:336`), landing (`landing/scenes.rs:158`), get-up and jump. Every learned skill is judged
   on the same tree with the same judges, so "beats the hand-built gate" is like-for-like. The hand-built
   controllers are also priors (§2b2, §2b3, §2c).
7. **The plant's jump ceiling is far under a real cat's, and the spine does not lift it.** On the current Hill
   caps the best searched take-off is 2.0 m/s (vertical 1.9), a COM rise of 0.19 m (`jump/REPORT.md`). It uses
   14.0 J of the 17.3 J isometric hind ceiling (81 %), so even 100 % gives about √(17.3/14)·2.0 ≈ 2.2 m/s. The
   sensitivity table's lumbar cap ×2 gives 1.84 m/s, no gain. Real cats reach 3.43 m/s (2.86–4.11) and a 0.61
   m rise [M, Harris & Steudel 2002]. **Standing jumps onto 0.6–1.0 m ledges are out of this plant's reach**,
   whatever the controller. §2c and §2d set absolute bars and take ceilings from an independent search, not
   from the learner.
8. **The ABA world is boxes only** (`aba/world.rs:14`, `Obstacle::cuboid`), with Coulomb friction on every face
   (`aba/solver.rs` contact rows: one normal and two tangents along any face normal). There are no claws and
   no height fields.
9. **Second copies exist and are removed here.** `tools/gpu-learn/gpu_env.py` repeats `env.rs`'s `TERMS`, its
   `stride_hz` and its `gait()` table by hand. `tools/gpu-learn/run_learn.py` monkey-patches `train.Envs` and
   `eval.Envs`, so `run_learn.py eval` runs the judge driver on MuJoCo: a GPU route to a pass verdict. §1
   deletes both routes.
10. **The machine.** RTX 4070, 12 GB, about 10.5 GB free with the desktop. 16 host cores at load 120–300 while
    this was written. It is the owner's desktop GPU: days of continuous use need the owner's OK (§7).

## 1. Concept map: one task interface

```
            src/physcat/learn/task/<task>.rs  (Rust: the ONE definition of each task)
            reset · scene/terrain · commands · obs blocks · terms · done · outcome · criterion
                │                         │                              │
   spec JSON, written ONLY by             │ used directly                │ used directly
   physcat-learn-env --task <t> --spec    ▼                              ▼
   (tree id, constants, layout,   physcat-learn-env --task <t> --body 31   game (part 6): same obs.rs
    terrain, criterion)           (JUDGE and --trace only, on the ABA)       feeds the exported policy
                │                         │ outcome records
                ▼                         ▼
   tools/gpu-learn/tasks/<t>.py   tools/learn/eval.py --task <t>
   (torch batched MIRROR; reads   (the one judge: ABA backend only, refuses any other;
    every constant from the spec)  counts outcomes against the spec's criterion → pass.json;
                │                  writes hand-off states with --handoffs)
                ▼
   tools/gpu-learn/train.py (the one PPO, moved here from tools/learn; GPU env only)
   stages: tools/gpu-learn/stages/<t>/*.json
                ▲
   tools/gpu-learn/task_parity.py --task <t>: torch obs/terms/done == Rust's on the same ABA states
   tools/gpu-learn/equiv.py: physics equivalence only (stand, torque, drop, lying-and-sliding)
```

### Why Rust owns the task

The task runs in three places: the GPU env (the only trainer), the ABA env (the judge) and the game (part 6).
The game and the judge are Rust. If Rust owns the definition, two of the three share code outright and the
GPU side holds the only other implementation, which has to be batched torch anyway. Two rules keep the two
from drifting apart:

- **No constant is written twice, and the spec has one writer.** The env server writes the spec
  (`physcat-learn-env --task <t> --body 31 --spec <out.json>`; the same content heads its normal output). The
  exporter stays physics-only: it writes the MJCF model and physics traces, never task content. The spec holds
  the **tree id and a hash of the tree's parameters**, the obs layout (block names, sizes, mirror signs), the
  term names, the gait command defaults, the reset distribution, the DR ranges, the command ranges, the
  disturbance definition, the terrain, the termination thresholds, the wall and floor friction, and the
  criterion. The torch side reads all of it and refuses a spec whose tree hash differs from the exported
  model's. A literal like `TERMS = [...]` or `def gait(v)` in `tools/gpu-learn` is a review FAIL.
- **Parity is gated.** The env server's `--trace` writes ABA states with Rust's obs, terms and done flags.
  `task_parity.py --task <t>` loads those states into MuJoCo Warp `Data`, runs the torch mirror and checks
  obs and terms to 1e-4 relative, done flags identical. A task (other than row 1's walk, below) is not
  trainable on the GPU until this passes. It reruns whenever either side changes.
  - **Row 1 is exempt.** w31a/w31b already train on today's hand-mirrored `gpu_env.py`, judged on the ABA, as
    g2 was. Holding them for the parity gate would idle the GPU for task-core's whole build. The walk is
    ported to the spec and re-checked by `task_parity.py` when task-core lands, and from row 2 on no task
    trains without it.

### Tree changes

A change of tree (today: `anatomy31` → `anatomy31_tissue`) is a new plant. When the tree hash changes:
1. gpu31 re-exports it and reruns physics equivalence (`equiv.py`) at the §2e gates;
2. every passed checkpoint is re-judged on the new tree by `eval.py`, and its `pass.json` (which records the
   tree id and hash it passed on) is replaced or marked stale;
3. running fine-tunes continue on the new tree only after step 1 passes.

Contact- and impact-heavy rows (§4 rows 3, 4, 6, 7) start on the tissue tree, not before. Row 1 (walk) runs
now on `anatomy31` and is fine-tuned onto the tissue tree after row T.

### Ownership

One owner per row. "Owner" is the worker that edits it; everyone else raises.

| piece | owner (file) | used by |
|---|---|---|
| the `Task` trait: `reset(rng) → start`, `scene() → Terrain`, `commands(rng, t)`, `obs(&mut [f32])`, `terms(&mut [f32])`, `done() → Done{fell, ended, timeout}`, `outcome() → Outcome`, `criterion() → Criterion` | task-core: `src/physcat/learn/task/mod.rs` | env server, game |
| the proprioceptive obs core and the height-map block | task-core: `src/physcat/learn/obs.rs` | every task, game |
| the action map (policy outputs → each hinge's PD equilibrium and stiffness; per family, §2e) | task-core: `obs.rs` | env, game |
| each task | its task worker: `src/physcat/learn/task/<t>.rs` | env server |
| terrain: tile generator, ABA obstacles, per-world tile export, height raster and sampler | terrain-jump: `src/physcat/learn/terrain.rs` | tasks, game |
| spec JSON writer (the only one) | task-core: `src/physcat/learn/spec.rs`, called by the env server | GPU mirror, judge |
| env server (generic over `--task`; `--body 31`, 18 for the regression; judge, `--spec` and `--trace` only) | task-core: `src/physcat/learn/env.rs` | eval, parity gate |
| honesty checks: torque ≤ 1.02 × Hill cap every substep, 0 outside forces but declared disturbances, sweep-count rerun | task-core: `env.rs` | every eval |
| the hand-built judges, reused as-is (`fall::failures`, `landing::scenes::failures`, `getup::scenes::failures_within`, `jump::measure::Landing::violation`, G1's scene) | their own files; recovery and terrain-jump split each loop so a policy can drive it (§5) | the task's `outcome()` |
| PPO, curriculum steps, mirror loss, per-family action-map init (low log-std on new dims) | task-core: `tools/gpu-learn/train.py` (moved from `tools/learn`) | all training |
| the generic batched `Envs` over task mirrors | task-core: `tools/gpu-learn/gpu_env.py` | train |
| reward weights and curriculum per task | the task's worker: `tools/gpu-learn/stages/<t>/*.json` | train |
| each task mirror (batched reset, obs, terms, done, from the spec) | the task's worker: `tools/gpu-learn/tasks/<t>.py` | train |
| task parity gate | task-core: `tools/gpu-learn/task_parity.py` | before a task's first GPU run |
| GPU physics for the 31-body tree (exporter, MJCF, pads, loop springs, tissue, per-world geometry, CUDA graph) | gpu31: `tools/gpu-learn/{export/,mjcf.py,sim.py,bench.py}` | all training |
| physics equivalence (stand, stand + half torque, torque, drop, lying-and-sliding) | gpu31: `tools/gpu-learn/equiv.py` | tree changes, contact fixes |
| judge driver: `eval.py --task <t> <ckpt>` — runs the Rust env (the only backend it accepts), collects `Outcome`s, applies the spec's `Criterion`, writes `pass.json` (with tree id, hash, spec hash); `--handoffs` writes the hand-off states | task-core: `tools/learn/eval.py` (with `course.py`, its walk-course caller) | everyone; the only pass verdict |
| hand-off state files | written by `eval.py --handoffs` into `tools/learn/handoffs/<from>-<to>.npz`; no worker edits them | the receivers' reset |
| ceiling searches (CMA-ES over open-loop plans, batched on the GPU env, confirmed on the ABA): jump and wall kick | terrain-jump: `tools/gpu-learn/ceiling.py` | §2c, §2d bars |
| selector and composition eval | game-policy: `src/physcat/learn/selector.rs` | game, composition eval |
| policy in the game (MLP forward from exported weights, fed by `obs.rs`) | game-policy: `src/physcat/learn/policy.rs` (check `candle`/`tract` before hand-writing a 3-layer MLP) | game |

**Deleted in task-core's PR** (replace-and-delete): `tools/gpu-learn/run_learn.py`; the ABA env client inside
`train.py` (it moves into `eval.py`); the 18-body walk mirror in `gpu_env.py` (no 18-body training is allowed;
the regression runs on the ABA); the hand-written `TERMS`, `stride_hz` and `gait()` copies.

**Obs layout regression.** Task-core's `obs.rs` refactor must keep g2's 87-wide layout bit-identical. The gate
is a recorded-trace test: the pre-refactor env's obs on a recorded g2 episode equals the refactored env's to
the bit, plus g2 and r17 still passing on the ABA.

Three things are deliberately absent from the GPU side: pass verdicts, eval statistics and gait judgement. A
number from the GPU side is never a result. (The transfer check in §2 reads GPU *training* measures, not a
success rate; see there.)

### What a task declares

| field | meaning |
|---|---|
| reset | a distribution over start states, drawn by physics wherever possible (drop a random pose and let it settle), never from authored poses alone. It can include **hand-off states** (§3). Judge seeds whose start is settled are settled on the ABA and recorded, so the judge's starts are the ABA's, not MuJoCo's. |
| scene | flat ground or a terrain tile: a seed, a type and a difficulty level 0–9. |
| commands | per task: asked speed and yaw rate, gait parameters (§2a), goal point, target (ledge edge, gap far side, wall face) as a position in the trunk frame. Resampled within the episode where the task asks. |
| obs | the core plus blocks: `gait` (the commanded gait's phase sin/cos per leg, frequency, duty), `command`, `height_map`. Blocks a task does not use are absent, not zeroed. |
| terms | named per-step quantities. The weights live in stage JSON, not in the task. |
| done | fall, a non-paw body touching (where the task forbids it), timeout (bootstrapped). Tail links touching the floor are allowed in every task. |
| disturbances | pushes the task applies on purpose: an impulse at a named body point (§2b1). Logged; the only outside forces the honesty check allows. |
| outcome | the per-episode record `eval.py` counts: success flag plus the measures the criterion names. |
| criterion | e.g. "20 of 20 seeds succeed; 0 falls; torque ≤ 1.02 cap; same at 120 sweeps". The numbers live in the task, are copied into the spec, and are printed in `pass.json`. |

### Height map

Fine rows: 0.30 m behind to 0.90 m ahead, ±0.30 m to the side, 0.04 m spacing (31 × 16 = 496 points). Coarse
far rows: 0.90–2.10 m ahead and ±0.60 m to the side at 0.10 m (12 × 13 = 156 points). Total 652. The far rows
exist because at 2.5 m/s the cat takes off 0.2–0.3 m before an edge, so a 1.0 m gap's far edge is 1.2–1.3 m
ahead at take-off, beyond the fine rows; and the wall kick's wall can stand beside a ledge, outside ±0.30 m.
Each value is the terrain top relative to the trunk height, clipped to [−1.5, +2.0] m (a 1.5 m wall seen from a
trunk at 0.25 m is +1.25 m, inside the clip; the old text said it would exceed the clip, which was wrong). Both
sides sample one 1 cm raster that `terrain.rs` makes from the boxes; torch does a nearest lookup.

Parkour tasks also get the **target in the command**: the ledge edge's or gap far edge's nearest point, and
for the wall kick the wall face's nearest point and normal, all in the trunk's yaw frame. That replaces the
old 1D wall ray, which looked only along the heading. A real cat uses vision; the game cat has privileged
state, so **no teacher–student distillation to depth** is needed (Zhuang 2023, Cheng 2023 and Hoeller 2024
each spend a phase on it).

### Terrain on the GPU: per-world geometry first

In MuJoCo every world holds every geom of the model, so legged-gym's shared tile field makes cat-geom × box
pairs scale with the whole field (for example 46 cat geoms × a few thousand boxes per world × 4 096 worlds).
The primary design is therefore **per-world geometry**: one model with a fixed small set of boxes (about 6–10,
enough for one tile: run-up floor, ledge or two platforms, wall), whose positions and sizes are set per world
from the tile generator. Curriculum (Rudin 2021's game-inspired rows: up on success, down on failure) changes
a world's tile parameters at reset.

Not verified: whether MuJoCo Warp batches `geom_pos` and `geom_size` per world. gpu31 checks it in step 0
(§4). If it does not: a batched heightfield per world if MJW supports one; otherwise the one-tile model with
the tile's boxes moved through a per-world body pose (batched `xpos` of a free or mocap body carrying the
boxes), with sizes fixed per model and one model per tile type. Step 0 measures steps/s with a dummy tile
against flat ground; the budget is a ≤ 25 % cost.

## 2. The tasks (all on the 31-body cat)

**The common pass core** for every task: 20 seeds, the deterministic policy on the 31-body ABA (the tree the
spec names) with `Pad::cat` paws, torque ≤ 1.02 × Hill cap on every substep, 0 outside forces beyond declared
disturbances, and the same verdict at 120 sweeps as at 30. **20 of 20 bounds the failure rate below about
14 % at 95 % confidence** (rule of three, 3/20). It is a gate, not a reliability claim; where the plan needs
more (get-up's 200 random starts, composition), it says so.

**Family regression rule.** Every checkpoint of a shared policy family (locomotion: walk, gaits, pushes,
terrain, jumps, parkour) must re-pass every earlier criterion that family has passed, on the ABA, before it is
called a pass. Fine-tuning that forgets an earlier skill is a fail. `eval.py --family <f>` runs the family's
list; the list lives in the family's stage directory.

The GPU settings carry over from g2: 4 096 worlds, DR on mass ±10 %, contact stiffness ×½–×2 (pad stiffness
too), latency 0–4 substeps, friction 0.6–1.2 (the floor; the judge's fixed values are in the spec), the 20 ms
action filter, and a floor-touch margin re-measured on the 31-body tree.

**Transfer check (replaces the 5-seed canary).** Every 30 minutes of a GPU run, the latest checkpoint runs on
both engines from the **same 5 recorded starts** (ABA-settled), deterministic policy, same commands. Compared
continuously: per-term return, peak paw force, non-paw contact steps, and time to fall (or episode length).
The run stops if any ratio GPU/ABA leaves its band: per-term return 0.8–1.25, peak paw force 0.9–1.1,
non-paw contact steps and time to fall within ±25 % (or both zero). The bands are a first setting, tightened
from the walk's measured ratios once w31b has them. This replaces a success-rate comparison, which is empty
early (both 0 %), needs 2 of 5 seeds to disagree, and would have needed a GPU success rate the GPU side does
not compute. It is a run monitor, not a verdict; the verdict is `eval.py`'s.

### (e) First: the 31-body base (walk, port, action map)

- **The GPU port: built** (§0.2). What remains is owned by gpu31 and gated as below:
  - the pad (a `Pad::cat` fit, or the pad force in torch, gpu-env plan step 4);
  - passive tissue (`anatomy31_tissue`) and the per-link axial caps (row T);
  - per-world tile geometry (step 0, §1);
  - the obs and reward inside the CUDA graph (gpu-env plan step 6).

  **Physics equivalence gates, ABA against GPU, same start and commands, tightened to the measured values plus
  margin:** stand and stand + half the open-loop torque: COM gap ≤ 1.5 mm, pitch/roll ≤ 1.0°, hinge RMS ≤
  0.3°, paw contact agreement ≥ 99 %, paw loads within 0.02 BW. New scenes: a 0.3 m upright drop under the
  stance hold (**peak paw load within 10 %** and pad compression within 20 %; 10 % because `fall::failures`
  separates 14.5 from 13.1 BW, an 11 % gap, so a 20 % engine gap could flip a verdict), and a lying-and-sliding
  scene (the get-up's regime; COM path and trunk attitude reported, gate set from the first measurement). The
  open-loop torque scene is compared once the ABA's NaN clamp is fixed (raised to body31).
- **The walk (row 1, running).** w31a passes the fall and speed parts on the ABA (0.407 m/s, 0 falls) on a
  2-leg diagonal gait. w31b fine-tunes with mirror and periodic terms toward the table's four-beat walk.
  **Pass:** learned-walk's criterion on the 31-body ABA (20 × 30 s, 0 falls, speed ≥ 0.75 × asked, heading
  within 20°, every leg stepping, no body but paws and tail on the floor, caps, 120 sweeps), plus the walk
  gait's [M] targets (footfall order LH → LF → RH → RF, stride frequency and duty within the table's ranges).
  If w31b's periodic terms do not get a four-beat walk, the walk becomes the first commanded gait of §2a (the
  gait block in the obs, a walk command) rather than a separate fix.
- **Action map: decided per family, on a task that needs the spine.** The walk barely uses the spine, so an
  A/B there would keep the 116-wide map by default and bind the gallop and righting to it untested. Instead:
  - **(A)** Full per-hinge (116 wide).
  - **(B)** Axial synergies: the spine, neck and tail chains each driven by 3 commands (pitch, yaw, roll),
    spread over their hinges in fixed shares proportional to the stance hold's stiffness; limbs per hinge.
    16 × 2 + 4 chains × 3 × 2 = 56 wide.

  The locomotion family runs the A/B in the half-bound's first proof (row 5); the fall family in the
  righting first proof (row 3). 1.5 GPU-h each arm. Keep (A) unless (B) passes on the ABA and (A) does not in
  the same budget. The walk keeps whatever map w31a used until then; if the half-bound picks (B), the walk is
  remapped and re-passed (family regression rule).
- **New output dimensions start quiet.** Weights mapped from a smaller policy (g2's limbs, or a map change)
  start the new outputs at zero weight **and** a low log-std (−2.0, std 0.14, against the default 0), so PPO's
  exploration noise does not shake the held spine and tail from step 0. The std is learned from there.

### (a) Gaits: commanded, Walk-These-Ways style (M6 part 2)

Cat data (`gaits` in the reference):

| gait | speed, m/s | stride Hz | duty | footfall phase (LH = 0) | conf |
|---|---|---|---|---|---|
| walk | 0.2–1.1 | 1.85·v^0.59 | fore 0.943−0.172f, hind 0.888−0.173f | LF .25, RF .75, RH .5 | M |
| trot | 1.0–2.2 (walk→trot 1.0–1.1) | 2.2–2.9 | 0.34–0.56 (0.54 fore / 0.49 hind at 1.5) | diagonals, fore 2 % late | M/D |
| half-bound | 1.8–3.5 | none in the reference | 0.25–0.40 [E] | hinds together; LF .5, RF .75 | E (secondary, Wetzel 1977) |
| rotary gallop | 2.5–6.0 (trot→gallop 1.8–3.5, typical 2.5) | 2.5–4.0 | none in the reference | LH 0, RH .11, RF .5, LF .75 | M speeds, E phases |

Spine data: in the half-bound the lumbar spine flexes in the gathered phase and extends at hind push-off, one
epaxial burst per stride [M qualitative, English 1980, van der Meche 1976].

**Choice: commanded gaits (critic option a), not emergent.** Today's clock (`env.rs::gait`) switches gait at
hard speeds and rewards matching it, so a transition test "inside the table's band" is true by construction,
and a `cot` term cannot make gait choice energy-driven. Of the two fixes, commanded gaits are picked because:
- The game needs to choose the gait (a stalking walk at trot speed is a valid cat behaviour); Margolis &
  Agrawal 2023 make frequency, phase offsets and duty an explicit command for exactly this controllability.
- Emergent gaits (Fu 2021 energy; Shafiee 2024 viability) would give a gait the plant prefers, and this plant's
  hind push is half a cat's (§0.7). The result could be a cat-unlike gait the criterion can then only report.
- The half-bound and gallop phases are [E]; a commanded gait makes them the *command's defaults*, not a judged
  truth about cats.

So:
- **Policy.** One locomotion policy, from the 31-body walk (§2e). Steering (r17's goals) folded in.
- **Commands.** Speed 0–max and yaw rate ±1 rad/s, held 2–6 s then redrawn. **Gait command:** stride
  frequency, per-leg phase offsets (LF, RF, RH relative to LH) and duty. Training samples it around each
  gait's defaults: the [M] table values for walk and trot; for the half-bound and gallop the [E] phases and the
  ranges above (frequency 2.5–4.0, duty 0.25–0.40). The defaults are one table in the gait task's spec; the
  game's speed → gait choice is the selector's (§3), not the policy's. Each default command is checked against
  the table it comes from when the spec is written (the old clock asked a 0.404 duty at 2.2 m/s, outside the
  half-bound's own 0.25–0.40).
- **Obs.** The core, `gait` (phase sin/cos per leg from the commanded frequency and offsets, the commanded
  duty), and `command`.
- **Terms.** As learned-walk's 18, with `contact_ok`, `stance_speed` and `swing_load` reading the *commanded*
  phase and duty. Mirror loss off for non-symmetric commands. `cot` stays as a small regulariser on effort; it
  makes no claim about gait choice.
- **Termination.** As walk.
- **Pass, per gait** (20 cats × 30 s, the gait's default command at its typical speed: trot 1.5, half-bound
  2.2, gallop 3.0, or the plant's top speed if lower):
  - 0 falls, speed ≥ 0.85 × asked;
  - the footfall order of the commanded gait, and each leg's touchdown within 0.1 stride of the **commanded**
    phase (this checks command-following, which is what the policy is for);
  - trot: stride frequency and duty within the [M] ranges;
  - half-bound and gallop: frequency within the gallop's [M] 2.5–4.0 Hz; duty and phases **reported as
    measurements**, not gated against cat data.
- **Pass, gait switches.** 20 cats ramp 0.4 → top → 0.4 m/s at 0.5–1.5 m/s² while the gait command switches
  walk → trot → half-bound → gallop and back at the table's typical speeds, 3 cycles: 0 falls, speed within
  0.85 × asked within 1 stride of every switch. The gait label (`analysis::metrics::label_gaits`) and the speed
  at each label change are **reported**, not gated: the label is per stride, and at 0.5–1.5 m/s² speed moves
  0.2–0.6 m/s per stride, more than the 0.1 m/s walk→trot band.
- **Risk: top speed.** Unknown; hind push is half a cat's. Measured in the trot and half-bound proofs. If it
  is under 2.5 m/s (the typical trot–gallop switch [M]), it is raised to the owner, not trained around.
- **Smallest first proof (row 2).** Trot at 1.5 m/s by trot command, from the walk, 3 h, transfer check at
  every 30 min. Pass: the trot criterion on 20 ABA cats, plus the walk's re-pass.
- **GPU-steps:** trot 1 G, half-bound and gallop 3 G, switches 1 G.

### (b) Recovery (M6 part 3)

#### b1. Pushes while walking or galloping

- **Data.** Cats keep their balance under 5 cm platform translations standing [M, Macpherson 1988; G1's
  `p-stand`]. No push data for walking cats [E].
- **Disturbance, defined once in the spec.** A horizontal impulse J applied at a named point: the origin of the
  trunk link nearest the whole-body COM at the stance (the spec records the link name). J = m_total · Δv, so
  the whole-body COM velocity changes by Δv; Δv 0.2–1.0 m/s in any horizontal direction. Both engines apply it
  as a force J/dt over one substep. Plus up to ±2 rad/s of yaw, applied as an angular impulse about the same
  point. Every 2–5 s, curriculum on magnitude, declared to the honesty check.
- **Policy.** The locomotion policy with the disturbance on (the same task with a DR flag).
- **Pass.**
  - `p-push-strong` (0.5 m/s pushes standing, by the impulse above). The hand-built only measures it, so
    passing it is "beating" it.
  - 20 cats × 30 s walking at 0.4 and trotting at 1.5, a 0.5 m/s push every 3 s from a random direction, 0
    falls, back to 0.85 × asked speed within 1.5 s [E].
  - G1's `p-stand` (platform translations) is **reported, not gated**: training has no moving floor, and a
    moving platform on the GPU needs a batched mocap body that has not been checked. If the owner wants it
    gated, gpu31 adds it and b1 trains on it.
- **First proof.** Resume the trot with 0.3 m/s pushes, 1 h, after the disturbance is in the task mirror.
- **GPU-steps:** 1 G.

#### b2. Get-up from any pose

- **Data.** No cat get-up timing. The hand-built ceiling `MAX_GETUP_S` of 1.5 s is scaled from greyhound data
  [E] (`getup/mod.rs:121`).
- **Reset.** Training: a random pose uniform in each hinge's range, spine and tail included, random orientation,
  dropped 0.1–0.4 m and settled 1 s on the GPU. 20 % of starts from the 13 `GATED_POSES`, 20 % from hand-off
  states (§3). **Judge:** the same draws settled on the ABA and recorded, so the judged start distribution is
  the ABA's.
- **Warm start.** The hand-built get-up as a prior: behaviour cloning from ABA rollouts of it (`GATED_POSES`
  and random poses), then PPO with a decaying tracking term (DeepMimic, Peng 2018). Recording those rollouts on
  the CPU is data, not training, but the owner's rule is about the CPU, so this is §7 decision 2. If refused, the
  hand-built controller runs on the GPU env (it is a controller over the same tree) to make the data there.
- **Obs.** The core; height over the floor; no gait block.
- **Terms.** COM height share, trunk up · world up (pelvis and thorax_2, as the hand-built's predicate), four
  paws loaded, stillness once standing, power, action rate, over_cap, head downward speed above 0.65 m/s
  penalised (`getup/scenes.rs:33`). `body_touch` not penalised.
- **Termination.** 6 s timeout (`RUN_S`) or standing still for 1 s (success).
- **Pass (the hand-built's judge).** Standing by `failures_within`'s predicate (COM share ≥ 0.85, speed ≤
  0.10, cap ≤ 1.01, overrun ≤ 0.01 rad, head speed ≤ 0.65 m/s) for all 13 gated poses × 20 seeds, and for ≥ 95 %
  of 200 random-pose starts (≥ 190; this bounds the failure rate under about 8.5 % at 95 % confidence).
- **Beats the gate.** The same, with p95 time under the hand-built's baselines (about 2.9 s side and back,
  1.4–1.5 s belly, 0.58 s shove-forward), and the measured-only `ShoveSideways` and twisted-chest postures
  passing.
- **Risk.** The engines differ most here. If the transfer check stops a run, the fix is in the GPU env, in
  order: widen contact DR until the ABA sits inside it; fit body-capsule contact to the ABA on gpu31's
  lying-and-sliding scene (`equiv.py`, raised to gpu31); train with a margin on the measures the judge reads.
  If none closes the gap, it is raised.
- **First proof (row 4, on the tissue tree).** Side-lying only, 1 h GPU from the BC warm start, then 20 ABA
  seeds against the side baselines.
- **GPU-steps:** 2 G.

#### b3. Righting and landing from 0.5–1.5 m

- **Data.** 1 m drop to landing 0.333 s (0.324–0.342) [M, Higurashi 2026]. Righting complete in 0.25 s
  (0.2–0.3) [D]. Front half turns 83 ms (72–94) before the rear [M]. Fore legs tucked, hind extended, then
  swapped [M, Marey 1894]. Fore paws first up to 1.8 m, fore-to-hind 60 ms at 1.0 m [M, Wu 2019]. Peak GRF per
  limb at 30/50/70/90 cm [M, Wang 2019]; fore peak at 1.0 m 29.4 ± 8.4 N/kg [M, Wu 2019]. Minimum righting
  height about 0.3 m [E].
- **Policy.** One "fall" policy for righting and landing.
- **Warm start.** The hand-built righting (passes `rights_within_the_reference_time_on_its_muscles`) and
  landing, by BC plus a decaying tracking term, as in b2 (same data question, §7 decision 2). Kurtz 2022 found
  trajectory optimisation plus supervised learning beat a pure state→action policy for this manoeuvre; the
  hand-built controller is that reference here.
- **Reset.** Upright ±15° drops from 0.3–1.5 m (curriculum up). **Back releases start high (1.5 m, most air
  time) and the curriculum lowers them to 0.5 m**; starts below 0.5 m on the back give failure signal only and
  are not trained. Zero initial angular momentum. Forward speed 0–1.5 m/s. 20 % land on a ledge top.
- **Obs.** The core, time since release, height over the terrain.
- **Terms.** A **dense per-step attitude term through flight**: the angle between trunk up (pelvis and
  thorax) and world up, weighted up as height over the terrain falls (Rudin 2022's dense attitude reward).
  Then the touchdown events: fore paws first, peak paw force over the energy limit (1.5·(1 + h/stroke) BW,
  `fall.rs:194`), as a penalty against an **ABA-calibrated margin** (the drop equivalence's GPU/ABA peak
  ratio), sternum and head clearance, standing within 1 s, power, over_cap.
- **Termination.** Head or trunk touching (fail), standing still (success), or 3 s.
- **Pass (the hand-built's judges, 20 seeds each).**
  - `rights_within_the_reference_time_on_its_muscles`: tilt ≤ 30° by 0.30 s;
  - `fall::failures` at 0.5, 0.7, 1.0 and **1.5** m (the hand-built fails 1.5 m: 14.5 > 13.1 BW, sternum −27
    mm, never stood);
  - `landing::scenes::failures` on the flat 0.3–1.0 m and the 0.5 m ledge scenes;
  - `rolled_landing_stands` at 0–15° roll.
- **Beats the gate.** Everything the hand-built passes plus at least one measured-only row: flat 1.5 m,
  forward landings at 0.5/1.0/1.5 m/s, or the ledge catch.
- **First proof (row 3, on the tissue tree).** Upright drops 0.3–0.7 m, 2 h: `landing_gates` flat 0.3–0.7 m
  on 20 seeds. Then back-release righting from 1.5 m down to 1.0 m, 2 h, with the action-map A/B (§2e), judged
  by the righting gate.
- **GPU-steps:** 3 G.

### (c) Jumps: ledges 0.25–1.0 m, gaps to 1 m (M6 part 4)

- **Data.** Max take-off 3.43 m/s (2.86–4.11) [M, Harris & Steudel 2002]. Launch 0.15 s [M, Zajac 1981]. Mean
  hind GRF 3.3 BW [D]. Extension order hip → knee → ankle [M]. Reachable ledge 1.3 m [E].
- **The plant's ceiling comes from an independent search, not the learner.** Before training, terrain-jump runs
  `ceiling.py`: CMA-ES over a parameterised open-loop take-off (as `jump/REPORT.md`'s `capability`, extended
  with lumbar and thoracic extension), batched as thousands of worlds on the GPU env, the best plans confirmed
  on the ABA. It reports the take-off speed, the standing ledge height and the standing gap width the plant can
  reach. §0.7 predicts about 2.0–2.2 m/s and no spine gain. A bar is labelled **plant-limited** only if this
  search, confirmed on the ABA, cannot reach it.
- **Bars (absolute).**

  | target | needs | bar |
  |---|---|---|
  | ledge 0.25 m standing | rise ≈ 0.1 m | **required**, 20 of 20 |
  | ledge 0.5 m standing | rise ≈ 0.2–0.25 m + fore hook-on | **target**; plant-limited only with the search's evidence |
  | ledge 0.6–1.0 m standing | rise 0.35–0.7 m, 2.6–3.7 m/s | not a standing bar (above the search's ceiling); §2d |
  | gap 0.5 m standing | range 0.4 m at 2.0 m/s and 45° + body reach | **required**, 20 of 20 |
  | gap 1.0 m | run-up ≥ 2.5 m/s horizontal + 1.9 vertical: flight 0.39 s, ≈ 1.0 m + reach | **target**; needs §2a's top speed ≥ 2.5 m/s; plant-limited only with the search's evidence (the search includes a run-up) |

- **Curriculum (Atanassov 2025's reference-free stages).** Stage 1: an **in-place vertical jump** on flat
  ground, rewarded on apex height and clean take-off and landing; this also measures the learned take-off
  ceiling directly against the search's. Stage 2: forward jumps to a marked spot. Stage 3: obstacles (ledges,
  drop-downs, gaps). The hand-built jump is a weak prior (`onto_ledge_25` from 1 of 3 seeds, hunched), so it
  is used only as an optional take-off tracking term in stage 1, not as BC: a disagreement with the critic's
  "use all four as priors", because cloning a hunched landing would teach the flaw the bar penalises.
- **Scene.** Tiles (per-world geometry, §1): a ledge of height h (box 1 m wide, 0.6 m deep, as `jump::ledge`),
  a drop-down, and a gap of width w between platforms, with a 0–3 m run-up. h 0.15–1.0 m, w 0.2–1.0 m.
- **Commands.** Speed and heading, plus the target (§1, height map).
- **Obs.** The core, `command`, `height_map` (fine and far rows). New blocks start at zero weight and low
  log-std (§2e).
- **Terms.** Progress to the far waypoint; landing-paw slip; edge violation (a paw within 5 mm behind the edge,
  `measure.rs`); `hunched` once landed; over_cap, power. **Soft dynamics first** (Zhuang 2023): penetrable
  obstacles with a penetration penalty, then hard.
- **Termination.** Fall, trunk or head on a box edge, or 4 s + 1 s per m of run-up.
- **Pass.** Per level, 20 seeds: the top or far side reached with `Landing::violation() == 0`, standing
  un-hunched (spread ≥ 0.8) within 1 s, 0 falls; the required bars above must pass, and every passed level is
  listed. Beats the hand-built `onto_ledge_25` (1 of 3 seeds, hunched) at 0.25 m with 20 of 20 un-hunched.
- **First proof (row 9).** Stage 1 and ledges 0.15–0.30 m, 3 h.
- **GPU-steps:** in-place stage 0.5 G, ledges 3 G, gaps 3 G.

### (d) Wall parkour: wall kick, run-up to a ledge, mixed courses (M6 part 5)

- **Data.** No cat measurement of wall-assisted jumps [E]. Robotics: Cheng 2023 (Extreme Parkour), Zhuang 2023
  (Robot Parkour Learning), Hoeller 2024 (ANYmal Parkour); none does a wall kick. The closest is Rudin et al.'s
  wall-to-wall jump in **low gravity** (T-RO 2022). This task is new ground.
- **Why it matters.** On this plant a wall kick is the only route above the standing ceiling (§0.7).
- **Physics: the friction cone bounds it.** The wall is a box face with Coulomb friction and no claws. Vertical
  force on a vertical face is friction only, at most μ·N, and friction opposes the paw's slip, so a cat already
  rising gets no lift from its run-up: lift comes only from the legs pushing down along the wall while N holds
  the paw. With N from decelerating a 2.5 m/s run-up (about 10 N·s on 4 kg), a full 1.9 m/s vertical push
  (7.6 N·s) needs μ ≳ 0.76 over the same interval. The ABA's box uses avian's `Friction::default()` unless a
  scene sets it, and the GPU DR spans 0.6–1.2; friction-dominated contact is where the engines differ most. The
  old "two pushes from the 0.19 m budget give about 0.4 m" ignored all this and is withdrawn.
- **Wall friction is fixed in the spec** for the judge (one value, printed in `pass.json`), and the GPU DR's
  wall range is centred on it.
- **Feasibility before RL hours (row W).** terrain-jump runs `ceiling.py` for the wall kick: CMA-ES over a
  parameterised open-loop plan (run-up speed, approach angle, wall contact timing, the hind push profile),
  batched on the GPU env, best plans confirmed on the ABA. It reports reached ledge height against μ (0.4–1.2)
  and at the judge's μ.
  - If the search, at the judge's μ, reaches 0.8 m on the ABA, the bar below stands and the 5 G are budgeted.
  - If it reaches the standing ceiling + 0.1 m but under 0.8 m, the bar becomes the search's height minus 0.05
    m and the budget is cut to 3 G.
  - Otherwise the wall kick is raised to the owner (§7 decision 1) before any RL hours.
- **Scene.** A wall (box 0.1 m thick, 1.5 m tall) beside or in front of a ledge of height h, 1–4 m run-up.
  Courses are 3–6 tiles chained from (c) and (d).
- **Obs.** As (c); the target includes the wall face's nearest point and normal (§1).
- **Terms.** As (c). Wall contact allowed for paws and tail only; other wall contact is a fail. Progress along
  the course.
- **Pass (absolute).** Wall kick: a 0.8 m ledge (or the feasibility-set height), 20 of 20, no non-paw wall
  contact. Course: 20 random courses of 4 tiles at the level each skill passed alone, ≥ 18 of 20 finished, 0
  falls.
- **First proof.** Wall beside a 0.5 m ledge, 2 m run-up, 4 h, after row W clears and (c) passes 0.3 m.
- **GPU-steps:** wall kick 5 G (or 3 G, above), courses 3 G.

### In the game (M6 part 6)

The policies run through `policy.rs` and `obs.rs` with the selector (§3) on the off-screen scene path.
**Pass:** (1) the game's obs equals the env's obs within 1e-6 on recorded ABA traces of every task (both use
`obs.rs`, so this catches wiring, not formulas); (2) the composition eval (§3) run in the game; (3) the same
outcome as the judge on 3 scenes per skill. No retraining: every policy is already a 31-body policy.

## 3. Skill composition: specialists plus a context selector (picked)

| | one multi-skill policy | specialists + selector |
|---|---|---|
| examples | Cheng 2023; Margolis 2023; Rudin 2022 | Hoeller 2024 (skill catalogue + navigation selector); Zhuang 2023 (specialists, then distilled); Lee 2019 (learned behaviour selector) |
| transitions | smooth, learned in one network | the weak point: the next skill starts from states it never saw |
| training | one env and run; tasks interfere and forget | independent, parallel runs that fit the schedule and the worker split |
| judging | a regression shows only in a full eval | each skill has its own eval and gate |
| obs/action | one obs covers every task | each policy sees only its blocks |

**Pick: specialists plus a selector.** Each family is itself multi-skill where the skills share a regime:

1. **Locomotion**: gaits, steering, pushes, terrain, jumps and parkour (Cheng 2023's structure).
2. **Fall**: righting and landing.
3. **Get-up.**

**The active policy owns its own flight and contact phases.** A state rule like "no paw loaded and COM falling
→ fall" fires in every gallop and half-bound flight, every jump descent (a 1 m gap has 0.39 s of flight),
every drop-down; "up < 0.6 → get-up" fires during a wall kick. So the selector hands over only when the active
policy's **context is violated**:
- **Envelope.** Each policy's pass records the envelope of states it was trained on: trunk attitude (roll,
  pitch from upright) and angular rate percentiles (p99.5) over its training distribution, written into its
  `pass.json`. Leaving the envelope for 50 ms hands to fall if no paw is loaded, to get-up if the trunk is
  low and at rest.
- **Fall predictor (secondary).** The locomotion critic's value below a threshold calibrated on the ABA (the
  value at which ≥ 90 % of judged episodes go on to fall), as Lee 2019 effectively uses. Secondary because a
  critic's value scale moves with DR and fine-tuning; it is re-calibrated at each pass.
- **Fall → get-up** when the fall policy's episode would end (standing still: locomotion; lying: get-up);
  **get-up → locomotion** on the get-up's own success predicate.

A learned selector (Lee 2019, history and previous behaviour as input) is the reserve if the envelope rule fails
the selector test.

- **Hand-off states go into each receiver's reset.** A fall that ends lying → get-up start; a get-up that ends
  standing → locomotion start at speed 0; a locomotion fall → get-up start. `eval.py --handoffs` writes them
  from the giver's judged ABA episodes into `tools/learn/handoffs/<from>-<to>.npz` at every pass.
- **Composition eval (game-policy):** 20 cats, scripted shove, trip and drop sequences, 60 s each, must end
  standing and walking with 0 timeouts (M6 part 3's "carries on"). **Selector test:** a gallop at top speed, a
  1 m gap (or the passed gap level) and a wall kick each run with **0 selector switches** on all 20 seeds.

Distillation into one student (Zhuang's DAgger step) stays in reserve, used only if the composition eval fails
on hand-offs after the reset fix; about 4 h.

## 4. GPU schedule (31-body)

### Capacity

- **VRAM.** gpu31 records the 31-body runs' `nvidia-smi` memory in step 0. Estimate: 2–3 GB per run at 4 096
  worlds, so 2 runs fit easily in 10.5 GB.
- **GPU time.** The bench saturates from 4 096 worlds (§0.3): the 31-body cat is compute-bound, so concurrent
  runs share a fixed total. **Plan: 1–2 slots**, not 3: three runs at about 20k steps/s each slow every PPO
  iteration. Two slots only if step 0 shows the total holds within 10 % of one run's; otherwise one slot at
  4 096–8 192 worlds, with runs queued.
- **CPU.** The 18-body env was launch-bound (CPU), and in training the 31-body env is still 25–50 % host time.
  Trainers run with **reserved cores** (2 per run, through `heavy`'s reservation or a cgroup CPU weight), not
  `nice`, which loses to load 120–300. ABA judge evals (20 × 30 s ≈ 15 s unloaded on 8 threads; get-up's 460
  episodes several minutes; regression and family re-passes) go through `heavy`.

**Step 0 (gpu31, about 1 h, before row 2).**
1. Move the obs and reward into the CUDA graph (gpu-env plan step 6); the bench's 115k graph figure against
   60k in training says this is the cheapest gain.
2. Re-bench training throughput **under the real host load**, with reserved cores: 1 and 2 concurrent runs at
   4 096 worlds, and 1 run at 8 192.
3. Check whether MuJoCo Warp batches `geom_pos` / `geom_size` per world, then bench a dummy tile (8 boxes)
   against flat ground. Fix the terrain design (§1) from that.
4. Fix the slot count and worlds per run. Record all of it in the gpu-env design.

### Order and hours

Hours are GPU wall-clock at **60k steps/s total (216 M steps/h)**, i.e. about 4.6 h per G. A "G" is 10⁹
control steps. Each row has a band: these budgets are [E], from g2's and w31a's runs scaled by task
difficulty; the wall kick's is the least known.

| # | task | owner | G (band) | h at 60k | depends on |
|---|---|---|---|---|---|
| C | 31-body GPU port, physics equivalence (stand, stand + torque) | gpu31 | – | – | **done** |
| 0 | first bench: 55–64k in training, 115k bench graph | gpu31 | – | – | **done**; step 0 above redoes it under load |
| A | `--body 31` judge | learned-walk | – | – | **done** (w31a judged on it) |
| 1 | 31-body walk: w31a passes falls and speed; w31b fine-tunes the gait (exempt from the parity gate) | walk31 | 0.9 (0.5–2) | 4 (2–9) | running |
| B | task-core: Task trait, spec writer, `task_parity.py`, walk ported, deletions (§1), g2 obs bit-identity, 18-body regression | task-core | 0 | 0 | today (code) |
| T | tissue tree on the GPU: export `anatomy31_tissue`, pad fit, drop and lying-and-sliding equivalence; re-judge passed checkpoints | gpu31 | 0 | 0.5 | today (code) |
| S | step 0 (graph capture, re-bench under load, per-world geometry check) | gpu31 | – | 1 | today |
| W | ceiling searches (`ceiling.py`): standing jump and gap with spine, wall kick against μ | terrain-jump | 0.2 (0.1–0.5) | 1 | S, T |
| 2 | trot by gait command (a, first proof) | gaits | 1 (0.5–2) | 4.6 | 1, B |
| 3 | fall: drops 0.3–0.7 m, then righting from 1.5 → 1.0 m with the action-map A/B (b3 first proof) | recovery | 1 (0.5–3) | 4.6 | 1, B, T |
| 4 | get-up, side poses, BC warm start (b2 first proof) | recovery | 0.3 (0.2–1) | 1.4 | 1, B, T |
| 5 | half-bound (with the action-map A/B) and gallop; top speed measured | gaits | 3 (2–6) | 14 | 2 |
| 6 | fall to 1.5 m and forward landings; beats `fall_gates`, `landing_gates` | recovery | 2 (1–4) | 9 | 3 |
| 7 | get-up any pose; beats `getup_gates` | recovery | 1.7 (1–4) | 8 | 4 |
| 8 | gait switches + pushes (a, b1) | gaits | 2 (1–3) | 9 | 5 |
| 9 | per-world tiles; in-place jump stage; ledges 0.15–0.3, then to the bars (c) | terrain-jump | 3.5 (2–6) | 16 | 2, W, S |
| 10 | gaps with run-up (c) | terrain-jump | 3 (2–6) | 14 | 5, 9 |
| 11 | wall kick (d), only as row W allows | terrain-jump | 5 (3–12) | 23 | 9, W |
| 12 | mixed courses (d) + composition eval and selector test (§3) | terrain-jump, game-policy | 3 (2–5) | 14 | 10, 11, 6, 7 |
| 13 | in-game: `policy.rs` + selector, obs equality, off-screen scenes | game-policy | 0 | 0 | 12 |

Totals: about 26.6 G, **about 123 GPU wall-hours at 60k, about 160 h with 30 % for reruns: about 6.5–7
days** of continuous GPU time. The band is about 16–54 G, i.e. 3–10.5 days before contingency; most of the
spread is the wall kick and the gallop. If step 0's graph capture reaches about 100k in training, every hour
figure drops by 40 %. Concurrency does not shorten a compute-bound total; it only orders the work.

**Critical path:** walk (1, running) → task-core's parity gate (B) → trot (2) → ledges (9, also needs W) →
wall kick (11, only if W clears) → courses (12). Rows 3 and 4 also wait on T, but they are off the critical
path. B is now the gate the GPU waits on after row 1, so **B is staffed first**, with T and S in parallel.

Slot rule: no slot idles. When a run waits on a judge or a code change, the slot takes the next row whose
dependencies are met. A run past 1.5× its estimate without its eval improving across two transfer checks is
stopped and raised.

## 5. Worker split (claims)

Live claims today: learned-walk owns `src/physcat/learn` and `tools/learn`; gpu-physics owns `tools/gpu-learn`;
body31 owns `aba`, `anatomy31`, `muscle`, `axial`. task-core needs files from both of the first two, so they
are handed over when row 1's current fine-tune (w31b) lands.

| worker | claims | GPU slot | when |
|---|---|---|---|
| **gpu31** (gpu-physics continuing) | `tools/gpu-learn/{export/,mjcf.py,sim.py,bench.py,equiv.py}`, `designs/catsim-physcat-gpu-env.md` | short runs for S and equivalence | **today**: rows T, S |
| **walk31** (learned-walk continuing) | row 1's runs and their stage files (moved under `tools/gpu-learn/stages/walk31/` by task-core); hands `src/physcat/learn` and `tools/learn` to task-core | slot 1 | **now** (row 1) |
| **task-core** | `src/physcat/learn/{mod.rs,env.rs,obs.rs,spec.rs,task/mod.rs,task/walk.rs}`, `tools/learn/{eval.py,course.py,handoffs/}`, `tools/gpu-learn/{train.py,gpu_env.py,task_parity.py,tasks/__init__.py,tasks/walk.py,stages/walk*/}`; deletes `run_learn.py` and the 18-body mirror | none | **today, first priority** (row B) |
| **gaits** | `src/physcat/learn/task/{gaits,push}.rs`, `tools/gpu-learn/tasks/{gaits,push}.py`, `tools/gpu-learn/stages/{gaits,push}/` | 1 | rows 2, 5, 8 |
| **recovery** | `src/physcat/learn/task/{getup,fall}.rs`, `tools/gpu-learn/tasks/{getup,fall}.py`, `tools/gpu-learn/stages/{getup,fall}/`; to make the hand-built judges and controllers callable with a policy or as data: `src/physcat/righting/{mod.rs,fall.rs}`, `src/physcat/landing/scenes.rs`, `src/physcat/getup/scenes.rs` | 2 | rows 3, 4, 6, 7 |
| **terrain-jump** | `src/physcat/learn/{terrain.rs,task/jump.rs,task/parkour.rs}`, `tools/gpu-learn/{ceiling.py,tasks/jump.py,tasks/parkour.py,stages/jump/,stages/parkour/}`; the judge split in `src/physcat/jump/measure.rs`; per-world tile geometry by a raise to gpu31 | 1 or 2 as freed | terrain code after B; rows W, 9–12 |
| **game-policy** | `src/physcat/learn/{policy.rs,selector.rs}`, the composition eval, game wiring (scope raised then) | none | selector design after rows 3–4; rows 12 (composition), 13 |

Rules that keep them apart:

- Task-core's files belong to task-core while it lives, then to one owner the coordinator names. A task worker
  who needs a trainer or obs change raises it and does not edit.
- A task worker only adds files under its own task names. Shared types grow through a raise to the owner.
- Any change to a shared piece runs the 18-body regression (g2 and r17 on the ABA) and the g2 obs bit-identity
  test before review.
- A tree change runs §1's tree-change steps.
- Shots go to `shots/<worker>/`; checkpoints to the worker's `.scratch/runs/`. A pass checkpoint is copied to
  the hub with its `pass.json` (tree id and hash, spec hash, criterion, verdict).
- GPU slots are the coordinator's to assign. A worker with no run ready lends its slot by `fleetx raise note`.

## 6. What could make this wrong

- **The pad and tissue on the GPU.** Equivalence so far is stand-only, without the pad or tissue. If the drop's
  peak paw load cannot get within 10 %, the pad force moves to torch (gpu-env plan step 4): days, not hours,
  and rows 3, 4, 6, 7 wait on it. Row 1 and the gaits do not.
- **Transfer outside walking is unproven** (§0.1). The transfer check catches it within 30 minutes per run.
  No CPU fallback: a gap is fixed in the GPU env (contact DR, the lying-and-sliding fit, judge-side margins) or
  raised.
- **Throughput under load.** 60k was measured with unknown host load. Reserved cores and graph capture should
  hold or raise it; step 0 says.
- **Per-world geometry may not be batched** in MuJoCo Warp. The fallbacks in §1 cost model variety, not
  correctness.
- **The wall kick may be infeasible** at the judge's friction (§2d). Row W says so before any RL hour.
- **The walk's gait.** w31a's 2-leg diagonal gait may persist; then the walk becomes a commanded gait (§2e).
- **The tree's conditioning.** 13 g tail links (300:1 mass against the thorax), massless axis links, and the
  physics audit's gimbal-lock zero pivot at 90° yaw, plus the ABA's NaN clamp on the open-loop torque trace.
  The GPU env resets and counts NaN worlds (a rate above 1e-4 per step is raised to body31); the ABA judge
  reports any.
- **Plant limits bound gallop speed, ledge height and gap width** (§0.7). The ceiling searches (row W) and
  the top-speed measurement set them independently of the learner; bars above them are raised, not trained
  against.
- **Multi-gait interference** in one locomotion policy. Margolis 2023 shows a gait command works; if it fails,
  the family splits by speed band under the same selector.

## 7. Owner decisions this plan needs

1. **Jump ceiling and wall kick.** The cat takes off at about 2.0 m/s (≤ 2.2 m/s at 100 % of its isometric
   ceiling) against a real cat's 3.43; ledges above about 0.6 m need a wall kick, which friction may forbid
   (row W). Options: accept the plant's bars from row W; or ask the muscle-data owner to revisit the [E] hind
   extensors (`jump/REPORT.md` next step 1). The plan proceeds on the first.
2. **Hand-built controllers as training data.** Recording ABA rollouts of the hand-built righting, landing and
   get-up (and the jump's take-off) as behaviour-cloning data: is that "training on the CPU"? The plan reads it
   as data, not training, but asks. If refused, the controllers are run on the GPU env to make the data there
   (a port of each controller to torch, owned by recovery).
3. **The desktop GPU for about 6.5–7 days of continuous use** (band 3–10.5 days), at 1–2 slots.
4. **`p-stand` as a gate** for pushes needs a moving platform on the GPU (a batched mocap body, unchecked).
   The plan reports it and does not gate it unless told otherwise.

## 8. Response to the critic (18 Dec)

| # | required change | where | stance |
|---|---|---|---|
| 1 | rewrite for the built 31-body env; rows C and 0 done; tighter equivalence gates; row 1 vs B | §0.2, §0.4, §1 (row 1 exempt), §2e (gates), §4 | agreed; exemption taken |
| 2 | re-cost at 60k under real load; reserve cores; bench terrain at step 0; per-world geometry primary | §0.3, §4 step 0, §1 terrain | agreed; 60k is a training figure (55–64k, everything counted), host load not recorded, so step 0 re-measures |
| 3 | schedule `anatomy31_tissue`: tree id in spec and `pass.json`, re-equivalence and re-judging, contact rows on the tissue tree | §1 "Tree changes", §4 row T | agreed |
| 4 | gaits: commanded or emergent; drop the circular test and [E] point checks | §2a | commanded (WTW), for game control and because the plant's preferred gait may be uncat-like; switches judged on falls and speed, labels reported |
| 5 | selector leaves flight to the active policy; 0-switch test | §3 | agreed; envelope rule primary, critic value secondary (its scale drifts), learned selector in reserve |
| 6 | wall kick: GPU CMA feasibility against μ; absolute bars | §2d, row W | agreed; old 0.4 m estimate withdrawn |
| 7 | jump floor, absolute bars, independent ceiling, in-place stage, height map reach | §2c, §1 height map | agreed; the spine-gain hope is withdrawn (lumbar ×2 gave no gain) |
| 8 | matched continuous transfer check | §2 | agreed; bands are a first setting |
| 9 | delete `run_learn.py`, `eval.py` ABA-only, split `equiv.py`, one spec writer, delete the 18-body mirror, g2 obs bit-identity | §1 ownership and deletions | agreed; PPO moves to `tools/gpu-learn` so the trainer and its only backend have one owner; hand-offs are written by `eval.py` |
| 10 | hand-built controllers as priors; raise the CPU data question | §2b2, §2b3, §2c, §7 decision 2 | agreed for righting, landing and get-up; **partly disagreed for the jump**: its controller lands hunched from 1 of 3 seeds, so it is only an optional take-off tracking term, not BC |
| 11 | family re-pass on every checkpoint | §2 "Family regression rule" | agreed |
| 12 | action-map A/B on a spine task; low std on new dims | §2e | agreed; A/B per family (half-bound, righting) |
| smaller | G-step bands; `p-stand`; push definition; wall clip; ABA-settled starts; 1–2 slots; owner OK for the GPU | §4 table, §2b1, §1, §2b2, §4, §7 | agreed; `p-stand` reported, not gated (§7 decision 4) |
