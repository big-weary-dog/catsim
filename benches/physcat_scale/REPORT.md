# Will the physics scale to a 31-body cat?

`cargo bench --bench physcat_scale -- --push 0 --out <dir>` (quiet scene) and `-- --out <dir>` (push scene),
both through `heavy`, at commit da4bba3 plus this bench. Measured 17 Dec 2026 on the shared desktop (16 cores,
load average 14-15 while it ran), so the costs are the quietest of three runs and still noisy. Whole-run
repeats of the same setting differed by up to ±30%.

## Since the plant seam (17 Dec 2026)

The bench no longer carries its own avian rig or its own ABA. Its `avian` and `physcat ABA` engines are
physcat's own, stepped through physcat's `Plant` (`physcat.rs`, via the `catsim` library), so the bench
measures the code the game runs. rapier stays as the reference. Same scenes and cats; the shots folder holds
`bench/quiet` and `bench/push` (`results.md`, `results.csv`, `scale.png`).

Cheapest stable setting, ms per 60 Hz frame (median), quiet scene, against the numbers the ABA report
quotes (`src/physcat/aba/REPORT.md`, avian 32 × 3):

| bodies | avian 32 × 3, then | avian 32 × 3, now | physcat ABA, 2 substeps | physcat ABA, 16 substeps |
|---|---|---|---|---|
| 18 | 2.69 | 2.23 (gap 0.041 mm) | 0.071 (gap 0, sink 0.02 mm) | 0.57 |
| 24 | | 2.78 (gap 0.037 mm) | 0.084 | 0.67 |
| 31 | 4.22 | 3.30 (gap 0.047 mm) | 0.103 | 0.83 |

- avian through `AvianCat` lands where the bench's copy did: gap 0.041 mm against 0.042, sink 1.84 mm, root
  drop 28.9 mm against 28.8. Below 32 substeps it still folds at every size. The cost is lower than the old
  rows on a quieter machine, not from the change; the empty world cost 0.78-0.88 ms/frame this run.
- physcat's ABA (rigid contact through avian's narrowphase, PGS) costs 2-3× the old penalty-spring copy
  (0.024-0.053 ms) and is still 20-30× under the budget. It stands at every setting in both scenes, its paws
  sink 0.02 mm (2.6-2.8 mm with the penalty springs), and the root drop is 26.0 mm at every size.
- Push scene: avian still falls at every setting (at 32 × 3 the gap stays 0.16-0.20 mm, the cat tips);
  physcat's ABA stands at every setting and size.

The sections below are the original measurements and engines (the `own ABA` rows are the deleted
penalty-contact copy).

## What it runs

- **Cats** (`model.rs`). 18 bodies is physcat's `BODY`, copied number for number. The 24- and 31-body cats
  keep its 16 leg bodies and split its two trunk halves into an axial chain built from the `MASSES` rows:
  - 24 bodies: lumbar 2, thorax 1, neck 1, head 1, tail 3.
  - 31 bodies: lumbar 4, thorax 2, neck 2, head 1, tail 6.

  The axial hinges alternate pitch and yaw, one degree of freedom each [E]. avian 0.8's spherical joint has no
  motor, so a motorised 2-3 DOF spine isn't possible there. Each hinge's range is the region's per-joint range
  from `joint_rom` times the vertebral joints it spans. Hinge stiffness is physcat's stance co-activation
  (`stance_stiffness` 7.90 × isometric strength, damping 0.030 s × k). The axial hinges scale the lumbar
  strength by the mass each one carries [E].
- **Scene** (`main.rs`), 4 s at physcat's 240 Hz control rate, cost per 60 Hz frame (four steps):
  1. The cat drops 2 cm onto four paw spheres (friction 1.0).
  2. Every hinge holds its standing angle by motor alone. There's no balance controller.
  3. From 1.5 s, a travelling wave of 0.075 rad at 1.5 Hz runs along the axial hinges [E].
  4. In the push scene only, every body also gains 0.15 m/s sideways at 1 s [E].
- **Measures:**
  - The largest hinge pivot gap and axis error from the body poses.
  - The deepest paw sink.
  - The root's drop by 1 s (the 20 mm drop plus the stance sag).
  - Whether it stood (finite, trunk up, root within 30% of its start height).
  - "Stable" = stood and gap under physcat's G1 limit of 1 mm (design §8, `MAX_JOINT_GAP_M`).
- **Engines:**
  - `avian`: catsim's patched avian3d as physcat uses it (now physcat's own `AvianCat`). One body per segment, XPBD revolute joints with
    spring-damper motors mapped by physcat's `motor_setting`, and `position_iterations` passes per substep
    (the "more solver iterations" knob).
  - `rapier multibody`: rapier3d 0.36 multibody joints, reduced coordinates with force-based motors. It forms
    and LU-factors the dense joint-space mass matrix each step. It doesn't use Featherstone's O(n) ABA.
  - `own ABA`: about 300 lines of Featherstone's articulated-body algorithm (floating base), implicit joint
    springs and penalty paw contacts on a flat plane [E stiffness 2·10⁴ N/m].

## Results, quiet scene (stand + axial wave)

The cheapest setting of each engine that stays stable. Full tables: `results-quiet.md` and `results-push.md`
in the shots.

| bodies | engine | setting | ms/frame (median) | max joint gap (mm) | max paw sink (mm) | root drop at 1 s (mm) | stable? |
|---|---|---|---|---|---|---|---|
| 18 | avian | 32 substeps × 3 passes | 3.73 | 0.042 | 1.84 | 28.8 | yes |
| 18 | avian | 16 × 3 / 16 × 6 | 2.73 / 3.66 | 1.27 / 1.20 | 9.4 | 32.0 | no (folds) |
| 18 | rapier multibody | 2 iterations | 0.62 | 0 | 2.88 | 26.7 | yes |
| 18 | own ABA | 2 substeps | 0.024 | 0 | 2.82 | 26.4 | yes |
| 24 | avian | 32 × 3 | 3.50 | 0.037 | 1.84 | 28.9 | yes |
| 24 | avian | 16 × 3 / 16 × 6 | 2.51 / 3.33 | 0.76 / 0.69 | 9.3 | 31.9 | no (folds) |
| 24 | rapier multibody | 4 iterations | 2.08 | 0 | 1.98 | 26.9 | yes (2 iterations: falls) |
| 24 | own ABA | 2 substeps | 0.029 | 0 | 2.60 | 26.5 | yes |
| 31 | avian | 32 × 3 | 4.03 | 0.037 | 1.84 | 29.1 | yes |
| 31 | avian | 16 × 3 / 16 × 6 | 2.69 / 3.80 | 3.9 / 3.7 | 9.5 | 64.5 | no (folds) |
| 31 | avian | 8 × 6 / 8 × 12 / 4 × 12 | 5.4 / 6.5 / 4.3 | 8.7 / 8.7 / 16.6 | 14-17 | 248-548 | no (collapses) |
| 31 | rapier multibody | 4 iterations | 4.17 | 0 | 2.52 | 26.8 | yes (2 iterations: falls) |
| 31 | own ABA | 2 / 16 substeps | 0.053 / 0.41 | 0 | 2.60 | 26.5 | yes |

avian with nothing but the ground costs 0.9-2.9 ms/frame at 4-32 substeps on this machine: two measurements,
1.12 and 2.85 ms/frame at 32 substeps, in the push and quiet runs.

**Push scene** (0.15 m/s sideways):
- avian falls at every setting and every size, including 32 substeps.
- rapier stands at 4 iterations at every size, and at 2 iterations at 31 bodies only.
- The own ABA stands at every setting and size.

## Findings

1. **avian's cost is mostly fixed, and it needs 32 substeps at every size.**
   - Below 32 substeps the cat folds: the root sinks 30-550 mm and the joints open 0.7-17 mm. More joint
     passes don't help: 16 × 6 opens as far as 16 × 3, and 8 × 12 as far as 8 × 6.
   - The gap follows the substep count, as physcat's design already notes for 8 vs 16. "Fewer substeps plus
     more solver iterations" is therefore not a way out with avian's XPBD joints.
   - At 32 substeps the 31-body cat costs about the same as the 18-body one: 3.5-4.0 ms/frame against 3.7.
     This matches the review's 2.6-3.1 ms, given today's load.
   - Most of that cost is per-step schedule overhead, not per-body solving: the empty world costs 1-2.9 ms.
2. **avian's motors hold less stiffly than asked.** At the same k and c, the avian cat settles 2.4 mm lower
   than rapier and the ABA, which agree with each other within 0.5 mm. Its fore ab/adduction hinges drift
   0.25-0.35 rad under the push, where rapier's and the ABA's stay within 0.06 rad, and it tips over. The cause
   is the `SpringDamper` mapping on a two-body effective mass inside a loaded chain. This is a measured
   symptom; I didn't root-cause it.
3. **rapier multibody keeps the joints exactly closed but scales badly.**
   - Cost grows with the cube of the coordinates (dense LU): at 4 iterations (the setting that stands at every
     size) it is 1.13, 2.08 and 4.17 ms/frame for 18, 24 and 31 bodies.
   - At 31 bodies the only setting in budget is 2 iterations (1.7-2.1 ms), and that falls in the quiet scene.
4. **A reduced-coordinate ABA fits easily.**
   - 31 bodies costs 0.05 ms/frame at 2 substeps and 0.4 ms at 16, with no joint gap, and it stands in both
     scenes. Its sag matches rapier's within 0.5 mm.
   - What it lacks: a real contact solver (this one uses penalty springs, and paw sink is 2.6 mm, mostly from
     the drop), collision against the course's boxes, and a stronger push or wave. At a 0.15 rad wave the
     31-body ABA cat fell where rapier stood, so the contact model matters.

## Recommendation for the 31-body cat

Don't take the 31-body cat to avian's maximal-coordinate XPBD solver. Holding the joints shut takes 32
substeps at every size, which is about 4 ms/frame, twice the 2 ms budget. Its motors also deliver less than
physcat's physical stiffness.

Move the cat's own dynamics to **reduced coordinates with an O(n) articulated-body solver**:
- Joint gaps are zero by construction, and the cost has headroom of 5-40× under the budget at 31 bodies.
- Keep avian for the world and for collision queries: the paw and trunk contacts against the course.
- Pair the ABA with a proper contact solve (e.g. a per-paw impulse solve through the articulated inverse
  inertia) in place of the bench's penalty springs.

rapier's multibody is the off-the-shelf reduced-coordinate option. It works and stays closed, but at 31 bodies
it only meets the budget at a setting that doesn't stand reliably. It would also bring a second physics
engine. Use it as a reference to check an own ABA against, not as the runtime.

A follow-up worth its own brief: an ABA + contact prototype for the 18-body physcat, checked against physcat's
G1 gate and the rapier reference, before any migration. This task doesn't migrate.
