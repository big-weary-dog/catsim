# A reduced-coordinate engine for physcat: prototype and measurements

The prototype in this folder is a floating-base articulated-body solver for physcat's cat: Featherstone's
O(n) articulated-body algorithm (R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer 2008, Table
7.1 and §9.2), one coordinate per hinge, with a velocity-level constraint solve (projected Gauss–Seidel on
the Delassus matrix, §11.5's time-stepping form). Paw contacts and hinge limits are constraints on it.
It reads `body.rs`'s masses, inertias, axes and limits, and it runs physcat's own standing controller
unchanged through a small `Plant` adapter. The whole module is test-only, so the game binary does not
change. Nothing is migrated.

Every number below comes from an ignored test in `compare.rs`, unless it is tagged [E] (an estimate) or
taken from the scale bench. Rerun them with:

    PHYSCAT_ABA_OUT=$PWD/out HEAVY_NOBROWSER=1 heavy cargo test --release physcat::aba -- --ignored --nocapture --test-threads 1

avian always runs as physcat runs it: 240 Hz, 32 substeps and 3 joint passes, through `physcat::run`, or
through a copy of its spawn and loop that matches it to 0.01 mm (pelvis at 4 s: 240.35 mm on both). The ABA
runs at 240 Hz with 2 substeps and 30 PGS sweeps.

## Side by side

| measure | avian (as physcat runs it) | ABA prototype |
|---|---|---|
| p-stand: standing pelvis, settled by, slip | 240.3 mm, 0.13 s, 2.29 mm | 252.7 mm, 0.05 s, 0.58 mm |
| largest joint gap, p-stand | 0.033 mm | 0 (by construction) |
| 0.15 m/s push (G1 platform translation, both directions) | stands; pelvis excursion 0.6 / 0.5 mm | stands; 0.2 / 0.4 mm |
| 0.5 m/s push (p-push-strong) | falls at 10.48 s | falls at 10.57 s |
| deepest paw in the ground or a box | 1.23 mm | 0.0 µm |
| box ledge, fore paws 6 mm short of the edge | stands, paws end 9.2 mm short | stands, paws end 8.7 mm short |
| box ledge, fore paws 3 mm past the edge | stands, paws end 0.4 mm short | stands, paws end 0.3 mm past |
| torque carried over asked, quiet standing (by hinge group) | 0.17 (shoulder) to 0.98 (lumbar); legs 0.41–0.62 | 0.91–1.09 (one near-zero group reads 2.15) |
| shoulder pair alone: stiffness delivered over asked | 0.90–1.00 | 0.89–1.00 |
| shoulder pair alone: damping delivered over asked | 0.93–1.00 at the gate's setting; 2.07 at c/k = 3 ms in the harness's setting | 0.86–1.07 |
| free tumble, energy after 10 s | 0.853 (−14.7 %) | 1.174 (+17.4 %); 1.039 at 8 substeps |
| cost, 18 bodies (ms per 60 Hz frame) | 2.69 bench; about 3.0 in the scenes | 0.088 solver; 0.23 whole step in the scenes |
| cost, 31 bodies (ms per 60 Hz frame) | 4.22 bench | 0.125 solver |

Clips of both engines on every scene are in the shots (`p-stand`, `p-push-0.15`, `p-push-strong`,
`p-stand-drop`, `p-ledge--6mm`, `p-ledge-+3mm`, each with `-avian` and `-aba`, as GIFs and clip sheets).

## What the measurements say

**Cost.** The ABA is 13–34 times cheaper as measured. The cost test times its solver alone. The avian figures come from
the scale bench and include about 1 ms per frame that an empty avian world costs, so the like-for-like gap
is closer to 10–25 times [E]. The ABA stands at every setting tried, from 1 to 4 substeps.

**Joints and contact.** Joints cannot open in reduced coordinates. Contacts are hard constraints, so the
paws neither sink nor slide: 0.58 mm of slip against 2.29 mm. On the ledge both engines hold the cat with
a paw 3 mm over the edge and agree on where the paws end up to within 0.7 mm.

**Motors.** This is the real difference, and it is not the one PR #67 reported.
- On the isolated shoulder pair, avian delivers the asked stiffness and damping at the gate's setting.
  `motor_stiffness_is_physical` passes, and the "2.4×" damping was not reproduced.
- In the harness's own setting, avian delivers twice the asked damping in one overdamped case (c/k = 3 ms).
  The other cases are within 7 %.
- In the standing cat, avian's hinges carry far less torque than the controller asks: the shoulders carry
  17 % and the leg hinges 41–62 %. No hinge sits at a limit, and the paw forces sum to body weight on both
  engines. The shortfall is probably absorbed by avian's joint constraint solve, not lost in the motors'
  own law [E]: an inference, not a measurement. The ABA carries
  91–109 %.
- This is why the ABA cat stands 12.4 mm taller with the same gains. physcat's gains were tuned on a plant
  that delivers about half of what it is asked. The gate's pair test cannot see this.

**Pushes.** PR #67's bench found that avian falls under a 0.15 m/s push. In physcat's own harness it does
not: both engines stand at 0.15 m/s, and both fall at 0.5 m/s within 0.1 s of each other. The push outcome
does not decide the engine.

**Energy.** With nothing driving it, the ABA gains energy: +17 % over 10 s of free tumble at 2 substeps
and +3.9 % at 8. The gain comes from the explicit velocity-product (gyroscopic) terms under semi-implicit
Euler. avian loses 15 %. The standing cat never shows it, because the hinge dampers dominate. It matters for
long flight phases (jumps, falls, righting). A variational or implicit-midpoint integrator, or 4 substeps,
should remove it [E]. That was not tried here.

## Recommendation

Move physcat's cat to the reduced-coordinate solver and keep avian for the world. The case rests on two
measured facts: the controller's torques arrive at the joints (about 1.0 against avian's 0.2–0.6), and a
frame costs about 0.1–0.25 ms against avian's 2.7–4.2 ms. The 31-body cat fits easily. It does not rest on
pushes, where the two engines tie.

Do it in stages, each one checked against the gate:

1. **A plant seam in physcat.** Put a `Plant` trait in front of `physcat::run`, `gate.rs`, the bench and
   the game's physcat body, so either engine can run any scene. This prototype had to copy the harness's
   private spawn, bones, trunk span, limit compliance and the gate's fit to get there. About 1 PR [E].
2. **Productionise the solver.** Move it out of `cfg(test)` and add the energy fix. Collide every body
   segment with the world, not only the paw spheres and trunk capsules. Narrowphase against the world's
   real shapes (rotated boxes, platforms) should go through avian's spatial queries, since the prototype
   only knows axis-aligned boxes. About 2 PRs [E].
3. **Retune on the new plant.** The gains, the stand height and the gait scheduler were all tuned against
   avian's under-delivery, so expect to re-fit G0g and G1, and the gait work that sits on them. This is the
   biggest and least predictable stage: 1–3 PRs [E].
4. **The game.** Step the ABA in `FixedUpdate`, write the cat's transforms from it, and couple it to avian
   dynamic bodies, one-way at first. About 1 PR [E].

That makes 5–7 PRs in total [E]. Until stage 3 lands, avian stays the engine of record.

## Limits of this prototype

- Contact is spheres and capsules against axis-aligned boxes only, with μ = 1 and no restitution, as physcat
  uses them. The head, the limbs and the tail do not collide.
- There is no self-collision, and no coupling to other dynamic bodies.
- The overdamped-damping fit uses the slow pole of the release, c = k/λ + I·λ. That fit is valid only for
  ζ ≫ 1. Rows with ζ < 1 use the gate's two-pole fit at the substep rate.
- All costs are from a shared, loaded desktop, ±30 % as in PR #67.
