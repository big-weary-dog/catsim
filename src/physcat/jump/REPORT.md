# Physcat jump: take-off on the ABA engine at the cat's muscle caps

Status: **draft. The gates do not pass on the current caps.** The controller and measurements are done. The
gates will be re-run when the Hill-backed drive cap (aba-solver) lands. Estimates are tagged [E]. No gate was
widened and no cap was scaled.

## What is here

- `mod.rs`: the cat's link map. The controller runs Settle → Crouch → Launch → Flight → Land. It crouches to
  the reference's angles (hip 90°, knee 45°, ankle 80°), then extends hip → knee → ankle at full drive
  toward the take-off angles (hip at its 164° range limit, knee 160°, ankle 150°). During the launch the fore
  limbs lift and the spine extends. In flight it tucks and reaches, then it lands. A `Plan` has 16 timing and
  angle values for CMA-ES to search; the hind crouch and take-off angles are fixed at the reference's.
- `measure.rs` reads, at every substep:
  - the launch: take-off speed, angle and duration, mean and peak hind ground force, mean power and the
    centre-of-mass rise;
  - the crouch and take-off angles, extensor onsets and peaks (extension order) and torque over the cap;
  - the landing: soles on top, centre of mass over the ledge, upright and slide.
- `tests.rs` has the searches (max effort, onto a ledge) and the measurements `caps_against_hill` and
  `hill_work_budget`. It also has `clip_one`, which writes the GIFs.

## Shortfall: best run found against the reference

Release build, 240 Hz, about 40 ms per run. CMA-ES ran 150–200 generations with 2 seeds; the best of the
two is shown.

| Gate (reference) | Engine caps (×1) |
|---|---|
| Take-off speed 3.43 m/s (2.86–4.11) | 0.66 m/s (vertical 0.54) |
| Centre-of-mass rise 0.61 m | 0.002 m |
| Launch duration 0.15 s | 0.113 s |
| Mean power 50 W/kg | 0.8 W/kg |
| Order hip → knee → ankle | holds |
| 0.3 m ledge | not reached: front paws 0.06 m short of the top |
| 0.6 m and 0.9 m ledges | not reached |

**Counterfactual (measurement only; scaling the caps is not allowed).** The push drives were replaced with an
explicit torque of s × cap.

| s | 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|
| Take-off speed, m/s | 1.6 | 4.6–5.5 | 5.4–6.4 | 6.1–6.4 |

From s = 2.5 up the torques are bang-bang and the cat tumbles: no ledge landing was found at s = 3 or 4. So
this is not a substitute for real muscle data.

## Why: the hind extensors are too weak, in both the caps and the Hill model

**Torque per leg, N·m (cap / Hill #79).** Every hind unit that opens the joint is fully active.

| Pose | Rate | Hip | Knee | Ankle |
|---|---|---|---|---|
| Crouch (90°, 45°, 80°) | isometric | 4.31 / 3.62 | 0.95 / 2.15 | 1.59 / 2.26 |
| Crouch | 10 rad/s | 1.08 / 1.41 | 0.22 / 0.78 | 0.19 / 1.08 |
| Take-off (164°, 160°, 150°) | isometric | 1.85 / 0.60 | 2.01 / 1.01 | 1.71 / 1.13 |

The cap peaks at the rest angle, and its Hill-G = 4 force–velocity curve is harsh. Hill is 1.3–5.7× stronger
at launch speeds. On the current caps, crouched, the knee gives under 1 N·m.

**Work budget on Hill (`hill_work_budget`).** Both legs' MTU work, tendon recoil included, along the
reference's extension (crouch to 175°/160°/150°). The need is ½mv² + mg × push rise [E], with m = 4.0 kg;
over 0.15 s that is 33.6 J.

| Start | Work, J (hip / knee / ankle) | Share of need |
|---|---|---|
| Ceiling: isometric force all the way (no force–velocity loss) | 13.7 (3.4 / 6.9 / 3.3) | 41% |
| Equilibrium (no tendon storage) | 5.6 (2.1 / 0.8 / 2.7) | 17% |
| Held crouch for 0.3 s (tendons pre-stretched, 1.3 J stored) | 5.8 | 17% |
| Countermovement from standing in 0.2 s (2.2 J stored) | 6.5 (2.2 / 1.6 / 2.8) | 19% |

The joint split counts each biarticular unit at both joints, so transfer through the rectus femoris, the
hamstrings, the gastrocnemius and the plantaris is included. A longer push (0.4 s) reaches only 20%.

Even with no force–velocity loss, the hind units' F0 × moment arm × excursion gives 41% of the need. The gap
is in the muscle data (F0 and arms), not in the controller and not only in the cap's shape.

## Muscle data

The thigh units' F0 in #79 (rectus femoris, hamstrings, vasti, iliopsoas) were set [E] to match the old
strength table, so Hill's hip and knee inherit that guess. The comparison with published cat PCSA and F0 is
pending (see the PR).

## Next

1. When the Hill-backed cap lands, merge it and rerun the searches.
2. Turn the gates into a test with the best plans stored as literals.
3. Update this report.
