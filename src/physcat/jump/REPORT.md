# Physcat jump: take-off on the ABA engine at the cat's muscle caps

Status: **a draft report, not a gate.** The gates do not pass on per-hinge caps. The jump waits on caps evaluated at
the leg's actual angles and rates (stage 2) and on muscle-level actuation (stage 3). Estimates are tagged [E]. No gate was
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

## Why: the hind extensors are too weak, on the caps and on #79's Hill table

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

## Muscle data (#88) and the whole budget

#88 cites the thigh units from Karabulut 2020 Table 2. It adds the lateral gastrocnemius, the flexors hallucis
and digitorum longus, the adductor magnus and both semimembranosus heads, and makes the Hill equilibrium
continuous through Vmax.

**Muscle mass.** The modelled hind units come to 196 g per leg. That is derived as F0 / 22.5 N/cm² × fibre
length × 1.056 g/cm³. Sacks & Roy give 232 g for all of a hind limb's muscle, as quoted by Rahmati 2025. So
about 85% of the hind limb's muscle is now modelled.

**Mass check.** Harris & Steudel's own data were read from the CatJumping set in Pruim's ISIwithR package;
the units are inferred. Their 18 cats average 4.20 kg (SD 1.35, range 2.66–7.93), with 11–48% fat, and take
off at 3.43 m/s. The reference's 4.0 kg stands. At 4.2 kg the need would be 35.3 J.

| Both legs, reference extension | 0.15 s | No force–velocity loss (ceiling) |
|---|---|---|
| Hind, equilibrium | 8.6 J (26%) | 17.3 J (51%) |
| Hind, countermovement | 9.7 J (29%) | – |
| Fore push [E range: elbow 70→160°, shoulder 90→125°] | 4.8 J | 7.3 J |
| **Hind + fore** | **14.5 J (43%)** | **24.6 J (73%)** |

The ceiling comes to 44 J/kg of modelled hind muscle. The frog-jump literature gives 36–60 J/kg, but that was
read from search snippets only. Even all 464 g of hind muscle at 60 J/kg would give 28 J, under the 33.6 J
needed. The reference's fore limbs push nothing measurable (`jump.forelimbs`), so even the fore row is
generous.

**Epaxial term [E, circular, not evidence].** No cat epaxial mass, PCSA, fascicle length or lumbar moment arm
could be read. Cuff 2016 Table S1 is behind PMC's browser check. So the spine is only the residual:
- At the ceilings, 33.6 − 24.6 = 9.0 J. At 36–60 J/kg that is 150–250 g of epaxial muscle (3.7–6.2% of body
  mass).
- At 0.15 s, 33.6 − 14.5 = 19.1 J. That is 320–530 g (8–13%).

These numbers only say what the spine would have to supply. Whether a cat's epaxials can supply it is open
until a cited mass is read.

## Hill caps (#86) and the independent review

On #79's Hill caps the best take-off is 0.71–0.73 m/s, with no torque over the cap. No ledge is reached, and
the ankle ends at 73–78° instead of 150°: it collapses under the push.

An independent review found the following (`critic-actuation-2026-12-17.md` in the fleet sources):
- A per-hinge cap scores each joint with the others at rest and at zero rate. So a biarticular muscle counts
  as fully active at one hinge and minimal at the next. And the gastrocnemius and plantaris are scored as
  shortening at the full ankle rate, when in a jump knee extension keeps them near isometric.
- The caps have no tendon or activation state, so there is no catapult.
- This controller uses about 6% of even the 13.7 J ceiling. Its PD pushes are bang-bang, and the trunk's pitch
  and the ground force's direction are not controlled.

## Next

1. Data: cited thigh units, the lateral gastrocnemius, the flexors hallucis and digitorum longus and an
   epaxial unit (a separate PR), then rerun the budget.
2. aba-solver: evaluate each hinge's cap at the leg's actual angles and rates.
3. Muscle-level actuation: stateful muscle–tendon units drive the ABA, with activations solved for. The jump
   controller is redone on it, with pitch and ground-force direction controlled.
