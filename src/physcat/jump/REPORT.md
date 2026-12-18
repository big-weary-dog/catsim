# Physcat jump: take-off on the ABA engine at the cat's muscle caps

Status: **a draft report, not a gate.** The gates do not pass on per-hinge caps. The jump waits on caps evaluated at
the leg's actual angles and rates (stage 2) and on muscle-level actuation (stage 3). Estimates are tagged [E]. No gate was
widened and no cap was scaled.

## What is here

- `mod.rs`: the cat's link map. The controller runs Settle → Crouch → Launch → Flight → Land. It crouches
  (hip 90°, knee 95°, ankle 100° by default), then pushes with `launch.rs` (below). During the launch the
  fore limbs lift and the spine extends. In flight it tucks and reaches, then it lands. A `Plan` has 20
  timing, angle and aim values for CMA-ES to search, the hind crouch among them. The hind take-off angles
  stay at the reference's.
- `launch.rs`: the push. It aims the centre of mass at a ballistic target, reaching a set apex in the time left,
  with a 0.03 s ramp-in and at most 2.5 g. A 4 Hz PD holds the trunk's pitch, and a QP over the loaded paws
  picks ground forces within every hinge's cap. Each hinge's torque is its lever times those forces, plus
  gravity hold and a null-space posture term. This replaces the earlier bang-bang PD push.
- `measure.rs` reads, at every substep:
  - the launch: take-off speed, angle and duration, mean and peak hind ground force, mean power and the
    centre-of-mass rise;
  - the crouch and take-off angles, extensor onsets and peaks (extension order) and torque over the cap;
  - the landing: soles on top, centre of mass over the ledge, upright and slide.
- `tests.rs` has the searches (max effort, onto a ledge) and the measurements `caps_against_hill`,
  `hill_work_budget` and `hop_stroke`. It also has `clip_one`, which writes the GIFs. Every run on the Hill
  caps shares one process-wide cap model, because its tables fill lazily (48 s); a run then takes 0.2 s.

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

## The ledge launch on the Hill caps: an honest hop (before both joints' rates)

This section records the push when it read each hinge's cap at that hinge's rate alone. The next section
supersedes its take-off and its diagnosis.

The owner chose accurate physics over play, so there is no scripted impulse and no strength scaling. The
launch above is shipped as it is: a hop, not a ledge jump. These are measurements, not gates, and they go to
M6 (muscle-level actuation).

**Take-off.** The best plan was found by a sweep over crouch depth, push time and pitch, and by 100
generations of CMA-ES at 0.3 m. It takes off at **0.82 m/s** (vertical 0.82; 0.78 in `hop_stroke`'s run),
and the centre of mass rises 0.03 m. The reference needs 2.43 m/s for a 0.3 m rise and 2.97 m/s for 0.45 m.
Neither ledge is reached: in the 0.3 m and 0.5 m clips the cat hops in front of the face. The fore paws stay
down; only the hind paws leave the ground. The bang-bang push it replaces reached 0.71–0.73 m/s.

**The binding hinge is the ankle.** At 105°, opening at 5.7 rad/s, its Hill cap is 1.49 N·m (isometric peak
4.35 N·m at 100°). Through a 5.7 cm lever (paw to ankle, along the ground force), that is about 26 N per hind
paw. For the pair that is about 1.3 body weights (BW 39 N). The knee is not at its cap, and the hip sits
almost over the paw, so it adds little vertical force. A net 0.3 g over the 0.08–0.10 m stroke gives
√(2 · 0.3 g · 0.09) ≈ 0.7–0.9 m/s, which matches the measured take-off.

**The ankle cap against the cited sum.** Each ankle extensor's F0 · cos(pennation) · moment arm, summed
with every unit at F0 at once. The Achilles units' arms scale with sin(angle) from their value at 110°.

| | 80° | 100° | 110° | 130° | 150° |
|---|---|---|---|---|---|
| Sum, this table's F0 (MG 97.9, LG 105, PLA 46.2, SOL 24.4, FHL 110, FDL 21 N) | 4.45 | 4.45 | 4.26 | 3.53 | 2.41 |
| Sum, the cited F0 (MG 92, LG 105, PLAN 78.4 per MacFadden 2010, SOL 25.8 per Scott/Brown/Loeb 1996, FHL 110 N) | 4.84 | 4.84 | 4.63 | 3.82 | 2.58 |
| Hill cap, isometric | 2.84 | 4.35 | 4.00 | 2.64 | 1.28 |

At its peak the cap delivers 94–98% of the all-at-F0 sum. Away from the peak the shortfall is the units'
force–length curve. So the cap is not under-delivering, and the cited F0 values raise the ceiling by 9% at
most. Even an isometric ankle can't make 2.43 m/s over this stroke: that needs about 4.8 BW, or 5.4 N·m
per ankle.

**The stroke** (`hop_stroke`):

| | Centre of mass, crouch → take-off | Hip–paw | Hip | Knee | Ankle | Lumbar pitch |
|---|---|---|---|---|---|---|
| Hop | 0.180 → 0.277 m (0.097) | 0.200 → 0.269 m | 91 → 114° | 94 → 152° | 100 → 156° | 4 → −1° |
| Reference angles on this leg | | 0.135 → 0.266 m (0.131) | 90 → 175° | 45 → 160° | 80 → 150° | |
| Reference kinematics, 23 m/s² for 0.15 s from rest | 0.26 m | | | | | |

The hop extends the knee and ankle and barely the hip, and the back does not extend at all. The reference's
0.26 m stroke needs about twice the leg's 0.13 m, so the rest must come from hip extension raising the
trunk and from lumbar extension [E]. A deeper crouch at the reference's knee angle puts the knee where its
cap is least (0.5 N·m at 40°). And even the full 0.26 m at the ankle-bound 1.3 BW gives only about 1.2 m/s.

**What this hands to M6.** The ankle's force–velocity loss sets the limit. A per-hinge cap charges the
gastrocnemius and plantaris the full ankle rate, but in a jump knee extension keeps them nearer isometric.
A tendon catapult would also lift the limit. Both need caps at the leg's actual angles and rates (stage 2)
or muscle–tendon state (stage 3). Clips (`hop_0`, `hop_0.3`, `hop_0.5`) are in the shots folder.

## Both joints' rates: the hop becomes a jump

The push and its measurements now read each cap as the solver does: with every hinge's rate, so a two-joint
unit such as the gastrocnemius shortens at its actual speed, not at the full ankle rate (`CapModel::caps_moving`).
The torque over a cap is now read at the substep's end rate, where the solver bounds it. The start-rate read
showed a 3.9 N·m excess at the ankle that the solver never applied.

**Max effort** (`capability`: CMA-ES, 100 generations, flat ground):

| Seed | Take-off | Vertical | Rise | Energy gained, crouch to take-off |
|---|---|---|---|---|
| 7 | 2.01 m/s | 1.93 m/s | 0.187 m | 14.0 J, 81% of the 17.3 J isometric ceiling |
| 11 | 1.98 m/s | 1.86 m/s | 0.174 m | 13.4 J, 78% |
| 23 | 2.08 m/s | 1.92 m/s | 0.186 m | 14.4 J, 83% |

The ceiling is the hind units' work along the reference's extension with no force–velocity loss
(`hill_work_budget`'s `iso` start). So the one-joint rate was what held the push to a 0.82 m/s hop; the units
now bind. The reference's 3.43 m/s is still out of reach (§11 of the design: the model's units and the
reference's own need).

**Sensitivity of the [E] inputs** (vertical take-off speed; one input changed from seed 7's baseline, 1.93
m/s): hip extensor arms 0.020 m 1.88, 0.025 m 1.88; Achilles arms constant instead of sin θ 1.86; thigh
tendon slack −20% 1.84, +20% 1.81; lumbar cap ×2 1.84. All are within 3% of the three seeds' band
(1.86–1.93): none moves the reach past search noise.

**Onto a 0.25 m ledge** (`Plan::ledge_25`, `onto_ledge_25`): the face 0.10 m ahead of the standing fore
paws. It takes off at 1.77 m/s at 46° (vertical 1.26), the centre of mass rises 0.08 m, and the cat lands
with all four paws on the top and stays, its centre of mass 0.16 m over it. No drive passes its cap. It
ends in a hunched stance near the edge (trunk about 37° nose-up, hind paws 4 cm past it). The plan is one
search's best from one seed; two other seeds stalled short of the top (chest on the edge, fore paws down
the face). Clip: `ledge25-qp-s23.gif` in the shots folder.

**Standing up on the ledge: the sit-back.** The 0.25 m plan stands hunched, its paws bunched near the edge
(fore–hind spread under 80% of standing's, `Landing::hunched`). With no paw step on this engine, an
unbunched stance means landing the fore paws a stance-length in (about 0.3 m, not the design's 0.06 m, which
assumed a step after). What was tried, each with three seeds of 150 CMA-ES generations, runs 4 s past launch:

- **The get-up stands it** (`getup::Getup`, engaged once the landing settles). The cat lands sitting back on
  its tucked hind legs, trunk about 40° nose-up, with two paws bearing. The get-up reads that as down,
  gathers, fails its gather and rolls the cat across the ledge.
- **The landing controller's recovery stands it** (`landing::Landing`). It tips the sitting cat onto its back.
- **The stance hold stands it, and the search must land the paws spread.** The fore paws land 0.42–0.48 m in,
  but every seed's cat then goes over on its side (trunk up axis about horizontal) and slides about 0.6 m.

So the blocker is the landing's pitch: a cat that comes down with its fore paws far in and its hind paws at
the lip sits back, and nothing brings its trunk level. That row belongs to the landing's pitch control (the
`landing-pitch` work), and this scene was handed to it. The stand stays the jump's stance hold after the tuck.

## Next

1. Data: cited thigh units, the lateral gastrocnemius, the flexors hallucis and digitorum longus and an
   epaxial unit (a separate PR), then rerun the budget.
2. aba-solver: evaluate each hinge's cap at the leg's actual angles and rates (done: `caps_moving`).
3. Muscle-level actuation: stateful muscle–tendon units drive the ABA, with activations solved for. The push
   above, which controls pitch and the ground force's direction, drives it as it is.
