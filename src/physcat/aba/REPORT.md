# A reduced-coordinate engine for physcat: measurements and plan

This folder holds a floating-base articulated-body solver for physcat's cat: Featherstone's O(n)
articulated-body algorithm (R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer 2008, Table 7.1 and
§9.2), one coordinate per hinge, with a velocity-level constraint solve (projected Gauss–Seidel on the
Delassus matrix, §11.5's time-stepping form). It began as PR #71's test-only prototype. Stage 2 (this
version) makes the solver, the cat model and the world production code, though nothing outside tests steps
them yet:

- **Every segment collides.** Each body carries avian colliders: capsules sized from the reference's skin
  girths, and paw spheres with physcat's friction. The world is any avian collider at any pose (rotated
  boxes, moving platforms), met through avian's own narrowphase.
- **The 31-body cat.** It is built from `anatomy31`, and its three-axis spine, neck and tail joints are
  chains of massless hinge links (59 links in all). The 18-body `BODY` cat still runs.
- **Flight.** The velocity-product terms are taken at the substep's mean velocity (implicit midpoint, two
  fixed-point passes). The root moves along its twist's screw (the SE(3) exponential map). With nothing
  but gravity acting, the step's change in momentum about the centre of mass is removed, so angular
  momentum is conserved to round-off.
- **Drives.** Spring and damper both act implicitly (backward Euler on the drive, as an armature).
- **Paw pads.** An optional compliant pad: Hunt–Crossley, solved implicitly inside the sweep.
- **Rigid contact.** Contacts are searched for as far as each shape can move in a substep. Each response is
  solved only along the paths it touches. The sweeps stop on the constraint error.

Stage 3 solves the 31-body cat's limits together, so its light chains converge (below).

Both engines sit behind physcat's plant seam (`physcat::plant`): `physcat::run`, the gate, the optimiser,
the game's physcat body and the scale bench step a `Plant`, avian's (`AvianCat`) or the ABA's (`AbaCat`),
picked by `--physcat-engine avian|aba` or `PHYSCAT_ENGINE`. Since the retune (stage 2, below) the ABA is the
default and the engine of record, with the Hill caps.

Every number below comes from an ignored test in `compare.rs`, unless it is tagged [E] (an estimate) or
taken from the scale bench. Rerun them with:

    PHYSCAT_ABA_OUT=$PWD/out HEAVY_NOBROWSER=1 heavy cargo test --release physcat::aba -- --ignored --nocapture --test-threads 1

avian always runs as physcat runs it: 240 Hz, 32 substeps and 3 joint passes, through `physcat::run_on`
(the zero-gravity energy run uses `AvianCat` with gravity, colliders and limits off). The ABA
runs at 240 Hz with 2 substeps and up to 30 PGS sweeps, with rigid paws unless a row says "pad".

## Side by side (18-body cat, physcat's controller)

| measure | avian (as physcat runs it) | ABA |
|---|---|---|
| p-stand: standing pelvis, settled by, slip | 240.3 mm, 0.13 s, 2.29 mm | 243.3 mm, 0.09 s, 1.14 mm |
| largest joint gap, p-stand | 0.033 mm | 0 (by construction) |
| 0.15 m/s push (G1 platform translation, both directions) | stands; pelvis excursion 0.6 / 0.5 mm | stands; 0.1 / 0.2 mm |
| 0.5 m/s push (p-push-strong) | falls at 10.48 s | falls at 10.55 s |
| deepest paw in the ground or a box, standing | 1.23 mm | 0.02 mm |
| box ledge, fore paws 6 mm short of the edge | stands, paws end 9.2 mm short | stands, paws end 9.2 mm short |
| box ledge, fore paws 3 mm past the edge | stands, paws end 0.4 mm short | stands, paws end 0.2 mm short |
| torque carried over asked, quiet standing (by hinge group) | shoulder 0.17, legs 0.41–0.55, lumbar 0.98 | 1.00–1.01 |
| shoulder pair alone: stiffness delivered over asked | 0.90–1.00 | 0.96–1.00 |
| shoulder pair alone: damping delivered over asked | 0.93–1.00 at the gate's setting; 2.07 at c/k = 3 ms in the harness's setting | 1.25–1.50 at ζ 0.1–0.3; 0.75 at ζ 1.7; 1.02–1.08 at ζ ≥ 5.5 |
| free tumble, energy after 10 s | 0.853 (−14.7 %) | 0.993 (−0.7 %), worst 0.84 %; prototype 1.127 |
| free tumble, angular momentum about the centre of mass | (not measured) | conserved to 1e-12 |
| cost (ms per 60 Hz frame) | 3.0–3.6 in the scenes; 2.69 bench | 0.33–0.40 whole step in the scenes; 0.20 solver standing |
| cost, 31 bodies (ms per 60 Hz frame) | 4.22 bench | 0.34 solver standing |

Clips of both engines on every scene are in the shots (`p-stand`, `p-push-0.15`, `p-push-strong`,
`p-stand-drop`, `p-ledge--6mm`, `p-ledge-+3mm`, each with `-avian` and `-aba`, as GIFs and clip sheets).
Since stage 2 the ABA's head, limbs and tail collide too. The prototype collided only paw spheres and
trunk capsules.

## What the measurements say

**Torque delivered (corrected).** PR #71 put avian's under-delivery at "0.2–0.6" and guessed at the cause.
The measured range is shoulder 0.17, legs 0.41–0.55, lumbar 0.98. PR #74 (physcat-avian-motor-check) has
since found the cause. avian's spring-damper divides each substep's correction by an implicit-Euler
divisor D that assumes a lone pair of free bodies, and a held, loaded segment turns far less than that. 1/D
predicts the delivered share (lumbar 0.98, shoulder 0.17, hip 0.53, knee 0.52). The motor's own multiplier
equals what statics says each hinge carries, so nothing is lost in the joint passes, contrary to #71's
guess. #74 adds an opt-in carried motor that delivers 1.00 but rings (0.1–0.4 rad/s) at physcat's current
gains. So delivered torque is no longer a reason to leave avian: either engine needs a gain refit. The ABA
carries 1.00–1.01 at its current gains.

**Motor fit.** With the spring implicit too (stage 2), the ABA's drive is backward Euler. That adds damping
of about h·k: at the gate's light damping (ζ 0.1–0.3) the pair shows 1.25–1.50 of the asked damping. At
ζ ≥ 5.5 it is within 8 %, and at ζ 1.7 it shows 0.75, which is where the slow-pole fit is weakest. The
prototype's explicit spring fitted 0.86–1.07 everywhere but has a stability limit. Implicit was the critic's
call: a stiff hinge cannot blow the step up.

**Joints and contact.** Joints cannot open in reduced coordinates. Rigid contacts are hard constraints, so
the paws neither sink (20 µm, the solver's slop) nor slide (1.14 mm of slip against 2.29 mm). On the ledge
both engines hold the cat with a paw 3 mm over the edge and agree on where the paws end up to within
0.2 mm. On a box turned 35° and tilted 6°, the ground force lies along the slope's normal (a unit test).

**Flight.** In a free tumble at 18 bodies, 2 substeps:

| integrator | worst energy error over 10 s | worst momentum error |
|---|---|---|
| prototype (semi-implicit Euler) | 12.9 % | 6.6e-2 |
| midpoint velocity | 0.47 % | 6.5e-3 |
| midpoint velocity with momentum kept (projected after each flight substep, until #94) | 0.84 % | 1.3e-12 |
| midpoint velocity, the base carrying the momentum (the default) | 0.43 % | 1.9e-14 |
| avian | −14.7 % | (not measured) |

Momentum, not energy, is what aerial righting needs. The 31-body cat in the same tumble loses 35 % of its
energy, because its 59 hinges meet their limits and limit rows are inelastic. Its momentum is still
conserved to 1e-13. With limits off it locks up at 90° of yaw on its three-hinge joints and blows up, so
the 31-body tumble runs with limits on.

**Landing and the pad.** The cat is held by the stance law (no controller, no reflexes) and dropped 30–90 cm.
The table shows peak vertical paw force per limb in % of body weight, 31 bodies, against Wang 2019's live
cats (`landing.peak_vgrf_pct_bw_per_limb`):

| drop | paws | peak at 2.08 / 0.52 / 0.13 ms steps (fore) | peak of 10 ms means, same steps (fore) | Wang 2019 fore / hind |
|---|---|---|---|---|
| 30 cm | rigid | 912 / 2007 / 5100 | 516 / 538 / 547 | 76 / 61 |
| 30 cm | pad | 783 / 1214 / 1598 | 513 / 543 / 546 | 76 / 61 |
| 90 cm | rigid | 1148 / 3523 / 6637 | 808 / 881 / 878 | 138 / 119 |
| 90 cm | pad | 1179 / 2065 / 2808 | 804 / 878 / 879 | 138 / 119 |

A rigid paw stops within one step, so its raw peak grows with no bound as the step shrinks (×5.6 from
2.08 to 0.13 ms). The pad bounds it: it grows about 15 % per halving and is still climbing at 0.13 ms.
That is because the paw's mass on the pad's stiffness rings at about 2 ms, which 240 Hz × 2 does not
resolve [E]. What a force plate sees (the 10 ms means) is step-independent within 7 % for both. It is
5–7 times Wang's, because a stance-held cat lands stiff-legged, while a live cat's joints yield under a
pre-landing reflex (`landing.joint_excursion_deg`: elbow 68°, wrist 50° at 1 m). The pad is not the limit
there. A landing controller is. The pad adds 0.6–1.6 mm of compression and costs nothing measurable, but it
stays off by default until landings are controlled.

The pad's constants are these. It is Hunt–Crossley (Hunt & Crossley 1975, *J. Appl. Mech.* 42:440) with
n = 1.5 [E]. K comes from the metacarpal pad's 7.96 MPa modulus at 50 N (Wu et al. 2019, *BioMed Res. Int.*
2019:2183712), over a pad 5.5 mm deep and a contact area of 2.5 cm² [E]. Damping α takes that paper's 29 %
loss per loading cycle as e = 0.84 at the impact speed of a 0.5 m drop [E].

**The solve at 31 bodies.** Standing, warm starts leave nothing to solve. The residual is 0 from 10
sweeps, with 37 rows. A limp cat (joints only damped) dropped 0.3 m across a box edge piles 240–280 rows
of contacts and limits onto its light head, tail and limb chains. There plain PGS converges slowly: the
limits on a three-hinge joint carry the light links beyond it, so an impulse at one stop moves every
other stop on the chain. Stage 3 adds two things:

- **Warm-started limits.** A limit's impulse carries over from the last substep, as a contact's does.
- **A block solve of the limits.** Every third sweep, the limit rows are solved together, holding the
  contacts fixed. The method is subspace minimisation with a primal-dual active-set update (4 passes at
  most): a dense Cholesky solve of the active limits, which leaves out a row whose pivot falls under 1e-6
  of its diagonal (a stop that depends on the ones before it). The result is kept only if it lowers the
  error.

A block over all rows, or over the pushing contacts too, diverges: near-dependent capsule points and the
friction cones make the dense matrix too ill-conditioned. Symmetric sweeps and over-relaxation made the
error worse.

The table below compares the variants on the same problems. One reference run is stepped, and each
variant solves a copy of every step's problem once. The residual is the worst velocity error left, in m/s.
The 30 sweeps are an upper bound, and a solve stops early on an error under 0.1 mm/s:

| bodies | solve | median residual | 90th percentile | worst residual | mean sweeps | ms/frame |
|---|---|---|---|---|---|---|
| 18 | PGS (stage 2) | 0.0016 | 0.010 | 0.36 | 19.9 | 0.70 |
| 18 | + warm limits | 0.0001 | 0.0009 | 0.33 | 11.8 | 0.57 |
| 18 | + limit block every 3 sweeps (the default) | 0.0001 | 0.0007 | 0.16 | 11.3 | 0.58 |
| 31 | PGS (stage 2) | 0.098 | 0.20 | 3.3 | 28.5 | 5.2 |
| 31 | + warm limits | 0.0073 | 0.15 | 2.9 | 28.5 | 5.3 |
| 31 | + limit block every 5 sweeps | 0.0003 | 0.0085 | 0.16 | 25.3 | 5.1 |
| 31 | + limit block every 3 sweeps (the default) | 0.0003 | 0.0067 | 0.14 | 24.4 | 5.1 |
| 31 | + limit block every sweep | 0.0002 | 0.0053 | 0.12 | 23.3 | 5.4 |

At 31 bodies the median error falls about 300-fold and the worst 23-fold, at the same cost. Each variant
on its own trajectory (`sweeps`) tells the same story. At 30 sweeps the 31-body median is 0.20 m/s with
plain PGS and 0.0003 m/s with the default. Plain PGS at 120 sweeps (9.6 ms) still leaves 0.009 m/s.

Standing, the ledge and physcat's scenes are unchanged to the last digit of their tables: pelvis
243.3 mm, slip 1.14 mm, the strong push falls at 10.56 s. The cost table is unchanged too: 0.27 ms per
frame for 31 bodies standing.

**A fallen cat's cost.** A cat pushed over cost 141, 317 and 110 ms a frame in the seconds after it fell.
None of that was the solve: the Hill caps' tables filled a node the first time it was read, at about
0.1 ms each, and a fallen cat reads hundreds of new ones a frame. Hill's equilibrium now finds its two
roots by false position (after bisection's first 8 halvings, which pick the root bisection did), 11.7×
faster, and the tables are filled from when the caps are made: the cells near each hinge's standing
angle and rate on all cores before the caps are handed out (95–200 ms), the rest on background threads,
nearest first (done 2.1 s after launch on 16 cores, 5.7 s pinned to 4; the physics frame stays under
2.2 ms while they run). The physics cat is ready 0.5–0.6 s after launch, against 1.9–2.1 s (3.6–3.7 s
on 4 cores) when the whole table was filled first. The caps match the bisection's to 1e-9 relative, except where the fixed point sits on a jump of
the fibre's balance (shortening fast, the tendon going slack). There bisection itself lands on either
side by round-off: 19 of 6006 sampled table nodes, by up to 1.8e-3 of their units' Σ |arm|·F0.

Warm, the solve itself was slow on a fallen cat, for two reasons:
- **A false stop test.** A muscle-capped motor's error at its bound used a fixed tolerance, which the
  force–velocity clamp misses by round-off, so a converged solve read 5–27 rad/s off and ran all 30
  sweeps. A motor's error is now the move its own update would make, as a rate.
- **Slow convergence.** On a light link near rest the cap moves steeply with the rate (its slope times
  the row's own rigidity is about −7), and PGS cut the error only ×0.78 a sweep. The block solve now
  takes the capped motors too: a motor whose update would pass a bound is held at it, the bound
  linearised in the motor's rate, and the block is solved by LU with partial pivoting when one is
  (Cholesky as before when only limits are in it).

On a fallen cat on its side or back with its limb drives pulling hard and kicking (`fallen_replay` in
`solver.rs`), per 60 Hz frame:

| bodies | before | after |
|---|---|---|
| 18 | 1.8 ms, 25 sweeps, residual median 1e-4, 90th percentile 1.5e-3, worst 6e-3 | 1.01–1.09 ms, 11–12 sweeps, 4e-5–5e-5, 9e-5, 1e-4–4e-4 |
| 31 | 3.5 ms, 25 sweeps | 2.53–2.77 ms, 13 sweeps, 6e-5, 9e-5–1e-4, 3.5e-3–4.5e-3 |
| standing (18, 31) | 0.21, 0.40 ms | 0.20, 0.38 ms |

A solve that ends on the block step puts each motor back in its box at the rate it reaches, as a sweep
does, so no capped drive passes its cap. In the scenes, the strong push's mean solver cost over the run
(cold tables included) falls from 23.1 to 0.66 ms per frame; standing and the small push are unchanged.
The 31-body fallen frame is still past 1 ms: what is left is PGS on the contacts and motors together.

PGS now works on the change in the generalized velocities rather than on a Delassus matrix built row by
row: each sweep reads a row's rate from its Jacobian and moves the velocities by its impulse times its
response, so a solve with r rows on n degrees of freedom costs r·n a sweep, not the r² matrix build. The
responses are computed four rows at a time, the same to the bit. A motor's cap is read at many rates in
one solve, so what its rate does not change (the moment arms at its angle) is read once. Same tapes, per
frame:

| bodies | side | back | standing |
|---|---|---|---|
| 18 | 0.94 ms | 0.98 ms | 0.20 ms |
| 31 | 2.14–2.21 ms (was 2.60) | 2.28–2.34 ms (was 2.74) | 0.37 ms |

Median and 90th-percentile residuals and penetration (0.10–0.20 mm) are unchanged; the worst step's
residual moves with the order of round-off (31 side: 1.0e-2, against 4.5e-3). What is left on the
31-body frame: the sweeps 0.75 ms (the motor clamps about half of it, a third of them taking 20–40
Illinois steps), the rows' responses 0.42 ms, the stop test 0.2 ms and the block solve 0.23 ms. The
1 ms target is still open.

A motor's cap is now found to a hundredth of the error the solve stops at, not to 1e-12 of a substep,
which cuts its root search by a third with the same residuals (the fallen tapes: 0.79–0.86 ms at 18
bodies, 1.98–2.10 ms at 31). Three faster solves were tried and left out,
since each changed what the cat does: cutting a body's points on an obstacle to four (as Bullet and Box2D
keep a pair's manifold), 5 % faster, picks its corners by their order where depths nearly tie, so a pose
and its mirror part; merging a body's repeated points (parry clips each face a shape meets, so a shape on
an edge brings the same point once a face), 25 % faster, softens those contacts, and no get-up pose
re-stood; and starting a drive that ended the last substep at or near its cap already boxed, 35 % faster,
lands the 0.5 m fall 5 mm deeper (106 mm of stroke, past the landing's energy limit) at any stop
tolerance.
The first two are now in, done another way (**Contacts: merged and cut to four** below).

**Why a boxed start changes the motion.** It is not the solve picking another solution. The free motion
reads the velocity-product (gyroscopic and Coriolis) terms at the mean of the start and a predicted end
velocity (`Settings::midpoint_passes`). A boxed drive is not in that prediction: it acts later, as a motor
row. So which drives are boxed moves the velocity those terms are read at, even for a drive that ends
inside its box. In the air, with no contacts or limit rows and every solve converged below 1e-9, boxing
every muscle-driven hinge against boxing none differs by 8e-3 rad/s within 6 ms. With every drive in the
prediction whether boxed or not, the two agree to 3e-7 rad/s up to 75 ms.

Putting the drives in the prediction cannot be kept, though. A stiff implicit law predicts its hinge
reaches its target within one substep (a rate near the angle error over h, hundreds of rad/s), and the
bias read there wrecks the motion: on the fall drops the cat lands on no paws at any height. The solver
stays sane only because a drive that passes its cap is boxed and its substep run again, which takes that
drive out of the prediction. Every prediction tried that does not depend on which drives a substep
boxed breaks the falls:

| the muscle-driven hinges' drives in the prediction | 0.5 m fall |
|---|---|
| all of them, as their implicit laws | not righted on its paws at contact (all heights) |
| none for those at their cap last substep | 217 mm stroke, 6.40 BW over 4.96 |
| last substep's torque for those at their cap | 214 mm stroke |
| the explicit law at the start, clamped to the cap | 211 mm stroke; the 1.0 m drop blows up |
| none at all | 211 mm stroke, 9.36 BW over 5.06 |

With the prediction the same as the final pass, the drops are as before to the last digit (101 mm,
8.81 BW over 8.96), so the change itself is sound. The fix that keeps the physics reads the
velocity-product terms at the mean of the start and the end velocity after the constraint solve: a
second free motion and solve each substep, about twice the cost, and righting and landing would need
retuning. So the restart scheme stays, and the boxed start is left out.

**Fixed below: motor caps that move with the rate stall the solve.** A motor's cap is read at the rate
its impulse leaves it, so the bound moves with the solution, and Gauss–Seidel can cycle. On the fall
drops at a 1e-10 stop with up to 20 000 sweeps, 544 of 3079 solves hit the sweep limit and 400 end above
1e-6; one ended at 98, a failed solve. Within that floor the hinge rates are loose by about 3e-2 rad/s a
substep. Caps frozen at the substep's starting rate make the solve converge (13 of 3034 end above 1e-6),
but change the motion: the 1.0 m fall fails its gate (11.51 BW over 8.89, a 203 mm stroke).

The narrowphase had a fault that this drop exposed. parry works in f32, and against a box far larger than
a shape (the 500 m ground) its manifold and distance drift by millimetres. A sunk capsule end went
missing, so its sink was never countered, nor counted in the penetration measure. A box now meets each
shape only as its part near the shape, clipped in the box's frame (PR #78). In the drop nothing now sinks
past 0.3 mm, against the 2 mm bound and 5 mm before the clip.

Clips of the 31-body limp drop under both solves (`limp_clips`, as `limp-drop-31-pgs` and
`limp-drop-31-block`) are in the shots. The skeleton's bones ride the 31 links: each limb bone rides its
named link, and each axial bone the nearest spine, neck, head or tail link.

**Cost.** Standing, the solver takes 0.20 ms per frame at 18 bodies and 0.34 ms at 31, against avian's
2.69 and 4.22 ms on the bench. The whole ABA step in physcat's scenes is 0.33–0.40 ms against avian's 3.0–3.6
ms. Stage 2 cut the 31-body standing cost from 0.9 ms by doing four things:
- solving each test impulse only along the links it touches
- building a body's many rows from its six unit forces' responses
- dropping manifold points beyond the margin
- keeping the rows' velocities in the sweeps, which stop once the error is under 0.1 mm/s

## Mirror symmetry, the stall's cause, and contacts (physcat-solver-sym)

**A pose and its mirror image now step as reflections.** Before, one step of a fallen pose and its
reflection differed by 2e-8 m and 8e-4 m/s, for two reasons:
- Every row was built left side first, so the mirrored cat was solved in another order. The solve stops
  at 1e-4, so the order shows: about 1e-3 m/s in flight from the sling springs' pulls alone, and 1e-13
  without them. A tighter stop does not remove it: the gap stays 1.7e-8 m at a 1e-12 stop.
- parry's f32 narrowphase is not handedness-symmetric: a shape and its mirror image meet the ground with
  points and gaps 2e-8 m apart and normals 4e-7 apart.

In a tree that is its own mirror image, the side that leads each substep is now chosen by the pose:
the sign of the largest left–right difference in the angles, then the rates, then the root's pose and
twist. Limits, drives, pulls and contacts are built in that order. A right-side shape asks parry its
left partner's question in the reflected world, and the answer is reflected back. One step now differs
by 7e-17 m, contacts match to the bit, and 24 steps stay under 1e-10 m (the `mirror` test, at 90°,
168° and −30°, with and without a pad).

Over 0.5 s the two still part, by 1e-6 to 1e-2 m. A single unmirrored cat with one rate nudged by 2e-16
parts from itself the same way. Contacts, stops and caps switch on and off, so the motion amplifies
round-off; it is not a left–right bias.

**The stall: f32 caps.** The scapula, ab/adduction and axial hinges took their caps from
`muscle::lumped_cap`, which worked in f32. Read as a function of the rate, such a cap is a staircase
with steps of about 6e-8 of its value. Every stalled solve was stuck on such a motor (neck, thorax and
lumbar first), its impulse at a bound with the cap's slope 0 on one side and a step on the other. Its
root search has no root there, and Gauss–Seidel sweeps to the limit. The caps now work in f64.
Fall drops (0.5, 0.7, 1.0, 1.5 m) at a 1e-10 stop with up to 20 000 sweeps:

| caps | solves | at the sweep limit | above 1e-6 | worst |
|---|---|---|---|---|
| f32 | 4306 | 1159 | 550 | 2.1e-5 |
| f64 | 4486 | 365 | 18 | 5e-6, and one at 4.3 |

The landing drops (0.3–1.5 m) add 2130 solves, 10 of them at the sweep limit, and only one past 1e-6:
2.4e-6, at 1.5 m. #127's solve that ended at 98 did not reproduce. The one left at 4.3 is the same
early solve in every fall drop. Its lumbar drive's lower bound moves 22 times faster than its impulse
(the cap's slope times the row's response). The stop test reads a motor past its bound against the
bound at its current rate, so it overstates such a row by that factor. Its own update (`FvBox::clamp`,
at the rate the clamped impulse gives) would move it by 0.13–0.18, not 4.3. That is still unsettled
after 20 000 sweeps: the row's neighbours push it back each sweep.

At the shipped settings (a 1e-4 stop, 30 sweeps), 42 solves in the four fall drops end above 1e-2, at
up to 6.6, always on a lumbar drive. Those drives sit inside their boxes, short of their target, on rows
with a large response (1.2e4–1.7e5). The block step holds the contacts at their impulses, so it does not
lower the error and is not kept. This is the open limit below (contacts and motors solved together),
not a moving-bound case, and it is not fixed here.

The 1.5 m fall drop (measured, not gated) misses its landing checks: 14.7 BW over 13.1 for a 194 mm
stroke, a 0.008 s fore lead, the head on the ground. It misses them identically on main before these
changes (14.66 BW over 13.12), at both the shipped stop and a 1e-10 stop. The miss is not new. The
four fall drops at a 1e-10 stop with up to 20 000 sweeps ran in 325 s on f32 caps and in 12.7 s on f64.

**Contacts: merged and cut to four.** On the fallen tapes (28 110 substeps), a shape never meets an
obstacle at more than 3 points. A body does, at up to 9 (18 bodies) or 6 (31 bodies), because its
shapes overlap. Most of those points are repeats: the same point 1e-9 to 1e-7 m apart, from another
face or another shape. A body's points on an obstacle, for each kind of contact (pad, friction,
restitution), are now reduced:
- Points under 1 µm apart with the same normal merge into one, which counts for all of them.
- Of more than four, four are kept: the deepest, the farthest from it, the one making the largest
  triangle with them, and the one adding most area to that triangle. Each dropped point counts for the
  nearest one kept.
- Ties are broken by depth, then y, z and |x|, so neither parry's order nor the pose's handedness
  changes the choice.

A rigid contact's repeats are one constraint, so merging them changes nothing. A pad's force is per
point, so a point that stands for k points pushes with k times the pad's force. That is what #127's
plain merge lacked: it softened the pads. Every gate passes, the get-up re-stands included. On the
fallen tapes (f64 caps in both):

| bodies | side | back | standing |
|---|---|---|---|
| 18, all points | 0.68–0.77 ms | 0.74–0.79 ms | 0.20–0.22 ms |
| 18, reduced | 0.63 ms | 0.66 ms | 0.18–0.19 ms |
| 31, all points | 1.86–2.02 ms | 1.97–2.14 ms | 0.38–0.39 ms |
| 31, reduced | 1.44 ms | 1.54 ms | 0.35–0.36 ms |

Residuals and penetration are unchanged. The 18-body fallen frame meets the 1 ms target; the 31-body one
is still about 1.5 ms.

## Recommendation

Move physcat's cat to the reduced-coordinate solver and keep avian for the world. Since #74, the case
rests on these measured facts. It no longer rests on torque delivery, which avian can now be fixed for,
and with either engine the gains need refitting:

- **Cost.** A frame costs 0.2–0.4 ms against avian's 2.7–4.2 ms, at 18 and 31 bodies.
- **Joints.** They cannot open (avian's open by up to 0.03 mm standing and 1.3 mm in a fall).
- **Contacts.** They are hard: 20 µm deep against 1.23 mm.
- **Flight.** Angular momentum about the centre of mass is conserved exactly, and energy to under 1 % over
  10 s of tumble. avian loses 15 %.

It does not rest on pushes, where the two engines tie.

Remaining stages, each checked against the gate:

1. **A plant seam in physcat: done.** A `Plant` trait sits in front of `physcat::run`, `gate.rs`, the
   bench and the game's physcat body, so either engine runs any scene; the copies of the harness's spawn,
   bones, trunk span, limit compliance and the gate's fit are gone. Tows now reach the ABA (its old harness
   dropped them), and it ignores the command's θ̇_ref, as before.
2. **Retune on the new plant.** The gains, the stand height and the gait scheduler were tuned against
   avian's divided motor, so expect to re-fit G0g and G1, and the gait work that sits on them. This is the
   biggest and least predictable stage: 1–3 PRs [E]. The same refit is needed to switch on #74's carried
   motor, so it is not a cost of the ABA alone.
3. **The game.** Step the ABA in `FixedUpdate`, write the cat's transforms from it, and couple it to avian
   dynamic bodies, one-way at first. About 1 PR [E].
4. **Before lying down or falling on its side ships:** the loop-closure rows below. The better solve on
   the light chains is built (above).

That makes 4–6 PRs in total [E]. Stage 2 has landed (below): the ABA is the engine of record.

## Loop-closure rows: a plan, not built

A tree cannot close a loop, but the constraint solve can: a loop is a row like any other. Featherstone
§8.1–8.3 covers loop-closure constraints on a spanning tree. The solver already has what they need. Rows
may act on several bodies and joints at once, since a response is linear in its loads, and a soft row is a
row with a compliance term on its diagonal (Catto, *Soft Constraints*, GDC 2011: CFM and ERP from a
stiffness and a damping).

- **The scapular sling.** A cat's forelimb has no bony joint to the trunk. The scapula hangs from the
  thorax in muscle, chiefly serratus ventralis and the pectorals (the synsarcosis) [E]. Today each scapula
  is a child of the thorax through hinges, so it can only rotate about fixed axes. The plan:
  - Give the scapula a six-coordinate joint to the thorax: three hinges and three slides, as massless links
    like the spine's.
  - Hold it there with soft bilateral rows, not drives. One row per sling muscle runs along its line of
    action between an origin on the thorax and an insertion on the scapula. Each is unilateral (a muscle
    pulls), with compliance from its stiffness.
  - The rows' Jacobian is a force pair: +f at the insertion and −f at the origin. Its response is the sum of
    the two single-body responses, both along paths already solved.
  - Cost: about 4 rows per side, always active, so about 8 rows standing.
  - Check: scapular translation under load against cineradiography of walking cats [E: a source is still
    to be found], and that the stance stays within the gate.
- **Biarticular tendons** (gastrocnemius over knee and ankle, rectus femoris over hip and knee, biceps
  brachii over shoulder and elbow). A tendon's length is L(q) = L₀ − Σ rⱼ·θⱼ, with rⱼ its moment arm at each
  hinge it crosses [E: arms to be taken from the reference's muscle data where it has them]. The plan:
  - The row is one joint-space row with entries rⱼ on those hinges. `respond` already takes torques on
    several joints at once.
  - It is unilateral (a tendon cannot push), and soft from the tendon's stiffness. It turns on only when
    L(q) exceeds the slack length.
  - Its force adds to the motor laws instead of replacing them: the controller's drives stay per hinge, and
    the tendon couples them passively, as the gastrocnemius couples knee and ankle in the cat's stance.
  - Cost: up to 6 rows per limb pair, active only when taut.
  - Check: in quiet standing, the knee and ankle torques it carries against the reference's [E].
- **Both** need the solve to converge on soft, coupled rows. The limits' block solve (above) is the
  pattern: a small dense solve of the rows that fight each other, inside the sweeps.

## Stage 3: the retune (physcat-aba-retune)

The ABA is the default engine, with the Hill caps (`physcat::hill`) as physcat's one muscle strength; the
Gaussian force-length is gone. Avian's gains had been tuned against a plant that delivered 17–62% of the
asked torque (physcat-avian-motor-check's direct torque table), so its stiff drive, high integral and soft
height loop were artefacts of that shortfall, not of the cat.

**What changed in the controller, structurally (not gains):**
- The drive's speed integral has back-calculation anti-windup (Åström & Hägglund 2006, §3.5): the integral
  tracks the force the stance delivered, so the 0.1 BW forward tow no longer throws the cat on release.
- Speeds are the body's over its stance paws, not the world's (the cat's early response to a moving support
  is somatosensory: Inglis & Macpherson 1995). The platform translations' asked forces now follow them.
- The QP's effort weight has a floor (the Hill hip cap is 0 at full flexion, which made the weight infinite).
- Support gating keeps the existing contact gating (variant a); airborne stance legs' QP torques read as
  extensor pre-activation [E] (McKinley, Smith & Gregor 1983 measured that pre-activation).
- The recovery trigger has a Hof (2005) margin of stability; the ledge is a gate over 3 overhangs × 3 seeds.
- Righting's plan on the Hill caps is #85's (landing), which re-searched it there: it rights within the
  reference's 0.3 s (the plan before it took 0.381 s on these caps).

**Support gating, by variant** (ABA, the shipped gains of the time; raw lines in `variants.log` with the
clips):

| variant | fore track m | hind track m | slip mm | pelvis m | ledge (0/3/6 mm) |
|---|---|---|---|---|---|
| a: contact gating as it was (kept) | 0.0800 | 0.1505 | 1.8 | 0.238 | holds 9/9 |
| b: load ramp, 40 ms | 0.0800 | 0.1591 | 5.3 | 0.238 | falls at 3 and 6 mm |
| c: load ramp, 10 ms | 0.0800 | 0.1591 | 5.3 | 0.238 | falls at 3 and 6 mm |
| d: support scaled by load | 0.0158 | — | 33.5 | 0.105 | holds |
| e: support latched at touchdown | 0.0679 | — | 8.7 | 0.107 | holds |

**P0, three runs of 25 min at most.** Run 1 reached V = 0 by scoring only what V held then; it held the
stance on a ~1 s damper and missed the wrench and the motor gates, so V gained the caps, the wrench, the
stance bands and the shares (0.551), and the dampers a bound (`MAX_DAMPING_S`, 0.1 s [E]). Run 2 (shipped)
leaves only the translations' onset wrench. Run 3 cleared that but lost the ledge (8 of 9 fall) and the
drop's debounce, with its lateral loop at 0.07 Hz, so it is not shipped.

**Gates, both engines, on the shipped gains:**

| gate | ABA | avian |
|---|---|---|
| G1 stands and recovers (p-stand) | pass: no fall, hips 0.237 m (band 0.22–0.25) | fails: falls 10.58 s, pelvis 0.070 m |
| G1 no lift-off, XcoM inside | pass: 0 lift-offs | fails: 39 quiet lift-offs |
| forward tow window (no fall, caps, wrench) | pass | fails: fell 10.58 s, a cap breach |
| caps (item 3) | pass | fails: 2356 hinge-steps over, 38 QP cap hits |
| wrench (item 8) | **measurement**: quiet passes, the translations' first windows miss (below) | fails from 1.0 s |
| stance: fore track 0.08, hind 0.15, slip ≤ 3 mm | pass: 0.0800, 0.1522, 1.6 mm | fails: slip 36.4 mm |
| shares 0.551 | pass: 0.5554 | fails: 0.291 |
| quiet stance posture | pass | fails: scapula on its limit |
| contact debounce | pass | fails: load sum 0.52 BW |
| ledge 9/9 | pass | pass |
| righting ≤ 0.3 s | pass (#85's plan) | (ABA only) |
| p-push-strong (reported) | falls 10.39 s | holds |
| p-stand-tow-lateral (reported) | falls 10.89 s, drift 183 mm | holds, drift 9.9 mm |

On avian the right fore ab/ad sits on its −20° limit, the #62 inward fault: it is avian's alone, and avian
is no longer the engine of record.

**The wrench measurement, handed to physcat-gait-start** (window, leg; realised for asked, N; band 0.05 BW):
10.0 s LH 3.23 for 6.60, RH 14.19 for 10.84, horizontal −3.56 for −0.44; 10.3 s LH 10.14 for 6.79, RH
7.32 for 10.59, horizontal 2.43 for 0.12; 14.0 s LH 3.12 for 5.95, horizontal (−2.50, 5.06) for (−0.30,
4.20); 14.3 s LH 11.65 for 8.74, horizontal (1.74, −4.25) for (0.12, −3.09). Each is the first 100 ms of a
translation or its stop: the cat's inertia carried by friction before the lateral and roll loops answer.

## Limits

- No self-collision, and no coupling to other dynamic bodies.
- Rigid paws' raw landing peaks depend on the step. The pad bounds them but does not fully converge at
  240 Hz × 2.
- The block solve (limits and capped motors) leaves the contacts to PGS. A pile-up that is mostly contacts, such as a cat
  lying on its side, can still leave 0.1 m/s on a light link at 30 sweeps.
- Limit rows are inelastic, so a tumbling 31-body cat that meets its limits loses energy. Momentum is still
  conserved.
- The overdamped-damping fit uses the slow pole of the release, c = k/λ + I·λ. That fit is valid only for
  ζ ≫ 1. Rows with ζ < 1 use the gate's two-pole fit at the substep rate.
- All costs are from a shared, loaded desktop, ±30 % as in PR #67.

## Not carried from physcat-gait-start

physcat-gait-start's branch changed this engine and the stand's stance law together with the walk start. Its
get-up gates (`getup_ingame_postures`, `getup_ingame_live_scenarios`) and `axial_stand_and_push` failed on that
mix, so the start landed without them:

- the θ̇_ref fix in the motor's damping and its ankle and harness changes;
- the stance-law core: the delayed loops' crossover cap, the wrench's own body damping, the θ̇_ref stance form;
- free fall's zero hinge weight and the off-ground stance damping (4f72223);
- the side-tip resize, the retuned gains and the tighter `Gains::feasible` bounds.

The start's own terms (the stance normal floor, the lumbar's damping, the legs' reach, the sway, the per-girdle
placement and the lateral anti-windup) act only while the cat is asked to walk, so a stand, a push's recovery
step, a fall and a get-up run as on main, bit for bit on a traced get-up run. Each dropped piece comes back
only with those gates passing.
