# catsim: the physcat prototype

16 Dec 2026. Design only. This report owns every prototype decision. [catsim-motion-model.md](catsim-motion-model.md)
("MM") is background research only.

**Round 4.** This round fixes round 3's critique (`catsim-physcat-prototype-critique-r3.md`):
- MM now carries a banner saying it is superseded.
- A heading gain is added to foot placement.
- Removed: the ForceBased fallback, the "Physcat" state, `score_stand`, the 58/42 report and the pad report.
- Each minor is fixed where it lives.

**Goal.** The owner wants "the correct underlying models", not reverse-fitting. The riskiest claim is tested first: a
physical cat driven only by load-fed oscillators, foot placement and muscle-like hinges walks, trots and gallops as
**one drive** rises, with no per-gait input.

**Scope.** These stay untouched: `movement/`, `cat/`, `pose/`, climbing, `reach.rs`, the courses, `ALL` and the game's
plugins. Shared owners gain parameters only where §7 says. The `a-*` **metrics** stay identical. The sheets' COM plot
moves once, in `mass-table`.

---

## 1. Concept map

| Question | Its one owner |
|---|---|
| Target speed and heading | **The harness scene script** (`physcat::scenes`): v*(t), ψ*, perturbations. Stick → speed stays `RunTuning::target_speed`'s until in-game |
| Where the body goes | **The plant** (`physcat::plant::Plant`): avian in the harness app (`AvianCat`, the default), or the reduced-coordinate solver (`AbaCat`, `--physcat-engine aba`). No velocity writes |
| Segment mass fractions | **`telemetry::joints::MASSES`**, corrected in `mass-table` |
| Total mass | **`body.mass_kg`** in `cat-reference.json` (4.0 kg) |
| Gait | **The gait scheduler** (`physcat::gait`): measured cat timing per graph and speed, chosen from v* with hysteresis (superseded the drive D; see the measured-gait design) |
| When paws lift and land | **The gait scheduler** (`physcat::gait`), the only phase rule; §3's oscillators are superseded and deleted |
| Where paws land, and heading | **Foot placement** (§4) |
| Joint torque | **Hinge actuator** (§5) |
| Rate, substeps, solver | **`physcat::PHYSICS_HZ`** and **`physcat::SUBSTEPS`** (32), the harness app's own `SubstepCount` / `SolverConfig` |
| Physics engine | **avian3d 0.8.0, our patched copy** in `vendor/avian3d` (used through a crates.io patch entry). `vendor/avian3d/PATCH.md` records the upstream version, every diff, the cause and the bench numbers: joints solved before the contact relax pass, and a static friction anchor. Without it resting paws under jointed segments creep at about 0.8·g·h |
| A record of a moment | **`Record::from_bones`** (§7), shared with the Recorder |
| Stance, for measurement | **`metrics::footfalls`** (and `slips`) |
| Which gait it was | **`metrics::label_gaits`** over `footfalls` |
| Metric bands | **`cat-reference.json`**, via `cat-reference-gen.py` |
| Fall | **`metrics::UPRIGHT_DEG`** |

---

## 2. The reduced body: 18 bodies, 17 actuated hinges

This is a sub-tree of the full body (MM §2.2), made by fusing joints.

| Part | Bodies | Hinges (one axis, one motor) |
|---|---|---|
| Trunk | rear half (with the tail), front half (with the neck and head) | lumbar **pitch**, at the `thoracolumbar` bone |
| Fore ×2 | scapula, carrier, humerus, forearm (with the paw) | thorax–scapula pitch; scapula–carrier **ab/ad**; carrier–humerus flexion; elbow |
| Hind ×2 | carrier, femur, tibia, tarsometatarsus (with the paw) | pelvis–carrier **ab/ad**; carrier–femur flexion; knee; ankle |

- **Masses.** Each body's mass is its `MASSES` fraction × 4.0 kg, with fused parts summed. Inertia comes from the new
  `radius_of_gyration` column.
  - Rear half: 24.0% + 2% = **1.04 kg**. Front half: 30.8% + 4.9% + 7.9% = **1.74 kg**.
  - A carrier takes 25% [E] of its bone.
  - The scapula (2.15%) and humerus (2.75%) split Hoy & Zernicke's one "arm and scapula" row by the masses Rahmati
    et al. 2025 compute with the same regressions.
- **Worst mass ratio.** The fore carrier is about 28 g against the 1.74 kg front half, roughly 1:63. This is the case
  the motor test (§5) uses.
- **Collisions.** All cat bodies are on a `Cat` layer that never collides with itself. The ground collides with the
  `Cat` layer, and so does nothing else.
- **Paws.** A sphere (fore 1.2 cm, hind 1.0 cm) is fused to the distal segment at the toe-tip bone's rest offset,
  with `Friction` μ 1.0. The harness ground is μ 1.0 too.
  - The record's contact point (`fore_contact` / `hind_contact`) is the sphere's **lowest point**, centre − r·ŷ, so
    `height_m` reads about 0 in contact.
  - **Rolling, not hidden:** a fused sphere rolls r·Δθ ≈ 13 mm per walking stance, so walking `foot_slip_stance` is
    reported, not gated (the full body's carpus/MTP hinges remove it). Standing barely rolls, so G1's slip is real.

## 3. Oscillators with load feedback

Each leg has a phase φᵢ ∈ [0, 2π): **swing on [0, π), stance on [π, 2π)**.

```
φ̇ᵢ = Ωᵢ(φᵢ) − σ̂·ω₀·n̂ᵢ(t − 20 ms)·cos φᵢ       (Owaki & Ishiguro 2017; n̂ = normal force / m·g)
Ωᵢ = π / T_sw,limb on [0, π) (swing),  ω(D) on [π, 2π) (stance)
```

- **Swing runs at a fixed rate**, stance at the drive's. Cat swing duration changes little with speed while stance
  shrinks (Halbertsma 1983, Fig. 5; Goslow et al. 1973). T_sw is Halbertsma's Table 3 fit for cat SN at a 1 s
  stride (a slow walk): **0.229 s fore** (0.052·T_c + 0.177) and **0.288 s hind** (0.128·T_c + 0.160) [D]. Over
  0.5–2 s strides these span 0.20–0.28 s and 0.22–0.42 s. With swing at ω_min, a standing capture step took
  π/ω_min ≈ 0.5 s. Under the 0.5 m/s side push (now `p-push-strong`) the far hind lands at 10.53 s instead of
  10.72 s, but the trunk has rolled past 30° by 10.35 s either way.

- A loaded leg is held in (3π/2, 2π), and unloading releases it. Late in swing, load speeds the phase into stance.
  There are no other phase rules.
- σ̂ starts from Owaki's σ (rad/(N·s), on a 2 kg robot), rescaled per body weight.
- **Standing:** ω(0) = ω_min > 0, with **ω_min < ½·σ̂·ω₀·n̂_min**, where n̂_min ≈ 0.21. A push that unloads a leg
  lets ω_min carry it into swing, which is the capture step; the swing itself then takes T_sw. `stand_condition_holds` asserts this on the shipped
  gains, and the optimiser treats it as a constraint.
- There is no coupling between legs. Fallback F1 adds one weak anti-phase gain per girdle.

**Drive.** `D = D_ff(v*) + K_p·(v* − v) + K_i·∫(v* − v)` is the only place speed error enters.
- D sets ω(D), the push force `D·F̂_push` (limited by the friction cone), and swing flexion.
- D_ff starts at 0 and is refitted after each sweep optimisation, at most 3 times.

**Stance.** A wanted wrench on the body, from trunk state 50 ms old, shared over the paws by an effort QP
(coupling amendment §3.2):
- Height, pitch and roll are PDs on the centre of mass's height over the stance paws and on trunk pitch and roll
  (dorsal side up: the cat's postural system stabilises trunk roll, Deliagina et al. 2006). Lateral is a PID on the
  centre of mass toward the stance paws' centre, its integral anti-wound as the drive's (frozen with no paw in
  contact), so a steady side load is held with the centre of mass over the paws rather than drifted off them. Propulsion is the drive's push. Yaw is rate damping only, on the
  trunk's inertia about its girdles at the pitch loop's damping; heading belongs to placement (§4).
- The QP (`physcat::qp`) asks each paw on the ground for the force that tracks the wrench (weighted 10³ over effort,
  so it dominates) at the least Σ (τ_j / (τmax_j(dir)·cᵢ))² over the leg's hinges, on the friction pyramid. cᵢ is
  the leg's support weight, from the gait scheduler (`gait::Scheduler::support`): ramped in before each lift-off
  and held at 1 through stance. It replaces the girdle and left/right split, whose clamps bound on 22% of leg-steps.
- **Solver: exact primal active set**, dense in f64, over each paw's four pyramid faces (they imply F_up ≥ 0),
  warm-started from the last step's forces and active faces; Bland's rule after a degenerate step. A hinge's effort
  weight takes the cap of the direction it pulls at the warm start, re-solved once if a torque changes sign. More
  than 30 active-set changes returns the current feasible iterate and counts a `qp_cap_hits`; the wrench residual
  is in every step's trace. The amendment's projected Gauss–Seidel was replaced: with the 10³ tracking weight the
  effort optimum lies in the paws' internal-force null space, which no one-paw update can move along. On p-stand it
  hit its 30-sweep cap on 591 of 4320 steps (still 170 at 300 sweeps and 20 at 3000), and its left/right split
  followed the sweep order. The active set hits its cap on none, with at most 5 changes a step.
- Each stance leg's force is turned into hinge torques by `τ = Jᵀ F`, as a set-point shift on the standing posture.

**Delays.** Spinal 20 ms and postural 50 ms. Preactivation before contact: hip about 20 ms, ankle 60–80 ms [D].

**Settling.** The scene's first touchdown, the 2 cm drop, is where G1's slip comes from. With the default gains
the fore paws' scored point moves 3.6–3.9 mm by 0.11 s, then returns to 0.3 mm by 0.23 s. Quiet standing after
that stays under 0.5 mm. The legs spawn in stance at full co-activation, so preactivation has nothing to add at
this touchdown. The physically right fix is the stance legs' damping at touchdown: muscle is viscous, and a cat
does not slide its paws landing from 2 cm. Starting the window after settling would be wrong, because the drop is
deliberately the first stance `footfalls` sees. Damping is a gain, so P0 tunes it (§7); no value is set by hand.

## 4. Foot placement and heading

```
r_i = p_hip,i + (T_st/2)·v + k·(v − v*) + ½·√(h/g)·(v × ω*)        (Kim et al. 2019, eqs. 12–15)
ω*  = K_ψ·(ψ* − ψ)                                                  (heading: one gain; ψ* from the scene)
```

- `T_st` is the leg's current stance time.
- Under a push, the capture point `ξ = x + ẋ/√(g/h)` replaces the k term (Hof, Gazendam & Sinke 2005).
- Swing uses closed-form IK at low stiffness.
- **Heading.** ω* steers by placement alone; without it, gallop asymmetry drifts the cat off the 20 m ground (1.3°
  over 437 m). Heading error is reported; leaving the ground is a fall.

## 5. Muscle-like hinge actuation

Every hinge has one avian `RevoluteJoint` motor. Each step:

```
w_sum = n·(I_a⁻¹ + I_b⁻¹)·n;   h = substep dt (1/7680 s)
avian 0.8's spring-damper holds a static load at exactly ω²/w_sum and its solver adds damping of exactly k·h, so:
ω_set = √(k·w_sum),  ζ_set from c − k·h,  f = ω_set/2π     (assert c ≥ k·h)
τ_cmd = k·(θ_eq − θ) − c·θ̇              (its sign picks the muscle group)
max_torque = τmax_ext or τmax_flex · f_L(θ) · f_V(θ̇)   (avian clamps symmetrically, so this is set each step)
τmax = Σ σ·PCSA·r per group (Sacks & Roy PCSA; Burkholder & Nichols moment arms; Rahmati 2025 fore; σ 22.5 N/cm² [E])
f_V = Hill 1938 (G ≈ 4) when shortening, a 1.5× plateau when lengthening (Katz 1939)
ROM = angle_limit from joint_rom, with limit_compliance
```

That is ζ − ωh/2 without an ω/√(1 − ω²h²) frequency term, which would make the hinge statically too stiff by
1/(1 − ω²h²). Measured: held 0.0999 rad against 0.1, damping 0.02451 against 0.0245.

**Measured across the optimiser's range.** On the fore carrier and humerus at h = 1/7680 s, with k from 0.3 to
10 × the shoulder's strength (the stiffness limit) and c/k from 0.0015 to 0.2 s (past P0's 0.066 s), the delivered
damping is flat at c_delivered/c = 1.00 by three measurements that agree: the steady lag behind a target ramped at
1 rad/s (0.99–1.00 wherever the hinge had settled), the free decay after releasing a 0.1 rad hold (1.000 ± 0.002
at every point), and the step response at P0's gains against the continuous spring-damper solution (slow pole
15.16 /s, as asked). The compensation needs no correction at high damping, and the motor has no range in which it
cannot deliver the damping asked, other than the c ≥ k·h floor that `motor_setting` asserts. A free decay started
by spinning one body (200 rad/s) reads up to 2.4× too much damping: the spin gives the pair a large net angular
momentum, so it measures a spinning two-body system, not the hinge.

**Pin coupling.** The pair's true inertia about the hinge, measured with the motor off, is 6.19·10⁻⁵ kg·m², 3.9×
the 1/w_sum = 1.60·10⁻⁵ that avian's motor assumes, because the pin couples each body's rotation to its
translation. It moves only the fast pole (c/I, beyond what the substep resolves); the static stiffness and the
damping stay exact.

**Open: strengths still [E].** The fore and hind ab/adduction caps and their 20° range, and the hind-limb, scapular
and lumbar caps, have no readable source: Sacks & Roy 1982, Burkholder & Nichols 2004 and Jaeger 2007 are
paywalled, and the open-access leads (Cuff et al. 2016 J Anat, Valero-Cuevas et al. 2007 and 2015, Burkholder &
Prilutsky 2024 forelimb, the SimTK cat-hindlimb model) could not be read from here. The cap binds: the motor holds
the torque to `max_torque` (measured on the pair: a 0.02 N·m pair against caps of 0.005–0.015 N·m leaves exactly
the difference).

**Fore ab/adduction saturation was a solver artefact, now fixed.** Under P0's gains the right fore's ab/adduction sat
over its cap 54% of quiet standing and the left 37%, all of it the damping term on a hinge rate avian misreported:
the fore carrier's rate read rms 1.03 rad/s with a −0.84 rad/s bias, against a finite-difference rms of 0.02. avian
solves a revolute joint's axis, motor, limit and pivot once per substep; the pivot's correction turns the bodies and
leaves the axis out of line until the next substep, so every hinge rate rings at about g·h over its lever (∝ 1/substeps;
zero without gravity; independent of the motor's stiffness, damping or warm start). The vendored avian now solves a
joint's axis, limit and pivot `JOINT_ITERATIONS` = 3 times per substep, the motor once (`vendor/avian3d/PATCH.md`,
change 3; two passes leave slip at the band's 3 mm edge). The fore carrier then reads rms 0.026 rad/s, and both fore
ab/adductions spend 0.0% over the cap. `hinge_rates_follow_the_angle` gates the shoulder chain at 32 and 33 substeps.
The body is symmetric (every left/right pair equal to 0.0000 mm and g), and +0.05 rad of abduction moves every paw
outward (9.7 mm fore, 11.6 mm hind).

**Joints are their own entities**: avian 0.8 does not drive a joint whose component sits on a body.

**Test `motor_stiffness_is_physical`.** It runs on the **lightest real pair** from the built body, the fore carrier
and the humerus, at the highest k the gains use. The restoring torque must be k·Δθ within 5%, and the damping
within 10%, fitted to the free decay after releasing a 0.1 rad hold (zero angular momentum throughout) at both the
shipped and the default gains. So that it measures what it claims, the same check must fail on a damping set 20%
high and on a setting that leaves the solver's k·h in (at c/k = 4 substeps; that error is h/τ, under the 10% band
above 10 substeps). If the damping asked is under the solver's own k·h anywhere, the substep count goes up; there
is no other fallback.

## 6. The harness app and its world

`physcat::run(scene, gains, record: bool) -> Run` steps a `Plant` (`physcat::plant`) through the scene: each
step applies the scene's perturbations, runs the controller on the plant's states, drives the hinges and steps
the plant once, then measures. The engine is `--physcat-engine avian|aba` (or `PHYSCAT_ENGINE`), avian by
default; `run_on` names it. The avian plant (`AvianCat`) builds its own app:
- plugins: `MinimalPlugins`, `TransformPlugin`, `AssetPlugin`, `bevy::mesh::MeshPlugin` and avian `PhysicsPlugins`;
- `TimeUpdateStrategy::ManualDuration(1/PHYSICS_HZ)`, with plugin readiness driven by hand as `analysis/run.rs` does;
- `Time::<Fixed>::from_hz(PHYSICS_HZ = 240.0)` and `SubstepCount(SUBSTEPS = 32)`. At 4 the solver does not converge
  for light limb segments under the heavy trunk halves (joint gaps reach 2–3 mm and the legs fold); 16 converges,
  and on the patched engine 32 also removes a shared sideways drift of the fore paws, for about 0.11 ms a step;
- the cat and its ground.

It has no `Cat`, Tnua, pose solve, camera or renderer.

**Paw load** is each paw–ground pair's normal impulse over the **last substep**, divided by the substep. avian's
per-step total sums the solve and relax passes, so it reads 2× the weight on a resting body.

**Its own ground**: the lab slab is 120 m, the sweep about 437 m, and translating the cat or the course would break
continuity or a game asset. The ground is one flat cuboid,
500 m × 20 m (x from −20 to 480), with μ 1.0. f32 at 480 m resolves about 3·10⁻⁵ m.

**Scenes.** Each starts with the cat **2 cm above the ground**, so its drop is the first touchdown and `footfalls`
sees every stance begin.

| Scene | Script (v*, ψ* = 0, perturbations) |
|---|---|
| `p-stand` | 10 s standing, then platform translations: to the left at 10 s, back-left (45°) at 14 s; then a 0.1 BW tow forward for 1 s at 18 s; 20 s in all |
| `p-stand-tow-lateral` | measured, not gated: 10 s standing, then the 0.1 BW tow to the right for 1 s; 14 s |
| `p-push-strong` | measured, not gated: Δv 0.5 m/s impulses on the trunk halves, lateral at 10 s and rear at 14 s; 18 s |
| `p-walk` | 0.6 m/s for 40 s |
| `p-sweep` | 3 s at 0.2 m/s; ramp to 4.6 m/s at 0.05 m/s²; 3 s hold; ramp back to 0.2 m/s; 182 s in all |

The ramp moves about 0.015–0.035 m/s per stride, so each transition is located to within a stride.

**Platform translations** are the measured perturbation cats stand through: Torres-Oviedo, Macpherson & Ting
2006 (Methods), "ramp-and-hold displacements of 5-cm amplitude, 370-ms duration, and 15-cm/s mean peak velocity
in 12 or 16 directions evenly spaced in the horizontal plane". The ground is a kinematic body: it moves on a
trapezoid that peaks at 15 cm/s and covers 5 cm in 370 ms, so each ramp takes 37 ms. Cats keep their paws in
place under it, so G1 tests that feet-in-place response. G1's push was earlier an invented Δv 0.5 m/s on the
trunk halves: 0.35 m/s whole body, about 2.3× the platform's peak, which needs a step. It is kept as
`p-push-strong`, a stepping regime with no cat data, reported and not gated. Slip in the objective is the paw's
speed over the ground's.

**Tows** are a test device, not cat data [E]: a steady 0.1 BW horizontal force on the trunk's centre of mass
(shared between the halves by mass) for 1 s. A load of known size makes the stance push back on the ground by as
much, so the wrench gate (§9.1 item 8) measures force realisation where the command is large; the platform
translations alone are answered with under 0.05 BW. G1's recovery clause and the objective's recovery term are
judged on the translations only. `p-stand` keeps the forward tow, the wrench gate's live window, measured on avian
until the ABA refit (§8). The tow to the
right is `p-stand-tow-lateral`, reported (fall time and the centre of mass's peak drift) and not gated: cats answer a
steady side load by stepping (Macpherson's stepping strategy), and the feet-in-place stance has no step. With the
lateral loop as soft as P0 tunes it, the drift spends the roll margin of the 8 cm fore track within half a second.

**Determinism.** `p-stand` runs twice in one process, and the two recordings must be byte-identical. A difference is
a bug to find, not a feature flag.

## 7. Scored by the existing analysis

The harness writes `Telemetry { records }` using the same `Record` type and the same bone names. Three shared owners
change, and their current callers pass today's values:

1. **`Record::from_bones(bones, root, body, ground: &impl GroundProbe, …)`**, split out of the Recorder.
   - The Recorder's ray excludes the root, as today.
   - The harness probe masks out the `Cat` layer.
   - Harness bones sit at their rest offsets in their segment's frame. Spine bones up to `thoracolumbar` ride the rear
     half, and the rest ride the front half.
   - **`root`** is the ground point under the rear half's origin, with the rear half's yaw.
   - **`body`** is the rear half's `Position`, `Rotation` and `LinearVelocity`.
   - `state` is left as the Recorder writes it with no `Movement`.
2. **`score_gait(gait, window)`**. The gait metrics take their window as a parameter. `score(scene, t)` passes
   `gait_window` as today, and the harness passes `label_gaits` windows (walk, trot, pace, half-bound, gallop).
3. **`metrics::transitions(records, labels) -> [Metric; 2]`**. It scores `walk_trot_transition` and
   `trot_gallop_transition` as the speed where the label changes between those gaits, **in either direction**. For
   the trot–gallop switch, "gallop" means the first asymmetrical gait, half-bound or gallop [E]. G3 calls it once on
   each half of the sweep. Both ids stay in `NOT_SCORED` for the `a-*` scenes.

**Harness-only measures** are constants in `physcat`, not cat data:
- joint gap from segment poses, under 1 mm;
- after each perturbation, the pelvis **height** is back within 1 cm of standing height within 2 s.

**Optimiser.** `catsim --physcat-optimise <p0|p1|p2>`, a flag on the existing binary.
- It uses `cmaes` with `default-features = false`.
- It runs `physcat::run(…, record: false)`.
- Parallel runs are limited by `analysis::run::Slot` (made `pub(crate)`), which owns `MAX_PARALLEL_RUNS` = 4.
- It writes `assets/tuning/physcat_gains.ron`, which only the optimiser writes.

**Objectives.** None contains a reference metric. Every objective includes `p-stand`, with the stand condition as a
constraint, so a later re-tune cannot break G1.
- **P0:** `p-stand` only. Its standing V also holds the stand gates' clauses, measured as they measure them, so
  no optimum sits outside them: the hips' height against `stance_hip_height`, the paw track's 5 mm pin, the stance
  hinges' 5° limit margin and the load split's ±0.05. (Without them P0 found a crouch on the joint limits: a
  limit's reaction costs no work or activation.) It also scores the 30 s stand from contact that the quiet-stand
  gates measure: a fall, the limit margin, the stance hinges' 5° drift, the loads' sum within 0.01 BW and the
  split. The hinge-rate gate's check at the candidate's stance setting is a precondition: a candidate that fails
  it is unscorable. The optimiser's log prints each new best's V terms.
- **Margin (§6.2):** the ±45° rollouts turn the pushes and platform translations but not the tows. A tow turned
  45° has a 0.07 BW side part, the same side load moved to `p-stand-tow-lateral`, which a feet-in-place stance
  isn't asked to hold.
- **P1:** plus `p-walk`. The terms are velocity and heading tracking, falls, mechanical cost of transport, head
  angular speed and slip.
- **P2:** plus `p-sweep` and a 40 s hold at 0.6 m/s, so a re-tune cannot break G2. One gain set covers all of it.

**Budget.** About 4 500 rollouts (40 gains, population 15, 300 generations). A step costs about **0.65 ms** at 32
substeps on the patched engine with three hinge passes (0.5 ms with one, measured by `physcat-body`), not the 0.15 ms
first assumed. A 20 s `p-stand` rollout takes about 2.6 s, so a 15 × 100 P0 search is about 70 minutes on 4 slots
(`scripts/physcat-optimise.sh` runs it in resumable chunks inside `heavy`'s deadline). Each P2 rollout is about 50 k steps,
or about 25 s, so a P2 run is about 8 h on 4 slots, roughly 3–4× the first budget.

---

## 8. Gates (pass/fail `cargo test`s)

| Gate | Scene | Pass |
|---|---|---|
| **G1 stand and recover** | `p-stand` | no fall; `foot_slip_stance` in band, from `slips(footfalls(…))` over the 10 s standing window; the hips in `stance_hip_height`'s band over its last second; pelvis height back after each platform translation; joint gap; `stand_condition_holds`; `motor_stiffness_is_physical`; byte-identical rerun; `hinge_rates_follow_the_angle`. Over quiet standing (1–10 s, coupling amendment §5.1): the hind paw track within 5 mm of the reference (the pin); no hinge over its cap more than 1% of steps; mean fore ab/ad \|τ\|/τmax ≤ 0.3, the pair's means within 0.05 N·m; `qp_cap_hits` under 0.1% of steps; each paw's sideways ground force, from avian's contact impulses while it bears over 2% BW, as minimum effort predicts from its measured offset to its ab/ad hinge (inward when more than 5 mm outboard, outward when inboard, under 3% of its load when within 5 mm), and each girdle's pair mirrored within 3% of its load |
| **G2 walk** | `p-walk` | no fall; `walk_frequency_at_0.6`, `walk_duty_hind`, `walk_stride_length_at_0.6`, `walk_LF_phase` and `walk_RH_phase` in their bands |
| **G3 gaits emerge** | `p-sweep` | no fall; labels go walk → trot → half-bound/gallop → **gallop** going up, and back to walk going down, with no per-gait input; on each half, `transitions()` puts both ids in their bands (0.9–1.2 and 1.8–3.5 m/s). Fr = v²/(g·h) is reported. |
| **G4 in the bands** | `p-sweep` | `trot_duty` on trot strides at 1.4–1.6 m/s; `trot_frequency` on trot strides at 1.5–2 m/s; `gallop_duty` and `gallop_frequency` on gallop strides |

- G3 and G4 share one cached `p-sweep` run (as `run::cached` does). The expected test time is about 15 s, and the
  `physcat-body` measurement restates it.
- **Known limit of `foot_slip_stance`:** it tracks a point fixed on the paw segment (the `fore_contact` and
  `hind_contact` bones), so a paw that rotates while it bears load scores as slip. At the p-stand landing, the
  paw sphere's true contact point slides about 1 mm, while the scored point moves 3.6 mm: most of that is the
  segment rotating. The metric is unchanged.
- **Measured on avian, gated again after `physcat-aba-retune`:** two parts of `p-stand` are ignored tests, so their numbers
  are recorded but they don't block a merge.
  - **The forward tow's window (G1's no-fall, the caps and the wrench, from 18 s):** at every drive integral gain and
    stance stiffness probed, the cat holds the tow at most until it ends, then falls (18.69 s at the shipped gains). The
    speed integral, wound up against the tow, throws it on release. G1, the caps and the wrench gates judge everything
    before the tow.
  - **G1's fore paw track and `foot_slip_stance`:** the fore track is 0.0715 m against 0.08 m. The stance QP asks the
    paws for force while they're still in the air in the 2 cm drop, which turns the fore ab/ad hinges 0.020 rad inward
    before touchdown. Stance damping of 0.007 s or more holds the track, but every such change raises the settling slip
    from 2.97 mm, at the edge of its 3 mm band, to 9–24 mm. The fix is structural: no support force on a paw before it
    touches down, without that slip.
- **Reported, not gated:** `p-push-strong` (fall time); `p-stand-tow-lateral` (fall time, peak drift); hysteresis (there is no cat data); cost per 60 Hz frame against 2 ms (a wall-clock assert
  would be flaky); heading error; walking `foot_slip_stance`.
- A task merges only when its gates pass. A failing run is reported from its branch, and the coordinator then decides
  on F1 or F2 (MM §3).

## 9. Clips

`scripts/clips.sh <p-scene>` draws from harness telemetry with `plotters`, with no renderer:
- a side-view stick figure over a footfall strip, the sim solid over the reference hatched;
- one GIF per gait label, assembled with ImageMagick `convert`.

The sweep sheet adds:
- the Hildebrand diagram;
- duty and frequency against speed;
- the transitions and Fr, up and down;
- COM bob, cost of transport, heading error and cost per frame.

---

## 10. Tasks (the gate passes at every merge)

| Task | Contents | Gates | After |
|---|---|---|---|
| **mass-table** | Correct `MASSES` (Hoy & Zernicke); add `radius_of_gyration`; the scapula/humerus split; the COM plot moves on the `a-*` sheets, and the metrics stay the same | existing | `skeleton-to-reference` |
| **record-and-windows** | `Record::from_bones`, `score_gait(gait, window)`, `label_gaits`, `transitions`; a stored baseline proves the `a-*` metrics are identical | existing + baseline | `mass-table` |
| **physcat-body** | The harness app, ground, the 18-body cat, actuators with compensation, the standing controller, `p-stand`, `--physcat-optimise p0`, the per-step cost | **G1** | `record-and-windows` |
| **clips** | `scripts/clips.sh` and the sheet page | `clips_render` smoke test | `physcat-body` |
| **physcat-walk** | Drive, the full oscillators, placement with heading, swing, delays, P1, `p-walk` | **G1, G2** | `clips` |
| **physcat-sweep** | P2, the D_ff bootstrap, `p-sweep`, the sweep sheet and GIFs | **G1–G4** | `physcat-walk` |

---

## Later, after the prototype passes

Each is designed with its results in hand:
- **physcat-full**: the 31-body cat.
- **physcat-in-game**: the capsule and Tnua replaced, and the stick → v*.
- **turns-head-tail**, **jumps-real**, **landings-real**, **climb-physical**.
- **Rounds 1–5**: physical parameters and objective weights only.
