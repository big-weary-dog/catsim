# catsim: the cat's motion model

> **Background research only.** [catsim-physcat-prototype.md](catsim-physcat-prototype.md) owns every prototype
> decision. Where the two differ, it wins. §4 ("Risks and the prototype", including "Prototype first") is
> superseded, and so is §5's task list. In §2.11 these rows are superseded: `walk_trot_transition`,
> `trot_gallop_transition`, `transition_hysteresis`, `inv_joint_gap`, `fall_count`, the `a-sweep` scene, and the
> Revision 2 table's entries about them.

16 Dec 2026. Design only: no catsim code was changed. This report replaces the motion half of M5 (from `gait-engine`
on). Read it with `docs/reference/cat-anatomy-dossier.md`, `assets/reference/cat-reference.json` and
`reports/catsim-feel-audit.md`. Code references are to catsim at `fde8b09`.

**Owner, 16 Dec:** "I think you're going about this the wrong way if you're just trying to approximate numbers, yeah?
we need the correct underlying models to simulate cat motion! Not just a reverse-fitting - yes?" And then: "i'd rather
have accurate physics rather than specific responsive play goals 🙂 cats manage pretty well as is!"

**Decision.** The cat becomes a **physically simulated, articulated body** in avian: rigid segments with real masses
and inertias, hinge joints driven by **muscle-like actuators**, and paws that make real contact with friction. A
**neural controller** drives it, the way a cat's spinal cord and brainstem do:
- one locomotor **drive** from the player's intent;
- a phase oscillator per leg, slowed by its own load;
- foot placement from the inverted pendulum;
- reflexes with real delays for posture, head and tail.

The templates (inverted pendulum, SLIP, the Froude law) are not imposed on the body. They are what the body should
**turn out to do**, so they become validation metrics. The reference data supplies physical parameters (segment
lengths, masses, muscle strength, ranges of motion) and is otherwise used only to validate. No joint curve, phase
offset, duty factor or stride law from the reference is ever an input.

**Order.** The riskiest claim is that gaits emerge from load-fed oscillators. It is tested first, on a **reduced
body** (a two-segment trunk and four three-segment legs, §4). The full articulated cat is built only if gaits emerge
there.

---

## Revision 2

Revised against `reports/catsim-motion-model-critique.md` (FAIL: 5 majors, 14 minors, 3 nits). Each finding is
fixed through the owner it names; none is answered by an exemption or a second copy.

| Finding | Fix | Where |
|---|---|---|
| **M1** `MoveState` / `Record.state` two answers | `MoveState` stays the one owner of the move phase (ground, air, climb). Only Walk/Trot/Gallop merge into one `Move` state. The gait label is a new `Record.gait` field, filled by one labelling pass over `metrics::footfalls`. `Record.state` stays "`MoveState`, by name", so `Airborne`, `Idle`, `Land` and `Crouch` keep their readers. | §1, §2.11, §5 |
| **M2** second mass owner | `telemetry::joints::MASSES` stays the one table. It is corrected from Hoy & Zernicke and gains a radius-of-gyration column. The body and `Skeleton::centre_of_mass` both read it. New task `mass-table`. | §2.2, §5 |
| **M3** second stance source | `metrics::footfalls` stays the one stance source; the classifier only labels its output. `footfalls` switches its input from paw height to recorded paw load once the body has contacts. It stays one function. | §2.11 |
| **M4** climb vs retiring Tnua | Climb keeps its owner (`climb.rs`) and drops Tnua. **Stage 1** (physcat-in-game): it steers the articulated trunk with a capped, logged assist force; the segments never leave dynamics, so momentum is handed over by the physics itself. **Stage 2** (new task `climb-physical`): claw grip constraints and limb actuators replace the assist. | §2.10, §5 |
| **M5** `reach.rs` breaks mid-sequence | physcat-in-game freezes the reach inputs as one const table holding today's values. jumps-real replaces the jump part with a measured envelope, landings-real the safe drop, climb-physical the climb height. Each fixes failing courses in the same PR. `courses-fit-jumps` is folded into those three. | §2.12, §5 |
| m1 oscillator phase | Stance is on [π, 2π), where Owaki's load term holds a loaded leg (near 3π/2 to 2π). σ is rescaled because N is per body weight here. | §2.4 |
| m2 motor is mass-normalised | Each step converts the wanted stiffness k (N·m/rad) to f = √(k·w_sum)/2π, and the damping likewise. A single-hinge test pins it. | §2.3 |
| m3 multi-axis joints | Every joint is a one-axis hinge. Multi-axis joints are split by real segments (four trunk segments, an atlas, a proximal carrier per limb), never massless dummies. The scapula glide is dropped. The count is restated: 31 bodies in the full body, 18 in the reduced. | §2.2 |
| m4 explicit ROM torque | ROM stops use `RevoluteJoint::angle_limit` with `limit_compliance`. No explicit stiff term is left. | §2.3 |
| m5, m6 fixed rate | One owner, `physcat::PHYSICS_HZ` = 240, inserted as `Time<Fixed>`. `RunOpts::capture` keeps frames at `CAPTURE_HZ` 60 and sets `fixed_hz` from it. `--fixed-hz` and `Rate::Split` are used as they are. R8's "N steps per frame" is gone. | §2.13 |
| m7 plumbing | New metric ids get rows in `cat-reference-gen.py` / the JSON and one `#[test]` each. The sweep scene joins `ALL`, and the transitions leave `NOT_SCORED`. `cot_curve` and `transition_hysteresis` get bands. The optimiser uses `analysis::run`'s own builder with rendering off. | §2.11, §4 |
| m8 feature outside gate | No cargo feature. `src/physcat/` is compiled and tested by the normal gate and reached from lab scenes. | §4 |
| m9 optimiser budget | `cmaes` crate. The P2 objective is stated. The budget is about 4 500 evaluations: hours on 8 cores for the reduced body and an overnight run for the full body, rescaled by the measured step cost. | §2.9 |
| m10 circular loops | D_ff starts at 0 and is iterated. Speed error enters in one place only, the drive D. | §2.4 |
| m11 two stance-end rules | The oscillator equation is the only phase rule. The event rules are gone, and so is the "φ = 2π search" rule. | §2.4 |
| m12 circular lean | No roll set-point. Lean emerges from placement and contact forces, and `turn_lean` stays a real validation. | §2.6 |
| m13 jump and ground inputs | Each input is mapped: survives physically, or goes. Step-ups and slopes get a terrain-aware swing and a test scene. The `.ron` files and tuning-panel entries are retired per task. | §2.7, §2.14 |
| m14 citations | Jump power is 157 W (KE only), or 224 W / 56 W/kg with PE. Cao & Poulakakis is *Bioinspir Biomim* 8:046007. Ekeberg & Pearson is doi:10.1152/jn.00065.2005. Hof is Hof, Gazendam & Sinke. The 1.5× cap is Katz 1939. σ is marked generic. Prochazka is a latency from contact, [D]. Preactivation is split (hip ~20 ms, ankle 60–80 ms, stepping; landing [E]). Owaki is marked weak evidence. Rahmati is 2025, J Physiol 603(2):447–487, a 3D 26-muscle model. Moment arms come from Burkholder & Nichols. Farley's 0.715 is confirmed. Halbertsma is marked unverified. | throughout, Sources |
| Simpler path | Adopted. P0–P2 and gate G3 run on the reduced body; the full body follows only if G3 passes (P3). | §4, §5 |
| n1 substeps | 240 Hz with 4 substeps (`SubstepCount(4)`), everywhere. | §2.1, R1 |
| n2 head metrics | `walk_head_vertical_pp` and `walk_head_pitch_pp`. | §2.6, §2.11 |
| n3 tail mapping | 4 physics segments → 8 display bones, 2 per segment, each taking half the segment's relative rotation. | §2.6 |

Caveats removed, as the critique proposed: the classifier-as-state rule (M1), "climb kept as is" (M4), the feature
flag (m8), and the circular lean check (m12). Also gone: the φ = 2π search rule and "in band is a goal" at P1 (§4
now has hard gates).

---

## 1. Concept map: each question and its one owner

"Body" means the articulated physical cat in avian. "Controller" means the new neural controller in `src/physcat/`,
which runs in `FixedUpdate` before physics.

| Question the motion answers | Its one owner in the new model | Replaces | Keeps |
|---|---|---|---|
| What the cat wants: direction, speed, posture, jump target | **Intent** (the "brain"): stick → desired velocity and heading; prowl → low-posture intent; jump → a target (§2.7). It sets goals, never motion. | `run.rs` speed caps, ramps and turn-rate caps; `jump.rs` charge-to-height | `input.rs`, `ViewYaw`, the one `stick_world` |
| Which move phase the cat is in | **`MoveState`**, kept as the one owner of phases: `Idle`, `Move`, `Prowl`, `Crouch`, `Airborne`, `Land`, `LedgeHang`, `ClimbUp`, `Vault`, `WallScramble`. They are set from physical facts: paw loads, contacts and climb decisions. | Walk/Trot/Gallop (merged into `Move`); `Roll` (a bad landing is physical) | Every phase reader: `climb.rs`, `camera_rig.rs`, `Record.state`, the metrics' `Airborne`/grounded/hover windows |
| Where the centre of mass goes next | **Body**: avian integrates gravity, contact and joint forces on real segment masses. Nothing sets the COM velocity, except climb's stage-1 assist (§2.10), which is logged and capped and goes in `climb-physical`. | The Tnua walk basis and float spring (`body.rs`); velocity writes in `run.rs`; `jump.rs` take-off velocity and gravity multipliers | avian, the world colliders |
| How much each segment weighs | **`telemetry::joints::MASSES`**, corrected from Hoy & Zernicke, with a radius-of-gyration column. The body and `Skeleton::centre_of_mass` both read it. | The estimates in it today | The table and its readers |
| How fast and in what gait | **Controller drive**: one scalar, like the cat's mesencephalic locomotor region. Walk, trot and gallop are **not chosen**. | Gait from speed thresholds with hysteresis; `GaitTuning` | — |
| When each paw lifts and lands | **Controller, per-leg phase oscillator** (§2.4). One equation is the only phase rule, and there is no inter-leg phase table. | The stride clock, `*_FEET` tables, swing-time and duty knobs (`gait.rs`) | — |
| Where the paw lands | **Controller, foot placement** (§2.5), from measured body state with a sensory delay and the terrain height at the target | `gait.rs` "half a stance ahead of the hip"; Tnua step height and slope limit | — |
| The swing path | **Body + controller**: low-stiffness swing actuators aimed at the placement target, with clearance over sensed terrain | Swing arcs and lift heights per gait | The closed-form two-bone IK maths, used to turn targets into set-points |
| Stance load, compression and push | **Body + controller**: stance actuators plus virtual forces on the trunk (height, pitch, propulsion from the drive), applied by Jacobian transpose. Compression, knee yield and the SLIP bounce **emerge**. | Pelvis drop and bob knobs, the knee-yield rule | — |
| What each joint does | **Muscle actuator per hinge** on an avian `RevoluteJoint` motor, with stiffness converted per step (§2.3); ROM through `angle_limit` | The ROM clamp in `solve.rs` step 5; joint-angle heuristics | `joint_rom` data (it sets the limits) |
| How the spine bends | **Body + controller**: four trunk segments, one hinge axis each, with passive stiffness and actuators | Cosine gallop flex, `*_flex_deg`, the k·ω bend | — |
| Lean, twist and bend in turns | **Body**: lean emerges from placement and lateral contact forces, with **no roll set-point**; heading drives twist and neck yaw | The `atan(v·ω/g)` lean, the k·ω bend | — |
| The head | **Controller, vestibulocollic reflex** with a delay | The level-head rule in `gait.rs` | — |
| The tail | **Body**: four light passive segments plus a counter-rotation reflex | `tail.rs` display springs | Tail posture goals as reflex set-points |
| The jump | **Intent + body** (§2.7) | Take-off velocity, charge-to-height, gravity multipliers, fall cap, air steer, coyote time | The press buffer, as an intent buffer; aim assist, as the target pick |
| The landing | **Controller preactivation + body** | Land/Roll/Stumble timers (`movement/landing.rs`), the touch-down pose (`pose/landing.rs`) | The `Landing` impact record; `Land` as a phase |
| Righting in a fall | **Controller + body**: Kane–Scher bend-and-twist on the trunk hinges | `right_body` writing the root rotation | — |
| Climbing | **`climb.rs`**, kept as the climb owner. Stage 1 steers the articulated trunk with an assist force; stage 2 is physical grip and pull (§2.10). | Its Tnua toggles; later its keyed paths | Sensing, decisions, the climb phases |
| What the cat can reach on a course | **`ReachLimits`** in `reach.rs`: frozen today's values, then a measured envelope, one move at a time (§2.12) | Reading `RunTuning`/`JumpTuning`/`LandingTuning` | `check_route`, `every_course_route_is_reachable` |
| The physics rate | **`physcat::PHYSICS_HZ`** = 240 (§2.13) | Bevy's default fixed rate; capture's one step per frame | `--fixed-hz`, `Rate::Split` |
| Paw contact (stance) | **`metrics::footfalls`**, the one stance source; its input becomes recorded paw load | — | `footfalls` and all its readers |
| Which gait it was | **Labelling pass over `footfalls`** → `Record.gait` | Gait names in `Record.state` | — |
| The final bones on screen | **Pose solve**: one new source copies segments onto display bones | The gait, air and landing sources; paw IK while walking | `solve.rs`, the skin, `PoseSet` |
| Camera | Unchanged; it follows the interpolated pelvis segment | — | `camera_rig.rs` |

---

## 2. The chosen model

### 2.1 Why a physical body, and what the evidence says about feasibility

**Accuracy.** Only an articulated body with mass in its limbs gets these right:
- the reaction torques of swinging legs;
- the momentum exchange in righting and with the tail;
- landing loads spread over real joints;
- the way a cat's posture *is* its compliance.

The hybrid (a SLIP point mass driving procedural limbs, §3.2) gets the centre of mass right and fakes everything else.

**Precedent.**
- Coros et al. 2011 ran a physically simulated dog in real time through walk, trot, canter, both gallops, jumps and
  get-ups. They used Jacobian-transpose virtual forces, IK-plus-PD swing legs, a flexible spine and velocity-based foot
  placement. Their gait timing came from a hand-made gait graph, and their parameters were optimised offline (hours).
  We keep their body and virtual forces and replace the gait graph with oscillators.
- Owaki & Ishiguro 2017 got walk → trot → gallop on a real quadruped by changing one parameter, the oscillator
  frequency, with coordination coming only from each leg's own load feedback. **This is weak evidence for a cat.** The
  robot weighed 2 kg and had a rigid body, 1-DOF crank legs, no spine and no knees. The reduced-body prototype (§4)
  tests whether it carries over.
- Shik, Severin & Orlovsky 1966: stronger brainstem stimulation moves a decerebrate cat from walk to trot to gallop.

**Feasibility in avian 0.8** (checked in its source):
- `RevoluteJoint` has one hinge axis and one `AngularMotor` (`revolute.rs:63,74`).
  `MotorModel::SpringDamper { frequency, damping_ratio }` is implicit and stable. It is **mass-normalised** over the
  two connected bodies (`revolute.rs:350-362`), so the controller converts physical stiffness to it every step (§2.3).
- `RevoluteJoint::angle_limit` with `limit_compliance` (`revolute.rs:65,72`) gives soft ROM stops inside the solver.
- `SphericalJoint` has no motor (`spherical.rs:50-60`). It is used only for the passive tail.
- Solver: XPBD substeps. We run **240 Hz fixed with 4 substeps** (`SubstepCount(4)`, about 1 kHz substepping).
  Macklin et al. 2019 show that small substeps beat iterations for stiff chains and high mass ratios (a ~20 g paw
  against a ~1 kg trunk segment).

**Budget.** The full body has 31 bodies and 30 joints at about 1 kHz substepping, roughly 30 k constraint solves per
second. That should be well under 1 ms per frame, but **the prototype measures it** (gate G5).

**What the owner relaxed.** Responsiveness is not a design driver. The cat has a cat's inertia and delays:
- spinal stretch reflex latency from paw contact 16–19 ms [D, dossier §5.2, Prochazka 1977];
- postural long-loop about 40–60 ms [E, after Ting & Macpherson 2004];
- visually guided change of plan about 100–150 ms [E].

### 2.2 The body

The segments follow `skeleton-to-reference`'s bone table (still running). The body is built from that table, never
from copied numbers. **Every joint is a one-axis hinge with one motor.** Where a real joint has two or three actuated
axes, it is split across real segments that carry real mass. Nothing is a massless dummy.

**Full body (31 bodies, 30 joints; 26 actuated hinges, 4 passive spherical):**

| Group | Bodies | Joints (one axis each) |
|---|---|---|
| Trunk (4) | pelvis (with sacrum), lumbar (L1–L7), caudal thorax (T9–T13), cranial thorax (T1–T8, ribs) | pelvis–lumbar **pitch** (lumbosacral flexion); lumbar–caudal thorax **yaw** (lateral bend); caudal–cranial thorax **roll** (thoracic twist) |
| Neck and head (3) | neck (C3–C7), atlas (C1–C2), head | cranial thorax–neck **pitch**; neck–atlas **yaw** (atlanto-axial rotation); atlas–head **pitch** (atlanto-occipital) |
| Forelimb ×2 (5 each) | scapula, shoulder carrier, humerus, radius+ulna, fore paw | thorax–scapula **pitch** (scapular rotation); scapula–carrier **ab/adduction**; carrier–humerus **flexion**; elbow; carpus |
| Hindlimb ×2 (5 each) | hip carrier, femur, tibia, tarsus+metatarsus, hind paw | pelvis–carrier **ab/adduction**; carrier–femur **flexion**; knee; ankle; MTP |
| Tail (4) | 4 segments | spherical, passive (swing/twist limits and compliance) |

- **Count:** 4 + 3 + 10 + 10 + 4 = 31 bodies, joined in a tree by 30 joints.
- **Carriers.** A carrier is the proximal part of the humerus or femur (the head and trochanters). It takes 25% of
  that bone's mass from `MASSES` [E]. The two hinges together make a universal joint, the same arrangement as the
  ab/ad and hip links of legged robots (Kim et al. 2019). Lateral foot placement needs the ab/adduction to be
  actuated.
- **Dropped simplifications, stated:** the scapula's glide along the ribs (about 1 cm) is left out, because a second
  joint between thorax and scapula would need a massless carrier. Lumbar flexion is one hinge, not one per vertebra. If
  `gallop_spine_pitch_pp` fails, the lumbar segment is split in two, with mass from `vertebrae.region_length_m`.

**Masses and inertias.** These come from **`telemetry::joints::MASSES`**, the one table, which the body and
`Skeleton::centre_of_mass` both read. Task `mass-table` (§5) does three things to it:
- replaces its estimates [E] with Hoy & Zernicke 1985's cat regressions (segment mass and radius of gyration from body
  mass and segment length) [M, to digitise];
- adds a `radius_of_gyration` column, which the body uses for inertia (as a cylinder about the segment's long axis);
- splits the trunk rows into the four segments above, in proportion to `vertebrae.region_length_m`, with the trunk
  taking the remainder after the limbs, head, neck and tail.

Further inputs and checks:
- Total mass 4.0 kg [M, `body.mass_kg`]; tail 2% [E, `tail.mass_fraction`].
- Fore/hind load split 58/42 [D, `body.fore_hind_load_split`] is a **check** on the result and is not tuned in. It is
  walking peak force, not a standing share; standing, the split is the body's centre of mass between its girdles.

**Reduced body for the prototype (18 bodies, 17 actuated hinges).** This follows the critique's simpler path:
- trunk: rear half and front half (the two trunk rows `MASSES` has today), joined by one lumbar **pitch** hinge. Head,
  neck and tail are fused onto the trunk halves, with their masses included;
- four tri-segmented legs (Fischer & Blickhan 2006):
  - fore: scapula, humerus, forearm with the paw sphere;
  - hind: femur, tibia, tarsometatarsus with the paw sphere;
- each leg has a carrier for ab/adduction: carrier + 3 segments, with 4 hinges.

The reduced body reads the same `MASSES` rows, summed over the fused parts. It is a sub-tree of the full body, not a
second body definition: the builder fuses chosen joints into fixed joints.

**Paws.** A sphere collider (fore 1.2 cm, hind 1.0 cm) with friction μ ≈ 1.0 [D, dossier §6]. The contact is
compliant, set so the pads compress 2–3 mm under body weight [E]. The trunk and head have convex colliders.

### 2.3 Muscles (one actuator per hinge)

For each hinge *j*, each fixed step:

```
wanted:   stiffness k_j (N·m/rad), damping c_j (N·m·s/rad), equilibrium θ_eq,j, torque cap τcap_j
convert:  w_sum   = n·(I_a⁻¹ + I_b⁻¹)·n        (the two bodies' world inverse inertias about the hinge axis n)
          f_j     = √(k_j · w_sum) / 2π         (avian SpringDamper frequency)
          ζ_j     = c_j · √(w_sum / k_j) / 2    (damping ratio)
motor:    SpringDamper { frequency: f_j, damping_ratio: ζ_j }, target_position θ_eq,j, max_torque τcap_j
cap:      τcap_j  = τmax_j · f_L(θ_j) · f_V(θ̇_j)
          τmax_j  = Σ_muscles σ_spec · PCSA_m · r_m
          f_V(ω)  = (ω_max − ω)/(ω_max + G·ω) when shortening; rising to 1.5 when lengthening
          f_L(θ)  = exp(−((θ − θ_opt)/w)²)
stops:    angle_limit (θ_lo, θ_hi) from joint_rom, with limit_compliance (soft stop in the solver)
reflexes: folded into θ_eq and k (delayed, §2.4)
```

- **Stiffness conversion.** avian's motor divides by `w_sum`, the local inverse inertia, so a fixed frequency would
  give a stiffness set by the segment inertias and not by the muscle. Converting each step makes k the controller's
  physical quantity (co-activation). The test `motor_stiffness_is_physical` pins this: a single hinge between two
  bodies of known inertia, deflected and released, must show a restoring torque of k·Δθ within 5% and a damping ratio
  within 10%. If the implicit motor misbehaves at our step, the fallback is `MotorModel::ForceBased` (`motor.rs:54`),
  checked by the same test.
- **Strength.**
  - Sacks & Roy 1982 give PCSA and fibre lengths (24 cat hind-limb muscles) [M].
  - **Moment arms** come from Burkholder & Nichols 2004 [M, to tabulate]; Sacks & Roy give none.
  - The forelimb comes from Rahmati et al. 2025, a 3D model with 26 muscles [M].
  - σ_spec ≈ 22.5 N/cm² is a **generic mammalian value** [E]. Cat tibialis anterior motor units measure 23.5 (fast)
    and 17.2 (slow) N/cm².
- **f_V.** The hyperbola is Hill 1938, with G ≈ 4. The 1.5× lengthening plateau is **Katz 1939** and the usual
  modelling convention; it is not Hill.
- **Tendon.** A series-elastic tendon on the ankle and MTP extensors moves the set-point through a first-order filter
  whose stiffness is the tendon's. Stiffness comes from Prilutsky 1996's energy shares [M → D].
- **Biarticular coupling.** Gastrocnemius couples knee and ankle as a spring term in both set-points, so the Z-fold
  pantograph (Fischer & Blickhan 2006) comes from mechanics.
- **ROM** is a physical stop in the solver. There is no explicit stiff torque anywhere.

### 2.4 The controller: drive, oscillators, reflexes

**Oscillator.** Leg *i* has a phase φᵢ ∈ [0, 2π): **swing on [0, π), stance on [π, 2π)**.

```
φ̇ᵢ = ω(D) − σ̂ · ω₀ · n̂ᵢ(t − δ_s) · cos φᵢ          (Owaki & Ishiguro 2017, with load per body weight)

ω(D)  intrinsic rate, rising with the drive D
n̂ᵢ    load on paw i: normal contact force / (m·g)
σ̂     dimensionless load gain; ω₀ a fixed reference rate, so σ̂·ω₀ has units of 1/s
δ_s   sensory delay, 20 ms
```

- **Why stance is [π, 2π).** In stance, cos φ goes from −1 at π, through 0 at 3π/2, to +1 at 2π. From π to 3π/2 load
  speeds the phase up. Past 3π/2 it slows it, and a loaded leg is held where ω = σ̂ω₀n̂ cos φ, inside (3π/2, 2π). Only
  unloading (n̂ falls as the other legs take the weight) releases it into swing. This is Owaki's convention ("modulates
  the phase toward 3π/2").
- **σ rescaled.** Owaki's Nᵢ is in newtons on a 2 kg robot. Ours is per body weight, so the starting gain is Owaki's
  σ·(m_robot·g)/ω₀ and the optimiser takes it from there.
- **The equation is the only phase rule.** There are no event overrides and no search rule.
  - Touch-down: a paw that meets the ground late in swing (φ in (π/2, π)) has cos φ < 0, so its load **speeds** the
    phase into stance. The equation handles early contact.
  - Lift-off: unloading lets ω carry the phase past 2π.
  - Ekeberg & Pearson's stance-end rules (hip extension, unloading; they also found ankle load alone stable) are
    **validation**: the hip angle at lift-off is reported. If G3 shows legs held in stance far behind the hip, the
    structural fix is a hip-angle term **in the same equation**, not an event.
- **Coupling.** None between legs by default; load feedback through the body coordinates them. Fallback F1 adds weak
  left–right anti-phase coupling within each girdle (Righetti & Ijspeert 2008), as a single gain.

**Drive: speed error enters in one place only.**

```
D = D_ff(v*) + K_p·(v* − v) + K_i·∫(v* − v) dt
```

- D sets: ω(D); the propulsive virtual force `F_x = D·F̂_push` (shared over stance legs and limited by the friction
  cone); and swing flexor activation. **No other loop reads the speed error.** The `m·K_a·(v*−v)` term of revision 1
  is gone.
- **Bootstrap of D_ff.** Iteration 0 runs with D_ff ≡ 0, so the PI loop alone holds speed. After each P2 optimisation,
  D_ff is refitted as the model's own steady-state D at each speed (a monotone table), and the optimiser runs again
  from the previous gains. It stops when the table moves less than 5% (3 iterations at most). The table is the
  model's own and never comes from the reference.

**Stance (virtual model control).** Pratt et al. 2001; Coros et al. 2011. Virtual forces on the trunk are shared over
the stance legs and turned into set-point shifts, `τ = Jᵀ F`:
- height `F_h = k_h·(h* − h) − d_h·ḣ`, where h* is measured from the mean stance-paw height (so it follows slopes) and
  set from posture intent (prowl ×0.7);
- pitch;
- propulsion from D, as above;
- **no roll term** (§2.6).

**Swing.** The placement target becomes set-points through closed-form IK, with low swing stiffness. The swing apex
clears the terrain height sampled along the path (§2.14).

**Delays.** Every feedback path reads delayed state: 20 ms spinal, 50 ms postural, 120 ms intent (as Geijtenbeek 2013
did). Extensor preactivation before predicted contact follows the dossier's figures for **ordinary stepping** (§3):
hip about 20 ms, ankle extensors 60–80 ms.

### 2.5 Foot placement (Raibert, capture point, centrifugal)

As in Kim et al. 2019 (MIT Mini Cheetah, eqs. 12–15):

```
r_i = p_hip,i + (T_st/2)·v + k·(v − v*) + ½·√(h/g)·(v × ω*)
```

- `T_st` is the leg's current stance duration, from its oscillator.
- `k` is velocity feedback.
- The last term is the centrifugal correction in turns.
- The target's height is the terrain under it, from a ray cast down (§2.14).

Under a lateral or backward push, `k` gives way to the capture-point step `ξ = x + ẋ/ω₀`, with ω₀ = √(g/h) (Pratt et
al. 2006; Hof, Gazendam & Sinke 2005). The paw goes at or beyond ξ. Lateral targets are reached through the actuated
ab/adduction. The narrow track (2.5–3.5 cm) should **emerge**; `walk_step_width` validates it.

### 2.6 Spine, turns, head and tail

**Gallop spine.**
- Passive stiffness and damping on the trunk hinges, plus actuators driven by the pitch virtual force and the hind
  push.
- The pitch stiffness `k_s = I_rel·(2π·3 Hz)²` sets the trunk pitch mode near 3 Hz. This is the elastic-spine
  hypothesis (Alexander 1988; Folkertsma et al. 2012; Cao & Poulakakis 2013).
- If the gallop frequency comes out near that mode, flexion and the hindquarter bob emerge
  (`gallop_spine_pitch_pp`, `gallop_com_bob_pp`).

**Turns.**
- The heading loop applies yaw through the stance legs' lateral virtual forces. Twist and neck-yaw actuators turn the
  front first, and the rear follows through the twist spring.
- **There is no roll set-point.** Lean emerges from where the paws are placed (the centrifugal term) and the lateral
  contact forces that turn the COM. Roll is held only by the support polygon and capture-point stepping.
- `turn_lean` (tan θ = a_lat/g, from the body's measured lateral acceleration) is therefore a **real validation**.
- Lateral bend stays within 5° per joint (`spine_lateral_per_joint`).

**Head.** A vestibulocollic reflex: neck torques track a world-frame head pitch of 10–30° nose-down and damp head
height. The set-point is a posture goal from intent. The residual motion is checked by `walk_head_vertical_pp`
(15 mm) and `walk_head_pitch_pp` (3°), against 22–29 mm at the withers (Zubair 2016).

**Tail.**
- Four passive spherical segments at 2% of body mass, with a counter-rotation reflex against trunk roll and yaw rate
  (Walker 1998). Its momentum exchange with the body is automatic (Libby et al. 2012).
- **Display mapping:** 4 physics segments drive the 8 display tail bones (`pose/tail.rs`). Segment *k* drives bones
  2k and 2k+1, and each bone takes half of the segment's rotation relative to the previous segment (slerp 0.5). The
  displayed tip then lands on the physics tip.
- Check: `a-righting` with the tail's mass set to 0 should barely change (tailless cats right well, dossier §5.3).

### 2.7 Jump

**What the player's inputs become.** Each of today's inputs (`movement/jump.rs:1-24`) is mapped to what a cat
physically does, or dropped:

| Today | Physically | Survives? |
|---|---|---|
| Hold to charge | Holding jump lowers the virtual height set-point (the crouch), deeper the longer it is held, down to the crouch the ROM allows | **Yes**: hold time sets crouch depth, and depth sets take-off speed through the muscles |
| Tap for a hop | A release with no crouch launches from standing height; the shallow push gives a small hop | **Yes**, emergent |
| Run-leap at a gallop | A press while moving launches at the next hind stance, without a crouch, keeping the speed the body has | **Yes**, delayed to the next hind stance as in a cat |
| Press buffer (`buffer_time_s`) | The intent keeps the press until the next stance | **Yes**, as an intent buffer |
| Coyote time | A cat cannot push off air | **No**: deleted |
| Air steer | A cat cannot steer in flight, only re-pose | **No**: deleted |
| Gravity multipliers, fall cap | — | **No**: plain gravity |
| Aim assist | The cat looks at its target before it jumps | **Yes, as the target pick** (below); no correction after take-off |

**Target pick (the intent).** At release, the intent traces arcs in the stick's direction (or the facing, with no
stick). It uses the take-off speeds the current crouch can give, read from the measured jump envelope (§2.12), and
picks the nearest platform top the arc reaches within `aim_assist_radius_m`. With no reachable top, the target is the
flat point at the reach of that speed. This is the one target answer; the existing arc trace moves into it.

**Launch.**
1. Solve the ballistic arc to the target for the least-speed take-off velocity `v₀`, capped by the envelope.
2. Crouch by the virtual height set-point; the paws stay planted physically.
3. Fully activate the hip, knee and ankle extensors, with the forelimbs pushing the front up first. The
   proximal-to-distal order should **emerge** (Pandy, Zajac, Sim & Levine 1990).
4. Flight is gravity only.

**Expectation, derived and not tuned.**
- At 3.4 m/s the kinetic energy is ½·4·3.4² = 23 J. Over a ~150 ms launch that is **157 W (39 W/kg)** from kinetic
  energy alone.
- Adding the 9.8 J potential-energy gain of the ~0.25 m push gives **224 W (56 W/kg)**. The mean ground force is
  (23 + 9.8) J / 0.25 m ≈ 130 N ≈ 3.3 body weights.
- The dossier gives about 50 W/kg and 3.3 BW [D, Zajac 1981].

Take-off speed (2.9–4.1 m/s) and launch time (~150 ms) are **predictions** from the measured strengths.

### 2.8 Landing and righting

**Landing.**
- From the predicted time and speed of impact, the controller sets extensor stiffness and damping before contact,
  with the forelimbs reaching.
- **Preactivation lead [E].** The dossier's 50–80 ms (§5.2) is for ordinary stepping, not drop landings. We start
  from the stepping figures (ankle extensors 60–80 ms) and report the lead as an [E] input to be checked against
  landing EMG if a source is found.
- The rest is physics: fore paws first, the elbow taking most of the energy, spine flexion, the hind paws 17–60 ms
  later.
- **`Land` stays a phase.** It runs from first touch-down until the COM's vertical speed is under 0.05 m/s with at
  least three paws loaded [E]; it is a physical condition, not a timer. `Roll` and `Stumble` go: a bad landing tumbles
  physically, and the get-up is a controller goal (Coros 2011).

**Righting** (Kane & Scher 1969; Montgomery 1993).
- The controller bends at the lumbar pitch and yaw hinges, rotates the bend direction, and counter-twists front and
  rear through the thoracic roll hinge.
- Front limbs tucked and hind limbs extended give "tuck and turn", then the halves swap.
- avian conserves angular momentum, so any cheat shows as a failure to turn.
- Checked by `righting_front_before_rear` (72–94 ms) and `righting_total` (0.25–0.33 s).

### 2.9 Parameters and the optimiser

| Parameter | Value | Source |
|---|---|---|
| Segment lengths, rest angles | bone table | `skeleton-to-reference` [M] |
| Body mass | 4.0 kg | `body.mass_kg` [M] |
| Segment masses, radii of gyration | `MASSES` | Hoy & Zernicke 1985 [M, to digitise]; trunk split by vertebral region length [D] |
| Carrier share of its bone | 25% | [E] |
| Tail mass | 2% | `tail.mass_fraction` [E] |
| ROM limits | per joint | `joint_rom` [M] |
| τmax | Σ σ·PCSA·r | PCSA: Sacks & Roy 1982 [M]; moment arms: Burkholder & Nichols 2004 [M]; fore: Rahmati et al. 2025 [M]; σ 22.5 N/cm² [E, generic mammalian] |
| f_V | ω_max from fibre length; G ≈ 4; 1.5 lengthening | Sacks & Roy fibre lengths [M]; Hill 1938; Katz 1939 |
| Tendon stiffness | per tendon | Prilutsky 1996 [M → D] |
| Spine pitch stiffness | `I_rel·(2π·3 Hz)²` | hypothesis (elastic spine) |
| Paw friction μ | ≈ 1.0 | dossier §6 [D] |
| Delays | 20 / 50 / 120 ms | Prochazka 1977 contact latency [D]; others [E] |
| Preactivation | hip ~20 ms, ankle 60–80 ms (stepping) | dossier §3 [D]; landing lead [E] |
| Posture goals | head 10–30° down; prowl ×0.7 | Zubair 2016 [M]; Trank 1996 [M] |
| Controller gains (σ̂, K_p, K_i, k, virtual-force gains, swing stiffness, co-activation) | optimised | CMA-ES, below |

**Optimiser.** The `cmaes` crate (catsim `AGENTS.md`: use what exists), in a headless tool
`cargo run --bin physcat-opt`. It builds its app with `analysis::run`'s own builder, with rendering off, so there is
one app builder. Gains are written to `assets/tuning/physcat_gains.ron`. That file says in its header that only the
optimiser writes it, and it is not registered in the tuning panel.

**Objectives: no reference metric appears in either.**
- **P1** (walk, intent 0.6 m/s, 20 s on the flat): J₁ = w_v·mean‖v − v*‖² + w_h·mean(heading error²) + w_e·CoT +
  w_g·mean(head angular speed²) + w_s·slip distance + a fall penalty (a fall ends the rollout and adds a constant
  plus the time remaining).
- **P2** (the whole sweep, §4): J₂ = Σ over holds of J₁'s terms at that hold's v*, with **one gain set** for all
  holds. The weights are fixed before the first run and reported. They change only in a round, with a reason (§5).

**Budget: realistic.**
- With about 40 gains, CMA-ES's default population is λ = 4 + ⌊3 ln 40⌋ = 15. About 300 generations is about
  **4 500 evaluations** per optimisation, and P2 runs up to 3 D_ff iterations.
- A sweep rollout is 44 holds × 2.5 s = 110 s of game time = 26 400 steps at 240 Hz.
- Reduced body, at an assumed ~0.15 ms per step: 4 s per rollout, 5 h on one core, **about 40 min on 8 cores**.
- Full body, at ~0.5 ms per step: 13 s per rollout, 16 h on one core, **about 2 h on 8 cores**, per iteration.
- P1 warm-starts P2. These figures scale with the per-step cost that P0 measures, and the prototype report restates
  them from the measurement. Coros 2011 and Geijtenbeek 2013 report hours too.

### 2.10 Climbing (M4)

`climb.rs` stays the **one climb owner**: sensing (`find_ledge`), decisions, and the `LedgeHang`, `ClimbUp`, `Vault`
and `WallScramble` phases in `MoveState`. Tnua goes, so its `TnuaToggle` lines (`climb.rs:37,499,606,703-731`) go.
There are two stages.

**Stage 1 (in physcat-in-game): an assist force on the articulated trunk.**
- The climb's centre is the COM from `MASSES` (it replaces `CatBody::centre`). Sensing casts from it.
- In a climb phase, `climb.rs` applies a PD force on the pelvis and cranial thorax toward its keyed path:
  `F = m_total·(K_p·(p_path − p_com) + K_d·(v_path − v_com))`, capped at 3 body weights [E]. This replaces the root
  `LinearVelocity` write.
- The limbs **stay dynamic** throughout. Their actuator set-points come from `pose/climb`'s shapes (the climb pose
  becomes set-points, not display bones), so paws reach, hook and push under muscle limits.
- **Momentum handover:** no segment ever switches to kinematic, so there is no mid-stride switch and nothing to hand
  back. Exit speed (`pull_up_exit_speed_mps`, the wall kick) is the path's last velocity, which the assist reaches
  before it releases. The body keeps what it has.
- The assist's force and work are recorded in telemetry (`Record.body`), so its share of the climb is measurable. It
  is the one remaining non-muscle force, and it is named as such.

**Stage 2 (new task `climb-physical`, after landings-real): the assist is deleted.**
- **Claws.** A fore paw that touches a ledge edge or a wall while in a climb phase is held by an avian
  `SphericalJoint` to the surface (the claws), with a break force of claw strength [E, to source]. Releasing it is a
  controller decision.
- **Hang and pull-up.** Forelimb and trunk actuators pull and the hind paws scrabble with wall friction μ_claw [E].
  Whether a pull-up succeeds becomes a prediction from strength.
- **Wall scramble.** Paws step on the wall with claw grip; the drive and the oscillators run with gravity along the
  wall. The kick is a hind-extensor push.
- **Vault** becomes a run-leap at a target over or onto the obstacle (§2.7); its keyed arc goes.
- `ClimbTuning`'s path knobs go. Sensing and decision knobs stay. The reach climb height becomes measured (§2.12).

### 2.11 Telemetry and analysis (M1, M3, m7)

- **`Record.state`** stays "`MoveState`, by name". Its readers keep working: `Airborne` windows for jumps and
  righting; `Idle`/`Land`/`Crouch` for grounded and hover. `grounded()` and `hover_state()` replace
  `Walk|Trot|Gallop` with `Move`.
- **`Record.gait: Option<String>`** is new. It is filled by one function, `metrics::label_gaits(&mut [Record])`, which
  runs `metrics::footfalls` and labels the strides by Hildebrand's diagram (duty factor and phase offsets: walk, trot,
  pace, half-bound, gallop). It is called wherever a recording is finished: before `score`, and by capture's telemetry
  writer before it writes the JSON. The gait windows (`gait_state`, `metrics.rs:391-404,682`) key on `Record.gait`.
  This lands in physcat-reduced, so from then on no metric reads a gait out of `state`.
- **One stance source.** `footfalls` stays the only stance detector. The capsule cat has no paw contacts, so it reads
  paw height and speed as today. In physcat-in-game, `PawRecord` gains `load` (normal contact force / body weight),
  and `footfalls` switches its input to `load > 0.02` [E]. The controller senses the same avian contact force.
- **New metric ids.** Each gets a row in `docs/reference/cat-reference-gen.py` (and so in the JSON, with a band and a
  source) and one `#[test]` in `analysis/checks`, as `every_metric_is_checked` requires:

| Id | Band | Source |
|---|---|---|
| `walk_trot_transition` (leaves `NOT_SCORED`) | the band in `cat-reference.json` (0.9–1.2 m/s, the one owner) | cat-reference-gen.py |
| `trot_gallop_transition` (leaves `NOT_SCORED`) | 1.8–3.5 m/s; Fr 1.4–5 | dossier |
| `transition_hysteresis` | up-sweep transition speed minus down-sweep, 0 < Δv ≤ 0.4 m/s, for walk–trot | [E] after Aoi et al. 2013 (hysteresis present in quadrupeds; no cat value) |
| `cot_curve` | number of gaits (of walk, trot, gallop) whose minimum mechanical cost of transport lies inside their own speed range, not at an edge: ≥ 2 | [E] after Hoyt & Taylor 1981 (horses) |
| `trot_leg_stiffness` | k̂ = kL/(mg) 7–15, around Farley's 0.715·M^0.67 kN/m ≈ 1.8 kN/m at 4 kg | Farley et al. 1993 (prefactor via Lee & Meek 2005) |
| `walk_peak_grf_fore`, `walk_peak_grf_hind` | 48–58% and 38–43% BW | dossier |
| `inv_joint_gap` | < 1 mm | invariant |
| `fall_count` | 0 | invariant |
| `assist_work_share` (climb stage 1) | reported; band ≤ 1.0 until climb-physical, then the id is removed | invariant |
| `step_slope_falls` | 0 | invariant (§2.14) |

- **The sweep scene `a-sweep`** joins `ALL` and `cargo test`. It ramps 0.2 → 4.5 → 0.2 m/s in 0.2 m/s holds of 2.5 s
  (110 s of game time). The transitions and the hysteresis are scored from it. Its run time is measured in
  physcat-in-game and reported.

### 2.12 Course reach (M5)

`ReachLimits` stays the one reach answer. Its inputs change owner one move at a time, and `every_course_route_is_reachable`
passes at every merge:

1. **physcat-in-game** deletes `RunTuning`, so `ReachLimits::load` can no longer read it. Its inputs become one const,
   `reach::ENVELOPE`, holding **today's shipped values** frozen (stand height 0.2, max height 0.86, max reach 1.7,
   run-leap height and speed, safe drop, the climb heights). It is labelled "frozen from tuning at `fde8b09`; replaced
   by measurement in jumps-real, landings-real and climb-physical". `shipped_limits` keeps pinning the limits. The
   retune test (`reach.rs:414`, "tuned climb moves the check") is deleted with the tuning it tested.
2. **jumps-real** replaces the jump fields of `ENVELOPE` with a table **measured in the sim**: reach against rise, for
   standing and running jumps. The table is generated by a headless jump sweep and written to `assets/reach/jump.ron`
   by that tool only. The same PR fixes any course hop that then fails (moving boxes, or routing through a box in
   between). The jump's target pick (§2.7) reads the same table.
3. **landings-real** replaces `safe_drop_m` with the measured deepest drop that lands without a fall, and fixes courses
   the same way.
4. **climb-physical** replaces the climb height with the measured highest climbable top.

`courses-fit-jumps` is folded into these three tasks.

### 2.13 The physics rate (m5, m6, n1)

- **Owner:** `physcat::PHYSICS_HZ: f64 = 240.0`. The physcat plugin inserts `Time::<Fixed>::from_hz(PHYSICS_HZ)` and
  `SubstepCount(4)`. Nothing else sets a fixed rate. `main.rs` sets none today, so Bevy's 64 Hz default applies.
- **Checks.** `RunOpts::capture` keeps frames at `CAPTURE_HZ` (60) and sets `fixed_hz: PHYSICS_HZ`, so there are 4
  physics steps per frame. `--fixed-hz` (`capture.rs:16-18`) keeps working as the override. `Rate::Split` keeps its
  144 Hz frames, and `SPLIT_FIXED_HZ` becomes `PHYSICS_HZ`; it still tests frames and physics at different rates.
- **Other `FixedUpdate` systems** (`movement/*`, `pose/landing.rs`, telemetry `Fixed` records) run at 240 Hz from
  physcat-in-game. The movement systems that remain (climb, intent) use `dt`. Telemetry records every fixed step, so
  files grow 4× and footfall timing gets 4.2 ms resolution. All `a-*` scenes are re-baselined in that task.
- **Prototype.** The p-scenes (§4) run at `PHYSICS_HZ` from the start, through the same `RunOpts`.

### 2.14 Step-ups, slopes and the retired tuning (m13)

- **Steps and slopes.** Tnua's `step_height_m` and `max_slope_deg` go with it. Physically:
  - the swing target's height is the terrain under it (a ray cast down at the target);
  - the swing apex clears the highest terrain sampled along the swing path by a clearance [E, 1 cm];
  - the height set-point follows the mean stance-paw height, so slopes tilt the support and the trunk follows;
  - a rise a swing cannot clear is a jump or climb, judged by the reach check.
- **New scene `a-step-slope`**: steps of 2, 4 and 6 cm and ramps of 10° and 20° at walk and trot speed. Checked by
  `step_slope_falls` = 0. Courses whose routes rely on Tnua step-ups show up in `every_course_route_is_reachable`
  once the reach envelope is measured.
- **Retired with their code, each in the task that deletes the code:**

| File | Retired in |
|---|---|
| `assets/tuning/run.ron`, `gait.ron` and their presets | physcat-in-game |
| `tail.ron` | turns-head-tail |
| `jump.ron`, `air_pose.ron` | jumps-real |
| `landing.ron`, `landing_pose.ron` | landings-real |
| `climb.ron` path knobs | climb-physical (sensing knobs stay) |
| `camera.ron` | stays |

  The tuning panel registrations go in the same PRs.

### 2.15 What emerges, and what validates it

| Emerges from the model | Reference | Metric |
|---|---|---|
| Walk → trot transition, Froude number | `cat-reference.json` band (0.9–1.2 m/s) | `walk_trot_transition` |
| Trot → gallop transition | 1.8–3.5 m/s; Fr ≈ 2.65 typical | `trot_gallop_transition` |
| Hysteresis | Aoi et al. 2013 | `transition_hysteresis` |
| Duty factor against speed, fore > hind | Halbertsma 1983: DF = 0.89 − 0.173·f (hind), 0.943 − 0.172·f (fore) — **unverified** (full text not reached; taken from the dossier) | `walk_duty_*`, `trot_duty`, `gallop_duty` |
| Stride frequency and length | f = 1.85·v^0.59, L = 0.54·v^0.41 — **unverified**, as above | `walk_frequency_at_0.6`, `walk_stride_length_at_0.6`, `trot_frequency`, `gallop_frequency` |
| Phase offsets | LF 0.20, RH 0.50; trot diagonal sync; gallop hind 11% / fore 25% | `walk_LF_phase`, `walk_RH_phase`, `trot_diagonal_sync`, `gallop_*_sep`, `halfbound_hind_sep` |
| Swing time | 0.18–0.35 s | `walk_swing_s` |
| COM bob | 10–20 mm; ~60 mm | `walk_com_bob_pp`, `gallop_com_bob_pp` |
| Leg stiffness | Farley 1993 | `trot_leg_stiffness` |
| Peak vertical force | 48–58% / 38–43% BW | `walk_peak_grf_*` |
| Joint-angle curves | `gaits.walk.joint_curves` | `curve_walk_<joint>` |
| Head residual motion | 15 mm, 3° | `walk_head_vertical_pp`, `walk_head_pitch_pp` |
| Lean in turns | tan θ = a_lat/g | `turn_lean` |
| Take-off speed, launch time | 2.9–4.1 m/s; ~150 ms | `jump_takeoff_speed`, `jump_launch_duration` |
| Landings, righting | Wu 2019, Wang 2019; 72–94 ms, 0.25–0.33 s | `landing_*`, `righting_*` |
| Cost of transport | Hoyt & Taylor 1981 | `cot_curve` |

---

## 3. Rejected alternatives

1. **Reference curves played back on a stride clock with IK** (M5's old `gait-engine` plan). This is curve fitting:
   it can pass every metric and still be wrong off the measured conditions, and none of it is mechanics.
2. **A hybrid: a SLIP or single-rigid-body COM driving procedural limbs.** Rejected on accuracy: massless limbs fake
   swing reactions, the limbs' part in righting and the joint loads in landing; SLIP is a *template* (Full &
   Koditschek 1999), not a driver. It stays as **fallback F2** if the reduced body fails on feasibility.
3. **Whole-body MPC + WBC** (Di Carlo 2018; Kim 2019). It assumes massless legs, needs an in-game QP solver and
   optimises robot criteria. We borrow only its foot-placement law and its ab/ad + hip link layout.
4. **Deep RL imitation** (Peng 2018, 2020). This is the reverse fitting the owner rejected. It needs mocap and GPU
   training, and gives an opaque policy.
5. **A full muscle-level musculoskeletal model** (Geijtenbeek 2013). Muscle routing is a research project. We use
   joint-level torque generators with Hill caps, and routing is the upgrade path.
6. **A coupled-oscillator matrix per gait** (Golubitsky 1999; Righetti & Ijspeert 2008). The offsets would be designed
   in. Only weak girdle coupling survives, as **F1**.
7. **Ekeberg & Pearson's event rules as a second phase owner.** They would give stance two end rules. They become
   validation (§2.4).
8. **Keeping Tnua**, even for climbing only. It floats a capsule, which removed the suspension and compression (audit
   §2), and it would leave two body models. It is retired, and climbing moves onto the articulated body (§2.10).
9. **Kinematic segments during climbs** (revision 1's R7). Switching ~30 dynamic segments to kinematic mid-gallop and
   back needs a momentum handover that physics would not give. The assist force keeps everything dynamic.

---

## 4. Risks and the prototype

| # | Risk | Mitigation |
|---|---|---|
| R1 | **Solver stability**: 20 g paws against a ~1 kg trunk; stiff contacts; joints drifting apart under landing loads | 240 Hz with 4 substeps (Macklin 2019); all stiff terms implicit (motors, `angle_limit` with `limit_compliance`); explicit torques only for the weak tail reflex; carriers hold real mass. `inv_joint_gap` < 1 mm. |
| R2 | **The cat falls over** | Gains optimised against falls; capture-point stepping; get-up. `fall_count` = 0. |
| R3 | **Gaits don't emerge.** Owaki's robot (2 kg, rigid body, crank legs, no knees or spine) is weak evidence for a cat. | The reduced body tests this first, at a fraction of the build. If it fails: F1, then F2. |
| R4 | **Tuning effort**: about 40 gains | `cmaes`; budget stated in §2.9 (hours). Rounds change physical parameters or objective weights, never gains by hand. |
| R5 | **Performance** | G5: physics + control ≤ 2 ms per 60 Hz frame (4 steps), headless. |
| R6 | **Determinism** for telemetry diffs | Fixed rate. P0 runs `p-stand` twice and compares the telemetry byte for byte; if the runs differ, avian's `enhanced-determinism` is turned on in the same task. |
| R7 | **Climbing** | Stage 1 assist (logged as `assist_work_share`), stage 2 physical (§2.10). |
| R8 | **Gate cost**: 240 Hz physics plus a 110 s sweep in `cargo test` | Measured in physcat-in-game and reported. |
| R9 | **Game feel**: real inertia and delays | Accepted by the owner. Fixes are physical (strength, posture, the intent's planning), never a velocity write. |
| R10 | **Course reach** | §2.12: frozen, then measured per move, with courses fixed in the same PR. |
| R11 | **Skeleton dependency** | The prototype starts after `skeleton-to-reference` and `mass-table` merge. |

### Prototype first: the reduced body

**In the gate, no feature flag.** `src/physcat/` is a normal module, compiled by `cargo clippy --all-targets` and
tested by `cargo test`. The game's plugins do not add it. It is reached through lab scenes: a lab scene gets a
`body: Capsule | Reduced | Full` field (default `Capsule`), and the p-scenes set it. The p-scenes join `ALL` (the
`all_is_every_lab_scene` test requires it). The physcat segments drive the existing display bones, so the `Recorder`
and `metrics::score` measure them.

The capsule and physcat bodies coexist only between physcat-reduced and physcat-in-game, chosen per scene. The
`body` field and the capsule are deleted in physcat-in-game.

| Step | Scene | Gate (pass/fail, as `#[test]`s unless noted) |
|---|---|---|
| **P0 stand** | `p-stand`: 10 s standing, then lateral and rear pushes of 0.5 m/s Δv | **G1**: `fall_count` 0; paws stay planted; pelvis height within 1 cm of rest. **G5**: ≤ 2 ms per 60 Hz frame (reported on the sheet; the test asserts ≤ 4 ms so a slow CI machine doesn't fail it). `inv_joint_gap` < 1 mm. Determinism (R6). `motor_stiffness_is_physical`. |
| **P1 walk** | `p-walk`: intent 0.6 m/s for 20 m; P1 objective | **G2**: walks 20 m without falling. `walk_frequency_at_0.6`, `walk_duty_hind` and `walk_stride_length_at_0.6` in band. |
| **P2 sweep** (the core test) | `p-sweep`: 0.2 → 4.5 → 0.2 m/s, one gain set; P2 objective; D_ff iterated | **G3** (decided by the coordinator from the sheet, not a `cargo test` assert, because a failing G3 means changing the model, not the code): labels go from lateral-sequence walk to trot to half-bound or gallop with **no** per-gait input; transitions within Fr 0.3–0.7 and 1.4–5. **G4**: duty factor and frequency inside the bands at three or more speeds. `fall_count` 0. |

**Then the full body (P3).** Build the 31-body cat (§2.2) and re-run P0–P2 on it. G1–G5 must hold again, plus
`righting_*` on a physcat `p-righting`. The full body goes in game only if it passes. If it fails where the reduced
body passed, the report names the part that broke it (spine hinges, scapula, tail), and that part is reduced again.

**Outputs.** A sheet and clips, never stills alone:
- the sweep's Hildebrand diagram against speed;
- duty, frequency and stride against speed, over the Halbertsma curves;
- Fr at each transition, up and down;
- COM bob, k_leg, cost of transport, measured per-step cost and the restated optimiser budget;
- one GIF per gait: side view with a stick-figure overlay and a footfall strip (sim solid, reference hatched).

GIFs use ImageMagick `convert`; `ffmpeg` is not installed.

**If G3 fails** on the reduced body: F1 (weak girdle coupling). If that fails, the report states which risk bit (R1–R4),
and the coordinator decides on F2.

---

## 5. M5's remaining tasks, replaced

The tasks stand as they are up to `skeleton-to-reference` (running), `skin-no-distortion` and `camera-one-rule`
(merged). `courses-fit-jumps` is removed; its work is folded into jumps-real, landings-real and climb-physical.

**Rules for every task below:**
- No joint curve, phase table, stride law, duty knob or speed-to-gait threshold is written into motion code.
- Reference numbers enter only `analysis/` and the reference JSON.
- The gate passes at every merge, including `every_course_route_is_reachable` and `every_metric_is_checked`.
- Each task posts before-and-after sheets **and GIF clips**.

| Task | Replaces | Contents | After |
|---|---|---|---|
| **clips** | (new) | `scripts/clips.sh` and a sheet page: headless frames, a stick figure from telemetry, the footfall strip, a GIF per gait | `skeleton-to-reference` |
| **mass-table** | (new; M2) | Correct `telemetry::joints::MASSES` from Hoy & Zernicke; add `radius_of_gyration`; split the trunk rows. `Skeleton::centre_of_mass` stays its reader. Sheets re-baselined (the COM moves). | `skeleton-to-reference` |
| **physcat-reduced** | part of `gait-engine` | P0–P2 on the reduced body: builder (from the bone table and `MASSES`), actuators with stiffness conversion and `angle_limit` stops, `PHYSICS_HZ`, oscillators, drive with the D_ff bootstrap, placement, virtual forces, delays; `Record.gait` and `label_gaits` over `footfalls`, with gait windows switched to it; the lab scene `body` field; p-scenes; `physcat-opt` on `cmaes`; new ids `inv_joint_gap`, `fall_count`, with their reference rows and tests. The deliverable is the sweep sheet and clips. | `clips`, `mass-table` |
| *(gate)* | — | The coordinator reads the sweep: pass, F1 or F2. | — |
| **physcat-full** | `gallop-and-prowl` | P3: the 31-body cat (trunk hinges, atlas, scapula, carriers, paws, tail); P0–P2 again; `p-righting`; `a-sweep` with `walk_trot_transition`, `trot_gallop_transition` (out of `NOT_SCORED`), `transition_hysteresis`, `cot_curve`, `trot_leg_stiffness`, `walk_peak_grf_*`, each with reference rows and tests. Prowl is the low-posture intent. | gate |
| **physcat-in-game** | the rest of `gait-engine` | The cat entity becomes the full body; Tnua is retired for it; `run.rs` becomes intent; `MoveState` Walk/Trot/Gallop become `Move` (`grounded`/`hover_state` updated); `PawRecord.load` and `footfalls` on load; climb stage 1 (assist, `assist_work_share`); `reach::ENVELOPE` frozen; `RunOpts::capture` and `Rate::Split` at `PHYSICS_HZ`; `a-step-slope` and `step_slope_falls`; `run.ron`/`gait.ron` and their panel entries retired; the `body` field and capsule deleted; the pose solve's physics source replaces the gait source; all `a-*` scenes re-baselined. | `physcat-full` |
| **turns-head-tail** | same | Heading loop, twist and neck yaw, no roll set-point, vestibulocollic head, physical tail with reflex and the 4→8 display mapping. Delete the atan lean, the k·ω bend, the display tail springs and `tail.ron`. | `physcat-in-game` |
| **jumps-real** | same | §2.7: crouch by hold, run-leap at the next hind stance, the target pick (aim assist moved into it), ballistic solve, plain gravity. Delete coyote time, air steer, gravity multipliers, the fall cap, `jump.ron`, `air_pose.ron`. Measure the jump envelope and replace the jump fields of `reach::ENVELOPE`; fix failing courses. | `turns-head-tail` |
| **landings-real** | same | Preactivation, physical absorption, `Land` as a physical phase, `Roll`/`Stumble` deleted, Kane–Scher righting, get-up, the tail-mass-zero check. Delete `right_body`'s rotation write, the landing timers, `landing.ron`, `landing_pose.ron`. Measure the safe drop into `reach::ENVELOPE`; fix courses. | `jumps-real` |
| **climb-physical** | (new; M4 stage 2) | Claw grip constraints, physical hang, pull-up and scramble, vault as a run-leap. Delete the assist force, `assist_work_share` and the path knobs of `climb.ron`. Measure the climb height into `reach::ENVELOPE`; fix courses. | `landings-real` |
| **round-1 … round-5** | same | Foci: (1) walk/trot; (2) gallop/stalk; (3) jumps, landings, righting, climbing; (4) turns, head, tail, camera; (5) everything, plus perf. | `climb-physical` |

**What each round may change, and nothing else:**
- physical parameters in the §2.9 table, each with its source and why;
- objective weights or terms, with why (then the optimiser re-runs);
- a model structure change (for example, splitting the lumbar segment), with why.

**Never:** curves, phase offsets, timings, thresholds, or gains by hand.

**Each round's report** lists every change and **every emerged metric that moved, including the ones that got
worse**, with before-and-after sheets and GIF clips per gait.

---

## Sources

**Templates, gaits and scaling**
- Full RJ, Koditschek DE (1999) Templates and anchors. *J Exp Biol* 202:3325. https://kodlab.seas.upenn.edu/uploads/Kod/Full99a.pdf
- Alexander RMcN, Jayes AS (1983) A dynamic similarity hypothesis for the gaits of quadrupedal mammals. *J Zool* 201:135.
- Farley CT, Glasheen J, McMahon TA (1993) Running springs: speed and animal size. *J Exp Biol* 185:71. Prefactor 0.715 kN/m·kg^-0.67, confirmed via Lee DV, Meek SG (2005) *J Biomech*.
- Geyer H, Seyfarth A, Blickhan R (2006) Compliant leg behaviour explains basic dynamics of walking and running. *Proc R Soc B* 273:2861. https://pmc.ncbi.nlm.nih.gov/articles/PMC1664632
- Poulakakis I, Papadopoulos E, Buehler M (2006) Passive dynamics of quadrupedal bounding. *IJRR* 25:669.
- Hoyt DF, Taylor CR (1981) Gait and the energetics of locomotion in horses. *Nature* 292:239.
- Halbertsma JM (1983) The stride cycle of the cat. *Acta Physiol Scand Suppl* 521. Regressions taken from the dossier; **not verified** against the full text.

**Coordination and the nervous system**
- Owaki D, Ishiguro A (2017) A quadruped robot exhibiting spontaneous gait transitions from walking to trotting to galloping. *Sci Rep* 7:277. https://pmc.ncbi.nlm.nih.gov/articles/PMC5428244
- Aoi S et al. (2013) A stability-based mechanism for hysteresis in the walk–trot transition. *J R Soc Interface* 10:20120908. https://pmc.ncbi.nlm.nih.gov/articles/PMC3627097
- Righetti L, Ijspeert AJ (2008) Pattern generators with sensory feedback for the control of quadruped locomotion. ICRA.
- Golubitsky M, Stewart I, Buono PL, Collins JJ (1999) Symmetry in locomotor central pattern generators. *Nature* 401:693.
- Ekeberg Ö, Pearson K (2005) Computer simulation of stepping in the hind legs of the cat. *J Neurophysiol* 94:4256. https://doi.org/10.1152/jn.00065.2005
- Shik ML, Severin FV, Orlovsky GN (1966) Control of walking and running by means of electrical stimulation of the mid-brain. *Biofizika* 11:659.
- Prochazka A et al. (1977) on stretch-reflex latency in the cat (dossier §5.2, marked [D]).
- Ting LH, Macpherson JM (2004) Ratio of shear to load ground-reaction force may underlie the directional tuning of the automatic postural response. *J Neurophysiol*.
- Spröwitz A et al. (2013) Cheetah-cub, a compliant quadruped robot. *IJRR* 32:932.

**Balance and foot placement**
- Raibert MH (1986) *Legged Robots That Balance*. MIT Press.
- Pratt J, Carff J, Drakunov S, Goswami A (2006) Capture point. Humanoids.
- Hof AL, Gazendam MGJ, Sinke WE (2005) The condition for dynamic stability. *J Biomech* 38:1–8.
- Pratt J et al. (2001) Virtual model control. *IJRR* 20:129.
- Di Carlo J et al. (2018) Convex MPC on MIT Cheetah 3. IROS.
- Kim D et al. (2019) Highly dynamic quadruped locomotion via whole-body impulse control and MPC. arXiv:1909.06586 (foot placement eqs. 12–15).

**Physics-based character animation**
- Coros S, Karpathy A, Jones B, Reveret L, van de Panne M (2011) Locomotion skills for simulated quadrupeds. *ACM TOG* 30(4). https://www.cs.ubc.ca/~van/papers/2011-TOG-quadruped/index.html
- Geijtenbeek T, van de Panne M, van der Stappen AF (2013) Flexible muscle-based locomotion for bipedal creatures. *ACM TOG* 32(6).
- Peng XB et al. (2018) DeepMimic; Peng XB et al. (2020) Learning agile robotic locomotion by imitating animals. RSS.
- Macklin M et al. (2019) Small steps in physics simulation. SCA.
- Hansen N (2006) The CMA evolution strategy; the `cmaes` Rust crate.

**Muscles and the cat's body**
- Hill AV (1938) The heat of shortening and the dynamic constants of muscle. *Proc R Soc B* 126:136 (the shortening hyperbola).
- Katz B (1939) The relation between force and speed in muscular contraction. *J Physiol* 96:45 (the lengthening plateau, ~1.5×).
- Feldman AG (1986) Once more on the equilibrium-point hypothesis. *J Mot Behav* 18:17.
- Sacks RD, Roy RR (1982) Architecture of the hind limb muscles of cats. *J Morphol* 173:185 (PCSA and fibre lengths; no moment arms).
- Burkholder TJ, Nichols TR (2004) Three-dimensional model of the feline hindlimb. *J Morphol* 261:118 (moment arms).
- Rahmati SM et al. (2025) A 3D musculoskeletal model of the cat forelimb (26 muscles). *J Physiol* 603(2):447–487. doi:10.1113/JP287448
- Hoy MG, Zernicke RF (1985) Modulation of limb dynamics in the swing phase of locomotion (cat segment inertia regressions). *J Biomech* 18:49.
- Prilutsky BI et al. (1996) on tendon energy shares in cat locomotion [M → D].
- Fischer MS, Blickhan R (2006) The tri-segmented limbs of therian mammals. *J Exp Zool A* 305:935.
- Pandy MG, Zajac FE, Sim E, Levine WS (1990) An optimal control model for maximum-height human jumping. *J Biomech* 23:1185.
- Alexander RMcN (1988) *Elastic Mechanisms in Animal Movement*. CUP.
- Folkertsma GA, Kim S, Stramigioli S (2012) Parallel stiffness in a bounding quadruped with flexible spine. IROS.
- Cao Q, Poulakakis I (2013) Quadrupedal bounding with a segmented flexible torso: passive stability and feedback control. *Bioinspir Biomim* 8:046007.
- Specific tension: 22.5 N/cm² is a generic mammalian value; cat tibialis anterior motor units 23.5 (fast) and 17.2 (slow) N/cm².

**Falls, righting and the tail**
- Kane TR, Scher MP (1969) A dynamical explanation of the falling cat phenomenon. *Int J Solids Struct* 5:663.
- Montgomery R (1993) Gauge theory of the falling cat. *Fields Inst Commun* 1:193.
- Libby T et al. (2012) Tail-assisted pitch control in lizards, robots and dinosaurs. *Nature* 481:181.
- Walker C et al. (1998) on tail use in balance (cat).

**The cat's own numbers:** the dossier's sources (Halbertsma 1983, Galvez-Lopez 2011, Wu 2019, Wang 2019, Zubair
2016, Zajac 1981, Harris & Steudel 2002 and others), as cited in `cat-reference.json`.
