# catsim feel audit: root causes and a measured rebuild

15 Dec 2026. Audited catsim `main` at 66b89ed (after M2). No code was changed. I built it through heavy and ran
headless captures (`--scene jump-charged, run-turn, gait-trot, gait-gallop, camera-run`). The evidence pictures
are in `reports/catsim-feel-audit/`. Anatomy and gait reference numbers are in the parallel dossier
(`reports/cat-anatomy-dossier.md`, `cat-reference.json`), so this report doesn't repeat them.

The owner said, verbatim: "the basic animations are pretty terrible / Camera controls jank / holding space hovers
the cat / animation looks awful - nothing like a real cat / skeleton / body is off / camera teleports / cat body
sinks into the ground when turning / weird fucking shit constantly".

## 1. The map

| Area | Files | What it does |
|---|---|---|
| Body | `src/movement/body.rs` | A Tnua-floated dynamic capsule, r 0.12, 0.45 long along Z. Its origin is the capsule centre, held **0.20 m above the ground** (`float_height`, body.rs:93; the test asserts y = 0.2, body.rs:233). |
| Moves | `movement/{run,jump,climb,landing,state,input}.rs` | Run in `FixedUpdate` (Bevy's default 64 Hz). Each file reads the camera's `GlobalTransform` for camera-relative input, through **four copies** of `stick_world`/`camera_basis` (run.rs:400, jump.rs:432, landing.rs:241, climb.rs:528). |
| Skeleton | `src/cat/skeleton.rs` | 46 bones. Its stated convention: "**the root's origin is the ground point under the cat**" (skeleton.rs:4). Pelvis rest y = 0.22, paws rest at y ≈ 0.008. |
| Mesh | `src/cat/mesh.rs` | Tubes lofted along the bones in the same root = ground space. |
| Pose | `src/pose/{gait,tail,air,landing}.rs`, and `pose_climb` in `movement/climb.rs` | Five layers in `PostUpdate`. Each one overwrites bone `Transform`s and guesses whether a lower layer wrote this frame with `bone.written != Some(*transform)` (air.rs:474, landing.rs:675, climb.rs:1305). Each layer has its own copies of `BODY_PIVOT` (×3), `ease`, `smoothstep`, `blend` and `angle_diff` (12 helper copies). |
| Camera | `src/camera_rig.rs`, plus `follow_in_lane` in gait.rs:769 (a second camera controller, capture runs only) | Orbit, lag, look-ahead, FOV, framing shift, sphere-cast collision. |
| Capture | `capture.rs` (`--scene`), `shots.rs` (`--shot`) | Two runners. M3's running one-scene-runner is folding them into one. Captures force **one fixed step per rendered frame** (capture.rs:367). |

## 2. Each symptom, traced

**"Holding space hovers the cat."** This is confirmed in `hover-jump-charged.png`. Frame 1 shows the cat
standing with its paws on the floor. Frames 2 and 3 are taken while space is held: the whole cat sits about
20 cm above its capsule, its paws are in the air, and its shadow is detached from its feet.
- Holding jump sets `charging` in the air layer (air.rs:442).
- `shaped("pelvis", rest, …)` (air.rs:400-418) blends the pelvis towards its **rest translation**. That
  position is in the skeleton's root = ground convention, but the root is really the capsule centre, 0.2 m up.
- The gait layer had put the pelvis at `ground_y - root.y + height` (gait.rs:428). The air layer undoes that.
- The crouch shape is forward kinematics with no paw IK, so the paws rise with the body.
- The same offset holds for the **whole flight**: the visual cat rides 0.2 m above the physics body. When the cat
  lands, it drops back over `air_out_s` (0.15 s), which shows as a visible pop.
- The physics is fine. A held charge applies no force, and the jump code is sound. This is purely a
  frame-of-reference bug, and it is exactly the kind a unit test can't see. `crouch_keeps_paws_down_and_sinks_the_hips`
  (air.rs:544) passes because it measures in root = ground space.

**"Sinks into the ground when turning."** This is confirmed in `turn-lean-run-turn.png`: the body rolls onto its
side with the belly at the floor and the legs sprawled.
- Lean is `atan(v·ω/g)` clamped to 40° (gait.rs:417), and spine bend is `ω·10°/(rad/s)` clamped to 40° (gait.rs:419).
- The run turn rates are 720°/s at a walk and 1080°/s for a pivot (run.rs:103), and Tnua's `turning_angvel` is
  40 rad/s. A trot turn gives v·ω/g ≈ 3.2, so **every turn saturates both clamps at 40°**.
- The lean rotates the pelvis about the ground point (gait.rs:425-430). That drops the trunk by about 5 cm and
  rolls the belly to the floor.
- The paw targets are computed from the unleaned root, so the inside legs fold to nothing.
- ω itself is aliased. It comes from root yaw deltas per rendered frame (gait.rs:346), but the root only moves on
  64 Hz fixed steps, so a frame reads 0 or about 2× the real rate.

**"Camera teleports."** This is confirmed in `camera-run-pullin.png`: in the last frame the camera has jumped from
3.4 m back to just behind the cat.
- Collision pulls in **instantly**: `rig.clear = open` whenever the cast is shorter (camera_rig.rs:277).
- The cast is a 0.2 m sphere from the cat's head through a world made of boxes. Every box edge, step or wall
  crossing the line snaps the camera in.
- `pitch_min_deg: -25` lets the wanted eye go below the floor. The cast then hits the ground and snaps.
- A focus more than 4 m from the head is treated as a teleport and resets yaw to behind the cat (camera_rig.rs:229).

**"Camera controls jank."**
1. **No physics interpolation.** Nothing adds avian's `TransformInterpolation`. The cat's `Transform` moves at
   64 Hz while the camera and pose run at the monitor's rate (144/165 Hz), so on screen the cat moves 0, 1 or 2
   steps per frame and judders. The captures hide this by pinning one fixed step per frame (capture.rs:367).
2. **A steering feedback loop.** Movement takes "forward" from the camera's actual aim (run.rs:400-402). That aim
   includes the velocity-driven look-ahead (`rig.ahead`) and the collision-pulled eye. Strafing shifts the
   look-ahead sideways, the aim rotates, "forward" rotates, and the cat curves. The camera that moved then steers
   the cat, and the cat moves the camera again.
3. **Every jump moves the framing.** The vertical shift drops up to 1.2 m with fall speed (camera_rig.rs:252).
   Falls use `gravity_fall_mult` 2.4, so most hops pass 3 m/s. FOV follows `velocity.length()`, which includes
   vertical speed (camera_rig.rs:292), so FOV changes on every jump.
4. Several smoothers fight each other: follow lag, look-ahead, shift, FOV and collision ease. Each has its own
   time constant, and each is fed by a different signal.

**"Animation looks awful / nothing like a real cat."** See `gallop-stiff.png`.
- The trunk is a rigid tube: gallop flex is ±25° spread over 6 joints, and nothing moves the scapula.
- The body height is fixed by the float spring, so the gallop has no suspension phase. Bob is ±2 cm.
- The joint angles are whatever the IK solution happens to produce. Nothing gives them a cat's angle curves.
- Gait.rs plants the paws and solves two-bone IK correctly, but it only places paws; it has no reference for how
  the leg should look on the way.
- Five layers each overwrite part of the body, and each assumes a different body frame.

**"Skeleton / body is off."**
- The legs are short against the trunk. The hind chain is femur 0.086 + tibia 0.100 + tarsus 0.061 m, while the
  dossier gives roughly 0.11 / 0.12 / 0.065 m for a 0.45 m cat. The fore chain is likewise short. The result is a
  low, dachshund-like cat that the gait then lowers further with `*_drop_m` 4-5 cm.
- The scapula only rotates. A cat's scapula slides along the ribcage, and that slide is much of a cat's look.
- The constants that must agree are spread over files and don't agree: `GaitTuning.leg_height_m` 0.25,
  `ride_height_m` 0.20, `LandingPoseTuning.standing_height_m` 0.25, `BODY_RADIUS_M + step_height_m` for the jump's
  feet (jump.rs:516), and the skeleton's 0.22 pelvis.

**"Weird shit constantly."**
- `draw_body` (body.rs:139) draws the orange wire capsule and arrow **in every normal game session**. It only
  checks that `GizmoConfigStore` exists and has no toggle.
- There is a pop on every landing (the air offset above).
- There are lean and bend spikes on every turn.
- Layers hand over with "written" guesses. A layer that stops writing restores its stale `base`.
- The camera snaps in and out.

## 3. Shared root causes, ranked

1. **There is no single body model.** The physics origin is the capsule centre, the skeleton and mesh are built
   with origin = ground, and each pose layer and move file keeps its own copy of the offset, or none at all.
   *Explains:* the hover, the landing pop, the float in flight, part of the sinking, and the low-slung look.
   It also explains why tests passed while the game was wrong.
2. **The pose is assembled from five overwriting layers, not solved once.** No single pass owns the final pose,
   so nothing guarantees paws on the ground. IK runs only in gait and landing, the overlays (air, climb) are forward
   kinematics, and hand-overs are guessed per bone.
   *Explains:* the hover, the paws through or above the floor, the pops between moves, and "weird shit".
3. **Motion has no reference to aim at.** The gait is heuristics (lean = atan, bend = k·ω, flex = cosine) with
   hand-picked clamps that every turn saturates, on a skeleton with the wrong proportions. Nothing is measured
   against real cat joint curves or footfalls.
   *Explains:* "nothing like a real cat", the sinking on turns, the stiff gallop, and the off proportions.
4. **Time and frames are mixed.** Physics runs at 64 Hz with no interpolation, while pose and camera run at the
   render rate and differentiate the stepped root. Movement steers from the rendered camera.
   *Explains:* the camera jank and judder, the lean and bend noise, and the curving strafe.
5. **The camera has several rules that fight.** Instant collision pull-in, a cast into the floor, a velocity
   framing shift, FOV from vertical speed, and a look-ahead that feeds back into steering.
   *Explains:* the camera teleports and part of the jank.
6. **The process measured nothing that the owner sees** (see §5).

## 4. Animation approach: recommendation

**Can the current procedural approach ever look like a real cat?** Not as built. It solves where the paws go and
leaves every joint angle to whatever the two-bone solution is. What reads as "cat" is in the angle curves: the
hind limb's Z-fold, scapula slide, wrist and hock extension in late stance, head stability, and spine flexion
timed to footfalls. A heuristic layer stack can't express those curves without one special case per symptom,
which is the patching the owner is rightly angry about.

**Recommended: reference-driven cycles plus a foot-IK correction pass, on one body model.**
- **Cycles from data.** For each gait (walk, trot, half-bound/rotary gallop, prowl) and each move phase (charge,
  take-off, flight, landing absorb), build a joint-angle curve table indexed by phase, from `cat-reference.json`
  (joint curves, duty factors, footfall phase offsets).
- **Hosting the cycles.** Use Bevy 0.20's built-in `AnimationClip` / `AnimatableCurve` / `AnimationGraph`, or plain
  curve tables sampled by one gait clock. Bevy's graph has no phase-synced blending (sync groups), so the gait
  engine owns one stride phase and seeks or samples each gait at that phase. That keeps a blend between gaits on
  the right footfalls.
- **Correction pass.** After sampling: set pelvis height and pitch from the one body model and the ground; plant
  and lock stance paws with two-bone IK (keep the closed-form solver in gait.rs, which is correct); limit lean
  from bounded lateral acceleration; then enforce joint range-of-motion limits from the reference.
- **Physics** keeps the root: Tnua and avian, with interpolation on.

Why this approach:
- It gives the cat's real curve shapes.
- The IK guarantees contact, the reference makes it measurable, and everything is code-generated, as the stack
  requires.
- Each joint can be scored against the reference, which the iterative loop needs.

Alternatives I rejected:
- Motion matching or learned controllers: we have no cat mocap, and they cost too much.
- An IK crate: there are none for Bevy 0.20. `bevy_mod_inverse_kinematics` is at 0.16, `bevy_fabrik` and
  `bevy_ik` are stale, and `bevy_animation_graph`'s IK is not on 0.20. A cat leg only needs the closed form we
  already have.
- Tuning more sliders on the present heuristics.

## 5. Tooling that would have caught this, and what the process missed

**Automated checks.** Each check runs headless over a telemetry run of every scene and fails the gate:
- **Paw contact:** in stance, every planted paw is within 1 cm of the ground; no paw goes more than 5 mm below it.
- **Slip:** a planted paw moves less than 1 cm over its stance.
- **Penetration:** no part of the trunk mesh goes below the ground.
- **Body-to-physics offset:** the pelvis stays within a band of the capsule in every state. This one check would
  have caught the hover.
- **No hover:** while grounded, the lowest paw is under 1 cm, including while charging.
- **Root continuity:** per rendered frame, no root or pelvis jump larger than speed × dt + ε.
- **Pose continuity:** at every state hand-over, the joint-angle delta per frame is bounded.
- **Camera continuity:** eye displacement per frame is at most (cat speed + bound) × dt, and angular change is
  bounded, except on a declared cut. This would have caught the pull-in snap.
- **Steering:** a strafe input with no look input keeps a straight path.
- **Render rate ≠ fixed rate:** every capture also runs at 144 Hz render against 64 Hz fixed. That exposes the
  missing interpolation.
- **Range of motion:** every joint stays inside its reference limits.
- **Lean and bend:** under 25° (or the reference limit) at reference turn rates.

**Sheets a reviewer can judge.** Per move: 3-4 large, side-on frames with the capsule hidden, plus charts:
- joint angle against stride phase, overlaid on the reference band;
- a footfall (Hildebrand) diagram against the reference;
- pelvis height and centre-of-mass bob;
- paw slip and penetration traces;
- a camera distance and velocity trace.

Today's sheets tile up to 9 frames into 4096 px, which leaves the cat about 30 px tall.

**What the earlier milestones' process missed:**
- **Nobody owned the whole body.** M2 split it into one file per layer and move (gait, air, landing, climb,
  tail, camera), each reviewed as a diff in about a minute. No task checked how the layers combine.
- **The two conventions were never reconciled.** M1 built the skeleton with root = ground, and M2 built the body
  with root = capsule centre. The air-pose worker inherited both.
- **Tests checked internal arithmetic** (arc heights, IK in root space), never on-screen invariants.
- **Captures can't show what the owner sees.** They run one fixed step per frame, show the capsule gizmo, and
  show small tiles.
- **The feel review handed judgement to the owner.** `feel-feedback.md` asks the owner to judge sheets and drag
  sliders. Nothing was measured first.
- **The design study's numbers weren't checked in the game.** `cat-motion.md` had the right gait numbers (duty,
  footfalls, ±20-30° flex), but nothing compared the game against them. The skeleton came from M1 and was never
  checked against them.
- **Shared build folder hazard (found during this audit).** Another worker rebuilt the shared target
  mid-capture, and `catsim` then failed with `libbevy_dylib.so` missing. Capture runs should copy their binary
  first.

## 6. Proposed milestone: "Cat that moves like a cat" (measured)

**Goal.** One body model and one pose solver, a skeleton built to the reference proportions, and a gait engine
driven by reference curves. Every change is proven by headless telemetry sheets that compare the cat with
`cat-reference.json`, round after round, until the numbers are in range. Owner checks happen at the ends of parts,
not per slider.

**Parts:**
- **A. Measure.** You'll see: a sheet per move showing today's cat against a real cat's curves, with the failures
  in red.
- **B. One body.** You'll see: the paws stay on the floor when you hold jump, land or turn, and the orange cage
  is gone.
- **C. Real proportions.** You'll see: a cat with a cat's leg length, sliding shoulder blades and posture,
  standing and walking.
- **D. Gaits from data.** You'll see: walk, trot, gallop and prowl with real footfalls, a bending back and a
  gallop with flight.
- **E. Calm camera.** You'll see: a camera that never jumps, glides past obstacles, and doesn't bend your run.
- **F. Rounds to target.** You'll see: before-and-after sheets each round, with numbers closing on the real cat.

**Tasks, in dependency order:**

1. **telemetry** (A). *After M3 one-scene-runner merges, because it builds on that runner.*
   - Add `--telemetry <file>` to the scene runner. Per rendered frame and per fixed step, record: root and capsule,
     every bone's world transform, named joint angles (reference names), paw contact and height, slip, lowest trunk
     point, centre of mass, camera eye and aim, input and state.
   - Add a `--render-hz` option so runs can use a fixed rate different from the render rate.
   - Add scenes: a held charge, a strafe, a turn circle at each gait, a camera pass along walls.
2. **sheets-and-checks** (A).
   - A sheet generator, in Rust or a stdlib-only script that writes SVG or HTML. It reads the telemetry and
     `cat-reference.json` and writes, per move: 3-4 frames, joint curves against reference bands, a footfall
     diagram, centre-of-mass and pelvis traces, slip, penetration and camera traces, and a pass/fail table.
   - The §5 invariants become `cargo test` checks over short telemetry runs. Commit them failing, marked as
     expected failures (`#[ignore]`) with the measured value.
3. **baseline** (A). Run the sheets on today's cat. This is the "before" set, published for the owner.
4. **body-model** (B).
   - One `CatBody` resource holds capsule size, float height, root-to-ground offset, leg lengths and standing
     height, all derived from the skeleton.
   - Root space becomes the physics origin, and the skeleton and mesh are offset once.
   - Add `TransformInterpolation` on the cat.
   - Put `draw_body` behind the F3 debug toggle.
   - Use one `stick_world` from the rig's yaw, not the camera transform.
   - *Delete:* `ride_height_m`, `standing_height_m`, `leg_height_m`, the `feet` arithmetic in jump.rs:516, and the
     three other `stick_world`/`camera_basis` copies.
5. **pose-solver** (B).
   - One `PostUpdate` solver builds a full pose per frame: locomotion base, then masked overlays (air, landing,
     climb, tail as pose sources with weights), then pelvis from `CatBody`, then paw IK, then ROM clamp.
   - *Delete:* the per-layer `PosedBone`/`written`/`base` machinery; `BODY_PIVOT` ×3; `ease`, `smoothstep`, `blend`
     and `angle_diff` copies; air.rs's `shaped`/`blend` pelvis path; landing.rs `compress`'s private IK;
     `follow_in_lane` (gait.rs:769).
   - Air, landing and climb become shape sources. Their tuning files keep their meaning.
   - Turn the hover, penetration and pose-continuity checks on.
6. **skeleton-to-reference** (C).
   - Rebuild `BONES` from the `cat-reference.json` segment lengths and rest angles.
   - Add a scapula slide (a translation degree of freedom) and per-joint ROM.
   - Re-loft the mesh to the new skeleton (coordinate with M3 mesh-head and mesh-body: they edit the same loft
     data).
   - Add a proportions sheet with skeleton and mesh side-on against the reference silhouette.
7. **gait-engine** (D). *Replaces gait.rs.*
   - One stride clock.
   - Per-gait joint-curve tables from the reference, sampled at a shared phase and blended by speed.
   - Footfall phase offsets and duty factors from the reference. Stance lock and swing arcs come from the curves.
   - Pelvis bob and pitch, and spine flexion, from the reference. In the gallop, a body-height trajectory with
     suspension: the pose lifts relative to the floated capsule.
   - Lean limited by lateral acceleration, with reference limits.
   - *Delete:* the atan lean, the k·ω bend, the cosine flex, the hard-coded `*_FEET` arrays (they move into the
     data), and `*_drop_m`.
8. **moves-on-engine** (D). Charge crouch with planted paws, take-off extension, flight, the landing absorb sequence
   and climb, all as curve sources in the solver, matched to the reference jump and landing phases. Retune
   `run.ron` turn and pivot rates to the reference.
9. **camera-one-rule** (E).
   - A single smoothed follow on the interpolated transform.
   - Collision eases in as well as out, with a minimum distance.
   - The pitch floor keeps the eye above the ground.
   - The framing shift applies only for falls over a threshold height, and FOV follows horizontal speed only.
   - Cuts happen only on an explicit teleport event.
   - Turn the camera-continuity and straight-strafe checks on.
10. **rounds** (F). A repeating task, one PR per round:
    1. Pick the worst metric on the sheet.
    2. Change the data or the solver.
    3. Publish before-and-after sheets with numeric deltas.
    4. Stop when every gait, jump and turn metric is inside its reference band and every invariant passes.

    The owner plays at the end of D and at the end of F.

## 7. Conflicts with M3 and M4

**M3 one-scene-runner (running).** It touches `capture.rs`, `shots.rs`, `camera_rig.rs`, `cat/{mesh,skeleton}.rs`
and `pose/{tail,landing}.rs`.
- Let it merge first.
- Task 1 builds on its runner, and tasks 4-6 rewrite the files it touches.

**M3's other tasks (paused) must stay paused until parts B and C merge:**
- **cat-build** claims the skeleton, every pose layer and climb.rs to scale size. It would bake the old frame bug
  in further. Re-brief it on `CatBody`, where size becomes one scale on the reference skeleton.
- **mesh-head and mesh-body** edit the loft that task 6 rebuilds.
- **cat-gallery and cat-lineup** can reuse the sheet runner.
- **The look and fur tasks** are independent once the skeleton is settled.

**M4 (running):**
- **course-files** claims `capture.rs`, `movement/mod.rs` and `main.rs`. Order it before task 1, or rebase task 1
  on it; the telemetry hooks touch the same runner.
- **reach-check** proves courses from "the cat's real jump and climb numbers". Part D's retune and the rounds can
  move those numbers. Make reach-check read `JumpTuning`/`ClimbTuning`, not copied constants, and re-run it after
  each round.
- **The course data files** (rooftops, living-room, towers, flowing-run) don't conflict.

## Evidence

- `reports/catsim-feel-audit/hover-jump-charged.png`: frames 1 (standing) to 4 (flight). The cat is 0.2 m above
  its capsule while charging and in flight.
- `reports/catsim-feel-audit/turn-lean-run-turn.png`: the trot turn, with the body rolled to the floor.
- `reports/catsim-feel-audit/camera-run-pullin.png`: the last frame snaps from 3.4 m to just behind the cat.
- `reports/catsim-feel-audit/gallop-stiff.png`: a gallop stride with a rigid trunk, no suspension and the capsule
  cage visible.
