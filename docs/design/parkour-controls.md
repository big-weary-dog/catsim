# Parkour controls: what makes movement feel fluid, and how it maps to a cat

Status: design study (no code). Read by the run-momentum and jump-feel tasks; climb-vault and
flowing-camera build on those. Every tunable named here is meant to become a field in
`assets/tuning/*.ron` with the same name and unit, so keep names stable when implementing.

## Conventions

- Units are SI and appear as a suffix on every tunable: `_m` (metres), `_mps` (m/s), `_mps2` (m/s²),
  `_s` (seconds), `_deg` (degrees), `_degps` (degrees per second). Unitless ratios have no suffix.
  Times are stored in seconds; this document also gives them in ms where that is the usual way games
  talk about them (e.g. coyote time 0.10 s = 100 ms).
- One RON file per area: `run.ron`, `jump.ron`, `climb.ron`, `land.ron`, `camera.ron`, `input.ron`.
  Tunables below are written as `file.field`.
- Scale: the cat is real size. Shoulder height ≈ 0.25 m, body length (nose to tail base) ≈ 0.45 m.
  A real domestic cat sprints at up to ~13 m/s and jumps about 1.5 m straight up (five to six times
  its height). We stay below the real maxima so the camera can keep up, and pick defaults that make
  the world's boxes (typical step 0.3 m, table 0.75 m, wall-top 1.5–2.0 m) read well.

## Reference games, in one line each

| Game | What it teaches |
|---|---|
| Mirror's Edge (2008, Catalyst) | Momentum is the reward. Speed builds over ~2–3 s and is lost by bad inputs; one "up" button (jump/vault/climb/wall-run) and one "down" button (slide/roll/coil). Camera sells speed with FOV, bob and the visible body. |
| Assassin's Creed (series) | Context-sensitive "hold to free-run" with heavy ledge magnetism. Very forgiving, low skill floor, but feels "on rails" because the game picks the move. |
| Dying Light (1 & 2) | First-person climbing that checks for grabbable ledges in a cone ahead; grabs happen when the player holds jump and looks at a ledge. Landing roll on a button press avoids fall damage. |
| Celeste | The canonical "forgiveness" toolkit: coyote time, jump buffering, variable jump height, corner correction, half-gravity at the jump apex, speed carry on ground. All invisible, all tuned in frames. |
| A Short Hike | Gentle third-person platforming: a soft camera, a glide and a climb budget (stamina feathers). Shows that low stakes plus generous forgiveness feels fluid even with simple moves. |
| Stray | Real cat game, but jumps are fully context-prompted (press button at a highlighted target, an authored animation plays). Feels cat-like in the look, not fluid in control. We want its animation quality with Celeste/Mirror's Edge control. |

The common thread: **the player gives intent, the game fills in precision**, but never takes away
control of speed and direction. Stray and Assassin's Creed lean too far towards the game choosing;
catsim should sit closer to Mirror's Edge and Celeste.

## 1. Momentum and speed carry

**In the games.** Mirror's Edge rewards keeping a line: top speed comes only after a few seconds of
uninterrupted running, and good vaults, rolls and wall-runs keep it. Celeste keeps horizontal speed
through jumps and lets dashes push past max speed, decaying slowly back. Speed above the run cap is
not clamped instantly; it bleeds off.

**For a cat.** Cats have gaits: walk, trot, gallop. Speed should come from gait changes, not a
linear ramp: holding forward starts a trot, sprint (or holding the stick fully) moves to a gallop.
Momentum carries through jumps (air control is weak, see below), through landings if the cat lands
well, and through vaults. Turning at gallop speed should cost speed and widen the turn radius; a cat
cannot pivot on the spot at 7 m/s, but at walk speed it can.

Rules:
- Horizontal speed is carried into the air unchanged.
- Speed above the current gait's cap decays at `run.overspeed_decay_mps2` rather than being clamped.
- Turn rate drops with speed (`run.turn_rate_walk_degps` → `run.turn_rate_gallop_degps`).
- Sharp reversal (> `run.skid_angle_deg` from velocity) at gallop triggers a skid: brief braking,
  a skid animation, then the turn. This reads as a cat scrabbling on a smooth floor.

## 2. Acceleration curves vs instant velocity

**In the games.** Instant velocity (old Mario-likes, many FPS) feels precise but weightless. Long
ramps feel heavy and "on ice". Fluid games use a fast but non-zero start (reach walk speed in
~0.1 s), a slower ramp to top speed, and a stronger deceleration when input is released than when
accelerating, so stopping feels crisp. Celeste: run acceleration ≈ 1000 px/s², friction when no
input ≈ 400 px/s² on ground, ⅔ of that in the air, with a max run of 90 px/s, i.e. ~0.1 s to top
speed. Mirror's Edge takes roughly 2–3 s to reach full sprint.

**For a cat.** A cat bursts off the mark: very high acceleration for the first metre, then gait-
limited. Use a two-part curve:
- From standstill to trot cap: `run.accel_start_mps2` (high; ~0.1–0.15 s to trot).
- From trot to gallop cap: `run.accel_gallop_mps2` (lower; ~1 s to full gallop). This is the
  "momentum is earned" part.
- Release: `run.decel_release_mps2` (cats stop fast and neatly).
- Active braking (stick held opposite): `run.decel_brake_mps2`.
- In air: `jump.air_accel_mps2` and `jump.air_max_steer_mps` cap how much the player can change the
  velocity they jumped with. Cats commit to a jump; air control should be small.

Accelerate on the velocity vector, not on a scalar speed with an instantaneous heading, so
direction changes curve naturally.

## 3. Coyote time and jump buffering

**In the games.** Coyote time lets a jump count for a short time after running off a ledge. Jump
buffering remembers a jump press made just before landing and fires it on touchdown. Both hide
frame-perfect timing. Typical values: Celeste uses 0.1 s (6 frames at 60 Hz) of coyote time and
0.08 s (5 frames) of jump buffer. Many platformers use 80–150 ms coyote and 100–150 ms buffer.
Above ~200 ms the player notices jumps out of thin air.

**For a cat.** Cats look before they leap, and a cat's back feet leave a ledge after the front feet,
which justifies coyote time physically: the rear legs are still on the edge. Use
`jump.coyote_time_s` = 0.10 s (100 ms). Buffer is the cat "coiling" while still landing:
`jump.buffer_time_s` = 0.12 s (120 ms). Buffering also applies to climb and vault inputs (they share
the action button, see section 5). Coyote time is not given after a jump (only after walking off),
so it cannot be used to double-jump.

## 4. Variable jump height

**In the games.** Holding jump longer jumps higher. Two common implementations:
1. Cut: on release while rising, multiply vertical velocity by a factor (e.g. 0.5) or switch to a
   stronger gravity. Celeste uses a "var jump" window (~0.2 s) during which holding keeps the
   initial upward speed.
2. Gravity multipliers: normal gravity while rising with button held, higher gravity when released
   or when falling. "Fast fall" makes arcs feel snappy rather than floaty.

Also useful: apex hang (lower gravity near the top when vertical speed is small, Celeste halves
gravity there) so players can line up a landing.

**For a cat.** Real cats do not modulate a jump in the air; they choose power before take-off by
crouching. So catsim maps variable height to **hold-before-release**, not hold-in-air:
- Tap action: quick hop, `jump.hop_height_m`.
- Hold action: the cat crouches (coils) visibly; height grows from `jump.hop_height_m` to
  `jump.max_height_m` over `jump.charge_time_s`. Release jumps.
- While coiling, the cat still moves at `jump.charge_move_speed_mps` (slow creep) so it can adjust.
- At gallop speed, a tap is a running leap: height `jump.run_leap_height_m`, distance from speed.
  No charge at gallop (it would kill momentum); this keeps the fast flow in one press.

In the air we still use gravity shaping for a good arc: `jump.gravity_rise_mult`,
`jump.gravity_fall_mult`, `jump.apex_gravity_mult` inside `jump.apex_speed_threshold_mps`, and a
cap `jump.max_fall_speed_mps`. Releasing early while rising is *not* used, so the charge input is
unambiguous.

Jump speed is computed from height, not tuned separately: `v = sqrt(2 · g · gravity_rise_mult · h)`.

## 5. Context-sensitive actions (one button for jump, vault, climb)

**In the games.** Mirror's Edge's "up" button jumps on open ground, vaults low obstacles, climbs
ledges and starts wall-runs, all decided from geometry and speed. Assassin's Creed and Stray take
this further and pick the target for you. The risk is the game doing something the player did not
mean (Assassin's Creed jumping off a roof instead of onto a cart).

**For a cat.** One **action** button (Space / gamepad South). On press, a resolver picks from what is
ahead, in priority order:
1. **Mantle/climb** if a ledge is within reach (section 6) above the cat's back height.
2. **Vault/hop-up** if an obstacle ahead is below `climb.vault_max_height_m` and its top is
   standable or clear behind it.
3. **Wall-scramble** if facing a wall at speed (section 7).
4. **Jump** otherwise (tap/hold rules in section 4).

To keep intent, the resolver only considers targets within `climb.intent_cone_deg` of the move
input (or of the camera forward when there is no input). Holding the **prowl** button suppresses
automatic vault/climb (plain jump only), the cat equivalent of "I meant to jump". A second
**down** button (prowl/crouch) covers crouch-walk, slide under, and the landing roll.

## 6. Ledge detection and magnetism

**In the games.** Ledges are found with shape casts: one forward at chest height to find a wall,
then one downward from above the wall to find the top surface, then a check that the top has room.
Dying Light searches a cone; Assassin's Creed uses authored hand-holds. Magnetism pulls the
character onto the ledge if the jump would almost reach it: a small horizontal nudge and a vertical
boost if the top is within a few cm of being reached.

**For a cat.** Cats hook their front claws over an edge and pull up with the back legs. Detection
(avian3d `SpatialQuery::cast_shape`):
- Forward cast of a sphere of radius `climb.probe_radius_m` at shoulder height, out to
  `climb.ledge_reach_forward_m`.
- On hit, a downward cast from `climb.ledge_reach_up_m` above the cat to find the top; reject if the
  top's normal is steeper than `climb.ledge_max_slope_deg`.
- Clearance check: a box the size of the crouched cat must fit on top.
Magnetism:
- In the air, if a valid ledge top is within `climb.magnet_up_m` above the front paws and within
  `climb.magnet_forward_m` ahead, snap to a hang over `climb.magnet_time_s`.
- The pull-up (scramble onto top) takes `climb.pull_up_time_s`; if the player holds forward, the
  cat exits the pull-up already moving at `climb.pull_up_exit_speed_mps`.
- Magnetism never changes the facing by more than `climb.magnet_max_turn_deg`, so it cannot steer
  the cat to a ledge the player was not aiming at.
- Edge stop when prowling: walking (not running) toward a drop higher than `run.edge_stop_drop_m`
  stops at the edge, like a careful cat. Running ignores it.

## 7. Vault and wall-run / wall-scramble

**In the games.** Mirror's Edge's vault keeps most speed (the "speed vault"); wall-runs last about
a second, follow the wall, and end in a wall-jump. Dying Light has a short vertical wall-run.

**For a cat.** Cats do not run along walls, but they do two things that map well:
- **Hop-over / vault.** Obstacles up to `climb.vault_max_height_m` are taken in stride at speed: the
  cat bounds onto or over them, keeping `climb.vault_speed_keep` of its speed. Very low steps
  (< `run.step_height_m`) are handled by the controller and need no button.
- **Wall-scramble (vertical).** Running into a tall wall and pressing action runs the cat up it, as
  cats do up fences and trees: vertical speed `climb.scramble_speed_mps` for up to
  `climb.scramble_time_s` (gives `climb.scramble_max_height_m`), then a grab if a ledge is in reach,
  else a push-off. Only from at least `climb.scramble_min_speed_mps` forward speed, and only once
  until touching the ground again.
- **Wall-kick (push-off).** Pressing action during a scramble or while sliding down a wall jumps
  away from the wall at `climb.wall_kick_speed_mps` with `climb.wall_kick_up_mps`. This gives the
  "wall-jump" chain without inventing a non-cat wall-run.
- **Short side-scramble** (optional, later): a few steps along a wall at a shallow angle,
  `climb.side_scramble_time_s`, to cross a gap. Off by default.

## 8. Landing rolls that keep speed

**In the games.** Mirror's Edge: press crouch just before landing from a big fall to roll, which
cancels fall damage and keeps speed; otherwise the character stumbles and stops. Dying Light uses the
same idea. The window is ~0.2–0.4 s before impact.

**For a cat.** Cats land front paws first, absorb with the legs, and flow into a run. They do not
roll. Map the idea to a **soft landing**:
- Landing speed below `land.soft_fall_speed_mps`: no penalty.
- Above it, landing with the move input pointing within `land.flow_angle_deg` of the velocity keeps
  `land.flow_speed_keep` of horizontal speed (the cat flows on).
- Pressing **prowl** within `land.absorb_window_s` before impact is a deliberate absorb: keeps
  `land.absorb_speed_keep` even from high falls and skips recovery.
- Otherwise a hard landing: speed multiplied by `land.hard_speed_keep` and `land.hard_recovery_s` of
  reduced control (a crouch/thud). Above `land.stagger_fall_speed_mps` the cat staggers.
- No fall damage; cats right themselves. Use the air time for a mid-air twist animation (the cat's
  righting reflex), not for a penalty.

## 9. Camera

**In the games.** Mirror's Edge widens FOV with speed and bobs the view with footfalls; third-person
games lag the camera behind the player and lead it in the direction of motion. Too much of any of
these causes motion sickness, so all of them should be adjustable and have an off switch.

catsim is third-person (the cat is the point of the game), with an optional first-person "cat-eye"
mode later. Ideas:
- **FOV with speed.** `camera.fov_base_deg` at rest, rising to `camera.fov_max_deg` at gallop cap,
  smoothed by `camera.fov_smooth_s`. The world is plain white, so speed cues are scarce; this one
  matters.
- **Follow lag.** The camera target follows the cat with critically damped smoothing,
  `camera.follow_smooth_s` horizontally and `camera.follow_smooth_vertical_s` vertically (slower,
  so jumps do not jerk the view). Keep the cat on screen: clamp lag to `camera.max_lag_m`.
- **Look-ahead.** Offset the target along velocity by `camera.look_ahead_time_s` × speed, capped at
  `camera.look_ahead_max_m`, so the player sees where the cat is going.
- **Auto-align.** When the player is not touching the camera for `camera.auto_align_delay_s`, swing
  the camera behind the cat's heading at `camera.auto_align_rate_degps`. Off while climbing.
- **Distance and height.** `camera.distance_m`, `camera.height_m`, pulled in on collision with a
  sphere cast of `camera.collision_radius_m`. A cat is small; the camera sits low, near cat eye
  level, so the boxes look big.
- **Head-bob / gait bob.** In third person, a small vertical bob synced to the gait,
  `camera.bob_amplitude_m` at `camera.bob_per_stride` per stride, scaled with speed. In cat-eye
  mode, cats stabilise their head strongly, so bob should be close to zero; use the camera tilt on
  landings instead (`camera.land_dip_m`, `camera.land_dip_time_s`).
- **Climb framing.** On wall-scramble, pull the camera back and up by `camera.climb_pull_back_m` so
  the ledge stays visible.
- **Comfort.** A `camera.motion_scale` (0–1) that multiplies FOV change, bob and dip.

## 10. Input on keyboard+mouse and gamepad

**In the games.** Keyboard is digital; good games ramp keyboard input (or offer walk/run toggles)
so it is not all-or-nothing. Gamepad sticks need a radial dead zone and a response curve. Mouse look
is raw (no smoothing, no acceleration); stick look uses a curve plus acceleration for big turns.

**For a cat.**
- Stick deflection picks the gait: below `input.stick_trot_threshold` walk, above trot; gallop needs
  the sprint button or full deflection above `input.stick_gallop_threshold` (setting, off by
  default).
- Keyboard: WASD gives trot; Shift for gallop; a walk modifier (Left Alt) for slow, careful
  walking. Keyboard direction is smoothed over `input.key_smooth_s` so diagonals and reversals do
  not snap the cat.
- Radial dead zone `input.stick_deadzone` and outer dead zone `input.stick_outer_deadzone`;
  response exponent `input.stick_curve_exponent`.
- Camera: mouse `input.mouse_sensitivity_deg_per_count`; stick `input.look_speed_degps` with
  `input.look_curve_exponent`; invert-Y option.
- Rebindable: all bindings live in `input.ron` and are user-overridable.

## Proposed control scheme

| Action | Keyboard + mouse | Gamepad (Xbox names) | Notes |
|---|---|---|---|
| Move | W A S D | Left stick | Relative to camera. Stick depth picks walk/trot. |
| Look | Mouse | Right stick | |
| Gallop (sprint) | Left Shift (hold) | Left stick click (toggle) or RB (hold) | Gallop ramps, see section 2. |
| Walk (careful) | Left Alt (hold) | Light stick deflection | Enables edge-stop. |
| Action: jump / vault / climb / scramble / wall-kick | Space (tap = hop/leap, hold = charge) | A / South | Context resolver, section 5. |
| Prowl: crouch / slide-under / landing absorb | Left Ctrl or C (hold) | B / East or LT (hold) | Also suppresses auto vault/climb when held with Action. |
| Let go / drop from ledge | Prowl while hanging, or S | B / East or stick back | |
| Interact / meow | E | X / West | Not part of parkour; reserved. |
| Recentre camera | Middle mouse | Right stick click | |
| Pause | Esc | Start | |

Design notes:
- Only two parkour buttons (Action, Prowl), as in Mirror's Edge's up/down split.
- Jump charge on hold only from walk/trot; at gallop a tap is always a full running leap.
- Debug (dev builds only): F1 toggles the tuning inspector, F2 shows ledge probes and resolver choice
  as gizmos, F3 slow motion (`input.debug_time_scale`).

## Tunable values

Defaults are a starting point for a real-size cat; ranges are what the inspector should allow.

### run.ron

| Field | Default | Range | Meaning |
|---|---|---|---|
| `walk_speed_mps` | 0.9 | 0.4–1.5 | Walk gait cap. |
| `trot_speed_mps` | 2.5 | 1.5–4.0 | Trot gait cap (default keyboard speed). |
| `gallop_speed_mps` | 7.0 | 4.0–11.0 | Gallop gait cap. |
| `prowl_speed_mps` | 0.6 | 0.3–1.2 | Crouched creep cap. |
| `accel_start_mps2` | 20.0 | 8–40 | Acceleration up to trot cap. |
| `accel_gallop_mps2` | 5.0 | 2–12 | Acceleration from trot to gallop cap. |
| `decel_release_mps2` | 18.0 | 6–40 | Deceleration with no input. |
| `decel_brake_mps2` | 28.0 | 10–60 | Deceleration with input opposite to velocity. |
| `overspeed_decay_mps2` | 4.0 | 1–15 | Decay of speed above current gait cap. |
| `turn_rate_walk_degps` | 720 | 360–1440 | Max heading change at walk. |
| `turn_rate_gallop_degps` | 220 | 90–500 | Max heading change at gallop (interpolated by speed). |
| `skid_angle_deg` | 135 | 90–180 | Input-vs-velocity angle that triggers a skid. |
| `skid_min_speed_mps` | 4.0 | 2–8 | Skids only above this speed. |
| `skid_time_s` | 0.18 | 0.05–0.4 | Skid duration before turning. |
| `step_height_m` | 0.08 | 0.02–0.15 | Steps climbed with no input. |
| `max_slope_deg` | 50 | 30–70 | Steepest walkable slope. |
| `edge_stop_drop_m` | 0.6 | 0.2–2.0 | Walk mode stops before drops higher than this. |

### jump.ron

| Field | Default | Range | Meaning |
|---|---|---|---|
| `gravity_rise_mult` | 1.6 | 1.0–3.0 | Gravity multiplier while rising (base gravity is the world's, 9.81). |
| `gravity_fall_mult` | 2.4 | 1.0–4.0 | Gravity multiplier while falling. |
| `apex_gravity_mult` | 0.6 | 0.3–1.0 | Gravity multiplier near apex. |
| `apex_speed_threshold_mps` | 0.6 | 0–2 | Absolute vertical speed below which apex gravity applies. |
| `max_fall_speed_mps` | 18.0 | 8–40 | Terminal fall speed. |
| `hop_height_m` | 0.3 | 0.15–0.6 | Tap jump height (body rise). |
| `max_height_m` | 0.86 | 0.6–1.5 | Fully charged jump height: the cat's centre-of-mass rise (`cat-motion.md` § 4). |
| `hop_reach_m` | 0.4 | 0–1.0 | Flat-ground reach of a tap with the stick held, on top of the carried run speed. |
| `max_reach_m` | 1.7 | 1.0–2.5 | Flat-ground reach of a full charge with the stick held (`cat-motion.md` § 4). |
| `run_leap_height_m` | 0.5 | 0.3–1.4 | Jump height of a press at gallop (leaps at once, no charge). |
| `tap_time_s` | 0.1 | 0.05–0.2 | A press released within this is a tap: a hop, no slow-down. |
| `charge_time_s` | 0.45 | 0.2–1.0 | Hold time after the tap to reach `max_height_m`. |
| `charge_move_speed_mps` | 0.4 | 0–1.0 | Creep speed while charging. |
| `run_carry` | 1.0 | 0–1 | Share of the run speed carried into a jump. |
| `coyote_time_s` | 0.10 | 0.05–0.20 | 100 ms; jump allowed after walking off an edge. |
| `buffer_time_s` | 0.12 | 0.05–0.20 | 120 ms; early action press fires on landing. |
| `air_accel_mps2` | 4.0 | 0–15 | Air steering acceleration. |
| `air_max_steer_mps` | 1.2 | 0–4 | Max change from take-off velocity in air. |
| `aim_assist_strength` | 0.5 | 0–1 | Pull of a jump's take-off towards a platform top near its landing; 0 disables. |
| `aim_assist_radius_m` | 0.5 | 0–1.5 | How far from the predicted landing aim assist looks for a top. |
| `corner_correct_m` | 0.04 | 0–0.1 | Nudge round a ceiling/ledge corner clipped by a few cm. |

### climb.ron

| Field | Default | Range | Meaning |
|---|---|---|---|
| `probe_radius_m` | 0.06 | 0.03–0.12 | Ledge probe sphere radius. |
| `ledge_reach_forward_m` | 0.35 | 0.15–0.7 | How far ahead of the nose a press on the ground looks for a ledge. |
| `ledge_reach_up_m` | 0.55 | 0.3–0.9 | Highest ledge top above the body a press on the ground pulls up onto (a mantle). |
| `ledge_max_slope_deg` | 20 | 5–40 | Steepest ledge top accepted. |
| `intent_cone_deg` | 50 | 20–90 | The stick, when held, must point within this cone of a ledge or wall. |
| `grab_low_m` | 0.1 | 0–0.3 | Air grab if the ledge top is at most this far below the body's centre... |
| `grab_high_m` | 0.3 | 0.1–0.5 | ...and at most this far above it (fore legs stretched up). |
| `magnet_forward_m` | 0.20 | 0–0.4 | ...and the wall at most this far ahead of the nose. |
| `grab_max_rise_mps` | 0.5 | -1–3 | Air grab only once rising slower than this. |
| `magnet_time_s` | 0.08 | 0.03–0.2 | Snap duration into hang. |
| `magnet_max_turn_deg` | 25 | 0–60 | Max facing change magnetism may apply. |
| `hang_below_m` | 0.12 | 0–0.3 | How far the body's centre hangs below the ledge top. |
| `hang_grace_s` | 1.0 | 0.3–3 | How long the cat hangs before its claws slip and it drops. |
| `regrab_delay_s` | 0.4 | 0.1–1 | No grab for this long after a drop or a wall-kick. |
| `drop_push_mps` | 0.6 | 0–2 | Speed away from the wall on a drop. |
| `pull_up_time_s` | 0.35 | 0.15–0.8 | Hang (or stand) to standing on top. |
| `pull_up_exit_speed_mps` | 2.0 | 0–4 | Speed after pull-up if forward is held. |
| `vault_max_height_m` | 0.45 | 0.2–0.8 | Highest obstacle taken in stride. |
| `vault_min_speed_mps` | 1.5 | 0.5–4 | Slowest run that vaults (no press needed). |
| `vault_trigger_m` | 0.3 | 0.1–0.6 | A vault starts with the obstacle this close ahead of the nose (further on a press). |
| `vault_speed_keep` | 0.9 | 0.5–1.0 | Fraction of speed kept through a vault. |
| `vault_clearance_m` | 0.05 | 0–0.2 | Gap between body and obstacle at the top of the vault. |
| `vault_max_depth_m` | 0.8 | 0.3–2 | Obstacles deeper than this are vaulted onto, not over. |
| `vault_land_m` | 0.35 | 0.1–0.8 | A vault lands this far past the far side (or in from the edge, onto a top). |
| `scramble_min_speed_mps` | 2.0 | 1–6 | Forward speed needed to start a wall-scramble (a trot is enough). |
| `scramble_reach_m` | 0.4 | 0.2–0.8 | A scramble starts with the wall at most this far ahead of the nose. |
| `scramble_speed_mps` | 3.5 | 2–6 | Vertical speed up the wall. |
| `scramble_time_s` | 0.45 | 0.2–0.9 | Max scramble duration. |
| `scramble_max_height_m` | 1.6 | 0.8–2.5 | Cap on height gained (should match speed × time). |
| `wall_kick_speed_mps` | 3.5 | 1.5–6 | Horizontal push-off speed. |
| `wall_kick_up_mps` | 3.0 | 1–5 | Vertical push-off speed. |
| `wall_slide_speed_mps` | 1.5 | 0.5–4 | Max slide speed down a wall while clinging (not built yet). |
| `side_scramble_time_s` | 0.0 | 0–0.6 | Optional sideways scramble; 0 disables (not built yet). |
| `pose_in_s`, `pose_out_s` | 0.06 / 0.12 | 0.02–0.3 | Blend of the climb pose over the layers below, in and out. |
| `hang`, `pull`, `vault_rise`, `vault_fall`, `scramble` |  |  | Pose shapes (body pitch and joint angles) for each move. |
| `scrabble_hz`, `scrabble_deg` |  |  | Paws scrabbling at the wall during a scramble: strokes per second and swing. |

### land.ron

| Field | Default | Range | Meaning |
|---|---|---|---|
| `soft_fall_speed_mps` | 5.5 | 3–9 | Below this impact speed: no penalty (≈1.5 m fall at default gravity). |
| `stagger_fall_speed_mps` | 12.0 | 8–20 | Above this: stagger even with good input. |
| `flow_angle_deg` | 45 | 15–90 | Input within this of velocity counts as flowing on. |
| `flow_speed_keep` | 0.85 | 0.5–1.0 | Speed kept on a flowing landing. |
| `absorb_window_s` | 0.25 | 0.1–0.4 | Prowl pressed this long before impact absorbs. |
| `absorb_speed_keep` | 0.95 | 0.6–1.0 | Speed kept on an absorb. |
| `hard_speed_keep` | 0.3 | 0–0.7 | Speed kept on a hard landing. |
| `hard_recovery_s` | 0.3 | 0.1–0.8 | Reduced control after a hard landing. |

### camera.ron

| Field | Default | Range | Meaning |
|---|---|---|---|
| `distance_m` | 1.6 | 0.8–4.0 | Follow distance. |
| `height_m` | 0.45 | 0.2–1.2 | Pivot height above cat root. |
| `collision_radius_m` | 0.1 | 0.05–0.25 | Camera sphere cast radius. |
| `fov_base_deg` | 70 | 55–90 | Vertical FOV at rest. |
| `fov_max_deg` | 82 | 60–105 | Vertical FOV at gallop cap. |
| `fov_smooth_s` | 0.35 | 0.05–1.0 | FOV smoothing time. |
| `follow_smooth_s` | 0.12 | 0–0.5 | Horizontal follow smoothing. |
| `follow_smooth_vertical_s` | 0.25 | 0–0.8 | Vertical follow smoothing. |
| `max_lag_m` | 0.6 | 0.1–1.5 | Max distance the target may trail the cat. |
| `look_ahead_time_s` | 0.15 | 0–0.5 | Look-ahead = speed × this. |
| `look_ahead_max_m` | 1.0 | 0–2.5 | Cap on look-ahead. |
| `auto_align_delay_s` | 1.5 | 0.5–5 | Idle time before auto-align. |
| `auto_align_rate_degps` | 90 | 0–360 | Auto-align speed; 0 disables. |
| `bob_amplitude_m` | 0.01 | 0–0.04 | Gait bob at gallop. |
| `bob_per_stride` | 1.0 | 0.5–2 | Bob cycles per stride. |
| `land_dip_m` | 0.05 | 0–0.15 | Camera dip on landing (scaled by impact speed). |
| `land_dip_time_s` | 0.2 | 0.05–0.5 | Dip and recover duration. |
| `climb_pull_back_m` | 0.5 | 0–1.5 | Extra distance during climbs. |
| `pitch_min_deg` | -60 | -89–0 | Lowest camera pitch. |
| `pitch_max_deg` | 70 | 0–89 | Highest camera pitch. |
| `motion_scale` | 1.0 | 0–1 | Comfort multiplier for FOV change, bob and dip. |

### input.ron

| Field | Default | Range | Meaning |
|---|---|---|---|
| `stick_deadzone` | 0.15 | 0.05–0.3 | Inner radial dead zone. |
| `stick_outer_deadzone` | 0.95 | 0.8–1.0 | Deflection treated as full. |
| `stick_curve_exponent` | 1.5 | 1.0–3.0 | Move response curve. |
| `stick_trot_threshold` | 0.5 | 0.2–0.8 | Deflection above which the cat trots. |
| `stick_gallop_threshold` | 1.01 | 0.85–1.01 | Deflection for gallop without sprint; 1.01 disables. |
| `key_smooth_s` | 0.06 | 0–0.2 | Keyboard direction smoothing. |
| `mouse_sensitivity_deg_per_count` | 0.08 | 0.01–0.5 | Mouse look. |
| `look_speed_degps` | 220 | 60–540 | Stick look at full deflection. |
| `look_curve_exponent` | 2.0 | 1.0–3.0 | Stick look curve. |
| `invert_y` | false | bool | |
| `sprint_toggle` | true | bool | Gamepad stick-click gallop is a toggle. |
| `debug_time_scale` | 0.25 | 0.05–1.0 | F3 slow motion speed (dev builds). |

## Crates that could help (checked against crates.io on 2026-12-15)

"Supports 0.20" means the latest published version depends on `bevy = ^0.20` (and `avian3d = ^0.8`
where relevant), read from the crates.io dependency list. Not yet built in catsim.

| Crate | Latest | Bevy 0.20 today? | Use for catsim |
|---|---|---|---|
| `bevy-tnua` + `bevy-tnua-avian3d` | 0.33.2 / 0.13.2 | Yes (bevy ^0.20, avian3d ^0.8) | Floating character controller with built-in coyote time, jump buffering-friendly actions, variable jump, dash, crouch, climb and wall-slide basis. Its jump has "shorten extra gravity" and "fall extra gravity", matching section 4. Strong first candidate for run-momentum and jump-feel; we add gait and charge logic on top. |
| `bevy_ahoy` | 0.3.0 | Yes (bevy ^0.20, avian3d ^0.8) | Kinematic, Quake/Source-style character controller (step-up, ground snapping; ledge features unverified). Young; worth a comparison spike against tnua for ledge/mantle work. |
| avian3d built-ins | 0.8 | Yes (in use) | `SpatialQuery` shape casts for ledge probes and camera collision; avian's kinematic character controller example if we write our own. |
| `leafwing-input-manager` | 0.22.0 | Yes (bevy ^0.20) | Action maps with keyboard/gamepad bindings, dual-axis dead zones and processors, serialisable input maps (fits `input.ron`). |
| `bevy_enhanced_input` | 0.27.2 | Yes (bevy ^0.20) | Alternative to leafwing: Unreal-style contexts, modifiers (dead zone, curves) and conditions (hold, tap, release) — "tap vs hold Action" maps directly onto its conditions. Pick one; slight preference for this one because of tap/hold conditions. |
| `bevy-inspector-egui` | 0.38.0 | Yes (bevy ^0.20, bevy_egui ^0.43) | Live editing of tuning resources (F1 inspector). Reflect the tuning structs as `Resource`s. |
| `smooth-bevy-cameras` | 0.14.0 | **No** (bevy ^0.16) | Orbit/follow camera smoothing. Not usable; write our own follow camera (it is a small amount of code: damped follow, sphere cast, FOV lerp). |
| `bevy_dolly` | 0.0.5 | **No** (bevy ^0.15) | Camera rig composition (arm, smooth, look-at). Not usable; same conclusion. |
| `bevy_tweening` | unverified | unverified (last known: 0.13 for Bevy 0.16) | Easing for camera dip/FOV; plain exponential smoothing is enough. |

Asset hot reload of `assets/tuning/*.ron` works with Bevy's own asset server (`file_watcher`
feature) and a small custom `AssetLoader` using `ron`; no extra crate needed.

## Summary of decisions for later tasks

- run-momentum: gaits (walk/trot/gallop/prowl), two-stage acceleration, speed-dependent turn rate,
  skid, overspeed decay. Fields in `run.ron`.
- jump-feel: tap hop / hold-to-charge / running leap, gravity shaping, coyote 100 ms, buffer 120 ms,
  small air control. Fields in `jump.ron` and `land.ron`.
- climb-vault: one Action button with a priority resolver, ledge probes with limited magnetism,
  vault in stride, wall-scramble and wall-kick (no horizontal wall-run). Fields in `climb.ron`.
- flowing-camera: low third-person follow with damped lag, look-ahead, speed FOV, gait bob, landing
  dip, comfort scale; written in-house because the camera-rig crates do not support Bevy 0.20.
  Fields in `camera.ron`.
