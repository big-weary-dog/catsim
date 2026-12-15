//! Jumping and air control: charge, take-off, coyote time, buffering, gravity shaping and aim assist.
//!
//! A press of jump on the ground puts the cat in `Crouch` and charges; releasing springs it. A quick tap
//! (released within `tap_time_s`) is a short hop that keeps the run speed; holding longer slows the cat to
//! a creep and grows the jump's height from `hop_height_m` to `max_height_m`, and, with the stick held,
//! its reach from `hop_reach_m` to `max_reach_m` (the cat's limits in `docs/design/cat-motion.md`). At a
//! gallop a press leaps at once (`run_leap_height_m`), keeping the speed. The run speed carries into every
//! jump.
//!
//! A press counts for `buffer_time_s` (so one made just before touch-down fires on landing), and the
//! ground counts for `coyote_time_s` after the paws leave it, except after a jump. In the air the stick
//! steers a little (`air_accel_mps2`, at most `air_max_steer_mps` off the take-off velocity), and gravity
//! is shaped for a snappy arc: `gravity_rise_mult` going up, `apex_gravity_mult` near the top,
//! `gravity_fall_mult` coming down, capped at `max_fall_speed_mps`. Take-off speed comes from the height,
//! so the arc's top is the height asked for.
//!
//! Aim assist: at take-off the arc is traced through the world; if it would land short of, past or
//! beside a platform top within `aim_assist_radius_m`, the horizontal take-off velocity is pulled
//! towards one that lands on it, by `aim_assist_strength` (0 disables).
//!
//! The take-off and the air are written into the Tnua motor after the walk basis (`body`) computes
//! it, replacing the basis's float spring while the cat leaves the ground; Tnua's own coyote timer is
//! cut short so `Movement::grounded` reads the paws' real contact and coyote time is this file's. Knobs
//! are in `JumpTuning` (`assets/tuning/jump.ron`, see `docs/design/parkour-controls.md`).

use std::f32::consts::FRAC_PI_2;

use avian3d::prelude::*;
use bevy::prelude::*;
use bevy_tnua::basis_capabilities::TnuaBasisWithGround;
use bevy_tnua::builtins::TnuaBuiltinWalk;
use bevy_tnua::prelude::*;
use bevy_tnua::{TnuaMotor, TnuaPipelineSystems, TnuaUserControlsSystems, TnuaVelChange};
use serde::{Deserialize, Serialize};

use super::MoveSet;
use super::body::{BODY_RADIUS_M, CatControl};
use super::run::RunTuning;
use super::state::{MoveState, Movement};
use crate::capture::{AddCaptureScene, CaptureScene, ScriptedInput};
use crate::cat::Cat;
use crate::input::CatInput;
use crate::tuning::register_tuning;

/// Stick deflection below this counts as no input.
const DEADZONE: f32 = 0.05;
/// A launched jump cannot land sooner than this, s, while the paws clear the float spring's reach.
const MIN_FLIGHT_S: f32 = 0.05;
/// Time step of the traced arc, s.
const TRACE_DT: f32 = 1.0 / 60.0;
/// The traced arc stops after this long, s.
const TRACE_MAX_S: f32 = 3.0;
/// Aim assist only takes tops at least this far above where the arc lands, m (not the floor it lands on).
const ASSIST_MIN_STEP_M: f32 = 0.1;
/// Aim assist only takes tops the paws clear by this much at the arc's top, m.
const ASSIST_CLEARANCE_M: f32 = 0.05;
/// Aim assist aims this far in from the edge of a top it finds, m.
const ASSIST_INSET_M: f32 = 0.2;
/// A top counts as level within this, m.
const ASSIST_LEVEL_M: f32 = 0.02;
/// Up-component of a surface normal above which it counts as a top.
const TOP_NORMAL_Y: f32 = 0.7;

/// Jump tuning, `assets/tuning/jump.ron`.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct JumpTuning {
    /// Gravity multiplier while rising.
    pub gravity_rise_mult: f32,
    /// Gravity multiplier while falling.
    pub gravity_fall_mult: f32,
    /// Gravity multiplier near the top of the arc.
    pub apex_gravity_mult: f32,
    /// Vertical speed, either way, below which apex gravity applies.
    pub apex_speed_threshold_mps: f32,
    /// Fastest fall.
    pub max_fall_speed_mps: f32,
    /// Height of a tap, m (rise of the body).
    pub hop_height_m: f32,
    /// Height of a full charge, m.
    pub max_height_m: f32,
    /// Flat-ground reach of a tap with the stick held, m, on top of the run speed carried.
    pub hop_reach_m: f32,
    /// Flat-ground reach of a full charge with the stick held, m.
    pub max_reach_m: f32,
    /// Height of the leap a press makes at a gallop, m.
    pub run_leap_height_m: f32,
    /// A press released within this is a tap: a hop with no slow-down.
    pub tap_time_s: f32,
    /// Hold time after the tap to charge fully.
    pub charge_time_s: f32,
    /// Creep speed while charging past the tap.
    pub charge_move_speed_mps: f32,
    /// Share of the horizontal run speed that carries into a jump.
    pub run_carry: f32,
    /// After walking off an edge, a jump still counts for this long.
    pub coyote_time_s: f32,
    /// A press counts for this long, so one made just before landing fires on touch-down.
    pub buffer_time_s: f32,
    /// Air steering acceleration.
    pub air_accel_mps2: f32,
    /// Most the air steering may change the take-off velocity.
    pub air_max_steer_mps: f32,
    /// How far aim assist pulls a jump onto a platform top near its landing, 0 (off) to 1 (onto it).
    pub aim_assist_strength: f32,
    /// How far from the predicted landing aim assist looks for a top, m.
    pub aim_assist_radius_m: f32,
}

impl Default for JumpTuning {
    fn default() -> Self {
        Self {
            gravity_rise_mult: 1.6,
            gravity_fall_mult: 2.4,
            apex_gravity_mult: 0.6,
            apex_speed_threshold_mps: 0.6,
            max_fall_speed_mps: 18.0,
            hop_height_m: 0.3,
            max_height_m: 0.86,
            hop_reach_m: 0.4,
            max_reach_m: 1.7,
            run_leap_height_m: 0.5,
            tap_time_s: 0.1,
            charge_time_s: 0.45,
            charge_move_speed_mps: 0.4,
            run_carry: 1.0,
            coyote_time_s: 0.1,
            buffer_time_s: 0.12,
            air_accel_mps2: 4.0,
            air_max_steer_mps: 1.2,
            aim_assist_strength: 0.5,
            aim_assist_radius_m: 0.5,
        }
    }
}

/// What kind of jump to launch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JumpKind {
    /// From a standstill or a trot, charged from 0 (a tap) to 1 (full).
    Charged(f32),
    /// A gallop's running leap.
    Leap,
}

impl JumpTuning {
    /// How far a jump held for `held_s` has charged, 0 to 1: nothing within the tap, full after
    /// `charge_time_s` more.
    pub fn charge(&self, held_s: f32) -> f32 {
        ((held_s - self.tap_time_s) / self.charge_time_s.max(1e-3)).clamp(0.0, 1.0)
    }

    /// Rise of the body for a jump, m.
    pub fn height(&self, kind: JumpKind) -> f32 {
        match kind {
            JumpKind::Charged(charge) => self.hop_height_m.lerp(self.max_height_m, charge),
            JumpKind::Leap => self.run_leap_height_m,
        }
    }

    /// Gravity multiplier at vertical speed `vy`.
    pub fn gravity_mult(&self, vy: f32) -> f32 {
        if vy.abs() < self.apex_speed_threshold_mps {
            self.apex_gravity_mult
        } else if vy > 0.0 {
            self.gravity_rise_mult
        } else {
            self.gravity_fall_mult
        }
    }

    /// Upward take-off speed that tops out `height` m up under the shaped gravity (`g` m/s² base).
    pub fn launch_speed(&self, height: f32, g: f32) -> f32 {
        let band = self.apex_speed_threshold_mps;
        // Height gained while slowing through the apex band.
        let apex_rise = band * band / (2.0 * g * self.apex_gravity_mult);
        if height <= apex_rise {
            (2.0 * g * self.apex_gravity_mult * height).sqrt()
        } else {
            (2.0 * g * self.gravity_rise_mult * (height - apex_rise) + band * band).sqrt()
        }
    }

    /// One step of the shaped vertical fall: the next vertical speed.
    fn fall_step(&self, vy: f32, g: f32, dt: f32) -> f32 {
        (vy - g * self.gravity_mult(vy) * dt).max(-self.max_fall_speed_mps)
    }

    /// Seconds from a take-off at `vy` until the body has come back down to `drop` m below its start
    /// (negative: above). `None` if the arc never gets there.
    pub fn flight_time(&self, vy: f32, drop: f32, g: f32) -> Option<f32> {
        let (mut y, mut vy, mut t) = (0.0, vy, 0.0);
        while t < TRACE_MAX_S {
            vy = self.fall_step(vy, g, TRACE_DT);
            y += vy * TRACE_DT;
            t += TRACE_DT;
            if vy < 0.0 && y <= -drop {
                return Some(t);
            }
        }
        None
    }

    /// Take-off velocity: upward from the height, plus the carried run velocity and, along `aim` (a unit
    /// horizontal direction as x/z, or zero for straight up), the speed to cover the reach on flat ground.
    pub fn launch_velocity(&self, kind: JumpKind, run_velocity: Vec2, aim: Vec2, g: f32) -> Vec3 {
        let vy = self.launch_speed(self.height(kind), g);
        let reach = match kind {
            JumpKind::Charged(charge) => self.hop_reach_m.lerp(self.max_reach_m, charge),
            JumpKind::Leap => 0.0,
        };
        let time = self.flight_time(vy, 0.0, g).unwrap_or(1.0);
        let horizontal = run_velocity * self.run_carry + aim * reach / time;
        Vec3::new(horizontal.x, vy, horizontal.y)
    }

    /// Aim assist: from the paws at `feet` taking off at `velocity`, traces the arc with `ray(from, to)`
    /// (the first hit's point and normal along the segment) and, if a top lies near the landing,
    /// returns the velocity pulled towards one that lands on it. Otherwise returns `velocity`.
    pub fn assist(
        &self,
        feet: Vec3,
        velocity: Vec3,
        g: f32,
        ray: impl Fn(Vec3, Vec3) -> Option<(Vec3, Vec3)>,
    ) -> Vec3 {
        let horizontal = velocity.xz();
        if self.aim_assist_strength <= 0.0 || horizontal.length() < DEADZONE {
            return velocity;
        }
        // Trace the arc to where it meets the world.
        let (mut at, mut vy, mut t, mut top) = (feet, velocity.y, 0.0, feet.y);
        let landing = loop {
            if t >= TRACE_MAX_S {
                return velocity;
            }
            vy = self.fall_step(vy, g, TRACE_DT);
            let next = at + Vec3::new(horizontal.x, vy, horizontal.y) * TRACE_DT;
            top = top.max(next.y);
            // Only the way down can land (the rise starts at the paws' own ground).
            if let Some((point, _)) = (vy < 0.0).then(|| ray(at, next)).flatten() {
                break point;
            }
            at = next;
            t += TRACE_DT;
        };
        // Look for tops around it, nearest first.
        let forward = horizontal.normalize();
        let radius = self.aim_assist_radius_m;
        let mut offsets = vec![Vec2::ZERO];
        for ring in [0.5, 1.0] {
            for i in 0..8 {
                let angle = i as f32 * std::f32::consts::TAU / 8.0;
                offsets.push(Vec2::from_angle(angle) * radius * ring);
            }
        }
        let top_at = |xz: Vec2| {
            ray(
                Vec3::new(xz.x, top, xz.y),
                Vec3::new(xz.x, landing.y + ASSIST_MIN_STEP_M, xz.y),
            )
            .filter(|(_, normal)| normal.y > TOP_NORMAL_Y)
            .map(|(point, _)| point.y)
        };
        let target = offsets.into_iter().find_map(|offset| {
            let xz = landing.xz() + offset;
            let y = top_at(xz).filter(|y| *y < top - ASSIST_CLEARANCE_M)?;
            // Aim a little further onto the top, and only if it is still there.
            let inward = offset.try_normalize().unwrap_or(forward);
            let inset = xz + inward * ASSIST_INSET_M;
            let level = top_at(inset).filter(|y2| (y2 - y).abs() < ASSIST_LEVEL_M)?;
            Some(Vec3::new(inset.x, level, inset.y))
        });
        let Some(target) = target else {
            return velocity;
        };
        let Some(time) = self.flight_time(velocity.y, feet.y - target.y, g) else {
            return velocity;
        };
        let wanted = (target.xz() - feet.xz()) / time;
        let pulled = horizontal.lerp(wanted, self.aim_assist_strength.min(1.0));
        Vec3::new(pulled.x, velocity.y, pulled.y)
    }
}

/// Press timing: how long ago jump was pressed, and how long since the paws touched the ground.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct JumpTimers {
    /// Seconds since an unused press; `None` once used, or before any.
    pub since_press: Option<f32>,
    /// Seconds since the paws were on the ground; `None` after a jump, so a jump gives no coyote time.
    pub since_ground: Option<f32>,
}

impl JumpTimers {
    /// Advances by `dt`, noting the ground and a fresh press.
    pub fn tick(&mut self, dt: f32, grounded: bool, pressed: bool) {
        self.since_press = if pressed {
            Some(0.0)
        } else {
            self.since_press.map(|t| t + dt)
        };
        self.since_ground = if grounded {
            Some(0.0)
        } else {
            self.since_ground.map(|t| t + dt)
        };
    }

    /// A press is waiting, made at most `buffer_time_s` ago.
    pub fn buffered(&self, tuning: &JumpTuning) -> bool {
        self.since_press.is_some_and(|t| t <= tuning.buffer_time_s)
    }

    /// The ground still counts: on it, or off it for at most `coyote_time_s` without jumping.
    pub fn can_jump(&self, tuning: &JumpTuning) -> bool {
        self.since_ground.is_some_and(|t| t <= tuning.coyote_time_s)
    }

    /// Marks the press used and the ground left by a jump.
    pub fn launch(&mut self) {
        self.since_press = None;
        self.since_ground = None;
    }
}

/// A cat's jump: charging, the take-off and the flight.
#[derive(Component, Debug, Clone, Default)]
pub struct Jump {
    /// Seconds the jump has been held since the charge began; `None` when not charging.
    pub charging: Option<f32>,
    /// Seconds since a jump took off; `None` when not in a jump's flight.
    pub flight: Option<f32>,
    timers: JumpTimers,
    /// Whether jump was held last step, for press edges in the fixed step.
    held: bool,
    /// Velocity to take off with this step.
    launch: Option<Vec3>,
    /// Horizontal velocity when the paws left the ground, as x/z, which air steering is measured from.
    takeoff: Option<Vec2>,
    /// The state and its time before `MoveSet::Decide`, so a state held through it keeps its time.
    before: (MoveState, f32),
}

pub struct JumpPlugin;

impl Plugin for JumpPlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<JumpTuning>(app, "jump");
        app.add_observer(add_jump)
            .configure_sets(
                FixedUpdate,
                (
                    JumpSet::Steer
                        .in_set(TnuaUserControlsSystems)
                        .after(MoveSet::Act),
                    JumpSet::Air
                        .after(TnuaPipelineSystems::Logic)
                        .before(TnuaPipelineSystems::Motors),
                ),
            )
            .add_systems(
                FixedUpdate,
                (
                    remember_state.after(MoveSet::Sense).before(MoveSet::Decide),
                    decide_jump.after(MoveSet::Decide).before(MoveSet::Act),
                    creep_while_charging.in_set(JumpSet::Steer),
                    fly.in_set(JumpSet::Air),
                ),
            )
            // Side on to the placeholder camera, the cat faces +X (screen right).
            // Trot, tap: a short hop that keeps the run speed.
            .add_capture_scene(
                CaptureScene::new(
                    "jump-tap",
                    vec![0.55, 0.65, 0.72, 0.8, 0.88, 0.96, 1.05, 1.2],
                )
                .starting_at(Vec3::new(-2.0, 0.3, 0.0), -FRAC_PI_2)
                .with_inputs(vec![
                    ScriptedInput::at(0.0).moving(Vec2::X),
                    ScriptedInput::at(0.6).moving(Vec2::X).jumping(),
                    ScriptedInput::at(0.65).moving(Vec2::X),
                ]),
            )
            // Stand, hold jump with the stick forward: coil, creep, then spring high and far.
            .add_capture_scene(
                CaptureScene::new(
                    "jump-charged",
                    vec![0.15, 0.5, 0.9, 1.05, 1.2, 1.35, 1.5, 1.65, 1.9],
                )
                .starting_at(Vec3::new(-1.5, 0.3, 0.0), -FRAC_PI_2)
                .with_inputs(vec![
                    ScriptedInput::at(0.2).moving(Vec2::X).jumping(),
                    ScriptedInput::at(1.0),
                ]),
            )
            // On the playground's gap row: from 0.6 m platform 2, a charged jump over the 1.5 m gap to
            // platform 3, steering on in the air.
            .add_capture_scene(
                CaptureScene::new("jump-gap", vec![0.05, 0.5, 0.85, 1.0, 1.15, 1.3, 1.45, 1.7])
                    .starting_at(Vec3::new(-8.4, 0.85, 23.0), -FRAC_PI_2)
                    .with_camera(Vec3::new(-6.8, 1.2, 27.0), Vec3::new(-6.8, 0.7, 23.0))
                    .with_inputs(vec![
                        ScriptedInput::at(0.1).moving(Vec2::X).jumping(),
                        ScriptedInput::at(0.8).moving(Vec2::X),
                    ]),
            );
    }
}

/// Where the jump writes into the Tnua pipeline.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum JumpSet {
    /// After `run` sets the walk basis: slow it to a creep while charging.
    Steer,
    /// After the walk basis computes the motor: take-off and air.
    Air,
}

fn add_jump(add: On<Add<Cat>>, mut commands: Commands) {
    commands.entity(add.entity).insert(Jump::default());
}

fn remember_state(mut cats: Query<(&mut Jump, &Movement), With<Cat>>) {
    for (mut jump, movement) in &mut cats {
        jump.before = (movement.state, movement.time_in_state);
    }
}

/// The stick as a horizontal world direction (x/z) scaled by its deflection, from the camera's facing.
fn stick_world(input: &CatInput, camera: Option<&GlobalTransform>) -> Vec2 {
    let forward = camera
        .map(|camera| camera.forward().as_vec3().xz())
        .and_then(Vec2::try_normalize)
        .unwrap_or(Vec2::NEG_Y);
    // Right of a ground direction (x, z) is (-z, x).
    let right = Vec2::new(-forward.y, forward.x);
    let wanted = right * input.move_dir.x + forward * input.move_dir.y;
    if wanted.length() <= DEADZONE {
        Vec2::ZERO
    } else {
        wanted
    }
}

/// What `decide_jump` reads and writes on each cat.
type DecidingCat = (
    Entity,
    &'static mut Jump,
    &'static mut Movement,
    &'static Transform,
);

#[allow(clippy::too_many_arguments)]
fn decide_jump(
    time: Res<Time>,
    input: Res<CatInput>,
    tuning: Res<JumpTuning>,
    run: Res<RunTuning>,
    gravity: Res<Gravity>,
    spatial: SpatialQuery,
    camera: Query<&GlobalTransform, With<Camera3d>>,
    mut cats: Query<DecidingCat, With<Cat>>,
) {
    let dt = time.delta_secs();
    let g = gravity.0.length();
    let stick = stick_world(&input, camera.iter().next());
    for (entity, mut jump, mut movement, transform) in &mut cats {
        let jump = &mut *jump;
        let pressed = input.jump && !jump.held;
        jump.held = input.jump;

        if let Some(flight) = &mut jump.flight {
            *flight += dt;
            if movement.grounded && movement.velocity.y <= 0.0 && *flight > MIN_FLIGHT_S {
                jump.flight = None;
            }
        }
        let on_ground = movement.grounded && jump.flight.is_none();
        jump.timers.tick(dt, on_ground, pressed);
        let (before, before_time) = jump.before;
        // Only from the gaits and the air; other moves (hang, climb, landing) keep the button.
        let free = before.is_grounded_gait() || before == MoveState::Airborne;

        let mut kind = None;
        if let Some(held) = jump.charging {
            if !on_ground || !free {
                // Crept off an edge or taken over: spring with what is charged, if the ground still counts.
                jump.charging = None;
                if free && jump.timers.can_jump(&tuning) {
                    kind = Some(JumpKind::Charged(tuning.charge(held)));
                }
            } else if input.jump {
                jump.charging = Some(held + dt);
            } else {
                jump.charging = None;
                kind = Some(JumpKind::Charged(tuning.charge(held)));
            }
        } else if free && jump.timers.buffered(&tuning) && jump.timers.can_jump(&tuning) {
            jump.timers.since_press = None;
            if movement.ground_speed > run.trot_gallop_mps {
                kind = Some(JumpKind::Leap);
            } else if !on_ground || !input.jump {
                // In coyote time, or a press already let go (buffered while landing): hop now.
                kind = Some(JumpKind::Charged(0.0));
            } else {
                jump.charging = Some(0.0);
            }
        }

        if let Some(kind) = kind {
            let horizontal = movement.velocity.xz();
            let aim = stick.normalize_or_zero();
            let velocity = tuning.launch_velocity(kind, horizontal, aim, g);
            let feet = transform.translation - Vec3::Y * (BODY_RADIUS_M + run.step_height_m);
            let filter = SpatialQueryFilter::from_excluded_entities([entity]);
            let velocity = tuning.assist(feet, velocity, g, |from, to| {
                let (direction, length) = Dir3::new_and_length(to - from).ok()?;
                let hit = spatial.cast_ray(from, direction, length, true, &filter)?;
                Some((from + direction * hit.distance, hit.normal))
            });
            jump.launch = Some(velocity);
            jump.flight = Some(0.0);
            jump.takeoff = Some(velocity.xz());
            jump.timers.launch();
        }
        if on_ground {
            jump.takeoff = None;
        } else if jump.takeoff.is_none() {
            jump.takeoff = Some(movement.velocity.xz());
        }

        let state = if jump.flight.is_some() {
            Some(MoveState::Airborne)
        } else if jump.charging.is_some() {
            Some(MoveState::Crouch)
        } else {
            None
        };
        if let Some(state) = state {
            // Held through `decide_gait` (which reads the gait under it): keep the time in it.
            movement.set_state(state);
            if state == before {
                movement.time_in_state = before_time;
            }
        }
    }
}

fn creep_while_charging(
    tuning: Res<JumpTuning>,
    mut cats: Query<(&Jump, &mut TnuaController<CatControl>), With<Cat>>,
) {
    for (jump, mut controller) in &mut cats {
        if jump.charging.is_some_and(|held| held > tuning.tap_time_s) {
            let motion = &mut controller.basis.desired_motion;
            *motion = motion.clamp_length_max(tuning.charge_move_speed_mps);
        }
    }
}

/// What `fly` reads and drives on each cat.
type FlyingCat = (
    &'static mut Jump,
    &'static Movement,
    &'static mut TnuaController<CatControl>,
    &'static mut TnuaMotor,
    &'static LinearVelocity,
);

fn fly(
    time: Res<Time>,
    input: Res<CatInput>,
    tuning: Res<JumpTuning>,
    gravity: Res<Gravity>,
    camera: Query<&GlobalTransform, With<Camera3d>>,
    mut cats: Query<FlyingCat, With<Cat>>,
) {
    let dt = time.delta_secs();
    let g = gravity.0.length();
    let stick = stick_world(&input, camera.iter().next());
    for (mut jump, movement, mut controller, mut motor, velocity) in &mut cats {
        // Coyote time is ours: the walk basis reads airborne as soon as the paws leave its reach.
        TnuaBuiltinWalk::violate_coyote_time(&mut controller.basis_memory);
        let velocity = velocity.0;
        let shaped_gravity = |vy: f32| Vec3::Y * -g * (tuning.gravity_mult(vy) - 1.0);
        if let Some(launch) = jump.launch.take() {
            motor.lin = TnuaVelChange {
                acceleration: shaped_gravity(launch.y),
                boost: launch - velocity,
            };
            continue;
        }
        if jump.flight.is_none() && movement.state != MoveState::Airborne {
            continue;
        }
        // In the air, the jump owns the motor (and keeps the float spring off a jump leaving the ground).
        let mut boost = Vec3::ZERO;
        if let Some(takeoff) = jump.takeoff {
            let offset = velocity.xz() - takeoff;
            let steered = offset + stick * tuning.air_accel_mps2 * dt;
            let limit = tuning.air_max_steer_mps.max(offset.length());
            let change = steered.clamp_length_max(limit) - offset;
            boost += Vec3::new(change.x, 0.0, change.y);
        }
        if velocity.y < -tuning.max_fall_speed_mps {
            boost.y += -tuning.max_fall_speed_mps - velocity.y;
        }
        motor.lin = TnuaVelChange {
            acceleration: shaped_gravity(velocity.y),
            boost,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: f32 = 9.81;

    /// The arc's top above the take-off, stepping the shaped gravity finely.
    fn apex(tuning: &JumpTuning, vy: f32) -> f32 {
        let (mut y, mut vy) = (0.0, vy);
        let dt = 1e-4;
        while vy > 0.0 {
            vy -= G * tuning.gravity_mult(vy) * dt;
            y += vy * dt;
        }
        y
    }

    #[test]
    fn arc_height_grows_with_charge_to_the_cat_limit() {
        let tuning = JumpTuning::default();
        let mut last = 0.0;
        for i in 0..=10 {
            let kind = JumpKind::Charged(i as f32 / 10.0);
            let height = apex(&tuning, tuning.launch_speed(tuning.height(kind), G));
            assert!((height - tuning.height(kind)).abs() < 0.005, "{height}");
            assert!(height > last, "{height} after {last}");
            last = height;
        }
        // A tap hops; a full charge reaches the cat's centre-of-mass rise (cat-motion.md § 4).
        assert!((tuning.height(JumpKind::Charged(0.0)) - 0.3).abs() < 1e-6);
        assert!((last - 0.86).abs() < 0.005, "{last}");
        // Below the apex band the take-off speed still gives the height.
        assert!((apex(&tuning, tuning.launch_speed(0.01, G)) - 0.01).abs() < 0.001);
    }

    #[test]
    fn charge_waits_out_the_tap_then_fills() {
        let tuning = JumpTuning::default();
        assert_eq!(tuning.charge(0.0), 0.0);
        assert_eq!(tuning.charge(tuning.tap_time_s), 0.0);
        assert!((tuning.charge(tuning.tap_time_s + 0.225) - 0.5).abs() < 1e-5);
        assert_eq!(tuning.charge(5.0), 1.0);
    }

    #[test]
    fn reach_grows_with_charge_and_run_speed_carries() {
        let tuning = JumpTuning::default();
        let range = |kind, run: Vec2, aim: Vec2| {
            let v = tuning.launch_velocity(kind, run, aim, G);
            v.xz().length() * tuning.flight_time(v.y, 0.0, G).unwrap()
        };
        let still = range(JumpKind::Charged(1.0), Vec2::ZERO, Vec2::ZERO);
        assert!(still < 1e-6, "straight up went {still}");
        let full = range(JumpKind::Charged(1.0), Vec2::ZERO, Vec2::X);
        assert!((full - 1.7).abs() < 0.01, "{full}");
        let tap = range(JumpKind::Charged(0.0), Vec2::ZERO, Vec2::X);
        assert!((tap - 0.4).abs() < 0.01, "{tap}");
        let v = tuning.launch_velocity(JumpKind::Leap, Vec2::new(5.0, 0.0), Vec2::X, G);
        assert_eq!(v.xz(), Vec2::new(5.0, 0.0));
    }

    #[test]
    fn falls_faster_than_it_rises() {
        let tuning = JumpTuning::default();
        let vy = tuning.launch_speed(0.5, G);
        let total = tuning.flight_time(vy, 0.0, G).unwrap();
        // The fall back to the take-off height is quicker than the rise.
        let rise = {
            let (mut vy, mut t) = (vy, 0.0);
            while vy > 0.0 {
                vy = tuning.fall_step(vy, G, TRACE_DT);
                t += TRACE_DT;
            }
            t
        };
        assert!(total - rise < rise, "rise {rise} of {total}");
        assert_eq!(tuning.fall_step(-30.0, G, TRACE_DT), -18.0);
    }

    const DT: f32 = 1.0 / 60.0;

    /// Steps timers through `frames` of (grounded, pressed); returns whether a jump could fire after.
    fn fires(steps: &[(bool, bool)]) -> bool {
        let tuning = JumpTuning::default();
        let mut timers = JumpTimers::default();
        for &(grounded, pressed) in steps {
            timers.tick(DT, grounded, pressed);
        }
        timers.buffered(&tuning) && timers.can_jump(&tuning)
    }

    fn frames(n: usize, step: (bool, bool)) -> Vec<(bool, bool)> {
        vec![step; n]
    }

    #[test]
    fn coyote_time_counts_briefly_after_leaving_the_ground() {
        const AIR: (bool, bool) = (false, false);
        // A press 5 frames (83 ms) after the paws leave the ground: still a jump. 8 frames (133 ms): too late.
        let late = |n| {
            [
                frames(10, (true, false)),
                frames(n, AIR),
                vec![(false, true)],
            ]
            .concat()
        };
        assert!(fires(&late(4)));
        assert!(!fires(&late(7)));
        // Never on the ground: no jump.
        assert!(!fires(&[AIR, (false, true)]));
        // After a jump there is no coyote time.
        let tuning = JumpTuning::default();
        let mut timers = JumpTimers::default();
        timers.tick(DT, true, true);
        timers.launch();
        timers.tick(DT, false, true);
        assert!(!timers.can_jump(&tuning));
    }

    #[test]
    fn a_press_just_before_landing_fires_on_touch_down() {
        const AIR: (bool, bool) = (false, false);
        const GROUND: (bool, bool) = (true, false);
        // Pressed 5 frames (83 ms) before landing: buffered. 8 frames (133 ms): forgotten.
        let early = |n| [vec![(false, true)], frames(n, AIR), vec![GROUND]].concat();
        assert!(fires(&early(4)));
        assert!(!fires(&early(7)));
        // Each press is used once.
        let tuning = JumpTuning::default();
        let mut timers = JumpTimers::default();
        timers.tick(DT, true, true);
        assert!(timers.buffered(&tuning));
        timers.launch();
        timers.tick(DT, true, false);
        assert!(!timers.buffered(&tuning));
    }

    /// A world of one box top, `top` m high over x in [`from`, `to`], everything else open.
    fn ledge(top: f32, from: f32, to: f32) -> impl Fn(Vec3, Vec3) -> Option<(Vec3, Vec3)> {
        move |a: Vec3, b: Vec3| {
            // Only straight-down rays and arc segments; find where the segment crosses y = top over the box,
            // or the box's near wall, or the floor at 0.
            let cross = |y: f32| {
                if (a.y - y) * (b.y - y) > 0.0 || a.y == b.y {
                    return None;
                }
                let t = (a.y - y) / (a.y - b.y);
                Some(a.lerp(b, t))
            };
            if let Some(p) = cross(top).filter(|p| p.x >= from && p.x <= to && a.y > b.y) {
                return Some((p, Vec3::Y));
            }
            if a.x < from && b.x >= from {
                let t = (from - a.x) / (b.x - a.x);
                let p = a.lerp(b, t);
                if p.y < top {
                    return Some((p, Vec3::NEG_X));
                }
            }
            cross(0.0).filter(|_| a.y > b.y).map(|p| (p, Vec3::Y))
        }
    }

    #[test]
    fn aim_assist_pulls_a_short_jump_onto_the_platform() {
        let tuning = JumpTuning::default();
        let world = ledge(0.6, 2.0, 4.0);
        // From the floor, a jump up to 0.86 m that would come down 0.2 m short of the box's edge.
        let vy = tuning.launch_speed(0.86, G);
        let short = Vec3::new(1.8 / tuning.flight_time(vy, 0.0, G).unwrap(), vy, 0.0);
        let assisted = tuning.assist(Vec3::ZERO, short, G, &world);
        assert!(assisted.x > short.x, "{assisted}");
        assert_eq!(assisted.y, vy);
        let full = JumpTuning {
            aim_assist_strength: 1.0,
            ..default()
        };
        let onto = full.assist(Vec3::ZERO, short, G, &world);
        let time = tuning.flight_time(vy, -0.6, G).unwrap();
        let lands = onto.x * time;
        assert!((2.0..2.5).contains(&lands), "lands at {lands}");
        // Off, or with no top in reach, nothing changes.
        let off = JumpTuning {
            aim_assist_strength: 0.0,
            ..default()
        };
        assert_eq!(off.assist(Vec3::ZERO, short, G, &world), short);
        let far = Vec3::new(0.2, vy, 0.0);
        assert_eq!(tuning.assist(Vec3::ZERO, far, G, &world), far);
        // A jump already landing on the top is left alone.
        let good = Vec3::new(4.0, vy, 0.0);
        assert_eq!(tuning.assist(Vec3::ZERO, good, G, &world), good);
    }

    #[test]
    fn tuning_file_holds_the_defaults() {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/tuning/jump.ron"),
        )
        .unwrap();
        assert_eq!(
            ron::from_str::<JumpTuning>(&text).unwrap(),
            JumpTuning::default()
        );
    }

    mod physics {
        use std::time::Duration;

        use bevy::time::TimeUpdateStrategy;

        use super::*;
        use crate::movement::body::BodyPlugin;
        use crate::movement::run::RunPlugin;
        use crate::movement::state::StatePlugin;

        /// The floor, and a 0.6 m platform from x = 2 to 4 (wide along z).
        fn app() -> App {
            let mut app = App::new();
            app.add_plugins((
                MinimalPlugins,
                TransformPlugin,
                AssetPlugin::default(),
                bevy::mesh::MeshPlugin,
                PhysicsPlugins::default(),
            ))
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
                DT as f64,
            )))
            .insert_resource(Time::<Fixed>::from_hz(60.0))
            .init_resource::<CatInput>()
            .configure_sets(
                FixedUpdate,
                (MoveSet::Sense, MoveSet::Decide, MoveSet::Act).chain(),
            )
            .add_plugins((StatePlugin, BodyPlugin, RunPlugin, JumpPlugin));
            app.world_mut()
                .spawn((RigidBody::Static, Collider::half_space(Vec3::Y)));
            app.world_mut().spawn((
                RigidBody::Static,
                Collider::cuboid(2.0, 0.6, 10.0),
                Transform::from_xyz(3.0, 0.3, 0.0),
            ));
            app.finish();
            app.cleanup();
            app
        }

        fn step(app: &mut App, secs: f32, set: impl Fn(&mut CatInput)) {
            set(&mut app.world_mut().resource_mut::<CatInput>());
            for _ in 0..(secs / DT).round() as usize {
                app.update();
            }
        }

        /// Spawns the cat at `at` facing +X and lets it settle.
        fn spawn_cat(app: &mut App, at: Vec3) -> Entity {
            let cat = app
                .world_mut()
                .spawn((
                    Cat,
                    Transform::from_translation(at)
                        .with_rotation(Quat::from_rotation_y(-FRAC_PI_2)),
                ))
                .id();
            step(app, 1.0, |_| {});
            cat
        }

        /// Steps 2 s from setting the input; returns the highest the body rose.
        fn rise(app: &mut App, cat: Entity, set: impl Fn(&mut CatInput)) -> f32 {
            let start = app.world().get::<Transform>(cat).unwrap().translation.y;
            let mut top = start;
            set(&mut app.world_mut().resource_mut::<CatInput>());
            for _ in 0..120 {
                app.update();
                top = top.max(app.world().get::<Transform>(cat).unwrap().translation.y);
            }
            top - start
        }

        #[test]
        fn tap_hops_and_full_charge_springs_high() {
            let mut app = app();
            let cat = spawn_cat(&mut app, Vec3::new(-3.0, 0.4, 0.0));
            step(&mut app, 2.0 * DT, |input| input.jump = true);
            let state = app.world().get::<Movement>(cat).unwrap().state;
            assert_eq!(state, MoveState::Crouch);
            let hop = rise(&mut app, cat, |input| input.jump = false);
            assert!((hop - 0.3).abs() < 0.04, "hop {hop}");

            step(&mut app, 0.7, |input| input.jump = true);
            let movement = app.world().get::<Movement>(cat).unwrap();
            assert_eq!(movement.state, MoveState::Crouch);
            assert!(movement.grounded);
            let high = rise(&mut app, cat, |input| input.jump = false);
            assert!((high - 0.86).abs() < 0.05, "high {high}");
            let movement = app.world().get::<Movement>(cat).unwrap();
            assert!(movement.grounded && movement.state == MoveState::Idle);
        }

        #[test]
        fn charged_jump_with_the_stick_lands_on_the_platform() {
            let mut app = app();
            // With no camera the stick's +y is -Z, and its +x is +X.
            let cat = spawn_cat(&mut app, Vec3::new(0.5, 0.4, 0.0));
            step(&mut app, 0.6, |input| {
                input.jump = true;
                input.move_dir = Vec2::X;
            });
            // Let go of jump, and of the stick once down, so it does not run on off the far edge.
            step(&mut app, 0.6, |input| input.jump = false);
            step(&mut app, 1.0, |input| *input = CatInput::default());
            let position = app.world().get::<Transform>(cat).unwrap().translation;
            assert!(position.y > 0.75 && position.x > 2.0, "at {position}");
        }

        #[test]
        fn coyote_jump_after_running_off_the_platform() {
            let mut app = app();
            let cat = spawn_cat(&mut app, Vec3::new(3.0, 1.0, 0.0));
            // Trot off the far edge (x = 4); press as soon as the paws have left.
            app.world_mut().resource_mut::<CatInput>().move_dir = Vec2::X;
            let mut frames = 0;
            while app.world().get::<Movement>(cat).unwrap().grounded {
                app.update();
                frames += 1;
                assert!(frames < 120, "never left the platform");
            }
            step(&mut app, 2.0 * DT, |_| {});
            let falling = app.world().get::<Movement>(cat).unwrap().velocity.y;
            step(&mut app, DT, |input| input.jump = true);
            step(&mut app, 2.0 * DT, |input| input.jump = false);
            let rising = app.world().get::<Movement>(cat).unwrap().velocity.y;
            assert!(falling < 0.1 && rising > 1.0, "{falling} then {rising}");
        }
    }
}
