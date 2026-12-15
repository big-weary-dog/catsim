//! Ground locomotion: walk, trot, gallop, prowl and crouch, turning and speed carry.
//!
//! `MoveSet::Decide` picks the gait from `CatInput` and ground contact. `MoveSet::Act` ramps the speed
//! towards the gait's cap (fast off the mark, slower up to a gallop, crisp stops), turns the body
//! towards the wanted direction at a rate that falls with speed, and moves the cat along its heading.
//! Knobs are in `RunTuning` (`assets/tuning/run.ron`, see `docs/design/parkour-controls.md`).

use std::f32::consts::FRAC_PI_2;

use bevy::prelude::*;
use bevy_tnua::builtins::TnuaBuiltinWalk;
use bevy_tnua::prelude::*;
use serde::{Deserialize, Serialize};

use super::MoveSet;
use super::body::CatControl;
use super::state::{MoveState, Movement};
use crate::capture::{AddCaptureScene, CaptureScene, ScriptedInput};
use crate::cat::Cat;
use crate::input::CatInput;
use crate::tuning::register_tuning;

/// Stick deflection below this counts as no input.
const DEADZONE: f32 = 0.05;
/// Below this horizontal speed, m/s, the cat counts as standing still.
const STILL_MPS: f32 = 0.05;

/// Ground locomotion tuning, `assets/tuning/run.ron`.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct RunTuning {
    /// Walk gait cap, m/s, reached at `stick_trot_threshold` deflection.
    pub walk_speed_mps: f32,
    /// Trot gait cap (default keyboard speed), m/s.
    pub trot_speed_mps: f32,
    /// Gallop gait cap (sprint), m/s.
    pub gallop_speed_mps: f32,
    /// Crouched creep cap, m/s.
    pub prowl_speed_mps: f32,
    /// Acceleration up to the trot cap.
    pub accel_start_mps2: f32,
    /// Acceleration from the trot cap to the gallop cap.
    pub accel_gallop_mps2: f32,
    /// Deceleration with no input.
    pub decel_release_mps2: f32,
    /// Deceleration with input facing away from the heading.
    pub decel_brake_mps2: f32,
    /// Decay of speed above the current gait's cap.
    pub overspeed_decay_mps2: f32,
    /// Max heading change at walk speed and below.
    pub turn_rate_walk_degps: f32,
    /// Max heading change at gallop speed (interpolated by speed in between).
    pub turn_rate_gallop_degps: f32,
    /// Steps climbed with no input: the gap the body floats above the ground.
    pub step_height_m: f32,
    /// Steepest walkable slope.
    pub max_slope_deg: f32,
    /// Time to go from standing to fully low, and back.
    pub crouch_time_s: f32,
    /// Stick deflection above which the cat trots.
    pub stick_trot_threshold: f32,
    /// Stick deflection for a gallop without sprint; above 1 disables.
    pub stick_gallop_threshold: f32,
}

impl Default for RunTuning {
    fn default() -> Self {
        Self {
            walk_speed_mps: 0.9,
            trot_speed_mps: 2.5,
            gallop_speed_mps: 5.0,
            prowl_speed_mps: 0.6,
            accel_start_mps2: 20.0,
            accel_gallop_mps2: 5.0,
            decel_release_mps2: 18.0,
            decel_brake_mps2: 28.0,
            overspeed_decay_mps2: 4.0,
            turn_rate_walk_degps: 720.0,
            turn_rate_gallop_degps: 220.0,
            step_height_m: 0.08,
            max_slope_deg: 50.0,
            crouch_time_s: 0.3,
            stick_trot_threshold: 0.5,
            stick_gallop_threshold: 1.01,
        }
    }
}

impl RunTuning {
    /// Picks the grounded gait from the input and the current horizontal speed.
    pub fn gait(&self, deflection: f32, prowl: bool, sprint: bool, speed: f32) -> MoveState {
        let moving = deflection > DEADZONE;
        if prowl {
            return if moving {
                MoveState::Prowl
            } else {
                MoveState::Crouch
            };
        }
        if !moving {
            // Coasting to a stop: name the gait by the speed still carried.
            return if speed > self.trot_speed_mps + 0.1 {
                MoveState::Gallop
            } else if speed > self.walk_speed_mps + 0.1 {
                MoveState::Trot
            } else if speed > STILL_MPS {
                MoveState::Walk
            } else {
                MoveState::Idle
            };
        }
        if sprint || deflection >= self.stick_gallop_threshold {
            MoveState::Gallop
        } else if deflection >= self.stick_trot_threshold {
            MoveState::Trot
        } else {
            MoveState::Walk
        }
    }

    /// The speed the gait drives towards, m/s.
    pub fn gait_speed(&self, gait: MoveState, deflection: f32) -> f32 {
        if deflection <= DEADZONE {
            return 0.0;
        }
        match gait {
            MoveState::Prowl => self.prowl_speed_mps,
            MoveState::Walk => {
                self.walk_speed_mps * (deflection / self.stick_trot_threshold).min(1.0)
            }
            MoveState::Trot => self.trot_speed_mps,
            MoveState::Gallop => self.gallop_speed_mps,
            _ => 0.0,
        }
    }

    /// Moves `speed` towards `target` over `dt`: `accel_start` up to the trot cap, `accel_gallop`
    /// above it; braking or release deceleration down to a stop; slow decay of overspeed.
    pub fn ramp_speed(&self, speed: f32, target: f32, braking: bool, dt: f32) -> f32 {
        if target > speed {
            let mut speed = speed;
            let mut dt = dt;
            if speed < self.trot_speed_mps {
                let to_trot = (self.trot_speed_mps - speed) / self.accel_start_mps2;
                if dt <= to_trot {
                    return (speed + self.accel_start_mps2 * dt).min(target);
                }
                speed = self.trot_speed_mps;
                dt -= to_trot;
            }
            (speed + self.accel_gallop_mps2 * dt).min(target)
        } else {
            let decel = if target > 0.0 {
                self.overspeed_decay_mps2
            } else if braking {
                self.decel_brake_mps2
            } else {
                self.decel_release_mps2
            };
            (speed - decel * dt).max(target)
        }
    }

    /// Max heading change at `speed`, rad/s: the walk rate up to walk speed, falling linearly to the
    /// gallop rate at gallop speed.
    pub fn turn_rate(&self, speed: f32) -> f32 {
        let t = ((speed - self.walk_speed_mps) / (self.gallop_speed_mps - self.walk_speed_mps))
            .clamp(0.0, 1.0);
        self.turn_rate_walk_degps
            .lerp(self.turn_rate_gallop_degps, t)
            .to_radians()
    }
}

/// Turns `heading` (a yaw, rad) towards `wanted` by at most `max_step` rad, the short way round.
pub fn turn_toward(heading: f32, wanted: f32, max_step: f32) -> f32 {
    let diff = angle_diff(heading, wanted);
    if diff.abs() <= max_step {
        wanted
    } else {
        heading + max_step.copysign(diff)
    }
}

/// `to - from`, wrapped into [-π, π].
fn angle_diff(from: f32, to: f32) -> f32 {
    (to - from + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Yaw of a horizontal direction, with yaw 0 facing -Z (the cat's forward).
fn yaw_of(dir: Vec3) -> f32 {
    (-dir.x).atan2(-dir.z)
}

fn dir_of(yaw: f32) -> Vec3 {
    Vec3::new(-yaw.sin(), 0.0, -yaw.cos())
}

/// The direction the body runs in, rad of yaw. Turns at a limited rate; the body follows it.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct Heading(pub f32);

pub struct RunPlugin;

impl Plugin for RunPlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<RunTuning>(app, "run");
        app.add_observer(add_heading)
            .add_systems(FixedUpdate, decide_gait.in_set(MoveSet::Decide))
            .add_systems(FixedUpdate, run.in_set(MoveSet::Act))
            // Side-on to the placeholder camera, the cat starts facing +X (screen right).
            .add_capture_scene(
                CaptureScene::new("run", vec![0.3, 1.0, 1.6])
                    .starting_at(Vec3::new(-2.5, 0.3, 0.0), -FRAC_PI_2)
                    .with_inputs(vec![ScriptedInput::at(0.0).moving(Vec2::X)]),
            )
            .add_capture_scene(
                CaptureScene::new("prowl", vec![0.5, 1.5])
                    .starting_at(Vec3::new(-0.6, 0.3, 0.0), -FRAC_PI_2)
                    .with_inputs(vec![ScriptedInput::at(0.0).moving(Vec2::X).prowling()]),
            );
    }
}

fn add_heading(add: On<Add<Cat>>, mut commands: Commands, transforms: Query<&Transform>) {
    let yaw = transforms
        .get(add.entity)
        .map_or(0.0, |transform| yaw_of(transform.forward().as_vec3()));
    commands.entity(add.entity).insert(Heading(yaw));
}

fn decide_gait(
    input: Res<CatInput>,
    tuning: Res<RunTuning>,
    mut cats: Query<&mut Movement, With<Cat>>,
) {
    for mut movement in &mut cats {
        let state = movement.state;
        if !movement.grounded {
            if state.is_grounded_gait() {
                movement.set_state(MoveState::Airborne);
            }
            continue;
        }
        if state.is_grounded_gait() || state == MoveState::Airborne {
            let gait = tuning.gait(
                input.move_dir.length(),
                input.prowl,
                input.sprint,
                movement.ground_speed,
            );
            movement.set_state(gait);
        }
    }
}

/// The camera's facing flattened onto the ground, as (forward, right).
fn camera_basis(camera: Option<&GlobalTransform>) -> (Vec3, Vec3) {
    let forward = camera
        .map(|camera| camera.forward().as_vec3())
        .unwrap_or(Vec3::NEG_Z);
    let forward = Vec3::new(forward.x, 0.0, forward.z)
        .try_normalize()
        .unwrap_or(Vec3::NEG_Z);
    (forward, forward.cross(Vec3::Y))
}

fn run(
    time: Res<Time>,
    input: Res<CatInput>,
    tuning: Res<RunTuning>,
    camera: Query<&GlobalTransform, With<Camera3d>>,
    mut cats: Query<
        (
            &mut Movement,
            &mut Heading,
            &mut TnuaController<CatControl>,
            &Transform,
        ),
        With<Cat>,
    >,
) {
    let dt = time.delta_secs();
    let (forward, right) = camera_basis(camera.iter().next());
    let wanted = right * input.move_dir.x + forward * input.move_dir.y;
    let deflection = input.move_dir.length();

    for (mut movement, mut heading, mut controller, transform) in &mut cats {
        controller.initiate_action_feeding();
        let state = movement.state;

        let low = matches!(state, MoveState::Prowl | MoveState::Crouch);
        let crouch_step = dt / tuning.crouch_time_s.max(1e-3);
        movement.crouch = if low {
            (movement.crouch + crouch_step).min(1.0)
        } else {
            (movement.crouch - crouch_step).max(0.0)
        };

        if !state.is_grounded_gait() {
            // In the air (or in another move's hands): keep the speed and heading we had.
            controller.basis = TnuaBuiltinWalk {
                desired_motion: Vec3::new(movement.velocity.x, 0.0, movement.velocity.z),
                desired_forward: Dir3::new(dir_of(heading.0)).ok(),
            };
            continue;
        }

        let speed = movement.ground_speed;
        let mut target = tuning.gait_speed(state, deflection);
        let mut braking = false;
        if deflection <= DEADZONE {
            // Nothing to turn towards: keep the facing the body has (which may have been set from outside).
            heading.0 = yaw_of(transform.forward().as_vec3());
        } else {
            let wanted_yaw = yaw_of(wanted);
            heading.0 = turn_toward(heading.0, wanted_yaw, tuning.turn_rate(speed) * dt);
            // Running where the body faces: a cat facing away from where it wants to go slows
            // down while it turns, and brakes hard when it faces the other way.
            let alignment = angle_diff(heading.0, wanted_yaw).cos();
            braking = alignment < 0.0;
            target *= alignment.max(0.0);
        }
        let speed = tuning.ramp_speed(speed, target, braking, dt);

        controller.basis = TnuaBuiltinWalk {
            desired_motion: dir_of(heading.0) * speed,
            desired_forward: Dir3::new(dir_of(heading.0)).ok(),
        };
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    const DT: f32 = 1.0 / 60.0;

    /// Seconds of ramping from `from` until within 1 cm/s of `target`.
    fn time_to(tuning: &RunTuning, from: f32, target: f32) -> f32 {
        let mut speed = from;
        let mut t = 0.0;
        while (speed - target).abs() > 0.01 {
            speed = tuning.ramp_speed(speed, target, false, DT);
            t += DT;
            assert!(t < 10.0, "never reached {target}");
        }
        t
    }

    #[test]
    fn bursts_to_trot_then_earns_the_gallop() {
        let tuning = RunTuning::default();
        let to_trot = time_to(&tuning, 0.0, tuning.trot_speed_mps);
        assert!((0.1..=0.15).contains(&to_trot), "to trot in {to_trot} s");
        let to_gallop = time_to(&tuning, 0.0, tuning.gallop_speed_mps);
        let expected = 2.5 / 20.0 + 2.5 / 5.0;
        assert!((to_gallop - expected).abs() < 2.0 * DT, "{to_gallop} s");
    }

    #[test]
    fn ramp_crosses_trot_cap_within_one_step() {
        let tuning = RunTuning::default();
        // 0.05 s left to the trot cap at 20 m/s², then 0.05 s at 5 m/s².
        let speed = tuning.ramp_speed(1.5, 5.0, false, 0.1);
        assert!((speed - (2.5 + 0.25)).abs() < 1e-5, "{speed}");
    }

    #[test]
    fn stops_faster_than_it_starts_and_brakes_hardest() {
        let tuning = RunTuning::default();
        let release = tuning.ramp_speed(2.5, 0.0, false, 0.1);
        let brake = tuning.ramp_speed(2.5, 0.0, true, 0.1);
        assert!((release - (2.5 - 1.8)).abs() < 1e-5);
        assert_eq!(brake, 0.0);
        assert_eq!(tuning.ramp_speed(0.1, 0.0, false, 0.1), 0.0);
    }

    #[test]
    fn overspeed_bleeds_off_slowly() {
        let tuning = RunTuning::default();
        let speed = tuning.ramp_speed(5.0, 2.5, false, 0.5);
        assert!((speed - 3.0).abs() < 1e-5, "{speed}");
        assert_eq!(tuning.ramp_speed(2.6, 2.5, false, 0.5), 2.5);
    }

    #[test]
    fn turn_rate_falls_with_speed() {
        let tuning = RunTuning::default();
        assert_eq!(tuning.turn_rate(0.0), 720f32.to_radians());
        assert_eq!(tuning.turn_rate(tuning.walk_speed_mps), 720f32.to_radians());
        assert!((tuning.turn_rate(tuning.gallop_speed_mps) - 220f32.to_radians()).abs() < 1e-5);
        assert!((tuning.turn_rate(20.0) - 220f32.to_radians()).abs() < 1e-5);
        let mid = (tuning.walk_speed_mps + tuning.gallop_speed_mps) / 2.0;
        assert!((tuning.turn_rate(mid) - 470f32.to_radians()).abs() < 1e-4);
    }

    #[test]
    fn turns_the_short_way_and_stops_on_target() {
        assert_eq!(turn_toward(0.0, 1.0, 0.25), 0.25);
        assert_eq!(turn_toward(0.0, -1.0, 0.25), -0.25);
        assert_eq!(turn_toward(0.0, 0.1, 0.25), 0.1);
        // From just left of behind to just right of behind is a short step across ±π.
        let turned = turn_toward(PI - 0.1, -PI + 0.1, 0.5);
        assert!((angle_diff(turned, -PI + 0.1)).abs() < 1e-5);
    }

    #[test]
    fn quarter_turn_takes_believable_time() {
        let tuning = RunTuning::default();
        let turns = |speed: f32| {
            let mut heading = 0.0;
            let mut steps = 0;
            while (heading - FRAC_PI_2).abs() > 1e-4 {
                heading = turn_toward(heading, FRAC_PI_2, tuning.turn_rate(speed) * DT);
                steps += 1;
            }
            steps as f32 * DT
        };
        // A standing pivot of 90° takes a few frames; at a gallop it takes most of half a second.
        assert!((0.1..=0.3).contains(&turns(0.0)), "{}", turns(0.0));
        assert!((0.35..=0.5).contains(&turns(5.0)), "{}", turns(5.0));
    }

    #[test]
    fn yaw_round_trips_and_faces_minus_z() {
        assert_eq!(yaw_of(Vec3::NEG_Z), 0.0);
        for yaw in [-2.0, -0.5, 0.0, 1.0, 3.0] {
            assert!((yaw_of(dir_of(yaw)) - yaw).abs() < 1e-5);
        }
        assert!((dir_of(FRAC_PI_2) - Vec3::NEG_X).length() < 1e-5);
    }

    #[test]
    fn gait_follows_input() {
        let tuning = RunTuning::default();
        assert_eq!(tuning.gait(0.0, false, false, 0.0), MoveState::Idle);
        assert_eq!(tuning.gait(0.3, false, false, 0.0), MoveState::Walk);
        assert_eq!(tuning.gait(1.0, false, false, 0.0), MoveState::Trot);
        assert_eq!(tuning.gait(1.0, false, true, 0.0), MoveState::Gallop);
        assert_eq!(tuning.gait(1.0, true, true, 0.0), MoveState::Prowl);
        assert_eq!(tuning.gait(0.0, true, false, 0.0), MoveState::Crouch);
        assert_eq!(tuning.gait(0.0, false, false, 4.0), MoveState::Gallop);
        assert_eq!(tuning.gait_speed(MoveState::Walk, 0.25), 0.45);
        assert_eq!(tuning.gait_speed(MoveState::Prowl, 1.0), 0.6);
    }
}
