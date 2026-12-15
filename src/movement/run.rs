//! Ground locomotion: walk, trot, gallop, prowl and crouch, turning and speed carry.
//!
//! `MoveSet::Decide` names the gait from the speed the cat carries (with hysteresis, so it doesn't
//! flicker at a boundary), or prowl/crouch when prowl is held. `MoveSet::Act` ramps the speed towards
//! the cap the input asks for (fast off the mark, slower up to a gallop, crisp stops), turns the body
//! towards the wanted direction at a rate that falls with speed, and moves the cat along its heading.
//! Reversing at a gallop skids to a stop first; reversing from (nearly) still is a quick pivot.
//!
//! Slopes and small steps are the Tnua controller's (`body`): the body floats `step_height_m` over the
//! ground and walks slopes up to `max_slope_deg`. Knobs are in `RunTuning` (`assets/tuning/run.ron`,
//! see `docs/design/parkour-controls.md` and `docs/design/cat-motion.md`).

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
    /// Heading change of a pivot: turning far round from (nearly) still.
    pub pivot_rate_degps: f32,
    /// Pivots start only at or below this speed.
    pub pivot_max_speed_mps: f32,
    /// Input this far from the heading starts a pivot.
    pub pivot_angle_deg: f32,
    /// Input this far from the heading at speed starts a skid: brake hard, then turn.
    pub skid_angle_deg: f32,
    /// Skids only at or above this speed.
    pub skid_min_speed_mps: f32,
    /// Skid duration before turning.
    pub skid_time_s: f32,
    /// A walk reads as a trot above this speed plus `gait_hysteresis_mps`, and back below it.
    pub walk_trot_mps: f32,
    /// A trot reads as a gallop above this speed plus `gait_hysteresis_mps`, and back below it. Above
    /// the trot cap, so a steady trot never reads as a gallop.
    pub trot_gallop_mps: f32,
    /// Speed band over a gait boundary in which the gait holds.
    pub gait_hysteresis_mps: f32,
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
            pivot_rate_degps: 1080.0,
            pivot_max_speed_mps: 0.5,
            pivot_angle_deg: 120.0,
            skid_angle_deg: 135.0,
            skid_min_speed_mps: 4.0,
            skid_time_s: 0.18,
            walk_trot_mps: 1.0,
            trot_gallop_mps: 2.55,
            gait_hysteresis_mps: 0.1,
            step_height_m: 0.08,
            max_slope_deg: 50.0,
            crouch_time_s: 0.3,
            stick_trot_threshold: 0.5,
            stick_gallop_threshold: 1.01,
        }
    }
}

impl RunTuning {
    /// Names the grounded gait from prowl and the horizontal speed carried, holding `current` while
    /// the speed stays within `gait_hysteresis_mps` over a boundary.
    pub fn gait(&self, current: MoveState, deflection: f32, prowl: bool, speed: f32) -> MoveState {
        let moving = deflection > DEADZONE;
        if prowl {
            return if moving {
                MoveState::Prowl
            } else {
                MoveState::Crouch
            };
        }
        if !moving && speed <= STILL_MPS {
            return MoveState::Idle;
        }
        // A boundary is crossed upwards above `at + hysteresis`, downwards below `at`.
        let rank = |gait| match gait {
            MoveState::Trot => 1,
            MoveState::Gallop => 2,
            _ => 0,
        };
        let held = rank(current);
        let above = |at: f32, rank: u8| {
            let up = if held >= rank {
                at
            } else {
                at + self.gait_hysteresis_mps
            };
            speed > up
        };
        if above(self.trot_gallop_mps, 2) {
            MoveState::Gallop
        } else if above(self.walk_trot_mps, 1) {
            MoveState::Trot
        } else {
            MoveState::Walk
        }
    }

    /// The speed the input asks for, m/s: walk scaled by light stick deflection, trot, gallop on
    /// sprint (or a full stick past `stick_gallop_threshold`), or the prowl creep.
    pub fn target_speed(&self, deflection: f32, prowl: bool, sprint: bool) -> f32 {
        if deflection <= DEADZONE {
            0.0
        } else if prowl {
            self.prowl_speed_mps
        } else if sprint || deflection >= self.stick_gallop_threshold {
            self.gallop_speed_mps
        } else if deflection >= self.stick_trot_threshold {
            self.trot_speed_mps
        } else {
            self.walk_speed_mps * (deflection / self.stick_trot_threshold).min(1.0)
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

    /// One step of running with input: from `heading` (yaw, rad) and `speed`, turns towards
    /// `wanted_yaw` and ramps towards `target` m/s. Returns the next turn, heading and speed.
    ///
    /// The cat runs where its body faces: facing away from where it wants to go, it slows while it
    /// turns and brakes when it faces the other way. A sharp reversal at speed skids (brakes without
    /// turning for `skid_time_s`); a far turn from still pivots at `pivot_rate_degps`.
    pub fn steer(
        &self,
        turn: RunTurn,
        heading: f32,
        speed: f32,
        wanted_yaw: f32,
        target: f32,
        dt: f32,
    ) -> (RunTurn, f32, f32) {
        let off = angle_diff(heading, wanted_yaw).abs();
        let mut turn = match turn {
            RunTurn::Skid { left_s } if left_s > 0.0 => RunTurn::Skid { left_s },
            RunTurn::Pivot if off > 0.0 => RunTurn::Pivot,
            _ => RunTurn::Free,
        };
        if turn == RunTurn::Free {
            if speed >= self.skid_min_speed_mps && off >= self.skid_angle_deg.to_radians() {
                turn = RunTurn::Skid {
                    left_s: self.skid_time_s,
                };
            } else if speed <= self.pivot_max_speed_mps && off >= self.pivot_angle_deg.to_radians()
            {
                turn = RunTurn::Pivot;
            }
        }
        let rate = match turn {
            RunTurn::Skid { left_s } => {
                let speed = self.ramp_speed(speed, 0.0, true, dt);
                return (
                    RunTurn::Skid {
                        left_s: left_s - dt,
                    },
                    heading,
                    speed,
                );
            }
            RunTurn::Pivot => self.pivot_rate_degps.to_radians(),
            RunTurn::Free => self.turn_rate(speed),
        };
        let heading = turn_toward(heading, wanted_yaw, rate * dt);
        if heading == wanted_yaw {
            turn = RunTurn::Free;
        }
        let alignment = angle_diff(heading, wanted_yaw).cos();
        let speed = self.ramp_speed(speed, target * alignment.max(0.0), alignment < 0.0, dt);
        (turn, heading, speed)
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

/// How the heading is turning, for the animation to show.
#[derive(Component, Debug, Clone, Copy, Default, PartialEq)]
pub enum RunTurn {
    /// Turning at the speed's turn rate.
    #[default]
    Free,
    /// Turning far round from (nearly) still at the pivot rate.
    Pivot,
    /// Braking hard from a sharp reversal at speed, before turning; `left_s` seconds to go.
    Skid { left_s: f32 },
}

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
            )
            // Burst to a trot, run, let go: a quick start and a quicker stop.
            .add_capture_scene(
                CaptureScene::new(
                    "run-start-stop",
                    vec![0.0, 0.05, 0.1, 0.5, 1.2, 1.25, 1.3, 1.6],
                )
                .starting_at(Vec3::new(-2.5, 0.3, 0.0), -FRAC_PI_2)
                .with_inputs(vec![
                    ScriptedInput::at(0.0).moving(Vec2::X),
                    ScriptedInput::at(1.2),
                ]),
            )
            // Trotting right, then away from the camera: the body swings round over a few frames.
            .add_capture_scene(
                CaptureScene::new("run-turn", vec![0.4, 0.6, 0.65, 0.7, 0.8, 0.9, 1.2])
                    .starting_at(Vec3::new(-2.0, 0.3, 1.0), -FRAC_PI_2)
                    .with_inputs(vec![
                        ScriptedInput::at(0.0).moving(Vec2::X),
                        ScriptedInput::at(0.6).moving(Vec2::Y),
                    ]),
            )
            // Gallop right, then hard back left: a skid to a stop, a pivot, and a gallop back.
            .add_capture_scene(
                CaptureScene::new(
                    "run-reverse",
                    vec![0.4, 0.8, 0.9, 1.0, 1.05, 1.1, 1.15, 1.3, 1.6],
                )
                .starting_at(Vec3::new(-2.5, 0.3, 0.0), -FRAC_PI_2)
                .with_inputs(vec![
                    ScriptedInput::at(0.0).moving(Vec2::X).sprinting(),
                    ScriptedInput::at(0.8).moving(Vec2::NEG_X).sprinting(),
                ]),
            );
    }
}

fn add_heading(add: On<Add<Cat>>, mut commands: Commands, transforms: Query<&Transform>) {
    let yaw = transforms
        .get(add.entity)
        .map_or(0.0, |transform| yaw_of(transform.forward().as_vec3()));
    commands
        .entity(add.entity)
        .insert((Heading(yaw), RunTurn::default()));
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
                state,
                input.move_dir.length(),
                input.prowl,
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

/// What `run` reads and drives on each cat.
type RunningCat = (
    &'static mut Movement,
    &'static mut Heading,
    &'static mut RunTurn,
    &'static mut TnuaController<CatControl>,
    &'static Transform,
);

fn run(
    time: Res<Time>,
    input: Res<CatInput>,
    tuning: Res<RunTuning>,
    camera: Query<&GlobalTransform, With<Camera3d>>,
    mut cats: Query<RunningCat, With<Cat>>,
) {
    let dt = time.delta_secs();
    let (forward, right) = camera_basis(camera.iter().next());
    let wanted = right * input.move_dir.x + forward * input.move_dir.y;
    let deflection = input.move_dir.length();
    let target = tuning.target_speed(deflection, input.prowl, input.sprint);

    for (mut movement, mut heading, mut turn, mut controller, transform) in &mut cats {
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
            *turn = RunTurn::Free;
            controller.basis = TnuaBuiltinWalk {
                desired_motion: Vec3::new(movement.velocity.x, 0.0, movement.velocity.z),
                desired_forward: Dir3::new(dir_of(heading.0)).ok(),
            };
            continue;
        }

        let speed = if deflection <= DEADZONE {
            // Nothing to turn towards: keep the facing the body has (which may have been set from outside).
            *turn = RunTurn::Free;
            heading.0 = yaw_of(transform.forward().as_vec3());
            tuning.ramp_speed(movement.ground_speed, 0.0, false, dt)
        } else {
            let (next, yaw, speed) = tuning.steer(
                *turn,
                heading.0,
                movement.ground_speed,
                yaw_of(wanted),
                target,
                dt,
            );
            *turn = next;
            heading.0 = yaw;
            speed
        };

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
    fn gait_follows_prowl_and_speed() {
        let tuning = RunTuning::default();
        let gait =
            |deflection, prowl, speed| tuning.gait(MoveState::Idle, deflection, prowl, speed);
        assert_eq!(gait(0.0, false, 0.0), MoveState::Idle);
        assert_eq!(gait(0.3, false, 0.0), MoveState::Walk);
        assert_eq!(gait(0.0, false, 0.5), MoveState::Walk);
        assert_eq!(gait(1.0, false, 2.0), MoveState::Trot);
        assert_eq!(gait(1.0, false, 4.0), MoveState::Gallop);
        assert_eq!(gait(0.0, false, 4.0), MoveState::Gallop);
        assert_eq!(gait(1.0, true, 4.0), MoveState::Prowl);
        assert_eq!(gait(0.0, true, 0.0), MoveState::Crouch);
    }

    #[test]
    fn gait_holds_across_boundaries() {
        let tuning = RunTuning::default();
        let gait = |current, speed| tuning.gait(current, 1.0, false, speed);
        // Up through walk → trot only past 1.1 m/s, back down only below 1.0 m/s.
        assert_eq!(gait(MoveState::Walk, 1.05), MoveState::Walk);
        assert_eq!(gait(MoveState::Walk, 1.15), MoveState::Trot);
        assert_eq!(gait(MoveState::Trot, 1.05), MoveState::Trot);
        assert_eq!(gait(MoveState::Trot, 0.95), MoveState::Walk);
        // Trot → gallop past 2.65 m/s, back below 2.55 m/s.
        assert_eq!(gait(MoveState::Trot, 2.6), MoveState::Trot);
        assert_eq!(gait(MoveState::Trot, 2.7), MoveState::Gallop);
        assert_eq!(gait(MoveState::Gallop, 2.6), MoveState::Gallop);
        assert_eq!(gait(MoveState::Gallop, 2.5), MoveState::Trot);
        // A steady trot at its cap, with a little measurement noise, stays a trot.
        assert_eq!(
            gait(MoveState::Trot, tuning.trot_speed_mps + 0.04),
            MoveState::Trot
        );
        // Sprinting from a standstill climbs through every gait.
        let mut state = MoveState::Idle;
        let mut seen = vec![state];
        let mut speed = 0.0;
        for _ in 0..120 {
            speed = tuning.ramp_speed(speed, tuning.gallop_speed_mps, false, DT);
            state = tuning.gait(state, 1.0, false, speed);
            if seen.last() != Some(&state) {
                seen.push(state);
            }
        }
        use MoveState::*;
        assert_eq!(seen, [Idle, Walk, Trot, Gallop]);
    }

    #[test]
    fn target_speed_follows_input() {
        let tuning = RunTuning::default();
        assert_eq!(tuning.target_speed(0.0, false, true), 0.0);
        assert_eq!(tuning.target_speed(0.25, false, false), 0.45);
        assert_eq!(tuning.target_speed(1.0, false, false), 2.5);
        assert_eq!(tuning.target_speed(1.0, false, true), 5.0);
        assert_eq!(tuning.target_speed(1.0, true, true), 0.6);
    }

    /// Steps `steer` with fixed input until `secs` have passed; returns the turn, heading and speed.
    fn steer_for(
        tuning: &RunTuning,
        mut state: (RunTurn, f32, f32),
        wanted: f32,
        target: f32,
        secs: f32,
    ) -> (RunTurn, f32, f32) {
        for _ in 0..(secs / DT).round() as usize {
            state = tuning.steer(state.0, state.1, state.2, wanted, target, DT);
        }
        state
    }

    #[test]
    fn reversing_from_still_pivots_quickly() {
        let tuning = RunTuning::default();
        let (turn, heading, speed) = tuning.steer(RunTurn::Free, 0.0, 0.0, PI, 2.5, DT);
        assert_eq!(turn, RunTurn::Pivot);
        assert!(heading.abs() > 0.0 && speed == 0.0, "{heading} {speed}");
        // 180° at the pivot rate takes 1/6 s, against a quarter second at the walk turn rate; the cat
        // doesn't move off until it faces within 90° of the way it wants.
        let (turn, heading, speed) = steer_for(&tuning, (RunTurn::Free, 0.0, 0.0), PI, 2.5, 0.1);
        assert_eq!(turn, RunTurn::Pivot);
        assert!(heading.abs() > FRAC_PI_2, "{heading}");
        assert!(speed > 0.0 && speed < 1.0, "{speed}");
        let (turn, heading, _) = steer_for(&tuning, (RunTurn::Free, 0.0, 0.0), PI, 2.5, 0.2);
        assert_eq!((turn, heading), (RunTurn::Free, PI));
        // A small turn from still is not a pivot, nor is a reversal on the move.
        assert_eq!(
            tuning.steer(RunTurn::Free, 0.0, 0.0, 1.0, 2.5, DT).0,
            RunTurn::Free
        );
        assert_eq!(
            tuning.steer(RunTurn::Free, 0.0, 2.5, PI, 2.5, DT).0,
            RunTurn::Free
        );
    }

    #[test]
    fn reversing_at_a_gallop_skids_then_turns() {
        let tuning = RunTuning::default();
        let start = (RunTurn::Free, 0.0, tuning.gallop_speed_mps);
        let (turn, heading, speed) = steer_for(&tuning, start, PI, 5.0, 0.1);
        assert!(matches!(turn, RunTurn::Skid { .. }), "{turn:?}");
        assert_eq!(heading, 0.0);
        assert!((speed - (5.0 - 28.0 * 0.1)).abs() < 1e-3, "{speed}");
        // Skidded to a stop, the cat pivots round and sets off the other way.
        let (turn, heading, speed) = steer_for(&tuning, start, PI, 5.0, 0.6);
        assert_eq!((turn, heading), (RunTurn::Free, PI));
        assert!(speed > 2.5, "{speed}");
        // A wide turn at a gallop is no skid.
        assert_eq!(
            tuning.steer(RunTurn::Free, 0.0, 5.0, FRAC_PI_2, 5.0, DT).0,
            RunTurn::Free
        );
    }

    #[test]
    fn turning_at_a_gallop_costs_speed() {
        let tuning = RunTuning::default();
        let (_, heading, speed) =
            steer_for(&tuning, (RunTurn::Free, 0.0, 5.0), FRAC_PI_2, 5.0, 0.2);
        assert!(heading > 0.5 && heading < FRAC_PI_2, "{heading}");
        assert!(speed < 5.0 && speed > 3.5, "{speed}");
    }

    #[test]
    fn tuning_file_holds_the_defaults() {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/tuning/run.ron"),
        )
        .unwrap();
        assert_eq!(
            ron::from_str::<RunTuning>(&text).unwrap(),
            RunTuning::default()
        );
    }

    mod slopes {
        use std::time::Duration;

        use avian3d::prelude::*;
        use bevy::time::TimeUpdateStrategy;

        use super::*;
        use crate::movement::body::BodyPlugin;
        use crate::movement::state::StatePlugin;

        /// A ramp rising away from the camera (towards -Z) at `slope_deg`, its foot at z = -1.
        fn app_with_ramp(slope_deg: f32) -> App {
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
            .add_plugins((StatePlugin, BodyPlugin, RunPlugin));
            let angle = slope_deg.to_radians();
            let (half_len, half_thick) = (4.0, 0.1);
            app.world_mut()
                .spawn((RigidBody::Static, Collider::half_space(Vec3::Y)));
            app.world_mut().spawn((
                RigidBody::Static,
                Collider::cuboid(4.0, 2.0 * half_thick, 2.0 * half_len),
                Transform::from_xyz(
                    0.0,
                    half_len * angle.sin() - half_thick * angle.cos(),
                    -1.0 - half_len * angle.cos(),
                )
                .with_rotation(Quat::from_rotation_x(angle)),
            ));
            app.finish();
            app.cleanup();
            app
        }

        /// Trots at the ramp for `secs` and returns where the cat got to.
        fn trot_at_ramp(slope_deg: f32, secs: f32) -> (Movement, Vec3) {
            let mut app = app_with_ramp(slope_deg);
            let cat = app
                .world_mut()
                .spawn((Cat, Transform::from_xyz(0.0, 0.4, 0.0)))
                .id();
            for _ in 0..60 {
                app.update();
            }
            app.world_mut().resource_mut::<CatInput>().move_dir = Vec2::Y;
            for _ in 0..(secs / DT).round() as usize {
                app.update();
            }
            let world = app.world();
            (
                world.get::<Movement>(cat).unwrap().clone(),
                world.get::<Transform>(cat).unwrap().translation,
            )
        }

        #[test]
        fn trots_up_a_walkable_slope() {
            let (movement, position) = trot_at_ramp(30.0, 2.0);
            assert!(movement.grounded, "{movement:?}");
            // 2 s of trot is about 4.5 m of path; most of it is up the ramp.
            assert!(position.y > 1.0, "only reached {position}");
            assert!(position.x.abs() < 0.05, "drifted to {position}");
        }

        #[test]
        fn cannot_climb_a_slope_past_max() {
            let (_, position) = trot_at_ramp(65.0, 2.0);
            assert!(position.y < 0.5, "climbed to {position}");
        }
    }
}
