//! Tail pose, in `PoseSet::Tail`: the tail as a counterbalance. Each of the eight tail segments is a
//! damped spring on its own yaw and pitch, so the chain lags body motion and the tip trails most.
//!
//! The body drives it three ways: its acceleration (the tail lags behind it), its turn rate and roll
//! (the tail swings to the opposite side), and its gait (lifted while running, curled low while prowling).
//! Space and signs: a tail bone points back along its parent's +Z; positive yaw swings the tip towards +X
//! (the cat's right) and positive pitch lowers it.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::capture::{AddCaptureScene, CaptureScene, ScriptedInput};
use crate::cat::Cat;
use crate::movement::Movement;
use crate::tuning::register_tuning;

use super::PoseSet;

const TAIL_BONES: [&str; 8] = [
    "tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_7", "tail_8",
];
/// Longest physics step of the spring chain, s; longer frames are split to keep it stable.
const MAX_SUBSTEP: f32 = 1.0 / 120.0;

/// Tail knobs; angles in degrees, accelerations in the body's frame.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct TailTuning {
    /// Spring stiffness of the first segment, 1/s².
    pub stiffness_base: f32,
    /// Each further segment's stiffness is the previous one's times this, so the tip is the loosest.
    pub stiffness_falloff: f32,
    /// Damping of every segment, 1/s.
    pub damping: f32,
    /// Sideways lag: rad/s² of segment yaw per m/s² of sideways body acceleration.
    pub lateral_accel_gain: f32,
    /// Forward lag: rad/s² of segment pitch per m/s² of forward acceleration (speeding up lifts the tail).
    pub forward_accel_gain: f32,
    /// Vertical lag: rad/s² of segment pitch per m/s² of upward acceleration (a jump drops the tail).
    pub vertical_accel_gain: f32,
    /// Whole-tail swing opposite to a turn, degrees per rad/s of turn rate.
    pub turn_swing_deg_per_radps: f32,
    /// Whole-tail swing opposite to body roll, rad per rad of roll.
    pub roll_swing_gain: f32,
    /// Most one segment may yaw from rest.
    pub max_yaw_deg: f32,
    /// Most one segment may pitch from its pose.
    pub max_pitch_deg: f32,
    /// Ground speed at which the tail is fully lifted, m/s.
    pub lift_full_speed_mps: f32,
    /// Lift of the tail base at full speed, degrees.
    pub lift_base_deg: f32,
    /// Extra upward curl per segment at full speed, degrees.
    pub lift_curl_deg: f32,
    /// How far the base drops while fully prowling, degrees.
    pub prowl_base_deg: f32,
    /// Upward curl per segment while fully prowling, degrees (the tip hooks up off the ground).
    pub prowl_curl_deg: f32,
    /// Slow side-to-side wave along the tail at rest, degrees per segment.
    pub idle_sway_deg: f32,
    pub idle_sway_hz: f32,
    /// Smoothing of the body signals read from the fixed-step physics, s.
    pub signal_smoothing_s: f32,
}

impl Default for TailTuning {
    fn default() -> Self {
        Self {
            stiffness_base: 90.0,
            stiffness_falloff: 0.82,
            damping: 9.0,
            lateral_accel_gain: 0.9,
            forward_accel_gain: 0.9,
            vertical_accel_gain: 0.5,
            turn_swing_deg_per_radps: 22.0,
            roll_swing_gain: 1.2,
            max_yaw_deg: 22.0,
            max_pitch_deg: 30.0,
            lift_full_speed_mps: 5.0,
            lift_base_deg: 38.0,
            lift_curl_deg: 2.0,
            prowl_base_deg: 20.0,
            prowl_curl_deg: 7.0,
            idle_sway_deg: 5.0,
            idle_sway_hz: 0.5,
            signal_smoothing_s: 0.06,
        }
    }
}

/// The spring chain's state, on the cat root.
#[derive(Component, Debug, Clone, Default)]
struct TailState {
    yaw: [f32; 8],
    yaw_vel: [f32; 8],
    pitch: [f32; 8],
    pitch_vel: [f32; 8],
    /// Low-passed body signals and their previous values, for differentiating.
    smooth: Option<Signals>,
}

/// The body's motion in its own frame.
#[derive(Debug, Clone, Copy, Default)]
struct Signals {
    /// Velocity in the body frame (-Z is forward), m/s.
    velocity: Vec3,
    /// Unwrapped heading, rad.
    yaw: f32,
    /// Sideways lean of the body's up axis (negative when leaning right).
    lean: f32,
}

/// What the body is doing this frame, as the chain sees it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Drive {
    accel: Vec3,
    turn_rate: f32,
    lean: f32,
    speed: f32,
    crouch: f32,
    time: f32,
}

pub struct TailPosePlugin;

impl Plugin for TailPosePlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<TailTuning>(app, "tail");
        app.add_observer(add_tail_state)
            .add_systems(PostUpdate, pose_tail.in_set(PoseSet::Tail))
            .add_capture_scene(turn_scene())
            .add_capture_scene(prowl_scene());
    }
}

fn add_tail_state(add: On<Add<Cat>>, mut commands: Commands) {
    commands.entity(add.entity).insert(TailState::default());
}

fn wrap(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

fn pose_tail(
    time: Res<Time>,
    tuning: Res<TailTuning>,
    mut cats: Query<(&Transform, &Movement, &mut TailState), With<Cat>>,
    mut bones: Query<(&Name, &mut Transform), Without<Cat>>,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    for (root, movement, mut state) in &mut cats {
        let forward = root.rotation * Vec3::NEG_Z;
        let now = Signals {
            velocity: root.rotation.inverse() * movement.velocity,
            yaw: (-forward.x).atan2(-forward.z),
            lean: (root.rotation.inverse() * Vec3::Y).x,
        };
        let drive = match &mut state.smooth {
            None => {
                state.smooth = Some(now);
                Drive::default()
            }
            Some(prev) => {
                let a = 1.0 - (-dt / tuning.signal_smoothing_s.max(1e-3)).exp();
                let old = *prev;
                prev.velocity = old.velocity.lerp(now.velocity, a);
                prev.yaw = old.yaw + wrap(now.yaw - old.yaw) * a;
                prev.lean = old.lean + (now.lean - old.lean) * a;
                Drive {
                    // Velocity is in the body frame, so a turning body makes it rotate; the lag we want is
                    // of the tail against the body, which the frame change already shows.
                    accel: (prev.velocity - old.velocity) / dt,
                    turn_rate: wrap(prev.yaw - old.yaw) / dt,
                    lean: prev.lean,
                    speed: movement.ground_speed,
                    crouch: movement.crouch,
                    time: time.elapsed_secs(),
                }
            }
        };
        step_chain(&mut state, &tuning, &drive, dt);
        // The cat is one skeleton, so the bones are found by name.
        for (name, mut transform) in &mut bones {
            if let Some(i) = TAIL_BONES.iter().position(|b| *b == name.as_str()) {
                transform.rotation = Quat::from_rotation_y(state.yaw[i])
                    * Quat::from_rotation_x(rest_pitch(i) + state.pitch[i]);
            }
        }
    }
}

/// A segment's rest pitch, rad (see `BONES`: the base droops 35°, later segments curl up 6° each).
fn rest_pitch(i: usize) -> f32 {
    if i == 0 { 35f32 } else { -6f32 }.to_radians()
}

/// Where the pose layer wants segment `i`'s yaw and pitch to settle, rad (pitch relative to rest).
fn targets(i: usize, tuning: &TailTuning, drive: &Drive) -> (f32, f32) {
    let n = TAIL_BONES.len() as f32;
    let swing = drive.turn_rate * tuning.turn_swing_deg_per_radps.to_radians()
        + drive.lean * tuning.roll_swing_gain;
    let sway = (drive.time * std::f32::consts::TAU * tuning.idle_sway_hz - i as f32 * 0.7).sin()
        * tuning.idle_sway_deg.to_radians()
        * (1.0 - (drive.speed / tuning.lift_full_speed_mps.max(0.1)).clamp(0.0, 1.0));
    let yaw = swing / n + sway;

    let lift = (drive.speed / tuning.lift_full_speed_mps.max(0.1)).clamp(0.0, 1.0);
    let lift = lift * lift * (3.0 - 2.0 * lift);
    let crouch = drive.crouch.clamp(0.0, 1.0);
    let pitch = if i == 0 {
        crouch * tuning.prowl_base_deg - lift * tuning.lift_base_deg
    } else {
        -crouch * tuning.prowl_curl_deg - lift * tuning.lift_curl_deg
    };
    (yaw, pitch.to_radians())
}

/// Advances the chain by `dt`.
fn step_chain(state: &mut TailState, tuning: &TailTuning, drive: &Drive, dt: f32) {
    let steps = (dt / MAX_SUBSTEP).ceil().clamp(1.0, 16.0);
    let h = dt / steps;
    let max_yaw = tuning.max_yaw_deg.to_radians();
    let max_pitch = tuning.max_pitch_deg.to_radians();
    // The tail lags the body: a body accelerating one way leaves the tail swinging the other.
    let yaw_drive = -drive.accel.x * tuning.lateral_accel_gain;
    let pitch_drive =
        drive.accel.z * tuning.forward_accel_gain + drive.accel.y * tuning.vertical_accel_gain;
    for _ in 0..steps as usize {
        let mut k = tuning.stiffness_base;
        for i in 0..TAIL_BONES.len() {
            let (yaw_t, pitch_t) = targets(i, tuning, drive);
            let a = -k * (state.yaw[i] - yaw_t) - tuning.damping * state.yaw_vel[i] + yaw_drive;
            state.yaw_vel[i] += a * h;
            state.yaw[i] += state.yaw_vel[i] * h;
            let a =
                -k * (state.pitch[i] - pitch_t) - tuning.damping * state.pitch_vel[i] + pitch_drive;
            state.pitch_vel[i] += a * h;
            state.pitch[i] += state.pitch_vel[i] * h;
            state.yaw[i] = state.yaw[i].clamp(-max_yaw, max_yaw);
            state.pitch[i] = state.pitch[i].clamp(pitch_t - max_pitch, pitch_t + max_pitch);
            k *= tuning.stiffness_falloff;
        }
    }
}

/// Run to the right across the view, then veer away from the camera. The camera looks along -Z, so the
/// controller's camera-relative "right" is +X.
fn turn_scene() -> CaptureScene {
    let at = crate::cat::CAT_SPAWN;
    CaptureScene::new("tail-turn", vec![0.7])
        .with_camera(at + Vec3::new(1.2, 0.5, 2.0), at + Vec3::new(1.2, 0.0, 0.0))
        .with_inputs(vec![
            ScriptedInput::at(0.0).moving(Vec2::X),
            ScriptedInput::at(0.5).moving(Vec2::new(0.3, -1.0)),
        ])
}

/// Prowl slowly to the right across the view, side on.
fn prowl_scene() -> CaptureScene {
    let at = crate::cat::CAT_SPAWN;
    CaptureScene::new("tail-prowl", vec![1.0])
        .with_camera(
            at + Vec3::new(0.3, 0.3, 1.0),
            at + Vec3::new(0.3, 0.12, 0.0),
        )
        .with_inputs(vec![ScriptedInput::at(0.0).moving(Vec2::X).prowling()])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settle(drive: Drive) -> TailState {
        let mut state = TailState::default();
        for _ in 0..600 {
            step_chain(&mut state, &TailTuning::default(), &drive, 1.0 / 60.0);
        }
        state
    }

    #[test]
    fn still_tail_rests() {
        let state = settle(Drive::default());
        assert!(state.yaw.iter().all(|y| y.abs() < 0.1));
        assert!(state.pitch.iter().all(|p| p.abs() < 1e-3));
    }

    #[test]
    fn turning_swings_the_tail_opposite_and_running_lifts_it() {
        let turning = settle(Drive {
            turn_rate: 2.0,
            ..default()
        });
        assert!(turning.yaw.iter().sum::<f32>() > 0.1);
        let right = settle(Drive {
            turn_rate: -2.0,
            ..default()
        });
        assert!(right.yaw.iter().sum::<f32>() < -0.1);
        let running = settle(Drive {
            speed: 5.0,
            ..default()
        });
        assert!(running.pitch[0] < -0.5);
    }

    #[test]
    fn prowl_lowers_the_base_and_hooks_the_tip() {
        let state = settle(Drive {
            crouch: 1.0,
            ..default()
        });
        assert!(state.pitch[0] > 0.2 && state.pitch[7] < -0.05);
    }

    #[test]
    fn sideways_acceleration_lags_the_tail() {
        let mut state = TailState::default();
        let drive = Drive {
            accel: Vec3::new(-10.0, 0.0, 0.0),
            ..default()
        };
        for _ in 0..10 {
            step_chain(&mut state, &TailTuning::default(), &drive, 1.0 / 60.0);
        }
        assert!(state.yaw[7] > 0.05, "tip swings out to the right");
    }

    #[test]
    fn long_frames_stay_finite() {
        let mut state = TailState::default();
        let drive = Drive {
            accel: Vec3::splat(500.0),
            ..default()
        };
        step_chain(&mut state, &TailTuning::default(), &drive, 0.5);
        assert!(state.yaw.iter().chain(&state.pitch).all(|a| a.is_finite()));
    }

    #[test]
    fn tuning_file_matches_default() {
        let text = include_str!("../../assets/tuning/tail.ron");
        let parsed: TailTuning = ron::from_str(text).unwrap();
        assert_eq!(parsed, TailTuning::default());
    }
}
