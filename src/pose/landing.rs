//! Righting reflex and touch-down: two sources the solve lays over the gait and air pose (`solve.rs`).
//!
//! **Righting.** A cat in the air that is tilted away from upright turns feet-down in the order of
//! `docs/design/cat-motion.md` § 5: head first, then the front body, then the rear. The body root itself
//! turns: the controller locks the body's roll and pitch, so `right_body` sets the body's rotation
//! directly in `FixedUpdate` (only roll and pitch, only in the air, yaw left to the run code). The root
//! follows the middle of the front and rear phases; the source then adds the lead and lag about the turn
//! axis, so the head is ahead of the shoulders and the hips trail behind. The legs tuck and extend with
//! the phases: fore legs tucked and hind legs out while the front turns, the other way round for the rear.
//!
//! **Touch-down.** In `MoveState::Land` the body sinks in proportion to `Landing::strength`, shoulders
//! first and hips `hind_delay_s` later, then recovers by the end of the land; the solve's IK keeps the paws
//! where they are. In `MoveState::Roll` the cat absorbs with its fore legs, then curls up, its legs let go
//! of the ground, and turns a full somersault about the middle of its body.
//!
//! Each source comes on at full weight (its pose starts from nothing) and, held at its last frame, eases
//! out over `release_s` when its state ends. Knobs are in `LandingPoseTuning`
//! (`assets/tuning/landing_pose.ron`). Signs as in the air pose: a positive angle about a bone's +X swings
//! a hanging leg forward and lifts the nose of the spine.

use std::f32::consts::{PI, TAU};

use avian3d::prelude::{AngularVelocity, Position, Rotation};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::capture::{AddCaptureScene, CaptureScene, ScriptedInput};
use crate::cat::Cat;
use crate::cat::skeleton::{BONES, NECK, SPINE, rest_root_space};
use crate::movement::{CatBody, Landing, MoveSet, MoveState, Movement};
use crate::tuning::register_tuning;

use super::math::{Clock, smoothstep, step_toward};
use super::solve::{Shift, SourcePose, rest_local};
use super::spine;

/// Where the righting drop starts: 3 m over the 1 m tower's landing pad in row F.
const RIGHTING_DROP_START: Vec3 = Vec3::new(-9.0, 3.0, 39.5);

/// A span of time, s.
#[derive(Reflect, Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq)]
pub struct Window {
    pub start_s: f32,
    pub end_s: f32,
}

impl Window {
    const fn new(start_s: f32, end_s: f32) -> Self {
        Self { start_s, end_s }
    }

    /// 0 before the window, 1 after it, with a C1-smooth ease-in/out ramp in between.
    ///
    /// Accelerates over the first 15% of the window, turns at steady angular velocity through the
    /// middle 70%, and eases out over the last 15% (peak slope 1/0.85 ≈ 1.18× linear instead of
    /// cubic smoothstep's 1.5× spike, keeping righting spine torsion smooth).
    fn progress(self, t: f32) -> f32 {
        let span = (self.end_s - self.start_s).max(1e-6);
        let s = ((t - self.start_s) / span).clamp(0.0, 1.0);
        const K: f32 = 0.15;
        let denom = 1.0 - K;
        if s < K {
            (s * s) / (2.0 * K * denom)
        } else if s <= 1.0 - K {
            (s - 0.5 * K) / denom
        } else {
            let u = 1.0 - s;
            1.0 - (u * u) / (2.0 * K * denom)
        }
    }

    /// 0 outside the window, 1 through its middle third, eased up and down at the ends.
    fn bump(self, t: f32) -> f32 {
        let third = (self.end_s - self.start_s) / 3.0;
        smoothstep(self.start_s, self.start_s + third, t)
            * (1.0 - smoothstep(self.end_s - third, self.end_s, t))
    }
}

/// Leg joint angles added to the pose below, degrees.
#[derive(Reflect, Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq)]
#[serde(default)]
pub struct LegBend {
    pub humerus_deg: f32,
    /// Elbow; positive folds it.
    pub radius_deg: f32,
    pub front_paw_deg: f32,
    pub femur_deg: f32,
    /// Knee; negative folds it.
    pub tibia_deg: f32,
    /// Hock; positive folds it.
    pub tarsus_deg: f32,
}

impl LegBend {
    /// The angle for bone `name` (either side), degrees, if the bend turns it.
    fn bone_deg(&self, name: &str) -> Option<f32> {
        Some(match name.trim_end_matches("_l").trim_end_matches("_r") {
            "humerus" => self.humerus_deg,
            "radius" => self.radius_deg,
            "front_paw" => self.front_paw_deg,
            "femur" => self.femur_deg,
            "tibia" => self.tibia_deg,
            "tarsus" => self.tarsus_deg,
            _ => return None,
        })
    }
}

/// Righting and touch-down pose knobs.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct LandingPoseTuning {
    /// A cat in the air tilted further than this from upright rights itself, degrees.
    pub righting_min_tilt_deg: f32,
    /// When the head turns, from the start of the righting.
    pub head_turn: Window,
    /// When the front body turns.
    pub front_turn: Window,
    /// When the rear body turns.
    pub rear_turn: Window,
    /// Fore legs while the front turns (tucked) and hind legs (extended).
    pub front_turn_legs: LegBend,
    /// Fore legs while the rear turns (extended) and hind legs (tucked).
    pub rear_turn_legs: LegBend,
    /// How far the body sinks at the gentlest land, as a share of standing height.
    pub compress_min: f32,
    /// How far it sinks at a full-strength land.
    pub compress_max: f32,
    /// How far it sinks in a stumble.
    pub compress_stumble: f32,
    /// Time from touch-down to the deepest point, s.
    pub absorb_s: f32,
    /// How long after the fore legs the hind legs touch down and fold, s.
    pub hind_delay_s: f32,
    /// How much of the shoulders' dip the neck takes out to keep the head up: 0 none, 1 all.
    pub head_level: f32,
    /// Share of a roll spent absorbing with the fore legs before curling up.
    pub roll_absorb: f32,
    /// Share of a roll by which the somersault is done.
    pub roll_end: f32,
    /// The curled legs in a roll.
    pub roll_legs: LegBend,
    /// Curl of each spine segment in a roll, degrees (negative arches the back).
    pub roll_spine_deg: f32,
    /// Curl of each neck segment in a roll, degrees (negative tucks the head).
    pub roll_neck_deg: f32,
    /// Radius of the curled-up cat: how high the middle of the body rolls over the ground, m.
    pub roll_radius_m: f32,
    /// Time for a righting or touch-down cut short to hand back, s.
    pub release_s: f32,
}

impl Default for LandingPoseTuning {
    fn default() -> Self {
        Self {
            righting_min_tilt_deg: 10.0,
            // Righting sequence from Marey 1894 [M] (head, then tucked low-inertia forepart, then
            // extended higher-inertia hindpart) over the ~0.25-0.30 s completion window in
            // `assets/reference/cat-reference.json` (`righting.righting_complete_s` [D], PR #65),
            // with ~70 ms front-before-rear lag (`righting.front_before_rear_ms` [E] secondary).
            head_turn: Window::new(0.0, 0.22),
            front_turn: Window::new(0.01, 0.23),
            rear_turn: Window::new(0.03, 0.31),
            front_turn_legs: LegBend {
                humerus_deg: -30.0,
                radius_deg: 90.0,
                front_paw_deg: 30.0,
                femur_deg: -40.0,
                tibia_deg: 35.0,
                tarsus_deg: -30.0,
            },
            rear_turn_legs: LegBend {
                humerus_deg: 40.0,
                radius_deg: -30.0,
                front_paw_deg: 0.0,
                femur_deg: 35.0,
                tibia_deg: -80.0,
                tarsus_deg: 55.0,
            },
            compress_min: 0.2,
            compress_max: 0.5,
            compress_stumble: 0.55,
            absorb_s: 0.05,
            hind_delay_s: 0.04,
            head_level: 0.7,
            roll_absorb: 0.3,
            roll_end: 0.85,
            roll_legs: LegBend {
                humerus_deg: -40.0,
                radius_deg: 110.0,
                front_paw_deg: 40.0,
                femur_deg: 60.0,
                tibia_deg: -90.0,
                tarsus_deg: 60.0,
            },
            roll_spine_deg: -10.0,
            roll_neck_deg: -20.0,
            roll_radius_m: 0.12,
            release_s: 0.1,
        }
    }
}

impl LandingPoseTuning {
    /// How far the head, the front body and the rear body have turned, 0 to 1 each, `t` s into a
    /// righting.
    fn turned(&self, t: f32) -> [f32; 3] {
        [
            self.head_turn.progress(t),
            self.front_turn.progress(t),
            self.rear_turn.progress(t),
        ]
    }

    /// How far the body root has turned: the middle of the front and rear body.
    fn root_turned(&self, t: f32) -> f32 {
        let [_, front, rear] = self.turned(t);
        (front + rear) / 2.0
    }

    /// How far the fore and hind legs have sunk, m, `t` s into a touch-down of `duration_s` s, as shares
    /// of `standing_m`, the body's standing height (`CatBody::standing_m`).
    fn sink(&self, landing: &Landing, t: f32, duration_s: f32, standing_m: f32) -> (f32, f32) {
        let share = if landing.stumble {
            self.compress_stumble
        } else {
            self.compress_min + (self.compress_max - self.compress_min) * landing.strength
        };
        let depth = share * standing_m;
        let envelope = |delay: f32| {
            let deepest = delay + self.absorb_s;
            smoothstep(delay, deepest, t)
                * (1.0 - smoothstep(deepest, duration_s.max(deepest + 1e-3), t))
        };
        (depth * envelope(0.0), depth * envelope(self.hind_delay_s))
    }
}

/// A righting in progress, on the cat root. Written in `FixedUpdate`, read by the pose.
#[derive(Component, Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Righting {
    active: bool,
    /// Time since the righting started, s.
    time_s: f32,
    /// Tilt from upright at the start, radians.
    start_rad: f32,
    /// The axis the body turns about towards upright, in the body's frame.
    axis: Vec3,
}

/// The sources' state, on the cat root: the last righting and touch-down, and how far each covers.
#[derive(Component, Debug, Clone, Default)]
pub(super) struct LandingPoseState {
    righting: Held<Righting>,
    touch: Held<Act>,
}

/// A source's last frame, and its cover: 1 while its state lasts, easing to 0 after.
#[derive(Debug, Clone)]
struct Held<T> {
    last: Option<T>,
    cover: f32,
}

impl<T> Default for Held<T> {
    fn default() -> Self {
        Self {
            last: None,
            cover: 0.0,
        }
    }
}

impl<T: Clone> Held<T> {
    /// Steps the cover by `dt`: on at once when `now` is some, eased out over `release_s` after.
    fn step(&mut self, now: Option<T>, dt: f32, release_s: f32) -> Option<(T, f32)> {
        match now {
            Some(now) => {
                self.last = Some(now);
                self.cover = 1.0;
            }
            None => self.cover = step_toward(self.cover, 0.0, dt / release_s.max(1e-3)),
        }
        let weight = smoothstep(0.0, 1.0, self.cover);
        self.last
            .clone()
            .filter(|_| weight > 0.0)
            .map(|last| (last, weight))
    }
}

pub struct LandingPosePlugin;

impl Plugin for LandingPosePlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<LandingPoseTuning>(app, "landing_pose");
        app.add_observer(add_landing_pose).add_systems(
            FixedUpdate,
            right_body.after(MoveSet::Decide).before(MoveSet::Act),
        );
        // Dropped upside down from 3 m with no input: righting in the first quarter second, then feet
        // first onto the pad. Seen from in front and to the side.
        let x = RIGHTING_DROP_START.x;
        let z = RIGHTING_DROP_START.z;
        app.add_capture_scene(
            CaptureScene::new(
                "righting-drop",
                vec![0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.28, 0.4, 0.55, 0.7, 0.9],
            )
            .starting_rotated(RIGHTING_DROP_START, Quat::from_rotation_z(PI))
            .with_camera(Vec3::new(x + 4.5, 2.0, z - 3.0), Vec3::new(x, 1.6, z)),
        );
        // The drop towers of `movement::landing`'s drop scenes, close up on the touch-down: a 1 m drop
        // lands and absorbs, a 4 m drop with the stick held on rolls out.
        for (name, tower, height, snaps, (eye, focus)) in [
            (
                "land-soft",
                0,
                1.0,
                vec![0.95, 1.03, 1.07, 1.1, 1.13, 1.17, 1.22, 1.28, 1.4],
                (Vec3::new(2.2, 0.6, 39.6), Vec3::new(0.0, 0.25, 40.3)),
            ),
            (
                "land-roll",
                2,
                4.0,
                vec![
                    1.3, 1.37, 1.42, 1.47, 1.52, 1.57, 1.62, 1.67, 1.74, 1.85, 2.0,
                ],
                (Vec3::new(3.5, 0.8, 38.3), Vec3::new(0.0, 0.25, 38.6)),
            ),
        ] {
            let x = -9.0 + 6.0 * tower as f32;
            app.add_capture_scene(
                CaptureScene::new(name, snaps)
                    .starting_at(Vec3::new(x, height + 0.3, 43.2), 0.0)
                    .with_camera(eye + Vec3::X * x, focus + Vec3::X * x)
                    .with_inputs(vec![ScriptedInput::at(0.0).moving(Vec2::X)]),
            );
        }
    }
}

fn add_landing_pose(add: On<Add<Cat>>, mut commands: Commands) {
    commands
        .entity(add.entity)
        .insert((Righting::default(), LandingPoseState::default()));
}

/// The world axis that turns a body at `rotation` most directly towards upright: horizontal, and along
/// the body when it is exactly upside down.
fn righting_axis(rotation: Quat) -> Vec3 {
    let up = rotation * Vec3::Y;
    up.cross(Vec3::Y).try_normalize().unwrap_or_else(|| {
        (rotation * Vec3::NEG_Z)
            .with_y(0.0)
            .try_normalize()
            .unwrap_or(Vec3::X)
    })
}

/// What the righting turns: the cat's transform and its physics body.
type RightedCat<'a> = (
    &'a Movement,
    &'a mut Transform,
    &'a mut Position,
    &'a mut Rotation,
    &'a mut AngularVelocity,
    &'a mut Righting,
);

/// In the air, turns the body's roll and pitch towards upright on the righting timeline, about the body's
/// centre. The yaw is the run code's; on the ground nothing changes.
fn right_body(
    time: Res<Time>,
    tuning: Res<LandingPoseTuning>,
    body: Res<CatBody>,
    mut cats: Query<RightedCat, With<Cat>>,
) {
    for (movement, mut transform, mut position, mut rotation, mut spin, mut righting) in &mut cats {
        if movement.state != MoveState::Airborne || movement.grounded {
            righting.set_if_neq(Righting::default());
            continue;
        }
        // The transform, not the physics rotation: a teleport (a capture scene's start) writes it first.
        let current = transform.rotation;
        let tilt = (current * Vec3::Y).angle_between(Vec3::Y);
        if !righting.active {
            if tilt < tuning.righting_min_tilt_deg.to_radians() {
                continue;
            }
            *righting = Righting {
                active: true,
                time_s: 0.0,
                start_rad: tilt,
                axis: current.inverse() * righting_axis(current),
            };
        }
        righting.time_s += time.delta_secs();
        let target = righting.start_rad * (1.0 - tuning.root_turned(righting.time_s));
        // The turn towards the heading is about world up; on a tilted body the controller's spin also
        // has roll and pitch in it, which would tip the body back.
        spin.0 = Vec3::new(0.0, spin.y, 0.0);
        if tilt > target + 1e-4 {
            let turned = Quat::from_axis_angle(righting_axis(current), tilt - target) * current;
            let centre = transform.translation + current * body.centre();
            let origin = centre - turned * body.centre();
            transform.rotation = turned;
            rotation.0 = turned;
            transform.translation = origin;
            position.0 = origin;
        }
    }
}

/// Turns about each bone's +X, deg, gathered per bone.
#[derive(Default)]
struct Turns(Vec<(&'static str, Quat)>);

impl Turns {
    /// Adds a turn of `turn` to bone `name`, after the ones it has.
    fn add(&mut self, name: &'static str, turn: Quat) {
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some((_, q)) => *q *= turn,
            None => self.0.push((name, turn)),
        }
    }

    fn pitch(&mut self, name: &'static str, deg: f32) {
        self.add(name, Quat::from_rotation_x(deg.to_radians()));
    }

    /// Adds `weight` of `bend` to the legs.
    fn bend_legs(&mut self, bend: &LegBend, weight: f32) {
        for bone in BONES.iter() {
            if let Some(deg) = bend.bone_deg(bone.name) {
                self.pitch(bone.name, deg * weight);
            }
        }
    }
}

/// The righting's lead and lag: the head ahead of the shoulders, the hips behind, each turned past the
/// body root about the righting's axis (body frame), with the legs tucking and stretching.
///
/// Spine torsion is distributed by per-segment roll ROM from `assets/reference/cat-reference.json`
/// (thoracic T4–T11 takes the bulk `[M, MacphersonYe1998]`, lumbar stays small `[E]`), and head lead
/// is distributed across `neck_1`, `neck_2` (C1–C2 atlanto-axial) and `head` `[E]`. Each bone turns
/// about `righting.axis` transformed into its rest frame so pitched segments roll coherently about
/// the body's righting axis.
fn righting_pose(righting: &Righting, tuning: &LandingPoseTuning) -> SourcePose {
    let t = righting.time_s;
    let root = tuning.root_turned(t);
    let [head, front, rear] = tuning
        .turned(t)
        .map(|turned| (turned - root) * righting.start_rad);
    let axis = righting.axis;
    let rest = rest_root_space();
    let mut turns = Turns::default();

    // Clamp spine and neck-head differential to their combined anatomical roll capacities.
    let spine_cap = spine::spine_roll_capacity();
    let spine_twist = (front - rear).clamp(-spine_cap, spine_cap);
    for (name, angle) in spine::distribute_roll(&SPINE, spine_twist) {
        let local_axis = rest[name].rotation.inverse() * axis;
        turns.add(name, Quat::from_axis_angle(local_axis, angle));
    }

    let neck_cap = spine::neck_head_roll_capacity();
    let neck_twist = (head - front).clamp(-neck_cap, neck_cap);
    for (name, angle) in spine::distribute_roll(&spine::NECK_HEAD, neck_twist) {
        let local_axis = rest[name].rotation.inverse() * axis;
        turns.add(name, Quat::from_axis_angle(local_axis, angle));
    }

    // Legs: fold and stretch as hard as the turn is big.
    let size = (righting.start_rad / (PI / 2.0)).min(1.0);
    turns.bend_legs(&tuning.front_turn_legs, tuning.front_turn.bump(t) * size);
    turns.bend_legs(&tuning.rear_turn_legs, tuning.rear_turn.bump(t) * size);
    SourcePose {
        turns: turns.0.into_iter().collect(),
        shift: Shift {
            twist: Quat::from_axis_angle(axis, rear),
            ..default()
        },
        weight: 1.0,
        ..default()
    }
}

/// The body sunk by `fore_m` at the shoulders and `hind_m` at the hips, the head kept up.
///
/// Spine dip is distributed across `SPINE` weighted by `pitch_capacity * lever_arm_to_chest`
/// (putting ventral flexion in the lumbar and thoracolumbar region, T11–L4 peak ventroflexion
/// `[M, MacphersonYe1998]`, rather than wasting bend at `chest` with zero lever arm), and the
/// counter-pitch is distributed across `neck_1`, `neck_2` and `head`.
fn compress(turns: &mut Turns, fore_m: f32, hind_m: f32, tuning: &LandingPoseTuning) -> Shift {
    let rest = rest_root_space();
    let chest_pos = rest["chest"].translation;
    let drop_diff = fore_m - hind_m;
    let levers: Vec<(&'static str, f32)> = SPINE
        .iter()
        .map(|&name| (name, (rest[name].translation.z - chest_pos.z).max(0.0)))
        .collect();
    let unit = spine::distribute_pitch_weighted(&levers, -drop_diff.signum());
    // Effective horizontal lever arm: sum of `share_i * (z_i - z_chest)`.
    let effective_span: f32 = unit
        .iter()
        .zip(&levers)
        .map(|((_, share), (_, lever))| share.abs() * lever)
        .sum();
    let dip = (drop_diff / effective_span.max(1e-3)).clamp(-0.9, 0.9);
    let spine_rad = -dip.asin();
    let mut applied_rad = 0.0_f32;
    for (name, angle) in spine::distribute_pitch_weighted(&levers, spine_rad) {
        turns.pitch(name, angle.to_degrees());
        applied_rad += angle;
    }
    for (name, angle) in
        spine::distribute_pitch(&spine::NECK_HEAD, -applied_rad * tuning.head_level)
    {
        turns.pitch(name, angle.to_degrees());
    }
    Shift {
        drop: hind_m,
        ..default()
    }
}

/// What a touch-down does this frame.
#[derive(Debug, Clone, PartialEq)]
enum Act {
    Land { landing: Landing, landing_t: f32 },
    Roll { landing: Landing, roll_t: f32 },
}

/// The touch-down's pose for `act`.
fn touch_pose(act: Act, tuning: &LandingPoseTuning, body: &CatBody) -> SourcePose {
    let mut turns = Turns::default();
    let (shift, free) = match &act {
        Act::Land { landing, landing_t } => {
            let (fore, hind) =
                tuning.sink(landing, *landing_t, landing.duration_s, body.standing_m);
            (compress(&mut turns, fore, hind, tuning), 0.0)
        }
        Act::Roll { landing, roll_t } => {
            let duration = landing.duration_s.max(1e-3);
            let absorb_end = tuning.roll_absorb * duration;
            let (fore, hind) = tuning.sink(landing, *roll_t, absorb_end, body.standing_m);
            let sunk = compress(&mut turns, fore, hind, tuning);
            let s = *roll_t / duration;
            let curl = Window::new(tuning.roll_absorb * 0.5, 1.0).bump(s);
            turns.bend_legs(&tuning.roll_legs, curl);
            for name in SPINE {
                turns.pitch(name, tuning.roll_spine_deg * curl);
            }
            for name in NECK {
                turns.pitch(name, tuning.roll_neck_deg * curl);
            }
            // Down from the sunk standing height until the middle of the body rolls over the ground.
            let standing = rest_local("pelvis").translation.y - sunk.drop;
            let shift = Shift {
                drop: sunk.drop + (standing - tuning.roll_radius_m) * curl,
                pitch: -TAU * smoothstep(tuning.roll_absorb, tuning.roll_end, s),
                ..default()
            };
            // Curled up, the legs let go of the ground.
            (shift, (2.0 * curl).min(1.0))
        }
    };
    SourcePose {
        turns: turns.0.into_iter().collect(),
        shift,
        free,
        weight: 1.0,
        ..default()
    }
}

/// Steps both sources by the frame and returns their poses: the righting, then the touch-down.
pub(super) fn pose(
    state: &mut LandingPoseState,
    tuning: &LandingPoseTuning,
    body: &CatBody,
    clock: Clock,
    movement: &Movement,
    landing: &Landing,
    righting: &Righting,
) -> [SourcePose; 2] {
    let dt = clock.dt;
    let right = (movement.state == MoveState::Airborne && righting.active).then_some(Righting {
        time_s: clock.back(righting.time_s),
        ..*righting
    });
    let touch = match movement.state {
        MoveState::Land => Some(Act::Land {
            landing: landing.clone(),
            landing_t: clock.back(movement.time_in_state),
        }),
        MoveState::Roll => Some(Act::Roll {
            landing: landing.clone(),
            roll_t: clock.back(movement.time_in_state),
        }),
        _ => None,
    };
    let weighed = |pose: SourcePose, weight: f32| SourcePose { weight, ..pose };
    [
        state
            .righting
            .step(right, dt, tuning.release_s)
            .map(|(r, w)| weighed(righting_pose(&r, tuning), w))
            .unwrap_or_default(),
        state
            .touch
            .step(touch, dt, tuning.release_s)
            .map(|(act, w)| weighed(touch_pose(act, tuning, body), w))
            .unwrap_or_default(),
    ]
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use avian3d::prelude::{Collider, PhysicsPlugins, RigidBody};
    use bevy::time::TimeUpdateStrategy;

    use super::*;
    use crate::input::{CatInput, InputSource};
    use crate::movement::MovementPlugin;
    use crate::pose::solve::{root_of, solve, standing};

    fn landing(strength: f32, duration_s: f32) -> Landing {
        let mut landing = Landing::default();
        landing.strength = strength;
        landing.duration_s = duration_s;
        landing
    }

    #[test]
    fn righting_turns_head_then_front_then_rear() {
        let tuning = LandingPoseTuning::default();
        let [head, front, rear] = tuning.turned(0.025);
        assert!(head > front && front > rear, "{head} {front} {rear}");
        assert_eq!(rear, 0.0);
        let [head, front, rear] = tuning.turned(0.15);
        assert!(head > front && front > rear, "{head} {front} {rear}");
        let [head, front, rear] = tuning.turned(tuning.rear_turn.end_s);
        assert_eq!((head, front, rear), (1.0, 1.0, 1.0));
        // The root sits between the two halves throughout, and is upright by the end of the rear's turn.
        for i in 0..=35 {
            let t = i as f32 / 100.0;
            let [_, front, rear] = tuning.turned(t);
            let root = tuning.root_turned(t);
            assert!(rear <= root && root <= front);
        }
        assert_eq!(tuning.root_turned(tuning.rear_turn.end_s), 1.0);
    }

    /// Every bone of the standing cat with `source` over it.
    fn solved(source: &SourcePose) -> std::collections::HashMap<&'static str, Transform> {
        solve(&standing(), &[source])
    }

    #[test]
    fn compression_keeps_the_paws_and_sinks_the_body() {
        let tuning = LandingPoseTuning::default();
        let rest = solve(&standing(), &[]);
        let mut turns = Turns::default();
        let shift = compress(&mut turns, 0.1, 0.08, &tuning);
        let pose = solved(&SourcePose {
            turns: turns.0.into_iter().collect(),
            shift,
            weight: 1.0,
            ..default()
        });
        for paw in ["front_toes_l", "front_toes_r", "hind_paw_l", "hind_paw_r"] {
            let moved = root_of(&pose, paw)
                .translation
                .distance(root_of(&rest, paw).translation);
            assert!(moved < 0.005, "{paw} moved {moved}");
        }
        let sunk =
            |bone: &str| root_of(&rest, bone).translation.y - root_of(&pose, bone).translation.y;
        assert!((sunk("pelvis") - 0.08).abs() < 1e-4, "{}", sunk("pelvis"));
        assert!((sunk("chest") - 0.1).abs() < 0.01, "{}", sunk("chest"));
    }

    #[test]
    fn landings_sink_fore_legs_first_and_harder_falls_deeper() {
        let tuning = LandingPoseTuning::default();
        let landing = |strength| landing(strength, 0.2);
        let standing = CatBody::default().standing_m;
        let (fore, hind) = tuning.sink(&landing(0.5), 0.03, 0.2, standing);
        assert!(fore > 0.0 && hind == 0.0, "{fore} {hind}");
        let deepest = |strength| tuning.sink(&landing(strength), 0.09, 0.2, standing);
        let (soft, hard) = (deepest(0.0), deepest(1.0));
        assert!(hard.0 > soft.0 && hard.1 > soft.1);
        assert!((soft.0 - 0.2 * 0.25).abs() < 0.01, "{soft:?}");
        assert_eq!(tuning.sink(&landing(1.0), 0.2, 0.2, standing), (0.0, 0.0));
    }

    #[test]
    fn roll_turns_a_whole_somersault() {
        let tuning = LandingPoseTuning::default();
        let landing = landing(0.9, 0.45);
        let pelvis_at = |t: f32| {
            let act = Act::Roll {
                landing: landing.clone(),
                roll_t: t,
            };
            solved(&touch_pose(act, &tuning, &CatBody::default()))["pelvis"]
        };
        let rest = solve(&standing(), &[])["pelvis"];
        // Upside down half way through, back on its feet at the end.
        let half = (tuning.roll_absorb + tuning.roll_end) / 2.0 * landing.duration_s;
        assert!((pelvis_at(half).rotation * Vec3::Y).y < -0.9);
        let end = pelvis_at(landing.duration_s);
        assert!(end.rotation.angle_between(rest.rotation) < 1e-3);
        assert!(end.translation.distance(rest.translation) < 1e-3);
    }

    #[test]
    fn a_touch_down_cut_short_eases_out() {
        let tuning = LandingPoseTuning::default();
        let mut held = Held::default();
        let dt = 1.0 / 60.0;
        assert!(held.step(None::<f32>, dt, tuning.release_s).is_none());
        assert_eq!(held.step(Some(0.5), dt, tuning.release_s), Some((0.5, 1.0)));
        let (last, w) = held.step(None, dt, tuning.release_s).unwrap();
        assert!(last == 0.5 && w > 0.8 && w < 1.0, "{w}");
        for _ in 0..10 {
            held.step(None, dt, tuning.release_s);
        }
        assert!(held.step(None, dt, tuning.release_s).is_none());
    }

    fn drop_app() -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            AssetPlugin::default(),
            bevy::mesh::MeshPlugin,
            bevy::input::InputPlugin,
            PhysicsPlugins::default(),
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .insert_resource(Time::<Fixed>::from_hz(60.0))
        .init_resource::<CatInput>()
        .insert_resource(InputSource::Scripted)
        .add_plugins((MovementPlugin, LandingPosePlugin));
        // A slab like the playground's floor: a half space reads as ground from any side.
        app.world_mut().spawn((
            RigidBody::Static,
            Collider::cuboid(20.0, 1.0, 20.0),
            Transform::from_xyz(0.0, -0.5, 0.0),
        ));
        app.finish();
        app.cleanup();
        app
    }

    /// Drops the cat from 3 m turned `start`; returns its tilt from upright, degrees, in the last step
    /// before its paws touch the ground.
    fn tilt_at_touch_down(start: Quat) -> f32 {
        let mut app = drop_app();
        let cat = app
            .world_mut()
            .spawn((Cat, Transform::from_xyz(0.0, 3.0, 0.0).with_rotation(start)))
            .id();
        let mut tilt = f32::NAN;
        for _ in 0..180 {
            app.update();
            let world = app.world();
            // The touch-down: the controller can read ground for a step at the very start of a drop.
            if world.get::<Movement>(cat).unwrap().state == MoveState::Land {
                return tilt;
            }
            let rotation = world.get::<Transform>(cat).unwrap().rotation;
            tilt = (rotation * Vec3::Y).angle_between(Vec3::Y).to_degrees();
        }
        panic!("never landed");
    }

    #[test]
    fn upside_down_and_sideways_drops_land_feet_first() {
        for start in [
            Quat::from_rotation_z(PI),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Quat::from_rotation_y(1.0) * Quat::from_rotation_x(-2.5),
        ] {
            let tilt = tilt_at_touch_down(start);
            assert!(tilt < 1.0, "{start:?} lands {tilt}° off upright");
        }
    }

    #[test]
    fn righting_keeps_the_heading() {
        let mut app = drop_app();
        let start = Quat::from_rotation_y(1.0) * Quat::from_rotation_z(PI);
        let cat = app
            .world_mut()
            .spawn((Cat, Transform::from_xyz(0.0, 3.0, 0.0).with_rotation(start)))
            .id();
        for _ in 0..25 {
            app.update();
        }
        let rotation = app.world().get::<Transform>(cat).unwrap().rotation;
        assert!((rotation * Vec3::Y).y > 0.999);
        let forward = |q: Quat| (q * Vec3::NEG_Z).xz().normalize();
        assert!(forward(rotation).angle_to(forward(start)).abs() < 0.05);
    }

    #[test]
    fn tuning_file_matches_default() {
        let text = include_str!("../../assets/tuning/landing_pose.ron");
        let parsed: LandingPoseTuning = ron::from_str(text).unwrap();
        assert_eq!(parsed, LandingPoseTuning::default());
    }
}
