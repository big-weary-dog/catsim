//! Righting reflex and touch-down, in `PoseSet::Landing`.
//!
//! **Righting.** A cat in the air that is tilted away from upright turns feet-down in the order of
//! `docs/design/cat-motion.md` § 5: head first, then the front body, then the rear. The body root itself
//! turns: the controller locks the body's roll and pitch, so `right_body` sets the body's rotation
//! directly in `FixedUpdate` (only roll and pitch, only in the air, yaw left to the run code). The root
//! follows the middle of the front and rear phases; the bones then add the lead and lag about the turn
//! axis, so the head is ahead of the shoulders and the hips trail behind. The legs tuck and extend with
//! the phases: fore legs tucked and hind legs out while the front turns, the other way round for the rear.
//!
//! **Touch-down.** In `MoveState::Land` the joints fold in proportion to `Landing::strength`, fore legs
//! first and hind legs `hind_delay_s` later, then recover by the end of the land. The paws stay where
//! they touched (two-bone IK on each leg). In `MoveState::Roll` the cat absorbs with its fore legs, then
//! curls up and turns a full somersault about the middle of its body.
//!
//! Knobs are in `LandingPoseTuning` (`assets/tuning/landing_pose.ron`). Signs as in the air layer: a
//! positive angle about a bone's +X swings a hanging leg forward and lifts the nose of the spine.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use avian3d::prelude::{AngularVelocity, Rotation};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::capture::{self, AddCaptureScene, CaptureScene, ScriptedInput};
use crate::cat::{Cat, CatBones, bone_def};
use crate::input::InputSystems;
use crate::movement::{Landing, MoveSet, MoveState, Movement};
use crate::tuning::register_tuning;

use super::PoseSet;

/// The bones this layer poses, parents before children.
const POSED_BONES: [&str; 26] = [
    "pelvis",
    "spine_1",
    "spine_2",
    "spine_3",
    "spine_4",
    "spine_5",
    "chest",
    "neck_1",
    "neck_2",
    "head",
    "scapula_l",
    "humerus_l",
    "radius_l",
    "front_paw_l",
    "scapula_r",
    "humerus_r",
    "radius_r",
    "front_paw_r",
    "femur_l",
    "tibia_l",
    "tarsus_l",
    "hind_paw_l",
    "femur_r",
    "tibia_r",
    "tarsus_r",
    "hind_paw_r",
];
/// The bones between the hips and the shoulders: the waist the two halves twist about.
const SPINE_BONES: [&str; 6] = [
    "spine_1", "spine_2", "spine_3", "spine_4", "spine_5", "chest",
];
const NECK_BONES: [&str; 2] = ["neck_1", "neck_2"];
/// Where the body somersaults about, from the pelvis joint: about the middle of the trunk.
const BODY_PIVOT: Vec3 = Vec3::new(0.0, 0.0, -0.18);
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

    /// 0 before the window, 1 after it, eased in between.
    fn progress(self, t: f32) -> f32 {
        smoothstep(self.start_s, self.end_s, t)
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
    /// The angle for bone `name` (either side), degrees.
    fn bone_deg(&self, name: &str) -> f32 {
        match name.trim_end_matches("_l").trim_end_matches("_r") {
            "humerus" => self.humerus_deg,
            "radius" => self.radius_deg,
            "front_paw" => self.front_paw_deg,
            "femur" => self.femur_deg,
            "tibia" => self.tibia_deg,
            "tarsus" => self.tarsus_deg,
            _ => 0.0,
        }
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
    /// Standing height of the back over the ground, m; compression is a share of it.
    pub standing_height_m: f32,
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
    /// How far the hips fold forward per metre the hips sink, degrees.
    pub hip_fold_deg_per_m: f32,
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
}

impl Default for LandingPoseTuning {
    fn default() -> Self {
        Self {
            righting_min_tilt_deg: 10.0,
            head_turn: Window::new(0.0, 0.06),
            front_turn: Window::new(0.04, 0.14),
            rear_turn: Window::new(0.10, 0.20),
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
            standing_height_m: 0.25,
            compress_min: 0.2,
            compress_max: 0.5,
            compress_stumble: 0.55,
            absorb_s: 0.05,
            hind_delay_s: 0.04,
            hip_fold_deg_per_m: 250.0,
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

    /// How far the fore and hind legs have sunk, m, `t` s into a touch-down of `duration_s` s.
    fn sink(&self, landing: &Landing, t: f32, duration_s: f32) -> (f32, f32) {
        let share = if landing.stumble {
            self.compress_stumble
        } else {
            self.compress_min + (self.compress_max - self.compress_min) * landing.strength
        };
        let depth = share * self.standing_height_m;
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
struct Righting {
    active: bool,
    /// Time since the righting started, s.
    time_s: f32,
    /// Tilt from upright at the start, radians.
    start_rad: f32,
    /// The axis the body turns about towards upright, in the body's frame.
    axis: Vec3,
}

/// The layer's bones, on the cat root.
#[derive(Component, Debug, Clone, Default)]
struct LandingPoseState {
    bones: Vec<PosedBone>,
}

#[derive(Debug, Clone)]
struct PosedBone {
    entity: Entity,
    name: &'static str,
    /// The pose below this layer, as last seen.
    base: Transform,
    /// What this layer last wrote, while it poses the bone.
    written: Option<Transform>,
}

pub struct LandingPosePlugin;

impl Plugin for LandingPosePlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<LandingPoseTuning>(app, "landing_pose");
        app.add_observer(add_landing_pose)
            .add_systems(
                FixedUpdate,
                right_body.after(MoveSet::Decide).before(MoveSet::Act),
            )
            .add_systems(PostUpdate, pose_landing.in_set(PoseSet::Landing));
        if capture::requested() {
            app.add_systems(PreUpdate, flip_for_drop.after(InputSystems::Read));
        }
        // Dropped upside down from 3 m with no input: righting in the first quarter second, then feet
        // first onto the pad. Seen from in front and to the side.
        let x = RIGHTING_DROP_START.x;
        let z = RIGHTING_DROP_START.z;
        app.add_capture_scene(
            CaptureScene::new(
                "righting-drop",
                vec![0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.28, 0.4, 0.55, 0.7, 0.9],
            )
            .starting_at(RIGHTING_DROP_START, 0.0)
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

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The capture places the cat upright; the righting drop then turns it upside down, once, right where
/// it was put.
fn flip_for_drop(mut cats: Query<&mut Transform, With<Cat>>) {
    let placed = Transform::from_translation(RIGHTING_DROP_START);
    for mut transform in &mut cats {
        if *transform == placed {
            transform.rotation = Quat::from_rotation_z(PI);
        }
    }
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

/// In the air, turns the body's roll and pitch towards upright on the righting timeline. The yaw is the
/// run code's; on the ground nothing changes.
fn right_body(
    time: Res<Time>,
    tuning: Res<LandingPoseTuning>,
    mut cats: Query<
        (
            &Movement,
            &mut Transform,
            &mut Rotation,
            &mut AngularVelocity,
            &mut Righting,
        ),
        With<Cat>,
    >,
) {
    for (movement, mut transform, mut rotation, mut spin, mut righting) in &mut cats {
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
            transform.rotation = turned;
            rotation.0 = turned;
        }
    }
}

/// Local transforms of the posed bones, with root-space lookups along the skeleton.
struct Pose(HashMap<&'static str, Transform>);

impl Pose {
    fn local(&mut self, name: &str) -> &mut Transform {
        self.0.get_mut(name).expect("posed bone")
    }

    /// Bone `name` in the cat root's space.
    fn root(&self, name: &str) -> Transform {
        let mut at = self.0.get(name).copied().unwrap_or_default();
        let mut parent = bone_def(name).and_then(|def| def.parent);
        while let Some(p) = parent {
            at = self.0.get(p).copied().unwrap_or_default().mul_transform(at);
            parent = bone_def(p).and_then(|def| def.parent);
        }
        at
    }

    fn parent_rotation(&self, name: &str) -> Quat {
        bone_def(name)
            .and_then(|def| def.parent)
            .map_or(Quat::IDENTITY, |p| self.root(p).rotation)
    }

    /// Turns bone `name` by `angle` about its own +X.
    fn pitch(&mut self, name: &str, angle_deg: f32) {
        let local = self.local(name);
        local.rotation *= Quat::from_rotation_x(angle_deg.to_radians());
    }

    /// Turns bone `name` by `turn`, given in root space.
    fn turn_in_root(&mut self, name: &str, turn: Quat) {
        let parent = self.parent_rotation(name);
        let local = self.local(name);
        local.rotation = parent.inverse() * turn * parent * local.rotation;
    }

    /// Sets bone `name`'s rotation in root space.
    fn set_root_rotation(&mut self, name: &str, rotation: Quat) {
        let parent = self.parent_rotation(name);
        self.local(name).rotation = parent.inverse() * rotation;
    }

    /// Two-bone IK: turns `upper` and `lower` so the joint of `end` lands on `target` (root space),
    /// bending to the side the middle joint is on now, or towards `bend` if the leg is straight.
    fn reach(&mut self, upper: &str, lower: &str, end: &str, target: Vec3, bend: Vec3) {
        let a = self.root(upper).translation;
        let b = self.root(lower).translation;
        let c = self.root(end).translation;
        let (l1, l2) = (a.distance(b), b.distance(c));
        let to = target - a;
        let dir = to.normalize_or(Vec3::NEG_Y);
        let d = to
            .length()
            .clamp((l1 - l2).abs() + 1e-4, (l1 + l2 - 1e-4).max(1e-3));
        let side = (b - a)
            .reject_from_normalized(dir)
            .try_normalize()
            .unwrap_or_else(|| bend.reject_from_normalized(dir).normalize_or_zero());
        let cos = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d).max(1e-6)).clamp(-1.0, 1.0);
        let knee = a + l1 * (dir * cos + side * (1.0 - cos * cos).sqrt());
        self.turn_in_root(
            upper,
            Quat::from_rotation_arc((b - a).normalize(), (knee - a).normalize()),
        );
        let b = self.root(lower).translation;
        let c = self.root(end).translation;
        let reached = a + dir * d;
        if let (Some(from), Some(to)) = ((c - b).try_normalize(), (reached - b).try_normalize()) {
            self.turn_in_root(lower, Quat::from_rotation_arc(from, to));
        }
    }

    /// Adds `weight` of `bend` to the legs.
    fn bend_legs(&mut self, bend: &LegBend, weight: f32) {
        for name in POSED_BONES {
            let deg = bend.bone_deg(name);
            if deg != 0.0 {
                self.pitch(name, deg * weight);
            }
        }
    }

    /// The righting's lead and lag: the head ahead of the shoulders, the hips behind, each turned
    /// `[head, front, rear]` radians past the body root about `axis` (body frame).
    fn twist(&mut self, axis: Vec3, [head, front, rear]: [f32; 3]) {
        let pelvis = self.local("pelvis");
        pelvis.rotation = Quat::from_axis_angle(axis, rear) * pelvis.rotation;
        let waist = (front - rear) / SPINE_BONES.len() as f32;
        for name in SPINE_BONES {
            self.local(name).rotation *= Quat::from_axis_angle(axis, waist);
        }
        let neck = (head - front) / NECK_BONES.len() as f32;
        for name in NECK_BONES {
            self.local(name).rotation *= Quat::from_axis_angle(axis, neck);
        }
    }

    /// Sinks the shoulders by `fore_m` and the hips by `hind_m`, folding the legs so the paws stay
    /// where they are.
    fn compress(&mut self, fore_m: f32, hind_m: f32, tuning: &LandingPoseTuning) {
        let paws: Vec<(&str, Transform)> =
            ["front_paw_l", "front_paw_r", "hind_paw_l", "hind_paw_r"]
                .into_iter()
                .map(|name| (name, self.root(name)))
                .collect();
        let hocks = ["tarsus_l", "tarsus_r"].map(|name| self.root(name).rotation);

        self.local("pelvis").translation.y -= hind_m;
        let span = self.root("chest").translation - self.root("spine_1").translation;
        let dip = ((fore_m - hind_m) / span.length().max(1e-3)).clamp(-0.9, 0.9);
        let spine_deg = -dip.asin().to_degrees();
        self.pitch("spine_1", spine_deg);
        self.pitch("neck_1", -spine_deg * tuning.head_level);
        for side in ["_l", "_r"] {
            self.pitch(&format!("femur{side}"), hind_m * tuning.hip_fold_deg_per_m);
        }

        for (name, paw) in paws {
            let side = &name[name.len() - 2..];
            if name.starts_with("front") {
                self.reach(
                    &format!("humerus{side}"),
                    &format!("radius{side}"),
                    name,
                    paw.translation,
                    Vec3::Z,
                );
            } else {
                let hock = hocks[usize::from(side == "_r")];
                self.set_root_rotation(&format!("tarsus{side}"), hock);
                self.reach(
                    &format!("tibia{side}"),
                    &format!("tarsus{side}"),
                    name,
                    paw.translation,
                    Vec3::Z,
                );
            }
            self.set_root_rotation(name, paw.rotation);
        }
    }

    /// Curls up `curl` (0 to 1) and somersaults the body `angle` radians (negative: nose down and
    /// forward) about its middle, lowered to roll over the ground at `ground_y` (root space).
    fn roll(&mut self, angle: f32, curl: f32, ground_y: f32, tuning: &LandingPoseTuning) {
        self.bend_legs(&tuning.roll_legs, curl);
        for name in SPINE_BONES {
            self.pitch(name, tuning.roll_spine_deg * curl);
        }
        for name in NECK_BONES {
            self.pitch(name, tuning.roll_neck_deg * curl);
        }
        let pelvis = *self.local("pelvis");
        let pivot = pelvis.translation + pelvis.rotation * BODY_PIVOT;
        let low = pivot.with_y(pivot.y + (ground_y + tuning.roll_radius_m - pivot.y) * curl);
        let turn = Quat::from_rotation_x(angle);
        let pelvis = self.local("pelvis");
        pelvis.translation = low + turn * (pelvis.translation - pivot);
        pelvis.rotation = turn * pelvis.rotation;
    }
}

/// What the layer does this frame, if anything.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Act {
    Right(Righting),
    Land { landing_t: f32 },
    Roll { roll_t: f32 },
}

/// Poses `pose` for `act`. `landing` is the last touch-down.
fn apply(pose: &mut Pose, act: Act, landing: &Landing, tuning: &LandingPoseTuning) {
    match act {
        Act::Right(righting) => {
            let t = righting.time_s;
            let root = tuning.root_turned(t);
            let [head, front, rear] = tuning.turned(t);
            let start = righting.start_rad;
            pose.twist(
                righting.axis,
                [
                    (head - root) * start,
                    (front - root) * start,
                    (rear - root) * start,
                ],
            );
            // Legs: fold and stretch as hard as the turn is big.
            let size = (start / (PI / 2.0)).min(1.0);
            pose.bend_legs(&tuning.front_turn_legs, tuning.front_turn.bump(t) * size);
            pose.bend_legs(&tuning.rear_turn_legs, tuning.rear_turn.bump(t) * size);
        }
        Act::Land { landing_t } => {
            let (fore, hind) = tuning.sink(landing, landing_t, landing.duration_s);
            pose.compress(fore, hind, tuning);
        }
        Act::Roll { roll_t } => {
            let duration = landing.duration_s.max(1e-3);
            let absorb_end = tuning.roll_absorb * duration;
            let (fore, hind) = tuning.sink(landing, roll_t, absorb_end);
            // Ground level under the root, before the hips sink: where the pelvis rests standing.
            let rest = bone_def("pelvis").map_or(0.0, |def| def.offset.y);
            let ground_y = pose.local("pelvis").translation.y - rest;
            pose.compress(fore, hind, tuning);
            let s = roll_t / duration;
            let curl = Window::new(tuning.roll_absorb * 0.5, 1.0).bump(s);
            let angle = -TAU * smoothstep(tuning.roll_absorb, tuning.roll_end, s);
            pose.roll(angle, curl, ground_y, tuning);
        }
    }
}

/// What the cat is doing for this layer.
fn act_of(movement: &Movement, righting: &Righting) -> Option<Act> {
    match movement.state {
        MoveState::Airborne if righting.active => Some(Act::Right(*righting)),
        MoveState::Land => Some(Act::Land {
            landing_t: movement.time_in_state,
        }),
        MoveState::Roll => Some(Act::Roll {
            roll_t: movement.time_in_state,
        }),
        _ => None,
    }
}

fn pose_landing(
    tuning: Res<LandingPoseTuning>,
    mut cats: Query<
        (
            &Movement,
            &Landing,
            &Righting,
            &CatBones,
            &mut LandingPoseState,
        ),
        With<Cat>,
    >,
    mut bones: Query<&mut Transform, Without<Cat>>,
) {
    for (movement, landing, righting, cat_bones, mut state) in &mut cats {
        if state.bones.is_empty() {
            state.bones = find_bones(cat_bones, &bones);
        }
        let act = act_of(movement, righting);
        let mut pose = Pose(HashMap::new());
        for bone in &mut state.bones {
            let Ok(mut transform) = bones.get_mut(bone.entity) else {
                continue;
            };
            // A layer below that rewrites the bone each frame gives the base; if none did, the base is
            // what this layer saw before it first wrote.
            if bone.written != Some(*transform) {
                bone.base = *transform;
            }
            if act.is_none() {
                if bone.written.take().is_some() {
                    *transform = bone.base;
                }
                continue;
            }
            pose.0.insert(bone.name, bone.base);
        }
        let Some(act) = act else {
            continue;
        };
        apply(&mut pose, act, landing, &tuning);
        for bone in &mut state.bones {
            let (Ok(mut transform), Some(out)) =
                (bones.get_mut(bone.entity), pose.0.get(bone.name))
            else {
                continue;
            };
            transform.set_if_neq(*out);
            bone.written = Some(*out);
        }
    }
}

fn find_bones(
    cat_bones: &CatBones,
    transforms: &Query<&mut Transform, Without<Cat>>,
) -> Vec<PosedBone> {
    POSED_BONES
        .iter()
        .filter_map(|name| {
            let entity = cat_bones.get(name)?;
            let rest = bone_def(name)?.rest_transform();
            Some(PosedBone {
                entity,
                name,
                base: transforms.get(entity).map_or(rest, |t| *t),
                written: None,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use avian3d::prelude::{Collider, PhysicsPlugins, RigidBody};
    use bevy::time::TimeUpdateStrategy;

    use super::*;
    use crate::input::{CatInput, InputSource};
    use crate::movement::MovementPlugin;

    fn rest_pose() -> Pose {
        Pose(
            POSED_BONES
                .iter()
                .map(|name| (*name, bone_def(name).unwrap().rest_transform()))
                .collect(),
        )
    }

    fn landing(strength: f32, duration_s: f32) -> Landing {
        let mut landing = Landing::default();
        landing.strength = strength;
        landing.duration_s = duration_s;
        landing
    }

    #[test]
    fn righting_turns_head_then_front_then_rear() {
        let tuning = LandingPoseTuning::default();
        let [head, front, rear] = tuning.turned(0.07);
        assert!(head > front && front > rear, "{head} {front} {rear}");
        assert_eq!(rear, 0.0);
        let [head, front, rear] = tuning.turned(0.25);
        assert_eq!((head, front, rear), (1.0, 1.0, 1.0));
        // The root sits between the two halves throughout, and is upright by the end of the rear's turn.
        for i in 0..=30 {
            let t = i as f32 / 100.0;
            let [_, front, rear] = tuning.turned(t);
            let root = tuning.root_turned(t);
            assert!(rear <= root && root <= front);
        }
        assert_eq!(tuning.root_turned(tuning.rear_turn.end_s), 1.0);
    }

    #[test]
    fn compression_keeps_the_paws_and_sinks_the_body() {
        let tuning = LandingPoseTuning::default();
        let rest = rest_pose();
        let mut pose = rest_pose();
        pose.compress(0.1, 0.08, &tuning);
        for paw in ["front_paw_l", "front_paw_r", "hind_paw_l", "hind_paw_r"] {
            let moved = pose
                .root(paw)
                .translation
                .distance(rest.root(paw).translation);
            assert!(moved < 0.005, "{paw} moved {moved}");
        }
        let sunk = |bone: &str| rest.root(bone).translation.y - pose.root(bone).translation.y;
        assert!((sunk("pelvis") - 0.08).abs() < 1e-4, "{}", sunk("pelvis"));
        assert!((sunk("chest") - 0.1).abs() < 0.01, "{}", sunk("chest"));
    }

    #[test]
    fn landings_sink_fore_legs_first_and_harder_falls_deeper() {
        let tuning = LandingPoseTuning::default();
        let landing = |strength| landing(strength, 0.2);
        let (fore, hind) = tuning.sink(&landing(0.5), 0.03, 0.2);
        assert!(fore > 0.0 && hind == 0.0, "{fore} {hind}");
        let deepest = |strength| tuning.sink(&landing(strength), 0.09, 0.2);
        let (soft, hard) = (deepest(0.0), deepest(1.0));
        assert!(hard.0 > soft.0 && hard.1 > soft.1);
        assert!((soft.0 - 0.2 * 0.25).abs() < 0.01, "{soft:?}");
        assert_eq!(tuning.sink(&landing(1.0), 0.2, 0.2), (0.0, 0.0));
    }

    #[test]
    fn roll_turns_a_whole_somersault() {
        let tuning = LandingPoseTuning::default();
        let landing = landing(0.9, 0.45);
        let pelvis_at = |t: f32| {
            let mut pose = rest_pose();
            apply(&mut pose, Act::Roll { roll_t: t }, &landing, &tuning);
            *pose.local("pelvis")
        };
        let rest = bone_def("pelvis").unwrap().rest_transform();
        // Upside down half way through, back on its feet at the end.
        let half = (tuning.roll_absorb + tuning.roll_end) / 2.0 * landing.duration_s;
        assert!((pelvis_at(half).rotation * Vec3::Y).y < -0.9);
        let end = pelvis_at(landing.duration_s);
        assert!(end.rotation.angle_between(rest.rotation) < 1e-3);
        assert!(end.translation.distance(rest.translation) < 1e-3);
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
        for _ in 0..20 {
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
