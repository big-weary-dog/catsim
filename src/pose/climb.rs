//! Climb pose, a source the solve lays over the others (`solve.rs`): the hang, the pull-up, the vault and
//! the wall scramble of `movement::climb`, keyed from its public `Climb` state. The legs are its own (the
//! paws hold a ledge or a wall, not the ground), the body pitches up the wall, and where the fore paws
//! hold something the shoulders are pinned to it. The weight eases in over `pose_in_s` and back out over
//! `pose_out_s`, holding the last keyed frame while it hands back. Knobs are in `ClimbTuning`
//! (`assets/tuning/climb.ron`, see `docs/design/parkour-controls.md` § 5–7).

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy::prelude::*;

use super::math::{Clock, smoothstep, step_toward};
use super::solve::{SourcePose, rest_local};
use crate::cat::skeleton::BONES;
use crate::cat::{Cat, bone_def};
use crate::movement::{CatBody, Climb, ClimbShape, ClimbTuning, Keyed, WALL_GAP_M};

/// The bones the body bends through, pelvis to shoulders.
const SPINE_BONES: [&str; 6] = [
    "spine_1", "spine_2", "spine_3", "spine_4", "spine_5", "chest",
];
/// Where the shoulders sit from the point the fore paws hold (the edge, or the wall in front of the
/// nose), in the root's space: a little below and back, m.
const SHOULDER_FROM_HOLD: Vec3 = Vec3::new(0.0, -0.06, 0.05);
/// How far above the body's centre the fore paws hold the wall while scrambling, m.
const SCRAMBLE_HOLD_ABOVE_M: f32 = 0.14;

/// What the fore paws hold while scrambling, in the root's space: the wall just above the nose.
fn scramble_hold(body: &CatBody) -> Vec3 {
    body.centre()
        + Vec3::new(
            0.0,
            SCRAMBLE_HOLD_ABOVE_M,
            -(body.length_m / 2.0 + WALL_GAP_M),
        )
}

/// The pose a keyed move asks for, at full weight.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ClimbFrame {
    shape: ClimbShape,
    /// Where the shoulders go, in the root's space, and how far that overrides the pitched body.
    shoulders: Option<(Vec3, f32)>,
    /// Swing of the scrabbling fore and hind legs, 0 to 1 of `scrabble_deg`.
    scrabble_fore: f32,
    scrabble_hind: f32,
    /// Seconds into the move, for the scrabble's phase.
    time: f32,
}

/// The source's state, on the cat root.
#[derive(Component, Debug, Clone, Default)]
pub(super) struct ClimbPose {
    /// How far the source covers the ones below, 0 to 1 (before easing).
    cover: f32,
    /// The last frame of a keyed move, held while handing back.
    frame: ClimbFrame,
}

pub struct ClimbPosePlugin;

impl Plugin for ClimbPosePlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(add_climb_pose);
    }
}

fn add_climb_pose(add: On<Add<Cat>>, mut commands: Commands) {
    commands.entity(add.entity).insert(ClimbPose::default());
}

/// The frame keyed move `keyed` asks for `time` s in, for a cat whose root is at `root`.
fn climb_frame(
    keyed: &Keyed,
    time: f32,
    root: &Transform,
    t: &ClimbTuning,
    body: &CatBody,
) -> ClimbFrame {
    let local = |p: Vec3| root.rotation.inverse() * (p - root.translation);
    let frame = ClimbFrame { time, ..default() };
    match keyed {
        Keyed::Hang { ledge, .. } => ClimbFrame {
            shape: t.hang,
            shoulders: Some((local(ledge.edge) + SHOULDER_FROM_HOLD, 1.0)),
            scrabble_hind: 0.2,
            ..frame
        },
        Keyed::Pull { ledge, .. } => {
            let s = time / t.pull_up_time_s.max(1e-3);
            let shape = t
                .hang
                .lerp(&t.pull, smoothstep(0.0, 0.35, s))
                .lerp(&ClimbShape::default(), smoothstep(0.65, 1.0, s));
            ClimbFrame {
                shape,
                shoulders: Some((
                    local(ledge.edge) + SHOULDER_FROM_HOLD,
                    // The paws hold the edge while the body rises to it, then it carries them over.
                    1.0 - smoothstep(0.1, 0.5, s),
                )),
                scrabble_hind: (PI * s.min(1.0)).sin(),
                ..frame
            }
        }
        Keyed::Vault { arc, .. } => {
            let s = time / arc.duration.max(1e-3);
            ClimbFrame {
                shape: t.vault_rise.lerp(&t.vault_fall, smoothstep(0.3, 0.7, s)),
                ..frame
            }
        }
        Keyed::Scramble { .. } => ClimbFrame {
            shape: t.scramble,
            shoulders: Some((scramble_hold(body) + SHOULDER_FROM_HOLD, 1.0)),
            scrabble_fore: 1.0,
            scrabble_hind: 1.0,
            ..frame
        },
    }
}

fn pitch(deg: f32) -> Quat {
    Quat::from_rotation_x(deg.to_radians())
}

/// Where the chest joint sits from the pelvis joint, in the pelvis's space, with each spine bone bent
/// by `spine_deg`.
fn chest_from_pelvis(spine_deg: f32) -> Vec3 {
    let mut at = Vec3::ZERO;
    let mut turn = Quat::IDENTITY;
    for name in SPINE_BONES {
        let rest = bone_def(name).map_or(Transform::IDENTITY, |def| def.rest_transform());
        at += turn * rest.translation;
        turn = turn * rest.rotation * pitch(spine_deg);
    }
    at
}

/// The pelvis with its chest joint on `shoulders`, pitched by `shape`.
fn held_pelvis(shoulders: Vec3, shape: &ClimbShape) -> Transform {
    let rest = rest_local("pelvis");
    let rotation = pitch(shape.body_pitch_deg) * rest.rotation;
    Transform {
        translation: shoulders - rotation * chest_from_pelvis(shape.spine_deg),
        rotation,
        scale: rest.scale,
    }
}

/// Bone `name`'s angle about its own +X in `frame`, deg, if the climb poses it.
fn bone_deg(name: &str, frame: &ClimbFrame, t: &ClimbTuning) -> Option<f32> {
    let shape = &frame.shape;
    let side = if name.ends_with("_r") { PI } else { 0.0 };
    let stroke = (TAU * t.scrabble_hz * frame.time + side).sin() * t.scrabble_deg;
    // The hind legs stroke a quarter turn behind the fore legs.
    let hind = (TAU * t.scrabble_hz * frame.time + side + FRAC_PI_2).sin()
        * t.scrabble_deg
        * frame.scrabble_hind;
    Some(match name.trim_end_matches("_l").trim_end_matches("_r") {
        "humerus" => shape.humerus_deg + stroke * frame.scrabble_fore,
        "radius" => shape.radius_deg - stroke * frame.scrabble_fore * 0.6,
        "front_paw" => shape.front_paw_deg,
        "femur" => shape.femur_deg + hind,
        "tibia" => shape.tibia_deg - hind,
        "tarsus" => shape.tarsus_deg,
        "neck_1" | "neck_2" => shape.neck_deg,
        _ if SPINE_BONES.contains(&name) => shape.spine_deg,
        _ => return None,
    })
}

/// Steps the weight by the frame and returns the climb's pose.
pub(super) fn pose(
    state: &mut ClimbPose,
    tuning: &ClimbTuning,
    body: &CatBody,
    clock: Clock,
    climb: &Climb,
    root: &Transform,
) -> SourcePose {
    let (target, secs) = match &climb.keyed {
        Some(keyed) => {
            state.frame = climb_frame(keyed, clock.back(climb.time), root, tuning, body);
            (1.0, tuning.pose_in_s)
        }
        None => (0.0, tuning.pose_out_s),
    };
    state.cover = step_toward(state.cover, target, clock.dt / secs.max(1e-3));
    let weight = smoothstep(0.0, 1.0, state.cover);
    if weight <= 0.0 {
        return SourcePose::default();
    }
    let frame = &state.frame;
    SourcePose {
        rotations: BONES
            .iter()
            .filter_map(|bone| {
                let deg = bone_deg(bone.name, frame, tuning)?;
                Some((bone.name, bone.rest_transform().rotation * pitch(deg)))
            })
            .collect(),
        shift: super::solve::Shift {
            pitch: frame.shape.body_pitch_deg.to_radians(),
            ..default()
        },
        pelvis: frame
            .shoulders
            .map(|(shoulders, w)| (held_pelvis(shoulders, &frame.shape), w)),
        free: 1.0,
        weight,
        ..default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_puts_the_shoulders_on_the_wall() {
        // The pinned pelvis puts the chest joint where it is asked to go.
        let shape = ClimbTuning::default().hang;
        let at = Vec3::new(0.0, 0.05, -0.2);
        let pelvis = held_pelvis(at, &shape);
        let chest = pelvis.translation + pelvis.rotation * chest_from_pelvis(shape.spine_deg);
        assert!(chest.distance(at) < 1e-5, "{chest}");
        // The nose is up.
        assert!((pelvis.rotation * Vec3::NEG_Z).y > 0.5);
    }

    #[test]
    fn weight_eases_in_and_holds_the_frame_on_the_way_out() {
        let tuning = ClimbTuning::default();
        let mut state = ClimbPose::default();
        let mut climb = Climb::default();
        let root = Transform::default();
        let first = pose(
            &mut state,
            &tuning,
            &CatBody::default(),
            Clock::frame(1.0 / 60.0),
            &climb,
            &root,
        );
        assert_eq!(first.weight, 0.0);
        climb.keyed = Some(Keyed::Scramble {
            normal: Vec3::Z,
            wall_xz: Vec2::ZERO,
            from_y: 0.0,
        });
        let mut last = 0.0;
        for _ in 0..10 {
            let w = pose(
                &mut state,
                &tuning,
                &CatBody::default(),
                Clock::frame(1.0 / 60.0),
                &climb,
                &root,
            )
            .weight;
            assert!(w >= last && w - last < 0.5, "{last} to {w}");
            last = w;
        }
        assert_eq!(last, 1.0);
        climb.keyed = None;
        let out = pose(
            &mut state,
            &tuning,
            &CatBody::default(),
            Clock::frame(1.0 / 60.0),
            &climb,
            &root,
        );
        assert!(out.weight > 0.5 && out.weight < 1.0, "{}", out.weight);
        assert!(
            out.pelvis.is_some(),
            "the scramble's hold stays while handing back"
        );
    }
}
