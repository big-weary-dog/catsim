//! The pose solve, in `PoseSet`: the one system that builds the cat's whole pose each frame and writes
//! every bone once. In order:
//!
//! 1. the locomotion base pose from the gait (`gait.rs`);
//! 2. masked, weighted overlays from the pose sources, in order: the tail (`tail.rs`), the air shapes
//!    (`air.rs`), righting and touch-down (`landing.rs`) and the climb (`climb.rs`);
//! 3. the spine and shoulder blades kept in their range: each spine joint's sideways bend and each
//!    thoracic torsion joint's twist (`joint_rom.spine`), and each blade's slide along the ribs
//!    (`joint_rom.scapula`), which is the one way a blade moves besides turning about its top;
//! 4. the pelvis: the gait's height and pitch over the ground, moved by each source's `Shift` and held
//!    where a source pins it;
//! 5. the paws placed by two-bone IK (thigh and shin, or upper arm and forearm) to put the hock or wrist
//!    above each paw, and the last segment turned to reach it, with the hock or wrist tilted where that
//!    keeps the leg's joints in range without moving the paw. A source that poses the legs itself (in
//!    the air, curled in a roll, on a wall) frees them from the paws by its weight, but a freed paw that
//!    would go through the ground is put on it;
//! 6. each joint of a leg whose paw is off the ground clamped to its range of motion (`joint_rom` in
//!    `crate::reference`). A planted leg was kept in range in step 5 as far as its paw allows: clamping
//!    it further would push the paw through the floor.
//!
//! A source returns its pose instead of writing bones: per-bone local rotations, whose bones are its
//! mask, turns added to what is below, and a weight. A source eases its own weight in and out, so a
//! hand-over between states is a blend of weights over time. The IK is written here: no IK crate supports
//! Bevy 0.20 yet (`bevy_mod_inverse_kinematics` and `bevy_skeleton_modifiers` are on 0.19, `bevy_fabrik`
//! on 0.15), and a cat leg needs only the closed-form two-bone solve.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use avian3d::prelude::*;
use bevy::prelude::*;

use super::air::{self, AirPoseState, AirPoseTuning};
use super::climb::{self, ClimbPose};
use super::gait::{self, GaitState, GaitTuning};
use super::landing::{self, LandingPoseState, LandingPoseTuning, Righting};
use super::math::{BODY_PIVOT, Clock, blend};
use super::tail::{self, TailState, TailTuning};
use crate::analysis::metrics::rom_limits;
use crate::cat::Cat;
use crate::cat::skeleton::{
    BONES, Bone, CatBones, SPINE, TORSION, bone_def, rest_root_space, scapula_slide_axis,
    scapula_slide_limit,
};
use crate::input::CatInput;
use crate::movement::{CatBody, Climb, ClimbTuning, Landing, Movement};
use crate::reference::{CatReference, Rom};
use crate::telemetry::joints::{
    AngleDef, FORE_ANGLES, HIND_ANGLES, Limb, Side, Skeleton, bone_of, included_deg,
};

/// One leg's bones: two solved by IK, the segment turned to reach the paw, and the paw (the ground
/// contact point is the paw bone's joint).
pub(super) struct Leg {
    pub upper: &'static str,
    pub lower: &'static str,
    pub ankle: &'static str,
    pub paw: &'static str,
    pub scapula: Option<&'static str>,
    pub limb: Limb,
    pub side: Side,
}

/// The legs in footfall order: LH, LF, RH, RF.
pub(super) const LEGS: [Leg; 4] = [
    Leg {
        upper: "femur_l",
        lower: "tibia_l",
        ankle: "tarsus_l",
        paw: "hind_paw_l",
        scapula: None,
        limb: Limb::Hind,
        side: Side::Left,
    },
    Leg {
        upper: "humerus_l",
        lower: "radius_l",
        ankle: "front_paw_l",
        paw: "front_toes_l",
        scapula: Some("scapula_l"),
        limb: Limb::Fore,
        side: Side::Left,
    },
    Leg {
        upper: "femur_r",
        lower: "tibia_r",
        ankle: "tarsus_r",
        paw: "hind_paw_r",
        scapula: None,
        limb: Limb::Hind,
        side: Side::Right,
    },
    Leg {
        upper: "humerus_r",
        lower: "radius_r",
        ankle: "front_paw_r",
        paw: "front_toes_r",
        scapula: Some("scapula_r"),
        limb: Limb::Fore,
        side: Side::Right,
    },
];

/// A pose source's pose: bone-local rotations (and the odd translation) for the bones it covers, which
/// are its mask, and how much it covers the pose below it.
#[derive(Debug, Clone, Default)]
pub(super) struct SourcePose {
    pub rotations: HashMap<&'static str, Quat>,
    pub translations: HashMap<&'static str, Vec3>,
    /// Bone-local turns added after the bone's rotation below.
    pub turns: HashMap<&'static str, Quat>,
    /// How the source moves the pelvis off the gait's body.
    pub shift: Shift,
    /// Where the source pins the pelvis (local transform), and how much of its weight that takes.
    pub pelvis: Option<(Transform, f32)>,
    /// How much the source frees the legs from the paws, 0 to 1: at 1 its leg rotations stand and the IK
    /// is let go.
    pub free: f32,
    pub weight: f32,
}

/// How a source moves the pelvis, in the cat root's space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Shift {
    /// How far the hips sink, m.
    pub drop: f32,
    /// How far the hips move back, m.
    pub back: f32,
    /// Pitch of the whole body about the middle of the trunk; positive lifts the nose.
    pub pitch: f32,
    /// Turn of the pelvis about its joint.
    pub twist: Quat,
}

impl Default for Shift {
    fn default() -> Self {
        Self {
            drop: 0.0,
            back: 0.0,
            pitch: 0.0,
            twist: Quat::IDENTITY,
        }
    }
}

impl Shift {
    /// `self` with `w` of `other` added.
    fn add(self, other: &Shift, w: f32) -> Self {
        Self {
            drop: self.drop + other.drop * w,
            back: self.back + other.back * w,
            pitch: self.pitch + other.pitch * w,
            twist: Quat::IDENTITY.slerp(other.twist, w) * self.twist,
        }
    }

    /// `pelvis` moved by the shift.
    fn apply(&self, pelvis: Transform) -> Transform {
        let turn = Quat::from_rotation_x(self.pitch);
        let pivot = pelvis.translation + pelvis.rotation * BODY_PIVOT;
        Transform {
            translation: pivot
                + turn * (pelvis.translation - pivot)
                + Vec3::new(0.0, -self.drop, self.back),
            rotation: self.twist * turn * pelvis.rotation,
            scale: pelvis.scale,
        }
    }
}

/// Where the pelvis sits, in the cat root's space.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Body {
    /// Ground height under the body.
    pub ground: f32,
    /// Pelvis height over the ground, before the lean.
    pub height: f32,
    /// Roll into a turn, about the ground point; positive to the left.
    pub lean: f32,
    /// Pitch of the pelvis; positive lifts its front.
    pub pitch: f32,
}

/// Where a leg's paw goes, in the cat root's space.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Paw {
    pub at: Vec3,
    /// Tilt of the hock or wrist segment back from its rest angle, rad.
    pub tilt: f32,
    /// How far the paw curls under, rad.
    pub curl: f32,
    /// Whether the paw is down on the ground.
    pub planted: bool,
    /// Height of the ground under the paw, root space, if there is ground in reach: no paw goes below.
    pub floor: Option<f32>,
}

/// What the gait gives the solve: its base pose, the body over the ground and the paws.
#[derive(Debug, Clone, Default)]
pub(super) struct Locomotion {
    pub base: SourcePose,
    pub body: Body,
    pub paws: [Paw; 4],
}

/// The pelvis's local transform for `body`. The lean turns about the ground point, so the body shifts
/// into the turn over the planted paws.
pub(super) fn pelvis(body: &Body) -> Transform {
    let rest = rest_local("pelvis");
    let lean = Quat::from_rotation_z(body.lean);
    Transform {
        translation: Vec3::new(0.0, body.ground, 0.0)
            + lean * Vec3::new(0.0, body.height, rest.translation.z),
        rotation: lean * Quat::from_rotation_x(body.pitch) * rest.rotation,
        ..rest
    }
}

/// Every bone's local transform for `locomotion` with `overlays` over it, in order.
pub(super) fn solve(
    locomotion: &Locomotion,
    overlays: &[&SourcePose],
) -> HashMap<&'static str, Transform> {
    // 1. Base.
    let mut locals: HashMap<&'static str, Transform> =
        BONES.iter().map(|b| (b.name, b.rest_transform())).collect();
    put(&mut locals, &locomotion.base);
    // 2. Overlays.
    for overlay in overlays {
        put(&mut locals, overlay);
    }
    // 3. Spine and shoulder blades.
    let reference = CatReference::get();
    clamp_spine(&mut locals, reference);
    clamp_scapulae(&mut locals);
    // 4. Pelvis.
    let shift = overlays.iter().fold(Shift::default(), |shift, o| {
        shift.add(&o.shift, o.weight.clamp(0.0, 1.0))
    });
    let mut at = shift.apply(pelvis(&locomotion.body));
    for overlay in overlays {
        if let Some((pinned, share)) = overlay.pelvis {
            at = blend(at, pinned, (overlay.weight * share).clamp(0.0, 1.0));
        }
    }
    locals.insert("pelvis", at);
    // 5. Paws, as far as no source frees the legs from them.
    let held = overlays.iter().fold(1.0, |held, o| {
        held * (1.0 - (o.weight * o.free).clamp(0.0, 1.0))
    });
    let free = 1.0 - held;
    let posed = locals.clone();
    for (leg, paw) in LEGS.iter().zip(locomotion.paws) {
        place_paw_in_range(&mut locals, leg, paw, reference);
        if free > 0.0 {
            for bone in [leg.upper, leg.lower, leg.ankle, leg.paw] {
                let local = locals.get_mut(bone).unwrap();
                local.rotation = local.rotation.slerp(posed[bone].rotation, free);
            }
            // A freed paw that would go through the ground stands on it instead.
            let at = root_of(&locals, leg.paw).translation;
            if let Some(floor) = paw.floor.filter(|floor| at.y < *floor) {
                let on = Paw {
                    at: at.with_y(floor),
                    ..paw
                };
                place_paw_in_range(&mut locals, leg, on, reference);
            }
        }
    }
    // 6. Range of motion.
    for (leg, paw) in LEGS.iter().zip(locomotion.paws) {
        if !paw.planted || free > 0.0 {
            clamp_rom(&mut locals, leg, paw.at.y, reference);
        }
    }
    locals
}

/// Lays `source` over `locals` by its weight.
fn put(locals: &mut HashMap<&'static str, Transform>, source: &SourcePose) {
    let w = source.weight.clamp(0.0, 1.0);
    if w <= 0.0 {
        return;
    }
    for (name, rotation) in &source.rotations {
        if let Some(local) = locals.get_mut(name) {
            local.rotation = local.rotation.slerp(*rotation, w);
        }
    }
    for (name, translation) in &source.translations {
        if let Some(local) = locals.get_mut(name) {
            local.translation = local.translation.lerp(*translation, w);
        }
    }
    for (name, turn) in &source.turns {
        if let Some(local) = locals.get_mut(name) {
            local.rotation *= Quat::IDENTITY.slerp(*turn, w);
        }
    }
}

fn rest_root(name: &str) -> Transform {
    static REST: OnceLock<HashMap<&'static str, Transform>> = OnceLock::new();
    REST.get_or_init(rest_root_space)[name]
}

/// Largest change to a hock or wrist tilt the solve makes to keep a leg in range, deg, and its step.
const TILT_SEARCH_DEG: f32 = 60.0;
const TILT_STEP_DEG: f32 = 2.0;
/// How far past where the solve wants it a paw may end up (further off its target than the gait's own
/// tilt leaves it, or lower than its floor), m.
const PAW_SLACK_M: f32 = 1e-4;

/// `place_paw`, kept inside the range of every joint of the leg. The hock or wrist tilt is the leg's one
/// free turn that leaves the paw where it is: take the nearest tilt that brings the leg in range, or that
/// leaves the least over.
fn place_paw_in_range(
    locals: &mut HashMap<&'static str, Transform>,
    leg: &Leg,
    paw: Paw,
    reference: &CatReference,
) {
    let joints: Vec<_> = leg_joints(leg.limb, reference).collect();
    let over = |locals: &HashMap<&'static str, Transform>| {
        let root = root_space(locals);
        joints
            .iter()
            .filter_map(|(def, flexed, extended)| {
                let angle = joint_angle(&root, def, leg.limb, leg.side)?;
                Some(past_limit(angle, *flexed, *extended).abs())
            })
            .fold(0.0_f32, f32::max)
    };
    // How far the paw lands from its target, m.
    let miss = |locals: &HashMap<&'static str, Transform>| {
        root_of(locals, leg.paw).translation.distance(paw.at)
    };
    place_paw(locals, leg, paw);
    let mut best = (over(locals), paw);
    // A tilt that lets the paw fall short of its target is no use.
    let reach = miss(locals) + PAW_SLACK_M;
    let steps = (TILT_SEARCH_DEG / TILT_STEP_DEG) as i32;
    'search: for k in 1..=steps {
        if best.0 <= ROM_SLACK_DEG {
            break;
        }
        for sign in [1.0, -1.0] {
            let tilt = paw.tilt + (sign * k as f32 * TILT_STEP_DEG).to_radians();
            let tried = Paw { tilt, ..paw };
            place_paw(locals, leg, tried);
            if miss(locals) > reach {
                continue;
            }
            let left = over(locals);
            if left < best.0 {
                best = (left, tried);
            }
            if left <= ROM_SLACK_DEG {
                break 'search;
            }
        }
    }
    place_paw(locals, leg, best.1);
}

/// Two-bone IK to the hock or wrist above the paw, then the last segment to the paw.
fn place_paw(locals: &mut HashMap<&'static str, Transform>, leg: &Leg, paw: Paw) {
    let rest_paw = rest_root(leg.paw);
    let tilt = Quat::from_rotation_x(-paw.tilt);
    let ankle_target = paw.at + tilt * (rest_root(leg.ankle).translation - rest_paw.translation);

    let parent = root_of(locals, bone_def(leg.upper).and_then(|b| b.parent).unwrap());
    let upper = rest_local(leg.upper);
    let lower = rest_local(leg.lower);
    let ankle = rest_local(leg.ankle);
    let hip = parent.transform_point(upper.translation);
    let (r_upper, r_lower) = two_bone(
        hip,
        parent.rotation * upper.rotation,
        lower.translation,
        lower.rotation,
        ankle.translation,
        ankle_target,
    );
    locals.insert(
        leg.upper,
        upper.with_rotation(parent.rotation.inverse() * r_upper),
    );
    locals.insert(leg.lower, lower.with_rotation(r_upper.inverse() * r_lower));
    let ankle_at = hip + r_upper * lower.translation + r_lower * ankle.translation;
    let r_ankle_rest = r_lower * ankle.rotation;
    let paw_local = rest_local(leg.paw);
    let r_ankle = arc(r_ankle_rest * paw_local.translation, paw.at - ankle_at) * r_ankle_rest;
    locals.insert(leg.ankle, ankle.with_rotation(r_lower.inverse() * r_ankle));
    // A planted paw stays fixed on the ground instead of spinning on the floor when the chest or
    // leg turns above it; once the paw clears ground-contact hysteresis (> 15 mm above the floor),
    // blend in the ankle's yaw smoothly so the knuckle bends sagittally in swing without slipping.
    let lift = if paw.planted {
        0.0
    } else {
        paw.floor.map_or(1.0, |floor| {
            ((paw.at.y - floor - 0.015) / 0.01).clamp(0.0, 1.0)
        })
    };
    let yaw = if lift > 0.0 {
        let right = r_ankle * Vec3::X;
        if right.x * right.x + right.z * right.z > 1e-6 {
            Quat::IDENTITY.slerp(Quat::from_rotation_y((-right.z).atan2(right.x)), lift)
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };
    let r_paw = yaw * Quat::from_rotation_x(-paw.curl) * rest_paw.rotation;
    locals.insert(leg.paw, paw_local.with_rotation(r_ankle.inverse() * r_paw));
}

/// Root-space rotations of a two-bone chain (upper bone at `hip`, root-space rotation `r_upper`;
/// lower bone at `lower_offset` in it with local rotation `lower_rotation`; end at `end_offset` in the
/// lower bone) that put the end on `target`, or as near as the bones reach. The middle joint bends
/// the way it does in the rest pose.
fn two_bone(
    hip: Vec3,
    r_upper: Quat,
    lower_offset: Vec3,
    lower_rotation: Quat,
    end_offset: Vec3,
    target: Vec3,
) -> (Quat, Quat) {
    let (l1, l2) = (lower_offset.length(), end_offset.length());
    let knee0 = hip + r_upper * lower_offset;
    let end0 = knee0 + r_upper * lower_rotation * end_offset;
    let to = target - hip;
    let dir = to
        .try_normalize()
        .or((end0 - hip).try_normalize())
        .unwrap_or(Vec3::NEG_Y);
    let d = to.length().clamp((l1 - l2).abs() + 1e-4, l1 + l2 - 1e-4);
    let bend = knee0 - hip;
    // The way the knee sticks out from the hip-to-end line as posed, kept square to the new line.
    let line = (end0 - hip).try_normalize().unwrap_or(dir);
    let pole = bend - line * line.dot(bend);
    let pole = (pole - dir * dir.dot(pole))
        .try_normalize()
        .unwrap_or_else(|| dir.any_orthonormal_vector());
    let cos = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let knee = hip + l1 * (cos * dir + (1.0 - cos * cos).sqrt() * pole);
    let r_upper = arc(bend, knee - hip) * r_upper;
    let r_lower = r_upper * lower_rotation;
    let r_lower = arc(r_lower * end_offset, hip + dir * d - knee) * r_lower;
    (r_upper, r_lower)
}

/// The shortest rotation taking direction `from` to `to`.
fn arc(from: Vec3, to: Vec3) -> Quat {
    match (from.try_normalize(), to.try_normalize()) {
        (Some(from), Some(to)) => Quat::from_rotation_arc(from, to),
        _ => Quat::IDENTITY,
    }
}

/// Passes of the clamp per joint: a leg out of the girdle's plane reads its angle in 3D, so one turn
/// about the girdle's side axis can leave a little over.
const ROM_PASSES: usize = 3;
/// How far past a limit a joint may read after the clamp, deg.
const ROM_SLACK_DEG: f32 = 0.05;

/// The joints of `limb` with a range, proximal first, with their flexion and extension limits, deg.
/// The ranges are `rom_limits`', and the MCP's: `joint_rom` has none, so it takes the MTP's, the same
/// joint of the hind paw (dossier § 2.1).
fn leg_joints(
    limb: Limb,
    reference: &CatReference,
) -> impl Iterator<Item = (&'static AngleDef, f32, f32)> {
    let mut limits: Vec<(&str, &Rom)> = rom_limits(reference).into();
    limits.push(("mcp", &reference.joint_rom.mtp));
    let angles = match limb {
        Limb::Fore => FORE_ANGLES,
        Limb::Hind => HIND_ANGLES,
    };
    angles.iter().filter_map(move |def| {
        let (_, rom) = limits.iter().find(|(name, _)| *name == def.name)?;
        Some((def, rom.flexion_deg as f32, rom.extension_deg as f32))
    })
}

/// The girdle bone a limb's angles are read about.
fn girdle(limb: Limb) -> &'static str {
    match limb {
        Limb::Fore => "fore_girdle",
        Limb::Hind => "hind_girdle",
    }
}

/// Joint `def` of the leg on `side`, deg, read as the telemetry reads it (`telemetry::joints`).
fn joint_angle(
    root: &BTreeMap<String, Transform>,
    def: &AngleDef,
    limb: Limb,
    side: Side,
) -> Option<f32> {
    let skeleton = Skeleton(root);
    let right = skeleton.bone(girdle(limb), side)?.rotation * Vec3::X;
    Some(included_deg(
        skeleton.point(def.from, side)?,
        skeleton.point(def.at, side)?,
        skeleton.point(def.to, side)?,
        right,
        def.flex,
    ))
}

/// Keeps each spine joint's sideways bend (yaw from rest) within `joint_rom.spine`'s limit per joint,
/// and each torsion joint's twist (roll from rest) within its share of the spine's total torsion. The
/// lumbar and thoracolumbar joints' twist has no value in `joint_rom` and is left as posed.
fn clamp_spine(locals: &mut HashMap<&'static str, Transform>, reference: &CatReference) {
    let bend = reference
        .value("joint_rom.spine.lateral_flexion_per_joint_deg_max")
        .to_radians() as f32;
    let twist = reference
        .value("joint_rom.spine.torsion_total_deg")
        .to_radians() as f32
        / TORSION.len() as f32;
    for name in SPINE {
        let Some(local) = locals.get_mut(name) else {
            continue;
        };
        let rest = rest_local(name).rotation;
        let (yaw, pitch, roll) = (rest.inverse() * local.rotation).to_euler(EulerRot::YXZ);
        let twist = if TORSION.contains(&name) {
            twist
        } else {
            f32::INFINITY
        };
        let (kept_yaw, kept_roll) = (yaw.clamp(-bend, bend), roll.clamp(-twist, twist));
        if kept_yaw != yaw || kept_roll != roll {
            local.rotation = rest * Quat::from_euler(EulerRot::YXZ, kept_yaw, pitch, kept_roll);
        }
    }
}

/// Puts each shoulder blade's move from rest onto its slide along the ribs (`scapula_slide_axis`),
/// within `scapula_slide_limit` either way.
fn clamp_scapulae(locals: &mut HashMap<&'static str, Transform>) {
    let limit = scapula_slide_limit();
    for scapula in LEGS.iter().filter_map(|leg| leg.scapula) {
        let Some(local) = locals.get_mut(scapula) else {
            continue;
        };
        let rest = rest_local(scapula).translation;
        let axis = scapula_slide_axis(scapula);
        let moved = local.translation - rest;
        let slid = rest + axis * moved.dot(axis).clamp(-limit, limit);
        if slid.distance(local.translation) > 1e-6 {
            local.translation = slid;
        }
    }
}

/// Turns each joint of `leg` that reads outside its range back to the nearest limit, hip or shoulder
/// first, about the girdle's side axis. An angle wrapped past 0 or 360 goes back the short way round.
/// A turn that would take the foot lower than both where it was and `floor` (root-space height, the
/// paw's target) is not made: the paw would go through the ground.
fn clamp_rom(
    locals: &mut HashMap<&'static str, Transform>,
    leg: &Leg,
    floor: f32,
    reference: &CatReference,
) {
    let (limb, side) = (leg.limb, leg.side);
    // The lowest point of the foot: the bones below the hock or wrist.
    let foot = |root: &BTreeMap<String, Transform>| {
        BONES
            .iter()
            .filter(|b| below(b.name, leg.ankle))
            .map(|b| root[b.name].translation.y)
            .fold(f32::MAX, f32::min)
    };
    for (def, flexed, extended) in leg_joints(limb, reference) {
        let Some((bone, _)) = bone_of(def.at, side) else {
            continue;
        };
        for _ in 0..ROM_PASSES {
            let root = root_space(locals);
            let Some(angle) = joint_angle(&root, def, limb, side) else {
                break;
            };
            let delta = past_limit(angle, flexed, extended);
            if delta.abs() <= ROM_SLACK_DEG {
                break;
            }
            // Turning the distal segment about `right · flex` folds the joint (the angle drops).
            let right = root[girdle_bone(limb, side)].rotation * Vec3::X;
            let turn = Quat::from_axis_angle(right * def.flex, -delta.to_radians());
            let parent = bone_def(bone)
                .and_then(|d| d.parent)
                .map_or(Transform::IDENTITY, |p| root[p]);
            let rotation = turn * root[bone].rotation;
            let Some(local) = locals.get_mut(bone) else {
                break;
            };
            let was = local.rotation;
            local.rotation = parent.rotation.inverse() * rotation;
            let lowest = foot(&root).min(floor) - PAW_SLACK_M;
            if foot(&root_space(locals)) < lowest {
                locals.insert(
                    bone,
                    Transform {
                        rotation: was,
                        ..locals[bone]
                    },
                );
                break;
            }
        }
    }
}

/// Whether bone `name` hangs below `ancestor` in the skeleton.
fn below(name: &str, ancestor: &str) -> bool {
    let mut parent = bone_def(name).and_then(|b| b.parent);
    while let Some(p) = parent {
        if p == ancestor {
            return true;
        }
        parent = bone_def(p).and_then(|b| b.parent);
    }
    false
}

/// The bone a limb's girdle sits on.
fn girdle_bone(limb: Limb, side: Side) -> &'static str {
    bone_of(girdle(limb), side).map_or("pelvis", |(b, _)| b)
}

/// The turn, deg, that brings `angle` (0 to 360) into `flexed..=extended` by the shorter way round, or
/// 0 when it is inside.
fn past_limit(angle: f32, flexed: f32, extended: f32) -> f32 {
    if (flexed..=extended).contains(&angle) {
        return 0.0;
    }
    let wrap = |d: f32| (d + 180.0).rem_euclid(360.0) - 180.0;
    let (to_flexed, to_extended) = (wrap(flexed - angle), wrap(extended - angle));
    if to_flexed.abs() < to_extended.abs() {
        to_flexed
    } else {
        to_extended
    }
}

/// Every bone of `locals` in the root's space, by name, as the telemetry's `Skeleton` reads them.
fn root_space(locals: &HashMap<&'static str, Transform>) -> BTreeMap<String, Transform> {
    let mut root: BTreeMap<String, Transform> = BTreeMap::new();
    // `BONES` lists parents before children.
    for def in BONES.iter() {
        let local = locals
            .get(def.name)
            .copied()
            .unwrap_or_else(|| def.rest_transform());
        let at = match def.parent {
            Some(parent) => root[parent].mul_transform(local),
            None => local,
        };
        root.insert(def.name.to_string(), at);
    }
    root
}

pub(super) fn rest_local(name: &str) -> Transform {
    bone_def(name)
        .unwrap_or_else(|| panic!("no bone {name}"))
        .rest_transform()
}

/// Bone `name` in the root's space, from `locals` where given and the rest pose elsewhere.
pub(super) fn root_of(locals: &HashMap<&'static str, Transform>, name: &str) -> Transform {
    let def = bone_def(name).unwrap_or_else(|| panic!("no bone {name}"));
    let local = locals
        .get(name)
        .copied()
        .unwrap_or_else(|| def.rest_transform());
    match def.parent {
        Some(parent) => root_of(locals, parent).mul_transform(local),
        None => local,
    }
}

/// What the solve reads and keeps on each cat.
type SolvedCat = (
    Entity,
    &'static Transform,
    &'static Movement,
    &'static Landing,
    &'static Righting,
    &'static Climb,
    &'static CatBones,
    &'static mut GaitState,
    &'static mut TailState,
    &'static mut AirPoseState,
    &'static mut LandingPoseState,
    &'static mut ClimbPose,
);

/// Every source's tuning.
#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct Tunings<'w> {
    gait: Res<'w, GaitTuning>,
    tail: Res<'w, TailTuning>,
    air: Res<'w, AirPoseTuning>,
    landing: Res<'w, LandingPoseTuning>,
    climb: Res<'w, ClimbTuning>,
}

/// The frame's time, and the fixed steps' for where the interpolated body shows.
#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct Clocks<'w> {
    time: Res<'w, Time>,
    fixed: Res<'w, Time<Fixed>>,
}

/// Builds and writes each cat's pose.
pub(super) fn solve_pose(
    clocks: Clocks,
    input: Res<CatInput>,
    tunings: Tunings,
    body: Res<CatBody>,
    spatial: SpatialQuery,
    mut cats: Query<SolvedCat, With<Cat>>,
    mut bones: Query<&mut Transform, (With<Bone>, Without<Cat>)>,
) {
    for (
        cat,
        root,
        movement,
        landing,
        righting,
        climb,
        cat_bones,
        mut gait,
        mut tail,
        mut air,
        mut touch,
        mut climb_pose,
    ) in &mut cats
    {
        let clock = Clock::of(&clocks.time, &clocks.fixed);
        let ground = gait::ground_probe(&spatial, cat, root);
        let locomotion = gait.advance(
            &tunings.gait,
            &gait::Frame::new(&clocks.time, root, &body, movement),
            ground,
        );
        let tail = tail::pose(&mut tail, &tunings.tail, &clocks.time, root, movement);
        let air = air::pose(&mut air, &tunings.air, clock, &input, movement);
        let [righted, touched] = landing::pose(
            &mut touch,
            &tunings.landing,
            &body,
            clock,
            movement,
            landing,
            righting,
        );
        let climbed = climb::pose(&mut climb_pose, &tunings.climb, &body, clock, climb, root);
        let sources = [&tail, &air, &righted, &touched, &climbed];
        for (name, local) in solve(&locomotion, &sources) {
            if let Some(mut bone) = cat_bones.get(name).and_then(|e| bones.get_mut(e).ok()) {
                *bone = local;
            }
        }
    }
}

/// The cat standing on flat ground, every paw down under its hip or shoulder.
#[cfg(test)]
pub(in crate::pose) fn standing() -> Locomotion {
    let rest = rest_root_space();
    Locomotion {
        body: Body {
            height: rest_local("pelvis").translation.y,
            ..default()
        },
        paws: LEGS.map(|leg| Paw {
            at: rest[leg.paw].translation,
            planted: true,
            ..default()
        }),
        ..default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::joints::LEGS as JOINT_LEGS;

    #[test]
    fn two_bone_reaches_and_keeps_the_knee_forward() {
        let rest = rest_root_space();
        let hip = rest["femur_l"].translation;
        let lower = rest_local("tibia_l");
        let ankle = rest_local("tarsus_l");
        for target in [
            hip + Vec3::new(0.0, -0.12, 0.0),
            hip + Vec3::new(0.0, -0.1, -0.08),
            hip + Vec3::new(0.0, -0.1, 0.08),
        ] {
            let (ru, rl) = two_bone(
                hip,
                Quat::IDENTITY,
                lower.translation,
                lower.rotation,
                ankle.translation,
                target,
            );
            let knee = hip + ru * lower.translation;
            let end = knee + rl * ankle.translation;
            assert!(end.distance(target) < 1e-4, "{end} for {target}");
            // The knee bends forward (-Z) of the hip-to-hock line.
            let mid = (hip + end) / 2.0;
            assert!(knee.z < mid.z, "knee {knee} behind {mid}");
        }
        // Out of reach: the leg points straight at the target.
        let far = hip + Vec3::new(0.0, -1.0, 0.0);
        let (ru, rl) = two_bone(
            hip,
            Quat::IDENTITY,
            lower.translation,
            lower.rotation,
            ankle.translation,
            far,
        );
        let end = hip + ru * lower.translation + rl * ankle.translation;
        assert!((end - hip).normalize().dot(Vec3::NEG_Y) > 0.999);
    }

    #[test]
    fn past_limit_takes_the_short_way_round() {
        assert_eq!(past_limit(100.0, 33.0, 164.0), 0.0);
        assert_eq!(past_limit(20.0, 33.0, 164.0), 13.0);
        assert_eq!(past_limit(170.0, 33.0, 164.0), -6.0);
        // A hip folded past 0 reads near 360: back up to the flexion limit.
        assert!((past_limit(359.0, 33.0, 164.0) - 34.0).abs() < 1e-4);
    }

    /// Every leg joint of `locals` read as the telemetry reads it.
    fn leg_angles(locals: &HashMap<&'static str, Transform>) -> Vec<(String, f32)> {
        let root = root_space(locals);
        let skeleton = Skeleton(&root);
        JOINT_LEGS
            .iter()
            .flat_map(|(name, limb, side)| {
                let (joints, _) = skeleton.leg(*limb, *side);
                joints
                    .into_iter()
                    .map(move |(joint, v)| (format!("{name} {joint}"), v))
            })
            .collect()
    }

    #[test]
    fn rom_clamp_brings_a_folded_hip_back_into_range() {
        let reference = CatReference::get();
        let mut locals: HashMap<&'static str, Transform> =
            BONES.iter().map(|b| (b.name, b.rest_transform())).collect();
        // Swing the left thigh forward and up, past the hip's flexion limit.
        let femur = locals.get_mut("femur_l").unwrap();
        femur.rotation = Quat::from_rotation_x(2.0) * femur.rotation;
        let before = leg_angles(&locals);
        let hip = |angles: &[(String, f32)]| angles.iter().find(|(n, _)| n == "LH hip").unwrap().1;
        let hip_rom = &reference.joint_rom.hip;
        assert!(f64::from(hip(&before)) < hip_rom.flexion_deg || hip(&before) > 300.0);
        clamp_rom(&mut locals, &LEGS[0], f32::MIN, reference);
        let after = leg_angles(&locals);
        let limits = rom_limits(reference);
        for (name, v) in after.iter().filter(|(n, _)| n.starts_with("LH")) {
            let joint = name.split(' ').nth(1).unwrap();
            if let Some((_, rom)) = limits.iter().find(|(n, _)| *n == joint) {
                let v = f64::from(*v);
                assert!(
                    v >= rom.flexion_deg - 0.1 && v <= rom.extension_deg + 0.1,
                    "{name} {v}"
                );
            }
        }
        // The right leg, inside its range, is left alone.
        assert_eq!(locals["femur_r"], rest_local("femur_r"));
    }

    #[test]
    fn place_paw_inherits_leg_yaw_without_twisting_knuckle() {
        let rest_locals: HashMap<&'static str, Transform> =
            BONES.iter().map(|b| (b.name, b.rest_transform())).collect();
        let leg = &LEGS[3]; // front right
        let rest_root_map = root_space(&rest_locals);
        let rest_tip = rest_root_map["front_toe_tip_r"].translation;
        let rest_paw_at = rest_root_map[leg.paw].translation;

        // Lifted paw: yaw the chest 38 deg; the paw inherits the ankle's yaw instead of twisting
        // the knuckle about Y, while staying horizontally flat.
        let mut locals = rest_locals.clone();
        locals.get_mut("chest").unwrap().rotation = Quat::from_rotation_y(38.0_f32.to_radians());
        let paw_at = root_of(&locals, leg.paw).translation;
        place_paw(
            &mut locals,
            leg,
            Paw {
                at: paw_at,
                planted: false,
                ..default()
            },
        );
        let rel = locals[leg.paw].rotation;
        let (axis, angle) = rel.to_axis_angle();
        let y_twist_deg = (axis.y * angle).abs().to_degrees();
        assert!(
            y_twist_deg < 2.0,
            "lifted knuckle twisted {y_twist_deg:.1} deg around Y (total {:.1} deg, axis {axis:?})",
            angle.to_degrees()
        );
        let root = root_space(&locals);
        let tip_dy = (root["front_toe_tip_r"].translation.y - root["front_toes_r"].translation.y)
            - (rest_tip.y - rest_paw_at.y);
        assert!(tip_dy.abs() < 1e-4, "toes tilted vertically by {tip_dy}");

        // Planted paw: stays fixed on the floor when the chest turns above it so the toe tip does
        // not slide across the ground.
        let mut planted = rest_locals;
        planted.get_mut("chest").unwrap().rotation = Quat::from_rotation_y(38.0_f32.to_radians());
        place_paw(
            &mut planted,
            leg,
            Paw {
                at: rest_paw_at,
                planted: true,
                ..default()
            },
        );
        let planted_tip = root_space(&planted)["front_toe_tip_r"].translation;
        let slip = planted_tip.xz().distance(rest_tip.xz());
        assert!(slip < 1e-4, "planted toe tip slid {slip} m");
    }
}
