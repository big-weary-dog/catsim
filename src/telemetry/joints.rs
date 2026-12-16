//! Where each named joint of `cat-reference.json` sits on the catsim skeleton, and the angle math that
//! turns joint positions into the reference's measures.
//!
//! `JOINTS` is the one bone-name to joint-name table: a skeleton rename only edits its bone columns.
//! Angles follow `assets/reference/cat-reference.json`:
//!
//! - **Included joint angles**, degrees, 180 = straight. The bend is measured in 3D; it reads below 180
//!   when the joint bends to its usual (flexed) side, seen about the girdle's right axis, and above 180
//!   when it bends the other way (a dorsiflexed carpus).
//! - **Segment angles from vertical**, degrees: + when the distal end is in front of the proximal end,
//!   along the girdle's forward axis flattened onto the ground. The scapula tilt is this angle for the
//!   scapula (top to glenoid), so the reference's standing 20° reads +20.
//! - **Spine joints**: each joint's rotation from its rest rotation as yaw, pitch and roll (Euler YXZ),
//!   degrees. Pitch + tips the next segment up (extension), yaw + turns it left, roll + drops its left side.

use std::collections::BTreeMap;

use bevy::prelude::*;

/// Which side's bone a joint uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// One named joint: the bone it sits on, per side (the same bone for a joint on the midline), and where
/// on that bone, in the bone's own space (zero is the bone's joint).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointBone {
    pub joint: &'static str,
    pub left: &'static str,
    pub right: &'static str,
    pub offset: Vec3,
}

const fn sided(joint: &'static str, left: &'static str, right: &'static str) -> JointBone {
    JointBone {
        joint,
        left,
        right,
        offset: Vec3::ZERO,
    }
}

const fn mid(joint: &'static str, bone: &'static str) -> JointBone {
    sided(joint, bone, bone)
}

/// Reference joint name to catsim bone.
pub const JOINTS: &[JointBone] = &[
    // Fore limb: withers (scapula top), shoulder, elbow, carpus, MCP, toe tip; the chest carries it.
    mid("fore_girdle", "chest"),
    sided("scapula_top", "scapula_l", "scapula_r"),
    sided("shoulder", "humerus_l", "humerus_r"),
    sided("elbow", "radius_l", "radius_r"),
    sided("carpus", "front_paw_l", "front_paw_r"),
    sided("mcp", "front_toes_l", "front_toes_r"),
    sided("fore_toe_tip", "front_toe_tip_l", "front_toe_tip_r"),
    // Hind limb: hip, stifle, hock, MTP, toe tip; the pelvis carries it.
    mid("hind_girdle", "pelvis"),
    sided("hip", "femur_l", "femur_r"),
    sided("stifle", "tibia_l", "tibia_r"),
    sided("hock", "tarsus_l", "tarsus_r"),
    sided("mtp", "hind_paw_l", "hind_paw_r"),
    sided("hind_toe_tip", "hind_toes_l", "hind_toes_r"),
    // Where a paw meets the ground.
    sided("fore_contact", "front_toe_tip_l", "front_toe_tip_r"),
    sided("hind_contact", "hind_toes_l", "hind_toes_r"),
    // Midline, tail to nose.
    mid("tail_base", "tail_1"),
    mid("tail_tip", "tail_tip"),
    mid("pelvis", "pelvis"),
    mid("lumbar_1", "lumbar_1"),
    mid("lumbar_2", "lumbar_2"),
    mid("thoracolumbar", "thoracolumbar"),
    mid("thoracic_1", "thoracic_1"),
    mid("thoracic_2", "thoracic_2"),
    mid("thoracic_3", "thoracic_3"),
    mid("thoracic_4", "thoracic_4"),
    mid("chest", "chest"),
    mid("neck_base", "neck_1"),
    mid("neck_mid", "neck_2"),
    mid("head", "head"),
    mid("nose", "nose"),
];

/// The spine joints whose rotation is recorded, tail end first.
pub const SPINE: &[&str] = &[
    "lumbar_1",
    "lumbar_2",
    "thoracolumbar",
    "thoracic_1",
    "thoracic_2",
    "thoracic_3",
    "thoracic_4",
    "chest",
    "neck_base",
    "neck_mid",
    "head",
];

/// The trunk's joints: skin bound mostly to these bones is the trunk, for the lowest trunk point.
pub const TRUNK: &[&str] = &[
    "pelvis",
    "lumbar_1",
    "lumbar_2",
    "thoracolumbar",
    "thoracic_1",
    "thoracic_2",
    "thoracic_3",
    "thoracic_4",
    "chest",
];

/// Fore or hind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limb {
    Fore,
    Hind,
}

/// The four legs as the reference names them.
pub const LEGS: [(&str, Limb, Side); 4] = [
    ("LF", Limb::Fore, Side::Left),
    ("RF", Limb::Fore, Side::Right),
    ("LH", Limb::Hind, Side::Left),
    ("RH", Limb::Hind, Side::Right),
];

/// An included joint angle at `at`, between the segments from `from` and to `to`. `flex` is the sign of
/// the turn (about the girdle's right axis, `from` segment to `to` segment) that bends the joint to its
/// usual side.
#[derive(Debug, Clone, Copy)]
pub struct AngleDef {
    pub name: &'static str,
    pub from: &'static str,
    pub at: &'static str,
    pub to: &'static str,
    pub flex: f32,
}

const fn angle(
    name: &'static str,
    from: &'static str,
    at: &'static str,
    to: &'static str,
    flex: f32,
) -> AngleDef {
    AngleDef {
        name,
        from,
        at,
        to,
        flex,
    }
}

/// The pelvic line the hip angle is measured from: a point this far from the hip along the pelvis bone's
/// forward axis raised by `ILIUM_RISE_DEG`. Stands for the ilium, which the skeleton has no bone for.
pub const ILIUM: &str = "ilium";
/// The ilium's rise above the pelvis bone's forward axis, degrees: with the femur 13° forward of vertical
/// this gives the reference's standing hip of 100° (`rest_pose.joints_deg.hip`).
pub const ILIUM_RISE_DEG: f32 = 23.0;

pub const FORE_ANGLES: &[AngleDef] = &[
    angle("shoulder", "scapula_top", "shoulder", "elbow", -1.0),
    angle("elbow", "shoulder", "elbow", "carpus", 1.0),
    // Carpal flexion curls the paw back; a standing carpus is near straight, often past it.
    angle("carpus", "elbow", "carpus", "mcp", -1.0),
    angle("mcp", "carpus", "mcp", "fore_toe_tip", 1.0),
];

pub const HIND_ANGLES: &[AngleDef] = &[
    angle("hip", ILIUM, "hip", "stifle", 1.0),
    angle("stifle", "hip", "stifle", "hock", -1.0),
    angle("hock", "stifle", "hock", "mtp", 1.0),
    angle("mtp", "hock", "mtp", "hind_toe_tip", 1.0),
];

/// Segments whose angle from vertical is recorded: (name, proximal joint, distal joint).
pub const FORE_SEGMENTS: &[(&str, &str, &str)] = &[
    ("scapula", "scapula_top", "shoulder"),
    ("humerus", "shoulder", "elbow"),
    ("radius", "elbow", "carpus"),
    ("metacarpus", "carpus", "mcp"),
];

pub const HIND_SEGMENTS: &[(&str, &str, &str)] = &[
    ("femur", "hip", "stifle"),
    ("tibia", "stifle", "hock"),
    ("metatarsus", "hock", "mtp"),
];

/// A body segment for the centre of mass and the physical body: its mass and how it spreads along the
/// segment between two joints.
#[derive(Debug, Clone, Copy)]
pub struct MassSegment {
    pub from: &'static str,
    pub to: &'static str,
    /// Share of body mass, for each side when `sided`.
    pub fraction: f32,
    /// Where the centre of mass sits from `from` toward `to`, as a fraction of the segment's length.
    pub com: f32,
    /// Radius of gyration about the centre of mass, about a transverse (medio-lateral) axis, as a
    /// fraction of the segment's length.
    #[allow(dead_code, reason = "physcat-body reads it for inertia")]
    pub radius_of_gyration: f32,
    pub sided: bool,
}

const fn mass(
    from: &'static str,
    to: &'static str,
    fraction: f32,
    com: f32,
    radius_of_gyration: f32,
    sided: bool,
) -> MassSegment {
    MassSegment {
        from,
        to,
        fraction,
        com,
        radius_of_gyration,
        sided,
    }
}

/// Mass fractions per segment, summing to 1.
///
/// - **Mass**: Hoy & Zernicke 1985's cat segment fractions, as tabulated by Minetti & Ruggiero 2022
///   (Table 2, "Ref"): head 7.9 %, neck 4.9 %, each fore leg 6.8 % (arm with scapula 4.9, forearm 1.3,
///   carpals and digits 0.6), each hind leg 8.4 % (thigh 5.0, leg 2.4, tarsals and digits 1.0). The tail
///   is 2 % (`tail.mass_fraction`, E) and the trunk the rest, 54.8 % (Hoy & Zernicke 54.7 %), split
///   between its rear and front halves 44:56 (E; no source splits it).
/// - **Scapula and humerus**: Hoy & Zernicke's one arm-with-scapula fraction split 44:56 by the scapula
///   (63.1 g) and upper arm (81.0 g) that Rahmati et al. 2025 (Table 3) compute with Hoy & Zernicke's
///   regressions for 3.2 kg cats.
/// - **Centre of mass**: Rahmati et al. 2025 for the scapula, upper arm and forearm (forearm 0.454, as Hoy
///   & Zernicke); Hoy & Zernicke via Minetti & Ruggiero for the thigh and leg; mid-segment (E) elsewhere.
/// - **Radius of gyration**: √(I/m) from Rahmati et al. 2025's Hoy & Zernicke moments of inertia for the
///   scapula, upper arm and forearm. Hoy & Zernicke's hind values were not to hand, so the other segments
///   take Minetti & Ruggiero 2022's cat-mesh estimates for the same segments (D), the trunk halves their
///   whole-trunk 0.295 (E), and the tail a uniform rod, 1/√12 (E).
#[allow(clippy::approx_constant, reason = "0.318 is measured, not 1/π")]
pub const MASSES: &[MassSegment] = &[
    // head
    mass("head", "nose", 0.079, 0.5, 0.264, false),
    // neck
    mass("neck_base", "head", 0.049, 0.5, 0.323, false),
    // rear trunk
    mass("pelvis", "thoracolumbar", 0.240, 0.5, 0.295, false),
    // front trunk
    mass("thoracolumbar", "neck_base", 0.308, 0.5, 0.295, false),
    // tail
    mass("tail_base", "tail_tip", 0.02, 0.5, 0.289, false),
    // scapula
    mass("scapula_top", "shoulder", 0.0215, 0.477, 0.408, true),
    // upper arm
    mass("shoulder", "elbow", 0.0275, 0.488, 0.293, true),
    // forearm
    mass("elbow", "carpus", 0.013, 0.454, 0.308, true),
    // fore paw: carpals and digits
    mass("carpus", "fore_toe_tip", 0.006, 0.5, 0.318, true),
    // thigh
    mass("hip", "stifle", 0.050, 0.443, 0.516, true),
    // leg (shank)
    mass("stifle", "hock", 0.024, 0.423, 0.341, true),
    // hind foot: tarsals and digits
    mass("hock", "hind_toe_tip", 0.010, 0.5, 0.325, true),
];

/// The bone and offset of `joint` on `side`.
pub fn bone_of(joint: &str, side: Side) -> Option<(&'static str, Vec3)> {
    JOINTS.iter().find(|j| j.joint == joint).map(|j| {
        let bone = match side {
            Side::Left => j.left,
            Side::Right => j.right,
        };
        (bone, j.offset)
    })
}

/// Bone world transforms by bone name, read as joint positions.
pub struct Skeleton<'a>(pub &'a BTreeMap<String, Transform>);

impl Skeleton<'_> {
    /// Where `joint` on `side` is, in world space.
    pub fn point(&self, joint: &str, side: Side) -> Option<Vec3> {
        if joint == ILIUM {
            let hip = self.point("hip", side)?;
            let pelvis = self.bone("hind_girdle", side)?;
            let rise = ILIUM_RISE_DEG.to_radians();
            let line = Vec3::new(0.0, rise.sin(), -rise.cos()) * 0.05;
            return Some(hip + pelvis.rotation * line);
        }
        let (bone, offset) = bone_of(joint, side)?;
        self.0.get(bone).map(|t| t.transform_point(offset))
    }

    /// The world transform of the bone `joint` sits on.
    pub fn bone(&self, joint: &str, side: Side) -> Option<Transform> {
        let (bone, _) = bone_of(joint, side)?;
        self.0.get(bone).copied()
    }

    /// A leg's included joint angles (with its scapula tilt for a fore leg) and segment angles.
    pub fn leg(&self, limb: Limb, side: Side) -> (BTreeMap<String, f32>, BTreeMap<String, f32>) {
        let (girdle, angles, segments) = match limb {
            Limb::Fore => ("fore_girdle", FORE_ANGLES, FORE_SEGMENTS),
            Limb::Hind => ("hind_girdle", HIND_ANGLES, HIND_SEGMENTS),
        };
        let mut joints = BTreeMap::new();
        let mut segs = BTreeMap::new();
        let Some(girdle) = self.bone(girdle, side) else {
            return (joints, segs);
        };
        let right = girdle.rotation * Vec3::X;
        let forward = girdle.rotation * Vec3::NEG_Z;
        for def in angles {
            let points = (
                self.point(def.from, side),
                self.point(def.at, side),
                self.point(def.to, side),
            );
            if let (Some(a), Some(b), Some(c)) = points {
                joints.insert(def.name.into(), included_deg(a, b, c, right, def.flex));
            }
        }
        for (name, from, to) in segments {
            if let (Some(a), Some(b)) = (self.point(from, side), self.point(to, side)) {
                segs.insert((*name).into(), from_vertical_deg(a, b, forward));
            }
        }
        if let Some(tilt) = segs.get("scapula") {
            joints.insert("scapula_tilt".into(), *tilt);
        }
        (joints, segs)
    }

    /// Centre of mass from `MASSES`, or `None` if a segment's joints are missing.
    pub fn centre_of_mass(&self) -> Option<Vec3> {
        let mut sum = Vec3::ZERO;
        for m in MASSES {
            let sides: &[Side] = if m.sided {
                &[Side::Left, Side::Right]
            } else {
                &[Side::Left]
            };
            for side in sides {
                let (from, to) = (self.point(m.from, *side)?, self.point(m.to, *side)?);
                sum += from.lerp(to, m.com) * m.fraction;
            }
        }
        Some(sum)
    }
}

/// The included angle at `b` between segments `a`→`b` and `b`→`c`, degrees, 180 = straight. Below 180
/// when the turn from the first segment to the second, about `side_axis`, has the sign of `flex`.
pub fn included_deg(a: Vec3, b: Vec3, c: Vec3, side_axis: Vec3, flex: f32) -> f32 {
    let d1 = (b - a).normalize_or_zero();
    let d2 = (c - b).normalize_or_zero();
    let turn = d1.angle_between(d2).to_degrees();
    if d1.cross(d2).dot(side_axis) * flex >= 0.0 {
        180.0 - turn
    } else {
        180.0 + turn
    }
}

/// The angle of the segment `proximal`→`distal` from straight down, degrees: + when the distal end is in
/// front of the proximal end along `forward` (flattened onto the ground).
pub fn from_vertical_deg(proximal: Vec3, distal: Vec3, forward: Vec3) -> f32 {
    let forward = Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero();
    let v = distal - proximal;
    v.dot(forward).atan2(-v.y).to_degrees()
}

/// A joint's rotation away from `rest` as (pitch, yaw, roll), degrees (see the module docs).
pub fn pitch_yaw_roll_deg(local: Quat, rest: Quat) -> Vec3 {
    let (yaw, pitch, roll) = (rest.inverse() * local).to_euler(EulerRot::YXZ);
    Vec3::new(pitch, yaw, roll) * (180.0 / std::f32::consts::PI)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cat::skeleton::{BONES, rest_root_space};

    fn rest() -> BTreeMap<String, Transform> {
        rest_root_space()
            .into_iter()
            .map(|(name, t)| (name.to_string(), t))
            .collect()
    }

    #[test]
    fn every_joint_names_a_bone() {
        for j in JOINTS {
            for bone in [j.left, j.right] {
                assert!(
                    BONES.iter().any(|b| b.name == bone),
                    "{}: no bone {bone}",
                    j.joint
                );
            }
        }
        let named = |joint: &str| joint == ILIUM || JOINTS.iter().any(|j| j.joint == joint);
        for def in FORE_ANGLES.iter().chain(HIND_ANGLES) {
            assert!(
                named(def.from) && named(def.at) && named(def.to),
                "{}",
                def.name
            );
        }
        for joint in SPINE.iter().chain(TRUNK) {
            assert!(named(joint), "{joint}");
        }
    }

    #[test]
    fn rest_angles_read_the_reference_stance() {
        // `BONES` is built from the reference's mid-stance segment angles; read back, they give its
        // segment angles and the included angles between them.
        let bones = rest();
        let skeleton = Skeleton(&bones);
        let (fore, fore_segs) = skeleton.leg(Limb::Fore, Side::Left);
        let (hind, hind_segs) = skeleton.leg(Limb::Hind, Side::Left);
        let rest_pose = &crate::reference::CatReference::get().rest_pose;
        for (name, deg) in &rest_pose.segment_angles_from_vertical_deg.midstance {
            let read = fore_segs.get(name).or(hind_segs.get(name)).unwrap();
            assert!(
                (f64::from(*read) - deg).abs() < 0.01,
                "{name} {read} vs {deg}"
            );
        }
        let near = |read: f32, want: f32| (read - want).abs() < 0.05;
        // Elbow: humerus -45 to radius +8 turns 53; stifle: femur +13 to tibia -51 turns 64.
        assert!(near(fore["elbow"], 127.0), "{}", fore["elbow"]);
        assert!(near(hind["stifle"], 116.0), "{}", hind["stifle"]);
        assert!(near(hind["hock"], 116.0), "{}", hind["hock"]);
        let joints = &rest_pose.joints_deg;
        assert!(near(fore["mcp"], joints.mcp.value as f32));
        assert!(near(hind["mtp"], joints.mtp.value as f32));
        assert!(
            near(hind["hip"], joints.hip.value as f32),
            "{}",
            hind["hip"]
        );
        // The carpus bends 3° past straight, radius +8 to metacarpus +11.
        assert!(near(fore["carpus"], 183.0), "{}", fore["carpus"]);
        // The scapula leans with its top behind the glenoid, as the reference's 20°.
        let tilt = joints.scapula_spine_from_vertical.value as f32;
        assert!(near(fore["scapula_tilt"], tilt));
        // Both sides read the same at rest.
        let (right, _) = skeleton.leg(Limb::Fore, Side::Right);
        assert!((right["elbow"] - fore["elbow"]).abs() < 1e-3);
        // Every joint but the carpus bends to its usual side at rest.
        for (name, value) in fore.iter().chain(&hind) {
            if name != "carpus" && name != "scapula_tilt" {
                assert!(*value < 180.0, "{name} {value}");
            }
        }
    }

    #[test]
    fn included_angle_signs_and_extremes() {
        let side = Vec3::X;
        let (a, b) = (Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO);
        assert!((included_deg(a, b, Vec3::NEG_Y, side, 1.0) - 180.0).abs() < 1e-4);
        // A right angle bent forward (-Z) reads 90 on the flexed side and 270 on the other.
        let forward = Vec3::NEG_Z;
        assert!((included_deg(a, b, forward, side, 1.0) - 90.0).abs() < 1e-4);
        assert!((included_deg(a, b, forward, side, -1.0) - 270.0).abs() < 1e-4);
        assert!((from_vertical_deg(a, b, forward)).abs() < 1e-4);
        assert!((from_vertical_deg(Vec3::Y, Vec3::NEG_Z, forward) - 45.0).abs() < 1e-4);
    }

    #[test]
    fn spine_angles_name_their_axes() {
        let rest = Quat::from_rotation_x(0.2);
        let pyr = pitch_yaw_roll_deg(rest * Quat::from_rotation_x(10f32.to_radians()), rest);
        assert!(pyr.abs_diff_eq(Vec3::new(10.0, 0.0, 0.0), 1e-3));
        let pyr = pitch_yaw_roll_deg(Quat::from_rotation_y(5f32.to_radians()), Quat::IDENTITY);
        assert!(pyr.abs_diff_eq(Vec3::new(0.0, 5.0, 0.0), 1e-3));
        // Pitch up tips the forward axis up.
        assert!((Quat::from_rotation_x(0.1) * Vec3::NEG_Z).y > 0.0);
    }

    #[test]
    fn masses_sum_to_one_and_centre_sits_in_the_trunk() {
        let total: f32 = MASSES
            .iter()
            .map(|m| m.fraction * if m.sided { 2.0 } else { 1.0 })
            .sum();
        assert!((total - 1.0).abs() < 1e-4, "{total}");
        let bones = rest();
        let com = Skeleton(&bones).centre_of_mass().unwrap();
        assert!(com.x.abs() < 1e-4);
        let (hip, chest) = (bones["pelvis"].translation, bones["chest"].translation);
        assert!(com.z < hip.z && com.z > chest.z - 0.1, "{com}");
        assert!((0.1..0.25).contains(&com.y), "{com}");
        for m in MASSES {
            assert!((0.0..=1.0).contains(&m.com), "{} {}", m.from, m.com);
            // Between a thin rod's 0.29 and a segment's whole length.
            assert!((0.25..0.6).contains(&m.radius_of_gyration), "{}", m.from);
        }
    }
}
