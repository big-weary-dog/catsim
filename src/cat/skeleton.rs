//! The cat's skeleton: one child entity per bone under the `Cat` root, built from the `BONES` rest-pose
//! table. Animation looks bones up by name through `CatBones`.
//!
//! Space: the root's origin is the ground point under the cat, +Y up, the cat faces -Z, and its left side
//! is -X. Each bone entity sits at its proximal joint (the joint it rotates about), so a bone's
//! `Transform` is its joint, and its children's offsets run along the bone. Left bones end in `_l`,
//! right bones in `_r`.
//!
//! F3 toggles a gizmo view that draws a line from each bone to its children.

use std::collections::HashMap;

use bevy::prelude::*;

use super::CAT_SPAWN;
use crate::input::InputSource;
use crate::shots::{AddShotScene, Step};

/// Names one bone of the cat skeleton (a name from `BONES`).
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bone(pub &'static str);

/// On the `Cat` root: each bone's entity, by name.
#[allow(dead_code, reason = "read by the pose and mesh tasks")]
#[derive(Component, Debug, Clone, Default)]
pub struct CatBones(HashMap<&'static str, Entity>);

#[allow(dead_code, reason = "read by the pose and mesh tasks")]
impl CatBones {
    /// The bone named `name`, if the skeleton has one.
    pub fn get(&self, name: &str) -> Option<Entity> {
        self.0.get(name).copied()
    }

    /// Every bone, by name.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, Entity)> + '_ {
        self.0.iter().map(|(name, entity)| (*name, *entity))
    }
}

/// One bone's rest pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneDef {
    pub name: &'static str,
    /// `None` for the bone hung directly under the `Cat` root.
    pub parent: Option<&'static str>,
    /// Joint position in the parent bone's space, metres.
    pub offset: Vec3,
    /// Rest rotation in the parent bone's space: XYZ Euler angles, degrees.
    pub rotation_deg: Vec3,
}

impl BoneDef {
    pub fn rest_rotation(&self) -> Quat {
        let r = self.rotation_deg;
        Quat::from_euler(
            EulerRot::XYZ,
            r.x.to_radians(),
            r.y.to_radians(),
            r.z.to_radians(),
        )
    }

    pub fn rest_transform(&self) -> Transform {
        Transform::from_translation(self.offset).with_rotation(self.rest_rotation())
    }
}

const fn bone(name: &'static str, parent: &'static str, offset: Vec3) -> BoneDef {
    bone_rot(name, parent, offset, Vec3::ZERO)
}

const fn bone_rot(
    name: &'static str,
    parent: &'static str,
    offset: Vec3,
    rotation_deg: Vec3,
) -> BoneDef {
    BoneDef {
        name,
        parent: Some(parent),
        offset,
        rotation_deg,
    }
}

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Pitch of each tail segment after the first: the tail droops at the base and lifts towards the tip.
const TAIL_CURL_DEG: f32 = -6.0;
/// Length of one tail segment; eight segments make the 0.28 m tail of `docs/design/cat-motion.md`.
const TAIL_SEGMENT: f32 = 0.035;

/// The rest pose (standing), parents before children. Sized for the 0.45 m body, 0.25 m shoulder height
/// and 0.28 m tail of `docs/design/cat-motion.md`.
pub const BONES: &[BoneDef] = &[
    BoneDef {
        name: "pelvis",
        parent: None,
        offset: v(0.0, 0.22, 0.15),
        rotation_deg: Vec3::ZERO,
    },
    // Spine: lumbar arch from the pelvis forward to the chest.
    bone("spine_1", "pelvis", v(0.0, 0.015, -0.03)),
    bone("spine_2", "spine_1", v(0.0, 0.01, -0.05)),
    bone("spine_3", "spine_2", v(0.0, 0.005, -0.05)),
    bone("spine_4", "spine_3", v(0.0, 0.0, -0.05)),
    bone("spine_5", "spine_4", v(0.0, -0.005, -0.04)),
    bone("chest", "spine_5", v(0.0, -0.005, -0.04)),
    bone("neck_1", "chest", v(0.0, 0.02, -0.03)),
    bone("neck_2", "neck_1", v(0.0, 0.03, -0.025)),
    bone("head", "neck_2", v(0.0, 0.03, -0.02)),
    bone("jaw", "head", v(0.0, -0.015, -0.005)),
    bone("nose", "head", v(0.0, -0.02, -0.07)),
    bone_rot("ear_l", "head", v(-0.022, 0.03, 0.005), v(0.0, 0.0, 15.0)),
    bone_rot("ear_r", "head", v(0.022, 0.03, 0.005), v(0.0, 0.0, -15.0)),
    // Forelegs: scapula top (withers), shoulder, elbow, carpus, toes.
    bone("scapula_l", "chest", v(-0.03, 0.01, 0.01)),
    bone("humerus_l", "scapula_l", v(-0.01, -0.08, -0.03)),
    bone("radius_l", "humerus_l", v(0.0, -0.07, 0.04)),
    bone("front_paw_l", "radius_l", v(0.005, -0.07, -0.01)),
    bone("front_toes_l", "front_paw_l", v(0.0, -0.022, -0.025)),
    bone("scapula_r", "chest", v(0.03, 0.01, 0.01)),
    bone("humerus_r", "scapula_r", v(0.01, -0.08, -0.03)),
    bone("radius_r", "humerus_r", v(0.0, -0.07, 0.04)),
    bone("front_paw_r", "radius_r", v(-0.005, -0.07, -0.01)),
    bone("front_toes_r", "front_paw_r", v(0.0, -0.022, -0.025)),
    // Hind legs: hip, knee (forward), hock (backward), ball of the foot, toes.
    bone("femur_l", "pelvis", v(-0.04, -0.02, 0.01)),
    bone("tibia_l", "femur_l", v(-0.005, -0.07, -0.05)),
    bone("tarsus_l", "tibia_l", v(0.0, -0.06, 0.08)),
    bone("hind_paw_l", "tarsus_l", v(0.005, -0.058, -0.02)),
    bone("hind_toes_l", "hind_paw_l", v(0.0, -0.004, -0.025)),
    bone("femur_r", "pelvis", v(0.04, -0.02, 0.01)),
    bone("tibia_r", "femur_r", v(0.005, -0.07, -0.05)),
    bone("tarsus_r", "tibia_r", v(0.0, -0.06, 0.08)),
    bone("hind_paw_r", "tarsus_r", v(-0.005, -0.058, -0.02)),
    bone("hind_toes_r", "hind_paw_r", v(0.0, -0.004, -0.025)),
    // Tail: eight segments, each along its parent's +Z (backward), and the tip.
    bone_rot("tail_1", "pelvis", v(0.0, 0.01, 0.06), v(35.0, 0.0, 0.0)),
    bone_rot(
        "tail_2",
        "tail_1",
        v(0.0, 0.0, TAIL_SEGMENT),
        v(TAIL_CURL_DEG, 0.0, 0.0),
    ),
    bone_rot(
        "tail_3",
        "tail_2",
        v(0.0, 0.0, TAIL_SEGMENT),
        v(TAIL_CURL_DEG, 0.0, 0.0),
    ),
    bone_rot(
        "tail_4",
        "tail_3",
        v(0.0, 0.0, TAIL_SEGMENT),
        v(TAIL_CURL_DEG, 0.0, 0.0),
    ),
    bone_rot(
        "tail_5",
        "tail_4",
        v(0.0, 0.0, TAIL_SEGMENT),
        v(TAIL_CURL_DEG, 0.0, 0.0),
    ),
    bone_rot(
        "tail_6",
        "tail_5",
        v(0.0, 0.0, TAIL_SEGMENT),
        v(TAIL_CURL_DEG, 0.0, 0.0),
    ),
    bone_rot(
        "tail_7",
        "tail_6",
        v(0.0, 0.0, TAIL_SEGMENT),
        v(TAIL_CURL_DEG, 0.0, 0.0),
    ),
    bone_rot(
        "tail_8",
        "tail_7",
        v(0.0, 0.0, TAIL_SEGMENT),
        v(TAIL_CURL_DEG, 0.0, 0.0),
    ),
    bone("tail_tip", "tail_8", v(0.0, 0.0, TAIL_SEGMENT)),
];

/// The rest definition of the bone named `name`.
#[allow(dead_code, reason = "read by the pose tasks")]
pub fn bone_def(name: &str) -> Option<&'static BoneDef> {
    BONES.iter().find(|b| b.name == name)
}

/// Each bone's rest transform in the `Cat` root's space.
#[allow(dead_code, reason = "read by the pose tasks and tests")]
pub fn rest_root_space() -> HashMap<&'static str, Transform> {
    let mut out: HashMap<&'static str, Transform> = HashMap::new();
    for def in BONES {
        let parent = def.parent.map_or(Transform::IDENTITY, |p| out[p]);
        out.insert(def.name, parent.mul_transform(def.rest_transform()));
    }
    out
}

/// Spawns the skeleton under the `Cat` root `cat` and puts `CatBones` on it.
pub fn spawn_skeleton(commands: &mut Commands, cat: Entity) {
    let mut bones = HashMap::new();
    for def in BONES {
        let parent = def.parent.map_or(cat, |p| bones[p]);
        let entity = commands
            .spawn((
                Name::new(def.name),
                Bone(def.name),
                def.rest_transform(),
                Visibility::default(),
                ChildOf(parent),
            ))
            .id();
        bones.insert(def.name, entity);
    }
    commands.entity(cat).insert(CatBones(bones));
}

/// Gizmo group for the skeleton view; `enabled` is what F3 toggles.
#[derive(Default, Reflect, GizmoConfigGroup)]
pub struct SkeletonGizmos;

const TOGGLE_KEY: KeyCode = KeyCode::F3;
const LEFT_COLOR: Color = Color::srgb(0.9, 0.2, 0.2);
const RIGHT_COLOR: Color = Color::srgb(0.2, 0.4, 0.95);
const MID_COLOR: Color = Color::srgb(0.1, 0.1, 0.1);
const JOINT_RADIUS: f32 = 0.006;

pub(super) struct SkeletonPlugin;

impl Plugin for SkeletonPlugin {
    fn build(&self, app: &mut App) {
        app.init_gizmo_group::<SkeletonGizmos>()
            .add_systems(Startup, configure_gizmos)
            .add_systems(Update, (toggle_gizmos, draw_skeleton).chain())
            .add_shot_scene(
                "skeleton",
                vec![
                    Step::camera(
                        CAT_SPAWN + Vec3::new(-0.85, 0.2, 0.0),
                        CAT_SPAWN + Vec3::new(0.0, 0.15, 0.03),
                    ),
                    Step::wait(0.2),
                    Step::capture("skeleton"),
                ],
            );
    }
}

/// Draw on top of the world, thick enough to read in screenshots. On by default until the cat has a mesh.
fn configure_gizmos(mut store: ResMut<GizmoConfigStore>) {
    let (config, _) = store.config_mut::<SkeletonGizmos>();
    config.enabled = true;
    config.depth_bias = -1.0;
    config.line.width = 3.0;
}

fn toggle_gizmos(
    keys: Res<ButtonInput<KeyCode>>,
    source: Res<InputSource>,
    mut store: ResMut<GizmoConfigStore>,
) {
    if *source == InputSource::Devices && keys.just_pressed(TOGGLE_KEY) {
        let (config, _) = store.config_mut::<SkeletonGizmos>();
        config.enabled = !config.enabled;
    }
}

fn side_color(name: &str) -> Color {
    if name.ends_with("_l") {
        LEFT_COLOR
    } else if name.ends_with("_r") {
        RIGHT_COLOR
    } else {
        MID_COLOR
    }
}

fn draw_skeleton(
    mut gizmos: Gizmos<SkeletonGizmos>,
    bones: Query<(&Bone, &GlobalTransform, &ChildOf)>,
    joints: Query<&GlobalTransform, With<Bone>>,
) {
    for (bone, transform, child_of) in &bones {
        let color = side_color(bone.0);
        let at = transform.translation();
        if let Ok(parent) = joints.get(child_of.parent()) {
            gizmos.line(parent.translation(), at, color);
        }
        gizmos.sphere(Isometry3d::from_translation(at), JOINT_RADIUS, color);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn mirror_name(name: &str) -> Option<String> {
        if let Some(base) = name.strip_suffix("_l") {
            Some(format!("{base}_r"))
        } else {
            name.strip_suffix("_r").map(|base| format!("{base}_l"))
        }
    }

    fn pos(name: &str) -> Vec3 {
        rest_root_space()[name].translation
    }

    #[test]
    fn names_are_unique_and_one_root() {
        let names: HashSet<_> = BONES.iter().map(|b| b.name).collect();
        assert_eq!(names.len(), BONES.len());
        assert_eq!(BONES.iter().filter(|b| b.parent.is_none()).count(), 1);
        assert_eq!(BONES[0].name, "pelvis");
    }

    #[test]
    fn every_parent_exists_and_comes_first() {
        // Parents listed before children also rules out cycles.
        for (i, def) in BONES.iter().enumerate() {
            if let Some(parent) = def.parent {
                let at = BONES.iter().position(|b| b.name == parent);
                assert!(
                    at.is_some_and(|at| at < i),
                    "{}: parent {parent} missing or listed later",
                    def.name
                );
            }
        }
    }

    #[test]
    fn no_cycles() {
        for def in BONES {
            let mut seen = HashSet::new();
            let mut at = Some(def.name);
            while let Some(name) = at {
                assert!(seen.insert(name), "cycle through {name}");
                at = bone_def(name).unwrap().parent;
            }
        }
    }

    #[test]
    fn has_the_required_bones() {
        let mut want = vec![
            "pelvis", "spine_1", "spine_2", "spine_3", "spine_4", "spine_5", "chest", "neck_1",
            "neck_2", "head", "jaw", "ear_l", "ear_r",
        ];
        let limbs = [
            "scapula",
            "humerus",
            "radius",
            "front_paw",
            "front_toes",
            "femur",
            "tibia",
            "tarsus",
            "hind_paw",
            "hind_toes",
        ];
        let sided: Vec<String> = limbs
            .iter()
            .flat_map(|l| [format!("{l}_l"), format!("{l}_r")])
            .collect();
        want.extend(sided.iter().map(String::as_str));
        for name in want {
            assert!(bone_def(name).is_some(), "missing {name}");
        }
        let tail = BONES
            .iter()
            .filter(|b| b.name.starts_with("tail_") && b.name != "tail_tip")
            .count();
        assert!((7..=10).contains(&tail), "{tail} tail segments");
    }

    #[test]
    fn left_and_right_mirror() {
        let flip = Vec3::new(-1.0, 1.0, 1.0);
        for def in BONES {
            let Some(other) = mirror_name(def.name) else {
                assert_eq!(def.offset.x, 0.0, "{} is central but off-centre", def.name);
                continue;
            };
            let twin = bone_def(&other).unwrap_or_else(|| panic!("{} has no {other}", def.name));
            let parent = def.parent.map(|p| mirror_name(p).unwrap_or(p.to_string()));
            assert_eq!(parent.as_deref(), twin.parent, "{} parents", def.name);
            assert!(
                (def.offset * flip).abs_diff_eq(twin.offset, 1e-6),
                "{} offsets",
                def.name
            );
            // Mirroring across the YZ plane maps a quaternion (x, y, z, w) to (x, -y, -z, w).
            let q = def.rest_rotation();
            let mirrored = Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
            assert!(
                mirrored.abs_diff_eq(twin.rest_rotation(), 1e-5),
                "{} rotations",
                def.name
            );
        }
    }

    #[test]
    fn cat_proportions() {
        let body = pos("nose").z - pos("tail_1").z;
        assert!((0.40..=0.52).contains(&-body), "body length {}", -body);
        let shoulder = pos("scapula_l").y;
        assert!(
            (0.22..=0.28).contains(&shoulder),
            "shoulder height {shoulder}"
        );
        let hip = pos("pelvis").y;
        assert!((0.20..=0.28).contains(&hip), "hip height {hip}");
        let tail: f32 = BONES
            .iter()
            .filter(|b| b.name.starts_with("tail_") && b.name != "tail_1")
            .map(|b| b.offset.length())
            .sum();
        assert!((0.24..=0.32).contains(&tail), "tail length {tail}");
        for toes in ["front_toes_l", "hind_toes_l"] {
            let y = pos(toes).y;
            assert!((0.0..=0.015).contains(&y), "{toes} height {y}");
        }
    }

    #[test]
    fn legs_bend_like_a_cat() {
        // Forward is -Z: the knee points forward of the hip and the hock back behind both knee and paw.
        let (knee, hock, paw) = (pos("tibia_l"), pos("tarsus_l"), pos("hind_paw_l"));
        assert!(knee.z < pos("femur_l").z);
        assert!(hock.z > knee.z && hock.z > paw.z);
        // The elbow points backward of the shoulder.
        assert!(pos("radius_l").z > pos("humerus_l").z);
    }

    #[test]
    fn spawns_every_bone_under_the_root() {
        let mut world = World::new();
        let cat = world.spawn(Transform::default()).id();
        spawn_skeleton(&mut world.commands(), cat);
        world.flush();
        let bones = world.get::<CatBones>(cat).unwrap();
        assert_eq!(bones.iter().count(), BONES.len());
        let pelvis = bones.get("pelvis").unwrap();
        assert_eq!(world.get::<ChildOf>(pelvis).unwrap().parent(), cat);
        let head = bones.get("head").unwrap();
        assert_eq!(world.get::<Bone>(head), Some(&Bone("head")));
        let neck = world.get::<ChildOf>(head).unwrap().parent();
        assert_eq!(Some(neck), bones.get("neck_2"));
    }
}
