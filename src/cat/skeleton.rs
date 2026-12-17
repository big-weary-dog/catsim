//! The cat's skeleton: one child entity per bone under the `Cat` root, built from the `BONES` rest-pose
//! table. Animation looks bones up by name through `CatBones`.
//!
//! `BONES` is built from `assets/reference/cat-reference.json`: the rig lengths, the mid-stance segment
//! angles of the legs, the stance curvature of the spine, the 0.32 m from shoulder to hip joint and the
//! nose-down head. The spine has eight bones from the pelvis to the shoulders, four of them the thoracic
//! torsion joints (`TORSION`), and a two-bone neck. Each shoulder blade turns about its top and slides
//! along the ribs (`scapula_slid`). Size is one scale away: every length comes from the reference.
//!
//! Space: the root's origin is the ground point under the cat, +Y up, the cat faces -Z, and its left side
//! is -X. Each bone entity sits at its proximal joint (the joint it rotates about), so a bone's
//! `Transform` is its joint, and its children's offsets run along the bone. Left bones end in `_l`,
//! right bones in `_r`.
//!
//! F3 toggles a gizmo view that draws a line from each bone to its children.

use std::collections::HashMap;
use std::sync::LazyLock;

use bevy::prelude::*;

use super::CAT_SPAWN;
use crate::capture::{self, AddCaptureScene, CaptureScene};
use crate::input::InputSource;
use crate::reference::CatReference;

/// Names one bone of the cat skeleton (a name from `BONES`).
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bone(pub &'static str);

/// On the `Cat` root: each bone's entity, by name.
#[derive(Component, Debug, Clone, Default)]
pub struct CatBones(HashMap<&'static str, Entity>);

impl CatBones {
    /// The bone named `name`, if the skeleton has one.
    pub fn get(&self, name: &str) -> Option<Entity> {
        self.0.get(name).copied()
    }

    /// Every bone, by name.
    #[allow(dead_code, reason = "read by the mesh task")]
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

/// One sagittal segment from its proximal joint: `length` m at `deg` from straight down, + with the
/// distal end forward (-Z), as `rest_pose.segment_angles_from_vertical_deg` reads.
fn hang(length: f32, deg: f32) -> Vec3 {
    let a = deg.to_radians();
    Vec3::new(0.0, -length * a.cos(), -length * a.sin())
}

/// One spine segment: `length` m forward, pitched `deg` up from level.
fn ahead(length: f32, deg: f32) -> Vec3 {
    let a = deg.to_radians();
    Vec3::new(0.0, length * a.sin(), -length * a.cos())
}

/// The left limbs' joints sit this far out from the midline, m: the shoulder and hip joints, and the
/// top of the shoulder blade, which lies against the ribs a little closer in.
const LIMB_X: f32 = 0.04;
const SCAPULA_TOP_X: f32 = 0.03;
/// Height of the toe tips over the ground: the pads under them, m.
const PAD_M: f32 = 0.002;
/// Pitch of the anterior thoracic segment (`chest` → `neck_1`, T3–T1) down into the thoracic
/// inlet, deg. In a standing cat the anterior thoracic column dips ventrally between the shoulder
/// blades so that C7/T1 (`neck_1`) sits deeper below the scapula top than the mid-thorax
/// (mounted skeleton `skeleton-side.jpg`; Macpherson & Ye 1998, Fig. 1; dossier § 1.2).
const THORACIC_INLET_PITCH_DEG: f32 = -28.0;
/// Pitch of the lower cervical segment (`neck_1` → `neck_2`, C7–C5) up from level, deg.
/// Macpherson & Ye (1998) report peak dorsiflexion at C6–T7 as the cervical column rises out of
/// the thoracic inlet (dossier § 1.2, § 2.3).
const LOWER_NECK_PITCH_DEG: f32 = 30.0;
/// Pitch of the upper cervical segment (`neck_2` → `head`, C4–C1) up from level, deg.
/// Macpherson & Ye (1998) report peak ventroflexion at C2–C5, curving the upper neck forward so
/// the crown sits near withers level and the chest-to-nose line reads ~23° (range 19–23° across
/// the 20 Wikimedia Commons reference photos; Day & Jayne 2007; dossier § 1.2, § 1.5, § 2.3).
const UPPER_NECK_PITCH_DEG: f32 = 15.5;
/// Nose-down head carriage in standing/walking posture, deg (negative = nose down). Sits within
/// the 10–30° nose-down range in `gaits.walk.head.carriage_nose_down_deg` (Graf et al. 1995;
/// dossier § 1, § 4) so the eye-to-nose axis levels out toward the 23° chest-to-nose line seen
/// in the real-cat side photos.
const HEAD_PITCH_DEG: f32 = -28.0;
/// Pitch of each tail segment after the first: the tail droops at the base and lifts towards the tip.
const TAIL_CURL_DEG: f32 = -6.0;
/// The tail's bones, root to tip; each segment is an equal share of the reference tail.
const TAIL: [&str; 9] = [
    "tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_7", "tail_8", "tail_tip",
];

/// The trunk's spine bones, pelvis to shoulders: the joints the body flexes and bends through.
pub const SPINE: [&str; 8] = [
    "lumbar_1",
    "lumbar_2",
    "thoracolumbar",
    "thoracic_1",
    "thoracic_2",
    "thoracic_3",
    "thoracic_4",
    "chest",
];
/// The neck's bones, shoulders to head.
pub const NECK: [&str; 2] = ["neck_1", "neck_2"];
/// The thoracic torsion joints, T11 to T4: where a cat twists its trunk (nearly 180° in all) rather than
/// bending it sideways (dossier § 2.3). Each twists about its own forward axis (-Z).
pub const TORSION: [&str; 4] = ["thoracic_1", "thoracic_2", "thoracic_3", "thoracic_4"];

/// Each `SPINE` bone's span in vertebrae (lumbar for the first two, thoracic after) and its turn from
/// the bone behind it, as a multiple of a stance curvature per joint: lumbar dorsiflexion (`L4_L7`),
/// thoracolumbar ventroflexion (`T10_T13`), then the dorsiflexion that rises to the neck (`T9_C6`).
/// The lumbar spine starts level. The joints of `thoracic_1` to `thoracic_4` fall at T11, T9, T7, T5.
const SPINE_SHAPE: [(f32, Option<(&str, f32)>); 8] = [
    (3.5, None),
    (3.5, Some(("L4_L7", 1.0))),
    (3.0, Some(("T10_T13", 1.0))),
    (2.0, Some(("T10_T13", 2.0))),
    (2.0, Some(("T9_C6", 1.0))),
    (2.0, Some(("T9_C6", 2.0))),
    (2.0, Some(("T9_C6", 2.0))),
    (2.0, None),
];

/// Where the reference's numbers put each joint at rest, in root space before the body is centred
/// along Z. The limbs are the left ones.
struct Layout {
    /// Hip, stifle, hock, MTP and toe tip.
    hind: [Vec3; 5],
    /// Scapula top, shoulder, elbow, carpus, MCP and toe tip.
    fore: [Vec3; 6],
    /// Each `SPINE` bone's joint, then the cervicothoracic joint at the end of the chest.
    spine: [Vec3; 9],
    /// The tail's root.
    tail: Vec3,
    /// The mid-cervical joint (`neck_2`, C4/C5) and the atlanto-occipital joint (`head`), plus the
    /// head's pitch, deg (negative is nose down).
    neck_mid: Vec3,
    head: Vec3,
    head_pitch_deg: f32,
    skull: f32,
    tail_segment: f32,
}

impl Layout {
    fn from_reference(r: &CatReference) -> Self {
        let len = |name: &str| {
            r.bone(name)
                .length_m
                .unwrap_or_else(|| panic!("reference bone `{name}` has no length"))
                as f32
        };
        let mid = &r.rest_pose.segment_angles_from_vertical_deg.midstance;
        let seg = |name: &str| mid[name] as f32;
        let joints = &r.rest_pose.joints_deg;
        // The digits lie on from the metapodials by their joints' included angles.
        let fore_digits = seg("metacarpus") + 180.0 - joints.mcp.value as f32;
        let hind_digits = seg("metatarsus") + 180.0 - joints.mtp.value as f32;
        let scapula = joints.scapula_spine_from_vertical.value as f32;

        let hind_segs = [
            hang(len("femur"), seg("femur")),
            hang(len("tibia_fibula"), seg("tibia")),
            hang(len("tarsus_metatarsus"), seg("metatarsus")),
            hang(len("hind_digits"), hind_digits),
        ];
        let fore_segs = [
            hang(len("scapula"), scapula),
            hang(len("humerus"), seg("humerus")),
            hang(len("radius_ulna"), seg("radius")),
            hang(len("carpus_metacarpus"), seg("metacarpus")),
            hang(len("fore_digits"), fore_digits),
        ];
        // Each limb stands on its toe tips.
        let drop = |segs: &[Vec3]| -segs.iter().map(|s| s.y).sum::<f32>();
        let hip = Vec3::new(-LIMB_X, PAD_M + drop(&hind_segs), 0.0);
        let mut hind = [hip; 5];
        for (i, s) in hind_segs.iter().enumerate() {
            hind[i + 1] = hind[i] + *s;
        }
        // The shoulder joint lies `shoulder_to_hip_joint_m` ahead of the hip.
        let shoulder_y = PAD_M + drop(&fore_segs[1..]);
        let apart = r.value("body.shoulder_to_hip_joint_m") as f32;
        let level = (apart * apart - (hip.y - shoulder_y).powi(2)).sqrt();
        let shoulder = Vec3::new(-LIMB_X, shoulder_y, hip.z - level);
        let mut fore = [shoulder; 6];
        fore[0] = (shoulder - fore_segs[0]).with_x(-SCAPULA_TOP_X);
        for (i, s) in fore_segs.iter().enumerate().skip(1) {
            fore[i + 1] = fore[i] + *s;
        }

        // The spine from the lumbosacral joint, which sits one sacrum length ahead of the hip.
        let per_vertebra = |region: &str| {
            r.value(&format!("vertebrae.region_length_m.{region}")) as f32
                / r.value(&format!("vertebrae.formula.{region}")) as f32
        };
        let (lumbar, thoracic) = (per_vertebra("lumbar"), per_vertebra("thoracic"));
        let sacrum = r.value("vertebrae.region_length_m.sacrum") as f32;
        let mut spine = [Vec3::new(0.0, 0.0, hip.z - sacrum); 9];
        let mut pitch = 0.0;
        for (i, (vertebrae, turn)) in SPINE_SHAPE.iter().enumerate() {
            if i == SPINE_SHAPE.len() - 1 {
                pitch = THORACIC_INLET_PITCH_DEG;
            } else if let Some((joint, times)) = turn {
                let path = format!("vertebrae.stance_curvature_deg_per_joint.{joint}");
                pitch += r.value(&path) as f32 * times;
            }
            let each = if i < 2 { lumbar } else { thoracic };
            spine[i + 1] = spine[i] + ahead(each * vertebrae, pitch);
        }
        // Raised so the blade's top stands its share of its length above the spine under it.
        let top = fore[0];
        let under = spine
            .windows(2)
            .find(|w| w[1].z <= top.z)
            .map_or(spine[8].y, |w| {
                w[0].y.lerp(w[1].y, (top.z - w[0].z) / (w[1].z - w[0].z))
            });
        let above = r.value("ratios.scapula_above_spinous_tips_fraction") as f32 * len("scapula");
        let raise = top.y - above - under;
        for joint in &mut spine {
            joint.y += raise;
        }
        // The tail's root at the back of the sacrum, over the ischium.
        let tail = Vec3::new(0.0, spine[0].y, hip.z + sacrum);
        let cervical = r.value("vertebrae.region_length_m.cervical") as f32;
        let neck_mid = spine[8] + ahead(cervical * 0.5, LOWER_NECK_PITCH_DEG);
        let head = neck_mid + ahead(cervical * 0.5, UPPER_NECK_PITCH_DEG);
        let (low, high) = r.range("gaits.walk.head.carriage_nose_down_deg");
        let head_pitch_deg = HEAD_PITCH_DEG.clamp(-(high as f32), -(low as f32));
        Self {
            hind,
            fore,
            spine,
            tail,
            neck_mid,
            head,
            head_pitch_deg,
            skull: len("skull"),
            tail_segment: len("tail") / (TAIL.len() - 1) as f32,
        }
    }

    /// The bones, parents before children. Rest rotations are zero except on the head, ears and tail,
    /// so a bone's offset is the step from its parent's joint in root space. The pelvis's joint lies
    /// between the hips, moved along Z so the body (tail root to nose) centres on the origin.
    fn bones(&self) -> Vec<BoneDef> {
        let mut out = Vec::new();
        let mut put = |name, parent, offset, rotation_deg| {
            out.push(BoneDef {
                name,
                parent,
                offset,
                rotation_deg,
            });
        };
        let hip = self.hind[0];
        let pelvis = Vec3::new(0.0, hip.y, hip.z);
        let nose = self.head + ahead(self.skull, self.head_pitch_deg);
        let centre = (self.tail.z + nose.z) / 2.0;
        put("pelvis", None, pelvis.with_z(pelvis.z - centre), Vec3::ZERO);
        let mut parent = ("pelvis", pelvis);
        for (name, at) in SPINE.iter().zip(self.spine) {
            put(*name, Some(parent.0), at - parent.1, Vec3::ZERO);
            parent = (name, at);
        }
        put(
            "neck_1",
            Some("chest"),
            self.spine[8] - parent.1,
            Vec3::ZERO,
        );
        put(
            "neck_2",
            Some("neck_1"),
            self.neck_mid - self.spine[8],
            Vec3::ZERO,
        );
        // The head's frame runs along the skull: -Z from the atlanto-occipital joint to the nose.
        put(
            "head",
            Some("neck_2"),
            self.head - self.neck_mid,
            Vec3::new(self.head_pitch_deg, 0.0, 0.0),
        );
        put(
            "jaw",
            Some("head"),
            Vec3::new(0.0, -0.013, -0.009),
            Vec3::ZERO,
        );
        put(
            "nose",
            Some("head"),
            Vec3::new(0.0, 0.0, -self.skull),
            Vec3::ZERO,
        );
        // The ears stand up at the sides of the crown, over the back of the cranium, splayed out and tipped
        // back against the head's pitch.
        for (name, x, splay) in [("ear_l", -0.026, 15.0), ("ear_r", 0.026, -15.0)] {
            put(
                name,
                Some("head"),
                Vec3::new(x, 0.0275, -0.006),
                Vec3::new(16.0, 0.0, splay),
            );
        }
        let chest = self.spine[7];
        for (fore, hind, flip) in [(FORE_L, HIND_L, 1.0), (FORE_R, HIND_R, -1.0)] {
            let flip = Vec3::new(flip, 1.0, 1.0);
            let mut parent = ("chest", chest);
            for (name, at) in fore.iter().zip(self.fore) {
                put(*name, Some(parent.0), (at - parent.1) * flip, Vec3::ZERO);
                parent = (name, at);
            }
            let mut parent = ("pelvis", pelvis);
            for (name, at) in hind.iter().zip(self.hind) {
                put(*name, Some(parent.0), (at - parent.1) * flip, Vec3::ZERO);
                parent = (name, at);
            }
        }
        // Tail: each segment along its parent's +Z (backward), the base drooping 35°.
        put(
            TAIL[0],
            Some("pelvis"),
            self.tail - pelvis,
            Vec3::new(35.0, 0.0, 0.0),
        );
        for pair in TAIL.windows(2) {
            let curl = if pair[1] == "tail_tip" {
                0.0
            } else {
                TAIL_CURL_DEG
            };
            put(
                pair[1],
                Some(pair[0]),
                Vec3::new(0.0, 0.0, self.tail_segment),
                Vec3::new(curl, 0.0, 0.0),
            );
        }
        out
    }
}

/// The fore legs' bones, top down: shoulder blade (its joint is the top, the withers), humerus
/// (shoulder), radius (elbow), front paw (carpus), front toes (MCP) and the toe tip.
const FORE_L: [&str; 6] = [
    "scapula_l",
    "humerus_l",
    "radius_l",
    "front_paw_l",
    "front_toes_l",
    "front_toe_tip_l",
];
const FORE_R: [&str; 6] = [
    "scapula_r",
    "humerus_r",
    "radius_r",
    "front_paw_r",
    "front_toes_r",
    "front_toe_tip_r",
];
/// The hind legs' bones: femur (hip), tibia (stifle), tarsus (hock), hind paw (MTP) and the toe tip.
const HIND_L: [&str; 5] = [
    "femur_l",
    "tibia_l",
    "tarsus_l",
    "hind_paw_l",
    "hind_toes_l",
];
const HIND_R: [&str; 5] = [
    "femur_r",
    "tibia_r",
    "tarsus_r",
    "hind_paw_r",
    "hind_toes_r",
];

/// The rest pose (standing, at walking mid-stance), parents before children, built from the
/// reference's bone lengths, mid-stance segment angles and stance spine curvature (`crate::reference`;
/// dossier §§ 1 and 9.1).
pub static BONES: LazyLock<Vec<BoneDef>> =
    LazyLock::new(|| Layout::from_reference(CatReference::get()).bones());

/// How far a shoulder blade slides along the ribs from its rest place, either way, m: the reference's
/// largest rise and fall in a stride (`joint_rom.scapula.vertical_travel_m`).
pub fn scapula_slide_limit() -> f32 {
    CatReference::get()
        .range("joint_rom.scapula.vertical_travel_m")
        .1 as f32
}

/// The way a shoulder blade slides on the ribs, in its parent's (the chest's) space: up along the
/// blade, glenoid to top. Its turn about its top is separate.
pub fn scapula_slide_axis(scapula: &str) -> Vec3 {
    let humerus = BONES
        .iter()
        .find(|b| b.parent == Some(scapula))
        .unwrap_or_else(|| panic!("no bone hangs from {scapula}"));
    -humerus.offset.normalize()
}

/// The shoulder blade `scapula`'s local translation, slid `metres` up along the ribs from rest.
pub fn scapula_slid(scapula: &str, metres: f32) -> Vec3 {
    let rest = bone_def(scapula).unwrap_or_else(|| panic!("no bone {scapula}"));
    rest.offset + scapula_slide_axis(scapula) * metres
}

/// The rest definition of the bone named `name`.
pub fn bone_def(name: &str) -> Option<&'static BoneDef> {
    BONES.iter().find(|b| b.name == name)
}

/// Each bone's rest transform in the `Cat` root's space.
pub fn rest_root_space() -> HashMap<&'static str, Transform> {
    let mut out: HashMap<&'static str, Transform> = HashMap::new();
    for def in BONES.iter() {
        let parent = def.parent.map_or(Transform::IDENTITY, |p| out[p]);
        out.insert(def.name, parent.mul_transform(def.rest_transform()));
    }
    out
}

/// Spawns the skeleton under the `Cat` root `cat`, puts `CatBones` on it and returns them.
pub fn spawn_skeleton(commands: &mut Commands, cat: Entity) -> CatBones {
    let mut bones = HashMap::new();
    for def in BONES.iter() {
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
    let bones = CatBones(bones);
    commands.entity(cat).insert(bones.clone());
    bones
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
            .add_capture_scene(CaptureScene::new("skeleton", vec![0.2]).with_camera(
                CAT_SPAWN + Vec3::new(-0.85, 0.2, 0.0),
                CAT_SPAWN + Vec3::new(0.0, 0.15, 0.03),
            ));
    }
}

/// Draw on top of the world, thick enough to read in screenshots. Off by default (the mesh shows the cat),
/// on in the `skeleton` scene.
fn configure_gizmos(mut store: ResMut<GizmoConfigStore>) {
    let (config, _) = store.config_mut::<SkeletonGizmos>();
    config.enabled = capture::running("skeleton");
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
        for def in BONES.iter() {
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
        let mut want = vec!["pelvis", "head", "jaw", "nose", "ear_l", "ear_r"];
        want.extend(SPINE.iter().chain(&NECK).chain(&FORE_L).chain(&FORE_R));
        want.extend(HIND_L.iter().chain(&HIND_R).chain(&TAIL));
        for name in &want {
            assert!(bone_def(name).is_some(), "missing {name}");
        }
        assert_eq!(want.len(), BONES.len(), "a bone outside the lists");
        assert!(TORSION.iter().all(|t| SPINE.contains(t)));
    }

    #[test]
    fn left_and_right_mirror() {
        let flip = Vec3::new(-1.0, 1.0, 1.0);
        for def in BONES.iter() {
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

    /// Asserts `value` is inside the reference check `id`'s band.
    fn in_band(id: &str, value: f32) {
        let c = CatReference::get().check(id);
        let v = f64::from(value);
        assert!(
            c.min <= v && v <= c.max,
            "{id} {v} outside {} .. {}",
            c.min,
            c.max
        );
    }

    /// The included angle at `b`, deg.
    fn included(a: &str, b: &str, c: &str) -> f32 {
        let (a, b, c) = (pos(a), pos(b), pos(c));
        180.0 - (b - a).angle_between(c - b).to_degrees()
    }

    /// The angle of the segment from joint `a` to joint `b` from straight down, + distal end forward.
    fn from_vertical(a: &str, b: &str) -> f32 {
        let d = pos(b) - pos(a);
        (-d.z).atan2(-d.y).to_degrees()
    }

    #[test]
    fn cat_proportions() {
        let len = |a: &str, b: &str| pos(a).distance(pos(b));
        let humerus = len("humerus_l", "radius_l");
        let femur = len("femur_l", "tibia_l");
        let shoulder_hip = len("humerus_l", "femur_l");
        in_band(
            "bone_ratio_brachial",
            len("radius_l", "front_paw_l") / humerus,
        );
        in_band("bone_ratio_crural", len("tibia_l", "tarsus_l") / femur);
        in_band("humerus_over_shoulder_hip", humerus / shoulder_hip);
        in_band("femur_over_shoulder_hip", femur / shoulder_hip);
        assert!((shoulder_hip - 0.32).abs() < 1e-4, "{shoulder_hip}");
        in_band("stance_withers_height", pos("scapula_l").y);
        in_band("stance_hip_height", pos("femur_l").y);
        in_band("stance_shoulder_joint_height", pos("humerus_l").y);
        let body = pos("tail_1").z - pos("nose").z;
        assert!((0.40..=0.52).contains(&body), "body length {body}");
        let tail: f32 = BONES
            .iter()
            .filter(|b| b.name.starts_with("tail_") && b.name != "tail_1")
            .map(|b| b.offset.length())
            .sum();
        assert!((0.24..=0.32).contains(&tail), "tail length {tail}");
        for toes in ["front_toe_tip_l", "hind_toes_l"] {
            let y = pos(toes).y;
            assert!((0.0..=0.005).contains(&y), "{toes} height {y}");
        }
        // The whole body centres on the origin along Z.
        assert!((pos("tail_1").z + pos("nose").z).abs() < 1e-4);
    }

    #[test]
    fn stands_at_the_reference_angles() {
        in_band(
            "stance_elbow_deg",
            included("humerus_l", "radius_l", "front_paw_l"),
        );
        in_band(
            "stance_stifle_deg",
            included("femur_l", "tibia_l", "tarsus_l"),
        );
        in_band(
            "stance_hock_deg",
            included("tibia_l", "tarsus_l", "hind_paw_l"),
        );
        in_band(
            "stance_humerus_seg_deg",
            from_vertical("humerus_l", "radius_l"),
        );
        in_band("stance_femur_seg_deg", from_vertical("femur_l", "tibia_l"));
        // The scapula leans top back, so its segment (top to glenoid) reads forward.
        in_band(
            "stance_scapula_tilt_deg",
            from_vertical("scapula_l", "humerus_l"),
        );
        let mcp = included("front_paw_l", "front_toes_l", "front_toe_tip_l");
        assert!((mcp - 107.0).abs() < 0.01, "mcp {mcp}");
    }

    #[test]
    fn spine_neck_and_head_take_the_stance_shape() {
        // Thoracolumbar ventroflexion takes the spine down, then it rises to the neck.
        let pitch = |a: &str, b: &str| {
            let d = pos(b) - pos(a);
            d.y.atan2(-d.z).to_degrees()
        };
        assert!(pitch("thoracic_1", "thoracic_2") < pitch("lumbar_2", "thoracolumbar") - 20.0);
        assert!(pitch("thoracic_4", "chest") > pitch("thoracic_1", "thoracic_2") + 30.0);
        // The cervical spine forms an S-curve (dorsiflexed at C6-T7, ventroflexed at C2-C5,
        // Macpherson & Ye 1998) so the overall neck slopes forward and gently up, and the head
        // hangs nose down by 10-30°.
        let neck = pitch("neck_1", "head");
        assert!((15.0..=30.0).contains(&neck), "{neck}");
        let nose_down = -pitch("head", "nose");
        assert!((10.0..=30.0).contains(&nose_down), "{nose_down}");
        // The blade's top stands 23 % of the blade above the spine under it.
        let top = pos("scapula_l");
        let (a, b) = (pos("chest"), pos("neck_1"));
        let under = if top.z < a.z {
            a.y.lerp(b.y, (top.z - a.z) / (b.z - a.z))
        } else {
            let t4 = pos("thoracic_4");
            t4.y.lerp(a.y, (top.z - t4.z) / (a.z - t4.z))
        };
        let scapula = pos("scapula_l").distance(pos("humerus_l"));
        assert!(((top.y - under) / scapula - 0.23).abs() < 0.01);
        // C7/T1 dips further into the thoracic inlet than the mid-thorax under the blade.
        assert!(
            (top.y - pos("neck_1").y) / scapula > 0.28,
            "C7/T1 drop {:.2}",
            (top.y - pos("neck_1").y) / scapula
        );
    }

    #[test]
    fn scapula_slides_along_the_blade() {
        let rest = bone_def("scapula_l").unwrap().offset;
        let up = scapula_slid("scapula_l", 0.01) - rest;
        assert!((up.length() - 0.01).abs() < 1e-6);
        // Up the blade is up and back, towards its top.
        assert!(up.y > 0.0 && up.z > 0.0);
        let right = scapula_slid("scapula_r", 0.01) - bone_def("scapula_r").unwrap().offset;
        assert!(right.abs_diff_eq(up * Vec3::new(-1.0, 1.0, 1.0), 1e-6));
        assert!((scapula_slide_limit() - 0.02).abs() < 1e-6);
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
