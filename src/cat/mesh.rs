//! The cat's skin: a low-poly mesh lofted in code along the skeleton and skinned to its bones.
//!
//! Each part (torso, head, legs, tail, ears, eyes, nose) is a closed tube: rings of vertices around a
//! line of sections, capped at both ends by a point. A ring's skin weights come from where its centre
//! lies along the part's bone chain, blending into the neighbouring bone near each joint so bends
//! deform smoothly. Faces are flat shaded; colour is per vertex, under one material.
//!
//! Positions are in the `Cat` root's space at the rest pose (see `skeleton.rs`), so each joint's
//! inverse bind pose is the inverse of its rest transform in that space.
//!
//! F4 toggles a debug bend (tail curl, lifted paw, head tilt) on top of the pose layers, to show the
//! skinning; the `cat-bent` shot scene turns it on.

use std::collections::HashMap;

use bevy::asset::RenderAssetUsages;
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::mesh::{PrimitiveTopology, VertexAttributeValues};
use bevy::prelude::*;
use bevy::transform::TransformSystems;

use super::skeleton::{BONES, rest_root_space};
use super::{CAT_SPAWN, CatBones, running_shot};
use crate::input::InputSource;
use crate::pose::PoseSet;
use crate::shots::{AddShotScene, Step};

const GINGER: Color = Color::srgb(0.88, 0.50, 0.22);
const STRIPE: Color = Color::srgb(0.66, 0.32, 0.12);
const CREAM: Color = Color::srgb(0.97, 0.88, 0.74);
const IRIS: Color = Color::srgb(0.62, 0.72, 0.16);
const EYE: Color = Color::srgb(0.06, 0.05, 0.03);
const NOSE: Color = Color::srgb(0.55, 0.26, 0.27);

/// How far from a joint, as a fraction of the segment, its two bones share the weight.
const BLEND: f32 = 0.35;
/// Ring sizes: vertices around each section.
const TORSO_RING: usize = 12;
const LIMB_RING: usize = 8;
const TAIL_RING: usize = 6;

const BEND_KEY: KeyCode = KeyCode::F4;

/// One ring of a tube: its centre, half-width along the ring's side axis, and half-heights above
/// (`up`) and below (`down`) the centre along its up axis.
#[derive(Debug, Clone, Copy)]
struct Section {
    at: Vec3,
    rx: f32,
    up: f32,
    down: f32,
    color: Color,
}

const fn sec(at: Vec3, rx: f32, up: f32, down: f32, color: Color) -> Section {
    Section {
        at,
        rx,
        up,
        down,
        color,
    }
}

/// A closed tube: `start` point, rings through `sections`, `end` point.
#[derive(Clone)]
struct Tube {
    /// Bones the tube follows, root to tip; each drives the stretch from its joint to the next.
    chain: Vec<&'static str>,
    start: Vec3,
    sections: Vec<Section>,
    end: Vec3,
    ring: usize,
    /// The ring's up axis leans towards this direction at the first section.
    reference: Vec3,
    /// Colour of the lower part of each ring (belly, chin), if it differs.
    belly: Option<Color>,
    /// Colour of the `end` point, if not the last ring's.
    tip: Option<Color>,
}

/// The built skin, as flat-shaded triangles (three vertices each, none shared).
#[derive(Debug, Default)]
pub struct CatMeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

#[derive(Clone, Copy)]
struct Vertex {
    at: Vec3,
    color: [f32; 4],
    joints: [u16; 4],
    weights: [f32; 4],
}

impl CatMeshData {
    fn triangle(&mut self, a: Vertex, b: Vertex, c: Vertex) {
        let normal = (b.at - a.at).cross(c.at - a.at).normalize();
        for v in [a, b, c] {
            self.positions.push(v.at.to_array());
            self.normals.push(normal.to_array());
            self.colors.push(v.color);
            self.joints.push(v.joints);
            self.weights.push(v.weights);
        }
    }

    pub fn into_mesh(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(self.joints),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, self.weights)
    }
}

fn joint_index(name: &str) -> u16 {
    BONES
        .iter()
        .position(|b| b.name == name)
        .unwrap_or_else(|| panic!("no bone {name}")) as u16
}

/// Skin weights at `p` for a tube along `chain`: the bone whose stretch is nearest, shared with the
/// neighbouring bone near a joint. Past the last joint, the last bone alone.
fn chain_weights(
    rest: &HashMap<&'static str, Transform>,
    chain: &[&'static str],
    p: Vec3,
) -> ([u16; 4], [f32; 4]) {
    let joints: Vec<Vec3> = chain.iter().map(|n| rest[n].translation).collect();
    let mut best = (0, 0.0, f32::INFINITY);
    for i in 0..joints.len().saturating_sub(1) {
        let (a, b) = (joints[i], joints[i + 1]);
        let t = (p - a).dot(b - a) / (b - a).length_squared();
        let d = p.distance(a.lerp(b, t.clamp(0.0, 1.0)));
        if d < best.2 {
            best = (i, t, d);
        }
    }
    let (i, t, _) = best;
    let last = chain.len() - 1;
    if last == 0 || (i == last - 1 && t > 1.0) {
        return ([joint_index(chain[last]), 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    let t = t.clamp(0.0, 1.0);
    let own = joint_index(chain[i]);
    if i > 0 && t < BLEND {
        let w = 0.5 * (1.0 - t / BLEND);
        return (
            [own, joint_index(chain[i - 1]), 0, 0],
            [1.0 - w, w, 0.0, 0.0],
        );
    }
    if t > 1.0 - BLEND {
        let w = 0.5 * (t - (1.0 - BLEND)) / BLEND;
        return (
            [own, joint_index(chain[i + 1]), 0, 0],
            [1.0 - w, w, 0.0, 0.0],
        );
    }
    ([own, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

fn linear(color: Color) -> [f32; 4] {
    color.to_linear().to_f32_array()
}

impl Tube {
    fn build(&self, rest: &HashMap<&'static str, Transform>, out: &mut CatMeshData) {
        let n = self.sections.len();
        let point = |k: isize| -> Vec3 {
            if k < 0 {
                self.start
            } else if k as usize >= n {
                self.end
            } else {
                self.sections[k as usize].at
            }
        };
        // Ring frames carried along the tube so they don't twist: side, then up = side × tangent.
        let mut side = Vec3::ZERO;
        let mut rings: Vec<Vec<Vertex>> = Vec::with_capacity(n);
        for (k, s) in self.sections.iter().enumerate() {
            let tangent = (point(k as isize + 1) - point(k as isize - 1)).normalize();
            side = if k == 0 {
                tangent.cross(self.reference)
            } else {
                side - tangent * side.dot(tangent)
            }
            .normalize();
            let up = side.cross(tangent);
            let (joints, weights) = chain_weights(rest, &self.chain, s.at);
            let ring = (0..self.ring)
                .map(|j| {
                    let angle = std::f32::consts::TAU * j as f32 / self.ring as f32;
                    let (sin, cos) = angle.sin_cos();
                    let height = if sin >= 0.0 { s.up } else { s.down };
                    let color = match self.belly {
                        Some(belly) if sin < -0.4 => belly,
                        _ => s.color,
                    };
                    Vertex {
                        at: s.at + side * s.rx * cos + up * height * sin,
                        color: linear(color),
                        joints,
                        weights,
                    }
                })
                .collect();
            rings.push(ring);
        }
        let cap = |at: Vec3, color: Color| {
            let (joints, weights) = chain_weights(rest, &self.chain, at);
            Vertex {
                at,
                color: linear(color),
                joints,
                weights,
            }
        };
        let start = cap(self.start, self.sections[0].color);
        let end = cap(self.end, self.tip.unwrap_or(self.sections[n - 1].color));
        let m = self.ring;
        for j in 0..m {
            let j2 = (j + 1) % m;
            out.triangle(start, rings[0][j], rings[0][j2]);
            for k in 0..n - 1 {
                let (a, b) = (&rings[k], &rings[k + 1]);
                out.triangle(a[j], b[j], a[j2]);
                out.triangle(a[j2], b[j], b[j2]);
            }
            out.triangle(end, rings[n - 1][j2], rings[n - 1][j]);
        }
    }
}

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

fn torso() -> Tube {
    let g = GINGER;
    Tube {
        chain: vec![
            "pelvis", "spine_1", "spine_2", "spine_3", "spine_4", "spine_5", "chest", "neck_1",
            "neck_2", "head",
        ],
        start: v(0.0, 0.212, 0.228),
        sections: vec![
            sec(v(0.0, 0.208, 0.205), 0.032, 0.026, 0.034, g),
            sec(v(0.0, 0.200, 0.170), 0.050, 0.042, 0.052, g),
            sec(v(0.0, 0.196, 0.110), 0.050, 0.052, 0.056, g),
            sec(v(0.0, 0.190, 0.040), 0.045, 0.058, 0.052, g),
            sec(v(0.0, 0.188, -0.030), 0.050, 0.062, 0.064, g),
            sec(v(0.0, 0.186, -0.090), 0.054, 0.062, 0.070, g),
            sec(v(0.0, 0.200, -0.130), 0.048, 0.056, 0.064, g),
            sec(v(0.0, 0.238, -0.158), 0.040, 0.046, 0.048, g),
            sec(v(0.0, 0.282, -0.176), 0.035, 0.036, 0.036, g),
        ],
        end: v(0.0, 0.312, -0.192),
        ring: TORSO_RING,
        reference: Vec3::Y,
        belly: Some(CREAM),
        tip: None,
    }
}

fn head() -> Tube {
    let g = GINGER;
    Tube {
        chain: vec!["head", "nose"],
        start: v(0.0, 0.335, -0.153),
        sections: vec![
            sec(v(0.0, 0.335, -0.165), 0.034, 0.030, 0.032, g),
            sec(v(0.0, 0.332, -0.185), 0.047, 0.040, 0.037, g),
            sec(v(0.0, 0.326, -0.207), 0.045, 0.034, 0.037, g),
            sec(v(0.0, 0.314, -0.226), 0.027, 0.018, 0.023, g),
            sec(v(0.0, 0.309, -0.238), 0.018, 0.012, 0.015, CREAM),
        ],
        end: v(0.0, 0.309, -0.245),
        ring: TORSO_RING,
        reference: Vec3::Y,
        belly: Some(CREAM),
        tip: None,
    }
}

/// The left foreleg, shoulder blade to toes.
fn foreleg() -> Tube {
    let g = GINGER;
    Tube {
        chain: vec![
            "scapula_l",
            "humerus_l",
            "radius_l",
            "front_paw_l",
            "front_toes_l",
        ],
        start: v(-0.032, 0.240, -0.100),
        sections: vec![
            sec(v(-0.036, 0.210, -0.115), 0.024, 0.036, 0.036, g),
            sec(v(-0.040, 0.170, -0.128), 0.021, 0.030, 0.030, g),
            sec(v(-0.041, 0.135, -0.110), 0.016, 0.022, 0.022, g),
            sec(v(-0.040, 0.100, -0.090), 0.014, 0.017, 0.016, g),
            sec(v(-0.038, 0.065, -0.094), 0.012, 0.013, 0.013, g),
            sec(v(-0.035, 0.032, -0.099), 0.011, 0.011, 0.011, CREAM),
            sec(v(-0.035, 0.014, -0.112), 0.015, 0.014, 0.014, CREAM),
            sec(v(-0.035, 0.012, -0.130), 0.015, 0.011, 0.011, CREAM),
        ],
        end: v(-0.035, 0.010, -0.143),
        ring: LIMB_RING,
        reference: Vec3::Z,
        belly: None,
        tip: None,
    }
}

/// The left hind leg, haunch to toes, with the hock as a narrow point.
fn hind_leg() -> Tube {
    let g = GINGER;
    Tube {
        chain: vec![
            "femur_l",
            "tibia_l",
            "tarsus_l",
            "hind_paw_l",
            "hind_toes_l",
        ],
        start: v(-0.034, 0.238, 0.150),
        sections: vec![
            sec(v(-0.040, 0.205, 0.150), 0.030, 0.046, 0.046, g),
            sec(v(-0.044, 0.165, 0.130), 0.026, 0.038, 0.038, g),
            sec(v(-0.046, 0.130, 0.112), 0.018, 0.022, 0.022, g),
            sec(v(-0.046, 0.100, 0.150), 0.014, 0.017, 0.017, g),
            sec(v(-0.045, 0.070, 0.190), 0.011, 0.012, 0.012, g),
            sec(v(-0.043, 0.040, 0.181), 0.010, 0.010, 0.010, CREAM),
            sec(v(-0.040, 0.014, 0.168), 0.013, 0.014, 0.014, CREAM),
            sec(v(-0.040, 0.011, 0.148), 0.014, 0.010, 0.010, CREAM),
        ],
        end: v(-0.040, 0.010, 0.137),
        ring: LIMB_RING,
        reference: Vec3::Z,
        belly: None,
        tip: None,
    }
}

fn tail(rest: &HashMap<&'static str, Transform>) -> Tube {
    let chain = vec![
        "tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_7", "tail_8", "tail_tip",
    ];
    let last = chain.len() - 1;
    let sections = chain
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let r = 0.017 - 0.009 * i as f32 / last as f32;
            // Rings alternate between ginger and stripe, and the tip is dark.
            let color = if i % 2 == 1 || i == last {
                STRIPE
            } else {
                GINGER
            };
            sec(rest[name].translation, r, r, r, color)
        })
        .collect();
    let tip = &rest["tail_tip"];
    Tube {
        start: rest["tail_1"].transform_point(v(0.0, 0.0, -0.025)),
        end: tip.transform_point(v(0.0, 0.0, 0.012)),
        chain,
        sections,
        ring: TAIL_RING,
        reference: Vec3::Y,
        belly: None,
        tip: None,
    }
}

/// The left ear: a four-sided pyramid in the ear bone's space.
fn ear(rest: &HashMap<&'static str, Transform>) -> Tube {
    let at = rest["ear_l"];
    let p = |x, y, z| at.transform_point(v(x, y, z));
    Tube {
        chain: vec!["ear_l"],
        start: p(0.0, -0.012, 0.0),
        sections: vec![sec(p(0.0, 0.0, 0.0), 0.021, 0.009, 0.009, GINGER)],
        end: p(0.0, 0.044, 0.004),
        ring: 4,
        reference: at.rotation * Vec3::Z,
        belly: None,
        tip: None,
    }
}

/// A small double cone from `at` out along `facing`: an eye or the nose.
fn button(bone: &'static str, at: Vec3, facing: Vec3, rx: f32, ry: f32, color: Color) -> Tube {
    let n = facing.normalize();
    Tube {
        chain: vec![bone],
        start: at - n * 0.006,
        sections: vec![sec(at, rx, ry, ry, color)],
        end: at + n * 0.005,
        ring: 6,
        reference: Vec3::Y,
        belly: None,
        tip: Some(EYE),
    }
}

fn mirror(mut tube: Tube) -> Tube {
    let flip = |p: Vec3| v(-p.x, p.y, p.z);
    for name in &mut tube.chain {
        if let Some(base) = name.strip_suffix("_l") {
            *name = BONES
                .iter()
                .find(|b| b.name.strip_suffix("_r") == Some(base))
                .map(|b| b.name)
                .unwrap_or_else(|| panic!("{name} has no right twin"));
        }
    }
    tube.start = flip(tube.start);
    tube.end = flip(tube.end);
    tube.reference = flip(tube.reference);
    for s in &mut tube.sections {
        s.at = flip(s.at);
    }
    tube
}

fn parts() -> Vec<Tube> {
    let rest = rest_root_space();
    let eye = button(
        "head",
        v(-0.037, 0.337, -0.213),
        v(-0.75, 0.15, -0.65),
        0.013,
        0.011,
        IRIS,
    );
    let nose = button(
        "head",
        v(0.0, 0.317, -0.242),
        v(0.0, 0.5, -1.0),
        0.007,
        0.004,
        NOSE,
    );
    let mut parts = vec![torso(), head(), tail(&rest), nose];
    for side in [foreleg(), hind_leg(), ear(&rest), eye] {
        parts.push(mirror(side.clone()));
        parts.push(side);
    }
    parts
}

/// Builds the whole skin at the rest pose.
pub fn build() -> CatMeshData {
    let rest = rest_root_space();
    let mut out = CatMeshData::default();
    for part in parts() {
        part.build(&rest, &mut out);
    }
    out
}

/// Each joint's inverse bind pose, in `BONES` order.
fn inverse_bindposes() -> Vec<Mat4> {
    let rest = rest_root_space();
    BONES
        .iter()
        .map(|b| rest[b.name].to_matrix().inverse())
        .collect()
}

/// Spawns the skinned mesh under the `Cat` root `cat`, bound to the skeleton's bone entities.
pub fn spawn_mesh(
    commands: &mut Commands,
    cat: Entity,
    bones: &CatBones,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    bindposes: &mut Assets<SkinnedMeshInverseBindposes>,
) {
    let joints = BONES
        .iter()
        .map(|b| bones.get(b.name).expect("skeleton has every bone"))
        .collect();
    commands.spawn((
        Name::new("Cat mesh"),
        Mesh3d(meshes.add(build().into_mesh())),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.85,
            ..default()
        })),
        SkinnedMesh {
            inverse_bindposes: bindposes.add(inverse_bindposes()),
            joints,
        },
        Transform::IDENTITY,
        ChildOf(cat),
    ));
}

/// Whether the debug bend is on (F4).
#[derive(Resource, Debug, Default)]
pub struct DebugBend(pub bool);

/// The debug bend: extra local rotation per bone, XYZ Euler degrees.
const BEND: &[(&str, Vec3)] = &[
    ("tail_1", v(-20.0, 0.0, 0.0)),
    ("tail_2", v(-20.0, 0.0, 0.0)),
    ("tail_3", v(-20.0, 0.0, 0.0)),
    ("tail_4", v(-20.0, 0.0, 0.0)),
    ("tail_5", v(-20.0, 0.0, 0.0)),
    ("tail_6", v(-25.0, 0.0, 0.0)),
    ("tail_7", v(-30.0, 0.0, 0.0)),
    ("tail_8", v(-35.0, 0.0, 0.0)),
    ("humerus_l", v(70.0, 0.0, 0.0)),
    ("radius_l", v(40.0, 0.0, 0.0)),
    ("front_paw_l", v(-90.0, 0.0, 0.0)),
    ("head", v(0.0, 25.0, 20.0)),
    ("ear_r", v(-30.0, 0.0, 0.0)),
];

fn bend_rotation(deg: Vec3) -> Quat {
    Quat::from_euler(
        EulerRot::XYZ,
        deg.x.to_radians(),
        deg.y.to_radians(),
        deg.z.to_radians(),
    )
}

fn toggle_bend(
    keys: Res<ButtonInput<KeyCode>>,
    source: Res<InputSource>,
    mut bend: ResMut<DebugBend>,
) {
    if *source == InputSource::Devices && keys.just_pressed(BEND_KEY) {
        bend.0 = !bend.0;
    }
}

/// Rotates the bend bones on top of what the pose layers wrote. A bone no layer rewrote this frame
/// still holds last frame's bend, which is taken off again first so it never adds up.
fn apply_bend(
    bend: Res<DebugBend>,
    cats: Query<&CatBones>,
    mut bones: Query<&mut Transform>,
    mut written: Local<HashMap<Entity, Quat>>,
) {
    for cat_bones in &cats {
        for (name, deg) in BEND {
            let Some(entity) = cat_bones.get(name) else {
                continue;
            };
            let Ok(mut transform) = bones.get_mut(entity) else {
                continue;
            };
            let extra = bend_rotation(*deg);
            let base = match written.get(&entity) {
                Some(last) if *last == transform.rotation => *last * extra.inverse(),
                _ => transform.rotation,
            };
            if bend.0 {
                transform.rotation = base * extra;
                written.insert(entity, transform.rotation);
            } else if written.remove(&entity).is_some() {
                transform.rotation = base;
            }
        }
    }
}

/// Shot scene views of the standing cat: camera offset from the cat, and where it looks.
const VIEWS: &[(&str, Vec3)] = &[
    ("cat-side", v(-0.85, 0.12, -0.02)),
    ("cat-front", v(0.0, 0.12, -0.85)),
    ("cat-three-quarter", v(-0.6, 0.3, -0.6)),
    ("cat-bent", v(-0.65, 0.22, -0.5)),
];

/// The settled cat's body centre in world space: it drops from `CAT_SPAWN` onto the ground.
const CAT_CENTRE: Vec3 = v(CAT_SPAWN.x, 0.17, CAT_SPAWN.z);

/// The views show the mesh alone, without the body outline other modules draw.
fn hide_gizmos_in_views(mut store: ResMut<GizmoConfigStore>) {
    if VIEWS.iter().any(|(name, _)| running_shot(name)) {
        store.config_mut::<DefaultGizmoConfigGroup>().0.enabled = false;
    }
}

pub(super) struct MeshPlugin;

impl Plugin for MeshPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(DebugBend(running_shot("cat-bent")))
            .add_systems(Startup, hide_gizmos_in_views)
            .add_systems(Update, toggle_bend)
            .add_systems(
                PostUpdate,
                apply_bend
                    .after(PoseSet::Landing)
                    .before(TransformSystems::Propagate),
            );
        for (name, eye) in VIEWS {
            app.add_shot_scene(
                *name,
                vec![
                    Step::camera(CAT_CENTRE + *eye, CAT_CENTRE),
                    Step::wait(1.0),
                    Step::capture(*name),
                ],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one_and_joints_are_valid() {
        let mesh = build();
        assert_eq!(mesh.joints.len(), mesh.positions.len());
        for (joints, weights) in mesh.joints.iter().zip(&mesh.weights) {
            let sum: f32 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "weights {weights:?} sum to {sum}");
            for (j, w) in joints.iter().zip(weights) {
                assert!((*j as usize) < BONES.len(), "joint {j}");
                assert!(*w >= 0.0, "negative weight {w}");
            }
        }
        assert_eq!(inverse_bindposes().len(), BONES.len());
    }

    #[test]
    fn normals_are_finite_and_unit() {
        let mesh = build();
        for n in &mesh.normals {
            let n = Vec3::from_array(*n);
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-4, "{n}");
        }
    }

    #[test]
    fn parts_are_closed_and_face_outward() {
        let rest = rest_root_space();
        for part in parts() {
            let mut one = CatMeshData::default();
            part.build(&rest, &mut one);
            // Every edge is shared by exactly two triangles, in opposite directions.
            let key = |p: [f32; 3]| p.map(|c| (c * 1e5).round() as i64);
            let mut edges: HashMap<_, i32> = HashMap::new();
            for tri in one.positions.chunks(3) {
                for i in 0..3 {
                    *edges
                        .entry((key(tri[i]), key(tri[(i + 1) % 3])))
                        .or_default() += 1;
                }
            }
            for ((a, b), count) in &edges {
                assert_eq!(count, &1, "{:?}: edge used {count} times", part.chain);
                assert!(edges.contains_key(&(*b, *a)), "{:?}: open edge", part.chain);
            }
            // Outward faces give a positive enclosed volume.
            let volume: f32 = one
                .positions
                .chunks(3)
                .map(|t| {
                    let [a, b, c] = [t[0], t[1], t[2]].map(Vec3::from_array);
                    a.dot(b.cross(c)) / 6.0
                })
                .sum();
            assert!(volume > 0.0, "{:?}: volume {volume}", part.chain);
        }
    }

    #[test]
    fn low_poly_budget() {
        let triangles = build().positions.len() / 3;
        assert!((300..=2000).contains(&triangles), "{triangles} triangles");
    }

    #[test]
    fn rest_pose_skins_to_itself() {
        // At rest each joint's skinning matrix is the identity, so the mesh stays where it was built.
        let rest = rest_root_space();
        for (bone, inverse) in BONES.iter().zip(inverse_bindposes()) {
            let m = rest[bone.name].to_matrix() * inverse;
            assert!(m.abs_diff_eq(Mat4::IDENTITY, 1e-5), "{}", bone.name);
        }
    }

    #[test]
    fn paws_reach_the_ground_and_mirror() {
        let mesh = build();
        let lowest = mesh.positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        assert!((-0.003..=0.006).contains(&lowest), "lowest point {lowest}");
        let width: f32 = mesh.positions.iter().map(|p| p[0]).sum();
        assert!(width.abs() < 1e-3, "left and right differ: {width}");
    }
}
