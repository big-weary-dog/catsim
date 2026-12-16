//! The cat's skin: a low-poly mesh lofted in code along the skeleton and skinned to its bones.
//!
//! Each part (torso, head, legs, fore digits, tail, ears, eyes, nose) is a closed tube: rings of vertices around a
//! line of sections, capped at both ends by a point. A ring's skin weights come from where its centre
//! lies along the part's bone chain, blending into the neighbouring bone near each joint so bends
//! deform smoothly. Faces are flat shaded; colour is per vertex, under one material.
//!
//! Each ring is pinned to the tube's bones (a fraction along a bone plus an offset in its frame), and the
//! positions are resolved from the rest skeleton in the `Cat` root's space (see `skeleton.rs`), so the skin
//! follows whatever bone lengths it is given. Each joint's inverse bind pose is the inverse of its rest
//! transform in that space.
//!
//! F4 toggles a debug bend (tail curl, lifted paw, head tilt) on top of the pose layers, to show the
//! skinning; the `cat-bent` shot scene turns it on.

use std::collections::HashMap;

use bevy::asset::RenderAssetUsages;
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::mesh::{PrimitiveTopology, VertexAttributeValues};
use bevy::prelude::*;
use bevy::transform::TransformSystems;

use super::CatBones;
use super::gallery::CAT_CENTRE;
use super::skeleton::{BONES, rest_root_space};
use crate::capture::{self, AddCaptureScene, CaptureScene};
use crate::input::InputSource;
use crate::pose::PoseSet;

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

/// A point pinned to a tube's bone chain: `t` of the way along the segment from chain bone `link` to the
/// next one (the last bone has no segment, so `t` is ignored there), plus `off` in that bone's frame.
/// The point follows the bones, so changing a bone's length or direction carries it along.
#[derive(Debug, Clone, Copy)]
struct Anchor {
    link: usize,
    t: f32,
    off: Vec3,
}

const fn at(link: usize, t: f32, off: Vec3) -> Anchor {
    Anchor { link, t, off }
}

impl Anchor {
    fn resolve(&self, rest: &HashMap<&'static str, Transform>, chain: &[&'static str]) -> Vec3 {
        let bone = &rest[chain[self.link]];
        let base = match chain.get(self.link + 1) {
            Some(next) => bone.translation.lerp(rest[next].translation, self.t),
            None => bone.translation,
        };
        base + bone.rotation * self.off
    }
}

/// One ring of a tube: its anchor, half-width along the ring's side axis, and half-heights above
/// (`up`) and below (`down`) the centre along its up axis. Radii are in metres.
#[derive(Debug, Clone, Copy)]
struct Section {
    at: Anchor,
    rx: f32,
    up: f32,
    down: f32,
    color: Color,
}

const fn sec(at: Anchor, rx: f32, up: f32, down: f32, color: Color) -> Section {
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
    /// Bones the tube follows, root to tip; each drives the stretch from its joint to the next. Every
    /// anchor names one of these by index.
    chain: Vec<&'static str>,
    start: Anchor,
    sections: Vec<Section>,
    end: Anchor,
    ring: usize,
    /// The ring's up axis leans towards this direction (in root space) at the first section.
    reference: Vec3,
    /// Colour of the lower part of each ring (belly, chin), if it differs.
    belly: Option<Color>,
    /// Colour of the `end` point, if not the last ring's.
    tip: Option<Color>,
    /// Whether the final bone in `chain` skins this tube; false when a separate tube owns it
    /// (so it only anchors the last segment's distal end).
    skin_end: bool,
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
/// neighbouring bone near a joint. Past the last joint, the last bone alone. When `skin_end` is false,
/// the final bone in `chain` only anchors the last segment and receives no weight (another tube owns it).
fn chain_weights(
    rest: &HashMap<&'static str, Transform>,
    chain: &[&'static str],
    skin_end: bool,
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
    if last == 0 {
        return ([joint_index(chain[0]), 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    if i == last - 1 && t > 1.0 {
        let bone = if skin_end { last } else { last - 1 };
        return ([joint_index(chain[bone]), 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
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
    if t > 1.0 - BLEND && (skin_end || i + 1 < last) {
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
        let centres: Vec<Vec3> = self
            .sections
            .iter()
            .map(|s| s.at.resolve(rest, &self.chain))
            .collect();
        let (start_at, end_at) = (
            self.start.resolve(rest, &self.chain),
            self.end.resolve(rest, &self.chain),
        );
        let point = |k: isize| -> Vec3 {
            if k < 0 {
                start_at
            } else if k as usize >= n {
                end_at
            } else {
                centres[k as usize]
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
            let (joints, weights) = chain_weights(rest, &self.chain, self.skin_end, centres[k]);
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
                        at: centres[k] + side * s.rx * cos + up * height * sin,
                        color: linear(color),
                        joints,
                        weights,
                    }
                })
                .collect();
            rings.push(ring);
        }
        let cap = |at: Vec3, color: Color| {
            let (joints, weights) = chain_weights(rest, &self.chain, self.skin_end, at);
            Vertex {
                at,
                color: linear(color),
                joints,
                weights,
            }
        };
        let start = cap(start_at, self.sections[0].color);
        let end = cap(end_at, self.tip.unwrap_or(self.sections[n - 1].color));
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
            "pelvis",
            "lumbar_1",
            "lumbar_2",
            "thoracolumbar",
            "thoracic_1",
            "thoracic_2",
            "thoracic_3",
            "thoracic_4",
            "chest",
            "neck_1",
            "neck_2",
            "head",
        ],
        start: at(0, 0.0, v(0.0, 0.0075, 0.0677)),
        sections: vec![
            sec(at(0, 0.0, v(0.0, 0.0055, 0.0487)), 0.032, 0.026, 0.034, g),
            sec(at(0, 0.0, v(0.0, 0.0005, 0.0127)), 0.050, 0.042, 0.052, g),
            sec(at(1, 0.111, v(0.0, -0.0352, 0.0)), 0.046, 0.054, 0.056, g),
            sec(at(2, 0.323, v(0.0, -0.0403, 0.0)), 0.043, 0.057, 0.060, g),
            sec(at(4, 0.015, v(0.0, -0.0529, 0.0)), 0.054, 0.066, 0.074, g),
            sec(at(6, 0.808, v(0.0, -0.0411, 0.0)), 0.054, 0.080, 0.075, g),
            sec(at(8, 0.78, v(0.0, -0.0386, 0.0)), 0.048, 0.072, 0.066, g),
            sec(at(9, 0.061, v(0.0, 0.0, -0.0198)), 0.040, 0.046, 0.048, g),
            sec(at(10, 0.076, v(0.0, 0.0, -0.0228)), 0.035, 0.036, 0.036, g),
        ],
        end: at(10, 0.761, v(0.0, 0.0, -0.028)),
        ring: TORSO_RING,
        reference: Vec3::Y,
        belly: Some(CREAM),
        tip: None,
        skin_end: true,
    }
}

fn head() -> Tube {
    let g = GINGER;
    Tube {
        chain: vec!["head", "nose"],
        start: at(0, 0.0, v(0.0, 0.0056, 0.024)),
        sections: vec![
            sec(at(0, 0.0, v(0.0, 0.0089, 0.013)), 0.034, 0.033, 0.034, g),
            sec(at(0, 0.0, v(0.0, 0.0115, 0.004)), 0.042, 0.044, 0.040, g),
            sec(at(0, 0.268, v(0.0, 0.0118, 0.0)), 0.040, 0.038, 0.040, g),
            sec(at(0, 0.564, v(0.0, 0.0055, 0.0)), 0.029, 0.021, 0.026, g),
            sec(at(0, 0.742, v(0.0, 0.004, 0.0)), 0.018, 0.012, 0.015, CREAM),
        ],
        end: at(0, 0.834, v(0.0, 0.0059, 0.0)),
        ring: TORSO_RING,
        reference: Vec3::Y,
        belly: Some(CREAM),
        tip: None,
        skin_end: true,
    }
}

/// The left foreleg, shoulder blade to the knuckle (MCP) the digits bend at.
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
        start: at(0, 0.111, v(-0.0009, -0.0011, 0.0033)),
        sections: vec![
            sec(at(0, 0.501, v(-0.001, 0.0001, 0.0)), 0.024, 0.036, 0.036, g),
            sec(at(1, 0.012, v(0.0, 0.0008, 0.0015)), 0.021, 0.030, 0.030, g),
            sec(at(1, 0.5, v(-0.001, 0.0, 0.0)), 0.016, 0.022, 0.022, g),
            sec(at(1, 1.0, Vec3::ZERO), 0.014, 0.017, 0.016, g),
            sec(
                at(2, 0.498, v(-0.0005, -0.0001, 0.001)),
                0.011,
                0.012,
                0.012,
                g,
            ),
            sec(
                at(3, 0.10, v(0.0001, -0.0001, 0.0007)),
                0.009,
                0.0095,
                0.0095,
                CREAM,
            ),
            sec(
                at(3, 0.588, v(0.0, -0.0031, -0.001)),
                0.014,
                0.009,
                0.012,
                CREAM,
            ),
            sec(at(4, 0.0, v(0.0, 0.004, 0.0)), 0.014, 0.010, 0.010, CREAM),
        ],
        end: at(4, 0.0, v(0.0, 0.001, -0.004)),
        ring: LIMB_RING,
        reference: Vec3::Z,
        belly: None,
        tip: None,
        skin_end: false,
    }
}

/// The left fore digits, knuckle to toe tip, with the pads just above the ground.
fn fore_digits() -> Tube {
    Tube {
        chain: vec!["front_toes_l", "front_toe_tip_l"],
        start: at(0, 0.0, v(0.0, 0.006, 0.008)),
        sections: vec![
            sec(at(0, 0.05, v(0.0, 0.004, 0.0)), 0.015, 0.011, 0.007, CREAM),
            sec(at(0, 0.35, v(0.0, 0.003, 0.0)), 0.015, 0.010, 0.006, CREAM),
            sec(at(0, 0.75, v(0.0, 0.003, 0.0)), 0.014, 0.008, 0.005, CREAM),
        ],
        end: at(1, 0.0, v(0.0, 0.003, 0.0)),
        ring: LIMB_RING,
        reference: Vec3::Y,
        belly: None,
        tip: None,
        skin_end: true,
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
        start: at(0, 0.0, v(0.006, 0.008, -0.004)),
        sections: vec![
            sec(
                at(0, 0.02, v(0.0001, 0.0064, -0.009)),
                0.030,
                0.046,
                0.046,
                g,
            ),
            sec(
                at(0, 0.535, v(-0.0013, 0.0025, -0.0033)),
                0.024,
                0.034,
                0.034,
                g,
            ),
            sec(
                at(1, 0.016, v(-0.001, 0.001, 0.0007)),
                0.016,
                0.019,
                0.019,
                g,
            ),
            sec(at(1, 0.5, v(-0.001, 0.0, 0.0)), 0.012, 0.015, 0.015, g),
            sec(at(1, 1.0, Vec3::ZERO), 0.009, 0.010, 0.010, g),
            sec(
                at(2, 0.509, v(-0.0005, -0.0005, 0.0012)),
                0.009,
                0.009,
                0.009,
                CREAM,
            ),
            sec(
                at(3, 0.066, v(0.0, 0.0063, -0.0004)),
                0.013,
                0.011,
                0.011,
                CREAM,
            ),
            sec(
                at(3, 0.864, v(0.0, 0.006, -0.0004)),
                0.014,
                0.009,
                0.009,
                CREAM,
            ),
        ],
        end: at(4, 0.0, v(0.0, 0.002, -0.008)),
        ring: LIMB_RING,
        reference: Vec3::Z,
        belly: None,
        tip: None,
        skin_end: true,
    }
}

fn tail() -> Tube {
    let chain = vec![
        "tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_7", "tail_8", "tail_tip",
    ];
    let last = chain.len() - 1;
    let sections = (0..chain.len())
        .map(|i| {
            let r = 0.016 - 0.0105 * i as f32 / last as f32;
            // Rings alternate between ginger and stripe, and the tip is dark.
            let color = if i % 2 == 1 || i == last {
                STRIPE
            } else {
                GINGER
            };
            sec(at(i, 0.0, Vec3::ZERO), r, r * 1.12, r * 1.12, color)
        })
        .collect();
    Tube {
        start: at(0, 0.0, v(0.0, 0.0, -0.025)),
        end: at(last, 0.0, v(0.0, 0.0, 0.012)),
        chain,
        sections,
        ring: TAIL_RING,
        reference: Vec3::Y,
        belly: None,
        tip: None,
        skin_end: true,
    }
}

/// The left ear: a four-sided pyramid in the ear bone's space.
fn ear() -> Tube {
    Tube {
        chain: vec!["ear_l"],
        start: at(0, 0.0, v(0.0, -0.012, 0.0)),
        sections: vec![sec(at(0, 0.0, Vec3::ZERO), 0.022, 0.010, 0.010, GINGER)],
        end: at(0, 0.0, v(0.0, 0.056, 0.004)),
        ring: 4,
        // The ear bone's own Z in root space; set from the rest pose in `parts`.
        reference: Vec3::Z,
        belly: None,
        tip: None,
        skin_end: true,
    }
}

/// A small double cone on `bone` at `off` (in its frame), out along `facing`: an eye or the nose.
fn button(bone: &'static str, off: Vec3, facing: Vec3, rx: f32, ry: f32, color: Color) -> Tube {
    let n = facing.normalize();
    Tube {
        chain: vec![bone],
        start: at(0, 0.0, off - n * 0.006),
        sections: vec![sec(at(0, 0.0, off), rx, ry, ry, color)],
        end: at(0, 0.0, off + n * 0.005),
        ring: 6,
        reference: Vec3::Y,
        belly: None,
        tip: Some(EYE),
        skin_end: true,
    }
}

/// The right-hand twin of a left-hand part: bones swapped, offsets and reference flipped across x.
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
    tube.start.off = flip(tube.start.off);
    tube.end.off = flip(tube.end.off);
    tube.reference = flip(tube.reference);
    for s in &mut tube.sections {
        s.at.off = flip(s.at.off);
    }
    tube
}

fn parts(rest: &HashMap<&'static str, Transform>) -> Vec<Tube> {
    let eye = button(
        "head",
        v(-0.031, 0.024, -0.030),
        v(-0.6, 0.3, -0.74),
        0.011,
        0.010,
        IRIS,
    );
    let nose = button(
        "head",
        v(0.0, 0.0128, -0.068),
        v(0.0, 0.756, -0.824),
        0.007,
        0.004,
        NOSE,
    );
    let mut ear = ear();
    ear.reference = rest["ear_l"].rotation * Vec3::Z;
    let mut parts = vec![torso(), head(), tail(), nose];
    for side in [foreleg(), fore_digits(), hind_leg(), ear, eye] {
        parts.push(mirror(side.clone()));
        parts.push(side);
    }
    parts
}

/// Builds the whole skin at the rest pose.
pub fn build() -> CatMeshData {
    let rest = rest_root_space();
    let mut out = CatMeshData::default();
    for part in parts(&rest) {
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

/// The `cat-bent` shot: camera offset from the cat, and where it looks.
const BENT_EYE: Vec3 = v(-0.65, 0.22, -0.5);

/// The bent shot shows the mesh alone, without the body outline other modules draw.
fn hide_gizmos_in_bent(mut store: ResMut<GizmoConfigStore>) {
    if capture::running("cat-bent") {
        store.config_mut::<DefaultGizmoConfigGroup>().0.enabled = false;
    }
}

pub(super) struct MeshPlugin;

impl Plugin for MeshPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(DebugBend(capture::running("cat-bent")))
            .add_systems(Startup, hide_gizmos_in_bent)
            .add_systems(Update, toggle_bend)
            .add_systems(
                PostUpdate,
                apply_bend
                    .after(PoseSet)
                    .before(TransformSystems::Propagate),
            );
        app.add_capture_scene(
            CaptureScene::new("cat-bent", vec![1.0]).with_camera(CAT_CENTRE + BENT_EYE, CAT_CENTRE),
        );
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
        for part in parts(&rest) {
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

    #[test]
    fn lengthening_a_bone_moves_its_limbs_sections() {
        let rest = rest_root_space();
        let mut longer = rest.clone();
        // Lengthen the left humerus by pushing its child (the elbow) and everything below it down.
        let shift = v(0.0, -0.05, 0.0);
        for name in ["radius_l", "front_paw_l", "front_toes_l"] {
            longer.get_mut(name).unwrap().translation += shift;
        }
        let leg = foreleg();
        let at =
            |rest: &HashMap<_, _>, chain: &[&'static str], s: &Section| s.at.resolve(rest, chain);
        for (k, s) in leg.sections.iter().enumerate() {
            let moved = at(&longer, &leg.chain, s) - at(&rest, &leg.chain, s);
            match s.at.link {
                // On the humerus: carried by the fraction along it.
                1 => assert!(
                    (moved - shift * s.at.t).length() < 1e-5,
                    "section {k} moved {moved}"
                ),
                // Below the elbow: moved whole.
                2.. => assert!((moved - shift).length() < 1e-5, "section {k} moved {moved}"),
                _ => assert!(moved.length() < 1e-5, "section {k} moved {moved}"),
            }
        }
        // The other leg stays put.
        let hind = hind_leg();
        for s in &hind.sections {
            assert_eq!(at(&longer, &hind.chain, s), at(&rest, &hind.chain, s));
        }
    }
}
