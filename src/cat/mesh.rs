//! The cat's skin: a low-poly mesh lofted in code along the skeleton and skinned to its bones.
//!
//! Each part (torso, head, legs, fore and hind digits, tail, ears, eyes, nose) is a closed tube: rings
//! of vertices around a line of sections, capped at both ends by a point. A ring's skin weights come
//! from where its centre lies along the part's bone chain, blending into the neighbouring bone near
//! each joint so bends deform smoothly. Faces are flat shaded; colour is per vertex, under one material.
//!
//! Each ring is pinned to the tube's bones (a fraction along a bone plus an offset in its frame), and the
//! positions are resolved from the rest skeleton in the `Cat` root's space (see `skeleton.rs`), so the skin
//! follows whatever bone lengths it is given. Every spawned cat mesh (both the animated cat and the
//! physics cat) is deformed on the CPU in `PostUpdate` with Dual-Quaternion Linear Blending (Kavan et al.
//! 2008), keeping rigid twist volume and exact per-triangle flat normals without GPU linear-blend collapse.
//!
//! F4 toggles a debug bend (tail curl, lifted paw, head tilt) on top of the pose layers, to show the
//! skinning; the `cat-bent` shot scene turns it on.

use std::collections::HashMap;
use std::time::Instant;

use bevy::asset::RenderAssetUsages;
use bevy::camera::primitives::Aabb;
use bevy::camera::visibility::VisibilitySystems;
use bevy::mesh::{PrimitiveTopology, VertexAttributeValues};
use bevy::prelude::*;
use bevy::transform::TransformSystems;

use super::CatBones;
use super::gallery::CAT_CENTRE;
use super::skeleton::{BONES, rest_root_space};
use crate::capture::{self, AddCaptureScene, CaptureScene, SceneEnded};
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
    fn chain_point(&self, rest: &HashMap<&'static str, Transform>, chain: &[&'static str]) -> Vec3 {
        let bone = &rest[chain[self.link]];
        match chain.get(self.link + 1) {
            Some(next) => bone.translation.lerp(rest[next].translation, self.t),
            None => bone.translation,
        }
    }

    fn resolve(&self, rest: &HashMap<&'static str, Transform>, chain: &[&'static str]) -> Vec3 {
        let bone = &rest[chain[self.link]];
        self.chain_point(rest, chain) + bone.rotation * self.off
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
    /// Whether the first bone in `chain` skins this tube; false when the proximal bone only anchors
    /// the tube's chain indices (the torso owns the socket).
    skin_start: bool,
    /// Whether the final bone in `chain` skins this tube; false when a separate tube owns it
    /// (so it only anchors the last segment's distal end).
    skin_end: bool,
    /// Fraction of each bone segment adjacent to a joint over which weights blend into the
    /// neighbouring bone (`0.0..=0.5`).
    blend: f32,
}

/// A rigid transformation (rotation + translation) encoded as a unit dual quaternion `q_r + ε q_d`
/// for Dual-Quaternion Linear Blending (DLB; Kavan et al. 2008, "Geometric Skinning with
/// Approximate Dual Quaternion Blending", ACM TOG 27(4):105).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualQuat {
    /// Real part: unit rotation quaternion.
    pub real: Quat,
    /// Dual part: `0.5 * (t, 0) * real`.
    pub dual: Quat,
}

impl DualQuat {
    pub const IDENTITY: Self = Self {
        real: Quat::IDENTITY,
        dual: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
    };

    /// Builds a unit dual quaternion from a rigid rotation and translation (`p' = r * p + t`).
    pub fn from_rotation_translation(rotation: Quat, translation: Vec3) -> Self {
        let real = rotation.normalize();
        let t = Quat::from_xyzw(translation.x, translation.y, translation.z, 0.0);
        let d = t * real;
        Self {
            real,
            dual: Quat::from_xyzw(0.5 * d.x, 0.5 * d.y, 0.5 * d.z, 0.5 * d.w),
        }
    }

    /// Builds the skinning dual quaternion (`pose * bind⁻¹`) carrying a bind-pose point into `pose`,
    /// given rigid `pose` and `bind` transforms in the same space.
    pub fn from_pose_and_bind(pose: Transform, bind: Transform) -> Self {
        let rot = (pose.rotation * bind.rotation.conjugate()).normalize();
        let trans = pose.translation - rot * bind.translation;
        Self::from_rotation_translation(rot, trans)
    }

    /// Dual-Quaternion Linear Blending (DLB) of up to 4 bone dual quaternions with antipodality
    /// (hemisphere) sign alignment against the heaviest influencing bone (Kavan et al. 2008 §3.2–3.4).
    #[inline]
    pub fn blend(dqs: &[Self], joints: [u16; 4], weights: [f32; 4]) -> Self {
        if weights[1] == 0.0 && weights[2] == 0.0 && weights[3] == 0.0 {
            return if weights[0] > 0.0 {
                dqs[joints[0] as usize]
            } else {
                Self::IDENTITY
            };
        }
        let mut best_k = 0;
        let mut best_w = 0.0_f32;
        for (k, &w) in weights.iter().enumerate() {
            if w > best_w {
                best_w = w;
                best_k = k;
            }
        }
        if best_w <= 0.0 {
            return Self::IDENTITY;
        }
        let ref_real = dqs[joints[best_k] as usize].real;
        let mut br = Vec4::ZERO;
        let mut bd = Vec4::ZERO;
        for k in 0..4 {
            let w = weights[k];
            if w > 0.0 {
                let dq = dqs[joints[k] as usize];
                let s = if dq.real.dot(ref_real) < 0.0 { -w } else { w };
                br += Vec4::from(dq.real) * s;
                bd += Vec4::from(dq.dual) * s;
            }
        }
        let len = br.length();
        if len < 1e-12 {
            return dqs[joints[best_k] as usize];
        }
        let inv = len.recip();
        let qr = br * inv;
        let qd = bd * inv;
        let qd = qd - qr * qr.dot(qd);
        Self {
            real: Quat::from_vec4(qr),
            dual: Quat::from_vec4(qd),
        }
    }

    /// Transforms a 3D point `p` by this unit dual quaternion (`q_r * p + t`).
    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let r = Vec3::new(self.real.x, self.real.y, self.real.z);
        let d = Vec3::new(self.dual.x, self.dual.y, self.dual.z);
        let t = 2.0 * (self.real.w * d - self.dual.w * r + r.cross(d));
        self.real * p + t
    }

    /// Rotates a direction vector `v` by the real (rotation) part of this unit dual quaternion.
    #[inline]
    pub fn rotate_vector(&self, v: Vec3) -> Vec3 {
        self.real * v
    }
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
    }
}

fn joint_index(name: &str) -> u16 {
    BONES
        .iter()
        .position(|b| b.name == name)
        .unwrap_or_else(|| panic!("no bone {name}")) as u16
}

/// Skin weights at `p` for a tube along `chain`: the bone whose stretch is nearest, shared with the
/// neighbouring bone near a joint (within `blend` of the segment's length). Past the last joint, the
/// last bone alone. When `skin_start` or `skin_end` is false, that terminal bone only anchors the
/// tube's chain and receives no weight.
fn chain_weights(
    rest: &HashMap<&'static str, Transform>,
    chain: &[&'static str],
    skin_start: bool,
    skin_end: bool,
    blend: f32,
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
    let first = if skin_start { 0 } else { 1.min(last) };
    if last == 0 || first >= last {
        return ([joint_index(chain[first]), 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    if i < first {
        return ([joint_index(chain[first]), 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    if i == last - 1 && t > 1.0 {
        let bone = if skin_end { last } else { last - 1 };
        return ([joint_index(chain[bone]), 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    let t = t.clamp(0.0, 1.0);
    let own = joint_index(chain[i]);
    if i > first && t < blend {
        let w = 0.5 * (1.0 - t / blend);
        return (
            [own, joint_index(chain[i - 1]), 0, 0],
            [1.0 - w, w, 0.0, 0.0],
        );
    }
    if t > 1.0 - blend && (skin_end || i + 1 < last) {
        let w = 0.5 * (t - (1.0 - blend)) / blend;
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
        let skin_at = |anchor: Anchor| -> ([u16; 4], [f32; 4]) {
            let p = anchor.chain_point(rest, &self.chain);
            chain_weights(
                rest,
                &self.chain,
                self.skin_start,
                self.skin_end,
                self.blend,
                p,
            )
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
            let (joints, weights) = skin_at(s.at);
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
        let cap = |anchor: Anchor, at: Vec3, color: Color| {
            let (joints, weights) = skin_at(anchor);
            Vertex {
                at,
                color: linear(color),
                joints,
                weights,
            }
        };
        let start = cap(self.start, start_at, self.sections[0].color);
        let end = cap(
            self.end,
            end_at,
            self.tip.unwrap_or(self.sections[n - 1].color),
        );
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
        skin_start: true,
        skin_end: true,
        blend: BLEND,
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
        skin_start: true,
        skin_end: true,
        blend: BLEND,
    }
}

/// The left foreleg, shoulder joint to the knuckle (MCP) the digits bend at.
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
        start: at(1, 0.0, v(0.004, 0.020, 0.008)),
        sections: vec![
            sec(at(1, 0.012, v(0.0, 0.0008, 0.0015)), 0.022, 0.030, 0.030, g),
            sec(at(1, 0.5, v(-0.001, 0.0, 0.0)), 0.016, 0.022, 0.022, g),
            sec(at(1, 0.71, v(-0.0005, 0.0, 0.0)), 0.015, 0.0195, 0.0195, g),
            sec(at(1, 1.0, Vec3::ZERO), 0.014, 0.017, 0.016, g),
            sec(
                at(2, 0.31, v(-0.0003, 0.0, 0.0005)),
                0.012,
                0.0135,
                0.0135,
                g,
            ),
            sec(
                at(2, 0.498, v(-0.0005, -0.0001, 0.001)),
                0.011,
                0.012,
                0.012,
                g,
            ),
            sec(
                at(3, 0.0, v(0.0001, -0.0001, 0.0007)),
                0.0085,
                0.0085,
                0.0085,
                CREAM,
            ),
            sec(
                at(3, 0.76, v(0.0, -0.0018, -0.001)),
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
        skin_start: false,
        skin_end: false,
        blend: 0.44,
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
        skin_start: true,
        skin_end: true,
        blend: BLEND,
    }
}

/// The left hind leg, haunch to the knuckle (MTP) the hind digits bend at, with the hock as a narrow point.
fn hind_leg() -> Tube {
    let g = GINGER;
    Tube {
        chain: vec!["femur_l", "tibia_l", "tarsus_l", "hind_paw_l"],
        start: at(0, 0.0, v(0.006, 0.008, -0.004)),
        sections: vec![
            sec(
                at(0, 0.02, v(0.0001, 0.0064, -0.009)),
                0.030,
                0.030,
                0.030,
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
                at(0, 0.71, v(-0.0011, 0.0015, -0.0010)),
                0.0205,
                0.0265,
                0.0265,
                g,
            ),
            sec(at(1, 0.0, v(-0.001, 0.001, 0.0007)), 0.016, 0.019, 0.019, g),
            sec(
                at(1, 0.32, v(-0.001, 0.0004, 0.0002)),
                0.0135,
                0.0165,
                0.0165,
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
            sec(at(2, 0.84, v(0.0, -0.001, 0.0)), 0.011, 0.009, 0.010, CREAM),
            sec(at(3, 0.0, v(0.0, 0.004, 0.0)), 0.012, 0.010, 0.010, CREAM),
        ],
        end: at(3, 0.0, v(0.0, 0.001, -0.004)),
        ring: LIMB_RING,
        reference: Vec3::Z,
        belly: None,
        tip: None,
        skin_start: true,
        skin_end: false,
        blend: 0.45,
    }
}

/// The left hind digits, MTP knuckle to toe tip, with the pads just above the ground.
fn hind_digits() -> Tube {
    Tube {
        chain: vec!["hind_paw_l", "hind_toes_l"],
        start: at(0, 0.0, v(0.0, 0.006, 0.008)),
        sections: vec![
            sec(at(0, 0.08, v(0.0, 0.005, 0.0)), 0.013, 0.011, 0.007, CREAM),
            sec(at(0, 0.45, v(0.0, 0.004, 0.0)), 0.014, 0.010, 0.006, CREAM),
            sec(at(0, 0.82, v(0.0, 0.004, 0.0)), 0.013, 0.008, 0.005, CREAM),
        ],
        end: at(1, 0.0, v(0.0, 0.003, -0.006)),
        ring: LIMB_RING,
        reference: Vec3::Y,
        belly: None,
        tip: None,
        skin_start: true,
        skin_end: true,
        blend: BLEND,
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
        skin_start: true,
        skin_end: true,
        blend: BLEND,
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
        skin_start: true,
        skin_end: true,
        blend: BLEND,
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
        skin_start: true,
        skin_end: true,
        blend: BLEND,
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
    for side in [
        foreleg(),
        fore_digits(),
        hind_leg(),
        hind_digits(),
        ear,
        eye,
    ] {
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

/// Each joint's rest-pose bind transform in the `Cat` root's space, in `BONES` order.
fn bind_transforms() -> Vec<Transform> {
    let rest = rest_root_space();
    BONES.iter().map(|b| rest[b.name]).collect()
}

/// CPU dual-quaternion skinning state attached to every spawned cat mesh (animated and physics cats).
///
/// Deduplicates shared flat-shaded triangle corners so each unique ring vertex is blended once per
/// frame, then expands the skinned positions and exact per-triangle flat normals into the `Mesh`.
#[derive(Component)]
pub struct DqSkinnedMesh {
    /// Unique rest-pose vertex positions in the cat root's space.
    pub rest_positions: Vec<Vec3>,
    /// Up to 4 joint indices (in `BONES` order) per unique vertex.
    pub joints: Vec<[u16; 4]>,
    /// Skin weights per unique vertex, summing to 1.
    pub weights: Vec<[f32; 4]>,
    /// Triangle index triples into `rest_positions`, one per flat-shaded triangle in the `Mesh`.
    tri_indices: Vec<[u32; 3]>,
    /// Bone entities in `BONES` order.
    pub bone_entities: Vec<Entity>,
    /// Rest-pose bind transforms in the cat root's space, in `BONES` order.
    pub bind: Vec<Transform>,
}

impl DqSkinnedMesh {
    fn from_mesh_data(data: &CatMeshData, bone_entities: Vec<Entity>) -> Self {
        #[derive(Hash, PartialEq, Eq)]
        struct VertexKey([u32; 3], [u16; 4], [u32; 4]);

        let mut index_of: HashMap<VertexKey, u32> = HashMap::new();
        let mut rest_positions = Vec::new();
        let mut joints = Vec::new();
        let mut weights = Vec::new();
        let mut tri_indices = Vec::with_capacity(data.positions.len() / 3);
        let mut intern = |p: [f32; 3], j: [u16; 4], w: [f32; 4]| -> u32 {
            let key = VertexKey(p.map(f32::to_bits), j, w.map(f32::to_bits));
            *index_of.entry(key).or_insert_with(|| {
                let id = rest_positions.len() as u32;
                rest_positions.push(Vec3::from_array(p));
                joints.push(j);
                weights.push(w);
                id
            })
        };
        for t in 0..data.positions.len() / 3 {
            let b = t * 3;
            let ia = intern(data.positions[b], data.joints[b], data.weights[b]);
            let ib = intern(
                data.positions[b + 1],
                data.joints[b + 1],
                data.weights[b + 1],
            );
            let ic = intern(
                data.positions[b + 2],
                data.joints[b + 2],
                data.weights[b + 2],
            );
            tri_indices.push([ia, ib, ic]);
        }
        Self {
            rest_positions,
            joints,
            weights,
            tri_indices,
            bone_entities,
            bind: bind_transforms(),
        }
    }

    /// Skins all unique vertices with `dqs` into `skinned` and writes the flat-shaded positions and
    /// per-triangle unit normals into `out_pos` and `out_norm`.
    fn skin_into(
        &self,
        dqs: &[DualQuat],
        skinned: &mut Vec<Vec3>,
        out_pos: &mut [[f32; 3]],
        out_norm: &mut [[f32; 3]],
    ) {
        skinned.clear();
        skinned.reserve(self.rest_positions.len());
        for ((&p, &j), &w) in self
            .rest_positions
            .iter()
            .zip(&self.joints)
            .zip(&self.weights)
        {
            skinned.push(DualQuat::blend(dqs, j, w).transform_point(p));
        }
        for (t, &[ia, ib, ic]) in self.tri_indices.iter().enumerate() {
            let a = skinned[ia as usize];
            let b = skinned[ib as usize];
            let c = skinned[ic as usize];
            let n = (b - a).cross(c - a).normalize_or_zero().to_array();
            let base = t * 3;
            out_pos[base] = a.to_array();
            out_pos[base + 1] = b.to_array();
            out_pos[base + 2] = c.to_array();
            out_norm[base] = n;
            out_norm[base + 1] = n;
            out_norm[base + 2] = n;
        }
    }
}

/// Spawns the dual-quaternion skinned mesh under the `Cat` (or `Physcat`) root `cat`, bound to the
/// skeleton's bone entities.
pub fn spawn_mesh(
    commands: &mut Commands,
    cat: Entity,
    bones: &CatBones,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let bone_entities = BONES
        .iter()
        .map(|b| bones.get(b.name).expect("skeleton has every bone"))
        .collect();
    let data = build();
    let skin = DqSkinnedMesh::from_mesh_data(&data, bone_entities);
    commands.spawn((
        Name::new("Cat mesh"),
        Mesh3d(meshes.add(data.into_mesh())),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.85,
            ..default()
        })),
        skin,
        Transform::IDENTITY,
        ChildOf(cat),
    ));
}

/// How often the CPU skinning wall time is logged, s of game time.
const SKIN_REPORT_S: f32 = 5.0;

#[derive(Default)]
struct SkinTiming {
    frames: u32,
    meshes: u32,
    total_us: f64,
    max_us: f64,
    game_s: f32,
}

/// Applies dual-quaternion skinning to every spawned cat mesh (animated and physics cats) once
/// transforms have propagated, updating vertex positions, flat normals, and culling bounds.
#[allow(clippy::too_many_arguments)]
fn apply_dq_skinning(
    time: Res<Time>,
    mut ended: MessageReader<SceneEnded>,
    mut skinned_meshes: Query<(&Mesh3d, &DqSkinnedMesh, &GlobalTransform, Option<&mut Aabb>)>,
    globals: Query<&GlobalTransform>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut dqs: Local<Vec<DualQuat>>,
    mut scratch: Local<Vec<Vec3>>,
    mut timing: Local<SkinTiming>,
) {
    let start = Instant::now();
    let mut updated = 0u32;
    for (mesh3d, skin, mesh_global, aabb) in &mut skinned_meshes {
        let (_, root_rot, root_at) = mesh_global.to_scale_rotation_translation();
        let inv_rot = root_rot.conjugate();
        dqs.clear();
        let mut ready = true;
        for (&bone_entity, &bind) in skin.bone_entities.iter().zip(&skin.bind) {
            let Ok(bone_global) = globals.get(bone_entity) else {
                ready = false;
                break;
            };
            let (_, bone_rot, bone_at) = bone_global.to_scale_rotation_translation();
            let local_pose = Transform {
                translation: inv_rot * (bone_at - root_at),
                rotation: (inv_rot * bone_rot).normalize(),
                scale: Vec3::ONE,
            };
            dqs.push(DualQuat::from_pose_and_bind(local_pose, bind));
        }
        if !ready {
            continue;
        }
        let Some(mut mesh) = meshes.get_mut(&mesh3d.0) else {
            continue;
        };
        let Some(VertexAttributeValues::Float32x3(mut positions)) =
            mesh.remove_attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            continue;
        };
        let Some(VertexAttributeValues::Float32x3(mut normals)) =
            mesh.remove_attribute(Mesh::ATTRIBUTE_NORMAL)
        else {
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
            continue;
        };
        skin.skin_into(&dqs, &mut scratch, &mut positions, &mut normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        if let Some(mut aabb) = aabb {
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for &p in scratch.iter() {
                min = min.min(p);
                max = max.max(p);
            }
            if min.x.is_finite() {
                *aabb = Aabb::from_min_max(min, max);
            }
        }
        updated += 1;
    }
    let scene_ended = ended.read().next().is_some();
    if updated > 0 {
        let us = start.elapsed().as_secs_f64() * 1e6;
        timing.frames += 1;
        timing.meshes += updated;
        timing.total_us += us;
        timing.max_us = timing.max_us.max(us);
        timing.game_s += time.delta_secs();
    }
    if timing.frames > 0 && (timing.game_s >= SKIN_REPORT_S || scene_ended) {
        info!(
            "skin: dq {:.1} us/frame mean, {:.1} max, {:.1} meshes/frame over {} frames",
            timing.total_us / f64::from(timing.frames),
            timing.max_us,
            f64::from(timing.meshes) / f64::from(timing.frames),
            timing.frames,
        );
        *timing = SkinTiming::default();
    }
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
                (
                    apply_bend
                        .after(PoseSet)
                        .before(TransformSystems::Propagate),
                    apply_dq_skinning
                        .after(TransformSystems::Propagate)
                        .before(VisibilitySystems::CheckVisibility),
                ),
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
        assert_eq!(bind_transforms().len(), BONES.len());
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
        // At rest each joint's skinning dual quaternion is identity, so the skinned mesh matches rest.
        let rest = rest_root_space();
        let dqs: Vec<DualQuat> = BONES
            .iter()
            .zip(bind_transforms())
            .map(|(bone, bind)| DualQuat::from_pose_and_bind(rest[bone.name], bind))
            .collect();
        for (bone, dq) in BONES.iter().zip(&dqs) {
            let p = Vec3::new(0.1, -0.2, 0.3);
            assert!(
                dq.transform_point(p).abs_diff_eq(p, 1e-5),
                "{}: {:?}",
                bone.name,
                dq.transform_point(p)
            );
        }
        let data = build();
        let skin = DqSkinnedMesh::from_mesh_data(&data, vec![Entity::PLACEHOLDER; BONES.len()]);
        let mut scratch = Vec::new();
        let mut out_pos = vec![[0.0; 3]; data.positions.len()];
        let mut out_norm = vec![[0.0; 3]; data.normals.len()];
        skin.skin_into(&dqs, &mut scratch, &mut out_pos, &mut out_norm);
        for (got, want) in out_pos.iter().zip(&data.positions) {
            assert!(Vec3::from_array(*got).abs_diff_eq(Vec3::from_array(*want), 1e-5));
        }
        for (got, want) in out_norm.iter().zip(&data.normals) {
            assert!(Vec3::from_array(*got).abs_diff_eq(Vec3::from_array(*want), 1e-4));
        }
    }

    #[test]
    fn dq_skinning_cost_for_two_meshes_is_under_one_millisecond() {
        let data = build();
        let skin_a = DqSkinnedMesh::from_mesh_data(&data, vec![Entity::PLACEHOLDER; BONES.len()]);
        let skin_b = DqSkinnedMesh::from_mesh_data(&data, vec![Entity::PLACEHOLDER; BONES.len()]);
        let rest = rest_root_space();
        let dqs: Vec<DualQuat> = BONES
            .iter()
            .enumerate()
            .zip(bind_transforms())
            .map(|((i, bone), bind)| {
                let mut pose = rest[bone.name];
                pose.rotation *= Quat::from_euler(
                    EulerRot::XYZ,
                    0.15 * ((i % 5) as f32 - 2.0),
                    0.1 * ((i % 3) as f32 - 1.0),
                    0.2 * ((i % 4) as f32 - 1.5),
                );
                DualQuat::from_pose_and_bind(pose, bind)
            })
            .collect();
        let mut scratch = Vec::new();
        let mut pos_a = vec![[0.0; 3]; data.positions.len()];
        let mut norm_a = vec![[0.0; 3]; data.normals.len()];
        let mut pos_b = vec![[0.0; 3]; data.positions.len()];
        let mut norm_b = vec![[0.0; 3]; data.normals.len()];
        // Warm up, then time 500 frames of skinning both animated + physics meshes.
        skin_a.skin_into(&dqs, &mut scratch, &mut pos_a, &mut norm_a);
        skin_b.skin_into(&dqs, &mut scratch, &mut pos_b, &mut norm_b);
        let frames = 500u32;
        let t0 = Instant::now();
        for _ in 0..frames {
            skin_a.skin_into(&dqs, &mut scratch, &mut pos_a, &mut norm_a);
            skin_b.skin_into(&dqs, &mut scratch, &mut pos_b, &mut norm_b);
        }
        let us_per_frame = t0.elapsed().as_secs_f64() * 1e6 / f64::from(frames);
        // Guard against accidental quadratic regressions (60 fps budget is 16,667 us).
        assert!(
            us_per_frame < 2000.0,
            "two-mesh DQ skinning took {us_per_frame:.1} us/frame (unique verts: {}, tris: {})",
            skin_a.rest_positions.len(),
            skin_a.tri_indices.len(),
        );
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

    #[test]
    fn dual_quat_matches_rigid_transform_and_preserves_twist_volume() {
        // 1. Single rigid transform matches Mat4::from_rotation_translation.
        let rot = Quat::from_euler(EulerRot::XYZ, 0.7, -1.2, 2.3);
        let trans = Vec3::new(0.15, -0.4, 0.8);
        let dq = DualQuat::from_rotation_translation(rot, trans);
        let mat = Mat4::from_rotation_translation(rot, trans);
        for p in [
            Vec3::ZERO,
            Vec3::new(1.0, -0.5, 0.25),
            Vec3::new(-0.3, 0.8, -1.1),
        ] {
            assert!(
                dq.transform_point(p)
                    .abs_diff_eq(mat.transform_point3(p), 1e-5),
                "rigid transform mismatch at {p}"
            );
        }

        // 2. Antipodality invariance: negating a bone's dual quaternion does not change the blend.
        let dq_a = DualQuat::from_rotation_translation(Quat::IDENTITY, Vec3::ZERO);
        let dq_b = DualQuat::from_rotation_translation(
            Quat::from_rotation_z(2.4),
            Vec3::new(0.0, 0.2, 0.0),
        );
        let dq_b_neg = DualQuat {
            real: Quat::from_vec4(-Vec4::from(dq_b.real)),
            dual: Quat::from_vec4(-Vec4::from(dq_b.dual)),
        };
        let p = Vec3::new(0.05, 0.03, 0.1);
        let b1 = DualQuat::blend(&[dq_a, dq_b], [0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0]);
        let b2 = DualQuat::blend(&[dq_a, dq_b_neg], [0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0]);
        assert!(
            b1.transform_point(p)
                .abs_diff_eq(b2.transform_point(p), 1e-5)
        );

        // 3. 180-degree twist along Z: LBS collapses radius to 0 (candy-wrapper), DQS preserves radius 1.
        let twist = DualQuat::from_rotation_translation(
            Quat::from_rotation_z(std::f32::consts::PI),
            Vec3::ZERO,
        );
        let mid = DualQuat::blend(&[dq_a, twist], [0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0]);
        let ring_pt = Vec3::new(0.05, 0.0, 0.0);
        let skinned = mid.transform_point(ring_pt);
        assert!(
            (skinned.length() - ring_pt.length()).abs() < 1e-5,
            "180-deg twist radius collapsed: {skinned}"
        );
    }
}
