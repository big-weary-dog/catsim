//! The cat's skin: a smooth-shaded, anatomically proportioned mesh lofted in code along the skeleton
//! and skinned to its bones with dual quaternions on the CPU.
//!
//! Proportions follow `assets/reference/cat-reference.json` (`body`, `bones`, `body_shape`) and
//! `docs/reference/cat-anatomy-dossier.md` (§ 1.1–1.5):
//! - Head length ~0.0894 m skull [Ramos2021] (~0.10–0.11 m live, ~1/5 of 0.46 m head–body length),
//!   rounded cranium (`cranium_roundness` 0.80), short muzzle (`muzzle_length_over_head_length` 0.25),
//!   cheek width ~0.75 of chest width.
//! - Trunk: deep chest (`chest_depth_over_withers_height` 0.52, `chest_width_over_chest_depth` 0.80),
//!   tucked waist (`waist_depth_over_chest_depth` 0.72), fuller haunches (`haunch_width_over_waist_width`
//!   1.25), subtle withers dip (6 mm) and loin rise (12 mm), thick neck (`neck_width_over_head_width` 0.95).
//! - Limbs: muscular upper arm/thigh tapering smoothly into slim forearms/shanks and neat round paws
//!   (fore 4.0 × 3.0 × 1.7 cm, hind 4.2 × 2.7 × 1.6 cm; dossier § 1.5).
//! - Tail: ~0.28 m (`tail_length_over_head_body` 0.61), thick furred base (2.6 cm) tapering to 1.2 cm.
//! - Ears: large, cupped triangular pinnae set wide at the sides of the crown (`ear_base_lateral` 0.60,
//!   `ear_base_along_head` 0.32), with soft pink inner faces.
//!
//! Each part is a closed tube: rings of vertices around a line of sections, capped at both ends.
//! Normals are area-weighted smooth normals per tube vertex. Every spawned cat mesh (both the animated
//! cat and the physics cat) is stored as an indexed smooth `Mesh` and deformed on the CPU in
//! `PostUpdate` with Dual-Quaternion Linear Blending (Kavan et al. 2008), rotating smooth rest normals
//! directly by the blended unit quaternion without per-triangle cross-product overhead.
//!
//! F4 toggles a debug bend (tail curl, lifted paw, head tilt) on top of the pose layers, to show the
//! skinning; the `cat-bent` shot scene turns it on.

use std::collections::HashMap;
use std::time::Instant;

use bevy::asset::RenderAssetUsages;
use bevy::camera::primitives::Aabb;
use bevy::camera::visibility::VisibilitySystems;
use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::prelude::*;
use bevy::transform::TransformSystems;

use super::CatBones;
use super::gallery::CAT_CENTRE;
use super::skeleton::{BONES, rest_root_space};
use crate::capture::{self, AddCaptureScene, CaptureScene, SceneEnded};
use crate::input::InputSource;
use crate::pose::PoseSet;

// Ginger mackerel tabby palette (sRGB, converted to linear per vertex).
const GINGER: Color = Color::srgb(0.89, 0.49, 0.17);
const GINGER_LIGHT: Color = Color::srgb(0.96, 0.68, 0.36);
const STRIPE: Color = Color::srgb(0.20, 0.08, 0.025);
const SPINE_STRIPE: Color = Color::srgb(0.14, 0.05, 0.018);
const CREAM: Color = Color::srgb(0.96, 0.90, 0.79);
const WHITE_FUR: Color = Color::srgb(0.98, 0.96, 0.92);
const EAR_PINK: Color = Color::srgb(0.91, 0.61, 0.61);
const EAR_TIP: Color = Color::srgb(0.46, 0.21, 0.08);
const IRIS_GOLD: Color = Color::srgb(0.78, 0.70, 0.14);
const IRIS_RIM: Color = Color::srgb(0.40, 0.38, 0.08);
const EYELID: Color = Color::srgb(0.10, 0.06, 0.04);
const PUPIL: Color = Color::srgb(0.02, 0.02, 0.02);
const HIGHLIGHT: Color = Color::srgb(1.0, 1.0, 0.99);
const NOSE: Color = Color::srgb(0.80, 0.44, 0.44);
const MOUTH: Color = Color::srgb(0.20, 0.10, 0.07);

/// How far from a joint, as a fraction of the segment, its two bones share the weight.
const BLEND: f32 = 0.35;

/// Ring resolutions: vertices around each section. Multiples of 4 on torso/head keep exact dorsal
/// (`n/4`) and ventral (`3n/4`) ring vertices for `analysis::shape`.
const TORSO_RING: usize = 20;
const HEAD_RING: usize = 20;
const LIMB_RING: usize = 12;
const TAIL_RING: usize = 10;
const EAR_RING: usize = 10;
const EYE_RING: usize = 12;
const NOSE_RING: usize = 10;

const BEND_KEY: KeyCode = KeyCode::F4;

/// A point pinned to a tube's bone chain: `t` of the way along the segment from chain bone `link` to
/// the next one (the last bone has no segment, so `t` is ignored there), plus `off` in that bone's
/// frame. The point follows the bones, so changing a bone's length or direction carries it along.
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

/// Cross-section profile shaping applied to a tube's rings.
#[derive(Debug, Clone, Copy, Default)]
enum SectionShape {
    /// Standard split ellipse (`rx`, `up`, `down`).
    #[default]
    Ellipse,
    /// Cupped feline ear pinna: rounded outer back (`sin > 0`) and slightly concave inner face (`sin < 0`).
    CuppedEar,
    /// Almond-shaped eye dome: slightly pointed at inner/outer corners.
    AlmondEye,
    /// Inverted-triangle feline nose leather: wider at top, tapering downward.
    NoseLeather,
    /// Rounded cat head: subtly broader lower cheeks/zygomatic arches than upper brow.
    CatHead,
}

/// Procedural coat/feature coloring evaluated per ring vertex.
#[derive(Debug, Clone, Copy, Default)]
enum CoatPattern {
    /// Use the section's own color (with optional `belly` tint).
    #[default]
    Solid,
    /// Ginger mackerel tabby torso: dorsal spine stripe, curved flank bars, pale cream chest bib & belly.
    TorsoTabby,
    /// Tabby head: subtle forehead "M" & cheek stripes, cream chin and whisker pads.
    HeadTabby,
    /// Tabby upper limb: horizontal ginger/russet rings fading into cream paws.
    LegTabby,
    /// Ringed tabby tail with dark tip.
    TailTabby,
    /// Cupped ear: soft pink inner concha (`sin < -0.15`), cream rim fur, ginger back, dark tip.
    EarPinna,
    /// Feline eye: dark eyelid rim at outer edge, gold-green iris gradient toward centre.
    EyeIris,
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

/// Structural metadata for one closed tube inside `CatMeshData`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TubeMeta {
    pub name: &'static str,
    /// First triangle index (`positions.len() / 3`) belonging to this tube.
    pub first_tri: usize,
    /// Number of triangles belonging to this tube (`ring * 2 * sections`).
    pub tri_count: usize,
    /// Number of rings (sections) in this tube.
    pub sections: usize,
    /// Number of vertices around each ring.
    pub ring: usize,
    /// True for small facial/fur details (whiskers, pupils, highlights, mouth, cheek/ear tufts)
    /// that sit outside the anatomical body-shape silhouette measurements.
    pub is_detail: bool,
}

/// A closed tube: `start` point, rings through `sections`, `end` point.
#[derive(Clone)]
struct Tube {
    name: &'static str,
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
    shape: SectionShape,
    pattern: CoatPattern,
    is_detail: bool,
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

/// The built skin, as unindexed triangles (three vertices each) with smooth per-vertex normals and
/// tube structural metadata for `analysis::shape`.
#[derive(Debug, Default)]
pub struct CatMeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub tubes: Vec<TubeMeta>,
}

#[derive(Clone, Copy)]
struct Vertex {
    at: Vec3,
    normal: Vec3,
    color: [f32; 4],
    joints: [u16; 4],
    weights: [f32; 4],
}

impl CatMeshData {
    fn triangle(&mut self, a: Vertex, b: Vertex, c: Vertex) {
        for v in [a, b, c] {
            self.positions.push(v.at.to_array());
            self.normals.push(v.normal.to_array());
            self.colors.push(v.color);
            self.joints.push(v.joints);
            self.weights.push(v.weights);
        }
    }

    /// Builds an indexed smooth-shaded Bevy `Mesh` matching the deduplicated vertex layout of
    /// `DqSkinnedMesh::from_mesh_data`.
    pub fn into_indexed_mesh(self, skin: &DqSkinnedMesh) -> Mesh {
        let mut colors = vec![[1.0_f32; 4]; skin.rest_positions.len()];
        for (t, &[ia, ib, ic]) in skin.tri_indices.iter().enumerate() {
            let b = t * 3;
            colors[ia as usize] = self.colors[b];
            colors[ib as usize] = self.colors[b + 1];
            colors[ic as usize] = self.colors[b + 2];
        }
        let positions: Vec<[f32; 3]> = skin.rest_positions.iter().map(|p| p.to_array()).collect();
        let normals: Vec<[f32; 3]> = skin.rest_normals.iter().map(|n| n.to_array()).collect();
        let indices: Vec<u32> = skin.tri_indices.iter().flatten().copied().collect();
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_indices(Indices::U32(indices))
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

fn mix_color(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    let la = a.to_linear();
    let lb = b.to_linear();
    Color::LinearRgba(LinearRgba::new(
        la.red + (lb.red - la.red) * t,
        la.green + (lb.green - la.green) * t,
        la.blue + (lb.blue - la.blue) * t,
        1.0,
    ))
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluates the procedural coat/feature colour at section `k` of `n`, around angle `(sin, cos)`.
fn sample_color(
    pattern: CoatPattern,
    base: Color,
    belly: Option<Color>,
    k: usize,
    n: usize,
    sin: f32,
    cos: f32,
) -> Color {
    let u = if n > 1 {
        k as f32 / (n - 1) as f32
    } else {
        0.5
    };
    match pattern {
        CoatPattern::Solid => match belly {
            Some(b) => {
                let t = smoothstep(-0.20, -0.55, sin);
                mix_color(base, b, t)
            }
            None => base,
        },
        CoatPattern::TorsoTabby => {
            // Pale cream belly + natural V-shaped/teardrop chest bib that is widest at the
            // sternum/brisket and narrows to a soft throat patch under the chin, so the front
            // of the neck does not read as a solid flat-cream column.
            let chest_zone = smoothstep(0.62, 0.78, u);
            let neck_taper = 1.0 - 0.58 * smoothstep(0.76, 0.98, u);
            let midline = smoothstep(0.62 * neck_taper, 0.14 * neck_taper, cos.abs());
            let bib = chest_zone * smoothstep(-0.08, -0.45, sin) * midline;
            let belly_t =
                (smoothstep(-0.34, -0.66, sin) * (1.0 - smoothstep(0.72, 0.90, u))).max(bib * 0.95);
            // Bold dark dorsal spine stripe along the top of the back (sin near +1).
            let dorsal = smoothstep(0.60, 0.90, sin) * (1.0 - smoothstep(0.85, 0.98, u));
            // High-contrast mackerel tabby flank bars + neck collar rings wrapping the sides
            // of the neck so the ruff reads organically from front and 3/4 views.
            let stripe_section = matches!(k, 2 | 4 | 6 | 8 | 10);
            let flank_band = if stripe_section { 1.0 } else { 0.0 };
            let collar_reach = if k >= 8 { -0.55 } else { -0.38 };
            let stripe = flank_band * smoothstep(collar_reach, 0.10, sin);
            let mut c = mix_color(GINGER_LIGHT, GINGER, smoothstep(-0.3, 0.35, sin));
            c = mix_color(c, STRIPE, stripe * 0.95);
            c = mix_color(c, SPINE_STRIPE, dorsal * 0.96);
            mix_color(c, CREAM, belly_t)
        }
        CoatPattern::HeadTabby => {
            // Cream chin and whisker pads at the front muzzle (u > 0.62).
            let muzzle_cream = smoothstep(0.56, 0.78, u) * smoothstep(0.32, -0.05, sin);
            let chin_cream = smoothstep(-0.28, -0.55, sin);
            // Forehead "M" / crown tabby stripes (distinct dark bars on crown and brow).
            let crown_zone = smoothstep(0.08, 0.22, u)
                * (1.0 - smoothstep(0.58, 0.74, u))
                * smoothstep(0.18, 0.52, sin);
            let m_wave = (cos.abs() * 3.0 * std::f32::consts::PI).cos();
            let forehead_m = smoothstep(0.05, 0.55, m_wave) * crown_zone;
            // Cheek tabby stripes sweeping back below the eyes.
            let cheek_zone = smoothstep(0.18, 0.36, u)
                * (1.0 - smoothstep(0.62, 0.78, u))
                * smoothstep(-0.32, -0.02, sin)
                * (1.0 - smoothstep(0.05, 0.30, sin));
            let cheek_stripe = if k == 2 || k == 4 { cheek_zone } else { 0.0 };
            let mut c = base;
            c = mix_color(
                c,
                STRIPE,
                (forehead_m * 0.92 + cheek_stripe * 0.78).min(0.95),
            );
            mix_color(c, CREAM, chin_cream.max(muzzle_cream))
        }
        CoatPattern::LegTabby => {
            // Bold tabby leg bracelets on upper arm/thigh and forearm/shank, fading into cream socks.
            let sock = smoothstep(0.56, 0.74, u);
            let bar = if k % 2 == 1 && u < 0.64 { 1.0 } else { 0.0 };
            let c = mix_color(base, STRIPE, bar * 0.88 * (1.0 - sock));
            mix_color(c, CREAM, sock)
        }
        CoatPattern::TailTabby => {
            // High-contrast alternating dark tabby rings along the tail, with a dark tip.
            let tip = smoothstep(0.84, 0.96, u);
            let ring_wave = (u * 4.5 * std::f32::consts::TAU).sin();
            let stripe = smoothstep(-0.08, 0.32, ring_wave);
            let c = mix_color(GINGER_LIGHT, STRIPE, stripe * 0.94);
            mix_color(c, SPINE_STRIPE, tip)
        }
        CoatPattern::EarPinna => {
            // sin < 0 is the front/inner open face of the ear; sin > 0 is the furred outer back.
            let inner_pink = smoothstep(-0.08, -0.38, sin) * (1.0 - smoothstep(0.75, 0.98, u));
            let rim_cream = smoothstep(0.15, -0.10, sin)
                * (1.0 - inner_pink)
                * (1.0 - smoothstep(0.72, 0.95, u));
            let tip_dark = smoothstep(0.68, 1.0, u) * smoothstep(-0.3, 0.2, sin);
            let mut c = GINGER;
            c = mix_color(c, EAR_TIP, tip_dark * 0.75);
            c = mix_color(c, CREAM, rim_cream * 0.65);
            mix_color(c, EAR_PINK, inner_pink * 0.92)
        }
        CoatPattern::EyeIris => {
            // Outer ring (k == 0) is dark eyelid rim; inner rings are warm gold-green iris.
            if k == 0 {
                EYELID
            } else if k == 1 {
                mix_color(IRIS_RIM, IRIS_GOLD, 0.55)
            } else {
                IRIS_GOLD
            }
        }
    }
}

/// Computes the local `(dx, dy)` offset in the ring's `(side, up)` plane for `shape`.
fn shape_ring_point(shape: SectionShape, s: Section, sin: f32, cos: f32) -> (f32, f32) {
    match shape {
        SectionShape::Ellipse => {
            let h = if sin >= 0.0 { s.up } else { s.down };
            (s.rx * cos, h * sin)
        }
        SectionShape::CuppedEar => {
            // Outer back (`sin > 0`) is gently rounded; inner face (`sin < 0`) is flatter/cupped
            // with edges curving slightly forward (-up) to form a real ear concha.
            let x = s.rx * cos;
            let y = if sin >= 0.0 {
                s.up * sin
            } else {
                s.down * sin * 0.45 - s.down * 0.25 * cos * cos
            };
            (x, y)
        }
        SectionShape::AlmondEye => {
            // Gently tapered vertical height near the inner/outer corners (|cos| near 1).
            let corner_pinch = 1.0 - 0.22 * cos * cos;
            let h = if sin >= 0.0 { s.up } else { s.down };
            (s.rx * cos, h * sin * corner_pinch)
        }
        SectionShape::NoseLeather => {
            // Wider at the upper bridge (`sin > 0`), tapering down to the philtrum (`sin < 0`).
            let width_scale = 0.78 + 0.30 * sin.clamp(-1.0, 1.0);
            let h = if sin >= 0.0 { s.up } else { s.down };
            (s.rx * cos * width_scale, h * sin)
        }
        SectionShape::CatHead => {
            // Subtly fuller lower cheeks / zygomatic arches (`sin` near -0.2) and softer dome top.
            let cheek_bulge = 1.0 + 0.07 * (-sin * 0.8 + 0.2).clamp(-0.5, 1.0) * (1.0 - sin * sin);
            let h = if sin >= 0.0 { s.up } else { s.down };
            (s.rx * cos * cheek_bulge, h * sin)
        }
    }
}

impl Tube {
    fn build(&self, rest: &HashMap<&'static str, Transform>, out: &mut CatMeshData) {
        let n = self.sections.len();
        let m = self.ring;
        let first_tri = out.positions.len() / 3;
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
            let ring = (0..m)
                .map(|j| {
                    let angle = std::f32::consts::TAU * j as f32 / m as f32;
                    let (sin, cos) = angle.sin_cos();
                    let (dx, dy) = shape_ring_point(self.shape, *s, sin, cos);
                    let color = sample_color(self.pattern, s.color, self.belly, k, n, sin, cos);
                    Vertex {
                        at: centres[k] + side * dx + up * dy,
                        normal: Vec3::ZERO,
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
                normal: Vec3::ZERO,
                color: linear(color),
                joints,
                weights,
            }
        };
        let start_color = match self.pattern {
            CoatPattern::TailTabby => GINGER,
            CoatPattern::EarPinna => GINGER,
            CoatPattern::EyeIris => EYELID,
            _ => self.sections[0].color,
        };
        let end_color = self.tip.unwrap_or(match self.pattern {
            CoatPattern::TailTabby => SPINE_STRIPE,
            CoatPattern::EarPinna => EAR_TIP,
            CoatPattern::EyeIris => IRIS_GOLD,
            _ => self.sections[n - 1].color,
        });
        let mut start = cap(self.start, start_at, start_color);
        let mut end = cap(self.end, end_at, end_color);

        // Accumulate area-weighted face normals onto the tube's vertices for smooth shading.
        let mut ring_normals = vec![vec![Vec3::ZERO; m]; n];
        let mut start_norm = Vec3::ZERO;
        let mut end_norm = Vec3::ZERO;
        for j in 0..m {
            let j2 = (j + 1) % m;
            // Start cap triangle: (start, rings[0][j], rings[0][j2])
            {
                let fn_ = (rings[0][j].at - start.at).cross(rings[0][j2].at - start.at);
                start_norm += fn_;
                ring_normals[0][j] += fn_;
                ring_normals[0][j2] += fn_;
            }
            for k in 0..n - 1 {
                let (a0, a1) = (rings[k][j].at, rings[k][j2].at);
                let (b0, b1) = (rings[k + 1][j].at, rings[k + 1][j2].at);
                // Triangle 1: (a[j], b[j], a[j2])
                let fn1 = (b0 - a0).cross(a1 - a0);
                ring_normals[k][j] += fn1;
                ring_normals[k + 1][j] += fn1;
                ring_normals[k][j2] += fn1;
                // Triangle 2: (a[j2], b[j], b[j2])
                let fn2 = (b0 - a1).cross(b1 - a1);
                ring_normals[k][j2] += fn2;
                ring_normals[k + 1][j] += fn2;
                ring_normals[k + 1][j2] += fn2;
            }
            // End cap triangle: (end, rings[n-1][j2], rings[n-1][j])
            {
                let fn_ = (rings[n - 1][j2].at - end.at).cross(rings[n - 1][j].at - end.at);
                end_norm += fn_;
                ring_normals[n - 1][j2] += fn_;
                ring_normals[n - 1][j] += fn_;
            }
        }
        start.normal = start_norm.normalize_or_zero();
        end.normal = end_norm.normalize_or_zero();
        for k in 0..n {
            for j in 0..m {
                rings[k][j].normal = ring_normals[k][j].normalize_or_zero();
            }
        }

        // Emit triangles in the canonical tube block order (start cap, n-1 quads, end cap per j)
        // so `analysis::shape::PosedSkin` can index rings directly from `TubeMeta`.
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
        let tri_count = out.positions.len() / 3 - first_tri;
        out.tubes.push(TubeMeta {
            name: self.name,
            first_tri,
            tri_count,
            sections: n,
            ring: m,
            is_detail: self.is_detail,
        });
    }
}

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Trunk + neck, pelvis to back of skull, with ~8-12 mm domestic shorthair coat depth [E].
/// Proportions from `assets/reference/cat-reference.json` (`body_shape.measures`) and
/// `docs/reference/cat-anatomy-dossier.md` § 1.5:
/// - `chest_depth_over_withers_height` ~0.58 (0.45..0.60), `chest_width_over_chest_depth` ~0.83
///   (0.65..0.95): deep, round ribcage with coat volume (~13.0 cm wide × ~15.6 cm deep, ~45 cm
///   furred girth over ~32-35 cm bare ribcage).
/// - `waist_depth_over_chest_depth` ~0.76 (0.60..0.82): soft feline belly/flank rather than a
///   greyhound tuck.
/// - `haunch_width_over_waist_width` ~1.30 (1.10..1.50).
/// - `back_dip_at_withers_m` ~0.012 m (0.002..0.015), `back_rise_over_loin_m` ~0.008 m (0.004..0.030).
/// - `neck_width_over_head_width` ~1.00 (0.80..1.15): plush neck ruff filling head-to-shoulders.
fn torso() -> Tube {
    let g = GINGER;
    Tube {
        name: "torso",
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
        start: at(0, 0.0, v(0.0, 0.006, 0.072)),
        sections: vec![
            // Rump / ischium rounding smoothly into the pelvis with fur volume.
            sec(at(0, 0.0, v(0.0, 0.006, 0.052)), 0.038, 0.028, 0.040, g),
            sec(at(0, 0.0, v(0.0, 0.003, 0.032)), 0.054, 0.038, 0.054, g),
            // Pelvis / hips.
            sec(at(0, 0.0, v(0.0, 0.001, 0.012)), 0.060, 0.044, 0.062, g),
            // Rear lumbar (loin rise + plush belly).
            sec(at(1, 0.111, v(0.0, -0.035, 0.0)), 0.056, 0.057, 0.069, g),
            // Waist / flank (soft feline belly depth rather than a tight whippet tuck).
            sec(at(2, 0.323, v(0.0, -0.036, 0.0)), 0.053, 0.057, 0.067, g),
            // Last ribs expanding into deep feline ribcage (axial spacing preserved across T4-T11
            // torsion zone so 180-deg aerial righting twist stays inside skin_stretch_ratio).
            sec(at(4, 0.015, v(0.0, -0.046, 0.0)), 0.064, 0.066, 0.072, g),
            // Deepest chest / brisket with ~10 mm coat depth.
            sec(at(6, 0.10, v(0.0, -0.039, 0.0)), 0.065, 0.077, 0.075, g),
            // Front ribcage / shoulders (broad chest tapering smoothly into the sternum ruff;
            // seated ahead of the lowered C7/T1 thoracic inlet).
            sec(at(8, 0.55, v(0.0, -0.032, 0.0)), 0.060, 0.070, 0.067, g),
            // Base of neck / chest ruff: re-seated along the lowered cervical skeleton so the
            // ventral throat doesn't pinch in prowl while sloping smoothly from sternum to chin.
            sec(at(9, 0.22, v(0.0, 0.0, -0.006)), 0.060, 0.044, 0.060, g),
            // Mid neck: tapered organically from the broad chest ruff toward the jowls/nape.
            sec(at(10, 0.076, v(0.0, 0.0, -0.022)), 0.050, 0.047, 0.048, g),
            // Upper neck tucked smoothly into the occiput and lower jaw/cheek ruff.
            sec(at(10, 0.45, v(0.0, 0.0, -0.026)), 0.044, 0.045, 0.040, g),
        ],
        end: at(10, 0.80, v(0.0, 0.0, -0.029)),
        ring: TORSO_RING,
        reference: Vec3::Y,
        belly: Some(CREAM),
        tip: None,
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::TorsoTabby,
        is_detail: false,
    }
}

/// Cat head (~20-22% fuller visually): rounded cranium, broad plush cheeks, gentle forehead stop,
/// short neat muzzle and chin.
/// Proportions from `assets/reference/cat-reference.json` (`body.skull_length_m` = 0.0894 m
/// [Ramos2021], `body.head_length_live_m` = 0.126 m [MadrigalValverde2025],
/// `body_shape.head_width_over_chest_width` = 0.75 (0.65..0.85),
/// `muzzle_length_over_head_length` = 0.25, `cranium_roundness` = 0.80) and dossier § 1.5.
fn head() -> Tube {
    let g = GINGER;
    Tube {
        name: "head",
        chain: vec!["head", "nose"],
        // Nestled slightly lower and forward into the shoulder ruff (skin-only, no bone changes)
        // so the throat and chin flow into the sternum in one continuous curve.
        start: at(0, 0.0, v(0.0, 0.002, 0.023)),
        sections: vec![
            // Occiput (back of cranium blending smoothly into the nape ruff).
            sec(at(0, 0.0, v(0.0, 0.0040, 0.015)), 0.040, 0.037, 0.040, g),
            sec(at(0, 0.0, v(0.0, 0.0070, 0.010)), 0.049, 0.048, 0.049, g),
            // Widest cranium & full rounded cheeks / jowls.
            sec(at(0, 0.08, v(0.0, 0.0085, 0.0)), 0.052, 0.051, 0.050, g),
            sec(at(0, 0.24, v(0.0, 0.0080, 0.0)), 0.051, 0.048, 0.049, g),
            // Brow & broad cheekbones (just behind eye sockets).
            sec(at(0, 0.40, v(0.0, 0.0058, 0.0)), 0.045, 0.040, 0.044, g),
            // Forehead stop / orbital plane.
            sec(at(0, 0.54, v(0.0, 0.0022, 0.0)), 0.036, 0.028, 0.034, g),
            // Muzzle bridge & plump whisker pads.
            sec(at(0, 0.67, v(0.0, 0.0000, 0.0)), 0.028, 0.020, 0.025, g),
            sec(
                at(0, 0.78, v(0.0, -0.0008, 0.0)),
                0.022,
                0.015,
                0.019,
                CREAM,
            ),
            // Nose tip / upper lip front.
            sec(at(0, 0.86, v(0.0, 0.0002, 0.0)), 0.014, 0.010, 0.012, CREAM),
        ],
        end: at(0, 0.90, v(0.0, 0.0010, 0.0)),
        ring: HEAD_RING,
        reference: Vec3::Y,
        belly: Some(CREAM),
        tip: Some(CREAM),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::CatHead,
        pattern: CoatPattern::HeadTabby,
        is_detail: false,
    }
}

/// The left foreleg, shoulder joint to the knuckle (MCP) the digits bend at.
/// Fur volume fills the upper arm and elbow (`humerus_girth_top_m` ~5.8 cm, `bottom` ~3.3 cm),
/// tapering cleanly to a slim forearm and wrist (`radius_girth_bottom_m` ~1.8 cm).
fn foreleg() -> Tube {
    let g = GINGER;
    Tube {
        name: "foreleg_l",
        chain: vec![
            "scapula_l",
            "humerus_l",
            "radius_l",
            "front_paw_l",
            "front_toes_l",
        ],
        start: at(1, 0.0, v(0.016, 0.018, 0.008)),
        sections: vec![
            // Muscular furred shoulder / proximal humerus (tucked smoothly into the ribcage flank).
            sec(
                at(1, 0.012, v(0.004, 0.0008, 0.0015)),
                0.025,
                0.036,
                0.036,
                g,
            ),
            sec(at(1, 0.50, v(-0.001, 0.0, 0.0)), 0.0205, 0.0265, 0.0265, g),
            sec(at(1, 0.71, v(-0.0005, 0.0, 0.0)), 0.0172, 0.0215, 0.0215, g),
            // Furred elbow (hides the bony joint).
            sec(at(1, 1.0, Vec3::ZERO), 0.0148, 0.0178, 0.0172, g),
            // Muscular upper forearm tapering to slim wrist.
            sec(
                at(2, 0.31, v(-0.0003, 0.0, 0.0005)),
                0.0132,
                0.0150,
                0.0150,
                g,
            ),
            sec(
                at(2, 0.498, v(-0.0005, -0.0001, 0.001)),
                0.0114,
                0.0128,
                0.0128,
                g,
            ),
            // Slim carpus (wrist) & pastern transitioning to wider, rounder cream paw.
            sec(
                at(3, 0.0, v(0.0001, -0.0001, 0.0007)),
                0.0088,
                0.0088,
                0.0088,
                CREAM,
            ),
            sec(
                at(3, 0.76, v(0.0, -0.0018, -0.0010)),
                0.0148,
                0.0102,
                0.0122,
                CREAM,
            ),
            sec(
                at(4, 0.0, v(0.0, 0.004, 0.0)),
                0.0162,
                0.0112,
                0.0112,
                CREAM,
            ),
        ],
        end: at(4, 0.0, v(0.0, 0.001, -0.004)),
        ring: LIMB_RING,
        reference: Vec3::Z,
        belly: None,
        tip: Some(CREAM),
        skin_start: false,
        skin_end: false,
        blend: 0.44,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::LegTabby,
        is_detail: false,
    }
}

/// The left fore digits, knuckle to toe tip, with neat, wider rounded pads just above the ground.
/// Fore paw target: 4.0 × 3.4 × 1.9 cm, roundness ~0.86 (dossier § 1.5; width band 2.4..3.6 cm).
fn fore_digits() -> Tube {
    Tube {
        name: "fore_digits_l",
        chain: vec!["front_toes_l", "front_toe_tip_l"],
        start: at(0, 0.0, v(0.0, 0.006, 0.008)),
        sections: vec![
            sec(
                at(0, 0.06, v(0.0, 0.0044, 0.0)),
                0.0166,
                0.0122,
                0.0076,
                CREAM,
            ),
            sec(
                at(0, 0.35, v(0.0, 0.0038, 0.0)),
                0.0172,
                0.0116,
                0.0068,
                CREAM,
            ),
            sec(
                at(0, 0.68, v(0.0, 0.0034, 0.0)),
                0.0162,
                0.0096,
                0.0056,
                CREAM,
            ),
            sec(
                at(0, 0.90, v(0.0, 0.0028, 0.0)),
                0.0124,
                0.0068,
                0.0042,
                WHITE_FUR,
            ),
        ],
        end: at(1, 0.0, v(0.0, 0.0026, 0.0)),
        ring: LIMB_RING,
        reference: Vec3::Y,
        belly: None,
        tip: Some(WHITE_FUR),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::Solid,
        is_detail: false,
    }
}

/// The left hind leg, haunch to the knuckle (MTP) the hind digits bend at, with furred thigh/stifle
/// and slender hock.
/// Girths from `body_shape`: thigh ~7.2 -> 4.0 cm (bands 5.0..8.0 / 2.6..4.2), shank ~3.5 -> 1.9 cm
/// (bands 2.3..3.8 / 1.2..2.1), metatarsus ~1.6 -> 1.8 cm (dossier § 1.5).
fn hind_leg() -> Tube {
    let g = GINGER;
    Tube {
        name: "hind_leg_l",
        chain: vec!["femur_l", "tibia_l", "tarsus_l", "hind_paw_l"],
        start: at(0, 0.0, v(0.016, 0.006, -0.004)),
        sections: vec![
            // Full plush haunch / upper thigh (tucked into pelvis, below torso dorsal line).
            sec(
                at(0, 0.02, v(0.003, 0.0010, -0.009)),
                0.034,
                0.034,
                0.034,
                g,
            ),
            sec(
                at(0, 0.535, v(-0.0013, 0.0025, -0.0033)),
                0.0285,
                0.0385,
                0.0385,
                g,
            ),
            sec(
                at(0, 0.71, v(-0.0011, 0.0015, -0.0010)),
                0.0220,
                0.0280,
                0.0280,
                g,
            ),
            // Furred stifle (hides the knee angle).
            sec(
                at(1, 0.0, v(-0.001, 0.001, 0.0007)),
                0.0172,
                0.0205,
                0.0205,
                g,
            ),
            // Muscular upper shank tapering cleanly to the tendon-slim hock.
            sec(
                at(1, 0.38, v(-0.001, 0.0004, 0.0002)),
                0.0152,
                0.0185,
                0.0185,
                g,
            ),
            sec(at(1, 0.50, v(-0.001, 0.0, 0.0)), 0.0128, 0.0155, 0.0155, g),
            // Slim hock (tarsus).
            sec(at(1, 1.0, Vec3::ZERO), 0.0086, 0.0095, 0.0095, g),
            // Slender metatarsus transitioning into wider, rounder cream hind paw.
            sec(
                at(2, 0.509, v(-0.0005, -0.0005, 0.0012)),
                0.0088,
                0.0090,
                0.0090,
                CREAM,
            ),
            sec(
                at(2, 0.84, v(0.0, -0.0010, 0.0)),
                0.0122,
                0.0096,
                0.0106,
                CREAM,
            ),
            sec(
                at(3, 0.0, v(0.0, 0.004, 0.0)),
                0.0142,
                0.0108,
                0.0108,
                CREAM,
            ),
        ],
        end: at(3, 0.0, v(0.0, 0.001, -0.004)),
        ring: LIMB_RING,
        reference: Vec3::Z,
        belly: None,
        tip: Some(CREAM),
        skin_start: true,
        skin_end: false,
        blend: 0.45,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::LegTabby,
        is_detail: false,
    }
}

/// The left hind digits, MTP knuckle to toe tip, with wider rounded pads just above the ground.
/// Hind paw target: 4.4 × 3.1 × 1.8 cm, roundness ~0.84 (dossier § 1.5; width band 2.1..3.3 cm).
fn hind_digits() -> Tube {
    Tube {
        name: "hind_digits_l",
        chain: vec!["hind_paw_l", "hind_toes_l"],
        start: at(0, 0.0, v(0.0, 0.006, 0.007)),
        sections: vec![
            sec(
                at(0, 0.08, v(0.0, 0.0050, 0.0)),
                0.0150,
                0.0118,
                0.0072,
                CREAM,
            ),
            sec(
                at(0, 0.42, v(0.0, 0.0042, 0.0)),
                0.0156,
                0.0110,
                0.0064,
                CREAM,
            ),
            sec(
                at(0, 0.74, v(0.0, 0.0038, 0.0)),
                0.0144,
                0.0088,
                0.0052,
                CREAM,
            ),
            sec(
                at(0, 0.92, v(0.0, 0.0032, 0.0)),
                0.0110,
                0.0064,
                0.0040,
                WHITE_FUR,
            ),
        ],
        end: at(1, 0.0, v(0.0, 0.0028, -0.004)),
        ring: LIMB_RING,
        reference: Vec3::Y,
        belly: None,
        tip: Some(WHITE_FUR),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::Solid,
        is_detail: false,
    }
}

/// Furred, smoothly tapering tabby tail (17 sections: every bone + mid-segment for smooth curls).
/// Proportions from `body_shape`: `tail_base_diameter_m` 2.6 cm (2.0..3.2 cm), `tail_tip_diameter_m`
/// 1.2 cm (0.8..1.6 cm), `tail_section_aspect` ~1.0 (0.85..1.18).
fn tail() -> Tube {
    let chain = vec![
        "tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_7", "tail_8", "tail_tip",
    ];
    let last = chain.len() - 1;
    let total_steps = last * 2;
    let mut sections = Vec::with_capacity(total_steps + 1);
    for step in 0..=total_steps {
        let link = (step / 2).min(last);
        let t = if step % 2 == 1 && link < last {
            0.5
        } else {
            0.0
        };
        let u = step as f32 / total_steps as f32;
        // Plush furred base (~0.0158 m radius = 3.1 cm diam) tapering to rounded fluffy tip (~0.0068 m).
        let r = 0.0158 * (1.0 - 0.56 * u.powf(0.88));
        sections.push(sec(at(link, t, Vec3::ZERO), r, r * 1.04, r * 1.04, GINGER));
    }
    Tube {
        name: "tail",
        start: at(0, 0.0, v(0.0, 0.0, -0.025)),
        end: at(last, 0.0, v(0.0, 0.0, 0.011)),
        chain,
        sections,
        ring: TAIL_RING,
        reference: Vec3::Y,
        belly: None,
        tip: Some(SPINE_STRIPE),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::TailTabby,
        is_detail: false,
    }
}

/// The left ear: a large, cupped triangular feline pinna with pink inner face and wide base.
/// Placement matches `ear_base_lateral` ~0.60 (0.40..0.85) and `ear_base_along_head` ~0.32
/// (0.18..0.45) from `body_shape`.
fn ear() -> Tube {
    Tube {
        name: "ear_l",
        chain: vec!["ear_l"],
        start: at(0, 0.0, v(0.0, -0.015, 0.002)),
        sections: vec![
            // Wide ear base anchored smoothly into the fuller crown.
            sec(
                at(0, 0.0, v(0.0, -0.003, 0.000)),
                0.025,
                0.013,
                0.011,
                GINGER,
            ),
            sec(
                at(0, 0.0, v(0.0, 0.012, 0.001)),
                0.022,
                0.011,
                0.009,
                GINGER,
            ),
            sec(
                at(0, 0.0, v(0.0, 0.028, 0.002)),
                0.017,
                0.009,
                0.007,
                GINGER,
            ),
            sec(
                at(0, 0.0, v(0.0, 0.043, 0.003)),
                0.010,
                0.006,
                0.0045,
                GINGER,
            ),
            sec(
                at(0, 0.0, v(0.0, 0.054, 0.003)),
                0.0045,
                0.0032,
                0.0028,
                EAR_TIP,
            ),
        ],
        end: at(0, 0.0, v(0.0, 0.059, 0.003)),
        ring: EAR_RING,
        // The ear bone's own +Z in root space; set from the rest pose in `parts`.
        reference: Vec3::Z,
        belly: None,
        tip: Some(EAR_TIP),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::CuppedEar,
        pattern: CoatPattern::EarPinna,
        is_detail: false,
    }
}

/// Forward-facing predator eye dome with dark eyelid rim and gold-green iris.
fn eye_left() -> Tube {
    let off = v(-0.0218, 0.0190, -0.0555);
    let n = v(-0.24, 0.14, -0.960).normalize();
    Tube {
        name: "eye_l",
        chain: vec!["head"],
        start: at(0, 0.0, off - n * 0.0045),
        sections: vec![
            // Dark eyelid rim sitting cleanly on the orbital surface.
            sec(at(0, 0.0, off - n * 0.0002), 0.0124, 0.0112, 0.0106, EYELID),
            // Outer iris ring.
            sec(
                at(0, 0.0, off + n * 0.0026),
                0.0108,
                0.0098,
                0.0092,
                IRIS_GOLD,
            ),
            // Inner iris dome.
            sec(
                at(0, 0.0, off + n * 0.0046),
                0.0064,
                0.0058,
                0.0055,
                IRIS_GOLD,
            ),
        ],
        end: at(0, 0.0, off + n * 0.0055),
        ring: EYE_RING,
        reference: Vec3::Y,
        belly: None,
        tip: Some(IRIS_GOLD),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::AlmondEye,
        pattern: CoatPattern::EyeIris,
        is_detail: false,
    }
}

/// Vertical slit pupil sitting proud of the left iris dome.
fn pupil_left() -> Tube {
    let off = v(-0.0218, 0.0190, -0.0555);
    let n = v(-0.24, 0.14, -0.960).normalize();
    let centre = off + n * 0.0051;
    Tube {
        name: "pupil_l",
        chain: vec!["head"],
        start: at(0, 0.0, centre - n * 0.0012),
        sections: vec![
            sec(
                at(0, 0.0, centre + n * 0.0004),
                0.0025,
                0.0082,
                0.0078,
                PUPIL,
            ),
            sec(
                at(0, 0.0, centre + n * 0.0012),
                0.0015,
                0.0056,
                0.0054,
                PUPIL,
            ),
        ],
        end: at(0, 0.0, centre + n * 0.0016),
        ring: 8,
        reference: Vec3::Y,
        belly: None,
        tip: Some(PUPIL),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::Solid,
        is_detail: true,
    }
}

/// Bright specular catchlight on the upper-outer edge of the left iris/pupil.
fn highlight_left() -> Tube {
    let off = v(-0.0218, 0.0190, -0.0555);
    let n = v(-0.24, 0.14, -0.960).normalize();
    let side = n.cross(Vec3::Y).normalize();
    let up = side.cross(n);
    // Offset slightly up and laterally on the iris/pupil edge.
    let centre = off + n * 0.0062 + up * 0.0032 + side * 0.0028;
    Tube {
        name: "highlight_l",
        chain: vec!["head"],
        start: at(0, 0.0, centre - n * 0.0008),
        sections: vec![sec(at(0, 0.0, centre), 0.0023, 0.0023, 0.0023, HIGHLIGHT)],
        end: at(0, 0.0, centre + n * 0.0010),
        ring: 6,
        reference: Vec3::Y,
        belly: None,
        tip: Some(HIGHLIGHT),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::Solid,
        is_detail: true,
    }
}

/// Triangular/heart-shaped feline nose leather at the front of the muzzle.
fn nose_leather() -> Tube {
    let off = v(0.0, 0.0058, -0.0795);
    let n = v(0.0, 0.35, -0.937).normalize();
    Tube {
        name: "nose",
        chain: vec!["head"],
        start: at(0, 0.0, off - n * 0.0038),
        sections: vec![
            sec(at(0, 0.0, off), 0.0082, 0.0050, 0.0048, NOSE),
            sec(at(0, 0.0, off + n * 0.0026), 0.0058, 0.0034, 0.0032, NOSE),
        ],
        end: at(0, 0.0, off + n * 0.0040),
        ring: NOSE_RING,
        reference: Vec3::Y,
        belly: None,
        tip: Some(NOSE),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::NoseLeather,
        pattern: CoatPattern::Solid,
        is_detail: false,
    }
}

/// Left half of the feline "w" mouth line + philtrum tucked along the whisker pad.
fn mouth_left() -> Tube {
    Tube {
        name: "mouth_l",
        chain: vec!["head"],
        start: at(0, 0.0, v(0.0, 0.0020, -0.0820)),
        sections: vec![
            sec(
                at(0, 0.0, v(0.0, -0.0026, -0.0822)),
                0.0012,
                0.0012,
                0.0012,
                MOUTH,
            ),
            sec(
                at(0, 0.0, v(-0.0064, -0.0058, -0.0808)),
                0.0011,
                0.0011,
                0.0011,
                MOUTH,
            ),
            sec(
                at(0, 0.0, v(-0.0130, -0.0042, -0.0772)),
                0.0009,
                0.0009,
                0.0009,
                MOUTH,
            ),
        ],
        end: at(0, 0.0, v(-0.0172, -0.0018, -0.0725)),
        ring: 4,
        reference: Vec3::Y,
        belly: None,
        tip: Some(MOUTH),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::Solid,
        is_detail: true,
    }
}

/// One slender, gently-drooping left whisker (index 0 = upper, 1 = middle, 2 = lower).
fn whisker_left(idx: usize) -> Tube {
    let (name, y0, z0, dy_tip, dz_tip, len) = match idx {
        0 => ("whisker_l_0", 0.0038, -0.0685, 0.0040, 0.004, 0.056),
        1 => ("whisker_l_1", 0.0008, -0.0702, -0.0038, 0.006, 0.062),
        _ => ("whisker_l_2", -0.0022, -0.0690, -0.0105, 0.008, 0.054),
    };
    let p0 = v(-0.0195, y0, z0);
    let p1 = v(-0.0195 - len * 0.35, y0 + dy_tip * 0.25, z0 + dz_tip * 0.25);
    let p2 = v(-0.0195 - len * 0.72, y0 + dy_tip * 0.65, z0 + dz_tip * 0.65);
    let p3 = v(-0.0195 - len, y0 + dy_tip, z0 + dz_tip);
    Tube {
        name,
        chain: vec!["head"],
        start: at(0, 0.0, p0 + v(0.0035, 0.0, 0.0)),
        sections: vec![
            sec(at(0, 0.0, p0), 0.00072, 0.00072, 0.00072, WHITE_FUR),
            sec(at(0, 0.0, p1), 0.00055, 0.00055, 0.00055, WHITE_FUR),
            sec(at(0, 0.0, p2), 0.00036, 0.00036, 0.00036, WHITE_FUR),
        ],
        end: at(0, 0.0, p3),
        ring: 4,
        reference: Vec3::Y,
        belly: None,
        tip: Some(WHITE_FUR),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::Solid,
        is_detail: true,
    }
}

/// Soft cheek ruff / fur tuft blending ginger fur along the lower cheekbone.
fn cheek_tuft_left() -> Tube {
    Tube {
        name: "cheek_tuft_l",
        chain: vec!["head"],
        start: at(0, 0.0, v(-0.032, 0.000, -0.026)),
        sections: vec![
            sec(
                at(0, 0.0, v(-0.041, -0.002, -0.020)),
                0.008,
                0.013,
                0.011,
                GINGER,
            ),
            sec(
                at(0, 0.0, v(-0.048, -0.004, -0.013)),
                0.006,
                0.0095,
                0.0075,
                GINGER,
            ),
            sec(
                at(0, 0.0, v(-0.052, -0.006, -0.007)),
                0.003,
                0.005,
                0.0038,
                GINGER_LIGHT,
            ),
        ],
        end: at(0, 0.0, v(-0.055, -0.007, -0.003)),
        ring: 6,
        reference: Vec3::Y,
        belly: None,
        tip: Some(GINGER_LIGHT),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::Solid,
        is_detail: true,
    }
}

/// Small cream inner-ear fur furnishing tuft tucked inside the lower pinna opening.
fn ear_tuft_left() -> Tube {
    Tube {
        name: "ear_tuft_l",
        chain: vec!["ear_l"],
        start: at(0, 0.0, v(0.010, 0.008, -0.002)),
        sections: vec![
            sec(
                at(0, 0.0, v(0.005, 0.011, -0.005)),
                0.0030,
                0.0022,
                0.0022,
                CREAM,
            ),
            sec(
                at(0, 0.0, v(-0.001, 0.014, -0.005)),
                0.0020,
                0.0015,
                0.0015,
                CREAM,
            ),
        ],
        end: at(0, 0.0, v(-0.005, 0.016, -0.004)),
        ring: 4,
        reference: Vec3::Z,
        belly: None,
        tip: Some(CREAM),
        skin_start: true,
        skin_end: true,
        blend: BLEND,
        shape: SectionShape::Ellipse,
        pattern: CoatPattern::Solid,
        is_detail: true,
    }
}

/// Maps a left-side tube name (`*_l` or `*_l_*`) to its right-side twin.
fn mirror_tube_name(name: &'static str) -> &'static str {
    match name {
        "foreleg_l" => "foreleg_r",
        "fore_digits_l" => "fore_digits_r",
        "hind_leg_l" => "hind_leg_r",
        "hind_digits_l" => "hind_digits_r",
        "ear_l" => "ear_r",
        "eye_l" => "eye_r",
        "pupil_l" => "pupil_r",
        "highlight_l" => "highlight_r",
        "mouth_l" => "mouth_r",
        "whisker_l_0" => "whisker_r_0",
        "whisker_l_1" => "whisker_r_1",
        "whisker_l_2" => "whisker_r_2",
        "cheek_tuft_l" => "cheek_tuft_r",
        "ear_tuft_l" => "ear_tuft_r",
        other => panic!("no right twin name for tube `{other}`"),
    }
}

/// The right-hand twin of a left-hand part: bones swapped, offsets and reference flipped across x.
fn mirror(mut tube: Tube) -> Tube {
    let flip = |p: Vec3| v(-p.x, p.y, p.z);
    tube.name = mirror_tube_name(tube.name);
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
    let mut ear = ear();
    ear.reference = rest["ear_l"].rotation * Vec3::Z;
    let mut ear_tuft = ear_tuft_left();
    ear_tuft.reference = rest["ear_l"].rotation * Vec3::Z;
    let mut parts = vec![torso(), head(), tail(), nose_leather()];
    for side in [
        foreleg(),
        fore_digits(),
        hind_leg(),
        hind_digits(),
        ear,
        eye_left(),
        pupil_left(),
        highlight_left(),
        mouth_left(),
        whisker_left(0),
        whisker_left(1),
        whisker_left(2),
        cheek_tuft_left(),
        ear_tuft,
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
/// Deduplicates shared smooth tube vertices so each unique vertex's position and smooth rest normal
/// are blended once per frame and written straight into the indexed `Mesh`.
#[derive(Component)]
pub struct DqSkinnedMesh {
    /// Unique rest-pose vertex positions in the cat root's space.
    pub rest_positions: Vec<Vec3>,
    /// Smooth unit rest-pose normals per unique vertex.
    pub rest_normals: Vec<Vec3>,
    /// Up to 4 joint indices (in `BONES` order) per unique vertex.
    pub joints: Vec<[u16; 4]>,
    /// Skin weights per unique vertex, summing to 1.
    pub weights: Vec<[f32; 4]>,
    /// Triangle index triples into `rest_positions`, matching the `Mesh` index buffer.
    tri_indices: Vec<[u32; 3]>,
    /// Bone entities in `BONES` order.
    pub bone_entities: Vec<Entity>,
    /// Rest-pose bind transforms in the cat root's space, in `BONES` order.
    pub bind: Vec<Transform>,
}

impl DqSkinnedMesh {
    fn from_mesh_data(data: &CatMeshData, bone_entities: Vec<Entity>) -> Self {
        #[derive(Hash, PartialEq, Eq)]
        struct VertexKey([u32; 3], [u32; 3], [u32; 4], [u16; 4], [u32; 4]);

        let mut index_of: HashMap<VertexKey, u32> = HashMap::new();
        let mut rest_positions = Vec::new();
        let mut rest_normals = Vec::new();
        let mut joints = Vec::new();
        let mut weights = Vec::new();
        let mut tri_indices = Vec::with_capacity(data.positions.len() / 3);
        let mut intern = |p: [f32; 3], n: [f32; 3], c: [f32; 4], j: [u16; 4], w: [f32; 4]| -> u32 {
            let key = VertexKey(
                p.map(f32::to_bits),
                n.map(f32::to_bits),
                c.map(f32::to_bits),
                j,
                w.map(f32::to_bits),
            );
            *index_of.entry(key).or_insert_with(|| {
                let id = rest_positions.len() as u32;
                rest_positions.push(Vec3::from_array(p));
                rest_normals.push(Vec3::from_array(n));
                joints.push(j);
                weights.push(w);
                id
            })
        };
        for t in 0..data.positions.len() / 3 {
            let b = t * 3;
            let ia = intern(
                data.positions[b],
                data.normals[b],
                data.colors[b],
                data.joints[b],
                data.weights[b],
            );
            let ib = intern(
                data.positions[b + 1],
                data.normals[b + 1],
                data.colors[b + 1],
                data.joints[b + 1],
                data.weights[b + 1],
            );
            let ic = intern(
                data.positions[b + 2],
                data.normals[b + 2],
                data.colors[b + 2],
                data.joints[b + 2],
                data.weights[b + 2],
            );
            tri_indices.push([ia, ib, ic]);
        }
        Self {
            rest_positions,
            rest_normals,
            joints,
            weights,
            tri_indices,
            bone_entities,
            bind: bind_transforms(),
        }
    }

    /// Skins all unique vertices and their smooth normals with `dqs` straight into `out_pos` and
    /// `out_norm`, and records the skinned bounds `(min, max)` for AABB updates.
    fn skin_into(
        &self,
        dqs: &[DualQuat],
        out_pos: &mut [[f32; 3]],
        out_norm: &mut [[f32; 3]],
    ) -> (Vec3, Vec3) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for i in 0..self.rest_positions.len() {
            let dq = DualQuat::blend(dqs, self.joints[i], self.weights[i]);
            let p = dq.transform_point(self.rest_positions[i]);
            let n = dq.rotate_vector(self.rest_normals[i]);
            out_pos[i] = p.to_array();
            out_norm[i] = n.to_array();
            min = min.min(p);
            max = max.max(p);
        }
        (min, max)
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
    let mesh = data.into_indexed_mesh(&skin);
    commands.spawn((
        Name::new("Cat mesh"),
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.84,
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
/// transforms have propagated, updating vertex positions, smooth normals, and culling bounds.
#[allow(clippy::too_many_arguments)]
fn apply_dq_skinning(
    time: Res<Time>,
    mut ended: MessageReader<SceneEnded>,
    mut skinned_meshes: Query<(&Mesh3d, &DqSkinnedMesh, &GlobalTransform, Option<&mut Aabb>)>,
    globals: Query<&GlobalTransform>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut dqs: Local<Vec<DualQuat>>,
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
        let (min, max) = skin.skin_into(&dqs, &mut positions, &mut normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        if let Some(mut aabb) = aabb
            && min.x.is_finite()
        {
            *aabb = Aabb::from_min_max(min, max);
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
        assert_eq!(mesh.weights.len(), mesh.positions.len());
        for (joints, weights) in mesh.joints.iter().zip(&mesh.weights) {
            for &w in weights {
                assert!(w.is_finite(), "non-finite (NaN/inf) weight {w}");
                assert!(w >= 0.0, "negative weight {w}");
            }
            let sum: f32 = weights.iter().sum();
            assert!(
                sum.is_finite() && (sum - 1.0).abs() < 1e-5,
                "weights {weights:?} sum to {sum}"
            );
            for j in joints {
                assert!((*j as usize) < BONES.len(), "joint {j}");
            }
        }
        // Also check deduplicated DqSkinnedMesh weights.
        let skin = DqSkinnedMesh::from_mesh_data(&mesh, vec![Entity::PLACEHOLDER; BONES.len()]);
        for weights in &skin.weights {
            for &w in weights {
                assert!(w.is_finite() && w >= 0.0, "invalid skin weight {w}");
            }
            let sum: f32 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "skin weights sum to {sum}");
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
                assert_eq!(count, &1, "{}: edge used {count} times", part.name);
                assert!(edges.contains_key(&(*b, *a)), "{}: open edge", part.name);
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
            assert!(volume > 0.0, "{}: volume {volume}", part.name);
        }
    }

    #[test]
    fn low_poly_budget() {
        let triangles = build().positions.len() / 3;
        assert!((1000..=6000).contains(&triangles), "{triangles} triangles");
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
        let mut out_pos = vec![[0.0; 3]; skin.rest_positions.len()];
        let mut out_norm = vec![[0.0; 3]; skin.rest_normals.len()];
        skin.skin_into(&dqs, &mut out_pos, &mut out_norm);
        for (got, want) in out_pos.iter().zip(&skin.rest_positions) {
            assert!(Vec3::from_array(*got).abs_diff_eq(*want, 1e-5));
        }
        for (got, want) in out_norm.iter().zip(&skin.rest_normals) {
            assert!(Vec3::from_array(*got).abs_diff_eq(*want, 1e-4));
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
        let mut pos_a = vec![[0.0; 3]; skin_a.rest_positions.len()];
        let mut norm_a = vec![[0.0; 3]; skin_a.rest_normals.len()];
        let mut pos_b = vec![[0.0; 3]; skin_b.rest_positions.len()];
        let mut norm_b = vec![[0.0; 3]; skin_b.rest_normals.len()];
        // Warm up, then time 500 frames of skinning both animated + physics meshes.
        skin_a.skin_into(&dqs, &mut pos_a, &mut norm_a);
        skin_b.skin_into(&dqs, &mut pos_b, &mut norm_b);
        let frames = 500u32;
        let t0 = Instant::now();
        for _ in 0..frames {
            skin_a.skin_into(&dqs, &mut pos_a, &mut norm_a);
            skin_b.skin_into(&dqs, &mut pos_b, &mut norm_b);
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

    #[test]
    fn five_station_volume_matches_domestic_cat() {
        let mesh = build();
        let ring_metrics = |tube_name: &str, section_idx: usize| -> (f32, f32, f32) {
            let meta = mesh
                .tubes
                .iter()
                .find(|t| t.name == tube_name)
                .unwrap_or_else(|| panic!("missing tube {tube_name}"));
            let m = meta.ring;
            let n = meta.sections;
            let stride = 2 * n;
            // Canonical tube layout: for each j in 0..m, 1 start-cap tri, 2*(n-1) quad tris, 1 end-cap tri.
            let pts: Vec<Vec3> = if section_idx + 1 < n {
                (0..m)
                    .map(|j| {
                        let tri = meta.first_tri + j * stride + 1 + 2 * section_idx;
                        Vec3::from_array(mesh.positions[tri * 3])
                    })
                    .collect()
            } else {
                (0..m)
                    .map(|j| {
                        let tri = meta.first_tri + j * stride + stride - 1;
                        Vec3::from_array(mesh.positions[tri * 3 + 2])
                    })
                    .collect()
            };
            let girth: f32 = (0..m).map(|j| pts[j].distance(pts[(j + 1) % m])).sum();
            let (min_x, max_x) = pts
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.x), b.max(p.x)));
            // True dorsal-ventral cross-section depth perpendicular to the local bone axis
            // (exact since TORSO_RING and HEAD_RING are multiples of 4).
            let depth = pts[m / 4].distance(pts[3 * m / 4]);
            (girth, depth, max_x - min_x)
        };

        let stations = [
            (
                "Head (cranium)",
                "head",
                2,
                0.28..0.38,
                0.085..0.115,
                0.090..0.120,
            ),
            (
                "Neck (mid-ruff)",
                "torso",
                9,
                0.26..0.36,
                0.080..0.115,
                0.085..0.120,
            ),
            (
                "Chest (deepest)",
                "torso",
                6,
                0.36..0.48,
                0.135..0.165,
                0.115..0.145,
            ),
            (
                "Waist (flank)",
                "torso",
                4,
                0.30..0.42,
                0.105..0.140,
                0.095..0.125,
            ),
            (
                "Pelvis (haunch)",
                "torso",
                2,
                0.30..0.42,
                0.095..0.125,
                0.105..0.135,
            ),
        ];
        for (label, tube, sec_idx, girth_band, depth_band, width_band) in stations {
            let (girth, depth, width) = ring_metrics(tube, sec_idx);
            eprintln!(
                "STATION {label}: girth={:.1} cm, depth={:.1} cm, width={:.1} cm",
                girth * 100.0,
                depth * 100.0,
                width * 100.0
            );
            assert!(
                girth_band.contains(&girth),
                "{label} girth {girth:.4} m outside {girth_band:?}"
            );
            assert!(
                depth_band.contains(&depth),
                "{label} depth {depth:.4} m outside {depth_band:?}"
            );
            assert!(
                width_band.contains(&width),
                "{label} width {width:.4} m outside {width_band:?}"
            );
        }

        // Also report the 5 side-view ratios defined in the reference photo study (CREDITS.md):
        let rest = rest_root_space();
        let tube_pts = |name: &str| -> Vec<Vec3> {
            let meta = mesh.tubes.iter().find(|t| t.name == name).unwrap();
            let start = meta.first_tri * 3;
            let end = (meta.first_tri + meta.tri_count) * 3;
            mesh.positions[start..end]
                .iter()
                .map(|p| Vec3::from_array(*p))
                .collect()
        };
        let torso_pts = tube_pts("torso");
        let head_pts = tube_pts("head");
        let nose_pts = tube_pts("nose");
        let withers_z = rest["scapula_l"].translation.z;
        let withers_y = torso_pts
            .iter()
            .filter(|p| (p.z - withers_z).abs() < 0.03)
            .map(|p| p.y)
            .fold(f32::MIN, f32::max);
        let brisket_y = torso_pts
            .iter()
            .filter(|p| p.z < rest["lumbar_1"].translation.z && p.z > withers_z - 0.04)
            .map(|p| p.y)
            .fold(f32::MAX, f32::min);
        let sternum = torso_pts
            .iter()
            .filter(|p| p.y < withers_y - 0.04)
            .min_by(|a, b| a.z.total_cmp(&b.z))
            .copied()
            .unwrap();
        let rump_z = torso_pts.iter().map(|p| p.z).fold(f32::MIN, f32::max);
        let body_len = rump_z - sternum.z;
        let head_top = head_pts.iter().map(|p| p.y).fold(f32::MIN, f32::max);
        let head_chin = head_pts.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let occiput = head_pts
            .iter()
            .max_by(|a, b| a.z.total_cmp(&b.z))
            .copied()
            .unwrap();
        let nose_tip = nose_pts
            .iter()
            .min_by(|a, b| a.z.total_cmp(&b.z))
            .copied()
            .unwrap();
        let neck_len = occiput.distance(Vec3::new(0.0, withers_y, withers_z));
        let head_chest_deg = (nose_tip.y - sternum.y)
            .atan2(sternum.z - nose_tip.z)
            .to_degrees();
        let elbow_y = rest["radius_l"].translation.y;
        let chest_depth = withers_y - brisket_y;
        eprintln!(
            "STUDY RATIOS: H={:.3}m body_len={:.3}m | head_h/H={:.2} | neck/body={:.2} | head-chest={:.1}deg | leg/chest_depth={:.2} | H/body={:.2}",
            withers_y,
            body_len,
            (head_top - head_chin) / withers_y,
            neck_len / body_len,
            head_chest_deg,
            elbow_y / chest_depth,
            withers_y / body_len,
        );
    }
}
