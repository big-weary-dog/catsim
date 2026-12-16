//! The skin's shape against `body_shape` in the reference (`crate::reference`): every measure there,
//! taken on `mesh::build()` at the rest pose. The skin is sliced by planes across the trunk, neck, head,
//! tail and each limb (keeping only the triangles that a region's bones weigh most on), and its paws are
//! outlined from above. Each measure has a test asserting it is inside its band; the proportions sheet
//! draws them.

use std::collections::{BTreeMap, HashMap};

use bevy::prelude::*;

use crate::cat::mesh::{self, CatMeshData};
use crate::cat::skeleton::{BONES, SPINE, rest_root_space};

/// The trunk's bones: the pelvis and the spine to the chest.
fn trunk() -> Vec<&'static str> {
    let mut bones = vec!["pelvis"];
    bones.extend(SPINE);
    bones
}
const NECK: [&str; 4] = ["thoracic_4", "chest", "neck_1", "neck_2"];
const HEAD: [&str; 3] = ["head", "nose", "jaw"];
const TAIL: [&str; 9] = [
    "tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_7", "tail_8", "tail_tip",
];
const FORE: [&str; 6] = [
    "scapula_l",
    "humerus_l",
    "radius_l",
    "front_paw_l",
    "front_toes_l",
    "front_toe_tip_l",
];
const HIND: [&str; 5] = [
    "femur_l",
    "tibia_l",
    "tarsus_l",
    "hind_paw_l",
    "hind_toes_l",
];
/// The paws are the leg's skin below this height, m.
const PAW_TOP: f32 = 0.025;
/// Limb, neck and tail sections keep only cut points this close to the station, so the plane cannot
/// also cut another stretch of the same tube, m.
const LIMB_REACH: f32 = 0.05;
const NECK_REACH: f32 = 0.08;
const TAIL_REACH: f32 = 0.04;

/// The skin as triangles, each with the bone that weighs most on it, and the rest skeleton.
pub struct Skin {
    tris: Vec<([Vec3; 3], &'static str)>,
    rest: HashMap<&'static str, Transform>,
}

impl Skin {
    /// The shipped skin at the rest pose.
    pub fn rest() -> Self {
        Self::new(&mesh::build())
    }

    pub fn new(mesh: &CatMeshData) -> Self {
        let tris = mesh
            .positions
            .chunks(3)
            .zip(mesh.joints.chunks(3).zip(mesh.weights.chunks(3)))
            .map(|(p, (joints, weights))| {
                let mut sum: HashMap<u16, f32> = HashMap::new();
                for (j, w) in joints.iter().zip(weights) {
                    for k in 0..4 {
                        *sum.entry(j[k]).or_default() += w[k];
                    }
                }
                let (bone, _) = sum
                    .into_iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .expect("a triangle has weights");
                (
                    [p[0], p[1], p[2]].map(Vec3::from_array),
                    BONES[bone as usize].name,
                )
            })
            .collect();
        Self {
            tris,
            rest: rest_root_space(),
        }
    }

    fn joint(&self, name: &str) -> Vec3 {
        self.rest[name].translation
    }

    /// Every triangle, for drawing the outlines.
    pub fn triangles(&self) -> impl Iterator<Item = &[Vec3; 3]> {
        self.tris.iter().map(|(t, _)| t)
    }

    /// What the outlines are scaled by: the nose tip's and the tail root's Z, and the withers' height
    /// over the ground, m.
    pub fn frame(&self) -> (f32, f32, f32) {
        let nose = extent(&self.points(&HEAD), Vec3::Z).0;
        (
            nose,
            self.joint("tail_1").z,
            self.back_at(self.joint("scapula_l").z),
        )
    }

    /// The vertices of the triangles of `bones`.
    fn points(&self, bones: &[&str]) -> Vec<Vec3> {
        self.tris
            .iter()
            .filter(|(_, b)| bones.contains(b))
            .flat_map(|(t, _)| *t)
            .collect()
    }

    /// Where the plane through `at` with `normal` cuts the triangles of `bones`, within `reach` of `at`.
    fn slice(&self, at: Vec3, normal: Vec3, bones: &[&str], reach: f32) -> Vec<Vec3> {
        let mut out = Vec::new();
        for (tri, bone) in &self.tris {
            if !bones.contains(bone) {
                continue;
            }
            let d = tri.map(|p| (p - at).dot(normal));
            for i in 0..3 {
                let j = (i + 1) % 3;
                if (d[i] > 0.0) != (d[j] > 0.0) {
                    let p = tri[i].lerp(tri[j], d[i] / (d[i] - d[j]));
                    if p.distance(at) <= reach {
                        out.push(p);
                    }
                }
            }
        }
        out
    }
}

/// The lowest and highest of `points` along `axis`; NaN when there are none.
fn extent(points: &[Vec3], axis: Vec3) -> (f32, f32) {
    if points.is_empty() {
        return (f32::NAN, f32::NAN);
    }
    points.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
        let v = p.dot(axis);
        (lo.min(v), hi.max(v))
    })
}

fn span(points: &[Vec3], axis: Vec3) -> f32 {
    let (lo, hi) = extent(points, axis);
    hi - lo
}

/// `n + 1` evenly spaced values from `a` to `b`.
fn steps(a: f32, b: f32, n: usize) -> impl Iterator<Item = f32> {
    (0..=n).map(move |i| a + (b - a) * i as f32 / n as f32)
}

/// Area of the convex hull of `points` (x, y), by the monotone chain.
fn hull_area(mut points: Vec<Vec2>) -> f32 {
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a - o).perp_dot(b - o);
    let mut hull: Vec<Vec2> = Vec::new();
    for pass in 0..2 {
        let start = hull.len();
        for &p in &points {
            while hull.len() >= start + 2
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
        if pass == 0 {
            points.reverse();
        }
    }
    let n = hull.len();
    (0..n)
        .map(|i| hull[i].perp_dot(hull[(i + 1) % n]))
        .sum::<f32>()
        .abs()
        / 2.0
}

/// A trunk section across the body at `z`: depth and width.
struct Section {
    depth: f32,
    width: f32,
}

impl Skin {
    fn trunk_at(&self, z: f32) -> Section {
        let cut = self.slice(Vec3::new(0.0, 0.0, z), Vec3::Z, &trunk(), f32::INFINITY);
        let (bottom, top) = extent(&cut, Vec3::Y);
        Section {
            depth: top - bottom,
            width: span(&cut, Vec3::X),
        }
    }

    /// The top of the back at `z`: the torso's skin, which runs on over the neck.
    fn back_at(&self, z: f32) -> f32 {
        let mut bones = trunk();
        bones.extend(["neck_1", "neck_2"]);
        let cut = self.slice(Vec3::new(0.0, 0.0, z), Vec3::Z, &bones, f32::INFINITY);
        extent(&cut, Vec3::Y).1
    }

    /// Mean of width and depth of the cross-section of the limb `bones`, `f` of the way from joint `a`
    /// to joint `b`, perpendicular to that segment.
    fn girth(&self, bones: &[&str], a: &str, b: &str, f: f32) -> f32 {
        let (a, b) = (self.joint(a), self.joint(b));
        let along = (b - a).normalize();
        let cut = self.slice(a.lerp(b, f), along, bones, LIMB_REACH);
        (span(&cut, Vec3::X) + span(&cut, along.cross(Vec3::X).normalize())) / 2.0
    }

    /// The paw of `bones` below `PAW_TOP`: length, width, height halfway from `knuckle` to `tip`, and
    /// the roundness of its outline from above.
    fn paw(&self, bones: &[&str], knuckle: &str, tip: &str) -> [f32; 4] {
        let low: Vec<Vec3> = self
            .points(bones)
            .into_iter()
            .filter(|p| p.y < PAW_TOP)
            .collect();
        let (length, width) = (span(&low, Vec3::Z), span(&low, Vec3::X));
        let mid = self.joint(knuckle).lerp(self.joint(tip), 0.5);
        let cut = self.slice(mid, Vec3::Z, bones, LIMB_REACH);
        let height = extent(&cut, Vec3::Y).1;
        let outline = low.iter().map(|p| Vec2::new(p.x, p.z)).collect();
        [length, width, height, hull_area(outline) / (length * width)]
    }
}

/// Every `body_shape` measure of `skin`, by id.
pub fn measure(skin: &Skin) -> BTreeMap<String, f32> {
    let mut m = BTreeMap::new();
    let j = |name| skin.joint(name);

    // Trunk: chest between the shoulder joint and the last rib, waist between it and the hip joint.
    let withers_z = j("scapula_l").z;
    let withers = skin.back_at(withers_z);
    let deepest = |a: f32, b: f32, sign: f32| {
        steps(a, b, 40)
            .map(|z| (z, skin.trunk_at(z)))
            .filter(|(_, s)| s.depth.is_finite())
            .max_by(|x, y| (sign * x.1.depth).total_cmp(&(sign * y.1.depth)))
            .expect("the trunk has sections")
    };
    let (_, chest) = deepest(j("humerus_l").z, j("thoracolumbar").z, 1.0);
    let (_, waist) = deepest(j("thoracolumbar").z, j("femur_l").z, -1.0);
    let mut haunch_bones = trunk();
    haunch_bones.extend(["femur_l", "femur_r"]);
    let haunch = skin.slice(
        Vec3::new(0.0, 0.0, j("femur_l").z),
        Vec3::Z,
        &haunch_bones,
        f32::INFINITY,
    );
    m.insert(
        "chest_depth_over_withers_height".into(),
        chest.depth / withers,
    );
    m.insert(
        "waist_depth_over_chest_depth".into(),
        waist.depth / chest.depth,
    );
    m.insert(
        "haunch_width_over_waist_width".into(),
        span(&haunch, Vec3::X) / waist.width,
    );
    m.insert(
        "chest_width_over_chest_depth".into(),
        chest.width / chest.depth,
    );

    // Back line against the straight line from the withers to the sacrum, over the hip joints. The
    // withers' top is where the neck's skin rises from the shoulders.
    let sacrum_z = j("pelvis").z;
    let sacrum = skin.back_at(sacrum_z);
    let (mut dip, mut rise) = (0.0_f32, 0.0_f32);
    for (i, z) in steps(withers_z, sacrum_z, 40).enumerate() {
        let f = i as f32 / 40.0;
        let off = skin.back_at(z) - withers.lerp(sacrum, f);
        if f <= 0.4 {
            dip = dip.max(-off);
        } else {
            rise = rise.max(off);
        }
    }
    m.insert("back_dip_at_withers_m".into(), dip);
    m.insert("back_rise_over_loin_m".into(), rise);

    // Head, along its own axis from the head joint to the nose.
    let ahead = (j("nose") - j("head")).normalize();
    let up = Vec3::X.cross(ahead);
    let head = skin.points(&HEAD);
    let (back, front) = extent(&head, ahead);
    let length = front - back;
    let station = |s: f32| skin.slice(ahead * s, ahead, &HEAD, f32::INFINITY);
    let stations: Vec<(f32, f32, f32)> = steps(back, front, 100)
        .map(|s| {
            let cut = station(s);
            (s, span(&cut, Vec3::X), span(&cut, up))
        })
        .filter(|(_, w, h)| w.is_finite() && h.is_finite())
        .collect();
    let head_width = stations.iter().map(|s| s.1).fold(0.0, f32::max);
    let stop = stations
        .iter()
        .rev()
        .find(|s| s.1 >= 0.6 * head_width)
        .map_or(front, |s| s.0);
    let cranium: Vec<&(f32, f32, f32)> = stations.iter().filter(|s| s.0 <= stop).collect();
    let step = length / 100.0;
    let area: f32 = cranium.iter().map(|s| s.2 * step).sum();
    let tallest = cranium.iter().map(|s| s.2).fold(0.0, f32::max);
    m.insert(
        "head_width_over_chest_width".into(),
        head_width / chest.width,
    );
    m.insert(
        "muzzle_length_over_head_length".into(),
        (front - stop) / length,
    );
    m.insert(
        "cranium_roundness".into(),
        area / ((stop - back) * tallest).max(1e-6),
    );

    // Ears: the centre of the lowest third of the ear.
    let ear = skin.points(&["ear_l"]);
    let (low, high) = extent(&ear, up);
    let base: Vec<&Vec3> = ear
        .iter()
        .filter(|p| p.dot(up) <= low + (high - low) / 3.0)
        .collect();
    let base = base.iter().copied().sum::<Vec3>() / base.len() as f32;
    m.insert("ear_base_lateral".into(), base.x.abs() / (head_width / 2.0));
    m.insert(
        "ear_base_along_head".into(),
        (base.dot(ahead) - back) / length,
    );

    // Neck: from the withers' skin top to the back of the cranium (the rearmost head point above its
    // axis).
    let crown = head
        .iter()
        .filter(|p| (**p - j("head")).dot(up) > 0.0)
        .min_by(|a, b| a.dot(ahead).total_cmp(&b.dot(ahead)))
        .copied()
        .expect("the head has a top");
    let top = Vec3::new(0.0, withers, withers_z);
    let neck = crown - top;
    let cut = skin.slice(top + neck / 2.0, neck.normalize(), &NECK, NECK_REACH);
    m.insert(
        "neck_length_over_head_length".into(),
        neck.length() / length,
    );
    m.insert(
        "neck_width_over_head_width".into(),
        span(&cut, Vec3::X) / head_width,
    );
    m.insert("neck_angle_deg".into(), neck.y.atan2(-neck.z).to_degrees());

    // Tail, along its joints from the base; the tip runs on past the last joint.
    let joints: Vec<Vec3> = TAIL.iter().map(|n| j(n)).collect();
    let bones_length: f32 = joints.windows(2).map(|w| w[0].distance(w[1])).sum();
    let last = (joints[8] - joints[7]).normalize();
    let tip = skin
        .points(&TAIL)
        .iter()
        .map(|p| (*p - joints[8]).dot(last))
        .fold(0.0, f32::max);
    let nose_tip = extent(&head, Vec3::Z).0;
    m.insert(
        "tail_length_over_head_body".into(),
        (bones_length + tip) / (j("tail_1").z - nose_tip),
    );
    let tail_at = |f: f32| {
        let mut left = f * bones_length;
        for w in joints.windows(2) {
            let l = w[0].distance(w[1]);
            if left <= l {
                let along = (w[1] - w[0]).normalize();
                let cut = skin.slice(w[0].lerp(w[1], left / l), along, &TAIL, TAIL_REACH);
                return (
                    span(&cut, Vec3::X),
                    span(&cut, along.cross(Vec3::X).normalize()),
                );
            }
            left -= l;
        }
        (f32::NAN, f32::NAN)
    };
    let diameter = |(w, h): (f32, f32)| (w + h) / 2.0;
    m.insert("tail_base_diameter_m".into(), diameter(tail_at(0.1)));
    m.insert("tail_tip_diameter_m".into(), diameter(tail_at(0.9)));
    let (w, h) = tail_at(0.5);
    m.insert("tail_section_aspect".into(), w / h);

    // Limbs: girth at the top and bottom of each segment, and how evenly it tapers. The pasterns'
    // bottom station is higher: the paw stands around the last part of them.
    let mut taper = 0.0_f32;
    for (bones, segments) in [
        (
            &FORE[..],
            [
                ("humerus", "humerus_l", "radius_l", 0.85),
                ("radius", "radius_l", "front_paw_l", 0.85),
                ("metacarpus", "front_paw_l", "front_toes_l", 0.6),
            ],
        ),
        (
            &HIND[..],
            [
                ("femur", "femur_l", "tibia_l", 0.85),
                ("tibia", "tibia_l", "tarsus_l", 0.85),
                ("metatarsus", "tarsus_l", "hind_paw_l", 0.6),
            ],
        ),
    ] {
        let mut girths = Vec::new();
        for (name, a, b, bottom) in segments {
            m.insert(format!("{name}_girth_top_m"), skin.girth(bones, a, b, 0.15));
            m.insert(
                format!("{name}_girth_bottom_m"),
                skin.girth(bones, a, b, bottom),
            );
            let n = ((bottom - 0.15) / 0.1).round() as usize;
            girths.extend(steps(0.15, bottom, n).map(|f| skin.girth(bones, a, b, f)));
        }
        for w in girths.windows(2) {
            taper = taper.max((w[1] / w[0] - 1.0).abs());
        }
    }
    m.insert("limb_taper_step_max".into(), taper);

    // Paws.
    for (side, bones, knuckle, tip) in [
        ("fore", &FORE[..], "front_toes_l", "front_toe_tip_l"),
        ("hind", &HIND[..], "hind_paw_l", "hind_toes_l"),
    ] {
        let [length, width, height, round] = skin.paw(bones, knuckle, tip);
        m.insert(format!("{side}_paw_length_m"), length);
        m.insert(format!("{side}_paw_width_m"), width);
        m.insert(format!("{side}_paw_height_m"), height);
        m.insert(format!("{side}_paw_roundness"), round);
    }
    m
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::*;
    use crate::reference::CatReference;

    fn measures() -> &'static BTreeMap<String, f32> {
        static M: OnceLock<BTreeMap<String, f32>> = OnceLock::new();
        M.get_or_init(|| measure(&Skin::rest()))
    }

    fn in_band(id: &str) {
        let band = CatReference::get().shape(id).range;
        let v = f64::from(measures()[id]);
        assert!(
            band[0] <= v && v <= band[1],
            "{id} {v:.4} outside {} .. {}",
            band[0],
            band[1]
        );
    }

    macro_rules! shape_tests {
        ($($id:ident),* $(,)?) => {
            const IDS: &[&str] = &[$(stringify!($id)),*];
            $(
                #[test]
                fn $id() {
                    in_band(stringify!($id));
                }
            )*
        };
    }

    shape_tests! {
        chest_depth_over_withers_height,
        waist_depth_over_chest_depth,
        haunch_width_over_waist_width,
        chest_width_over_chest_depth,
        back_dip_at_withers_m,
        back_rise_over_loin_m,
        head_width_over_chest_width,
        muzzle_length_over_head_length,
        cranium_roundness,
        ear_base_lateral,
        ear_base_along_head,
        neck_length_over_head_length,
        neck_width_over_head_width,
        neck_angle_deg,
        tail_length_over_head_body,
        tail_base_diameter_m,
        tail_tip_diameter_m,
        tail_section_aspect,
        humerus_girth_top_m,
        humerus_girth_bottom_m,
        radius_girth_top_m,
        radius_girth_bottom_m,
        metacarpus_girth_top_m,
        metacarpus_girth_bottom_m,
        femur_girth_top_m,
        femur_girth_bottom_m,
        tibia_girth_top_m,
        tibia_girth_bottom_m,
        metatarsus_girth_top_m,
        metatarsus_girth_bottom_m,
        limb_taper_step_max,
        fore_paw_length_m,
        fore_paw_width_m,
        fore_paw_height_m,
        fore_paw_roundness,
        hind_paw_length_m,
        hind_paw_width_m,
        hind_paw_height_m,
        hind_paw_roundness,
    }

    #[test]
    fn every_measure_is_measured_and_tested() {
        let reference: Vec<&str> = CatReference::get()
            .body_shape
            .measures
            .keys()
            .map(String::as_str)
            .collect();
        let mut tested = IDS.to_vec();
        tested.sort();
        assert_eq!(tested, reference);
        let measured: Vec<&str> = measures().keys().map(String::as_str).collect();
        assert_eq!(measured, reference);
    }

    #[test]
    fn hull_of_a_square_and_a_triangle() {
        let square = vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y, Vec2::splat(0.5)];
        assert!((hull_area(square) - 1.0).abs() < 1e-6);
        assert!((hull_area(vec![Vec2::ZERO, Vec2::X, Vec2::Y]) - 0.5).abs() < 1e-6);
    }
}
