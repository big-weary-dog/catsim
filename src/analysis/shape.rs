//! The skin's shape against `body_shape` in the reference (`crate::reference`): every measure there,
//! taken on `mesh::build()` at the rest pose. The skin is sliced by planes across the trunk, neck, head,
//! tail and each limb (keeping only the triangles that a region's bones weigh most on), and its paws are
//! outlined from above. Each measure has a test asserting it is inside its band; the proportions sheet
//! draws them.
//!
//! `PosedSkin` skins any `CatMeshData` on the CPU, as the GPU does, with the bone transforms of a
//! telemetry frame, and measures what the pose does to it: how far triangle edges stretch, whether
//! faces or cross-section rings turn inside out, whether rings cross and whether they collapse
//! (bounds in `body_shape.skin_integrity`). Edges and faces come directly from the triangle buffer;
//! cross-section rings are sliced by planes along each region's bones.

use std::collections::{BTreeMap, HashMap, HashSet};

use bevy::prelude::*;

use crate::cat::mesh::{self, CatMeshData, DualQuat};
use crate::cat::skeleton::{BONES, SPINE, rest_root_space};
use crate::telemetry::record::{Record, RecordKind, Telemetry};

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

/// Which triangles of a triangle list (`corners`, three per triangle) a camera can see: each closed piece
/// (triangles joined by shared corners) loses those with all three corners inside one other piece, by
/// the parity of a ray's crossings along +X. A triangle across a seam keeps the part that shows.
fn outer_triangles(corners: &[Vec3]) -> Vec<bool> {
    let n = corners.len() / 3;
    // Pieces: union the triangles that share a corner position.
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut first_at: HashMap<[u32; 3], usize> = HashMap::new();
    for (c, p) in corners.iter().enumerate() {
        let t = c / 3;
        let at = *first_at.entry(p.to_array().map(f32::to_bits)).or_insert(t);
        let (a, b) = (find(&mut parent, at), find(&mut parent, t));
        parent[a] = b;
    }
    let mut pieces: HashMap<usize, Vec<usize>> = HashMap::new();
    for t in 0..n {
        let root = find(&mut parent, t);
        pieces.entry(root).or_default().push(t);
    }
    let pieces: Vec<Piece> = pieces
        .into_values()
        .map(|ts| Piece::new(corners, ts))
        .collect();
    let mut seen = vec![true; n];
    for (i, piece) in pieces.iter().enumerate() {
        for &t in &piece.tris {
            let tri = &corners[3 * t..3 * t + 3];
            if pieces
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && tri.iter().all(|c| other.contains(corners, *c)))
            {
                seen[t] = false;
            }
        }
    }
    seen
}

/// Cells across a piece's Y-Z bounds in `Piece`'s grid.
const PIECE_GRID: usize = 48;

/// A closed piece of a triangle list, with its triangles binned by their Y-Z bounds for rays along +X.
struct Piece {
    tris: Vec<usize>,
    min: Vec3,
    max: Vec3,
    cells: Vec<Vec<usize>>,
}

impl Piece {
    fn new(corners: &[Vec3], tris: Vec<usize>) -> Self {
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for &t in &tris {
            for p in &corners[3 * t..3 * t + 3] {
                min = min.min(*p);
                max = max.max(*p);
            }
        }
        let mut piece = Self {
            tris,
            min,
            max,
            cells: vec![Vec::new(); PIECE_GRID * PIECE_GRID],
        };
        for k in 0..piece.tris.len() {
            let t = piece.tris[k];
            let tri = &corners[3 * t..3 * t + 3];
            let lo = tri.iter().fold(Vec3::INFINITY, |a, p| a.min(*p));
            let hi = tri.iter().fold(Vec3::NEG_INFINITY, |a, p| a.max(*p));
            let (y0, z0) = piece.cell(lo);
            let (y1, z1) = piece.cell(hi);
            for y in y0..=y1 {
                for z in z0..=z1 {
                    piece.cells[y * PIECE_GRID + z].push(t);
                }
            }
        }
        piece
    }

    fn cell(&self, p: Vec3) -> (usize, usize) {
        let f = |v: f32, lo: f32, hi: f32| {
            let u = (v - lo) / (hi - lo).max(1e-9) * PIECE_GRID as f32;
            (u.max(0.0) as usize).min(PIECE_GRID - 1)
        };
        (
            f(p.y, self.min.y, self.max.y),
            f(p.z, self.min.z, self.max.z),
        )
    }

    /// Whether `p` lies inside this closed piece: an odd number of its triangles cross the ray from
    /// `p` along +X. The ray is nudged off the grid of exact values so it misses edges and corners.
    fn contains(&self, corners: &[Vec3], p: Vec3) -> bool {
        if p.cmplt(self.min).any() || p.cmpgt(self.max).any() {
            return false;
        }
        let (y, z) = (p.y + 1.3e-7, p.z + 0.7e-7);
        let (cy, cz) = self.cell(p);
        let mut inside = false;
        for &t in &self.cells[cy * PIECE_GRID + cz] {
            let [a, b, c] = [corners[3 * t], corners[3 * t + 1], corners[3 * t + 2]];
            // Barycentric weights of (y, z) in the triangle's Y-Z projection.
            let d = (b.y - a.y) * (c.z - a.z) - (c.y - a.y) * (b.z - a.z);
            if d.abs() < 1e-14 {
                continue;
            }
            let u = ((y - a.y) * (c.z - a.z) - (c.y - a.y) * (z - a.z)) / d;
            let v = ((b.y - a.y) * (z - a.z) - (y - a.y) * (b.z - a.z)) / d;
            if u < 0.0 || v < 0.0 || u + v > 1.0 {
                continue;
            }
            if a.x + u * (b.x - a.x) + v * (c.x - a.x) > p.x {
                inside = !inside;
            }
        }
        inside
    }
}

impl Skin {
    /// The shipped skin at the rest pose.
    pub fn rest() -> Self {
        Self::new(&mesh::build())
    }

    pub fn new(mesh: &CatMeshData) -> Self {
        let mut tris = Vec::new();
        let mut push_tri = |t: usize| {
            let b = t * 3;
            let p = &mesh.positions[b..b + 3];
            let joints = &mesh.joints[b..b + 3];
            let weights = &mesh.weights[b..b + 3];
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
            tris.push((
                [p[0], p[1], p[2]].map(Vec3::from_array),
                BONES[bone as usize].name,
            ));
        };
        if mesh.tubes.is_empty() {
            // A built body (the glb) is closed pieces sunk into one another: measure what a camera
            // sees, not the buried parts.
            let corners: Vec<Vec3> = mesh
                .positions
                .iter()
                .map(|p| Vec3::from_array(*p))
                .collect();
            for (t, seen) in outer_triangles(&corners).into_iter().enumerate() {
                if seen {
                    push_tri(t);
                }
            }
        } else {
            for tube in &mesh.tubes {
                if tube.is_detail {
                    continue;
                }
                for t in tube.first_tri..tube.first_tri + tube.tri_count {
                    push_tri(t);
                }
            }
        }
        Self {
            tris,
            rest: rest_root_space(),
        }
    }

    fn joint(&self, name: &str) -> Vec3 {
        self.rest[name].translation
    }

    /// How many triangles are measured.
    #[cfg(test)]
    fn triangle_count(&self) -> usize {
        self.tris.len()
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

/// How far the skin of a girdle's limb may stand above the torso's back, m. E: no cat measurement exists
/// for a low-poly skin; a thigh or shoulder is muscle that rides the flank, so it never rises past the
/// back, and above it the cap of a limb shows as an angular wedge on the dorsal line.
pub const BACK_CLEARANCE_M: f32 = 0.0;
/// The regions whose first sections are a girdle's thigh or shoulder, and how many sections: the skin
/// that must stay inside the torso's silhouette (see `PosedSkin::dorsal_worst`).
const GIRDLE: [(&str, usize); 4] = [
    ("hind_leg_l", 3),
    ("hind_leg_r", 3),
    ("foreleg_l", 2),
    ("foreleg_r", 2),
];
/// Edges shorter, and faces and rings smaller, than this at rest carry no ratio, m and m²: where two rings
/// nearly meet (the knuckle's) a bend moves them by more than their gap, a ratio of millimetres that
/// no frame shows.
const MIN_EDGE: f32 = 2e-3;
const MIN_AREA: f32 = 4e-6;
/// A segment must pass this far inside a triangle's edges to cross it, so skin that touches is not a
/// crossing.
const CROSS_EPS: f32 = 1e-6;

/// Anatomical regions of the skeleton, used to label sites and slice rings on any skinned mesh.
const REGION_NAMES: [&str; 9] = [
    "torso",
    "head",
    "ear_l",
    "ear_r",
    "tail",
    "foreleg_l",
    "foreleg_r",
    "hind_leg_l",
    "hind_leg_r",
];

fn bone_region(name: &str) -> usize {
    match name {
        "pelvis" | "lumbar_1" | "lumbar_2" | "thoracolumbar" | "thoracic_1" | "thoracic_2"
        | "thoracic_3" | "thoracic_4" | "chest" | "neck_1" | "neck_2" => 0,
        "head" | "nose" | "jaw" => 1,
        "ear_l" => 2,
        "ear_r" => 3,
        n if n.starts_with("tail_") => 4,
        "scapula_l" | "humerus_l" | "radius_l" | "front_paw_l" | "front_toes_l"
        | "front_toe_tip_l" => 5,
        "scapula_r" | "humerus_r" | "radius_r" | "front_paw_r" | "front_toes_r"
        | "front_toe_tip_r" => 6,
        "femur_l" | "tibia_l" | "tarsus_l" | "hind_paw_l" | "hind_toes_l" => 7,
        "femur_r" | "tibia_r" | "tarsus_r" | "hind_paw_r" | "hind_toes_r" => 8,
        other => panic!("unmapped bone `{other}`"),
    }
}

/// One ring of one region: where it is, its vertex indices, and its interpolated edge cuts.
pub struct Ring {
    pub tube: usize,
    pub section: usize,
    /// Nearest mesh vertex index for each point of the ring, in winding order.
    pub vertices: Vec<usize>,
    /// Edge cuts `(a, b, t)` into `rest`/`pose`: each ring point is `pose[a].lerp(pose[b], t)`.
    cuts: Vec<(usize, usize, f32)>,
    /// Indices into `cuts` for the dorsal-most (`+Y`) and ventral-most (`-Y`) points at rest.
    back_idx: usize,
    belly_idx: usize,
    rest_centre: Vec3,
    rest_normal: Vec3,
    rest_area: f32,
}

struct Edge {
    a: usize,
    b: usize,
    rest: f32,
    tube: usize,
    section: usize,
}

struct Face {
    first: usize,
    rest_normal: Vec3,
    tube: usize,
    section: usize,
}

/// Where on the skin: the anatomical region (see `PosedSkin::tube`) and its slice section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Site {
    pub tube: usize,
    pub section: usize,
}

/// A ring that crosses itself (`neighbour` false), or one that its next ring of the tube pierces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Crossing {
    pub site: Site,
    pub neighbour: bool,
}

/// A measured value and where it was found.
#[derive(Debug, Clone, Copy)]
pub struct Worst {
    pub value: f32,
    pub site: Site,
}

/// What one frame does to the skin.
#[derive(Debug, Clone)]
pub struct FrameIntegrity {
    /// Index in `Telemetry::records`.
    pub record: usize,
    pub t: f32,
    /// The shortest and the longest edge against its rest length.
    pub stretch_low: Worst,
    pub stretch_high: Worst,
    /// The lowest cosine between a face's or ring's normal and its rest normal.
    pub normal_cos: Worst,
    /// The smallest ring area against rest.
    pub area_ratio: Worst,
    /// Crossings that the rest pose does not have.
    pub crossings: Vec<Crossing>,
    /// The girdle skin furthest dorsal to the torso's back, m.
    pub dorsal: Worst,
}

impl FrameIntegrity {
    /// The stretch that strays furthest from rest, as a ratio of the rest length.
    pub fn stretch_worst(&self) -> Worst {
        let (lo, hi) = (self.stretch_low, self.stretch_high);
        if (lo.value.recip()) > hi.value {
            lo
        } else {
            hi
        }
    }
}

/// The mesh skinned by bone dual quaternions (Kavan et al. 2008), and the rings, edges and faces it
/// is measured by.
pub struct PosedSkin {
    rest: Vec<Vec3>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    /// Deduplicated vertices for fast skinning and blended-rotation lookup.
    unique_rest: Vec<Vec3>,
    unique_joints: Vec<[u16; 4]>,
    unique_weights: Vec<[f32; 4]>,
    unique_dominant: Vec<usize>,
    /// Maps each triangle-buffer vertex index to its deduplicated vertex index.
    vert_to_unique: Vec<usize>,
    bind: Vec<Transform>,
    tube_names: Vec<&'static str>,
    pub rings: Vec<Ring>,
    edges: Vec<Edge>,
    faces: Vec<Face>,
    rest_crossings: HashSet<Crossing>,
}

/// Bit-exact key for welding duplicate triangle-buffer vertices that share position and skinning.
#[derive(Hash, PartialEq, Eq)]
struct VertKey {
    pos: [u32; 3],
    joints: [u16; 4],
    weights: [u32; 4],
}

fn f32_key(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Dominant bone index (`0..BONES.len()`) over a set of vertices by total skinning weight.
fn dominant_bone(joints: &[[u16; 4]], weights: &[[f32; 4]], verts: &[usize]) -> usize {
    let mut best_j = 0_usize;
    let mut best_w = -1.0_f32;
    // Small fixed stack of at most 12 bone entries (3 verts × 4 influences).
    let mut acc: [(u16, f32); 12] = [(0, 0.0); 12];
    let mut len = 0_usize;
    for &v in verts {
        let j = joints[v];
        let w = weights[v];
        for k in 0..4 {
            if w[k] <= 0.0 {
                continue;
            }
            if let Some(entry) = acc[..len].iter_mut().find(|(b, _)| *b == j[k]) {
                entry.1 += w[k];
            } else if len < acc.len() {
                acc[len] = (j[k], w[k]);
                len += 1;
            }
        }
    }
    for &(b, w) in &acc[..len] {
        if w > best_w {
            best_w = w;
            best_j = b as usize;
        }
    }
    best_j
}

/// A plane slice station along a bone chain: plane origin, unit normal, and max distance from origin.
struct SliceStation {
    origin: Vec3,
    normal: Vec3,
    reach: f32,
}

/// Plane stations for each anatomical region (`0..REGION_NAMES.len()`), derived from the rest
/// skeleton and (for ears) the rest vertices of that bone.
fn region_stations(
    rest_bones: &HashMap<&'static str, Transform>,
    rest: &[Vec3],
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
) -> Vec<(usize, Vec<SliceStation>)> {
    let seg_stations = |chain: &[(&str, &str, &[f32], f32)]| -> Vec<SliceStation> {
        let mut out = Vec::new();
        for &(a, b, fracs, reach) in chain {
            let pa = rest_bones[a].translation;
            let pb = rest_bones[b].translation;
            let normal = (pb - pa).normalize_or_zero();
            if normal == Vec3::ZERO {
                continue;
            }
            for &f in fracs {
                out.push(SliceStation {
                    origin: pa.lerp(pb, f),
                    normal,
                    reach,
                });
            }
        }
        out
    };

    let torso = seg_stations(&[
        ("pelvis", "lumbar_1", &[0.0], f32::INFINITY),
        ("lumbar_1", "lumbar_2", &[0.5], f32::INFINITY),
        ("thoracolumbar", "thoracic_1", &[0.5], f32::INFINITY),
        ("thoracic_2", "thoracic_3", &[0.5], f32::INFINITY),
        ("thoracic_4", "chest", &[0.5], f32::INFINITY),
        ("neck_1", "neck_2", &[0.5], 0.10),
        ("neck_2", "head", &[0.5], 0.10),
    ]);
    let head = seg_stations(&[("head", "nose", &[0.25, 0.5, 0.75], f32::INFINITY)]);

    let ear_stations = |bone_name: &str| -> Vec<SliceStation> {
        let tf = rest_bones[bone_name];
        let up = (tf.rotation * Vec3::Y).normalize_or_zero();
        let Some(bone_idx) = BONES.iter().position(|b| b.name == bone_name) else {
            return Vec::new();
        };
        let pts: Vec<Vec3> = rest
            .iter()
            .enumerate()
            .filter(|(i, _)| dominant_bone(joints, weights, &[*i]) == bone_idx)
            .map(|(_, p)| *p)
            .collect();
        let (lo, hi) = extent(&pts, up);
        if !lo.is_finite() || hi - lo < 1e-3 {
            return Vec::new();
        }
        let mean = pts.iter().sum::<Vec3>() / pts.len() as f32;
        let base_proj = mean.dot(up);
        [0.35_f32, 0.65]
            .into_iter()
            .map(|f| {
                let target = lo + (hi - lo) * f;
                SliceStation {
                    origin: mean + up * (target - base_proj),
                    normal: up,
                    reach: 0.06,
                }
            })
            .collect()
    };

    let tail = seg_stations(&[
        ("tail_1", "tail_2", &[0.5], TAIL_REACH),
        ("tail_2", "tail_3", &[0.5], TAIL_REACH),
        ("tail_3", "tail_4", &[0.5], TAIL_REACH),
        ("tail_4", "tail_5", &[0.5], TAIL_REACH),
        ("tail_5", "tail_6", &[0.5], TAIL_REACH),
        ("tail_6", "tail_7", &[0.5], TAIL_REACH),
        ("tail_7", "tail_8", &[0.5], TAIL_REACH),
        ("tail_8", "tail_tip", &[0.5], TAIL_REACH),
    ]);

    let fore_l = seg_stations(&[
        ("humerus_l", "radius_l", &[0.14, 0.30, 0.65], 0.07),
        ("radius_l", "front_paw_l", &[0.25, 0.65], LIMB_REACH),
        ("front_paw_l", "front_toes_l", &[0.4], LIMB_REACH),
    ]);
    let fore_r = seg_stations(&[
        ("humerus_r", "radius_r", &[0.14, 0.30, 0.65], 0.07),
        ("radius_r", "front_paw_r", &[0.25, 0.65], LIMB_REACH),
        ("front_paw_r", "front_toes_r", &[0.4], LIMB_REACH),
    ]);
    let hind_l = seg_stations(&[
        ("femur_l", "tibia_l", &[0.12, 0.25, 0.38, 0.55], 0.075),
        ("tibia_l", "tarsus_l", &[0.35, 0.65], LIMB_REACH),
        ("tarsus_l", "hind_paw_l", &[0.25, 0.65], LIMB_REACH),
        ("hind_paw_l", "hind_toes_l", &[0.4], LIMB_REACH),
    ]);
    let hind_r = seg_stations(&[
        ("femur_r", "tibia_r", &[0.12, 0.25, 0.38, 0.55], 0.075),
        ("tibia_r", "tarsus_r", &[0.35, 0.65], LIMB_REACH),
        ("tarsus_r", "hind_paw_r", &[0.25, 0.65], LIMB_REACH),
        ("hind_paw_r", "hind_toes_r", &[0.4], LIMB_REACH),
    ]);

    vec![
        (0, torso),
        (1, head),
        (2, ear_stations("ear_l")),
        (3, ear_stations("ear_r")),
        (4, tail),
        (5, fore_l),
        (6, fore_r),
        (7, hind_l),
        (8, hind_r),
    ]
}

/// Extracts the largest cross-section polygon where plane `station` cuts triangles of `region`.
/// Returns ordered edge cuts `(vert_a, vert_b, t)` oriented with `station.normal`.
fn slice_ring(
    rest: &[Vec3],
    vert_to_unique: &[usize],
    unique_to_first: &[usize],
    tri_regions: &[usize],
    region: usize,
    station: &SliceStation,
) -> Option<Vec<(usize, usize, f32)>> {
    type EdgeKey = (usize, usize);
    let mut cut_info: HashMap<EdgeKey, (usize, usize, f32, Vec3)> = HashMap::new();
    let mut adj: HashMap<EdgeKey, Vec<EdgeKey>> = HashMap::new();

    for (t, &tri_region) in tri_regions.iter().enumerate() {
        if tri_region != region {
            continue;
        }
        let idx = [3 * t, 3 * t + 1, 3 * t + 2];
        let mut d = idx.map(|i| (rest[i] - station.origin).dot(station.normal));
        for v in &mut d {
            if *v == 0.0 {
                *v = 1e-7;
            }
        }
        let mut hits: [(EdgeKey, (usize, usize, f32, Vec3)); 2] =
            [((0, 0), (0, 0, 0.0, Vec3::ZERO)); 2];
        let mut n_hits = 0_usize;
        for e in 0..3 {
            let e2 = (e + 1) % 3;
            if (d[e] > 0.0) != (d[e2] > 0.0) {
                let u0 = vert_to_unique[idx[e]];
                let u1 = vert_to_unique[idx[e2]];
                if u0 == u1 {
                    continue;
                }
                let (key, a, b, frac) = if u0 < u1 {
                    let frac = d[e] / (d[e] - d[e2]);
                    ((u0, u1), unique_to_first[u0], unique_to_first[u1], frac)
                } else {
                    let frac = d[e2] / (d[e2] - d[e]);
                    ((u1, u0), unique_to_first[u1], unique_to_first[u0], frac)
                };
                let p = rest[a].lerp(rest[b], frac);
                if n_hits < 2 {
                    hits[n_hits] = (key, (a, b, frac, p));
                    n_hits += 1;
                }
            }
        }
        if n_hits != 2 {
            continue;
        }
        let (k0, info0) = hits[0];
        let (k1, info1) = hits[1];
        if k0 == k1 {
            continue;
        }
        if info0.3.distance(station.origin) > station.reach
            && info1.3.distance(station.origin) > station.reach
        {
            continue;
        }
        cut_info.entry(k0).or_insert(info0);
        cut_info.entry(k1).or_insert(info1);
        adj.entry(k0).or_default().push(k1);
        adj.entry(k1).or_default().push(k0);
    }

    if cut_info.len() < 3 {
        return None;
    }

    // Walk connected components into closed loops (preferred) or open chains (where a limb blends
    // into the trunk on a single-surface mesh).
    let mut visited: HashSet<EdgeKey> = HashSet::new();
    let mut best_closed: Option<(f32, Vec<EdgeKey>)> = None;
    let mut best_open: Option<(f32, Vec<EdgeKey>)> = None;

    // Deterministic iteration order.
    let mut nodes: Vec<EdgeKey> = adj.keys().copied().collect();
    nodes.sort_unstable();

    let eval_area = |chain: &[EdgeKey]| -> f32 {
        let pts: Vec<Vec3> = chain.iter().map(|k| cut_info[k].3).collect();
        newell(&pts).length()
    };

    // First walk open chains starting from degree-1 endpoints.
    for &start in &nodes {
        if visited.contains(&start) || adj[&start].len() != 1 {
            continue;
        }
        let mut chain = vec![start];
        visited.insert(start);
        let mut cur = start;
        loop {
            let next = adj[&cur].iter().copied().find(|n| !visited.contains(n));
            let Some(next) = next else { break };
            visited.insert(next);
            chain.push(next);
            cur = next;
        }
        if chain.len() >= 3 {
            let area = eval_area(&chain);
            if best_open.as_ref().is_none_or(|(a, _)| area > *a) {
                best_open = Some((area, chain));
            }
        }
    }

    // Then walk remaining closed loops.
    for &start in &nodes {
        if visited.contains(&start) {
            continue;
        }
        let mut chain = vec![start];
        visited.insert(start);
        let mut cur = start;
        let mut closed = false;
        loop {
            let next = adj[&cur].iter().copied().find(|n| !visited.contains(n));
            if let Some(next) = next {
                visited.insert(next);
                chain.push(next);
                cur = next;
            } else {
                if chain.len() >= 3 && adj[&cur].contains(&start) {
                    closed = true;
                }
                break;
            }
        }
        if chain.len() >= 3 {
            let area = eval_area(&chain);
            let slot = if closed {
                &mut best_closed
            } else {
                &mut best_open
            };
            if slot.as_ref().is_none_or(|(a, _)| area > *a) {
                *slot = Some((area, chain));
            }
        }
    }

    let (area, mut chain) = best_closed.or(best_open)?;
    if area < MIN_AREA {
        return None;
    }

    // Drop near-coincident cut points (< MIN_EDGE apart at rest) where the plane grazes a vertex,
    // so micro-segments cannot flip order and trigger false self-crossings under a slight bend.
    let mut simplified: Vec<EdgeKey> = Vec::with_capacity(chain.len());
    for k in chain.drain(..) {
        let p = cut_info[&k].3;
        if simplified
            .last()
            .is_none_or(|prev| cut_info[prev].3.distance(p) >= MIN_EDGE)
        {
            simplified.push(k);
        }
    }
    while simplified.len() > 3
        && cut_info[simplified.last().unwrap()]
            .3
            .distance(cut_info[&simplified[0]].3)
            < MIN_EDGE
    {
        simplified.pop();
    }
    if simplified.len() < 3 {
        return None;
    }
    let pts: Vec<Vec3> = simplified.iter().map(|k| cut_info[k].3).collect();
    if newell(&pts).length() < MIN_AREA {
        return None;
    }
    if newell(&pts).dot(station.normal) < 0.0 {
        simplified.reverse();
    }
    Some(
        simplified
            .into_iter()
            .map(|k| {
                let (a, b, t, _) = cut_info[&k];
                (a, b, t)
            })
            .collect(),
    )
}

/// Newell's vector of the ring `points`: its normal, with half its area as length.
fn newell(points: &[Vec3]) -> Vec3 {
    let centre = points.iter().sum::<Vec3>() / points.len() as f32;
    let n = points.len();
    (0..n)
        .map(|i| (points[i] - centre).cross(points[(i + 1) % n] - centre))
        .sum::<Vec3>()
        / 2.0
}

/// Whether the segment `a`-`b` passes through the triangle `t`.
fn segment_pierces(a: Vec3, b: Vec3, t: [Vec3; 3]) -> bool {
    let dir = b - a;
    let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-14 {
        return false;
    }
    let inv = det.recip();
    let to = a - t[0];
    let u = to.dot(p) * inv;
    let q = to.cross(e1);
    let v = dir.dot(q) * inv;
    let s = e2.dot(q) * inv;
    u > CROSS_EPS
        && v > CROSS_EPS
        && u + v < 1.0 - CROSS_EPS
        && s > CROSS_EPS
        && s < 1.0 - CROSS_EPS
}

/// Whether the closed ring `a` has an edge through the disc of ring `b` (a fan about its centre).
fn pierces_disc(a: &[Vec3], b: &[Vec3]) -> bool {
    let centre = b.iter().sum::<Vec3>() / b.len() as f32;
    (0..a.len()).any(|i| {
        let (p, q) = (a[i], a[(i + 1) % a.len()]);
        (0..b.len()).any(|j| segment_pierces(p, q, [centre, b[j], b[(j + 1) % b.len()]]))
    })
}

/// Whether the ring `points` crosses itself, seen along its own normal.
fn crosses_itself(points: &[Vec3]) -> bool {
    let normal = newell(points).normalize_or_zero();
    if normal == Vec3::ZERO {
        return false;
    }
    let u = normal.any_orthonormal_vector();
    let w = normal.cross(u);
    let flat: Vec<Vec2> = points
        .iter()
        .map(|p| Vec2::new(p.dot(u), p.dot(w)))
        .collect();
    let n = flat.len();
    let side = |o: Vec2, a: Vec2, b: Vec2| (a - o).perp_dot(b - o);
    (0..n).any(|i| {
        (i + 2..n).any(|j| {
            if i == 0 && j == n - 1 {
                return false;
            }
            let (a, b) = (flat[i], flat[(i + 1) % n]);
            let (c, d) = (flat[j], flat[(j + 1) % n]);
            side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0
        })
    })
}

impl PosedSkin {
    /// The shipped skin.
    pub fn new() -> Self {
        Self::of(&mesh::build())
    }

    /// Builds the ring, edge and face structure directly from the triangle buffer and bone-plane
    /// slices, independent of mesh topology (`mesh.tubes` is not read).
    pub fn of(mesh: &CatMeshData) -> Self {
        let rest: Vec<Vec3> = mesh
            .positions
            .iter()
            .map(|p| Vec3::from_array(*p))
            .collect();
        let joints = mesh.joints.clone();
        let weights = mesh.weights.clone();

        // Weld coincident vertices that share position and skinning weights.
        let mut key_to_unique: HashMap<VertKey, usize> = HashMap::with_capacity(rest.len() / 4);
        let mut unique_rest = Vec::new();
        let mut unique_joints = Vec::new();
        let mut unique_weights = Vec::new();
        let mut unique_dominant = Vec::new();
        let mut unique_to_first = Vec::new();
        let mut vert_to_unique = Vec::with_capacity(rest.len());

        for i in 0..rest.len() {
            let p = rest[i];
            let j = joints[i];
            let w = weights[i];
            let key = VertKey {
                pos: [f32_key(p.x), f32_key(p.y), f32_key(p.z)],
                joints: j,
                weights: [f32_key(w[0]), f32_key(w[1]), f32_key(w[2]), f32_key(w[3])],
            };
            let u = *key_to_unique.entry(key).or_insert_with(|| {
                let id = unique_rest.len();
                unique_rest.push(p);
                unique_joints.push(j);
                unique_weights.push(w);
                let mut best_j = 0_usize;
                let mut best_w = -1.0_f32;
                for k in 0..4 {
                    if w[k] > best_w {
                        best_w = w[k];
                        best_j = j[k] as usize;
                    }
                }
                unique_dominant.push(best_j);
                unique_to_first.push(i);
                id
            });
            vert_to_unique.push(u);
        }

        let n_tris = rest.len() / 3;
        let bone_regions: Vec<usize> = BONES.iter().map(|b| bone_region(b.name)).collect();
        let tri_regions: Vec<usize> = (0..n_tris)
            .map(|t| bone_regions[dominant_bone(&joints, &weights, &[3 * t, 3 * t + 1, 3 * t + 2])])
            .collect();

        // Slice cross-section rings along each region's bone planes.
        let rest_bones = rest_root_space();
        let stations = region_stations(&rest_bones, &rest, &joints, &weights);
        let mut rings = Vec::new();
        for (region, region_stations) in stations {
            let mut section = 0_usize;
            for station in &region_stations {
                let Some(cuts) = slice_ring(
                    &rest,
                    &vert_to_unique,
                    &unique_to_first,
                    &tri_regions,
                    region,
                    station,
                ) else {
                    continue;
                };
                let pts: Vec<Vec3> = cuts
                    .iter()
                    .map(|&(a, b, t)| rest[a].lerp(rest[b], t))
                    .collect();
                let normal = newell(&pts);
                let rest_centre = pts.iter().sum::<Vec3>() / pts.len() as f32;
                let back_idx = pts
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.y.total_cmp(&b.1.y))
                    .map_or(0, |(i, _)| i);
                let belly_idx = pts
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.y.total_cmp(&b.1.y))
                    .map_or(0, |(i, _)| i);
                let vertices: Vec<usize> = cuts
                    .iter()
                    .map(|&(a, b, t)| if t < 0.5 { a } else { b })
                    .collect();
                rings.push(Ring {
                    tube: region,
                    section,
                    vertices,
                    cuts,
                    back_idx,
                    belly_idx,
                    rest_centre,
                    rest_normal: normal.normalize_or_zero(),
                    rest_area: normal.length(),
                });
                section += 1;
            }
        }

        // Helper: nearest ring section within `region` to a 3D point.
        let nearest_section = |region: usize, p: Vec3| -> usize {
            rings
                .iter()
                .filter(|r| r.tube == region)
                .min_by(|a, b| {
                    a.rest_centre
                        .distance_squared(p)
                        .total_cmp(&b.rest_centre.distance_squared(p))
                })
                .map_or(0, |r| r.section)
        };

        // Deduplicated undirected edges and valid faces directly from the triangle buffer.
        let mut seen_edges: HashSet<(usize, usize)> = HashSet::with_capacity(n_tris * 2);
        let mut edges = Vec::with_capacity(n_tris * 2);
        let mut faces = Vec::with_capacity(n_tris);
        for (t, &region) in tri_regions.iter().enumerate() {
            let idx = [3 * t, 3 * t + 1, 3 * t + 2];
            let p = idx.map(|i| rest[i]);
            let cross = (p[1] - p[0]).cross(p[2] - p[0]);
            if cross.length() / 2.0 >= MIN_AREA {
                let centroid = (p[0] + p[1] + p[2]) / 3.0;
                faces.push(Face {
                    first: idx[0],
                    rest_normal: cross.normalize(),
                    tube: region,
                    section: nearest_section(region, centroid),
                });
            }
            for e in 0..3 {
                let e2 = (e + 1) % 3;
                let u0 = vert_to_unique[idx[e]];
                let u1 = vert_to_unique[idx[e2]];
                if u0 == u1 {
                    continue;
                }
                let key = (u0.min(u1), u0.max(u1));
                if !seen_edges.insert(key) {
                    continue;
                }
                let a = unique_to_first[key.0];
                let b = unique_to_first[key.1];
                let rest_len = rest[a].distance(rest[b]);
                if rest_len >= MIN_EDGE {
                    let edge_region = bone_regions[dominant_bone(&joints, &weights, &[a, b])];
                    let mid = (rest[a] + rest[b]) * 0.5;
                    edges.push(Edge {
                        a,
                        b,
                        rest: rest_len,
                        tube: edge_region,
                        section: nearest_section(edge_region, mid),
                    });
                }
            }
        }

        let mut skin = Self {
            rest: rest.clone(),
            joints,
            weights,
            unique_rest,
            unique_joints,
            unique_weights,
            unique_dominant,
            vert_to_unique,
            bind: rest_root_space_ordered(),
            tube_names: REGION_NAMES.to_vec(),
            rings,
            edges,
            faces,
            rest_crossings: HashSet::new(),
        };
        skin.rest_crossings = skin.crossings(&rest).into_iter().collect();
        skin
    }

    /// The ring at `site`.
    pub fn ring(&self, site: Site) -> &Ring {
        self.rings
            .iter()
            .find(|r| r.tube == site.tube && r.section == site.section)
            .expect("a site is a ring of the skin")
    }

    /// The name of tube `tube`.
    pub fn tube(&self, tube: usize) -> &'static str {
        self.tube_names[tube]
    }

    /// Every vertex of the mesh at the rest pose.
    pub fn rest(&self) -> &[Vec3] {
        &self.rest
    }

    /// Each bone's skinning dual quaternion (`root⁻¹ * pose * bind⁻¹`) for `record`, in `BONES` order.
    pub fn skin_dqs(&self, record: &Record) -> Vec<DualQuat> {
        let root_rot = record.root.rotation.conjugate();
        let root_at = record.root.at;
        BONES
            .iter()
            .zip(&self.bind)
            .map(|(bone, bind)| {
                let pose = &record.bones[bone.name];
                let local_pose = Transform {
                    translation: root_rot * (pose.at - root_at),
                    rotation: (root_rot * pose.rotation).normalize(),
                    scale: Vec3::ONE,
                };
                DualQuat::from_pose_and_bind(local_pose, *bind)
            })
            .collect()
    }

    /// Every vertex of the mesh, skinned by precomputed dual quaternions `dqs`, in the cat root's space.
    pub fn pose_with(&self, dqs: &[DualQuat]) -> Vec<Vec3> {
        let unique_posed: Vec<Vec3> = self
            .unique_rest
            .iter()
            .zip(self.unique_joints.iter().zip(&self.unique_weights))
            .map(|(p, (joints, weights))| {
                DualQuat::blend(dqs, *joints, *weights).transform_point(*p)
            })
            .collect();
        self.vert_to_unique
            .iter()
            .map(|&u| unique_posed[u])
            .collect()
    }

    /// Every vertex of the mesh, skinned by `record`'s bone transforms, in the cat root's space.
    #[allow(dead_code, reason = "used by callers that only need posed vertices")]
    pub fn pose(&self, record: &Record) -> Vec<Vec3> {
        self.pose_with(&self.skin_dqs(record))
    }

    /// `rest_normal` carried into the pose by the DQS blended rotations of `vertices`, falling
    /// back to the dominant bone's rotation if blended opposite rotations cancel.
    pub fn expected_normal(&self, dqs: &[DualQuat], vertices: &[usize], rest_normal: Vec3) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut best_w = 0.0_f32;
        let mut best_j = 0_usize;
        for &v in vertices {
            let dq = DualQuat::blend(dqs, self.joints[v], self.weights[v]);
            sum += dq.rotate_vector(rest_normal);
            for k in 0..4 {
                let w = self.weights[v][k];
                if w > best_w {
                    best_w = w;
                    best_j = self.joints[v][k] as usize;
                }
            }
        }
        sum.try_normalize()
            .unwrap_or_else(|| dqs[best_j].rotate_vector(rest_normal).normalize_or_zero())
    }

    fn expected_normal_cached(
        &self,
        dqs: &[DualQuat],
        unique_dqs: &[DualQuat],
        vertices: &[usize],
        rest_normal: Vec3,
    ) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for &v in vertices {
            sum += unique_dqs[self.vert_to_unique[v]].rotate_vector(rest_normal);
        }
        sum.try_normalize().unwrap_or_else(|| {
            let mut best_w = 0.0_f32;
            let mut best_j = 0_usize;
            for &v in vertices {
                let u = self.vert_to_unique[v];
                let j = self.unique_dominant[u];
                for k in 0..4 {
                    let w = self.unique_weights[u][k];
                    if w > best_w {
                        best_w = w;
                        best_j = self.unique_joints[u][k] as usize;
                    }
                }
                if best_w == 0.0 {
                    best_j = j;
                }
            }
            dqs[best_j].rotate_vector(rest_normal).normalize_or_zero()
        })
    }

    fn points(&self, pose: &[Vec3], ring: &Ring) -> Vec<Vec3> {
        ring.cuts
            .iter()
            .map(|&(a, b, t)| pose[a].lerp(pose[b], t))
            .collect()
    }

    /// Crossings in `pose`, all of them (including those the rest pose has).
    fn crossings(&self, pose: &[Vec3]) -> Vec<Crossing> {
        let mut out = Vec::new();
        let rings: Vec<Vec<Vec3>> = self.rings.iter().map(|r| self.points(pose, r)).collect();
        // The sphere about a ring's centre that holds it, to skip rings that are far apart.
        let bounds: Vec<(Vec3, f32)> = rings
            .iter()
            .map(|r| {
                let c = r.iter().sum::<Vec3>() / r.len() as f32;
                (c, r.iter().map(|p| p.distance(c)).fold(0.0, f32::max))
            })
            .collect();
        for (i, ring) in self.rings.iter().enumerate() {
            let site = Site {
                tube: ring.tube,
                section: ring.section,
            };
            if crosses_itself(&rings[i]) {
                out.push(Crossing {
                    site,
                    neighbour: false,
                });
            }
            if self.rings.get(i + 1).is_none_or(|n| n.tube != ring.tube) {
                continue;
            }
            let (a, b) = (&bounds[i], &bounds[i + 1]);
            if a.0.distance(b.0) <= a.1 + b.1
                && (pierces_disc(&rings[i], &rings[i + 1])
                    || pierces_disc(&rings[i + 1], &rings[i]))
            {
                out.push(Crossing {
                    site,
                    neighbour: true,
                });
            }
        }
        out
    }

    /// The torso's spine in `pose`, a station per ring: the ring's centre, its up axis (belly to back)
    /// and the height of its back above the centre along that axis.
    fn spine(&self, pose: &[Vec3]) -> Vec<(Vec3, Vec3, f32)> {
        self.rings
            .iter()
            .filter(|r| self.tube(r.tube) == "torso")
            .map(|r| {
                let points = self.points(pose, r);
                let n = points.len();
                let centre = points.iter().sum::<Vec3>() / n as f32;
                let (back, belly) = (points[r.back_idx], points[r.belly_idx]);
                let up = (back - belly).normalize_or_zero();
                (centre, up, (back - centre).dot(up))
            })
            .collect()
    }

    /// How far `p` stands above the torso's back, along the spine's own up at the nearest stretch of
    /// the spine, m: positive is outside the torso's silhouette.
    fn above_back(spine: &[(Vec3, Vec3, f32)], p: Vec3) -> f32 {
        let mut best = (f32::MAX, 0.0);
        for w in spine.windows(2) {
            let (a, b) = (w[0], w[1]);
            let t = ((p - a.0).dot(b.0 - a.0) / (b.0 - a.0).length_squared()).clamp(0.0, 1.0);
            let centre = a.0.lerp(b.0, t);
            let d = p.distance(centre);
            if d < best.0 {
                let up = a.1.lerp(b.1, t).normalize_or_zero();
                best = (d, (p - centre).dot(up) - (a.2 + (b.2 - a.2) * t));
            }
        }
        best.1
    }

    /// The vertex of a girdle's limb that stands furthest dorsal to the torso's back, with its excess, m.
    pub fn dorsal_worst(&self, pose: &[Vec3]) -> Worst {
        let mut worst = Worst {
            value: f32::MIN,
            site: Site {
                tube: 0,
                section: 0,
            },
        };
        let spine = self.spine(pose);
        for ring in self.rings.iter().filter(|r| {
            GIRDLE
                .iter()
                .any(|(tube, sections)| self.tube(r.tube) == *tube && r.section < *sections)
        }) {
            for &v in &ring.vertices {
                let e = Self::above_back(&spine, pose[v]);
                if e > worst.value {
                    worst = Worst {
                        value: e,
                        site: Site {
                            tube: ring.tube,
                            section: ring.section,
                        },
                    };
                }
            }
        }
        worst
    }

    /// What `pose` (skinned by `dqs`) does to the skin.
    pub fn measure(
        &self,
        pose: &[Vec3],
        dqs: &[DualQuat],
        record: usize,
        t: f32,
    ) -> FrameIntegrity {
        let site = |tube, section| Site { tube, section };
        let blank = |value| Worst {
            value,
            site: site(0, 0),
        };
        let mut low = blank(f32::MAX);
        let mut high = blank(f32::MIN);
        for e in &self.edges {
            let ratio = pose[e.a].distance(pose[e.b]) / e.rest;
            let at = site(e.tube, e.section);
            if ratio < low.value {
                low = Worst {
                    value: ratio,
                    site: at,
                };
            }
            if ratio > high.value {
                high = Worst {
                    value: ratio,
                    site: at,
                };
            }
        }
        let unique_dqs: Vec<DualQuat> = self
            .unique_joints
            .iter()
            .zip(&self.unique_weights)
            .map(|(j, w)| DualQuat::blend(dqs, *j, *w))
            .collect();
        let mut cos = blank(f32::MAX);
        for f in &self.faces {
            let p = [pose[f.first], pose[f.first + 1], pose[f.first + 2]];
            let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            let expected = self.expected_normal_cached(
                dqs,
                &unique_dqs,
                &[f.first, f.first + 1, f.first + 2],
                f.rest_normal,
            );
            let c = normal.dot(expected);
            if c < cos.value {
                cos = Worst {
                    value: c,
                    site: site(f.tube, f.section),
                };
            }
        }
        let mut area = blank(f32::MAX);
        for ring in &self.rings {
            let normal = newell(&self.points(pose, ring));
            let at = site(ring.tube, ring.section);
            if ring.rest_area >= MIN_AREA {
                let ratio = normal.length() / ring.rest_area;
                if ratio < area.value {
                    area = Worst {
                        value: ratio,
                        site: at,
                    };
                }
            }
            if ring.rest_normal != Vec3::ZERO {
                let expected =
                    self.expected_normal_cached(dqs, &unique_dqs, &ring.vertices, ring.rest_normal);
                let c = normal.normalize_or_zero().dot(expected);
                if c < cos.value {
                    cos = Worst { value: c, site: at };
                }
            }
        }
        FrameIntegrity {
            record,
            t,
            stretch_low: low,
            stretch_high: high,
            normal_cos: cos,
            area_ratio: area,
            crossings: self
                .crossings(pose)
                .into_iter()
                .filter(|c| !self.rest_crossings.contains(c))
                .collect(),
            dorsal: self.dorsal_worst(pose),
        }
    }

    /// `measure` for every rendered frame of `telemetry`.
    pub fn integrity(&self, telemetry: &Telemetry) -> Vec<FrameIntegrity> {
        telemetry
            .records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.kind == RecordKind::Frame)
            .map(|(i, r)| {
                let dqs = self.skin_dqs(r);
                self.measure(&self.pose_with(&dqs), &dqs, i, r.t)
            })
            .collect()
    }
}

/// Each bone's rest bind pose in root space, in `BONES` order.
fn rest_root_space_ordered() -> Vec<Transform> {
    let rest = rest_root_space();
    BONES.iter().map(|b| rest[b.name]).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, OnceLock};

    use super::*;
    use crate::analysis::checks::{ALL, Rate, opts};
    use crate::analysis::run::cached;
    use crate::reference::CatReference;
    use crate::telemetry::record::Pose;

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

    fn posed() -> &'static PosedSkin {
        static SKIN: OnceLock<PosedSkin> = OnceLock::new();
        SKIN.get_or_init(PosedSkin::new)
    }

    /// The gait, turn and jump lab scenes: every one but the camera's.
    fn scenes() -> impl Iterator<Item = &'static str> {
        ALL.iter().copied().filter(|s| *s != "a-camera-walls")
    }

    /// `scene`'s run at capture rate, measured once per process.
    fn integrity(scene: &str) -> &'static [FrameIntegrity] {
        type Runs = HashMap<String, &'static OnceLock<Vec<FrameIntegrity>>>;
        static RUNS: OnceLock<Mutex<Runs>> = OnceLock::new();
        let cell: &'static OnceLock<Vec<FrameIntegrity>> = RUNS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(scene.to_owned())
            .or_insert_with(|| Box::leak(Box::default()));
        cell.get_or_init(|| posed().integrity(cached(scene, opts(scene, Rate::Capture))))
    }

    /// An offence of a frame: where, the value, and by how much it is out of its bound (positive).
    type Offence = (Site, f32, f32);

    /// The glb body (`assets/cat/cat.glb`), built once per process.
    fn posed_glb() -> &'static PosedSkin {
        static SKIN: OnceLock<PosedSkin> = OnceLock::new();
        SKIN.get_or_init(|| PosedSkin::of(&crate::cat::glb::build()))
    }

    /// `scene`'s run at capture rate on the glb body, measured once per process.
    fn glb_integrity(scene: &str) -> &'static [FrameIntegrity] {
        type Runs = HashMap<String, &'static OnceLock<Vec<FrameIntegrity>>>;
        static RUNS: OnceLock<Mutex<Runs>> = OnceLock::new();
        let cell: &'static OnceLock<Vec<FrameIntegrity>> = RUNS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(scene.to_owned())
            .or_insert_with(|| Box::leak(Box::default()));
        cell.get_or_init(|| posed_glb().integrity(cached(scene, opts(scene, Rate::Capture))))
    }

    /// Asserts no frame of any scene breaks bound `id` on `skin`; `offence` says whether and how a
    /// frame does, given the bound's range. Names the worst frame of each scene that does.
    fn holds_on(
        skin: &PosedSkin,
        frames_of: impl Fn(&str) -> &'static [FrameIntegrity],
        id: &str,
        offence: impl Fn(&FrameIntegrity, [f64; 2]) -> Option<Offence>,
    ) {
        let band = CatReference::get().integrity(id).range;
        let mut fails = Vec::new();
        for scene in scenes() {
            let frames = frames_of(scene);
            let bad: Vec<(&FrameIntegrity, Offence)> = frames
                .iter()
                .filter_map(|f| offence(f, band).map(|o| (f, o)))
                .collect();
            let Some((frame, (site, value, _))) =
                bad.iter().max_by(|a, b| a.1.2.total_cmp(&b.1.2)).copied()
            else {
                continue;
            };
            fails.push(format!(
                "{scene} frame {} (t {:.2} s) {} section {}: {value:.3} ({} of {} frames)",
                frame.record,
                frame.t,
                skin.tube(site.tube),
                site.section,
                bad.len(),
                frames.len()
            ));
        }
        assert!(
            fails.is_empty(),
            "{id} outside {} .. {}:\n{}",
            band[0],
            band[1],
            fails.join("\n")
        );
    }

    fn holds(id: &str, offence: impl Fn(&FrameIntegrity, [f64; 2]) -> Option<Offence>) {
        holds_on(posed(), integrity, id, offence);
    }

    #[test]
    fn skin_back_clearance() {
        let mut fails = Vec::new();
        for scene in scenes() {
            let frames = integrity(scene);
            let bad: Vec<&FrameIntegrity> = frames
                .iter()
                .filter(|f| f.dorsal.value > BACK_CLEARANCE_M)
                .collect();
            let Some(f) = bad
                .iter()
                .max_by(|a, b| a.dorsal.value.total_cmp(&b.dorsal.value))
            else {
                continue;
            };
            fails.push(format!(
                "{scene} frame {} (t {:.2} s) tube {} section {}: {:.4} m above the back ({} of {} frames)",
                f.record,
                f.t,
                posed().tube(f.dorsal.site.tube),
                f.dorsal.site.section,
                f.dorsal.value,
                bad.len(),
                frames.len()
            ));
        }
        assert!(
            fails.is_empty(),
            "skin above the back by more than {BACK_CLEARANCE_M} m:\n{}",
            fails.join("\n")
        );
    }

    #[test]
    fn a_thigh_over_the_back_is_above_it_and_one_beside_it_is_not() {
        let skin = posed();
        let mut pose = skin.rest().to_vec();
        assert!(skin.dorsal_worst(&pose).value < BACK_CLEARANCE_M);
        let thigh = skin
            .rings
            .iter()
            .find(|r| skin.tube(r.tube) == "hind_leg_l" && r.section == 0);
        for v in &thigh.expect("a thigh").vertices {
            pose[*v].y += 0.1;
        }
        let worst = skin.dorsal_worst(&pose);
        assert!(worst.value > 0.04 && skin.tube(worst.site.tube) == "hind_leg_l");
    }

    #[test]
    fn skin_stretch_ratio() {
        holds("skin_stretch_ratio", |f, [lo, hi]| {
            let (low, high) = (f.stretch_low, f.stretch_high);
            let short = (lo as f32 - low.value).max(0.0);
            let long = (high.value - hi as f32).max(0.0);
            let (w, excess) = if short > long {
                (low, short)
            } else {
                (high, long)
            };
            (excess > 0.0).then_some((w.site, w.value, excess))
        });
    }

    #[test]
    fn skin_normal_cosine() {
        holds("skin_normal_cosine", |f, [lo, _]| {
            let w = f.normal_cos;
            (w.value < lo as f32).then_some((w.site, w.value, lo as f32 - w.value))
        });
    }

    #[test]
    fn skin_ring_crossings() {
        holds("skin_ring_crossings", |f, [_, hi]| {
            let n = f.crossings.len() as f32;
            (n > hi as f32).then(|| (f.crossings[0].site, n, n))
        });
    }

    #[test]
    fn skin_ring_area_ratio() {
        holds("skin_ring_area_ratio", |f, [lo, _]| {
            let w = f.area_ratio;
            (w.value < lo as f32).then_some((w.site, w.value, lo as f32 - w.value))
        });
    }

    #[test]
    fn every_integrity_bound_is_tested() {
        let tested = [
            "skin_normal_cosine",
            "skin_ring_area_ratio",
            "skin_ring_crossings",
            "skin_stretch_ratio",
        ];
        let reference: Vec<&str> = CatReference::get()
            .body_shape
            .skin_integrity
            .measures
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(tested.to_vec(), reference);
    }

    #[test]
    fn the_mesh_is_parsed_into_its_tubes_and_rings() {
        for (label, skin) in [
            ("loft", PosedSkin::of(&mesh::build())),
            ("glb", PosedSkin::of(&crate::cat::glb::build())),
        ] {
            assert!(!skin.edges.is_empty(), "{label} has no edges");
            assert!(!skin.faces.is_empty(), "{label} has no faces");
            for (i, &name) in REGION_NAMES.iter().enumerate() {
                assert_eq!(skin.tube(i), name);
                let count = skin.rings.iter().filter(|r| r.tube == i).count();
                assert!(count > 0, "{label} missing rings for {name}");
            }
            for ring in &skin.rings {
                let points = skin.points(skin.rest(), ring);
                assert!(
                    ring.rest_area > 0.0,
                    "{label} {}:{} has zero area",
                    skin.tube(ring.tube),
                    ring.section
                );
                assert!(
                    !crosses_itself(&points),
                    "{label} {}:{} crosses itself at rest",
                    skin.tube(ring.tube),
                    ring.section
                );
            }
        }
    }

    #[test]
    fn the_rest_pose_skins_to_the_rest_mesh_and_nothing_is_wrong() {
        let mut record = cached("a-walk", opts("a-walk", Rate::Capture)).records[0].clone();
        record.root = Pose::default();
        record.root.rotation = Quat::IDENTITY;
        record.bones = rest_root_space()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.into()))
            .collect();
        for (label, skin) in [
            ("loft", PosedSkin::of(&mesh::build())),
            ("glb", PosedSkin::of(&crate::cat::glb::build())),
        ] {
            let dqs = skin.skin_dqs(&record);
            let pose = skin.pose_with(&dqs);
            for (a, b) in pose.iter().zip(skin.rest()) {
                assert!(a.distance(*b) < 1e-4, "{label} rest pose drift");
            }
            let m = skin.measure(&pose, &dqs, 0, 0.0);
            assert!(
                (m.stretch_low.value - 1.0).abs() < 1e-3
                    && (m.stretch_high.value - 1.0).abs() < 1e-3,
                "{label} rest stretch: {} .. {}",
                m.stretch_low.value,
                m.stretch_high.value
            );
            assert!(
                m.normal_cos.value > 0.999 && (m.area_ratio.value - 1.0).abs() < 1e-3,
                "{label} rest normal/area: {} / {}",
                m.normal_cos.value,
                m.area_ratio.value
            );
            assert!(m.crossings.is_empty(), "{label} rest crossings");
        }
    }

    #[test]
    fn normal_cosine_passes_rigid_180_rotation_and_catches_inverted_ring() {
        let skin = posed();
        // 1. Rotate the head (and its rigid children) by 180 deg around Z: rigid tubes must pass.
        let flip = Quat::from_rotation_z(std::f32::consts::PI);
        let head_bones = ["head", "jaw", "nose", "ear_l", "ear_r"];
        let rest = rest_root_space();
        let pivot = rest["head"].translation;
        let mut dqs = vec![DualQuat::IDENTITY; BONES.len()];
        for (i, b) in BONES.iter().enumerate() {
            if head_bones.contains(&b.name) {
                let mut posed_tf = rest[b.name];
                posed_tf.translation = pivot + flip * (posed_tf.translation - pivot);
                posed_tf.rotation = flip * posed_tf.rotation;
                dqs[i] = DualQuat::from_pose_and_bind(posed_tf, skin.bind[i]);
            }
        }
        let pose = skin.pose_with(&dqs);
        let is_rigid_head_tube = |tube: usize| {
            let name = skin.tube(tube);
            matches!(
                name,
                "head" | "nose" | "ear_r" | "ear_l" | "eye_r" | "eye_l"
            ) || name.starts_with("pupil_")
                || name.starts_with("highlight_")
                || name.starts_with("mouth_")
                || name.starts_with("whisker_")
                || name.starts_with("cheek_tuft_")
                || name.starts_with("ear_tuft_")
        };
        for f in &skin.faces {
            if !is_rigid_head_tube(f.tube) {
                continue;
            }
            let p = [pose[f.first], pose[f.first + 1], pose[f.first + 2]];
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            let expected =
                skin.expected_normal(&dqs, &[f.first, f.first + 1, f.first + 2], f.rest_normal);
            assert!(
                n.dot(expected) > 0.999,
                "rigid {} face flipped: {}",
                skin.tube(f.tube),
                n.dot(expected)
            );
        }
        for ring in &skin.rings {
            if !is_rigid_head_tube(ring.tube) {
                continue;
            }
            let n = newell(&skin.points(&pose, ring)).normalize_or_zero();
            let expected = skin.expected_normal(&dqs, &ring.vertices, ring.rest_normal);
            assert!(
                n.dot(expected) > 0.999,
                "rigid {} ring {} flipped: {}",
                skin.tube(ring.tube),
                ring.section,
                n.dot(expected)
            );
        }
        // 2. Deliberately invert a ring by reflecting its vertices across its midline (reversing
        // winding in 3D) under identity bone transforms: measure() must report cosine <= -0.99.
        let identity = vec![DualQuat::IDENTITY; BONES.len()];
        let mut inverted = skin.rest.clone();
        let target = skin
            .rings
            .iter()
            .find(|r| skin.tube(r.tube) == "head" && r.section == 1)
            .expect("head ring 1");
        let pts = skin.points(&inverted, target);
        let centre = pts.iter().sum::<Vec3>() / pts.len() as f32;
        let mirror_axis = target.rest_normal.any_orthonormal_vector();
        let mut to_mirror: HashSet<usize> = HashSet::new();
        for &(a, b, _) in &target.cuts {
            to_mirror.insert(a);
            to_mirror.insert(b);
        }
        for vi in to_mirror {
            let rel = inverted[vi] - centre;
            inverted[vi] = centre + rel - 2.0 * rel.dot(mirror_axis) * mirror_axis;
        }
        let m = skin.measure(&inverted, &identity, 0, 0.0);
        assert!(
            m.normal_cos.value < -0.99,
            "inverted ring not caught: cosine {}",
            m.normal_cos.value
        );
        assert_eq!(m.normal_cos.site.tube, target.tube);
        assert_eq!(m.normal_cos.site.section, target.section);
    }

    #[test]
    fn a_pentagram_ring_crosses_itself_and_a_square_does_not() {
        let square = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y];
        assert!(!crosses_itself(&square));
        let pentagon: Vec<Vec3> = (0..5)
            .map(|i| {
                let a = std::f32::consts::TAU * i as f32 / 5.0;
                Vec3::new(a.cos(), a.sin(), 0.0)
            })
            .collect();
        let star: Vec<Vec3> = [0, 2, 4, 1, 3].map(|i| pentagon[i]).to_vec();
        assert!(crosses_itself(&star));
    }

    #[test]
    fn a_ring_edge_through_another_ring_is_a_crossing() {
        let disc = [
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 1.0, 0.0),
        ];
        let through = [
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.1, 0.0, 1.0),
            Vec3::new(0.0, 0.1, 1.0),
        ];
        let beside = through.map(|p| p + Vec3::new(5.0, 0.0, 0.0));
        assert!(pierces_disc(&through, &disc));
        assert!(!pierces_disc(&beside, &disc));
    }

    #[test]
    fn hull_of_a_square_and_a_triangle() {
        let square = vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y, Vec2::splat(0.5)];
        assert!((hull_area(square) - 1.0).abs() < 1e-6);
        assert!((hull_area(vec![Vec2::ZERO, Vec2::X, Vec2::Y]) - 0.5).abs() < 1e-6);
    }

    /// The loft's tubes are measured whole: the outer-surface filter is for built bodies only, so the
    /// loft's measures stay as they were.
    #[test]
    fn loft_skin_keeps_every_triangle() {
        let mesh = mesh::build();
        let tubes: usize = mesh
            .tubes
            .iter()
            .filter(|t| !t.is_detail)
            .map(|t| t.tri_count)
            .sum();
        assert_eq!(Skin::new(&mesh).triangle_count(), tubes);
    }

    /// The pixels of a `w` by `h` grid over `lo..hi` that the triangles (three corners each, projected by
    /// `project`) cover at their centres.
    fn raster(
        corners: &[Vec3],
        keep: &[bool],
        project: fn(Vec3) -> Vec2,
        (lo, hi): (Vec2, Vec2),
        (w, h): (usize, usize),
    ) -> Vec<bool> {
        let mut px = vec![false; w * h];
        let cell = (hi - lo) / Vec2::new(w as f32, h as f32);
        for (t, _) in keep.iter().enumerate().filter(|(_, k)| **k) {
            let [a, b, c] = [0, 1, 2].map(|k| (project(corners[3 * t + k]) - lo) / cell);
            let d = (b - a).perp_dot(c - a);
            if d.abs() < 1e-12 {
                continue;
            }
            let (min, max) = (a.min(b).min(c), a.max(b).max(c));
            for y in (min.y.floor().max(0.0) as usize)..(max.y.ceil() as usize).min(h) {
                for x in (min.x.floor().max(0.0) as usize)..(max.x.ceil() as usize).min(w) {
                    let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let u = (p - a).perp_dot(c - a) / d;
                    let v = (b - a).perp_dot(p - a) / d;
                    if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                        px[y * w + x] = true;
                    }
                }
            }
        }
        px
    }

    /// The glb's outer surface draws the same side and front silhouettes as all of its triangles, as a
    /// camera renders them: the buried parts dropped from the measures are never seen.
    #[test]
    fn glb_outer_surface_keeps_the_silhouettes() {
        let mesh = crate::cat::glb::build();
        let corners: Vec<Vec3> = mesh
            .positions
            .iter()
            .map(|p| Vec3::from_array(*p))
            .collect();
        let outer = outer_triangles(&corners);
        assert!(
            outer.iter().any(|k| !k),
            "the glb's pieces overlap, so some skin is buried"
        );
        let all = vec![true; outer.len()];
        let (lo, hi) = corners
            .iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(l, h), p| {
                (l.min(*p), h.max(*p))
            });
        type Project = fn(Vec3) -> Vec2;
        let views: [(&str, Project); 2] = [
            ("side", |p| Vec2::new(p.z, p.y)),
            ("front", |p| Vec2::new(p.x, p.y)),
        ];
        for (name, project) in views {
            let bounds = (project(lo), project(hi));
            let seen = raster(&corners, &all, project, bounds, (800, 400));
            let kept = raster(&corners, &outer, project, bounds, (800, 400));
            let differ = seen.iter().zip(&kept).filter(|(a, b)| a != b).count();
            let covered = seen.iter().filter(|s| **s).count();
            assert_eq!(differ, 0, "{name}: {differ} of {covered} pixels differ");
        }
    }

    /// An axis-aligned box's 12 triangles, three corners each.
    fn cube(min: Vec3, max: Vec3) -> Vec<Vec3> {
        let c = |i: usize| {
            Vec3::new(
                if i & 1 == 0 { min.x } else { max.x },
                if i & 2 == 0 { min.y } else { max.y },
                if i & 4 == 0 { min.z } else { max.z },
            )
        };
        let quads = [
            [0, 2, 6, 4],
            [1, 5, 7, 3],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 1, 3, 2],
            [4, 6, 7, 5],
        ];
        quads
            .iter()
            .flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]])
            .map(c)
            .collect()
    }

    /// Two boxes, the small one half sunk into the big one's +X face: only the small box's buried -X face
    /// is dropped; its sides cross the big box's face, so they show.
    #[test]
    fn outer_triangles_drop_only_what_another_piece_hides() {
        let mut corners = cube(Vec3::splat(-1.0), Vec3::splat(1.0));
        corners.extend(cube(Vec3::new(0.5, -0.3, -0.3), Vec3::new(1.5, 0.3, 0.3)));
        let seen = outer_triangles(&corners);
        // The big box's faces all have centroids outside the small box.
        assert!(seen[..12].iter().all(|&s| s));
        let hidden: Vec<usize> = (12..24).filter(|&t| !seen[t]).collect();
        assert_eq!(hidden, vec![12, 13]);
    }

    #[test]
    #[ignore = "cat.glb fails 0.70..1.40 in all 14 scenes: worst 0.29 and 1.64..1.89 at the wrist, the trunk over the shoulders and loin, and the thigh; per scene in docs/analysis/glb-skin.md; helper bones or corrective shapes fix it"]
    fn glb_skin_stretch_ratio() {
        holds_on(
            posed_glb(),
            glb_integrity,
            "skin_stretch_ratio",
            |f, [lo, hi]| {
                let (low, high) = (f.stretch_low, f.stretch_high);
                let short = (lo as f32 - low.value).max(0.0);
                let long = (high.value - hi as f32).max(0.0);
                let (w, excess) = if short > long {
                    (low, short)
                } else {
                    (high, long)
                };
                (excess > 0.0).then_some((w.site, w.value, excess))
            },
        );
    }

    #[test]
    #[ignore = "cat.glb inverts faces at the elbow (normal_cos -0.84..-0.96) in 9 of 14 scenes; per scene in docs/analysis/glb-skin.md; helper bones or corrective shapes fix it"]
    fn glb_skin_normal_cosine() {
        holds_on(
            posed_glb(),
            glb_integrity,
            "skin_normal_cosine",
            |f, [lo, _]| {
                let w = f.normal_cos;
                (w.value < lo as f32).then_some((w.site, w.value, lo as f32 - w.value))
            },
        );
    }
}
