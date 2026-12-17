//! The benchmark cats: physcat's 18-body reduced cat, and 24- and 31-body cats that keep its legs and split
//! its two trunk halves into a flexible spine, neck, head and tail.
//!
//! The 18-body numbers are physcat's `BODY` (`src/physcat/body.rs`) at commit da4bba3, printed from the
//! crate when it was a binary only, and kept as printed so the bench's three cats stay one family and its
//! numbers stay comparable across commits: masses and radii of gyration from `telemetry::joints::MASSES` ×
//! 4.0 kg, ranges of motion from `joint_rom`, hinge strength from `muscle::strength`. Paw radii are
//! physcat's; the 2 cm drop is (`catsim::bench::DROP_M`).
//!
//! The longer cats split the trunk rows of `MASSES` into equal pieces along the rest spine (rest bone
//! positions from `cat::skeleton`): the rear trunk (pelvis → thoracolumbar, 0.240 of body mass), the front
//! trunk (thoracolumbar → neck base, 0.308), the neck (0.049), the head (0.079) and the tail (0.020).

use bevy::math::{Mat3, Quat, Vec3};
use catsim::bench::DROP_M;

/// Body mass, kg (`body.mass_kg`, HarrisSteudel2002, Poradowski2024).
const MASS_KG: f32 = 4.0;
/// physcat's stance co-activation: stiffness per N·m of isometric strength, per rad, and the damping time
/// constant, s (`assets/tuning/physcat_gains.ron`, `stance_stiffness`, `stance_damping_s`).
const STANCE_STIFFNESS: f32 = 7.904_193;
const STANCE_DAMPING_S: f32 = 0.030_234_62;
/// Radius of gyration about the long axis as a share of the transverse one (physcat body.rs, [E]).
const LONG_AXIS_GYRATION_SHARE: f32 = 0.35;

/// What a hinge is for: the axial ones move in the wave, the leg ones hold the stance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Axial,
    Leg,
}

/// One body: its frame's origin is its hinge, unrotated at rest (physcat's convention).
#[derive(Debug, Clone)]
pub struct Seg {
    pub name: String,
    pub parent: Option<usize>,
    pub origin: Vec3,
    pub mass: f32,
    /// Centre of mass, rest root space.
    pub com: Vec3,
    /// Inertia about the centre of mass, root axes, kg·m².
    pub inertia: Mat3,
    /// Hinge axis (root space), limits from rest (rad), stiffness (N·m/rad), damping (N·m·s/rad) and
    /// standing angle (rad).
    pub axis: Vec3,
    pub lo: f32,
    pub hi: f32,
    pub k: f32,
    pub c: f32,
    pub stand: f32,
    pub kind: Kind,
    /// Paw sphere: centre in rest root space and radius.
    pub paw: Option<(Vec3, f32)>,
}

impl Seg {
    pub fn com_local(&self) -> Vec3 {
        self.com - self.origin
    }
}

/// physcat's 18 bodies, printed from `BODY` (see the module doc): (name, parent, origin, mass, com,
/// inertia rows, axis, lo, hi, isometric strength N·m, standing angle, paw).
type Row = (
    &'static str,
    Option<usize>,
    [f32; 3],
    f32,
    [f32; 3],
    [[f32; 3]; 3],
    [f32; 3],
    f32,
    f32,
    f32,
    f32,
    Option<([f32; 3], f32)>,
);

#[rustfmt::skip]
const PHYSCAT: [Row; 18] = [
    ("rear", None, [0.0, 0.23754, 0.20607], 1.04, [0.0, 0.25363, 0.14380], [[7.171e-3, 0.0, 0.0], [0.0, 7.029e-3, 8.557e-4], [0.0, 8.557e-4, 4.832e-4]], [0.0, 0.0, 0.0], 0.0, 0.0, 0.0, 0.0, None),
    ("front", Some(0), [0.0, 0.27261, 0.04416], 1.744, [0.0, 0.27144, -0.06952], [[1.060e-2, 0.0, 0.0], [0.0, 1.012e-2, 1.386e-3], [0.0, 1.386e-3, 7.999e-4]], [1.0, 0.0, 0.0], -std::f32::consts::FRAC_PI_4, 0.4363, 2.3, 0.0, None),
    ("scapula_l", Some(1), [-0.03, 0.26295, -0.08697], 0.086, [-0.03477, 0.23112, -0.09856], [[7.234e-5, -8.381e-6, -3.051e-6], [-8.381e-6, 1.768e-5, -2.035e-5], [-3.051e-6, -2.035e-5, 6.619e-5]], [1.0, 0.0, 0.0], -0.3054, 0.3054, 1.3, 0.0, None),
    ("fore_carrier_l", Some(2), [-0.04, 0.19623, -0.11126], 0.0275, [-0.04, 0.16345, -0.07847], [[2.131e-5, 0.0, 0.0], [0.0, 1.196e-5, 9.348e-6], [0.0, 9.348e-6, 1.196e-5]], [0.0, 0.0, -1.0], -0.3491, 0.6981, 0.8, 0.0, None),
    ("humerus_l", Some(3), [-0.04, 0.19623, -0.11126], 0.0825, [-0.04, 0.16345, -0.07847], [[6.392e-5, 0.0, 0.0], [0.0, 3.588e-5, 2.804e-5], [0.0, 2.804e-5, 3.588e-5]], [1.0, 0.0, 0.0], -1.4615, 0.8878, 2.45, 0.0, None),
    ("forearm_l", Some(4), [-0.04, 0.12905, -0.04408], 0.076, [-0.04, 0.06631, -0.05843], [[1.361e-4, 0.0, 0.0], [0.0, 2.213e-5, -3.819e-5], [0.0, -3.819e-5, 1.200e-4]], [1.0, 0.0, 0.0], -0.6283, 1.8326, 1.5, 0.0, Some(([-0.04, 0.002, -0.09699], 0.012))),
    ("scapula_r", Some(1), [0.03, 0.26295, -0.08697], 0.086, [0.03477, 0.23112, -0.09856], [[7.234e-5, 8.381e-6, 3.051e-6], [8.381e-6, 1.768e-5, -2.035e-5], [3.051e-6, -2.035e-5, 6.619e-5]], [1.0, 0.0, 0.0], -0.3054, 0.3054, 1.3, 0.0, None),
    ("fore_carrier_r", Some(6), [0.04, 0.19623, -0.11126], 0.0275, [0.04, 0.16345, -0.07847], [[2.131e-5, 0.0, 0.0], [0.0, 1.196e-5, 9.348e-6], [0.0, 9.348e-6, 1.196e-5]], [0.0, 0.0, 1.0], -0.3491, 0.6981, 0.8, 0.0, None),
    ("humerus_r", Some(7), [0.04, 0.19623, -0.11126], 0.0825, [0.04, 0.16345, -0.07847], [[6.392e-5, 0.0, 0.0], [0.0, 3.588e-5, 2.804e-5], [0.0, 2.804e-5, 3.588e-5]], [1.0, 0.0, 0.0], -1.4615, 0.8878, 2.45, 0.0, None),
    ("forearm_r", Some(8), [0.04, 0.12905, -0.04408], 0.076, [0.04, 0.06631, -0.05843], [[1.361e-4, 0.0, 0.0], [0.0, 2.213e-5, -3.819e-5], [0.0, -3.819e-5, 1.200e-4]], [1.0, 0.0, 0.0], -0.6283, 1.8326, 1.5, 0.0, Some(([0.04, 0.002, -0.09699], 0.012))),
    ("hind_carrier_l", Some(0), [-0.04, 0.23754, 0.20607], 0.05, [-0.04, 0.19437, 0.19610], [[1.331e-4, 0.0, 0.0], [0.0, 2.222e-5, -2.561e-5], [0.0, -2.561e-5, 1.272e-4]], [0.0, 0.0, -1.0], -0.3491, 0.6981, 1.5, 0.1491, None),
    ("femur_l", Some(10), [-0.04, 0.23754, 0.20607], 0.15, [-0.04, 0.19437, 0.19610], [[3.994e-4, 0.0, 0.0], [0.0, 6.666e-5, -7.682e-5], [0.0, -7.682e-5, 3.816e-4]], [1.0, 0.0, 0.0], -1.1170, 1.1694, 2.8, 0.0, None),
    ("tibia_l", Some(11), [-0.04, 0.14010, 0.18357], 0.096, [-0.04, 0.11135, 0.21907], [[1.302e-4, 0.0, 0.0], [0.0, 8.496e-5, 5.588e-5], [0.0, 5.588e-5, 6.120e-5]], [1.0, 0.0, 0.0], -1.6057, 0.8378, 2.9, 0.0, None),
    ("tarsus_l", Some(12), [-0.04, 0.07213, 0.26750], 0.04, [-0.04, 0.03707, 0.24466], [[2.960e-5, 0.0, 0.0], [0.0, 1.137e-5, -1.188e-5], [0.0, -1.188e-5, 2.186e-5]], [1.0, 0.0, 0.0], -0.9076, 1.6580, 1.9, 0.0, Some(([-0.04, 0.002, 0.22181], 0.010))),
    ("hind_carrier_r", Some(0), [0.04, 0.23754, 0.20607], 0.05, [0.04, 0.19437, 0.19610], [[1.331e-4, 0.0, 0.0], [0.0, 2.222e-5, -2.561e-5], [0.0, -2.561e-5, 1.272e-4]], [0.0, 0.0, 1.0], -0.3491, 0.6981, 1.5, 0.1491, None),
    ("femur_r", Some(14), [0.04, 0.23754, 0.20607], 0.15, [0.04, 0.19437, 0.19610], [[3.994e-4, 0.0, 0.0], [0.0, 6.666e-5, -7.682e-5], [0.0, -7.682e-5, 3.816e-4]], [1.0, 0.0, 0.0], -1.1170, 1.1694, 2.8, 0.0, None),
    ("tibia_r", Some(15), [0.04, 0.14010, 0.18357], 0.096, [0.04, 0.11135, 0.21907], [[1.302e-4, 0.0, 0.0], [0.0, 8.496e-5, 5.588e-5], [0.0, 5.588e-5, 6.120e-5]], [1.0, 0.0, 0.0], -1.6057, 0.8378, 2.9, 0.0, None),
    ("tarsus_r", Some(16), [0.04, 0.07213, 0.26750], 0.04, [0.04, 0.03707, 0.24466], [[2.960e-5, 0.0, 0.0], [0.0, 1.137e-5, -1.188e-5], [0.0, -1.188e-5, 2.186e-5]], [1.0, 0.0, 0.0], -0.9076, 1.6580, 1.9, 0.0, Some(([0.04, 0.002, 0.22181], 0.010))),
];

/// Rest spine points, rest root space (`cat::skeleton` bones: pelvis, thoracolumbar, neck_1, head, nose,
/// tail_1, tail_tip; the bone origins stand in for the `MASSES` joints).
const PELVIS: Vec3 = Vec3::new(0.0, 0.2375, 0.2061);
const THORACOLUMBAR: Vec3 = Vec3::new(0.0, 0.2726, 0.0442);
const NECK_BASE: Vec3 = Vec3::new(0.0, 0.2526, -0.1010);
const HEAD: Vec3 = Vec3::new(0.0, 0.3139, -0.1524);
const NOSE: Vec3 = Vec3::new(0.0, 0.2834, -0.2361);
const TAIL_BASE: Vec3 = Vec3::new(0.0, 0.2692, 0.2361);
const TAIL_TIP: Vec3 = Vec3::new(0.0, 0.2034, 0.5000);

/// Physcat's lumbar hinge strength, N·m (`muscle::strength(Group::Lumbar)`): the axial hinges scale from it.
const LUMBAR_STRENGTH: f32 = 2.3;

/// One region of the axial chain: `MASSES` row (from, to, share of body mass, transverse radius of
/// gyration over length), pieces, hinge axes in turn (X pitch, Y yaw), and the range per hinge: the
/// region's vertebral joints over its pieces times the per-joint range (rad) about each axis.
struct Region {
    name: &'static str,
    from: Vec3,
    to: Vec3,
    share: f32,
    gyration: f32,
    pieces: usize,
    joints: f32,
    /// Per vertebral joint: sagittal and lateral range, deg.
    per_joint_deg: (f32, f32),
}

/// Sagittal 10° per spinal joint, the low end of `joint_rom.spine.sagittal_per_joint_deg` (physcat's
/// lumbar range uses the same); lateral 5° (`joint_rom.spine.lateral_flexion_per_joint_deg_max`, M);
/// tail 15° both ways (`joint_rom.tail.per_proximal_joint_deg` low end); the head's own joint ±45°
/// (half `joint_rom.neck.atlanto_occipital_total_deg`). Vertebral counts from `vertebrae.formula`
/// (7 lumbar, 13 thoracic, 7 cervical, 20 caudal).
const SPINE_DEG: (f32, f32) = (10.0, 5.0);
const TAIL_DEG: (f32, f32) = (15.0, 15.0);
const ATLANTO_OCCIPITAL_DEG: f32 = 45.0;

/// The cat with `bodies` bodies: 18 (physcat's), 24 or 31.
pub fn cat(bodies: usize) -> Vec<Seg> {
    let legs: Vec<Seg> = PHYSCAT.iter().skip(2).map(seg_of).collect();
    if bodies == 18 {
        return PHYSCAT.iter().map(seg_of).collect();
    }
    // (rear trunk, front trunk, neck, tail) pieces; the head is one piece.
    let (rear, front, neck, tail) = match bodies {
        24 => (2, 1, 1, 3),
        31 => (4, 2, 2, 6),
        _ => panic!("no {bodies}-body cat"),
    };
    let region = |name, from, to, share, gyration, pieces, joints, per_joint_deg| Region {
        name,
        from,
        to,
        share,
        gyration,
        pieces,
        joints,
        per_joint_deg,
    };
    let rear = region(
        "lumbar",
        PELVIS,
        THORACOLUMBAR,
        0.240,
        0.295,
        rear,
        7.0,
        SPINE_DEG,
    );
    let front = region(
        "thorax",
        THORACOLUMBAR,
        NECK_BASE,
        0.308,
        0.295,
        front,
        13.0,
        SPINE_DEG,
    );
    let neck = region("neck", NECK_BASE, HEAD, 0.049, 0.323, neck, 7.0, SPINE_DEG);
    let head = region(
        "head",
        HEAD,
        NOSE,
        0.079,
        0.264,
        1,
        1.0,
        (ATLANTO_OCCIPITAL_DEG, 0.0),
    );
    let tail = region(
        "tail", TAIL_BASE, TAIL_TIP, 0.020, 0.289, tail, 20.0, TAIL_DEG,
    );

    let mut segs: Vec<Seg> = Vec::new();
    // The forward chain: pelvis (root), lumbar, thorax, neck, head; then the tail off the pelvis.
    let mut last: Option<usize> = None;
    let mut turn = 0usize;
    let mut cranial_thorax = 0;
    for (ri, r) in [&rear, &front, &neck, &head].into_iter().enumerate() {
        for p in 0..r.pieces {
            let idx = segs.len();
            segs.push(piece(r, p, last, &mut turn, ri == 3));
            last = Some(idx);
            if ri == 1 {
                cranial_thorax = idx;
            }
        }
    }
    let mut last = Some(0);
    let mut tail_turn = 1usize;
    for p in 0..tail.pieces {
        let idx = segs.len();
        segs.push(piece(&tail, p, last, &mut tail_turn, false));
        last = Some(idx);
    }
    let offset = segs.len();
    for mut s in legs {
        s.parent = s.parent.map(|p| match p {
            0 => 0,
            1 => cranial_thorax,
            leg => leg - 2 + offset,
        });
        segs.push(s);
    }
    assert_eq!(segs.len(), bodies);
    // Axial stiffness: physcat's lumbar hinge scaled by the mass each hinge carries [E].
    let carried = subtree_masses(&segs);
    let lumbar_carried = subtree_masses(&cat(18))[1];
    for i in 0..segs.len() {
        if segs[i].kind == Kind::Axial && segs[i].parent.is_some() {
            segs[i].k = STANCE_STIFFNESS * LUMBAR_STRENGTH * carried[i] / lumbar_carried;
            segs[i].c = segs[i].k * STANCE_DAMPING_S;
        }
    }
    segs
}

fn seg_of(r: &Row) -> Seg {
    let (name, parent, origin, mass, com, inertia, axis, lo, hi, strength, stand, paw) = *r;
    let k = STANCE_STIFFNESS * strength;
    Seg {
        name: name.to_string(),
        parent,
        origin: Vec3::from(origin),
        mass,
        com: Vec3::from(com),
        inertia: Mat3::from_cols_array_2d(&inertia),
        axis: Vec3::from(axis),
        lo,
        hi,
        k,
        c: k * STANCE_DAMPING_S,
        stand,
        kind: if name == "rear" || name == "front" {
            Kind::Axial
        } else {
            Kind::Leg
        },
        paw: paw.map(|(c, r)| (Vec3::from(c), r)),
    }
}

/// Piece `p` of region `r`, a hinge to `parent` about X or Y in turn.
fn piece(r: &Region, p: usize, parent: Option<usize>, turn: &mut usize, head: bool) -> Seg {
    let n = r.pieces as f32;
    let a = r.from.lerp(r.to, p as f32 / n);
    let b = r.from.lerp(r.to, (p + 1) as f32 / n);
    let len = r.from.distance(r.to);
    let mass = r.share * MASS_KG / n;
    // A uniform rod's pieces: the cross-section's own gyration kept so the pieces sum to the row's
    // transverse inertia about its centre [E].
    let k_t = r.gyration * len;
    let section = (k_t * k_t - len * len / 12.0).max(0.0);
    let transverse = mass * (section + (len / n).powi(2) / 12.0);
    let long = mass * (LONG_AXIS_GYRATION_SHARE * k_t).powi(2);
    let u = (b - a).normalize();
    let uu = Mat3::from_cols(u * u.x, u * u.y, u * u.z);
    let inertia = (Mat3::IDENTITY - uu) * transverse + uu * long;
    let pitch = head || turn.is_multiple_of(2);
    if parent.is_some() {
        *turn += 1;
    }
    let joints = (r.joints / n).max(1.0);
    let range = if pitch {
        r.per_joint_deg.0
    } else {
        r.per_joint_deg.1
    };
    let range = (range * if head { 1.0 } else { joints }).to_radians();
    Seg {
        name: format!("{}_{p}", r.name),
        parent,
        origin: a,
        mass,
        com: (a + b) / 2.0,
        inertia,
        axis: if pitch { Vec3::X } else { Vec3::Y },
        lo: -range,
        hi: range,
        k: 0.0,
        c: 0.0,
        stand: 0.0,
        kind: Kind::Axial,
        paw: None,
    }
}

/// Each body's mass plus everything hanging below it.
fn subtree_masses(segs: &[Seg]) -> Vec<f32> {
    let mut m: Vec<f32> = segs.iter().map(|s| s.mass).collect();
    for i in (0..segs.len()).rev() {
        if let Some(p) = segs[i].parent {
            m[p] += m[i];
        }
    }
    m
}

/// Each body's origin and rotation with its hinges at `angles`, the root at rest; parents come first.
pub fn pose(segs: &[Seg], angles: &[f32]) -> Vec<(Vec3, Quat)> {
    let mut out: Vec<(Vec3, Quat)> = Vec::with_capacity(segs.len());
    for (i, s) in segs.iter().enumerate() {
        out.push(match s.parent {
            Some(p) => {
                let (pp, pr) = out[p];
                let turn = Quat::from_axis_angle(s.axis, angles[i]);
                (pp + pr * (s.origin - segs[p].origin), pr * turn)
            }
            None => (s.origin, Quat::IDENTITY),
        });
    }
    out
}

/// The standing pose, lifted so the lowest paw is `DROP_M` above the ground (y = 0).
pub fn start(segs: &[Seg]) -> Vec<(Vec3, Quat)> {
    let stand: Vec<f32> = segs.iter().map(|s| s.stand).collect();
    let pose = pose(segs, &stand);
    let lowest = segs
        .iter()
        .zip(&pose)
        .filter_map(|(s, (at, rot))| s.paw.map(|(c, r)| (*at + *rot * (c - s.origin)).y - r))
        .fold(f32::INFINITY, f32::min);
    let lift = Vec3::Y * (DROP_M - lowest);
    pose.into_iter().map(|(at, rot)| (at + lift, rot)).collect()
}

pub fn total_mass(segs: &[Seg]) -> f32 {
    segs.iter().map(|s| s.mass).sum()
}

/// The hinge's motor target at `t`: the standing angle, plus for axial hinges after `WAVE_FROM` a
/// travelling wave of `wave_rad()` (clamped to half the range) at `WAVE_HZ` [E: a motion to load the
/// solver, not a cat gait].
pub fn target(segs: &[Seg], i: usize, t: f32) -> f32 {
    let s = &segs[i];
    if s.kind != Kind::Axial || t < WAVE_FROM {
        return s.stand;
    }
    let amp = wave_rad().min(0.5 * s.hi.min(-s.lo));
    s.stand + amp * (std::f32::consts::TAU * WAVE_HZ * (t - WAVE_FROM) - 0.6 * i as f32).sin()
}

pub const WAVE_FROM: f32 = 1.5;
/// The wave's amplitude per hinge, rad: `WAVE_RAD` unless `main` sets another (`--wave`).
pub const WAVE_RAD: f32 = 0.075;
pub static WAVE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

fn wave_rad() -> f32 {
    *WAVE.get_or_init(|| WAVE_RAD)
}
pub const WAVE_HZ: f32 = 1.5;
