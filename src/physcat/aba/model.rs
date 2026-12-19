//! The articulated cat as the solver reads it, in f64: physcat's `BODY` (18 bodies, 17 hinges), or the
//! 31-body cat of `anatomy31` (its multi-axis joints as chains of hinges). Every body carries collision
//! shapes, avian colliders placed at its origin, with physcat's materials.

use avian3d::prelude::{Collider, Friction, Restitution};
use bevy::math::{DMat3, DVec3};
use bevy::prelude::*;

use crate::cat::skeleton::rest_root_space;
use crate::physcat::FRICTION;
use crate::physcat::anatomy31::Table;
use crate::physcat::body::{BODY, FRONT, REAR};
use crate::physcat::muscle::Group;
use crate::reference::CatReference;

use super::solver::{Ends, Spring};

/// One collision shape of a body.
#[derive(Debug, Clone)]
pub struct Shape {
    /// Built about `offset` from the body's origin, in the body's rest axes (rest root space).
    pub collider: Collider,
    pub offset: DVec3,
    pub friction: Friction,
    pub restitution: Restitution,
    /// The leg whose paw this shape is, when it is one.
    pub paw: Option<usize>,
}

/// One link and the hinge to its parent, everything in rest root space (`body.rs`'s conventions: the
/// link's origin is its hinge, and at rest every link is unrotated). A joint with several axes is a chain
/// of links at one origin, massless but for the last.
#[derive(Debug, Clone)]
pub struct Link {
    /// The body's name (`BODY`'s or `anatomy31`'s); a massless joint link is named `<body>.<axis>`.
    pub name: String,
    pub parent: Option<usize>,
    pub origin: DVec3,
    pub mass: f64,
    pub com: DVec3,
    /// About the centre of mass, root axes.
    pub inertia: DMat3,
    /// Hinge axis (root space) and angle limits from rest, rad; for a slide, its direction and travel
    /// limits from rest, m.
    pub axis: DVec3,
    pub lo: f64,
    pub hi: f64,
    pub shapes: Vec<Shape>,
    /// Whether the joint slides along `axis` (a prismatic joint), not turns about it.
    pub slide: bool,
    /// The joint's own passive mechanics, which no muscle cap limits.
    pub passive: Passive,
    /// Whether its muscles' caps are held to what the joint carries (`caps::link_cap`): the axial joints
    /// of `Tree::anatomy31_tissue`.
    pub carry_cap: bool,
}

/// A joint's passive mechanics: the spring and damper of its soft tissue about the rest pose (its angle
/// 0), τ = −k·θ − c·θ̇, acting implicitly as a drive does; and its armature, an inertia on the joint's
/// own coordinate (kg·m², or kg on a slide) that keeps the articulated-body pivot D = Sᵀ·Iᴬ·S + armature
/// away from 0 where a massless link of a multi-axis joint has its axis aligned with a later one's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Passive {
    /// N·m/rad.
    pub k: f64,
    /// N·m·s/rad.
    pub c: f64,
    pub armature: f64,
}

impl Passive {
    pub const NONE: Self = Self {
        k: 0.0,
        c: 0.0,
        armature: 0.0,
    };
}

impl Link {
    /// Whether this link is a body (it has mass), not one axis of a multi-axis joint.
    pub fn is_body(&self) -> bool {
        self.mass > 0.0
    }
}

/// Parents first.
#[derive(Debug, Clone)]
pub struct Tree {
    pub links: Vec<Link>,
}

pub fn d3(v: Vec3) -> DVec3 {
    v.as_dvec3()
}

fn dm3(m: Mat3) -> DMat3 {
    m.as_dmat3()
}

/// How far a slung scapula may slide each way along each axis from rest, m [E: twice the 10–20 mm
/// vertical travel of `joint_rom.scapula`].
pub const SLING_TRAVEL_M: f64 = 0.03;
/// How far a slung scapula may yaw and roll each way from rest, rad [E].
pub const SLING_TURN_RAD: f64 = 0.17;

/// An axial joint's armature, as a share of the inertia it carries at rest (`Passive::armature`) [E]. It
/// keeps the pivot of each massless link of a 3-axis joint at least this share of what it turns, whatever
/// the later axes' angles (at 90° of yaw a pitch axis lies along the roll axis and its pivot is otherwise
/// 0), and speeds the solve: on the 31-body cat under random capped targets 0, 0.03, 0.1 and 0.3 left
/// 9.0%, 4.1%, 2.4% and 2.1% of substeps at the sweep limit, at 380, 314, 267 and 249 µs a substep.
/// 0.1 is the knee; it slows each joint's own response to a torque by under 10%.
pub const AXIAL_ARMATURE_SHARE: f64 = 0.1;

/// The trunk halves' capsule radius and span, as physcat's harness collides them (`physcat::TRUNK_RADIUS_M`
/// and `physcat::trunk_span`), in f64.
const TRUNK_RADIUS_M: f64 = crate::physcat::TRUNK_RADIUS_M as f64;

fn trunk_span(seg: usize) -> (DVec3, DVec3) {
    let (a, b) = crate::physcat::trunk_span(seg);
    (d3(a), d3(b))
}

/// Rest-pose bone positions along the midline, root space: the polylines the axial shapes follow.
const TAIL: [&str; 9] = [
    "tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_7", "tail_8", "tail_tip",
];
const LUMBAR: [&str; 4] = ["pelvis", "lumbar_1", "lumbar_2", "thoracolumbar"];
const THORAX: [&str; 7] = [
    "thoracolumbar",
    "thoracic_1",
    "thoracic_2",
    "thoracic_3",
    "thoracic_4",
    "chest",
    "neck_1",
];
const NECK: [&str; 3] = ["neck_1", "neck_2", "head"];
const HEAD: [&str; 2] = ["head", "nose"];

fn polyline(bones: &[&str]) -> Vec<DVec3> {
    let rest = rest_root_space();
    bones.iter().map(|b| d3(rest[b].translation)).collect()
}

/// The point a share `t` of the way along a polyline by arc length.
fn along(points: &[DVec3], t: f64) -> DVec3 {
    let total: f64 = points.windows(2).map(|w| w[0].distance(w[1])).sum();
    let mut left = t.clamp(0.0, 1.0) * total;
    for w in points.windows(2) {
        let len = w[0].distance(w[1]);
        if left <= len && len > 0.0 {
            return w[0].lerp(w[1], left / len);
        }
        left -= len;
    }
    *points.last().expect("a point")
}

/// The part of a polyline between shares `a` and `b` of its length, ends included.
fn piece(points: &[DVec3], a: f64, b: f64) -> Vec<DVec3> {
    let total: f64 = points.windows(2).map(|w| w[0].distance(w[1])).sum();
    let mut out = vec![along(points, a)];
    let mut s = 0.0;
    for w in points.windows(2) {
        s += w[0].distance(w[1]);
        if s > a * total && s < b * total {
            out.push(w[1]);
        }
    }
    out.push(along(points, b));
    out
}

/// Skin radii, m: half the mean of `body_shape.measures`' girths or widths (conf E there). Limb girths are
/// the mean of the 15% and 85% sections; the head and neck are their widths, from the chest's depth
/// (`chest_depth_over_withers_height` × `body.withers_height_m`) through the shape ratios.
struct Radii {
    humerus: f64,
    forearm: f64,
    femur: f64,
    tibia: f64,
    tarsus: f64,
    tail: f64,
    neck: f64,
    head: f64,
}

impl Radii {
    fn get() -> Self {
        let r = CatReference::get();
        let m = |k: &str| r.value(&format!("body_shape.measures.{k}"));
        let girth = |bone: &str| {
            (m(&format!("{bone}_girth_top_m")) + m(&format!("{bone}_girth_bottom_m"))) / 4.0
        };
        let chest_depth = m("chest_depth_over_withers_height") * r.value("body.withers_height_m");
        let head_width =
            m("head_width_over_chest_width") * m("chest_width_over_chest_depth") * chest_depth;
        Self {
            humerus: girth("humerus"),
            forearm: girth("radius"),
            femur: girth("femur"),
            tibia: girth("tibia"),
            tarsus: girth("metatarsus"),
            tail: (m("tail_base_diameter_m") + m("tail_tip_diameter_m")) / 4.0,
            neck: m("neck_width_over_head_width") * head_width / 2.0,
            head: head_width / 2.0,
        }
    }

    /// A limb body's radius by its name (`scapula` rides inside the trunk at the shoulder: the humerus's [E]).
    fn limb(&self, name: &str) -> Option<f64> {
        let base = name.trim_end_matches("_l").trim_end_matches("_r");
        match base {
            "scapula" | "humerus" => Some(self.humerus),
            "forearm" => Some(self.forearm),
            "femur" => Some(self.femur),
            "tibia" => Some(self.tibia),
            "tarsus" => Some(self.tarsus),
            // A carrier has no bone of its own (design §2): its bone's body collides.
            _ => None,
        }
    }
}

/// Avian's default friction and restitution, which physcat's colliders without a material get (its trunk
/// capsules); paws get physcat's `FRICTION`.
fn body_material() -> (Friction, Restitution) {
    (Friction::default(), Restitution::default())
}

fn paw_material() -> (Friction, Restitution) {
    (Friction::new(FRICTION), Restitution::default())
}

/// A capsule from `a` to `b` (rest root space) on a body whose origin is `origin`.
fn capsule(origin: DVec3, a: DVec3, b: DVec3, radius: f64) -> Shape {
    let (friction, restitution) = body_material();
    Shape {
        collider: Collider::capsule_endpoints(
            radius as f32,
            (a - origin).as_vec3(),
            (b - origin).as_vec3(),
        ),
        offset: DVec3::ZERO,
        friction,
        restitution,
        paw: None,
    }
}

/// Capsules along a polyline, one per piece.
fn capsules(origin: DVec3, points: &[DVec3], radius: f64) -> Vec<Shape> {
    points
        .windows(2)
        .filter(|w| w[0].distance(w[1]) > 1e-6)
        .map(|w| capsule(origin, w[0], w[1], radius))
        .collect()
}

/// The head: a capsule from the skull's back towards the nose, its round end at the nose.
fn head_shape(origin: DVec3, from: DVec3, nose: DVec3, radius: f64) -> Shape {
    let len = from.distance(nose);
    let end = from.lerp(nose, ((len - radius) / len).max(0.5));
    capsule(origin, from, end, radius)
}

fn paw_shape(origin: DVec3, centre: DVec3, radius: f64, leg: usize) -> Shape {
    let (friction, restitution) = paw_material();
    Shape {
        collider: Collider::sphere(radius as f32),
        offset: centre - origin,
        friction,
        restitution,
        paw: Some(leg),
    }
}

/// A limb body's shapes in `BODY`: a capsule along its bone to the next joint (or to the paw's centre, so
/// it sits inside the paw sphere there), and the paw sphere.
fn limb_shapes(seg: usize, radii: &Radii) -> Vec<Shape> {
    let s = &BODY.segments[seg];
    let origin = d3(s.origin);
    let mut out = Vec::new();
    if let Some(radius) = radii.limb(s.name) {
        let end = match s.paw {
            Some((c, r)) => Some((d3(c), radius.min(f64::from(r)))),
            None => BODY
                .segments
                .iter()
                .position(|c| c.parent == Some(seg))
                .map(|c| (d3(BODY.segments[c].origin), radius)),
        };
        if let Some((end, radius)) = end {
            out.push(capsule(origin, origin, end, radius));
        }
    }
    if let (Some((c, r)), Some(leg)) = (s.paw, s.leg) {
        out.push(paw_shape(origin, d3(c), f64::from(r), leg));
    }
    out
}

/// The 18-body cat's axial shapes: the trunk halves' capsules as physcat collides them, the tail on the
/// rear half and the neck and head on the front.
fn trunk_shapes(seg: usize, radii: &Radii) -> Vec<Shape> {
    let origin = d3(BODY.segments[seg].origin);
    let (a, b) = trunk_span(seg);
    let mut out = vec![capsule(origin, a, b, TRUNK_RADIUS_M)];
    if seg == REAR {
        out.extend(capsules(origin, &polyline(&TAIL), radii.tail));
    } else {
        out.extend(capsules(origin, &polyline(&NECK), radii.neck));
        let head = polyline(&HEAD);
        out.push(head_shape(origin, head[0], head[1], radii.head));
    }
    out
}

/// Inertia with principal moments `moments` (long axis first) about a long axis `long`, root axes.
fn principal(long: DVec3, moments: [f64; 3]) -> DMat3 {
    let u = long.normalize_or(DVec3::NEG_Z);
    let uu = DMat3::from_cols(u * u.x, u * u.y, u * u.z);
    // The transverse pair: the table's two transverse radii are equal for every segment but none breaks
    // this; their mean stands for both.
    let t = (moments[1] + moments[2]) / 2.0;
    (DMat3::IDENTITY - uu) * t + uu * moments[0]
}

/// The passive sling's peak vertical load per forelimb, in body weights: the plate peak of a 90 cm drop
/// [M: Wang 2019, `landing.peak_vgrf_pct_bw_per_limb` 90 cm fore 138 %].
pub const SLING_PEAK_LOAD_BW: f64 = 1.38;
/// The slung scapula's vertical travel under that load, m [E from M: the top of `joint_rom.scapula`'s
/// 10–20 mm vertical travel, BoczekFuncke 1996 and English 1978].
pub const SLING_PEAK_TRAVEL_M: f64 = 0.02;

impl Tree {
    /// The link of this name, if any.
    pub fn index(&self, name: &str) -> Option<usize> {
        self.links.iter().position(|l| l.name == name)
    }

    /// The inertia link `i`'s joint turns at rest, kg·m²: every body below it in the tree about its axis
    /// through its origin.
    pub fn carried_inertia(&self, i: usize) -> f64 {
        let l = &self.links[i];
        let a = l.axis;
        self.carried(i)
            .map(|b| {
                let r = (b.com - l.origin).cross(a);
                a.dot(b.inertia * a) + b.mass * r.length_squared()
            })
            .sum()
    }

    /// The mass link `i`'s joint carries, kg, and its centre of mass at rest: every body below it in the
    /// tree.
    pub fn carried_mass(&self, i: usize) -> (f64, DVec3) {
        let (m, moment) = self.carried(i).fold((0.0, DVec3::ZERO), |(m, c), b| {
            (m + b.mass, c + b.com * b.mass)
        });
        (
            m,
            if m > 0.0 {
                moment / m
            } else {
                self.links[i].origin
            },
        )
    }

    /// Link `i` and every link below it in the tree.
    fn carried(&self, i: usize) -> impl Iterator<Item = &Link> {
        let mut below = vec![false; self.links.len()];
        below[i] = true;
        self.links
            .iter()
            .enumerate()
            .skip(i)
            .filter_map(move |(j, l)| {
                if j > i {
                    below[j] = l.parent.is_some_and(|p| below[p]);
                }
                below[j].then_some(l)
            })
    }

    /// The muscle group driving link `i`'s joint: the one owner of that mapping, for the cap models, the
    /// controllers and the learned env. A limb hinge is its `BODY` segment's group; an axial joint of the
    /// 31-body cat (`<segment>.pitch`, `<segment>.yaw`, then the segment's own link for its last axis) is
    /// `Group::Lumbar` for pitch (the sagittal epaxials and hypaxials) and `Group::AxialRollYaw` for yaw and
    /// roll (the bilateral obliques, multifidus and splenius). The root, a slung scapula's passive joints
    /// and any link of another tree have none.
    pub fn muscle_group(&self, i: usize) -> Option<Group> {
        let link = &self.links[i];
        link.parent?;
        if self.is_sling(i) {
            return None;
        }
        if let Some(s) = BODY.segments.iter().find(|s| s.name == link.name) {
            return s.hinge.map(|h| h.group);
        }
        let (id, axis) = match link.name.split_once('.') {
            Some((id, axis)) => (id, Some(axis)),
            None => (link.name.as_str(), None),
        };
        let segment = Table::get().segments.iter().find(|s| s.id == id)?;
        if segment.region.ends_with("limb") {
            return None;
        }
        let dof = match axis {
            Some(axis) => segment.dofs.iter().find(|d| d.name == axis)?,
            None => segment.dofs.last()?,
        };
        Some(if dof.name == "pitch" {
            Group::Lumbar
        } else {
            Group::AxialRollYaw
        })
    }

    /// Whether link `i` is one of a slung scapula's passive joints (its slides, yaw and roll): undriven,
    /// held by the sling (`Tree::sling`) alone.
    pub fn is_sling(&self, i: usize) -> bool {
        let name = &self.links[i].name;
        name.starts_with("scapula_") && name.contains('.')
    }

    /// The thoracic sling of a slung cat (`anatomy31_slung`), passive [E from M]: each side's scapula hung
    /// from the trunk by one-sided springs (pull rows).
    /// - Serratus ventralis thoracis, two straight lines from the scapula's upper caudal angle to the
    ///   ventral ribs of each thoracic segment, so the front's load reaches `thorax_1` past the `thorax_2`
    ///   hinge. They carry half the side's vertical stiffness and half its standing load.
    /// - The rest of the sling (the serratus's cranial part, the pectorals, rhomboids and trapezius,
    ///   whose lines this skeleton's scapula, sitting low beside the neck, cannot place to hold it) as
    ///   springs on the sling's own joints: each slide held both ways by a pair of one-sided springs,
    ///   preloaded so that with the lines they hold the standing load at the slides' zero; yaw and roll
    ///   likewise, unloaded.
    ///
    /// Stiffness: per side, vertically, `SLING_PEAK_LOAD_BW` body weights over `SLING_PEAK_TRAVEL_M` (the
    /// same along the other slides, and at half the scapula's length on its turns) [E from M]. The standing
    /// load: the front's share by the lever rule on the centre of mass between shoulders and hips, less
    /// the forelimb's own weight. Damping: critical on that load's mass, on the limb's for the turns [E].
    /// Cuff et al. 2016 (J Anat 229:128, Felidae forelimb and thoracic muscles) units replace this in M6.
    /// Empty for a tree with no slung scapula.
    pub fn sling(&self, gravity: f64) -> Vec<Spring> {
        let mut springs = Vec::new();
        let at = |name: &str| self.index(name).map(|i| self.links[i].origin);
        let (Some(th1), Some(th2), Some(neck1)) = (at("thorax_1"), at("thorax_2"), at("neck_1"))
        else {
            return springs;
        };
        let mass: f64 = self.links.iter().map(|l| l.mass).sum();
        let com = self
            .links
            .iter()
            .map(|l| l.com * l.mass)
            .fold(DVec3::ZERO, |a, b| a + b)
            / mass;
        let thorax_mid = [th1.lerp(th2, 0.5), th2.lerp(neck1, 0.5)];
        let r = TRUNK_RADIUS_M;
        let peak = SLING_PEAK_LOAD_BW * mass * gravity;
        let stiff = peak / SLING_PEAK_TRAVEL_M;
        for (side, sign) in [("l", -1.0), ("r", 1.0)] {
            let Some(scap) = self.index(&format!("scapula_{side}")) else {
                continue;
            };
            let (Some(shoulder), Some(hip)) = (
                at(&format!("fore_carrier_{side}")),
                at(&format!("hind_carrier_{side}")),
            ) else {
                continue;
            };
            let top = self.links[scap].origin;
            // The forelimb below the sling: the scapula and its subtree.
            let below = |i: usize| {
                let mut j = Some(i);
                while let Some(k) = j {
                    if k == scap {
                        return true;
                    }
                    j = self.links[k].parent;
                }
                false
            };
            let limb: f64 = (0..self.links.len())
                .filter(|&i| below(i))
                .map(|i| self.links[i].mass)
                .sum();
            let front = ((hip.z - com.z) / (hip.z - shoulder.z)).clamp(0.0, 1.0);
            let load = (0.5 * front * mass - limb).max(0.0) * gravity;
            let carried = load / gravity;
            // The serratus lines, to the ribs' ventral thirds [E], pretensioned by a vertical
            // pre-displacement x₀ (so each pulls in proportion to its slope) carrying half the load.
            let upper = top.lerp(shoulder, 0.25);
            let rib = |mid: DVec3| mid - DVec3::Y * 1.6 * r + DVec3::X * sign * r;
            let lines = [
                (rib(thorax_mid[0]), self.index("thorax_1")),
                (rib(thorax_mid[1]), self.index("thorax_2")),
            ];
            let vertical: f64 = lines
                .iter()
                .map(|(b, _)| (*b - upper).normalize().y.powi(2))
                .sum();
            let k_line = 0.5 * stiff / vertical;
            let x0 = 0.5 * load / (0.5 * stiff);
            // The lines' pull on the scapula at rest; the slides' preload makes up the rest, (0, −load, 0).
            let mut pull = DVec3::ZERO;
            for (at_b, body) in lines {
                let Some(b) = body else { continue };
                let u = (at_b - upper).normalize();
                let stretch = x0 * u.y.abs();
                pull += u * k_line * stretch;
                springs.push(Spring {
                    ends: Ends::Bodies {
                        a: scap,
                        at_a: upper,
                        b,
                        at_b,
                    },
                    k: k_line,
                    c: 2.0 * (k_line * carried).sqrt(),
                    rest: upper.distance(at_b) - stretch,
                });
            }
            let preload = DVec3::NEG_Y * load - pull;
            // Each sling joint's pair of springs, the slides' preloaded to `preload` along their axes.
            let lever = 0.5 * top.distance(shoulder);
            let turn = stiff * lever * lever;
            let joints = [
                ("x", stiff, preload.x, carried),
                ("y", 0.5 * stiff, preload.y, carried),
                ("z", stiff, preload.z, carried),
                ("yaw", turn, 0.0, limb * lever * lever),
                ("roll", turn, 0.0, limb * lever * lever),
            ];
            for (axis, k_pair, p, inertia) in joints {
                let Some(j) = self.index(&format!("scapula_{side}.{axis}")) else {
                    continue;
                };
                let k = 0.5 * k_pair;
                // The arm +1 spring pulls the scapula towards −axis with k·(q − r₊), the arm −1 one towards
                // +axis with k·(−q − r₋): their pull along +axis at q = 0 is k·(r₊ − r₋) = p.
                let s = p.abs() / (2.0 * k) + 0.001;
                let c = (k * inertia).sqrt();
                for (arm, rest) in [(1.0, -(s - p / (2.0 * k))), (-1.0, -(s + p / (2.0 * k)))] {
                    springs.push(Spring {
                        ends: Ends::Joints(vec![(j, arm)]),
                        k,
                        c,
                        rest,
                    });
                }
            }
        }
        springs
    }

    /// physcat's cat, every body colliding.
    pub fn cat() -> Self {
        let radii = Radii::get();
        let links = BODY
            .segments
            .iter()
            .enumerate()
            .map(|(i, s)| Link {
                name: s.name.to_string(),
                parent: s.parent,
                origin: d3(s.origin),
                mass: f64::from(s.mass),
                com: d3(s.com),
                inertia: dm3(s.inertia),
                axis: s.hinge.map_or(DVec3::X, |h| d3(h.axis)),
                lo: s.hinge.map_or(0.0, |h| f64::from(h.lo)),
                hi: s.hinge.map_or(0.0, |h| f64::from(h.hi)),
                shapes: if i == REAR || i == FRONT {
                    trunk_shapes(i, &radii)
                } else {
                    limb_shapes(i, &radii)
                },
                slide: false,
                passive: Passive::NONE,
                carry_cap: false,
            })
            .collect();
        Self { links }
    }

    /// The 31-body cat of `anatomy31`: its masses, centres of mass and principal inertias, and for the
    /// axial segments their joints' axes and ranges (pitch, yaw, roll as a chain of three hinges). Axial
    /// segments lie along the rest spine's bones by length, as the table's lump test lays them; each limb
    /// segment sits where `BODY`'s body of the same name does, with its hinge (`joint_rom`'s ranges, the
    /// table's `included` angles being the same source in another convention).
    ///
    /// Its joints have no passive tissue (`Passive::NONE`): the hand-tuned 31-body controllers (axial,
    /// getup, righting, landing, jump) were tuned on it and give the spine's tissue through their own laws.
    pub fn anatomy31() -> Self {
        Self::build31(false, false)
    }

    /// The 31-body cat of `anatomy31` with its axial joints' own tissue, for the learned skills: each
    /// axial hinge's passive spring (the table's stiffness, N·m/rad) and damper (the table's damping ratio,
    /// 0.5 where it gives none, on the inertia the hinge carries), its armature (`AXIAL_ARMATURE_SHARE` of
    /// that inertia), and its muscles' caps held to what it carries (`carry_cap`, `caps::link_cap`).
    pub fn anatomy31_tissue() -> Self {
        Self::build31(false, true)
    }

    /// The 31-body cat with each scapula slung, not hinged: its joint to the thorax is three slides
    /// (`SLING_TRAVEL_M` each way) then yaw and roll (`SLING_TURN_RAD` each way) before its pitch hinge, as
    /// massless links named `scapula_<side>.<axis>`, for the sling muscles (soft rows) to hold. The thoracic
    /// sling: the forelimb has no bony joint to the trunk (the synsarcosis).
    pub fn anatomy31_slung() -> Self {
        Self::build31(true, false)
    }

    fn build31(sling: bool, with_tissue: bool) -> Self {
        let table = Table::get();
        let kg = table.reference_mass_kg;
        let radii = Radii::get();
        let spans: [(&str, Vec<DVec3>, f64); 5] = [
            ("lumbar", polyline(&LUMBAR), 0.0),
            ("thorax", polyline(&THORAX), 0.0),
            ("neck", polyline(&NECK), radii.neck),
            ("head", polyline(&HEAD), radii.head),
            ("tail", polyline(&TAIL), radii.tail),
        ];
        // Each axial segment's (start, end) share of its region's span, by length.
        let mut share = vec![(0.0, 0.0); table.segments.len()];
        for (region, _, _) in &spans {
            let members: Vec<usize> = (0..table.segments.len())
                .filter(|i| table.segments[*i].region == *region)
                .collect();
            let total: f64 = members.iter().map(|i| table.segments[*i].length_m).sum();
            let mut done = 0.0;
            for i in members {
                let len = table.segments[i].length_m;
                share[i] = (done / total, (done + len) / total);
                done += len;
            }
        }
        let mut links: Vec<Link> = Vec::new();
        // By link: an axial joint's passive stiffness, N·m/rad, and damping ratio, from the table.
        let mut tissue: Vec<Option<(f64, f64)>> = Vec::new();
        // Each table segment's link (the last of its joint's chain).
        let mut link_of = vec![usize::MAX; table.segments.len()];
        for (i, s) in table.segments.iter().enumerate() {
            let mass = s.mass_kg(kg);
            let moments = s.inertia_kgm2(kg);
            let (origin, com, long, shapes, axes) = match spans.iter().find(|sp| sp.0 == s.region) {
                Some((region, points, radius)) => {
                    let (a, b) = share[i];
                    let origin = along(points, a);
                    let end = along(points, b);
                    let com = along(points, a + (b - a) * s.com_from_proximal_m / s.length_m);
                    let shapes = match *region {
                        // The trunk: physcat's trunk capsule radius, along the spine dropped by it.
                        "lumbar" | "thorax" => {
                            let down = DVec3::Y * TRUNK_RADIUS_M;
                            let line: Vec<DVec3> =
                                piece(points, a, b).iter().map(|p| *p - down).collect();
                            capsules(origin, &line, TRUNK_RADIUS_M)
                        }
                        "head" => vec![head_shape(origin, origin, end, *radius)],
                        _ => capsules(origin, &piece(points, a, b), *radius),
                    };
                    let axes: Vec<(String, DVec3, f64, f64, bool)> = s
                        .dofs
                        .iter()
                        .map(|d| {
                            let axis = DVec3::from_array(d.axis);
                            let lo = (d.lo_deg - d.rest_deg).to_radians();
                            let hi = (d.hi_deg - d.rest_deg).to_radians();
                            (d.name.clone(), axis, lo, hi, false)
                        })
                        .collect();
                    (origin, com, end - origin, shapes, axes)
                }
                None => {
                    let seg = BODY
                        .segments
                        .iter()
                        .position(|b| b.name == s.id)
                        .unwrap_or_else(|| panic!("no BODY segment {}", s.id));
                    let b = &BODY.segments[seg];
                    let origin = d3(b.origin);
                    // The bone's far end: the next joint down the leg with its own place, or the paw.
                    let mut end = None;
                    let mut at = seg;
                    while end.is_none() {
                        if let Some((c, _)) = BODY.segments[at].paw {
                            end = Some(d3(c));
                        } else {
                            at = BODY
                                .segments
                                .iter()
                                .position(|c| c.parent == Some(at))
                                .expect("a limb ends in a paw");
                            let o = d3(BODY.segments[at].origin);
                            if o.distance(origin) > 1e-6 {
                                end = Some(o);
                            }
                        }
                    }
                    let end = end.expect("an end");
                    let com = origin.lerp(end, s.com_from_proximal_m / s.length_m);
                    let hinge = b.hinge.expect("a limb hinge");
                    let mut axes = Vec::new();
                    if sling && s.id.starts_with("scapula_") {
                        let (t, r) = (SLING_TRAVEL_M, SLING_TURN_RAD);
                        for (name, axis) in [("x", DVec3::X), ("y", DVec3::Y), ("z", DVec3::Z)] {
                            axes.push((name.to_string(), axis, -t, t, true));
                        }
                        axes.push(("yaw".to_string(), DVec3::Y, -r, r, false));
                        axes.push(("roll".to_string(), DVec3::Z, -r, r, false));
                    }
                    axes.push((
                        "hinge".to_string(),
                        d3(hinge.axis),
                        f64::from(hinge.lo),
                        f64::from(hinge.hi),
                        false,
                    ));
                    (origin, com, end - origin, limb_shapes(seg, &radii), axes)
                }
            };
            let mut parent = s.parent.map(|p| link_of[p]);
            let count = axes.len();
            for (k, (axis_name, axis, lo, hi, slide)) in axes.into_iter().enumerate() {
                let last = k + 1 == count;
                tissue.push(
                    s.dofs
                        .iter()
                        .find(|d| d.name == axis_name && !s.region.ends_with("limb"))
                        .and_then(|d| d.stiffness_nm_per_rad)
                        .map(|k| (k, s.damping_ratio.unwrap_or(0.5))),
                );
                links.push(Link {
                    name: if last {
                        s.id.clone()
                    } else {
                        format!("{}.{axis_name}", s.id)
                    },
                    parent,
                    origin,
                    mass: if last { mass } else { 0.0 },
                    com,
                    inertia: if last {
                        principal(long, moments)
                    } else {
                        DMat3::ZERO
                    },
                    axis,
                    lo,
                    hi,
                    shapes: if last { shapes.clone() } else { Vec::new() },
                    slide,
                    passive: Passive::NONE,
                    carry_cap: false,
                });
                parent = Some(links.len() - 1);
            }
            if count == 0 {
                links.push(Link {
                    name: s.id.clone(),
                    parent: None,
                    origin,
                    mass,
                    com,
                    inertia: principal(long, moments),
                    axis: DVec3::X,
                    lo: 0.0,
                    hi: 0.0,
                    shapes,
                    slide: false,
                    passive: Passive::NONE,
                    carry_cap: false,
                });
                tissue.push(None);
            }
            link_of[i] = links.len() - 1;
        }
        let mut tree = Self { links };
        if !with_tissue {
            return tree;
        }
        for (i, t) in tissue.into_iter().enumerate() {
            let Some((k, zeta)) = t else { continue };
            let carried = tree.carried_inertia(i);
            tree.links[i].passive = Passive {
                k,
                c: 2.0 * zeta * (k * carried).sqrt(),
                armature: AXIAL_ARMATURE_SHARE * carried,
            };
            tree.links[i].carry_cap = true;
        }
        tree
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 31-body tree: 31 bodies, parents first, the table's mass, and every body colliding.
    #[test]
    fn anatomy31_tree() {
        let tree = Tree::anatomy31();
        let bodies: Vec<&Link> = tree.links.iter().filter(|l| l.is_body()).collect();
        assert_eq!(bodies.len(), 31);
        for (i, l) in tree.links.iter().enumerate() {
            assert!(
                l.parent.is_none_or(|p| p < i),
                "{} before its parent",
                l.name
            );
            assert_eq!(
                l.is_body(),
                !l.shapes.is_empty() || l.name.contains("carrier"),
                "{}",
                l.name
            );
        }
        let table = Table::get();
        let mass: f64 = bodies.iter().map(|l| l.mass).sum();
        let want: f64 = table
            .segments
            .iter()
            .map(|s| s.mass_kg(table.reference_mass_kg))
            .sum();
        assert!((mass - want).abs() < 1e-9);
        // The rest pose's centre of mass is close to the 18-body cat's.
        let com = bodies.iter().map(|l| l.com * l.mass).sum::<DVec3>() / mass;
        assert!(
            com.distance(d3(BODY.com())) < 0.01,
            "{com} vs {}",
            BODY.com()
        );
    }

    /// Each link's muscle group: the 18-body cat's are `BODY`'s; the 31-body cat's limb hinges are their
    /// `BODY` segments', each axial segment's pitch is `Lumbar` and its yaw and roll `AxialRollYaw`, and a
    /// slung scapula's passive joints have none.
    #[test]
    fn muscle_groups() {
        let cat = Tree::cat();
        for (i, s) in BODY.segments.iter().enumerate() {
            assert_eq!(cat.muscle_group(i), s.hinge.map(|h| h.group), "{}", s.name);
        }
        for tree in [Tree::anatomy31(), Tree::anatomy31_slung()] {
            let mut count = (0, 0);
            for (i, l) in tree.links.iter().enumerate() {
                let g = tree.muscle_group(i);
                match BODY.segments.iter().find(|s| s.name == l.name) {
                    Some(s) => assert_eq!(g, s.hinge.map(|h| h.group), "{}", l.name),
                    None if tree.is_sling(i) || l.parent.is_none() => assert_eq!(g, None),
                    None => match g {
                        Some(Group::Lumbar) => {
                            assert!(l.name.ends_with(".pitch") && l.axis == DVec3::X);
                            count.0 += 1;
                        }
                        Some(Group::AxialRollYaw) => {
                            assert!(l.axis.x == 0.0, "{}", l.name);
                            count.1 += 1;
                        }
                        other => panic!("{} has {other:?}", l.name),
                    },
                }
            }
            assert_eq!(count, (14, 28));
        }
    }

    /// Every body of the 18-body cat collides, and the paws are its lowest points standing.
    #[test]
    fn cat_bodies_all_collide() {
        let tree = Tree::cat();
        for l in &tree.links {
            assert!(
                !l.shapes.is_empty() || l.name.contains("carrier"),
                "{} has no shape",
                l.name
            );
        }
        assert_eq!(
            tree.links
                .iter()
                .flat_map(|l| &l.shapes)
                .filter(|s| s.paw.is_some())
                .count(),
            4
        );
    }
}
