//! The reduced cat (design §2): 18 rigid bodies joined by 17 one-axis hinges, a sub-tree of the skeleton
//! made by fusing joints. Everything comes from the one owners: segment places from `cat::skeleton::BONES`
//! (the rest pose, standing at mid-stance), masses and radii of gyration from `telemetry::joints::MASSES`
//! times `body.mass_kg`, and ranges of motion from `joint_rom`.
//!
//! - Each body's origin is its hinge (its proximal joint); at rest every body is unrotated, so a hinge's
//!   angle is its turn from the rest pose. The rear half's origin is the pelvis bone, between the hips.
//! - Sagittal hinges turn about +X (the cat's right): + swings the distal end forward (and, for the lumbar
//!   hinge, tips the front half up). Ab/adduction hinges turn about the cat's long axis, signed per side so
//!   that + abducts (moves the paw out).
//! - A carrier (design §2) takes `CARRIER_SHARE` of its bone's mass and inertia, about the bone's centre
//!   of mass; the bone's body keeps the rest.
//! - Bones ride the body of the segment they lie on: the spine up to (not including) `thoracolumbar`, the
//!   pelvis and the tail ride the rear half; `thoracolumbar` (the lumbar hinge's bone) and everything ahead
//!   of it ride the front half.

use std::collections::HashMap;
use std::sync::LazyLock;

use bevy::prelude::*;

use super::muscle::Group;
use crate::cat::skeleton::{BONES, rest_root_space};
use crate::reference::CatReference;
use crate::telemetry::joints::{LEGS, Limb, MASSES, Side, Skeleton};

/// Share of a limb bone's mass and inertia its carrier takes (design §2, [E]).
pub const CARRIER_SHARE: f32 = 0.25;
/// The standing pose's re-extension: done when the pad is this close to its place, m, within this many
/// steps.
const RE_EXTEND_M: f32 = 1e-6;
const RE_EXTEND_ITERATIONS: usize = 20;
/// Paw sphere radii, m (design §2).
pub const FORE_PAW_RADIUS_M: f32 = 0.012;
pub const HIND_PAW_RADIUS_M: f32 = 0.010;
/// Radius of gyration about a segment's long axis as a share of the transverse one, [E]: `MASSES` gives
/// only the transverse radius, and limb segments are slender.
const LONG_AXIS_GYRATION_SHARE: f32 = 0.35;
/// Ab/adduction range, deg, out and in from rest [E]: `joint_rom` has no ab/adduction.
const ABDUCTION_DEG: f32 = 40.0;
const ADDUCTION_DEG: f32 = 20.0;
/// Lumbar pitch range, deg, ventroflexion and dorsiflexion from rest [E]: seven lumbar joints at
/// `joint_rom.spine.sagittal_per_joint_deg`'s low end, flexion reaching further (knees to elbows).
const LUMBAR_FLEX_DEG: f32 = 45.0;
const LUMBAR_EXTEND_DEG: f32 = 25.0;

/// One body of the reduced cat.
#[derive(Debug, Clone)]
pub struct Segment {
    pub name: &'static str,
    pub parent: Option<usize>,
    /// Its hinge (proximal joint) in rest root space; the body's origin.
    pub origin: Vec3,
    pub mass: f32,
    /// Centre of mass, rest root space.
    pub com: Vec3,
    /// Inertia tensor about the centre of mass, root axes, kg·m².
    pub inertia: Mat3,
    pub hinge: Option<Hinge>,
    /// The paw sphere: centre in rest root space and radius. Its bottom is `pad` in the standing pose.
    pub paw: Option<(Vec3, f32)>,
    /// Where the paw meets the ground, rest root space: under the toe tip's pad, on the rest ground plane.
    pub pad: Option<Vec3>,
    /// The leg (index into `LEGS`) this segment belongs to.
    pub leg: Option<usize>,
}

/// The hinge joining a segment to its parent.
#[derive(Debug, Clone, Copy)]
pub struct Hinge {
    /// Axis in root space (the same in both bodies at rest).
    pub axis: Vec3,
    /// Angle limits from rest, rad.
    pub lo: f32,
    pub hi: f32,
    pub group: Group,
}

/// The reduced cat: segments parents first.
#[derive(Debug, Clone)]
pub struct Body {
    pub segments: Vec<Segment>,
    /// Each bone's segment.
    pub bone_segment: HashMap<&'static str, usize>,
    /// Each leg's segments, proximal first (LEGS order).
    pub legs: [Vec<usize>; 4],
    pub total_mass: f32,
}

/// The paw track a standing body is built at (the reference's two measured stances).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stance {
    /// Quiet standing at the cat's preferred stance: 8 cm across at both girdles
    /// (`body.paw_track_width_stance_m`, Stapley et al. 2002). The 31-body learning cat stands here.
    Quiet,
    /// The stance cats take against ±15° roll tilts: 8 cm fore, 15 cm hind (`body.paw_track_width_tilt_m`,
    /// Deliagina et al. 2006). The 18-body (and the game's 31-body, which runs its get-up) stays here:
    /// its controller, gates, landing, get-up and jump were tuned on it.
    Tilt,
}

impl Stance {
    fn track_key(self) -> &'static str {
        match self {
            Stance::Quiet => "body.paw_track_width_stance_m",
            Stance::Tilt => "body.paw_track_width_tilt_m",
        }
    }
}

pub const REAR: usize = 0;
pub const FRONT: usize = 1;

/// The one reduced body, built from the skeleton and `MASSES`.
pub static BODY: LazyLock<Body> = LazyLock::new(build);

impl Body {
    pub fn index(&self, name: &str) -> usize {
        self.segments
            .iter()
            .position(|s| s.name == name)
            .unwrap_or_else(|| panic!("no segment {name}"))
    }

    /// The whole body's centre of mass at rest.
    pub fn com(&self) -> Vec3 {
        self.segments.iter().map(|s| s.com * s.mass).sum::<Vec3>() / self.total_mass
    }

    /// Each hinge's angle in the 18-body's standing posture: `standing_angles_at(Stance::Tilt)`, the track
    /// its controller, gates, landing, get-up and jump were tuned on.
    pub fn standing_angles(&self) -> Vec<f32> {
        self.standing_angles_at(Stance::Tilt)
    }

    /// Each hinge's angle standing at `stance`'s track, by segment: ab/adduction turns the whole limb at its
    /// girdle (its own geometry unchanged, dossier §1.4) to the reference track width; the turn lifts the
    /// paw, so the leg's pitch hinges then re-extend it until its pad is back on the ground plane under its
    /// girdle (`girdle`), as a standing cat's legs are.
    pub fn standing_angles_at(&self, stance: Stance) -> Vec<f32> {
        let reference = CatReference::get();
        let mut angles = vec![0.0; self.segments.len()];
        for (leg, segs) in self.legs.iter().enumerate() {
            let (_, limb, side) = LEGS[leg];
            let limb = match limb {
                Limb::Fore => "fore",
                Limb::Hind => "hind",
            };
            let track = reference.value(&format!("{}.{limb}", stance.track_key())) as f32;
            let out = match side {
                Side::Left => -1.0,
                Side::Right => 1.0,
            };
            let paw_seg = *segs.last().expect("a leg");
            let paw = self.segments[paw_seg].pad.expect("pad");
            let carrier = *segs
                .iter()
                .find(|i| {
                    matches!(
                        self.segments[**i].hinge.map(|h| h.group),
                        Some(Group::ForeAbduction | Group::HindAbduction)
                    )
                })
                .expect("an ab/adduction hinge");
            let hinge = self.segments[carrier].hinge.expect("hinge");
            // The paw swung about the hinge's (±Z) axis until it is half the track out from the midline.
            let d = paw - self.segments[carrier].origin;
            let reach = d.xy().length();
            let want =
                ((out * track / 2.0 - self.segments[carrier].origin.x) / reach).clamp(-1.0, 1.0);
            let beta = want.asin() - d.x.atan2(-d.y);
            angles[carrier] = beta * hinge.axis.z;
            self.re_extend(leg, &mut angles);
        }
        angles
    }

    /// Each leg's paw centre standing at `stance`'s track.
    pub fn standing_paws_at(&self, stance: Stance) -> [Vec3; 4] {
        let pose = self.pose(&self.standing_angles_at(stance));
        std::array::from_fn(|leg| {
            let i = *self.legs[leg].last().expect("a leg");
            let (c, _) = self.segments[i].paw.expect("paw");
            pose[i].0 + pose[i].1 * (c - self.segments[i].origin)
        })
    }

    /// Moves `leg`'s pitch hinges (least-norm Gauss–Newton in height and along the body) until its pad is
    /// on the rest ground plane under its girdle.
    fn re_extend(&self, leg: usize, angles: &mut [f32]) {
        let segs = &self.legs[leg];
        let paw_seg = *segs.last().expect("a leg");
        let pad = self.segments[paw_seg].pad.expect("pad");
        let pitch: Vec<usize> = segs
            .iter()
            .copied()
            .filter(|i| {
                !matches!(
                    self.segments[*i].hinge.map(|h| h.group),
                    Some(Group::ForeAbduction | Group::HindAbduction)
                )
            })
            .collect();
        for _ in 0..RE_EXTEND_ITERATIONS {
            let pose = self.pose(angles);
            let at =
                |i: usize, rest: Vec3| pose[i].0 + pose[i].1 * (rest - self.segments[i].origin);
            let now = at(paw_seg, pad);
            let error = Vec2::new(-now.y, pose[self.girdle(leg)].0.z - now.z);
            if error.length() < RE_EXTEND_M {
                return;
            }
            // Each pitch hinge's pull on the pad, in (height, along) .
            let columns: Vec<Vec2> = pitch
                .iter()
                .map(|&i| {
                    let p = self.segments[i].parent.expect("leg parent");
                    let axis = pose[p].1 * self.segments[i].hinge.expect("hinge").axis;
                    let v = axis.cross(now - pose[i].0);
                    Vec2::new(v.y, v.z)
                })
                .collect();
            let gram = columns
                .iter()
                .fold(Mat2::ZERO, |m, c| m + Mat2::from_cols(*c * c.x, *c * c.y));
            let y = gram.inverse() * error;
            for (&i, c) in pitch.iter().zip(&columns) {
                angles[i] += c.dot(y);
            }
        }
        panic!("leg {leg}'s pad did not reach the ground");
    }

    /// Each segment's origin and rotation with its hinges at `angles` (by segment), the root at rest.
    pub fn pose(&self, angles: &[f32]) -> Vec<(Vec3, Quat)> {
        let mut out: Vec<(Vec3, Quat)> = Vec::with_capacity(self.segments.len());
        for (i, seg) in self.segments.iter().enumerate() {
            out.push(match (seg.parent, seg.hinge) {
                (Some(p), hinge) => {
                    let (pp, pr) = out[p];
                    let turn =
                        hinge.map_or(Quat::IDENTITY, |h| Quat::from_axis_angle(h.axis, angles[i]));
                    (pp + pr * (seg.origin - self.segments[p].origin), pr * turn)
                }
                (None, _) => (seg.origin, Quat::IDENTITY),
            });
        }
        out
    }

    /// The segment at `leg`'s girdle: the shoulder (the humerus's head) or the hip (the femur's head).
    pub fn girdle(&self, leg: usize) -> usize {
        match LEGS[leg].1 {
            Limb::Fore => self.legs[leg][1],
            Limb::Hind => self.legs[leg][0],
        }
    }

    /// Each leg's paw centre in the 18-body's standing posture (`Stance::Tilt`).
    pub fn standing_paws(&self) -> [Vec3; 4] {
        self.standing_paws_at(Stance::Tilt)
    }

    /// Each leg's share of body weight standing still at rest, from the centre of mass between the hips
    /// and shoulders (each girdle's share split evenly between its legs).
    pub fn standing_loads(&self) -> [f32; 4] {
        let hip = self.segments[self.girdle(2)].origin.z;
        let shoulder = self.segments[self.girdle(0)].origin.z;
        let fore = (self.com().z - hip) / (shoulder - hip);
        [
            fore / 2.0,
            fore / 2.0,
            (1.0 - fore) / 2.0,
            (1.0 - fore) / 2.0,
        ]
    }
}

fn side_name(side: Side) -> &'static str {
    match side {
        Side::Left => "l",
        Side::Right => "r",
    }
}

fn leaked(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// The part a `MASSES` row's mass goes to, by its proximal joint, as (segment, carrier share applies).
fn part_of(from: &str) -> (&'static str, bool) {
    match from {
        "pelvis" | "tail_base" => ("rear", false),
        "thoracolumbar" | "neck_base" | "head" => ("front", false),
        "scapula_top" => ("scapula", false),
        "shoulder" => ("humerus", true),
        "elbow" | "carpus" => ("forearm", false),
        "hip" => ("femur", true),
        "stifle" => ("tibia", false),
        "hock" => ("tarsus", false),
        other => panic!("MASSES row from `{other}` has no physcat segment"),
    }
}

/// The segment (without side) a bone rides.
fn bone_part(bone: &str) -> &'static str {
    let base = bone.trim_end_matches("_l").trim_end_matches("_r");
    match base {
        "pelvis" | "lumbar_1" | "lumbar_2" => "rear",
        b if b.starts_with("tail") => "rear",
        "scapula" => "scapula",
        "humerus" => "humerus",
        "radius" | "front_paw" | "front_toes" | "front_toe_tip" => "forearm",
        "femur" => "femur",
        "tibia" => "tibia",
        "tarsus" | "hind_paw" | "hind_toes" => "tarsus",
        _ => "front",
    }
}

/// Inertia of a rod-like segment about its centre of mass: transverse radius `k_t`, long axis `u`.
fn rod_inertia(mass: f32, u: Vec3, k_t: f32) -> Mat3 {
    let it = mass * k_t * k_t;
    let il = it * LONG_AXIS_GYRATION_SHARE * LONG_AXIS_GYRATION_SHARE;
    let uu = Mat3::from_cols(u * u.x, u * u.y, u * u.z);
    (Mat3::IDENTITY - uu) * it + uu * il
}

/// `inertia` about a point `d` away from the centre of mass of `mass`.
fn shifted(inertia: Mat3, mass: f32, d: Vec3) -> Mat3 {
    let dd = Mat3::from_cols(d * d.x, d * d.y, d * d.z);
    inertia + (Mat3::IDENTITY * d.length_squared() - dd) * mass
}

fn build() -> Body {
    let reference = CatReference::get();
    let total = reference.value("body.mass_kg") as f32;
    let rest = rest_root_space();
    let rest_map: std::collections::BTreeMap<String, Transform> =
        rest.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    let skeleton = Skeleton(&rest_map);
    let at = |bone: &str| rest[bone].translation;

    // (name, parent, origin, hinge axis and group, leg)
    type Plan = (
        &'static str,
        Option<&'static str>,
        Vec3,
        Option<(Vec3, Group)>,
        Option<usize>,
    );
    let mut plan: Vec<Plan> = vec![
        ("rear", None, at("pelvis"), None, None),
        (
            "front",
            Some("rear"),
            at("thoracolumbar"),
            Some((Vec3::X, Group::Lumbar)),
            None,
        ),
    ];
    for (leg, (_, limb, side)) in LEGS.iter().enumerate() {
        let s = side_name(*side);
        let name = |base: &str| leaked(format!("{base}_{s}"));
        // + abducts: the paw moves out, to -X on the left.
        let out_axis = match side {
            Side::Left => Vec3::Z,
            Side::Right => Vec3::NEG_Z,
        };
        let out_axis = -out_axis;
        match limb {
            Limb::Fore => {
                let shoulder = at(name("humerus"));
                plan.extend([
                    (
                        name("scapula"),
                        Some("front"),
                        at(name("scapula")),
                        Some((Vec3::X, Group::Scapula)),
                        Some(leg),
                    ),
                    (
                        name("fore_carrier"),
                        Some(name("scapula")),
                        shoulder,
                        Some((out_axis, Group::ForeAbduction)),
                        Some(leg),
                    ),
                    (
                        name("humerus"),
                        Some(name("fore_carrier")),
                        shoulder,
                        Some((Vec3::X, Group::Shoulder)),
                        Some(leg),
                    ),
                    (
                        name("forearm"),
                        Some(name("humerus")),
                        at(name("radius")),
                        Some((Vec3::X, Group::Elbow)),
                        Some(leg),
                    ),
                ]);
            }
            Limb::Hind => {
                let hip = at(name("femur"));
                plan.extend([
                    (
                        name("hind_carrier"),
                        Some("rear"),
                        hip,
                        Some((out_axis, Group::HindAbduction)),
                        Some(leg),
                    ),
                    (
                        name("femur"),
                        Some(name("hind_carrier")),
                        hip,
                        Some((Vec3::X, Group::Hip)),
                        Some(leg),
                    ),
                    (
                        name("tibia"),
                        Some(name("femur")),
                        at(name("tibia")),
                        Some((Vec3::X, Group::Knee)),
                        Some(leg),
                    ),
                    (
                        name("tarsus"),
                        Some(name("tibia")),
                        at(name("tarsus")),
                        Some((Vec3::X, Group::Ankle)),
                        Some(leg),
                    ),
                ]);
            }
        }
    }

    let index = |name: &str| plan.iter().position(|p| p.0 == name).expect("planned");
    let mut mass = vec![0.0f32; plan.len()];
    let mut moment = vec![Vec3::ZERO; plan.len()];
    // Mass pieces: (segment, mass, centre, inertia about its centre).
    let mut pieces: Vec<(usize, f32, Vec3, Mat3)> = Vec::new();
    for row in MASSES {
        let sides: &[Side] = if row.sided {
            &[Side::Left, Side::Right]
        } else {
            &[Side::Left]
        };
        for side in sides {
            let a = skeleton.point(row.from, *side).expect("mass joint");
            let b = skeleton.point(row.to, *side).expect("mass joint");
            let m = row.fraction * total;
            let c = a.lerp(b, row.com);
            let inertia = rod_inertia(
                m,
                (b - a).normalize(),
                row.radius_of_gyration * a.distance(b),
            );
            let (part, carried) = part_of(row.from);
            let s = side_name(*side);
            let segment = if row.sided {
                index(&format!("{part}_{s}"))
            } else {
                index(part)
            };
            if carried {
                let carrier = match part {
                    "humerus" => format!("fore_carrier_{s}"),
                    _ => format!("hind_carrier_{s}"),
                };
                let share = CARRIER_SHARE;
                pieces.push((index(&carrier), m * share, c, inertia * share));
                pieces.push((segment, m * (1.0 - share), c, inertia * (1.0 - share)));
            } else {
                pieces.push((segment, m, c, inertia));
            }
        }
    }
    for (seg, m, c, _) in &pieces {
        mass[*seg] += m;
        moment[*seg] += *c * *m;
    }
    let com: Vec<Vec3> = (0..plan.len()).map(|i| moment[i] / mass[i]).collect();
    let mut inertia = vec![Mat3::ZERO; plan.len()];
    for (seg, m, c, i) in &pieces {
        inertia[*seg] += shifted(*i, *m, *c - com[*seg]);
    }

    let mut bone_segment = HashMap::new();
    for def in BONES.iter() {
        let part = bone_part(def.name);
        let name = if def.name.ends_with("_l") && part != "front" && part != "rear" {
            format!("{part}_l")
        } else if def.name.ends_with("_r") && part != "front" && part != "rear" {
            format!("{part}_r")
        } else {
            part.to_string()
        };
        bone_segment.insert(def.name, index(&name));
    }

    let mut segments: Vec<Segment> = plan
        .iter()
        .enumerate()
        .map(|(i, (name, parent, origin, hinge, leg))| Segment {
            name,
            parent: parent.map(index),
            origin: *origin,
            mass: mass[i],
            com: com[i],
            inertia: inertia[i],
            hinge: hinge.map(|(axis, group)| Hinge {
                axis,
                lo: 0.0,
                hi: 0.0,
                group,
            }),
            paw: None,
            pad: None,
            leg: *leg,
        })
        .collect();
    for (leg, (_, limb, side)) in LEGS.iter().enumerate() {
        let s = side_name(*side);
        let (seg, tip, r) = match limb {
            Limb::Fore => (
                format!("forearm_{s}"),
                format!("front_toe_tip_{s}"),
                FORE_PAW_RADIUS_M,
            ),
            Limb::Hind => (
                format!("tarsus_{s}"),
                format!("hind_toes_{s}"),
                HIND_PAW_RADIUS_M,
            ),
        };
        let seg = index(&seg);
        segments[seg].pad = Some(rest[tip.as_str()].translation.with_y(0.0));
        segments[seg].paw = Some((Vec3::ZERO, r));
        let _ = leg;
    }
    let legs = std::array::from_fn(|leg| {
        segments
            .iter()
            .enumerate()
            .filter(|(_, s)| s.leg == Some(leg))
            .map(|(i, _)| i)
            .collect()
    });
    let mut body = Body {
        total_mass: mass.iter().sum(),
        segments,
        bone_segment,
        legs,
    };
    let limits: Vec<(f32, f32)> = (0..body.segments.len())
        .map(|i| limits_of(&body, i))
        .collect();
    for (seg, (lo, hi)) in body.segments.iter_mut().zip(limits) {
        if let Some(h) = seg.hinge.as_mut() {
            h.lo = lo;
            h.hi = hi;
        }
    }
    // Each paw sphere stands on its pad: its centre a radius above it along the ground's normal in the
    // standing pose.
    let pose = body.pose(&body.standing_angles());
    for (seg, (_, rot)) in body.segments.iter_mut().zip(pose) {
        if let (Some(pad), Some((_, r))) = (seg.pad, seg.paw) {
            seg.paw = Some((pad + rot.inverse() * Vec3::Y * r, r));
        }
    }
    body
}

/// Whether segment `i` is `ancestor` or hangs below it.
pub fn descends(body: &Body, mut i: usize, ancestor: usize) -> bool {
    loop {
        if i == ancestor {
            return true;
        }
        match body.segments[i].parent {
            Some(p) => i = p,
            None => return false,
        }
    }
}

/// The rest bones with segment `seg` (and all below it) turned `angle` rad about its hinge.
fn turned(body: &Body, seg: usize, angle: f32) -> std::collections::BTreeMap<String, Transform> {
    let s = &body.segments[seg];
    let hinge = s.hinge.expect("a hinged segment");
    let turn = Quat::from_axis_angle(hinge.axis, angle);
    rest_root_space()
        .into_iter()
        .map(|(name, mut t)| {
            if descends(body, body.bone_segment[name], seg) {
                t.translation = s.origin + turn * (t.translation - s.origin);
                t.rotation = turn * t.rotation;
            }
            (name.to_string(), t)
        })
        .collect()
}

/// A limb hinge's joint, as `telemetry::joints` reads its included angle (limb goniometry, 180° straight).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Included {
    /// The joint's name in `Skeleton::leg`.
    pub joint: &'static str,
    /// Its included angle at rest, degrees.
    pub rest_deg: f32,
    /// Degrees of included angle per radian of hinge turn at rest: ±57.3, negative when + closes the joint.
    pub deg_per_rad: f32,
}

impl Body {
    /// The joint segment `seg`'s hinge moves and its included angle: for the shoulder, elbow, hip, knee
    /// (stifle) and ankle (hock) hinges, `None` for the others.
    pub fn included(&self, seg: usize) -> Option<Included> {
        let joint = match self.segments[seg].hinge?.group {
            Group::Shoulder => "shoulder",
            Group::Elbow => "elbow",
            Group::Hip => "hip",
            Group::Knee => "stifle",
            Group::Ankle => "hock",
            _ => return None,
        };
        let (_, limb, side) = LEGS[self.segments[seg].leg?];
        Some(Included {
            joint,
            rest_deg: Skeleton(&turned(self, seg, 0.0)).leg(limb, side).0[joint],
            deg_per_rad: included_slope(self, seg, joint),
        })
    }
}

/// Degrees of `joint`'s included angle per radian of segment `seg`'s hinge turn at rest: ±57.3 for a
/// sagittal hinge, negative when + closes the joint.
fn included_slope(body: &Body, seg: usize, joint: &str) -> f32 {
    let leg = body.segments[seg].leg.expect("a leg hinge");
    let (_, limb, side) = LEGS[leg];
    let read = |angle: f32| {
        let bones = turned(body, seg, angle);
        Skeleton(&bones).leg(limb, side).0[joint]
    };
    let step = 0.01;
    (read(step) - read(0.0)) / step
}

/// A hinge's angle limits from rest, rad: from `joint_rom`'s included-angle range for the joint it
/// moves, read through `telemetry::joints`' angle definitions, or the [E] ranges above.
fn limits_of(body: &Body, seg: usize) -> (f32, f32) {
    let Some(hinge) = body.segments[seg].hinge else {
        return (0.0, 0.0);
    };
    let reference = CatReference::get();
    let deg = |d: f32| d.to_radians();
    let rom = match hinge.group {
        Group::Lumbar | Group::AxialRollYaw => {
            return (-deg(LUMBAR_FLEX_DEG), deg(LUMBAR_EXTEND_DEG));
        }
        Group::ForeAbduction | Group::HindAbduction => {
            return (-deg(ADDUCTION_DEG), deg(ABDUCTION_DEG));
        }
        Group::Scapula => {
            // The stride's sagittal turn, centred on rest.
            let (_, high) = reference.range("joint_rom.scapula.sagittal_rotation_deg");
            let half = deg(high as f32 / 2.0);
            return (-half, half);
        }
        Group::Shoulder => "shoulder",
        Group::Elbow => "elbow",
        Group::Hip => "hip",
        Group::Knee => "stifle",
        Group::Ankle => "tarsus",
    };
    let Included {
        rest_deg: rest,
        deg_per_rad: slope,
        ..
    } = body.included(seg).expect("a limb hinge");
    let flex = reference.value(&format!("joint_rom.{rom}.flexion_deg")) as f32;
    let ext = reference.value(&format!("joint_rom.{rom}.extension_deg")) as f32;
    let (a, b) = ((flex - rest) / slope, (ext - rest) / slope);
    (a.min(b), a.max(b))
}

/// One body's state.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SegmentState {
    /// The body's origin (its hinge).
    pub pos: Vec3,
    pub rot: Quat,
    /// Velocity of its centre of mass.
    pub vel: Vec3,
    pub ang: Vec3,
}

/// Paw sphere centre of `leg`, world, and its radius.
pub fn paw_centre(body: &Body, s: &[SegmentState], leg: usize) -> (Vec3, f32) {
    let i = *body.legs[leg].last().expect("a leg");
    let (c, r) = body.segments[i].paw.expect("the last segment has the paw");
    (s[i].pos + s[i].rot * (c - body.segments[i].origin), r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduced_body_has_18_bodies_and_17_hinges() {
        let body = &*BODY;
        assert_eq!(body.segments.len(), 18);
        assert_eq!(
            body.segments.iter().filter(|s| s.hinge.is_some()).count(),
            17
        );
        for leg in &body.legs {
            assert_eq!(leg.len(), 4);
        }
    }

    #[test]
    fn every_paw_stands_on_the_ground() {
        let body = &*BODY;
        for (leg, (centre, segs)) in body.standing_paws().iter().zip(&body.legs).enumerate() {
            let (_, r) = body.segments[*segs.last().unwrap()].paw.unwrap();
            let bottom = centre.y - r;
            assert!(
                bottom.abs() <= 2e-4,
                "leg {leg}: paw bottom {bottom} m off the ground"
            );
        }
    }

    #[test]
    fn each_stance_stands_at_its_reference_track() {
        // The pads (where the prints are) across each pair, both stances, against the reference, on the
        // ground. (A hind paw sphere's centre sits 1.5 mm outboard of its pad.)
        let body = &*BODY;
        let reference = CatReference::get();
        for stance in [Stance::Quiet, Stance::Tilt] {
            let pose = body.pose(&body.standing_angles_at(stance));
            let pads: Vec<Vec3> = body
                .legs
                .iter()
                .map(|segs| {
                    let i = *segs.last().unwrap();
                    let s = &body.segments[i];
                    pose[i].0 + pose[i].1 * (s.pad.unwrap() - s.origin)
                })
                .collect();
            for (limb, pair) in [("fore", [0, 1]), ("hind", [2, 3])] {
                let track = (pads[pair[0]].x - pads[pair[1]].x).abs();
                let want = reference.value(&format!("{}.{limb}", stance.track_key())) as f32;
                assert!(
                    (track - want).abs() < 1e-3,
                    "{stance:?} {limb}: {track} m, reference {want} m"
                );
            }
            for (leg, pad) in pads.iter().enumerate() {
                assert!(pad.y.abs() <= 1e-5, "{stance:?} leg {leg} off the ground");
            }
        }
    }

    #[test]
    fn standing_paws_are_under_their_girdles() {
        // So the standing load split is the body's (`standing_loads`), not the legs' slope.
        let body = &*BODY;
        let pose = body.pose(&body.standing_angles());
        for leg in 0..4 {
            let paw = *body.legs[leg].last().expect("a leg");
            let pad = pose[paw].0
                + pose[paw].1 * (body.segments[paw].pad.expect("pad") - body.segments[paw].origin);
            let girdle = pose[body.girdle(leg)].0;
            assert!(
                (pad.z - girdle.z).abs() < 1e-4,
                "leg {leg}: {pad} under {girdle}"
            );
        }
    }

    #[test]
    fn standing_hips_are_in_the_reference_band() {
        // G1's standing height clause is reachable: the standing pose's hip joints, paws on the ground.
        let body = &*BODY;
        let pose = body.pose(&body.standing_angles());
        let band = CatReference::get().check("stance_hip_height");
        let hips = [body.legs[2][0], body.legs[3][0]].map(|i| pose[i].0.y as f64);
        for hip in hips {
            assert!((band.min..=band.max).contains(&hip), "hip {hip} m");
        }
    }

    #[test]
    fn masses_follow_the_mass_table() {
        let body = &*BODY;
        assert!((body.total_mass - 4.0).abs() < 1e-3, "{}", body.total_mass);
        let m = |n: &str| body.segments[body.index(n)].mass;
        // Design §2: rear 24.0% + 2%, front 30.8% + 4.9% + 7.9%.
        assert!((m("rear") - 1.04).abs() < 1e-3);
        assert!((m("front") - 1.744).abs() < 1e-3);
        assert!((m("fore_carrier_l") - 0.0275).abs() < 1e-4);
        for s in &body.segments {
            let i = s.inertia;
            assert!(i.determinant() > 0.0, "{} inertia", s.name);
        }
    }

    #[test]
    fn every_bone_rides_a_segment() {
        let body = &*BODY;
        assert_eq!(body.bone_segment.len(), BONES.len());
        assert_eq!(body.bone_segment["thoracolumbar"], FRONT);
        assert_eq!(body.bone_segment["lumbar_2"], REAR);
    }

    #[test]
    fn hinge_signs_match_the_muscle_groups() {
        // `muscle::Group`'s docs: + closes the elbow and hock, opens the shoulder and stifle.
        let body = &*BODY;
        for (seg, joint, opens) in [
            ("forearm_l", "elbow", false),
            ("tarsus_r", "hock", false),
            ("humerus_r", "shoulder", true),
            ("tibia_l", "stifle", true),
        ] {
            let slope = included_slope(body, body.index(seg), joint);
            assert!((slope.abs() - 57.3).abs() < 1.0, "{seg} {slope}");
            assert_eq!(slope > 0.0, opens, "{seg} {slope}");
        }
        // + abducts: the left paw moves to -X.
        let seg = body.index("hind_carrier_l");
        let bones = turned(body, seg, 0.1);
        let rest = rest_root_space();
        assert!(bones["hind_toes_l"].translation.x < rest["hind_toes_l"].translation.x);
        let seg = body.index("fore_carrier_r");
        let bones = turned(body, seg, 0.1);
        assert!(bones["front_toe_tip_r"].translation.x > rest["front_toe_tip_r"].translation.x);
    }

    #[test]
    fn hinge_limits_hold_the_rest_pose() {
        for s in &BODY.segments {
            if let Some(h) = s.hinge {
                assert!(h.lo < 0.0 && h.hi > 0.0, "{} {:?}", s.name, h);
                assert!(h.hi - h.lo > 0.3, "{} {:?}", s.name, h);
            }
        }
    }
}
