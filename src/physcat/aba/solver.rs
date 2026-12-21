//! The articulated-body solver: Featherstone's O(n) articulated-body algorithm (Featherstone 2008, *Rigid
//! Body Dynamics Algorithms*, Table 7.1 and §9.2 for the floating base), in world coordinates (§2.4) with
//! one coordinate per hinge, so the joints cannot open. Each substep:
//!
//! 1. **Free motion.** ABA with gravity, the velocity-product (bias and gyroscopic) terms and each hinge's
//!    drive. A hinge's spring-damper τ = k·(θ_eq − θ) − c·θ̇ acts implicitly, spring and damper both at the
//!    substep's end: with θ⁺ = θ + h·θ̇⁺ it is k·(θ_eq − θ) − (c + h·k)·θ̇⁺, so the ABA's joint inertia D
//!    gains h·(c + h·k) as an armature and the step solves (M + h·(C + h·K))·q̇⁺ = M·q̇ + h·(τ − bias), with
//!    τ = K·(θ_eq − θ) − (C + h·K)·q̇: stable for any k, c ≥ 0 (backward Euler on the drive). A drive whose
//!    torque at the substep's end, after the free motion or after the constraints, passes its muscles' cap
//!    that way at its end rate leaves the free motion and joins the constraints as a soft joint row, its
//!    impulse boxed by the caps each way times h (a max-force motor) at the rate that impulse leaves it
//!    (force–velocity, implicit), and the substep is run again from its start, so no applied torque passes
//!    its cap at the rate it ends with, and none drives a hinge past its muscles' shortening speed. The velocity-product terms are taken at the substep's
//!    mean velocity (implicit midpoint in velocity, by fixed-point passes, `Settings::midpoint_passes`);
//!    one pass is the explicit semi-implicit Euler the prototype used, which gains energy in free tumble.
//! 2. **Constraints**, at the velocity level (Featherstone 2008 §11.5, a time-stepping LCP): every body's
//!    shapes against the world's obstacles (avian's narrowphase, `world::touches`) with Coulomb friction and
//!    restitution from the shapes' materials, and hinge angle limits. Paws may instead meet the ground
//!    through a compliant pad (`Pad`), a Hunt–Crossley force solved implicitly in the same sweep. Contacts
//!    are searched for as far as each shape can move in the substep, beyond `Settings::margin`. Each row
//!    keeps its Jacobian in the generalized velocities and its response to a unit impulse through the
//!    articulated inertia (the test-impulse method, solved only along the row's path to the root and down
//!    to the links the rows read, several at a time; a body with many rows takes its six unit forces'),
//!    whose product is the Delassus matrix J·(M + h·D)⁻¹·Jᵀ (`Space`). Projected Gauss–Seidel solves it on
//!    the generalized velocities' change, never forming the matrix, warm-started per contact, limit and
//!    capped drive, until its error is under `Settings::converged` or
//!    `Settings::iterations` sweeps. Every `Settings::limit_block_every` sweeps the limit rows, which fight
//!    each other along the light chains, are solved together with the contacts held: subspace minimisation
//!    with a primal-dual active-set update (`Settings::active_set_passes`), kept only if it lowers the error.
//! 3. **Integration**: q̇ then q; the root's pose along its twist's screw (the exponential map on SE(3)).
//!    The base's state across substeps is the cat's momentum about its centre of mass, angular and linear
//!    (`Held`), not its root's twist: the root's position and orientation are cyclic coordinates (the
//!    Lagrangian does not depend on them), so their momenta change only by the external impulses, which
//!    each substep sums exactly into them (gravity, the contacts' rows and the applied forces; limits and
//!    drives are internal). The root's twist is rebuilt from them and the hinges' rates through the whole
//!    cat's inertia at the new configuration (reduction by the base's symmetry, the mechanical connection:
//!    Marsden & Ratiu 1999, *Introduction to Mechanics and Symmetry*, §2.9 and Routh's method). So the
//!    momentum about the centre of mass is conserved in flight to rounding, whatever the shape does.

use avian3d::parry::shape::SharedShape;
use avian3d::prelude::{ColliderAabb, ContactManifold, SimpleCollider};
use bevy::math::{DMat3, DQuat, DVec3, Quat, Vec3};

use std::sync::Arc;

use super::caps::{CapModel, Caps, RateCurve};
use super::model::Tree;
use super::spatial::{Force, Inertia, Motion, skew};
use super::world::{Obstacle, Touch, overlap, shape_bounds, touches_near};
use crate::physcat::mj;
use crate::physcat::muscle::Group;

/// A compliant paw pad: Hunt–Crossley's contact force F = K·δⁿ·(1 + 3/2·α·δ̇) (Hunt & Crossley 1975,
/// *J. Appl. Mech.* 42:440), δ the pad's compression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pad {
    /// N/mⁿ.
    pub k: f64,
    pub n: f64,
    /// s/m.
    pub alpha: f64,
}

/// The cat's metacarpal pad (Wu et al. 2019, *BioMed Res. Int.* 2019:2183712, Table 2 and §2.4): tested
/// as 7 mm cylinders 5.2–5.9 mm high, modulus 7.96 MPa at 50 N (1.1 Hz), losing 29–31% of a loading
/// cycle's work at every rate. Stiffness grows with strain there, so n = 1.5 (Hertz's exponent, as Hunt
/// and Crossley) [E]. A paw meets the ground with the pads of all its digits and its palm [E: 2.5 cm²],
/// over a pad 5.5 mm deep, so its tangent stiffness at 50 N is E·A/t = 362 kN/m; with dF/dδ = n·F/δ that
/// sets K. α takes 29% of the work as a restitution e = √(1 − 0.29) = 0.84 at the impact speed of a 0.5 m
/// drop (Wang 2019's middle height, 3.1 m/s) through α = 3·(1 − e)/(2·v) (Hunt & Crossley 1975) [E].
impl Pad {
    pub fn cat() -> Self {
        let n = 1.5;
        let tangent = 7.96e6 * 2.5e-4 / 5.5e-3;
        let delta = n * 50.0 / tangent;
        let k = 50.0 / f64::powf(delta, n);
        let e = (1.0f64 - 0.29).sqrt();
        let v = (2.0 * 9.81 * 0.5f64).sqrt();
        Self {
            k,
            n,
            alpha: 3.0 * (1.0 - e) / (2.0 * v),
        }
    }

    /// The pad's force at compression `delta` closing at `rate`, N (never pulling).
    pub fn force(&self, delta: f64, rate: f64) -> f64 {
        if delta <= 0.0 {
            return 0.0;
        }
        (self.k * delta.powf(self.n) * (1.0 + 1.5 * self.alpha * rate)).max(0.0)
    }
}

/// The solver's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Substeps per step.
    pub substeps: u32,
    /// Projected Gauss–Seidel sweeps per substep, at most.
    pub iterations: usize,
    /// A block solve of the limit rows after every this many sweeps (0: plain PGS), and the active-set
    /// passes within it.
    pub limit_block_every: usize,
    pub active_set_passes: usize,
    /// Whether limit rows start from last substep's impulses, as contacts do.
    pub warm_limits: bool,
    /// The sweeps stop early once every rigid row's error (`residual`'s measure) is below this, m/s or
    /// rad/s [E: 0.1 mm/s, at most 0.1 mm of drift a second].
    pub converged: f64,
    pub gravity: f64,
    /// Whether hinge angle limits act.
    pub limits: bool,
    /// Share of a penetration pushed out per substep, and the depth left alone, m [E].
    pub erp: f64,
    pub slop: f64,
    /// Contacts and limits enter the solve this close, m (contacts and slides) and rad (hinges) [E]:
    /// speculative, so a fast paw cannot pass through in a substep.
    pub margin: f64,
    pub angle_margin: f64,
    /// Below this closing speed a contact does not bounce, m/s (avian's default restitution threshold
    /// is 1 m/s in 2D units of 100 px; this is the prototype's) [E].
    pub bounce_threshold: f64,
    /// Fixed-point passes of the velocity-product terms at the substep's mean velocity; 1 takes them at
    /// its start (semi-implicit Euler).
    pub midpoint_passes: usize,
    /// The paws' pad, or rigid paws.
    pub pad: Option<Pad>,
    /// What the muscle-driven hinges can pull (`caps`), chosen when the solver is made: by default from
    /// `PHYSCAT_CAPS` (`Caps::current`).
    pub caps: Caps,
    /// The engine-gap probe's (`physcat::mj`), off by default: the caps read the leg's other joints as still,
    /// as the trainer's do, and the joint limits as MuJoCo's soft constraint, (k 1/s², b 1/s, impedance).
    pub caps_still: bool,
    pub soft_limits: Option<(f64, f64, f64)>,
    /// Also the probe's: friction as MuJoCo's pyramid (|t1| + |t2| ≤ μ·n) for the round cone, the paws' friction
    /// scaled, and a sticking contact's creep, m/s per N.
    pub pyramid: bool,
    pub friction_scale: f64,
    pub creep: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            substeps: 2,
            iterations: 30,
            limit_block_every: 3,
            active_set_passes: 4,
            warm_limits: true,
            converged: 1e-4,
            gravity: 9.81,
            limits: true,
            erp: 0.2,
            slop: 2e-4,
            margin: 0.01,
            angle_margin: 0.05,
            bounce_threshold: 0.1,
            midpoint_passes: 2,
            pad: None,
            caps: Caps::current(),
            caps_still: false,
            soft_limits: None,
            pyramid: false,
            friction_scale: 1.0,
            creep: 0.0,
        }
    }
}

/// What drives a hinge this step.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Drive {
    #[default]
    Free,
    /// τ = k·(θ_eq − θ) − c·θ̇, capped by `group`'s muscles (the solver's cap model, `Aba::caps`) when one
    /// is given.
    Law {
        k: f64,
        c: f64,
        theta_eq: f64,
        group: Option<Group>,
    },
}

/// A contact point's identity across substeps: (body, shape, obstacle, point).
type ContactKey = (usize, usize, usize, usize);

/// A contact found this substep.
#[derive(Debug, Clone, Copy)]
struct Contact {
    body: usize,
    touch: Touch,
    obstacle_vel: DVec3,
    friction: f64,
    restitution: f64,
    /// (body, shape, obstacle, point): the warm start's key.
    key: ContactKey,
    paw: Option<usize>,
    /// How many of parry's points this one stands for (`reduce_contacts`): a pad's force is per point.
    weight: f64,
}

/// Points of a body on an obstacle closer than this (m), their normals within `MERGE_NORMAL`, are one point:
/// parry, in f32, brings the same point once a face a shape meets, or once a shape of the body, 1e-9 to 1e-7
/// m apart [E: the fallen tapes, 28 110 substeps; no repeat was 1e-6 to 1e-4 m apart with one normal].
const MERGE_M: f64 = 1e-6;
const MERGE_NORMAL: f64 = 1e-5;
/// The most points a body keeps on an obstacle for each kind of contact (pad, friction and restitution), as
/// Bullet and Box2D keep a pair's manifold.
const KEEP_POINTS: usize = 4;

/// `contacts` with each body's points on an obstacle, for each kind of contact, merged where repeated and
/// cut to `KEEP_POINTS`; each kept point's `weight` counts the points it stands for. Kept: the deepest, the
/// farthest from it, the one making the largest triangle with them, and the one adding most area to that
/// triangle; each dropped point counts for the kept one nearest it. Points are ranked by depth, then y, z
/// and |x|, so the choice depends neither on parry's order nor on the pose's handedness (`Mirror`). The
/// kept points stay in their order in `contacts`.
fn reduce_contacts(contacts: Vec<Contact>) -> Vec<Contact> {
    type Kind = (usize, usize, Option<usize>, u64, u64);
    let kind_of = |c: &Contact| -> Kind {
        (
            c.body,
            c.key.2,
            c.paw,
            c.friction.to_bits(),
            c.restitution.to_bits(),
        )
    };
    let mut kinds: Vec<(Kind, Vec<usize>)> = Vec::new();
    for (k, c) in contacts.iter().enumerate() {
        let kind = kind_of(c);
        match kinds.iter_mut().find(|(g, _)| *g == kind) {
            Some((_, members)) => members.push(k),
            None => kinds.push((kind, vec![k])),
        }
    }
    let rank = |k: usize| {
        let t = contacts[k].touch;
        [
            t.gap,
            t.point.y,
            t.point.z,
            t.point.x.abs(),
            t.point.x,
            t.normal.y,
            t.normal.z,
            t.normal.x.abs(),
            t.normal.x,
        ]
    };
    let point = |k: usize| contacts[k].touch.point;
    let mut weight = vec![0.0; contacts.len()];
    for (_, members) in &mut kinds {
        members.sort_by(|&a, &b| {
            rank(a)
                .iter()
                .zip(rank(b))
                .map(|(x, y)| x.total_cmp(&y))
                .find(|o| o.is_ne())
                .unwrap_or(a.cmp(&b))
        });
        // Each point joins the first point ranked above it that it repeats, or stands for itself.
        let mut kept: Vec<usize> = Vec::new();
        for &k in members.iter() {
            let t = contacts[k].touch;
            let repeats = kept.iter().copied().find(|&r| {
                let u = contacts[r].touch;
                (t.point - u.point).length() < MERGE_M
                    && (t.normal - u.normal).length() < MERGE_NORMAL
            });
            match repeats {
                Some(r) => weight[r] += 1.0,
                None => {
                    kept.push(k);
                    weight[k] = 1.0;
                }
            }
        }
        if kept.len() <= KEEP_POINTS {
            continue;
        }
        // The first point scoring above every one ranked before it, if any scores above 0.
        let best = |score: &dyn Fn(usize) -> f64, chosen: &[usize]| {
            let mut out = None;
            let mut top = 0.0;
            for &k in kept.iter().filter(|k| !chosen.contains(k)) {
                let s = score(k);
                if s > top {
                    (out, top) = (Some(k), s);
                }
            }
            out
        };
        let a = kept[0];
        let mut chosen = vec![a];
        if let Some(b) = best(&|k| (point(k) - point(a)).length(), &chosen) {
            chosen.push(b);
            let area = |k: usize| (point(b) - point(a)).cross(point(k) - point(a)).length();
            if let Some(c) = best(&area, &chosen) {
                chosen.push(c);
                let normal = (point(b) - point(a)).cross(point(c) - point(a)).normalize();
                // The area a point adds to the triangle: the triangles it makes with the edges it lies
                // outside of.
                let added = |k: usize| {
                    [(a, b), (b, c), (c, a)]
                        .iter()
                        .map(|&(e0, e1)| {
                            let out = (point(e1) - point(e0))
                                .cross(point(k) - point(e0))
                                .dot(normal);
                            (-out).max(0.0)
                        })
                        .sum::<f64>()
                };
                if let Some(d) = best(&added, &chosen) {
                    chosen.push(d);
                }
            }
        }
        for &k in kept.iter().filter(|k| !chosen.contains(k)) {
            let mut nearest = chosen[0];
            for &c in &chosen[1..] {
                if (point(k) - point(c)).length() < (point(k) - point(nearest)).length() {
                    nearest = c;
                }
            }
            weight[nearest] += weight[k];
            weight[k] = 0.0;
        }
    }
    contacts
        .into_iter()
        .zip(weight)
        .filter(|(_, w)| *w > 0.0)
        .map(|(c, weight)| Contact { weight, ..c })
        .collect()
}

/// One constraint row: a spatial force on a body (minus the obstacle's velocity along it), a joint, or
/// several parts acting together (a pull's ends or its hinges).
#[derive(Debug, Clone)]
enum Row {
    Body {
        body: usize,
        force: Force,
        offset: f64,
    },
    Joint {
        joint: usize,
        sign: f64,
    },
    Parts(Vec<Part>),
}

/// One part of a `Row::Parts`: a spatial force on a body, or a joint's share.
#[derive(Debug, Clone, Copy)]
enum Part {
    Body(usize, Force),
    Joint(usize, f64),
}

impl Row {
    /// The row's parts, in order: a body or joint row is one.
    fn parts(&self) -> impl Iterator<Item = Part> + '_ {
        let (one, many) = match self {
            Row::Body { body, force, .. } => (Some(Part::Body(*body, *force)), &[][..]),
            Row::Joint { joint, sign } => (Some(Part::Joint(*joint, *sign)), &[][..]),
            Row::Parts(parts) => (None, &parts[..]),
        };
        one.into_iter().chain(many.iter().copied())
    }
}

impl Part {
    fn link(&self) -> usize {
        match *self {
            Part::Body(link, _) | Part::Joint(link, _) => link,
        }
    }
}

/// A spring that closes a loop in the tree: a muscle or a tendon, pulling only. Its tension is
/// k·(s − rest) + c·ṡ for length s while that is positive, acting implicitly at the substep's end as a
/// drive does.
#[derive(Debug, Clone, PartialEq)]
pub struct Spring {
    pub ends: Ends,
    /// N/m, N·s/m and m.
    pub k: f64,
    pub c: f64,
    pub rest: f64,
}

/// Where a spring pulls.
#[derive(Debug, Clone, PartialEq)]
pub enum Ends {
    /// Between two bodies' points, each given where it is at rest (root space, as `Link::origin`): a
    /// muscle in a straight line.
    Bodies {
        a: usize,
        at_a: DVec3,
        b: usize,
        at_b: DVec3,
    },
    /// Over joints, its length the sum of each joint's coordinate times its moment arm (m per rad, or 1
    /// per m on a slide): a tendon on pulleys of constant radius.
    Joints(Vec<(usize, f64)>),
}

/// One muscle–tendon unit's row over a substep, from `Actuators::rows`: the unit's force `force` ≥ 0, N, at
/// its predicted lengthening speed `v_hat`, m/s, rising by `slope` ≥ 0, N·s/m, per m/s faster. It acts
/// implicitly, pulling only: impulse λ = h·max(0, force + slope·(v⁺ − v_hat)) at the end speed v⁺. With no
/// slope it is explicit, λ = h·force.
#[derive(Debug, Clone, PartialEq)]
pub struct MuscleRow {
    /// The hinges it spans, each with the unit's length's derivative by that hinge's angle, m per rad
    /// (minus its moment arm): its lengthening speed is v = Σ dl/dq·q̇.
    pub joints: Vec<(usize, f64)>,
    pub force: f64,
    pub slope: f64,
    pub v_hat: f64,
}

/// The most passes that put the capped drives' motor rows in their boxes after the sweeps
/// (`Aba::constrain`): a pass moves the rates of the motors coupled to the ones it boxes, so it repeats
/// until none is left over its box [E: in the golden scenes 94% of the substeps with a motor needed no
/// second pass and 6% one to four; a 31-body cat whose sweeps stop far from converged can use all 50].
const BOX_PASSES: usize = 50;

/// The most times a substep's solve re-runs for its muscle rows' re-linearisation.
const RELINEARISE_MAX: usize = 3;

/// What drives the muscle rows: each substep, after the free motion and before the constraint solve,
/// `rows` gives the units' rows (the same units, in the same order, every substep: the warm start is by
/// index); after the substep, `after` gets each row's impulse, N·s, and end lengthening speed, m/s, in
/// that order. `rows` may run more than once in a substep (when a capped drive boxes and the substep is
/// rerun), so it must not advance any state: `after` does.
///
/// A hinge a muscle row spans has no muscle-capped drive (`Drive::Law` with a group), or its torque would
/// count twice.
pub trait Actuators: Send + Sync {
    /// The rows at the angles `q` and the predicted rates `qd_pred` (after the free motion) over `h`.
    fn rows(&mut self, q: &[f64], qd_pred: &[f64], h: f64, out: &mut Vec<MuscleRow>);
    /// The substep's end: angles `q_end` and rates `qd_end`, and each row's `impulses` and end
    /// lengthening speed `v_end`.
    fn after(&mut self, q_end: &[f64], qd_end: &[f64], impulses: &[f64], v_end: &[f64], h: f64);
    /// After a solve: each row's lengthening speed reached, `v_end`. May re-linearise `rows` there (their
    /// `force`, `slope` and `v_hat`, never their `joints`) and return whether any moved, to re-run the
    /// solve from the impulses reached (at most `RELINEARISE_MAX` times a substep). No state advances.
    fn relinearise(&mut self, _v_end: &[f64], _rows: &mut [MuscleRow], _h: f64) -> bool {
        false
    }
    /// The controller's PD law at hinge `link`, (k, c, θ_eq) or none: whether these actuators drive that
    /// hinge from it (then its plant leaves the hinge's own drive free, so its torque counts once).
    fn take_law(&mut self, _link: usize, _law: Option<(f64, f64, f64)>) -> bool {
        false
    }
    /// A copy, for cloning the solver.
    fn clone_box(&self) -> Box<dyn Actuators>;
}

impl Clone for Box<dyn Actuators> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// What a row is: a contact's normal (rigid, or a pad at compression `delta`), one of its tangents, a
/// limit, or a capped drive.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Normal {
        contact: usize,
    },
    PadNormal {
        contact: usize,
        delta: f64,
        weight: f64,
    },
    Tangent {
        contact: usize,
        part: usize,
    },
    Limit {
        joint: usize,
        upper: bool,
    },
    /// A muscle-driven hinge: its impulse boxed by its caps at its own end rate (`FvBox`), with compliance
    /// `gamma` on its diagonal.
    Motor {
        joint: usize,
        caps: FvBox,
        gamma: f64,
    },
    /// A pull (a spring of `Aba::springs`, then a muscle row of `Aba::actuators`), pulling only, with
    /// compliance `gamma` on its diagonal.
    Pull {
        pull: usize,
        gamma: f64,
    },
    /// A pull with no slope: its impulse fixed at its target, h·F̂, the row only reporting its speed.
    Held {
        pull: usize,
    },
}

/// A one-sided soft row: a force that only pulls, `force` at the predicted lengthening speed `v_hat` and
/// rising by `slope` per m/s faster, acting implicitly at the substep's end on its `row`, whose rate is
/// the shortening speed.
#[derive(Debug, Clone)]
struct Pull {
    row: Row,
    force: f64,
    slope: f64,
    v_hat: f64,
}

impl Kind {
    /// A soft row's compliance.
    fn soft(&self) -> Option<f64> {
        match *self {
            Kind::Motor { gamma, .. } | Kind::Pull { gamma, .. } => Some(gamma),
            _ => None,
        }
    }
}

/// A capped drive's impulse box as its end rate θ̇⁺ sets it (force–velocity): the caps each way at the
/// substep's starting angle and at θ̇⁺, times the substep `h`. The cap pulling + falls as θ̇⁺ grows
/// (shortening) and the cap pulling − rises, so with the rate affine in the row's own impulse each bound
/// has one solution.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FvBox {
    h: f64,
    link: usize,
    group: Group,
    angle: f64,
}

impl FvBox {
    /// The hinge's caps by its rate, the plant's other hinges at `rates`.
    fn curve<'a>(&self, caps: &'a dyn CapModel, rates: &'a [f64]) -> RateCurve<'a> {
        caps.by_rate(self.link, self.group, self.angle, 1.0, rates)
    }

    /// The impulse bounds at end rate `rate`, from the hinge's `curve`.
    fn bounds(&self, curve: &RateCurve, rate: f64) -> (f64, f64) {
        let [down, up] = curve.at(rate);
        (-self.h * down, self.h * up)
    }

    /// The impulse `free` (the row's unclamped one) clamped to the bound at the rate the clamped impulse
    /// gives: the rate is `rate` at impulse `lambda` and moves `rigid` per unit impulse. The bound is the
    /// root of g(l) = l ∓ h·cap(rate(l)), which rises with l, by the Illinois method, to `tol` (an impulse:
    /// the solve's callers take a hundredth of the error it stops at, which reads a motor's impulse as a rate
    /// through its row's diagonal).
    #[allow(clippy::too_many_arguments)]
    fn clamp(
        &self,
        curve: &RateCurve,
        free: f64,
        lambda: f64,
        rate: f64,
        rigid: f64,
        tol: f64,
    ) -> f64 {
        let pulls_up = free >= 0.0;
        let g = |l: f64| {
            let at = rate + rigid * (l - lambda);
            let [down, up] = curve.at(at);
            if pulls_up {
                l - self.h * up
            } else {
                l + self.h * down
            }
        };
        let gf = g(free);
        if (pulls_up && gf <= 0.0) || (!pulls_up && gf >= 0.0) {
            return free;
        }
        // The root lies between 0 (where g is −h·up ≤ 0, or h·down ≥ 0) and `free`.
        let (mut a, mut ga, mut b, mut gb) = (0.0, g(0.0), free, gf);
        if ga == 0.0 {
            return 0.0;
        }
        let mut side = 0;
        for _ in 0..60 {
            let c = (a * gb - b * ga) / (gb - ga);
            let gc = g(c);
            if gc.abs() < tol || (b - a).abs() < tol {
                return c;
            }
            if (gc > 0.0) == (gb > 0.0) {
                (b, gb) = (c, gc);
                if side == -1 {
                    ga *= 0.5;
                }
                side = -1;
            } else {
                (a, ga) = (c, gc);
                if side == 1 {
                    gb *= 0.5;
                }
                side = 1;
            }
        }
        // Not settled: the end on 0's side, within the cap.
        a
    }
}

/// A row's place in the block solve: solved for, held at no impulse, or held at a motor's bound `b` that
/// moves by `s` per unit of its rate.
#[derive(Debug, Clone, Copy, PartialEq)]
enum BlockRow {
    Solve,
    Zero,
    Bound(f64, f64),
}

/// The limit block solve's work (`Aba::constrain`): each limit row's place before and after a pass, the
/// impulses and velocity changes it moves between, the rows solved for, and the dense solve's.
#[derive(Debug, Default)]
struct Block {
    state: Vec<BlockRow>,
    now: Vec<BlockRow>,
    cur: Vec<f64>,
    cx: Vec<f64>,
    next: Vec<f64>,
    nx: Vec<f64>,
    base: Vec<f64>,
    ks: Vec<usize>,
    set: Vec<usize>,
    rhs: Vec<f64>,
    a: Vec<f64>,
    dense: Dense,
}

/// `Aba::constrain`'s rows: each row, its kind and target, the capped drives in row order, the compliances,
/// the Delassus diagonal, the free rates, the impulses, the velocities' change from them, the limit and
/// motor rows, and the rates reached.
#[derive(Debug, Default)]
struct Rows {
    rows: Vec<Row>,
    kinds: Vec<Kind>,
    target: Vec<f64>,
    motors: Vec<Motor>,
    soft: Vec<f64>,
    diag: Vec<f64>,
    free: Vec<f64>,
    lambda: Vec<f64>,
    x: Vec<f64>,
    limits: Vec<usize>,
    exact: Vec<f64>,
}

/// Buffers a substep fills and leaves, kept so it need not ask the allocator for them again. Not state: a
/// clone starts with none.
#[derive(Debug, Default)]
struct Scratch {
    qd_start: Vec<f64>,
    qd0: Vec<f64>,
    qd1: Vec<f64>,
    boxed: Vec<bool>,
    muscles: Vec<MuscleRow>,
    motors: Vec<Motor>,
    tau: Vec<f64>,
    armature: Vec<f64>,
    contacts: Vec<Contact>,
    rows: Rows,
    block: Block,
    space: Space,
    generalized: Generalized,
}

impl Clone for Scratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Solves `a·x = rhs` (`a` row-major, `n` wide, both overwritten) by Gaussian elimination with partial
/// pivoting, into `dense.x`. A column whose pivot falls under 1e-9 of the matrix's largest entry depends on
/// the others and is left out: its `x` is 0.
fn lu_solve(a: &mut [f64], n: usize, rhs: &mut [f64], dense: &mut Dense) {
    let scale = a.iter().fold(0.0f64, |s, v| s.max(v.abs()));
    let (pivot_of, used, x) = (&mut dense.pivot_of, &mut dense.used, &mut dense.x);
    pivot_of.clear();
    pivot_of.resize(n, None);
    used.clear();
    used.resize(n, false);
    for col in 0..n {
        let Some(p) = (0..n)
            .filter(|&r| !used[r])
            .max_by(|&x, &y| a[x * n + col].abs().total_cmp(&a[y * n + col].abs()))
        else {
            break;
        };
        if a[p * n + col].abs() <= 1e-9 * scale {
            continue;
        }
        used[p] = true;
        pivot_of[col] = Some(p);
        for r in (0..n).filter(|&r| !used[r]) {
            let f = a[r * n + col] / a[p * n + col];
            if f != 0.0 {
                for c in col..n {
                    a[r * n + c] -= f * a[p * n + c];
                }
                rhs[r] -= f * rhs[p];
            }
        }
    }
    x.clear();
    x.resize(n, 0.0);
    for col in (0..n).rev() {
        if let Some(p) = pivot_of[col] {
            let sum: f64 = (col + 1..n).map(|c| a[p * n + c] * x[c]).sum();
            x[col] = (rhs[p] - sum) / a[p * n + col];
        }
    }
}

/// `lu_solve`'s and `cholesky_solve`'s work: the answer `x` (`lu_solve`'s), the factor `l`, and the
/// pivots, kept between solves.
#[derive(Debug, Default)]
struct Dense {
    x: Vec<f64>,
    l: Vec<f64>,
    kept: Vec<bool>,
    pivot_of: Vec<Option<usize>>,
    used: Vec<bool>,
}

/// Solves `w[rows, rows]·x = rhs` (`w` row-major, `m` wide, symmetric positive semi-definite) by Cholesky.
/// A row whose pivot falls under 1e-6 of its diagonal depends on the rows before it (two contacts holding
/// the same motion) and is left out: its `x` is 0. The answer overwrites `rhs`.
fn cholesky_solve(w: &[f64], m: usize, rows: &[usize], rhs: &mut [f64], dense: &mut Dense) {
    let n = rows.len();
    let (l, kept) = (&mut dense.l, &mut dense.kept);
    l.clear();
    l.resize(n * n, 0.0);
    kept.clear();
    kept.resize(n, true);
    for j in 0..n {
        let diag = w[rows[j] * m + rows[j]];
        let d = diag - (0..j).map(|k| l[j * n + k] * l[j * n + k]).sum::<f64>();
        if d <= 1e-6 * diag {
            kept[j] = false;
            continue;
        }
        let ljj = d.sqrt();
        l[j * n + j] = ljj;
        for i in j + 1..n {
            let a = w[rows[i] * m + rows[j]];
            let dot: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            l[i * n + j] = (a - dot) / ljj;
        }
    }
    for j in 0..n {
        rhs[j] = if kept[j] {
            (rhs[j] - (0..j).map(|k| l[j * n + k] * rhs[k]).sum::<f64>()) / l[j * n + j]
        } else {
            0.0
        };
    }
    for j in (0..n).rev() {
        rhs[j] = if kept[j] {
            (rhs[j] - (j + 1..n).map(|i| l[i * n + j] * rhs[i]).sum::<f64>()) / l[j * n + j]
        } else {
            0.0
        };
    }
}

/// The ground's push on each paw over the last substep, world, N.
pub type PawForces = [DVec3; 4];

/// The constraint rows in generalized velocities: the root's motion (`w` then `v`), then the rate of each
/// hinge any row reads or sits beyond, `dim` in all. Each row's Jacobian (its rate from those velocities,
/// sparse: `index` and `value` from `start[r]` to `start[r + 1]`) and its response (`resp`, a row of `dim`
/// each), the change in them its unit impulse makes through the articulated inertias. The Delassus matrix
/// J·(M + h·D)⁻¹·Jᵀ is their product and is never formed: PGS keeps the velocities' change instead of
/// every row's rate, so an impulse's change costs `dim`, not the row count (as Bullet's multibody solver
/// keeps its "delta velocities").
#[derive(Debug, Default)]
struct Space {
    dim: usize,
    start: Vec<usize>,
    index: Vec<usize>,
    value: Vec<f64>,
    resp: Vec<f64>,
}

impl Space {
    /// Row `r`'s rate from velocities `x`.
    fn read(&self, r: usize, x: &[f64]) -> f64 {
        let span = self.start[r]..self.start[r + 1];
        self.index[span.clone()]
            .iter()
            .zip(&self.value[span])
            .map(|(&k, v)| v * x[k])
            .sum()
    }

    /// Row `r`'s response.
    fn resp(&self, r: usize) -> &[f64] {
        &self.resp[r * self.dim..(r + 1) * self.dim]
    }
}

/// How many test impulses `Aba::respond_batch` runs down the tree together.
const LANES: usize = 4;

/// `Aba::generalized`'s work: the links the rows need and their places, the Jacobian's dense row, the test
/// impulses and where each answer goes, the bodies answered from their unit forces, and the responses.
#[derive(Debug, Default)]
struct Generalized {
    needed: Vec<bool>,
    order: Vec<usize>,
    place: Vec<usize>,
    dense: Vec<f64>,
    jobs: Vec<(usize, Force, f64)>,
    into_row: Vec<Option<usize>>,
    groups: Vec<(usize, Vec<usize>)>,
    done: Vec<bool>,
    cols: Vec<usize>,
    batch: Batch,
}

/// `Aba::respond_batch`'s answers (`out`) and its per-lane work.
#[derive(Debug, Default)]
struct Batch {
    out: Vec<f64>,
    u: Vec<[f64; LANES]>,
    dv: Vec<[Motion; LANES]>,
}

/// An obstacle's bounds and the pose and shape they were built for.
#[derive(Clone)]
struct Bounds {
    at: DVec3,
    rot: DQuat,
    shape: SharedShape,
    aabb: ColliderAabb,
}

/// A point reflected across the cat's sagittal plane (x → −x, rest root space and the world alike), and a
/// turn's axis (an axial vector: y and z flip).
fn reflect(v: DVec3) -> DVec3 {
    DVec3::new(-v.x, v.y, v.z)
}

fn reflect_axis(v: DVec3) -> DVec3 {
    DVec3::new(v.x, -v.y, -v.z)
}

fn reflect_rot(q: DQuat) -> DQuat {
    DQuat::from_xyzw(q.x, -q.y, -q.z, q.w)
}

/// The tree's left–right symmetry: each link's mirror partner across the sagittal plane (itself on the
/// midline) and the sign its coordinate takes there. Built only when the tree is its own mirror image to the
/// bit (names paired `_l`/`_r`, and origins, masses, inertias, axes, limits and shapes reflected exactly), so
/// that a pose and its mirror can be solved as each other's reflection: their rows taken in mirrored order
/// (`Aba::mirror_order`) and their shapes met by the same narrowphase call (`Aba::contacts`).
#[derive(Debug, Clone)]
struct Mirror {
    link: Vec<usize>,
    sign: Vec<f64>,
}

impl Mirror {
    fn of(tree: &Tree) -> Option<Self> {
        let swap = |name: &str| -> String {
            let (body, rest) = name.split_once('.').map_or((name, ""), |(b, r)| (b, r));
            let body = if let Some(stem) = body.strip_suffix("_l") {
                format!("{stem}_r")
            } else if let Some(stem) = body.strip_suffix("_r") {
                format!("{stem}_l")
            } else {
                body.to_string()
            };
            if rest.is_empty() {
                body
            } else {
                format!("{body}.{rest}")
            }
        };
        let n = tree.links.len();
        let (mut link, mut sign) = (vec![0; n], vec![1.0; n]);
        for (i, a) in tree.links.iter().enumerate() {
            let j = tree.index(&swap(&a.name))?;
            let b = &tree.links[j];
            let axis = if a.slide {
                reflect(a.axis)
            } else {
                reflect_axis(a.axis)
            };
            let s = if axis == b.axis {
                1.0
            } else if axis == -b.axis {
                -1.0
            } else {
                return None;
            };
            let m = DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0));
            let limits = if s > 0.0 {
                (a.lo, a.hi) == (b.lo, b.hi)
            } else {
                (a.lo, a.hi) == (-b.hi, -b.lo)
            };
            let same = reflect(a.origin) == b.origin
                && reflect(a.com) == b.com
                && a.mass == b.mass
                && m * a.inertia * m == b.inertia
                && limits
                && a.parent.map(|p| tree.index(&swap(&tree.links[p].name))) == b.parent.map(Some)
                && a.shapes.len() == b.shapes.len()
                && a.shapes.iter().zip(&b.shapes).all(|(x, y)| {
                    let (bx, by) = (
                        x.collider.aabb(Vec3::ZERO, Quat::IDENTITY, 0.0),
                        y.collider.aabb(Vec3::ZERO, Quat::IDENTITY, 0.0),
                    );
                    let capsules = match (
                        x.collider.shape_scaled().as_capsule(),
                        y.collider.shape_scaled().as_capsule(),
                    ) {
                        (Some(p), Some(q)) => {
                            let f = |a: [f32; 3], b: [f32; 3]| a == [-b[0], b[1], b[2]];
                            let v = |a: &avian3d::parry::math::Vector| [a.x, a.y, a.z];
                            p.radius == q.radius
                                && f(v(&p.segment.a), v(&q.segment.a))
                                && f(v(&p.segment.b), v(&q.segment.b))
                        }
                        (None, None) => true,
                        _ => false,
                    };
                    reflect(x.offset) == y.offset
                        && bx.min.x == -by.max.x
                        && bx.max.x == -by.min.x
                        && (bx.min.y, bx.max.y, bx.min.z, bx.max.z)
                            == (by.min.y, by.max.y, by.min.z, by.max.z)
                        && capsules
                        && x.friction == y.friction
                        && x.restitution == y.restitution
                });
            if !same {
                return None;
            }
            (link[i], sign[i]) = (j, s);
        }
        Some(Self { link, sign })
    }
}

/// The solver and the cat's state: the root's pose and spatial velocity, and each hinge's angle and rate.
#[derive(Clone)]
pub struct Aba {
    pub tree: Tree,
    pub settings: Settings,
    pub root_at: DVec3,
    pub root_rot: DQuat,
    pub root_vel: Motion,
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    pub drives: Vec<Drive>,
    /// Springs between links, closing loops in the tree (none by default).
    pub springs: Vec<Spring>,
    /// What each muscle-driven hinge can pull each way: `Settings::caps`' model for this tree.
    pub caps: Arc<dyn CapModel>,
    /// The hinges' rates at the substep's start, which a cap crossing two hinges reads the other's from.
    cap_rates: Vec<f64>,
    pub obstacles: Vec<Obstacle>,
    /// External forces on bodies for the next step (cleared after it), world spatial.
    pub applied: Vec<Force>,
    /// Over the last substep: the ground's force on each paw, the deepest overlap of a rigid shape and the
    /// deepest pad compression, m.
    pub paw_forces: PawForces,
    pub max_penetration: f64,
    pub max_pad: f64,
    /// The base's state: the momentum the last substep left, and the rates it was rebuilt into.
    held: Option<Held>,
    /// The last constraint solve's impulse from outside the cat (its contacts'), about the origin.
    contact_impulse: Force,
    /// Whether the last substep's torque on each hinge was held at its muscles' cap (`true`) or its law.
    pub capped: Vec<bool>,
    /// The last substep's drive torque on each hinge, N·m: a boxed motor row's impulse over the substep,
    /// or the implicit law at the substep's end rate; 0 on an undriven hinge.
    pub drive_torque: Vec<f64>,
    /// The last substep's tension in each spring, N (or N·m per m of arm: N).
    pub spring_tension: Vec<f64>,
    /// Over the last substep: the constraint rows and their largest velocity error after the sweeps, m/s
    /// or rad/s (the measure of `iterations`).
    pub rows: usize,
    pub residual: f64,
    /// Over the last substep: the sweeps run and the limit block solves kept.
    pub sweeps: usize,
    pub solves: usize,
    /// Over the last substep: the solve's re-runs for the muscle rows' re-linearisation (at most
    /// `RELINEARISE_MAX`; at it, the last linearisation was kept unconverged).
    pub relinearised: usize,
    warm: Vec<(ContactKey, [f64; 3])>,
    /// Last substep's limit impulses, by (hinge, the upper stop).
    warm_limits: Vec<((usize, bool), f64)>,
    /// Last substep's capped-drive impulses, by hinge, and spring impulses, by spring.
    warm_motors: Vec<(usize, f64)>,
    /// Last substep's pull impulses (springs, then muscle rows), and the warm start from them.
    pull_impulse: Vec<f64>,
    warm_pulls: Vec<f64>,
    /// What drives the muscle rows, if anything (none by default).
    pub actuators: Option<Box<dyn Actuators>>,
    /// The engine-gap probe (`physcat::mj`): MuJoCo stepping this cat, a log of its substeps. Off by default.
    probe: mj::Probe,
    // Per-substep scratch, by link.
    at: Vec<DVec3>,
    rot: Vec<DQuat>,
    s: Vec<Motion>,
    vel: Vec<Motion>,
    bias: Vec<Motion>,
    inertia: Vec<Inertia>,
    ia: Vec<Inertia>,
    pa: Vec<Force>,
    uf: Vec<Force>,
    d: Vec<f64>,
    u: Vec<f64>,
    acc: Vec<Motion>,
    qdd: Vec<f64>,
    manifolds: Vec<ContactManifold>,
    found: Vec<Touch>,
    /// Each obstacle's bounds, kept while it stays put (the broad phase).
    bounds: Vec<Bounds>,
    /// The tree's left–right symmetry, if it has one, and this substep's links in the order its rows are
    /// built (`mirror_order`).
    mirror: Option<Arc<Mirror>>,
    order: Vec<usize>,
    scratch: Scratch,
}

/// A muscle-driven hinge's drive as a soft joint row: the target rate, the compliance, and the impulse
/// box (the muscles' caps each way, times the substep).
#[derive(Debug, Clone, Copy)]
struct Motor {
    joint: usize,
    rate: f64,
    gamma: f64,
    caps: FvBox,
}

/// The cat's momentum about its centre of mass, angular and linear, carried from one substep to the next,
/// with the root twist and hinge rates it was rebuilt into: if those are changed from outside (a push, a
/// set rate) the momentum is taken from them again.
#[derive(Debug, Clone)]
struct Held {
    ang: DVec3,
    lin: DVec3,
    root_vel: Motion,
    qd: Vec<f64>,
}

/// The ABA's down pass result: the root's motion and each hinge's.
struct Response {
    root: Motion,
    joints: Vec<f64>,
}

/// The displacement of a point moving at `u` now on a body turning at `w` (a constant twist), over `h`:
/// ∫₀ʰ exp(s·[w]) ds · u, the exponential map's translation (Murray, Li & Sastry 1994, eq. 2.36).
fn screw(w: DVec3, u: DVec3, h: f64) -> DVec3 {
    let m = w.length();
    if m * h < 1e-9 {
        return u * h;
    }
    let th = m * h;
    let k = skew(w);
    let v = DMat3::IDENTITY * h
        + k * ((1.0 - th.cos()) / (m * m))
        + k * k * ((h - th.sin() / m) / (m * m));
    v * u
}

impl Aba {
    /// The cat at `angles` (by link), its root at `root_at` turned `root_rot`, at rest.
    pub fn new(
        tree: Tree,
        settings: Settings,
        root_at: DVec3,
        root_rot: DQuat,
        angles: &[f64],
    ) -> Self {
        let n = tree.links.len();
        Self {
            mirror: Mirror::of(&tree).map(Arc::new),
            order: (0..n).collect(),
            caps: settings.caps.model(&tree),
            cap_rates: Vec::new(),
            tree,
            settings: mj::solver_switches(settings),
            root_at,
            root_rot,
            root_vel: Motion::ZERO,
            q: angles.to_vec(),
            qd: vec![0.0; n],
            drives: vec![Drive::Free; n],
            springs: Vec::new(),
            obstacles: Vec::new(),
            applied: vec![Force::ZERO; n],
            paw_forces: [DVec3::ZERO; 4],
            max_penetration: 0.0,
            max_pad: 0.0,
            held: None,
            contact_impulse: Force::ZERO,
            capped: vec![false; n],
            drive_torque: vec![0.0; n],
            spring_tension: Vec::new(),
            rows: 0,
            residual: 0.0,
            sweeps: 0,
            solves: 0,
            relinearised: 0,
            warm: Vec::new(),
            warm_limits: Vec::new(),
            warm_motors: Vec::new(),
            pull_impulse: Vec::new(),
            warm_pulls: Vec::new(),
            actuators: None,
            probe: mj::Probe::new(),
            at: vec![DVec3::ZERO; n],
            rot: vec![DQuat::IDENTITY; n],
            s: vec![Motion::ZERO; n],
            vel: vec![Motion::ZERO; n],
            bias: vec![Motion::ZERO; n],
            inertia: vec![Inertia::ZERO; n],
            ia: vec![Inertia::ZERO; n],
            pa: vec![Force::ZERO; n],
            uf: vec![Force::ZERO; n],
            d: vec![0.0; n],
            u: vec![0.0; n],
            acc: vec![Motion::ZERO; n],
            qdd: vec![0.0; n],
            manifolds: Vec::new(),
            found: Vec::new(),
            bounds: Vec::new(),
            scratch: Scratch::default(),
        }
    }

    pub fn n(&self) -> usize {
        self.tree.links.len()
    }

    /// The links in the order this substep builds its rows in: by index, or each link's mirror partner in
    /// its place. Gauss–Seidel's answer, stopped at a tolerance, depends on the order it meets the rows in, so a
    /// pose and its mirror image must meet theirs in mirrored order. Which side leads is read off the state
    /// itself, as the sign of its largest left–right difference (over each pair's angles and the midline's
    /// rolls and yaws; failing those, the same for rates; failing those, the root's pose and twist out of the
    /// sagittal plane). Each of those differences is negated exactly by the mirror, so a pose leads with one
    /// side and its mirror with the other. The largest decides, not the first, so a pair that is nearly
    /// symmetric cannot flip the order on round-off.
    fn mirror_order(&mut self) {
        let n = self.n();
        self.order.clear();
        let Some(mirror) = self.mirror.as_ref() else {
            self.order.extend(0..n);
            return;
        };
        let odd = |x: &[f64]| {
            (0..n)
                .map(|i| {
                    let j = mirror.link[i];
                    match j.cmp(&i) {
                        std::cmp::Ordering::Equal if mirror.sign[i] < 0.0 => x[i],
                        std::cmp::Ordering::Greater => x[i] - mirror.sign[i] * x[j],
                        _ => 0.0,
                    }
                })
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .filter(|d| *d != 0.0)
        };
        let (at, rot, vel) = (self.root_at, self.root_rot, self.root_vel);
        let lead = odd(&self.q).or_else(|| odd(&self.qd)).or_else(|| {
            [at.x, rot.y, rot.z, vel.v.x, vel.w.y, vel.w.z]
                .into_iter()
                .find(|&d| d != 0.0)
        });
        if lead.is_some_and(|d| d < 0.0) {
            self.order.extend_from_slice(&mirror.link);
        } else {
            self.order.extend(0..n);
        }
    }

    /// Each body's origin and rotation (Featherstone 2008 §4.4's forward kinematics), into the scratch, with
    /// its hinge subspace and spatial inertia.
    fn kinematics(&mut self) {
        for i in 0..self.n() {
            let l = &self.tree.links[i];
            match l.parent {
                None => {
                    self.at[i] = self.root_at;
                    self.rot[i] = self.root_rot;
                }
                Some(p) => {
                    let from = l.origin - self.tree.links[p].origin;
                    if l.slide {
                        self.at[i] = self.at[p] + self.rot[p] * (from + l.axis * self.q[i]);
                        self.rot[i] = self.rot[p];
                        self.s[i] = Motion {
                            w: DVec3::ZERO,
                            v: self.rot[p] * l.axis,
                        };
                    } else {
                        self.at[i] = self.at[p] + self.rot[p] * from;
                        self.rot[i] = self.rot[p] * DQuat::from_axis_angle(l.axis, self.q[i]);
                        self.s[i] = Motion::turn(self.rot[p] * l.axis, self.at[i]);
                    }
                }
            }
            let r = DMat3::from_quat(self.rot[i]);
            let com = self.at[i] + r * (l.com - l.origin);
            self.inertia[i] = Inertia::body(l.mass, com, r * l.inertia * r.transpose());
        }
    }

    /// Body velocities and bias accelerations from the root's velocity and the hinge rates.
    fn velocities(&mut self) {
        for i in 0..self.n() {
            match self.tree.links[i].parent {
                None => {
                    self.vel[i] = self.root_vel;
                    self.bias[i] = Motion::ZERO;
                }
                Some(p) => {
                    let vj = self.s[i] * self.qd[i];
                    self.vel[i] = self.vel[p] + vj;
                    self.bias[i] = self.vel[i].cross_motion(&vj);
                }
            }
        }
    }

    /// The world centre of mass of body `i`, after `kinematics`.
    fn com(&self, i: usize) -> DVec3 {
        let l = &self.tree.links[i];
        self.at[i] + self.rot[i] * (l.com - l.origin)
    }

    /// The ABA's first two passes (Table 7.1): articulated inertias and bias forces, leaves to root, with
    /// joint forces `tau` and armatures `armature`; `pa` must hold each body's own bias force.
    fn articulate(&mut self, tau: &[f64], armature: &[f64]) {
        for i in 0..self.n() {
            self.ia[i] = self.inertia[i];
        }
        for i in (1..self.n()).rev() {
            let p = self.tree.links[i].parent.expect("a hinge");
            let s = self.s[i];
            let uf = self.ia[i].mul(&s);
            let d = uf.dot(&s) + armature[i] + self.tree.links[i].passive.armature;
            let u = tau[i] - self.pa[i].dot(&s);
            let ia = self.ia[i].minus_outer(&uf, d);
            let pa = self.pa[i] + ia.mul(&self.bias[i]) + uf * (u / d);
            self.ia[p] += ia;
            self.pa[p] += pa;
            self.uf[i] = uf;
            self.d[i] = d;
            self.u[i] = u;
        }
    }

    /// The ABA's third pass: accelerations (or velocity changes) root to leaves, the root's returned and
    /// the hinges' into `qdd`.
    fn descend(&mut self, with_bias: bool) -> Motion {
        let root = -self.ia[0].solve(&self.pa[0]);
        self.acc[0] = root;
        for i in 1..self.n() {
            let p = self.tree.links[i].parent.expect("a hinge");
            let a = if with_bias {
                self.acc[p] + self.bias[i]
            } else {
                self.acc[p]
            };
            self.qdd[i] = (self.u[i] - self.uf[i].dot(&a)) / self.d[i];
            self.acc[i] = a + self.s[i] * self.qdd[i];
        }
        root
    }

    /// The velocity change from impulses on bodies and hinges, through the articulated inertias of the last
    /// `articulate` (its second and third passes again, with no bias: the test-impulse method).
    fn respond(&self, bodies: &[(usize, Force)], joints: &[(usize, f64)]) -> Response {
        let n = self.n();
        let mut pa = vec![Force::ZERO; n];
        let mut tau = vec![0.0; n];
        for (b, f) in bodies {
            pa[*b] = pa[*b] - *f;
        }
        for (j, t) in joints {
            tau[*j] += t;
        }
        let mut u = vec![0.0; n];
        for i in (1..n).rev() {
            let p = self.tree.links[i].parent.expect("a hinge");
            u[i] = tau[i] - pa[i].dot(&self.s[i]);
            let up = pa[i] + self.uf[i] * (u[i] / self.d[i]);
            pa[p] += up;
        }
        let root = -self.ia[0].solve(&pa[0]);
        let mut dv = vec![Motion::ZERO; n];
        let mut dq = vec![0.0; n];
        dv[0] = root;
        for i in 1..n {
            let p = self.tree.links[i].parent.expect("a hinge");
            dq[i] = (u[i] - self.uf[i].dot(&dv[p])) / self.d[i];
            dv[i] = dv[p] + self.s[i] * dq[i];
        }
        Response { root, joints: dq }
    }

    /// The rows in generalized velocities, into `space` (`Space`). A body's response is linear in the
    /// spatial force on it, so a body with more than six rows answers all of them from its six unit forces'
    /// responses. `work` is the build's own, kept between calls.
    fn generalized(&self, rows: &[Row], space: &mut Space, work: &mut Generalized) {
        let (n, m) = (self.n(), rows.len());
        let Generalized {
            needed,
            order,
            place,
            dense,
            jobs,
            into_row,
            groups,
            done,
            cols,
            batch,
        } = work;
        // The links the rows read, with their ancestors, in tree order: all a response needs, and the
        // only hinges a row's rate reads.
        needed.clear();
        needed.resize(n, false);
        for part in rows.iter().flat_map(Row::parts) {
            let mut i = part.link();
            while !needed[i] {
                needed[i] = true;
                match self.tree.links[i].parent {
                    Some(p) => i = p,
                    None => break,
                }
            }
        }
        order.clear();
        order.extend((1..n).filter(|&i| needed[i]));
        place.clear();
        place.resize(n, usize::MAX);
        for (k, &i) in order.iter().enumerate() {
            place[i] = 6 + k;
        }
        let dim = 6 + order.len();
        // The Jacobians, sparse: a body's force reads the root's motion and the hinges on its path.
        let Space {
            dim: space_dim,
            start,
            index,
            value,
            resp,
        } = space;
        *space_dim = dim;
        start.clear();
        start.push(0);
        index.clear();
        value.clear();
        dense.clear();
        dense.resize(dim, 0.0);
        for row in rows {
            for part in row.parts() {
                match part {
                    Part::Body(body, force) => {
                        for (d, x) in dense.iter_mut().zip(force.to_array()) {
                            *d += x;
                        }
                        let mut i = body;
                        while i > 0 {
                            dense[place[i]] += force.dot(&self.s[i]);
                            i = self.tree.links[i].parent.expect("a hinge");
                        }
                    }
                    Part::Joint(joint, share) => dense[place[joint]] += share,
                }
            }
            for (k, d) in dense.iter_mut().enumerate() {
                if *d != 0.0 {
                    index.push(k);
                    value.push(*d);
                    *d = 0.0;
                }
            }
            start.push(index.len());
        }
        // The test impulses to respond to: a body with more than six rows its six unit forces, any other
        // row its parts, each into its row's response.
        jobs.clear();
        into_row.clear();
        groups.clear();
        done.clear();
        done.resize(m, false);
        for c in 0..m {
            if done[c] {
                continue;
            }
            cols.clear();
            match rows[c] {
                Row::Body { body, .. } => cols.extend(
                    (c..m).filter(|&k| matches!(rows[k], Row::Body { body: b, .. } if b == body)),
                ),
                Row::Joint { .. } | Row::Parts(_) => cols.push(c),
            }
            if let (Row::Body { body, .. }, true) = (&rows[c], cols.len() > 6) {
                groups.push((jobs.len(), cols.clone()));
                for k in 0..6 {
                    let mut axes = [DVec3::ZERO; 2];
                    axes[k / 3][k % 3] = 1.0;
                    let force = Force {
                        n: axes[0],
                        f: axes[1],
                    };
                    jobs.push((*body, force, 0.0));
                    into_row.push(None);
                }
            } else {
                for &k in cols.iter() {
                    for part in rows[k].parts() {
                        jobs.push(match part {
                            Part::Body(body, force) => (body, force, 0.0),
                            Part::Joint(joint, share) => (joint, Force::ZERO, share),
                        });
                        into_row.push(Some(k));
                    }
                }
            }
            for &k in cols.iter() {
                done[k] = true;
            }
        }
        self.respond_batch(jobs, order, dim, batch);
        let answers = &batch.out;
        resp.clear();
        resp.resize(m * dim, 0.0);
        for (answer, row) in answers.chunks(dim).zip(into_row.iter()) {
            if let Some(k) = *row {
                for (o, g) in resp[k * dim..(k + 1) * dim].iter_mut().zip(answer) {
                    *o += g;
                }
            }
        }
        for (first, cols) in groups.iter() {
            let unit = &answers[first * dim..(first + 6) * dim];
            for &k in cols {
                let Row::Body { force, .. } = rows[k] else {
                    unreachable!()
                };
                let out = &mut resp[k * dim..(k + 1) * dim];
                for (x, unit) in force.to_array().into_iter().zip(unit.chunks(dim)) {
                    for (o, g) in out.iter_mut().zip(unit) {
                        *o += x * g;
                    }
                }
            }
        }
    }

    /// `respond_along` for each of `jobs` (a force on a link and a torque on its hinge), into `work.out`, each
    /// answer in generalized velocities (`Space`, `dim` wide: the root's motion, then `order`'s hinge rates). The jobs
    /// run `LANES` at a time down the tree, so each link's arithmetic for them overlaps: one response is a
    /// chain of dependent steps from the root out. Each lane does `respond_along`'s arithmetic exactly.
    fn respond_batch(
        &self,
        jobs: &[(usize, Force, f64)],
        order: &[usize],
        dim: usize,
        work: &mut Batch,
    ) {
        let n = self.n();
        let Batch { out, u, dv } = work;
        out.clear();
        out.resize(jobs.len() * dim, 0.0);
        u.clear();
        u.resize(n, [0.0; LANES]);
        dv.clear();
        dv.resize(n, [Motion::ZERO; LANES]);
        let root = self.ia[0].factor();
        for (batch, answers) in jobs.chunks(LANES).zip(out.chunks_mut(LANES * dim)) {
            for (k, &(link, force, torque)) in batch.iter().enumerate() {
                let mut pa = Force::ZERO - force;
                let mut i = link;
                while let Some(p) = self.tree.links[i].parent {
                    u[i][k] = if i == link { torque } else { 0.0 } - pa.dot(&self.s[i]);
                    pa += self.uf[i] * (u[i][k] / self.d[i]);
                    i = p;
                }
                dv[0][k] = -root.solve(&pa);
                answers[k * dim..k * dim + 6].copy_from_slice(&dv[0][k].to_array());
            }
            for (place, &i) in order.iter().enumerate() {
                let p = self.tree.links[i].parent.expect("a hinge");
                let (from, d, uf, s) = (dv[p], self.d[i], self.uf[i], self.s[i]);
                for k in 0..batch.len() {
                    let dq = (u[i][k] - uf.dot(&from[k])) / d;
                    dv[i][k] = from[k] + s * dq;
                    answers[k * dim + 6 + place] = dq;
                }
            }
            for (k, &(link, ..)) in batch.iter().enumerate() {
                let mut i = link;
                while let Some(p) = self.tree.links[i].parent {
                    u[i][k] = 0.0;
                    i = p;
                }
            }
        }
    }

    /// `respond` to one force on `link` and torque on its hinge, solved only along the link's path to the
    /// root (the only links a single force touches on the way up) and down to the links of `order` (in tree
    /// order, closed under parents). `u` is zero outside the path, and left so. One at a time, the reference
    /// `respond_batch` is checked against.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn respond_along(
        &self,
        link: usize,
        force: Force,
        torque: f64,
        order: &[usize],
        u: &mut [f64],
        dv: &mut [Motion],
        dq: &mut [f64],
    ) {
        let mut pa = Force::ZERO - force;
        let mut i = link;
        while let Some(p) = self.tree.links[i].parent {
            u[i] = if i == link { torque } else { 0.0 } - pa.dot(&self.s[i]);
            pa += self.uf[i] * (u[i] / self.d[i]);
            i = p;
        }
        dv[0] = -self.ia[0].solve(&pa);
        for &i in order {
            let p = self.tree.links[i].parent.expect("a hinge");
            dq[i] = (u[i] - self.uf[i].dot(&dv[p])) / self.d[i];
            dv[i] = dv[p] + self.s[i] * dq[i];
        }
        let mut i = link;
        while let Some(p) = self.tree.links[i].parent {
            u[i] = 0.0;
            i = p;
        }
    }

    fn measure(row: &Row, bodies: &[Motion], joints: &[f64]) -> f64 {
        let part = |part: &Part| match *part {
            Part::Body(body, force) => force.dot(&bodies[body]),
            Part::Joint(joint, share) => share * joints[joint],
        };
        match row {
            Row::Body { body, force, .. } => force.dot(&bodies[*body]),
            Row::Joint { joint, sign } => sign * joints[*joint],
            Row::Parts(parts) => parts.iter().map(part).sum(),
        }
    }

    /// The order the pulls' rows are built in (springs, then from `first` the muscle rows): as given, or,
    /// when this substep's rows lead with the other side (`mirror_order`), each pull's mirror partner in its
    /// place. A spring's partner is the spring whose ends are its own reflected; a muscle row's, the row over
    /// its hinges' partners, counted in order among the rows over the same hinges. Pulls with no partner keep
    /// their places.
    fn pull_order(&self, pulls: &[Pull], first: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..pulls.len()).collect();
        let Some(mirror) = self.mirror.as_ref() else {
            return order;
        };
        if self.order.iter().enumerate().all(|(k, &i)| k == i) {
            return order;
        }
        let spring_partner = |a: &Spring| {
            self.springs.iter().position(|b| {
                let ends = match (&a.ends, &b.ends) {
                    (
                        Ends::Bodies { a, at_a, b, at_b },
                        Ends::Bodies {
                            a: a2,
                            at_a: at_a2,
                            b: b2,
                            at_b: at_b2,
                        },
                    ) => {
                        mirror.link[*a] == *a2
                            && mirror.link[*b] == *b2
                            && reflect(*at_a) == *at_a2
                            && reflect(*at_b) == *at_b2
                    }
                    (Ends::Joints(x), Ends::Joints(y)) => {
                        x.len() == y.len()
                            && x.iter().zip(y).all(|(&(i, arm), &(j, arm2))| {
                                mirror.link[i] == j && mirror.sign[i] * arm == arm2
                            })
                    }
                    _ => false,
                };
                ends && (a.k, a.c, a.rest) == (b.k, b.c, b.rest)
            })
        };
        let springs: Option<Vec<usize>> = self.springs.iter().map(spring_partner).collect();
        if let Some(springs) = springs.filter(|p| p.len() == first) {
            order[..first].copy_from_slice(&springs);
        }
        let joints = |pull: &Pull, map: bool| -> Vec<usize> {
            let mut js: Vec<usize> = match &pull.row {
                Row::Parts(parts) => parts
                    .iter()
                    .map(|p| if map { mirror.link[p.link()] } else { p.link() })
                    .collect(),
                _ => Vec::new(),
            };
            js.sort_unstable();
            js
        };
        let own: Vec<Vec<usize>> = pulls[first..].iter().map(|p| joints(p, false)).collect();
        let mut partner = Vec::with_capacity(own.len());
        for (k, pull) in pulls[first..].iter().enumerate() {
            let rank = own[..k].iter().filter(|o| **o == own[k]).count();
            let want = joints(pull, true);
            match own
                .iter()
                .enumerate()
                .filter(|(_, o)| **o == want)
                .nth(rank)
            {
                Some((p, _)) => partner.push(first + p),
                None => return order,
            }
        }
        order[first..].copy_from_slice(&partner);
        order
    }

    /// Each spring's pull over a substep `h`: its row, its shortening rate, with the implicit tension
    /// k·x + (c + h·k)·ṡ⁺ for stretch x at the substep's start, as a pull of force k·x at a predicted speed of
    /// 0 and slope c + h·k. A muscle's ends pull along the line between them, a tendon's turn its joints by
    /// their moment arms.
    fn spring_pulls(&self, h: f64) -> Vec<Pull> {
        self.springs
            .iter()
            .map(|spring| {
                let (row, stretch) = self.spring_row(spring);
                Pull {
                    row,
                    force: spring.k * stretch,
                    slope: spring.c + h * spring.k,
                    v_hat: 0.0,
                }
            })
            .collect()
    }

    fn spring_row(&self, spring: &Spring) -> (Row, f64) {
        {
            match spring.ends {
                Ends::Bodies { a, at_a, b, at_b } => {
                    let at = |i: usize, p: DVec3| {
                        self.at[i] + self.rot[i] * (p - self.tree.links[i].origin)
                    };
                    let (pa, pb) = (at(a, at_a), at(b, at_b));
                    let along = (pb - pa).normalize_or_zero();
                    let row = Row::Parts(vec![
                        Part::Body(a, Force::at(pa, along)),
                        Part::Body(b, Force::at(pb, -along)),
                    ]);
                    (row, pa.distance(pb) - spring.rest)
                }
                Ends::Joints(ref joints) => {
                    let row = Row::Parts(
                        joints
                            .iter()
                            .map(|&(joint, arm)| Part::Joint(joint, -arm))
                            .collect(),
                    );
                    let length: f64 = joints.iter().map(|&(joint, arm)| arm * self.q[joint]).sum();
                    (row, length - spring.rest)
                }
            }
        }
    }

    /// A muscle row's pull: its row the shortening rate −Σ dl/dq·q̇ over its hinges.
    fn muscle_pull(row: &MuscleRow) -> Pull {
        Pull {
            row: Row::Parts(
                row.joints
                    .iter()
                    .map(|&(joint, dl_dq)| Part::Joint(joint, -dl_dq))
                    .collect(),
            ),
            force: row.force,
            slope: row.slope,
            v_hat: row.v_hat,
        }
    }

    /// A velocity change `dv` of the centres of mass of `bodies` (each by its own mass, as the harness's
    /// push): an impulse through the articulated inertia.
    pub fn push(&mut self, bodies: &[usize], dv: DVec3) {
        self.kinematics();
        self.velocities();
        let n = self.n();
        self.pa = vec![Force::ZERO; n];
        self.articulate(&vec![0.0; n], &vec![0.0; n]);
        let impulses: Vec<(usize, Force)> = bodies
            .iter()
            .map(|b| (*b, Force::at(self.com(*b), dv * self.tree.links[*b].mass)))
            .collect();
        let r = self.respond(&impulses, &[]);
        self.root_vel += r.root;
        for i in 1..n {
            self.qd[i] += r.joints[i];
        }
    }

    /// One step of `dt`, in `settings.substeps` substeps.
    pub fn step(&mut self, dt: f64) {
        let h = dt / f64::from(self.settings.substeps);
        for _ in 0..self.settings.substeps {
            if self.probe.on() {
                let mut probe = std::mem::take(&mut self.probe);
                probe.substep(self, h, |aba| aba.substep(h));
                self.probe = probe;
            } else {
                self.substep(h);
            }
        }
        self.applied.iter_mut().for_each(|f| *f = Force::ZERO);
    }

    /// The cat's mass, centre of mass, and momentum about it (angular, linear), after `kinematics` and
    /// `velocities`.
    fn momentum(&self) -> (f64, DVec3, DVec3, DVec3) {
        let mut mass = 0.0;
        let mut c = DVec3::ZERO;
        for (i, l) in self.tree.links.iter().enumerate() {
            mass += l.mass;
            c += self.com(i) * l.mass;
        }
        c /= mass;
        let (mut ang, mut lin) = (DVec3::ZERO, DVec3::ZERO);
        for i in 0..self.n() {
            let h = self.inertia[i].mul(&self.vel[i]);
            // About the centre of mass: n − c × f.
            ang += h.n - c.cross(h.f);
            lin += h.f;
        }
        (mass, c, ang, lin)
    }

    /// The cat's angular momentum about its centre of mass and its linear momentum, world.
    pub fn momenta(&mut self) -> (DVec3, DVec3) {
        self.kinematics();
        self.velocities();
        let (_, _, ang, lin) = self.momentum();
        (ang, lin)
    }

    /// The cat's whole rotational inertia about its centre of mass `c`, after `kinematics`.
    fn inertia_about(&self, c: DVec3) -> DMat3 {
        let mut total = DMat3::ZERO;
        for (i, l) in self.tree.links.iter().enumerate() {
            if l.mass == 0.0 {
                continue;
            }
            let r = DMat3::from_quat(self.rot[i]);
            let d = self.com(i) - c;
            total += r * l.inertia * r.transpose()
                + (DMat3::IDENTITY * d.length_squared() - super::spatial::outer(d, d)) * l.mass;
        }
        total
    }

    /// The free motion's velocity change: `passes` evaluations of the ABA with the velocity-product terms
    /// at the mean of the start and the latest end velocity.
    fn free_motion(&mut self, h: f64, tau: &[f64], armature: &[f64]) {
        let n = self.n();
        let root0 = self.root_vel;
        let mut qd0 = std::mem::take(&mut self.scratch.qd0);
        let mut qd1 = std::mem::take(&mut self.scratch.qd1);
        qd0.clone_from(&self.qd);
        qd1.clone_from(&qd0);
        let mut root1 = root0;
        for _ in 0..self.settings.midpoint_passes.max(1) {
            self.root_vel = (root0 + root1) * 0.5;
            for i in 0..n {
                self.qd[i] = 0.5 * (qd0[i] + qd1[i]);
            }
            self.velocities();
            for i in 0..n {
                let l = &self.tree.links[i];
                let weight = Force::at(self.com(i), DVec3::NEG_Y * l.mass * self.settings.gravity);
                let momentum = self.inertia[i].mul(&self.vel[i]);
                self.pa[i] = self.vel[i].cross_force(&momentum) - weight - self.applied[i];
            }
            // The drive's −(c + h·k)·q̇ is at the start velocity: with the armature it makes the drive's
            // velocity terms act at the end, whatever the bias terms' velocity.
            self.articulate(tau, armature);
            let root_acc = self.descend(true);
            root1 = root0 + root_acc * h;
            for i in 1..n {
                qd1[i] = qd0[i] + h * self.qdd[i];
            }
        }
        self.root_vel = root1;
        self.qd.clone_from(&qd1);
        (self.scratch.qd0, self.scratch.qd1) = (qd0, qd1);
        self.velocities();
    }

    fn substep(&mut self, h: f64) {
        let n = self.n();
        let cfg = self.settings;
        self.kinematics();
        self.velocities();
        let (mass, c0, ang_now, lin_now) = self.momentum();
        let (ang0, lin0) = match &self.held {
            Some(held) if held.root_vel == self.root_vel && held.qd == self.qd => {
                (held.ang, held.lin)
            }
            _ => (ang_now, lin_now),
        };

        // Each drive's law acts implicitly, spring and damper at the substep's end. A muscle-driven hinge
        // whose implicit torque at the end rate, k·(θ_eq − θ) − (c + h·k)·θ̇⁺, passes its muscles' cap that
        // way (`Aba::caps`, at the substep's starting angle and its end rate) becomes a boxed motor row, and the
        // substep is run again from its start, until no other hinge passes its cap: first after the free
        // motion, then after the constraints, whose impulses act through the drives' armature too. The cap
        // is not decided on the explicit law at the start: the torque applied is the implicit one, which
        // can pass a cap the explicit law is under, or pull against a cap of 0.
        let root_start = self.root_vel;
        let mut qd_start = std::mem::take(&mut self.scratch.qd_start);
        qd_start.clone_from(&self.qd);
        self.cap_rates.clone_from(&qd_start);
        if cfg.caps_still {
            self.cap_rates.iter_mut().for_each(|r| *r = 0.0);
        }
        self.mirror_order();
        let mut boxed = std::mem::take(&mut self.scratch.boxed);
        boxed.clear();
        boxed.resize(n, false);
        let mut muscles = std::mem::take(&mut self.scratch.muscles);
        let mut motors = std::mem::take(&mut self.scratch.motors);
        let mut contacts = std::mem::take(&mut self.scratch.contacts);
        loop {
            // 1. Free motion.
            self.free_motion_boxed(h, &qd_start, &mut boxed, root_start, &mut motors);
            // The muscle rows, from the predicted rates.
            muscles.clear();
            if let Some(actuators) = self.actuators.as_mut() {
                actuators.rows(&self.q, &self.qd, h, &mut muscles);
                debug_assert!(
                    muscles
                        .iter()
                        .flat_map(|row| &row.joints)
                        .all(|&(j, _)| !matches!(
                            self.drives[j],
                            Drive::Law { group: Some(_), .. }
                        )),
                    "a muscle row spans a hinge with a muscle-capped drive"
                );
            }
            // 2. Constraints.
            contacts = self.contacts(h, contacts);
            self.constrain(h, &contacts, &motors, &muscles);
            if !self.box_over_cap(h, &mut boxed) {
                break;
            }
            self.root_vel = root_start;
            self.qd.clone_from(&qd_start);
            self.velocities();
        }
        for i in 1..n {
            match self.drives[i] {
                _ if boxed[i] => {}
                Drive::Law { k, c, theta_eq, .. } => {
                    self.drive_torque[i] = k * (theta_eq - self.q[i]) - (c + h * k) * self.qd[i];
                }
                Drive::Free => self.drive_torque[i] = 0.0,
            }
            self.capped[i] &= boxed[i];
        }
        // The impulse from outside: the contacts', the applied forces' and gravity's (no moment about the
        // centre of mass), all at the substep's starting configuration, where they acted.
        let outside = self
            .applied
            .iter()
            .fold(self.contact_impulse, |sum, f| sum + *f * h);
        let ang = ang0 + outside.n - c0.cross(outside.f);
        let lin = lin0 + outside.f + DVec3::NEG_Y * mass * cfg.gravity * h;
        let v_end: Vec<f64> = muscles
            .iter()
            .map(|row| row.joints.iter().map(|&(j, d)| d * self.qd[j]).sum())
            .collect();
        self.integrate(h);
        if let Some(actuators) = self.actuators.as_mut() {
            let impulses = &self.pull_impulse[self.springs.len()..];
            actuators.after(&self.q, &self.qd, impulses, &v_end, h);
        }
        self.rebuild_base(mass, ang, lin);
        let mut qd = self.held.take().map_or_else(Vec::new, |held| held.qd);
        qd.clone_from(&self.qd);
        self.held = Some(Held {
            ang,
            lin,
            root_vel: self.root_vel,
            qd,
        });
        self.scratch.qd_start = qd_start;
        self.scratch.boxed = boxed;
        self.scratch.muscles = muscles;
        self.scratch.motors = motors;
        self.scratch.contacts = contacts;
    }

    /// Marks each muscle-driven hinge not yet `boxed` whose implicit torque at the rate now passes its cap
    /// that way, at the substep's starting angle and the rate now (its end rate); whether any was.
    fn box_over_cap(&self, h: f64, boxed: &mut [bool]) -> bool {
        let mut crossed = false;
        for i in 1..self.n() {
            if let Drive::Law {
                k,
                c,
                theta_eq,
                group: Some(g),
            } = self.drives[i]
                && !boxed[i]
            {
                let th = self.q[i];
                let end = k * (theta_eq - th) - (c + h * k) * self.qd[i];
                let [down, up] = self
                    .caps
                    .caps_moving(i, g, th, self.qd[i], 1.0, &self.cap_rates);
                if end.abs() > if end >= 0.0 { up } else { down } {
                    boxed[i] = true;
                    crossed = true;
                }
            }
        }
        crossed
    }

    /// The free motion from the substep's start (`root_start`, `qd_start`), the drives acting implicitly
    /// but for the `boxed` hinges, rerun with each hinge that passes its cap boxed; the boxed hinges'
    /// motor rows into `motors`.
    fn free_motion_boxed(
        &mut self,
        h: f64,
        qd_start: &[f64],
        boxed: &mut [bool],
        root_start: Motion,
        motors: &mut Vec<Motor>,
    ) {
        let n = self.n();
        let mut tau = std::mem::take(&mut self.scratch.tau);
        let mut armature = std::mem::take(&mut self.scratch.armature);
        loop {
            tau.clear();
            tau.resize(n, 0.0);
            armature.clear();
            armature.resize(n, 0.0);
            motors.clear();
            for i in 1..n {
                let Drive::Law {
                    k,
                    c,
                    theta_eq,
                    group,
                } = self.drives[i]
                else {
                    continue;
                };
                let (th, w) = (self.q[i], qd_start[i]);
                let damping = c + h * k;
                match group {
                    // The usual max-force motor: the implicit law as a soft joint row, its impulse boxed by
                    // the cap each way. With τ = λ/h, k·(θ_eq − θ) − (c + h·k)·θ̇⁺ = τ is the row
                    // θ̇⁺ + γ·λ = k·(θ_eq − θ)/(c + h·k), γ = 1/(h·(c + h·k)) (Catto, *Soft Constraints*,
                    // GDC 2011). Inside the box it is the implicit drive, at the box the cap, so a light
                    // hinge cannot bang between ± the cap as a constant torque would.
                    Some(g) if boxed[i] => {
                        motors.push(Motor {
                            joint: i,
                            rate: k * (theta_eq - th) / damping,
                            gamma: 1.0 / (h * damping),
                            caps: FvBox {
                                h,
                                link: i,
                                group: g,
                                angle: th,
                            },
                        });
                    }
                    _ => {
                        tau[i] = k * (theta_eq - th) - damping * w;
                        armature[i] = h * damping;
                    }
                }
            }
            // The joints' passive tissue, implicit as a drive is, and never capped.
            for i in 1..n {
                let p = self.tree.links[i].passive;
                if p.k != 0.0 || p.c != 0.0 {
                    let damping = p.c + h * p.k;
                    tau[i] += -p.k * self.q[i] - damping * qd_start[i];
                    armature[i] += h * damping;
                }
            }
            self.free_motion(h, &tau, &armature);
            if !self.box_over_cap(h, boxed) {
                (self.scratch.tau, self.scratch.armature) = (tau, armature);
                return;
            }
            self.root_vel = root_start;
            self.qd.clear();
            self.qd.extend_from_slice(qd_start);
            self.velocities();
        }
    }

    /// The constraint solve on `contacts`, the limits near their stops and the muscle-driven hinges'
    /// `motors`, from the velocities now; applies the impulses.
    fn constrain(&mut self, h: f64, contacts: &[Contact], motors: &[Motor], muscles: &[MuscleRow]) {
        let cfg = self.settings;
        // The springs' and muscle rows' pulls, the muscle rows last.
        let mut pulls = self.spring_pulls(h);
        let first = pulls.len();
        pulls.extend(muscles.iter().map(Self::muscle_pull));
        let mut muscles = muscles.to_vec();
        self.pull_impulse = vec![0.0; pulls.len()];
        self.relinearised = 0;
        let mut work = std::mem::take(&mut self.scratch.rows);
        let Rows {
            rows,
            kinds,
            target,
            motors: sorted,
            soft,
            diag,
            free,
            lambda,
            x,
            limits,
            exact,
        } = &mut work;
        rows.clear();
        kinds.clear();
        target.clear();
        self.max_penetration = 0.0;
        self.max_pad = 0.0;
        self.contact_impulse = Force::ZERO;
        for (k, c) in contacts.iter().enumerate() {
            let t = c.touch;
            let pad = cfg.pad.filter(|_| c.paw.is_some());
            if pad.is_some() {
                self.max_pad = self.max_pad.max(-t.gap);
            } else {
                self.max_penetration = self.max_penetration.max(-t.gap);
            }
            let t1 = t.normal.any_orthonormal_vector();
            let t2 = t.normal.cross(t1);
            for (m, dir) in [t.normal, t1, t2].into_iter().enumerate() {
                rows.push(Row::Body {
                    body: c.body,
                    force: Force::at(t.point, dir),
                    offset: dir.dot(c.obstacle_vel),
                });
                kinds.push(match (m, pad) {
                    (0, Some(_)) => Kind::PadNormal {
                        contact: k,
                        delta: -t.gap,
                        weight: c.weight,
                    },
                    (0, None) => Kind::Normal { contact: k },
                    _ => Kind::Tangent {
                        contact: k,
                        part: m,
                    },
                });
                target.push(0.0);
            }
            let vn = Self::measure(&rows[rows.len() - 3], &self.vel, &self.qd)
                - t.normal.dot(c.obstacle_vel);
            let push_out = if t.gap > 0.0 {
                -t.gap / h
            } else {
                cfg.erp * (-t.gap - cfg.slop).max(0.0) / h
            };
            // A bounce sets the separating speed once the shapes meet; until then the gap closes freely.
            let bounce = if vn < -cfg.bounce_threshold && c.restitution > 0.0 {
                -c.restitution * vn
            } else {
                f64::NEG_INFINITY
            };
            let len = target.len();
            target[len - 3] = push_out.max(bounce);
        }
        if cfg.limits {
            for &i in &self.order {
                let l = &self.tree.links[i];
                if i == 0 || l.hi <= l.lo {
                    continue;
                }
                let (th, w) = (self.q[i], self.qd[i]);
                // θ̇ ≥ (lo − θ)/h, and −θ̇ ≥ (θ − hi)/h, with violations pushed back at the erp.
                let ahead = th + h * w;
                let margin = if l.slide {
                    cfg.margin
                } else {
                    cfg.angle_margin
                };
                for (sign, gap, near) in [
                    (1.0, th - l.lo, ahead < l.lo + margin),
                    (-1.0, l.hi - th, ahead > l.hi - margin),
                ] {
                    if near {
                        rows.push(Row::Joint { joint: i, sign });
                        target.push(if gap > 0.0 {
                            -gap / h
                        } else {
                            -cfg.erp * gap / h
                        });
                        kinds.push(Kind::Limit {
                            joint: i,
                            upper: sign < 0.0,
                        });
                    }
                }
            }
        }
        let place = |joint: usize| self.order.iter().position(|&i| i == joint);
        sorted.clear();
        sorted.extend_from_slice(motors);
        sorted.sort_by_key(|motor| place(motor.joint));
        for motor in sorted.iter() {
            rows.push(Row::Joint {
                joint: motor.joint,
                sign: 1.0,
            });
            target.push(motor.rate);
            kinds.push(Kind::Motor {
                joint: motor.joint,
                caps: motor.caps,
                gamma: motor.gamma,
            });
        }
        // Pulls, implicit as the drives: with impulse λ = h·(F̂ + slope·(v⁺ − v̂)) ≥ 0 on the lengthening
        // speed v, the row on the shortening rate u = −v is u⁺ + γ·λ = F̂/slope − v̂, γ = 1/(h·slope),
        // λ ≥ 0. With no slope the pull is explicit: its impulse held at h·F̂.
        for index in self.pull_order(&pulls, first) {
            let pull = &pulls[index];
            rows.push(pull.row.clone());
            if pull.slope <= 0.0 {
                target.push(h * pull.force.max(0.0));
                kinds.push(Kind::Held { pull: index });
            } else {
                target.push(pull.force / pull.slope - pull.v_hat);
                kinds.push(Kind::Pull {
                    pull: index,
                    gamma: 1.0 / (h * pull.slope),
                });
            }
        }
        let m = rows.len();
        self.rows = m;
        self.residual = 0.0;
        self.paw_forces = [DVec3::ZERO; 4];
        if m == 0 {
            self.warm.clear();
            self.warm_limits.clear();
            self.warm_motors.clear();
            self.warm_pulls = self.pull_impulse.clone();
            self.publish_pulls(h);
            self.scratch.rows = work;
            return;
        }
        let model = self.caps.clone();
        let rates = std::mem::take(&mut self.cap_rates);
        let mut space = std::mem::take(&mut self.scratch.space);
        let mut generalized = std::mem::take(&mut self.scratch.generalized);
        self.generalized(rows, &mut space, &mut generalized);
        self.scratch.generalized = generalized;
        let dim = space.dim;
        let resp_of = |r: usize| space.resp(r);

        // Each row's compliance, and the Delassus matrix's diagonal with it.
        soft.clear();
        soft.extend(kinds.iter().map(|k| match k {
            Kind::Tangent { .. } => cfg.creep / h,
            _ => k.soft().unwrap_or(0.0),
        }));
        diag.clear();
        diag.extend((0..m).map(|r| space.read(r, resp_of(r)) + soft[r]));
        if let Some((k, b, imp)) = cfg.soft_limits {
            // MuJoCo's: a spring and damper on the joint's own effective inertia 1/A, implicit here.
            for r in 0..m {
                if let Kind::Limit { joint, upper } = kinds[r] {
                    let l = &self.tree.links[joint];
                    let gap = if upper {
                        l.hi - self.q[joint]
                    } else {
                        self.q[joint] - l.lo
                    };
                    if gap < 0.0 {
                        let a = diag[r];
                        let (k, damp) = (imp * k / a, imp * b / a + h * imp * k / a);
                        target[r] = -k * gap / damp;
                        soft[r] = 1.0 / (h * damp);
                        diag[r] = a + soft[r];
                    }
                }
            }
        }
        // Each motor row's caps by its rate.
        let curves: Vec<Option<RateCurve>> = kinds
            .iter()
            .map(|kind| match kind {
                Kind::Motor { caps, .. } => Some(caps.curve(&*model, &rates)),
                _ => None,
            })
            .collect();
        let curve = |r: usize| curves[r].as_ref().expect("a motor row");
        free.clear();
        free.extend(rows.iter().map(|row| {
            let off = match row {
                Row::Body { offset, .. } => *offset,
                Row::Joint { .. } | Row::Parts(_) => 0.0,
            };
            Self::measure(row, &self.vel, &self.qd) - off
        }));
        let free = &*free;
        // Warm start from last substep's impulses of the same shape point on the same obstacle.
        lambda.clear();
        lambda.resize(m, 0.0);
        for (r, kind) in kinds.iter().enumerate() {
            let (k, part) = match kind {
                Kind::Normal { contact } | Kind::PadNormal { contact, .. } => (*contact, 0),
                Kind::Tangent { contact, part } => (*contact, *part),
                Kind::Limit { joint, upper } => {
                    if !cfg.warm_limits {
                        continue;
                    }
                    if let Some((_, l)) = self
                        .warm_limits
                        .iter()
                        .find(|(key, _)| *key == (*joint, *upper))
                    {
                        lambda[r] = *l;
                    }
                    continue;
                }
                Kind::Motor { joint, caps, .. } => {
                    if let Some((_, l)) = self.warm_motors.iter().find(|(j, _)| j == joint) {
                        let (lo, hi) = caps.bounds(curve(r), free[r]);
                        lambda[r] = l.clamp(lo, hi);
                    }
                    continue;
                }
                Kind::Pull { pull, .. } => {
                    lambda[r] = self.warm_pulls.get(*pull).copied().unwrap_or(0.0);
                    continue;
                }
                Kind::Held { .. } => {
                    lambda[r] = target[r];
                    continue;
                }
            };
            if let Some((_, l)) = self.warm.iter().find(|(key, _)| *key == contacts[k].key) {
                lambda[r] = l[part];
            }
        }
        // The solve, re-run (warm, from the impulses reached) while the actuators re-linearise their muscle
        // rows at the speeds reached: Newton on each row's force law, up to `RELINEARISE_MAX` times. A row's
        // parts are fixed in the substep, so only its target and its compliance on the diagonal move.
        self.sweeps = 0;
        self.solves = 0;
        let mut block_work = std::mem::take(&mut self.scratch.block);
        let bk = &mut block_work;
        loop {
            // The solve keeps the generalized velocities' change `x` from the impulses, Σ G·λ: a row's rate
            // is its free rate, its Jacobian's reading of `x`, and its compliance's share. An impulse's
            // change moves `x` by its response, n + 5 numbers, where the rows' rates would be m.
            let moved_by = |lambda: &[f64], x: &mut Vec<f64>| {
                x.clear();
                x.resize(dim, 0.0);
                for (c, &l) in lambda.iter().enumerate() {
                    if l != 0.0 {
                        for (v, g) in x.iter_mut().zip(resp_of(c)) {
                            *v += g * l;
                        }
                    }
                }
            };
            let vel_at = |r: usize, lambda: &[f64], x: &[f64]| {
                free[r] + space.read(r, x) + soft[r] * lambda[r]
            };
            let pad = cfg.pad.unwrap_or(Pad::cat());
            // A pad row's impulse: λ = k·h·F(δ − h·v⁺, −v⁺) with v⁺ = v_other + w·λ, for a point standing for k,
            // by bisection (the right side falls as λ grows, so the root is unique and below k·h·F at λ = 0).
            let pad_impulse = |delta: f64, v_other: f64, wrr: f64, weight: f64| -> f64 {
                let at = |l: f64| {
                    let v = v_other + wrr * l;
                    weight * h * pad.force(delta - h * v, -v)
                };
                let (mut lo, mut hi) = (0.0, at(0.0));
                if hi <= 0.0 {
                    return 0.0;
                }
                for _ in 0..40 {
                    let mid = 0.5 * (lo + hi);
                    if at(mid) > mid {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            };
            let friction_of = |r: usize| -> f64 {
                match kinds[r] {
                    Kind::Normal { contact } | Kind::PadNormal { contact, .. } => {
                        contacts[contact].friction * cfg.friction_scale
                    }
                    _ => 0.0,
                }
            };
            moved_by(lambda, x);
            // Sets row `r`'s impulse.
            let set = |r: usize, l: f64, lambda: &mut [f64], x: &mut [f64]| {
                let d = l - lambda[r];
                if d == 0.0 {
                    return;
                }
                lambda[r] = l;
                for (v, g) in x.iter_mut().zip(resp_of(r)) {
                    *v += g * d;
                }
            };
            // The rigid rows' complementarity error: a normal or limit below its target with force, or above
            // it with none, and a sticking tangent's slip.
            let error = |lambda: &[f64], x: &[f64]| -> f64 {
                let mut worst = 0.0f64;
                for r in 0..m {
                    let v = vel_at(r, lambda, x);
                    let err = match kinds[r] {
                        Kind::Normal { .. } | Kind::Limit { .. } => {
                            if lambda[r] > 0.0 {
                                (v - target[r]).abs()
                            } else {
                                (target[r] - v).max(0.0)
                            }
                        }
                        Kind::Tangent { contact, part } => {
                            let n = r - part;
                            let (a, b) = (lambda[n + 1], lambda[n + 2]);
                            let size = if cfg.pyramid {
                                a.abs() + b.abs()
                            } else {
                                (a * a + b * b).sqrt()
                            };
                            let mu = contacts[contact].friction * cfg.friction_scale;
                            let inside = size < mu * lambda[n] * (1.0 - 1e-6);
                            if inside { v.abs() } else { 0.0 }
                        }
                        Kind::PadNormal { .. } | Kind::Held { .. } => 0.0,
                        Kind::Pull { .. } => {
                            let short = target[r] - v;
                            if lambda[r] <= 0.0 {
                                short.max(0.0)
                            } else {
                                short.abs()
                            }
                        }
                        // Inside its box a motor meets its target; at a bound (at the rate it gives) it may
                        // fall short.
                        Kind::Motor { caps, gamma, .. } => {
                            let wrr = diag[r];
                            let (lo, hi) = caps.bounds(curve(r), v - gamma * lambda[r]);
                            // How far the row's own update would move its impulse, as a rate: its
                            // shortfall inside the box, nothing at a bound it pushes on, and the
                            // excess of an impulse past a bound at the rate the others leave it.
                            let free = lambda[r] + (target[r] - v) / wrr;
                            (free.clamp(lo, hi) - lambda[r]).abs() * wrr
                        }
                    };
                    worst = worst.max(err);
                }
                worst
            };
            // One projected Gauss–Seidel sweep: each contact's normal then its tangents, each limit and each
            // capped drive.
            let sweep = |lambda: &mut [f64], x: &mut [f64]| {
                let mut r = 0;
                while r < m {
                    match kinds[r] {
                        Kind::Normal { .. } | Kind::PadNormal { .. } => {
                            let wrr = diag[r];
                            let v = vel_at(r, lambda, x);
                            let l = match kinds[r] {
                                Kind::PadNormal { delta, weight, .. } => {
                                    pad_impulse(delta, v - wrr * lambda[r], wrr, weight)
                                }
                                _ => (lambda[r] + (target[r] - v) / wrr).max(0.0),
                            };
                            set(r, l, lambda, x);
                            let cone = friction_of(r) * lambda[r];
                            for t in [r + 1, r + 2] {
                                let l = lambda[t] - vel_at(t, lambda, x) / diag[t];
                                set(t, l, lambda, x);
                            }
                            let (a, b) = (lambda[r + 1], lambda[r + 2]);
                            let mag = (a * a + b * b).sqrt();
                            if cfg.pyramid {
                                // The nearest point of the diamond |a| + |b| ≤ cone.
                                let over = a.abs() + b.abs() - cone;
                                if over > 0.0 {
                                    let cut = (over / 2.0).max(over - a.abs().min(b.abs()));
                                    let less = |x: f64| x.signum() * (x.abs() - cut).max(0.0);
                                    set(r + 1, less(a), lambda, x);
                                    set(r + 2, less(b), lambda, x);
                                }
                            } else if mag > cone {
                                let scale = if mag > 0.0 { cone / mag } else { 0.0 };
                                set(r + 1, a * scale, lambda, x);
                                set(r + 2, b * scale, lambda, x);
                            }
                            r += 3;
                        }
                        Kind::Held { .. } => {
                            set(r, target[r], lambda, x);
                            r += 1;
                        }
                        Kind::Motor { caps, gamma, .. } => {
                            let wrr = diag[r];
                            let v = vel_at(r, lambda, x);
                            let free = lambda[r] + (target[r] - v) / wrr;
                            let rate = v - gamma * lambda[r];
                            let l = caps.clamp(
                                curve(r),
                                free,
                                lambda[r],
                                rate,
                                wrr - gamma,
                                1e-2 * cfg.converged / wrr,
                            );
                            set(r, l, lambda, x);
                            r += 1;
                        }
                        // Pulls and limits.
                        _ => {
                            let v = vel_at(r, lambda, x);
                            let l = (lambda[r] + (target[r] - v) / diag[r]).max(0.0);
                            set(r, l, lambda, x);
                            r += 1;
                        }
                    }
                }
            };
            // The limits' block solve. PGS converges slowly on limits along a chain (the spine's, neck's and tail's
            // three-hinge joints, each carrying the light links beyond it): an impulse at one stop moves every
            // stop down the chain. So every few sweeps the limit rows are solved together, the contacts held at
            // their impulses: subspace minimisation (Silcowitz, Niebe & Erleben 2010, *Projected Gauss–Seidel
            // subspace minimization for interactive rigid body dynamics*, GRAPP) with a primal–dual active-set
            // update (Hintermüller, Ito & Kunisch 2002, *SIAM J. Optim.* 13:865). The active stops (pushing, or
            // short of their target with no push) solve W_AA·λ_A = target_A − v_A by a dense Cholesky of their
            // block of the Delassus matrix, the others carry nothing; stops that then pull leave the set and
            // stops left short join it, a few passes over. The result is clamped (stops only push) and kept only
            // if it lowers the error. Taking contacts into the block too was tried and does not converge: their
            // near-dependent points (a capsule's two on a face) and friction cones defeat the active set.
            limits.clear();
            limits.extend(
                (0..m).filter(|&r| matches!(kinds[r], Kind::Limit { .. } | Kind::Motor { .. })),
            );
            let limits = &*limits;
            let moved = |from: &[f64], to: &[f64], x: &mut [f64]| {
                for &r in limits {
                    let d = to[r] - from[r];
                    if d != 0.0 {
                        for (v, g) in x.iter_mut().zip(resp_of(r)) {
                            *v += g * d;
                        }
                    }
                }
            };
            // The Delassus matrix's block on the limit and motor rows, by their place in `limits`.
            // Built at the first block solve: a substep whose sweeps converge first never needs it.
            let nl = limits.len();
            let wl_of = || {
                let mut wl = vec![0.0; nl * nl];
                for (i, &r) in limits.iter().enumerate() {
                    for (j, &c) in limits.iter().enumerate() {
                        wl[i * nl + j] = space.read(r, resp_of(c));
                    }
                    wl[i * nl + i] += soft[r];
                }
                wl
            };
            let mut wl_built: Option<Vec<f64>> = None;
            // A row's place in the block: solved, or held: a limit that neither pushes nor is short at 0, a
            // motor whose own update would pass a bound at that bound. A motor's bound moves with its own
            // rate (force–velocity), steeply near rest on a light link, so it is held at the bound
            // linearised in its rate: `Bound(b, s)`, b + s·Δrate.
            let held = |r: usize, lambda: &[f64], x: &[f64]| -> BlockRow {
                let v = vel_at(r, lambda, x);
                match kinds[r] {
                    Kind::Motor { caps, gamma, .. } => {
                        let rate = v - gamma * lambda[r];
                        let (lo, hi) = caps.bounds(curve(r), rate);
                        let free = lambda[r] + (target[r] - v) / diag[r];
                        let up = free >= hi;
                        if !up && free > lo {
                            return BlockRow::Solve;
                        }
                        let eps = 1e-6 * rate.abs().max(1.0);
                        let (lo2, hi2) = caps.bounds(curve(r), rate + eps);
                        if up {
                            BlockRow::Bound(hi, (hi2 - hi) / eps)
                        } else {
                            BlockRow::Bound(lo, (lo2 - lo) / eps)
                        }
                    }
                    _ if lambda[r] > 0.0 || v < target[r] - cfg.converged => BlockRow::Solve,
                    _ => BlockRow::Zero,
                }
            };
            let mut block = |lambda: &mut Vec<f64>, x: &mut Vec<f64>, before: f64| -> bool {
                if limits.is_empty() {
                    return false;
                }
                let wl = &*wl_built.get_or_insert_with(wl_of);
                let Block {
                    state,
                    now,
                    cur,
                    cx,
                    next,
                    nx,
                    base,
                    ks,
                    set,
                    rhs,
                    a,
                    dense,
                } = &mut *bk;
                state.clear();
                state.extend(limits.iter().map(|&r| held(r, lambda, x)));
                cur.clone_from(lambda);
                cx.clone_from(x);
                for _ in 0..cfg.active_set_passes {
                    next.clone_from(cur);
                    for (k, &r) in limits.iter().enumerate() {
                        if state[k] == BlockRow::Zero {
                            next[r] = 0.0;
                        }
                    }
                    nx.clone_from(cx);
                    moved(cur, next, nx);
                    ks.clear();
                    ks.extend((0..limits.len()).filter(|&k| state[k] != BlockRow::Zero));
                    set.clear();
                    set.extend(ks.iter().map(|&k| limits[k]));
                    let step: &[f64] = if ks.iter().all(|&k| state[k] == BlockRow::Solve) {
                        rhs.clear();
                        rhs.extend(set.iter().map(|&r| target[r] - vel_at(r, next, nx)));
                        cholesky_solve(wl, nl, ks, rhs, dense);
                        rhs
                    } else {
                        // A held motor's row: λ + Δλ = b + s·(Σ W·Δλ − γ·Δλ), its rate's change.
                        let n = set.len();
                        a.clear();
                        a.resize(n * n, 0.0);
                        rhs.clear();
                        rhs.resize(n, 0.0);
                        for (i, (&k, &r)) in ks.iter().zip(set.iter()).enumerate() {
                            match state[k] {
                                BlockRow::Bound(b, slope) => {
                                    let Kind::Motor { gamma, .. } = kinds[r] else {
                                        unreachable!()
                                    };
                                    for (j, &c) in ks.iter().enumerate() {
                                        a[i * n + j] = -slope * wl[k * nl + c];
                                    }
                                    a[i * n + i] += 1.0 + slope * gamma;
                                    rhs[i] = b - next[r];
                                }
                                _ => {
                                    for (j, &c) in ks.iter().enumerate() {
                                        a[i * n + j] = wl[k * nl + c];
                                    }
                                    rhs[i] = target[r] - vel_at(r, next, nx);
                                }
                            }
                        }
                        lu_solve(a, n, rhs, dense);
                        &dense.x
                    };
                    base.clone_from(next);
                    for (k, &r) in set.iter().enumerate() {
                        next[r] += step[k];
                    }
                    moved(base, next, nx);
                    now.clear();
                    now.extend(limits.iter().map(|&r| held(r, next, nx)));
                    let settled = now
                        .iter()
                        .zip(state.iter())
                        .all(|(a, b)| std::mem::discriminant(a) == std::mem::discriminant(b));
                    std::mem::swap(cur, next);
                    std::mem::swap(cx, nx);
                    std::mem::swap(state, now);
                    if settled {
                        break;
                    }
                }
                // Limits only push; motors stay in their boxes at the rate reached.
                next.clone_from(cur);
                for &r in limits {
                    next[r] = match kinds[r] {
                        Kind::Motor { caps, gamma, .. } => {
                            let rate = vel_at(r, cur, cx) - gamma * cur[r];
                            let (lo, hi) = caps.bounds(curve(r), rate);
                            cur[r].clamp(lo, hi)
                        }
                        _ => cur[r].max(0.0),
                    };
                }
                moved(cur, next, cx);
                if error(next, cx) < before {
                    lambda.clone_from(next);
                    x.clone_from(cx);
                    true
                } else {
                    false
                }
            };
            let mut swept = 0;
            while swept < cfg.iterations {
                sweep(lambda, x);
                swept += 1;
                self.sweeps += 1;
                let err = error(lambda, x);
                if err < cfg.converged {
                    break;
                }
                if cfg.limit_block_every > 0
                    && swept.is_multiple_of(cfg.limit_block_every)
                    && block(lambda, x, err)
                {
                    self.solves += 1;
                    if error(lambda, x) < cfg.converged {
                        break;
                    }
                }
            }
            // The block step held its motors at their bounds linearised in the rate, and the stop test
            // allows a bound's excess up to the tolerance as a rate: each motor is put in its box at the
            // rate it reaches, as a sweep puts it. Putting one in its box moves the rates of the motors
            // coupled to it, already put in theirs (a light chain's, as the 31-body tail and spine are, by
            // many rad/s when the sweeps stopped short): the pass is repeated, on the motors left over
            // their box by more than its tolerance, until none is. A pass only shrinks impulses towards 0,
            // so the passes converge; `BOX_PASSES` bounds them.
            for pass in 0..BOX_PASSES {
                let mut over = false;
                for r in 0..m {
                    if let Kind::Motor { caps, gamma, .. } = kinds[r] {
                        let rate = vel_at(r, lambda, x) - gamma * lambda[r];
                        let tol = 1e-2 * cfg.converged / diag[r];
                        if pass > 0 {
                            let (lo, hi) = caps.bounds(curve(r), rate);
                            if lambda[r] <= hi + tol && lambda[r] >= lo - tol {
                                continue;
                            }
                        }
                        let rigid = diag[r] - gamma;
                        let l = caps.clamp(curve(r), lambda[r], lambda[r], rate, rigid, tol);
                        over |= pass > 0 && l != lambda[r];
                        set(r, l, lambda, x);
                    }
                }
                if pass > 0 && !over {
                    break;
                }
            }
            moved_by(lambda, x);
            exact.clear();
            exact.extend((0..m).map(|r| vel_at(r, lambda, x)));
            self.residual = error(lambda, x);
            if muscles.is_empty() || self.relinearised >= RELINEARISE_MAX {
                break;
            }
            let Some(actuators) = self.actuators.as_mut() else {
                break;
            };
            // Each muscle row's lengthening speed reached: minus its row's rate, less its compliance's share.
            let mut v_end = vec![0.0; muscles.len()];
            for (r, kind) in kinds.iter().enumerate() {
                match *kind {
                    Kind::Pull { pull, gamma } if pull >= first => {
                        v_end[pull - first] = gamma * lambda[r] - exact[r];
                    }
                    Kind::Held { pull } if pull >= first => v_end[pull - first] = -exact[r],
                    _ => {}
                }
            }
            let parts: Vec<Vec<(usize, f64)>> =
                muscles.iter().map(|row| row.joints.clone()).collect();
            if !actuators.relinearise(&v_end, &mut muscles, h) {
                break;
            }
            debug_assert!(
                muscles
                    .iter()
                    .zip(&parts)
                    .all(|(row, joints)| row.joints == *joints),
                "a re-linearisation moved a muscle row's joints"
            );
            self.relinearised += 1;
            for (r, kind) in kinds.iter_mut().enumerate() {
                let pull = match *kind {
                    Kind::Pull { pull, .. } | Kind::Held { pull } if pull >= first => pull,
                    _ => continue,
                };
                let row = &muscles[pull - first];
                let old = kind.soft().unwrap_or(0.0);
                let gamma = if row.slope > 0.0 {
                    target[r] = row.force / row.slope - row.v_hat;
                    *kind = Kind::Pull {
                        pull,
                        gamma: 1.0 / (h * row.slope),
                    };
                    1.0 / (h * row.slope)
                } else {
                    target[r] = h * row.force.max(0.0);
                    lambda[r] = target[r];
                    *kind = Kind::Held { pull };
                    0.0
                };
                soft[r] = gamma;
                diag[r] += gamma - old;
            }
        }
        self.scratch.block = block_work;
        self.scratch.space = space;
        self.apply_rows(rows.iter().zip(lambda.iter().copied()));
        self.warm.clear();
        self.warm_limits.clear();
        self.warm_motors.clear();
        for (r, (kind, l)) in kinds.iter().zip(lambda.iter()).enumerate() {
            if let Kind::Pull { pull, .. } | Kind::Held { pull } = *kind {
                self.pull_impulse[pull] = *l;
            }
            if let Kind::Limit { joint, upper } = *kind {
                self.warm_limits.push(((joint, upper), *l));
            }
            if let Kind::Motor { joint, caps, gamma } = *kind {
                self.warm_motors.push((joint, *l));
                let (lo, hi) = caps.bounds(curve(r), exact[r] - gamma * l);
                let tol = 1e-9 * h;
                self.capped[joint] = *l >= hi - tol || *l <= lo + tol;
                self.drive_torque[joint] = *l / h;
            }
        }
        self.warm_pulls = self.pull_impulse.clone();
        self.publish_pulls(h);
        for (k, c) in contacts.iter().enumerate() {
            let l = [lambda[3 * k], lambda[3 * k + 1], lambda[3 * k + 2]];
            self.warm.push((c.key, l));
            if let Some(leg) = c.paw {
                let nrm = c.touch.normal;
                let t1 = nrm.any_orthonormal_vector();
                let t2 = nrm.cross(t1);
                self.paw_forces[leg] += (nrm * l[0] + t1 * l[1] + t2 * l[2]) / h;
            }
        }
        drop(curves);
        self.scratch.rows = work;
        self.cap_rates = rates;
    }

    /// Applies impulse `l` along each row: the velocity change through the articulated inertia.
    fn apply_rows<'a>(&mut self, rows: impl Iterator<Item = (&'a Row, f64)>) {
        let mut bodies = Vec::new();
        let mut joints = Vec::new();
        for (row, l) in rows {
            match row {
                Row::Body { body, force, .. } => {
                    self.contact_impulse += *force * l;
                    bodies.push((*body, *force * l));
                }
                Row::Joint { joint, sign } => joints.push((*joint, sign * l)),
                Row::Parts(parts) => {
                    for part in parts {
                        match *part {
                            Part::Body(body, force) => bodies.push((body, force * l)),
                            Part::Joint(joint, share) => joints.push((joint, share * l)),
                        }
                    }
                }
            }
        }
        let r = self.respond(&bodies, &joints);
        self.root_vel += r.root;
        for i in 1..self.n() {
            self.qd[i] += r.joints[i];
        }
    }

    /// Each spring's tension over the last substep `h`, from the pulls' impulses (springs first).
    fn publish_pulls(&mut self, h: f64) {
        let springs = self.springs.len();
        self.spring_tension = self.pull_impulse[..springs].iter().map(|l| l / h).collect();
    }

    /// The root's twist that gives the cat momentum `ang` about its centre of mass and `lin`, with the
    /// hinges' rates as they are, at the configuration `integrate` left: the whole cat's locked inertia
    /// solved for the twist to add to the root's.
    fn rebuild_base(&mut self, mass: f64, ang: DVec3, lin: DVec3) {
        self.kinematics();
        self.velocities();
        let (_, c, ang1, lin1) = self.momentum();
        let dw = self.inertia_about(c).inverse() * (ang - ang1);
        let dv = (lin - lin1) / mass;
        self.root_vel += Motion {
            w: dw,
            v: dv - dw.cross(c),
        };
    }

    fn integrate(&mut self, h: f64) {
        for i in 1..self.n() {
            self.q[i] += h * self.qd[i];
        }
        let w = self.root_vel.w;
        self.root_at += screw(w, self.root_vel.at(self.root_at), h);
        self.root_rot = (DQuat::from_scaled_axis(w * h) * self.root_rot).normalize();
    }

    /// Every shape of every body against every obstacle, within the margin and as far again as the shape can
    /// move in the substep (its centre's speed and its spin times its reach, at the free motion's velocities),
    /// so a fast tail tip cannot sink before its contact exists. Contacts are found after the free motion,
    /// from the substep's starting pose, body by body in this substep's row order (`mirror_order`).
    ///
    /// Broad phase: each shape's box is built once, the obstacles' bounds are kept while they stay put,
    /// and only the obstacles meeting the box around all the shapes are tested shape by shape; the
    /// pairs, and so the contacts and their order, are those of testing every pair.
    ///
    /// parry works in f32 and its manifolds depend on its inputs' handedness, so a shape and its mirror image
    /// would meet the world a few 1e-8 m apart, and with their points in another order. In a tree that is
    /// its own mirror image (`Mirror`), a right-side shape (or a midline shape left of the plane x = 0) meets
    /// a box or a ball, whose shapes their own reflections leave alone, as its left partner's shape does in
    /// the reflected world, and its touches are reflected back: a pose and its mirror ask parry the same
    /// question.
    ///
    /// Each body's points on an obstacle are then merged where repeated and cut to four (`reduce_contacts`).
    fn contacts(&mut self, h: f64, mut out: Vec<Contact>) -> Vec<Contact> {
        out.clear();
        self.every_contact(h, &mut out);
        reduce_contacts(out)
    }

    /// `contacts` before `reduce_contacts`, into `out`: every point parry finds within its shape's margin.
    fn every_contact(&mut self, h: f64, out: &mut Vec<Contact>) {
        self.refresh_bounds();
        let mut shapes = Vec::new();
        let mut all: Option<ColliderAabb> = None;
        for &i in &self.order {
            let l = &self.tree.links[i];
            for (si, shape) in l.shapes.iter().enumerate() {
                let at = self.at[i] + self.rot[i] * shape.offset;
                let reach = shape
                    .collider
                    .aabb(Vec3::ZERO, Quat::IDENTITY, 0.0)
                    .size()
                    .length()
                    / 2.0;
                let travel =
                    self.vel[i].at(at).length() + self.vel[i].w.length() * f64::from(reach);
                let margin = self.settings.margin + travel * h;
                let b = shape_bounds(&shape.collider, at, self.rot[i], margin);
                all = Some(all.map_or(b, |a| a.merged(b)));
                shapes.push((i, si, at, margin, b));
            }
        }
        let Some(all) = all else {
            return;
        };
        let near: Vec<usize> = (0..self.obstacles.len())
            .filter(|&oi| overlap(&all, &self.bounds[oi].aabb))
            .collect();
        // Each near obstacle reflected, if its shape is its own reflection.
        let reflected: Vec<Option<Obstacle>> = near
            .iter()
            .map(|&oi| {
                let o = &self.obstacles[oi];
                let shape = o.collider.shape_scaled();
                (self.mirror.is_some()
                    && (shape.as_cuboid().is_some() || shape.as_ball().is_some()))
                .then(|| Obstacle {
                    at: reflect(o.at),
                    rot: reflect_rot(o.rot),
                    vel: reflect(o.vel),
                    ..o.clone()
                })
            })
            .collect();
        for (i, si, at, margin, b) in shapes {
            let shape = &self.tree.links[i].shapes[si];
            // The side that asks parry: a left-side or midline shape right of the plane as it is, the others
            // as their partner's shape in the reflected world.
            let flip = self.mirror.as_ref().and_then(|m| {
                let j = m.link[i];
                (j < i || (j == i && at.x.is_sign_negative())).then_some(j)
            });
            let flipped = flip.map(|j| {
                let collider = &self.tree.links[j].shapes[si].collider;
                let (at, rot) = (reflect(at), reflect_rot(self.rot[i]));
                (collider, at, rot, shape_bounds(collider, at, rot, margin))
            });
            for (&oi, mirrored) in near.iter().zip(&reflected) {
                if !overlap(&b, &self.bounds[oi].aabb) {
                    continue;
                }
                let o = &self.obstacles[oi];
                match (&flipped, mirrored) {
                    (Some((collider, at, rot, b)), Some(mirrored)) => {
                        touches_near(
                            collider,
                            *at,
                            *rot,
                            b,
                            mirrored,
                            margin,
                            &mut self.manifolds,
                            &mut self.found,
                        );
                        for t in &mut self.found {
                            t.point = reflect(t.point);
                            t.normal = reflect(t.normal);
                        }
                    }
                    _ => touches_near(
                        &shape.collider,
                        at,
                        self.rot[i],
                        &b,
                        o,
                        margin,
                        &mut self.manifolds,
                        &mut self.found,
                    ),
                }
                // parry clips a whole face, so a capsule can bring points far past the margin.
                for (pi, t) in self
                    .found
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.gap <= margin)
                {
                    out.push(Contact {
                        body: i,
                        touch: *t,
                        obstacle_vel: o.vel,
                        friction: f64::from(shape.friction.combine(o.friction).dynamic_coefficient),
                        restitution: f64::from(
                            shape.restitution.combine(o.restitution).coefficient,
                        ),
                        key: (i, si, oi, pi),
                        paw: shape.paw,
                        weight: 1.0,
                    });
                }
            }
        }
    }

    /// The hinges' rates the last substep's caps read the other hinges' from (`CapModel::caps_moving`):
    /// its starting ones.
    pub fn cap_rates(&self) -> &[f64] {
        &self.cap_rates
    }

    /// Keeps `bounds` matching `obstacles`: an obstacle's box is rebuilt only when it has moved, turned or
    /// been given another shape.
    fn refresh_bounds(&mut self) {
        self.bounds.truncate(self.obstacles.len());
        for (oi, o) in self.obstacles.iter().enumerate() {
            let kept = self.bounds.get(oi).is_some_and(|b| {
                b.at == o.at
                    && b.rot == o.rot
                    && Arc::ptr_eq(&b.shape.0, &o.collider.shape_scaled().0)
            });
            if kept {
                continue;
            }
            let b = Bounds {
                at: o.at,
                rot: o.rot,
                shape: o.collider.shape_scaled().clone(),
                aabb: o.bounds(),
            };
            match self.bounds.get_mut(oi) {
                Some(slot) => *slot = b,
                None => self.bounds.push(b),
            }
        }
    }

    /// Each link's origin, rotation, centre-of-mass velocity and angular velocity.
    pub fn states(&mut self) -> Vec<(DVec3, DQuat, DVec3, DVec3)> {
        self.kinematics();
        self.velocities();
        (0..self.n())
            .map(|i| {
                (
                    self.at[i],
                    self.rot[i],
                    self.vel[i].at(self.com(i)),
                    self.vel[i].w,
                )
            })
            .collect()
    }

    /// Kinetic and gravitational potential energy, J.
    pub fn energy(&mut self) -> (f64, f64) {
        self.kinematics();
        self.velocities();
        let mut ke = 0.0;
        let mut pe = 0.0;
        for i in 0..self.n() {
            ke += 0.5 * self.inertia[i].mul(&self.vel[i]).dot(&self.vel[i]);
            pe += self.tree.links[i].mass * self.settings.gravity * self.com(i).y;
        }
        (ke, pe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tissue 31-body cat's (`Tree::anatomy31_tissue`) 3-axis joints at gimbal lock: every yaw at ±90° (limits off), so each pitch axis
    /// lies along its roll axis. Without the armature a massless pitch link's pivot D is 0 to rounding and
    /// a push divides by it; with it D keeps `AXIAL_ARMATURE_SHARE` of what the joint carries, the push and
    /// a second of free fall stay finite.
    #[test]
    fn pivots_hold_at_gimbal_lock() {
        use super::super::model::{AXIAL_ARMATURE_SHARE, Passive};
        let locked = |tree: Tree| {
            let n = tree.links.len();
            let angles: Vec<f64> = (0..n)
                .map(|i| match tree.links[i].name.ends_with(".yaw") {
                    true if i % 2 == 0 => std::f64::consts::FRAC_PI_2,
                    true => -std::f64::consts::FRAC_PI_2,
                    false => 0.0,
                })
                .collect();
            let settings = Settings {
                limits: false,
                ..Settings::default()
            };
            let mut aba = Aba::new(tree, settings, DVec3::Y, DQuat::IDENTITY, &angles);
            aba.push(&[0], DVec3::new(0.3, 0.0, 0.1));
            aba
        };
        let pitches = |tree: &Tree| -> Vec<usize> {
            (0..tree.links.len())
                .filter(|&i| {
                    tree.links[i].name.ends_with(".pitch") && tree.links[i].passive.k > 0.0
                })
                .collect()
        };
        let mut bare = Tree::anatomy31_tissue();
        let ids = pitches(&bare);
        assert_eq!(ids.len(), 14);
        for l in &mut bare.links {
            l.passive.armature = 0.0;
        }
        let aba = locked(bare);
        let worst = ids
            .iter()
            .map(|&i| aba.d[i] / aba.tree.carried_inertia(i))
            .fold(f64::INFINITY, f64::min);
        assert!(worst < 1e-9, "no armature: pivot share {worst}");
        let tree = Tree::anatomy31_tissue();
        assert!(
            tree.links
                .iter()
                .all(|l| l.passive == Passive::NONE || l.passive.armature > 0.0)
        );
        let mut aba = locked(tree);
        for &i in &ids {
            let share = aba.d[i] / aba.tree.carried_inertia(i);
            assert!(
                share >= AXIAL_ARMATURE_SHARE * (1.0 - 1e-9),
                "{}: {share}",
                aba.tree.links[i].name
            );
        }
        assert!(aba.qd.iter().all(|w| w.is_finite()));
        for _ in 0..240 {
            aba.step(1.0 / 240.0);
        }
        assert!(aba.qd.iter().chain(&aba.q).all(|w| w.is_finite()));
        assert!(aba.root_at.is_finite());
    }

    /// The tissue 31-body cat (`Tree::anatomy31_tissue`) stands still, held as the stance harness holds it, for 2 s; then dropped limp from
    /// 0.3 m (`compare::limp_drop`'s drop: its joints passive but for a light damper) onto the floor and a
    /// tilted box, it settles within 6 s (its head, propped on the box, tips off it slowly between 2 and 4 s
    /// as the neck's tissue pulls it toward rest). No NaN either way, paws and bodies out of the floor to the solve's slop, and
    /// the cost a 240 Hz step printed.
    #[test]
    fn thirty_one_stands_and_drops() {
        use crate::physcat::aba::harness::stance;
        use crate::physcat::plant::ground;
        let dt = 1.0 / 240.0;
        let mut aba = stance(
            Tree::anatomy31_tissue(),
            Settings::default(),
            vec![ground()],
            Vec3::ZERO,
        );
        let start = aba.states();
        let t0 = std::time::Instant::now();
        let mut deepest = 0.0f64;
        for _ in 0..480 {
            aba.step(dt);
            deepest = deepest.max(aba.max_penetration);
            assert!(aba.qd.iter().all(|w| w.is_finite()));
        }
        let stand_us = t0.elapsed().as_secs_f64() / 480.0 * 1e6;
        let end = aba.states();
        let moved = start
            .iter()
            .zip(&end)
            .map(|(a, b)| a.0.distance(b.0))
            .fold(0.0, f64::max);
        let speed = end.iter().map(|s| s.2.length()).fold(0.0, f64::max);
        assert!(moved < 0.03, "a body moved {moved} m standing");
        assert!(
            speed < 0.01,
            "a body moves at {speed} m/s after 2 s standing"
        );
        assert!(deepest < 2e-3, "{deepest} m deep standing");

        let obstacles = vec![
            ground(),
            Obstacle::cuboid(
                DVec3::new(0.0, 0.05, -0.6),
                DVec3::new(1.0, 0.1, 1.0),
                DQuat::from_rotation_y(0.4),
            ),
        ];
        let mut aba = stance(
            Tree::anatomy31_tissue(),
            Settings::default(),
            obstacles,
            Vec3::Y * 0.3,
        );
        for d in aba.drives.iter_mut().skip(1) {
            *d = Drive::Law {
                k: 0.0,
                c: 0.005,
                theta_eq: 0.0,
                group: None,
            };
        }
        let t0 = std::time::Instant::now();
        let mut deepest = 0.0f64;
        for step in 0..1440 {
            aba.step(dt);
            assert!(aba.qd.iter().all(|w| w.is_finite()), "NaN at step {step}");
            if step > 120 {
                deepest = deepest.max(aba.max_penetration);
            }
        }
        let drop_us = t0.elapsed().as_secs_f64() / 1440.0 * 1e6;
        let speed = aba
            .states()
            .iter()
            .map(|s| s.2.length())
            .fold(0.0, f64::max);
        assert!(
            speed < 0.05,
            "a body moves at {speed} m/s 6 s after the drop"
        );
        assert!(deepest < 5e-3, "{deepest} m deep after landing");
        println!("31-body: standing {stand_us:.0} µs/step, limp drop {drop_us:.0} µs/step");
    }

    /// The solver's cost and residual on a fallen cat, on its side or on its back, its limb drives pulling
    /// hard (muscle-capped) and kicking, and standing for comparison: the steps after the first second
    /// recorded, then each replayed on a copy, the best of four rounds less the copy's cost.
    #[test]
    #[ignore = "measurement: cargo test --release fallen_replay -- --ignored --nocapture"]
    fn fallen_replay() {
        use crate::physcat::aba::harness;
        use crate::physcat::body::BODY;
        let dt = 1.0 / 240.0;
        crate::physcat::aba::caps::fill_now();
        for (name, tree) in [("18", Tree::cat()), ("31", Tree::anatomy31())] {
            for (label, turn) in [("standing", 0.0f64), ("side", 90.0), ("back", 175.0)] {
                let ground = vec![crate::physcat::plant::ground()];
                let mut aba =
                    harness::stance(tree.clone(), Settings::default(), ground, Vec3::ZERO);
                let fallen = turn != 0.0;
                for i in 1..aba.n() {
                    let seg = BODY
                        .segments
                        .iter()
                        .find(|s| s.name == aba.tree.links[i].name);
                    if let (Some(h), Drive::Law { k, c, theta_eq, .. }) =
                        (seg.and_then(|s| s.hinge), aba.drives[i])
                    {
                        let boost = if fallen { 4.0 } else { 1.0 };
                        aba.drives[i] = Drive::Law {
                            k: k * boost,
                            c: c * boost,
                            theta_eq,
                            group: Some(h.group),
                        };
                    }
                }
                if fallen {
                    let q = DQuat::from_rotation_z(turn.to_radians());
                    aba.root_rot = (q * aba.root_rot).normalize();
                    aba.root_at.y = 0.12;
                }
                let base = aba.drives.clone();
                let mut tape = Vec::new();
                for step in 0..600 {
                    if fallen {
                        let t = step as f64 * dt;
                        for i in 1..aba.n() {
                            if let Drive::Law {
                                k,
                                c,
                                theta_eq,
                                group: Some(g),
                            } = base[i]
                            {
                                let kick = 0.7 * (std::f64::consts::TAU * 1.3 * t + i as f64).sin();
                                aba.drives[i] = Drive::Law {
                                    k,
                                    c,
                                    theta_eq: theta_eq + kick,
                                    group: Some(g),
                                };
                            }
                        }
                    }
                    if step >= 240 {
                        tape.push(aba.clone());
                    }
                    aba.step(dt);
                }
                let mut best = f64::MAX;
                let (mut sweeps, mut residuals, mut pen) = (0, Vec::new(), 0.0f64);
                for round in 0..4 {
                    let t = std::time::Instant::now();
                    for a in &tape {
                        let mut a = a.clone();
                        a.step(dt);
                        if round == 0 {
                            sweeps += a.sweeps;
                            residuals.push(a.residual);
                            pen = pen.max(a.max_penetration);
                        }
                    }
                    best = best.min(t.elapsed().as_secs_f64());
                }
                let t = std::time::Instant::now();
                for a in &tape {
                    std::hint::black_box(a.clone());
                }
                let copy = t.elapsed().as_secs_f64();
                residuals.sort_by(f64::total_cmp);
                let (n, frames) = (residuals.len(), tape.len() as f64 / 4.0);
                println!(
                    "{name} {label}: {:.3} ms/frame | sweeps {:.1} | residual median {:.5} p90 {:.5} worst {:.4} | penetration {:.2} mm",
                    (best - copy) * 1e3 / frames,
                    sweeps as f64 / n as f64,
                    residuals[n / 2],
                    residuals[n * 9 / 10],
                    residuals[n - 1],
                    pen * 1e3,
                );
            }
        }
    }

    /// The batched response is the one-row response to the bit, for every lane of a part-filled batch.
    #[test]
    fn batched_response_is_the_single_one() {
        let ground = vec![crate::physcat::plant::ground()];
        let mut aba = super::super::harness::stance(
            Tree::anatomy31(),
            Settings::default(),
            ground,
            Vec3::ZERO,
        );
        for _ in 0..10 {
            aba.step(1.0 / 240.0);
        }
        let n = aba.n();
        let order: Vec<usize> = (1..n).collect();
        let dim = 6 + order.len();
        let jobs: Vec<(usize, Force, f64)> = (1..n)
            .step_by(7)
            .map(|l| {
                let f = Force::at(
                    DVec3::new(0.3, -1.0, 0.2 * l as f64),
                    DVec3::new(0.0, 0.01, 0.02),
                );
                (l, f, 0.1 * l as f64)
            })
            .collect();
        assert_ne!(jobs.len() % 4, 0, "a part-filled batch");
        let mut work = Batch::default();
        aba.respond_batch(&jobs, &order, dim, &mut work);
        let batch = work.out;
        let (mut u, mut dv, mut dq) = (vec![0.0; n], vec![Motion::ZERO; n], vec![0.0; n]);
        for (k, &(link, force, torque)) in jobs.iter().enumerate() {
            aba.respond_along(link, force, torque, &order, &mut u, &mut dv, &mut dq);
            let root = [dv[0].w, dv[0].v].map(|v| v.to_array()).concat();
            let single: Vec<f64> = root
                .into_iter()
                .chain(order.iter().map(|&i| dq[i]))
                .collect();
            let got = &batch[k * dim..(k + 1) * dim];
            assert!(
                got.iter()
                    .zip(&single)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "job {k} on link {link}"
            );
            assert!(single.iter().all(|v| v.is_finite()));
        }
    }

    /// Inverse dynamics (Featherstone 2008 Table 5.1, floating base) on the ABA's accelerations gives back
    /// the joint forces it was given, and no force on the free root: on the 18-body cat, and on the
    /// 31-body cat with its scapulae slung (slides among its joints).
    #[test]
    fn aba_agrees_with_inverse_dynamics() {
        for tree in [Tree::cat(), Tree::anatomy31_slung()] {
            inverse_dynamics_agrees(tree);
        }
    }

    fn inverse_dynamics_agrees(tree: Tree) {
        let n = tree.links.len();
        let angles: Vec<f64> = (0..n).map(|i| 0.1 * ((i * 7) % 5) as f64 - 0.2).collect();
        let mut aba = Aba::new(
            tree,
            Settings::default(),
            DVec3::new(0.1, 0.3, -0.2),
            DQuat::from_rotation_y(0.4) * DQuat::from_rotation_x(0.2),
            &angles,
        );
        aba.root_vel = Motion {
            w: DVec3::new(0.3, -0.8, 1.1),
            v: DVec3::new(0.5, 0.2, -0.4),
        };
        for (i, qd) in aba.qd.iter_mut().enumerate().skip(1) {
            *qd = 0.3 * ((i * 3) % 7) as f64 - 0.9;
        }
        let tau: Vec<f64> = (0..n)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    0.05 * ((i * 5) % 9) as f64 - 0.2
                }
            })
            .collect();
        aba.kinematics();
        aba.velocities();
        let weight = |aba: &Aba, i: usize| {
            Force::at(
                aba.com(i),
                DVec3::NEG_Y * aba.tree.links[i].mass * aba.settings.gravity,
            )
        };
        for i in 0..n {
            let momentum = aba.inertia[i].mul(&aba.vel[i]);
            aba.pa[i] = aba.vel[i].cross_force(&momentum) - weight(&aba, i);
        }
        aba.articulate(&tau, &vec![0.0; n]);
        let root = aba.descend(true);
        let qdd = aba.qdd.clone();
        let mut acc = vec![Motion::ZERO; n];
        let mut f = vec![Force::ZERO; n];
        for i in 0..n {
            acc[i] = match aba.tree.links[i].parent {
                None => root,
                Some(p) => acc[p] + aba.s[i] * qdd[i] + aba.bias[i],
            };
            let momentum = aba.inertia[i].mul(&aba.vel[i]);
            f[i] =
                aba.inertia[i].mul(&acc[i]) + aba.vel[i].cross_force(&momentum) - weight(&aba, i);
        }
        for i in (1..n).rev() {
            // The joint's armature takes its share of the joint force on the joint's own coordinate.
            let back = f[i].dot(&aba.s[i]) + aba.tree.links[i].passive.armature * qdd[i];
            assert!(
                (back - tau[i]).abs() < 1e-9,
                "joint {i}: {back} vs {}",
                tau[i]
            );
            let p = aba.tree.links[i].parent.unwrap();
            let fi = f[i];
            f[p] += fi;
        }
        assert!(
            f[0].n.length() < 1e-9 && f[0].f.length() < 1e-9,
            "{:?}",
            f[0]
        );
    }

    /// A push changes the cat's momentum by the pushed bodies' masses times the velocity change.
    #[test]
    fn a_push_gives_its_momentum() {
        let tree = Tree::cat();
        let n = tree.links.len();
        let mass = tree.links[0].mass + tree.links[1].mass;
        let total: f64 = tree.links.iter().map(|l| l.mass).sum();
        let mut aba = Aba::new(
            tree,
            Settings::default(),
            DVec3::Y,
            DQuat::IDENTITY,
            &vec![0.0; n],
        );
        aba.push(&[0, 1], DVec3::X * 0.5);
        let p: DVec3 = aba
            .states()
            .iter()
            .zip(&aba.tree.links)
            .map(|((_, _, v, _), l)| *v * l.mass)
            .sum();
        assert!(
            (p.x - 0.5 * mass).abs() < 1e-9 && p.y.abs() < 1e-9,
            "{p} vs {}",
            0.5 * mass / total
        );
    }

    /// A single free body: the ABA's root alone falls at g and keeps spinning about a principal axis.
    #[test]
    fn a_free_body_falls_and_spins() {
        let tree = Tree::cat();
        let mut one = tree.clone();
        one.links.truncate(1);
        one.links[0].shapes.clear();
        let mut aba = Aba::new(
            one,
            Settings::default(),
            DVec3::ZERO,
            DQuat::IDENTITY,
            &[0.0],
        );
        aba.step(0.5);
        let (_, _, v, _) = aba.states()[0];
        assert!((v.y + 9.81 * 0.5).abs() < 1e-9, "{v}");
    }

    /// The broad phase finds the contacts testing every shape against every obstacle finds, in the same
    /// order: the cat tumbling down through 64 boxes, some turned, every substep of 1 s.
    #[test]
    fn the_broad_phase_misses_no_contact() {
        use crate::physcat::aba::world::touches;
        let mut obstacles = vec![Obstacle::cuboid(
            DVec3::new(0.0, -0.5, 0.0),
            DVec3::new(20.0, 1.0, 20.0),
            DQuat::IDENTITY,
        )];
        for k in 0..63 {
            let f = f64::from(k);
            let at = DVec3::new(
                (f * 0.37).sin() * 0.6,
                0.05 + (f * 0.11).fract() * 0.5,
                (f * 0.53).cos() * 0.6,
            );
            let size = DVec3::new(0.08 + (f * 0.07).fract() * 0.2, 0.05, 0.1);
            obstacles.push(Obstacle::cuboid(
                at,
                size,
                DQuat::from_rotation_y(f) * DQuat::from_rotation_x(0.3 * f.sin()),
            ));
        }
        let tree = Tree::cat();
        let n = tree.links.len();
        let mut aba = Aba::new(
            tree,
            Settings::default(),
            DVec3::new(0.0, 0.9, 0.0),
            DQuat::from_rotation_x(0.4),
            &vec![0.0; n],
        );
        aba.obstacles = obstacles;
        // The broad phase alone: every shape asks parry as it is, in link order.
        aba.mirror = None;
        aba.order = (0..n).collect();
        aba.root_vel = Motion {
            w: DVec3::new(1.0, 2.0, -0.5),
            v: DVec3::new(0.3, 0.0, 0.2),
        };
        let h = 1.0 / 240.0 / f64::from(aba.settings.substeps);
        let (mut found, mut pairs) = (0, 0);
        for _ in 0..240 * aba.settings.substeps {
            aba.states();
            let mut every = Vec::new();
            aba.every_contact(h, &mut every);
            let got: Vec<_> = every.iter().map(|c| (c.key, c.touch)).collect();
            let mut want = Vec::new();
            let (mut scratch, mut out) = (Vec::new(), Vec::new());
            for (i, l) in aba.tree.links.iter().enumerate() {
                for (si, shape) in l.shapes.iter().enumerate() {
                    let at = aba.at[i] + aba.rot[i] * shape.offset;
                    let reach = shape
                        .collider
                        .aabb(Vec3::ZERO, Quat::IDENTITY, 0.0)
                        .size()
                        .length()
                        / 2.0;
                    let travel =
                        aba.vel[i].at(at).length() + aba.vel[i].w.length() * f64::from(reach);
                    let margin = aba.settings.margin + travel * h;
                    for (oi, o) in aba.obstacles.iter().enumerate() {
                        touches(
                            &shape.collider,
                            at,
                            aba.rot[i],
                            o,
                            margin,
                            &mut scratch,
                            &mut out,
                        );
                        pairs += usize::from(!out.is_empty());
                        for (pi, t) in out.iter().enumerate().filter(|(_, t)| t.gap <= margin) {
                            want.push(((i, si, oi, pi), *t));
                        }
                    }
                }
            }
            assert_eq!(got, want);
            found += got.len();
            aba.step(h);
        }
        assert!(
            found > 1000 && pairs > 1000,
            "{found} contacts, {pairs} pairs"
        );
    }

    /// The cat tumbling free: no gravity, drive, limit or contact, its root turning and every hinge
    /// swinging.
    fn tumbling(tree: Tree, settings: Settings) -> Aba {
        let n = tree.links.len();
        let origin = tree.links[0].origin;
        let mut aba = Aba::new(tree, settings, origin, DQuat::IDENTITY, &vec![0.0; n]);
        aba.root_vel = Motion {
            w: DVec3::new(1.0, 2.0, -0.5),
            v: DVec3::new(0.1, 0.0, 0.2),
        };
        for (i, qd) in aba.qd.iter_mut().enumerate().skip(1) {
            *qd = if i % 2 == 0 { 1.5 } else { -1.0 };
        }
        aba
    }

    /// Free tumble at the standing substep count (240 Hz × `Settings::default().substeps`) keeps its
    /// energy within 1% over 10 s, and its angular momentum about the centre of mass (the invariant aerial
    /// righting turns on) and its linear momentum within 1e-9 of their size.
    #[test]
    fn free_tumbling_holds_its_energy_and_momentum() {
        // The 31-body cat tumbles within its limits: its three-hinge joints lock at 90° of yaw, and its
        // limit stops are inelastic, so only its momentum is held.
        for (tree, limits) in [(Tree::cat(), false), (Tree::anatomy31(), true)] {
            let settings = Settings {
                gravity: 0.0,
                limits,
                ..Settings::default()
            };
            let mut aba = tumbling(tree, settings);
            let (e0, _) = aba.energy();
            let (l0, p0) = aba.momenta();
            let mut worst = 0.0f64;
            for _ in 0..2400 {
                aba.step(1.0 / 240.0);
                worst = worst.max((aba.energy().0 / e0 - 1.0).abs());
            }
            let (l1, p1) = aba.momenta();
            if !limits {
                assert!(worst < 0.01, "energy off by {worst}");
            }
            assert!(
                l1.distance(l0) < 1e-9 * l0.length(),
                "angular momentum {l0} → {l1}"
            );
            assert!(
                p1.distance(p0) < 1e-9 * p0.length().max(1e-3),
                "momentum {p0} → {p1}"
            );
        }
    }

    /// A force from outside on one body, mid-tumble, changes the cat's momentum by exactly its impulse: the
    /// linear by F·h, the angular about the centre of mass by (r − c) × F·h, the base carrying it.
    #[test]
    fn an_applied_force_gives_exactly_its_impulse() {
        let mut aba = tumbling(
            Tree::anatomy31(),
            Settings {
                gravity: 0.0,
                ..Settings::default()
            },
        );
        let h = 1.0 / 240.0;
        for _ in 0..24 {
            aba.step(h);
        }
        let (l0, p0) = aba.momenta();
        let (_, c, _, _) = aba.momentum();
        let body = aba.n() - 1;
        let point = aba.com(body) + DVec3::new(0.01, 0.02, 0.0);
        let force = DVec3::new(0.3, -0.2, 0.5);
        aba.applied[body] = Force::at(point, force);
        aba.step(h);
        let (l1, p1) = aba.momenta();
        let want_p = p0 + force * h;
        assert!(
            p1.distance(want_p) < 1e-9 * want_p.length(),
            "{p1} vs {want_p}"
        );
        // The force is a fixed world wrench over the step's substeps; the centre of mass moves a little
        // under it, so its moment about the centre of mass is near (point − c) × F·h.
        let want_l = l0 + (point - c).cross(force) * h;
        assert!(
            l1.distance(want_l) < 0.05 * (want_l - l0).length() + 1e-9 * l0.length(),
            "{l1} vs {want_l}"
        );
        for _ in 0..240 {
            aba.step(h);
        }
        let (l2, _) = aba.momenta();
        assert!(l2.distance(l1) < 1e-9 * l1.length(), "{l1} → {l2}");
    }

    /// Falling under gravity the cat keeps its angular momentum about its centre of mass, and its linear
    /// momentum grows by its weight's impulse.
    #[test]
    fn falling_keeps_angular_momentum() {
        let mut aba = tumbling(
            Tree::cat(),
            Settings {
                limits: false,
                ..Settings::default()
            },
        );
        let mass: f64 = aba.tree.links.iter().map(|l| l.mass).sum();
        let (l0, p0) = aba.momenta();
        for _ in 0..240 {
            aba.step(1.0 / 240.0);
        }
        let (l1, p1) = aba.momenta();
        assert!(l1.distance(l0) < 1e-9 * l0.length(), "{l0} → {l1}");
        let want = p0 + DVec3::NEG_Y * mass * 9.81;
        assert!(p1.distance(want) < 1e-9 * want.length(), "{p1} vs {want}");
    }

    /// A stiff drive is stable at any step: k far above the substep's explicit limit settles to its
    /// set point instead of blowing up.
    #[test]
    fn a_stiff_drive_is_stable() {
        let mut aba = tumbling(
            Tree::cat(),
            Settings {
                gravity: 0.0,
                limits: false,
                ..Settings::default()
            },
        );
        for i in 1..aba.n() {
            aba.drives[i] = Drive::Law {
                k: 1e5,
                c: 0.0,
                theta_eq: 0.2,
                group: None,
            };
        }
        for _ in 0..240 {
            aba.step(1.0 / 240.0);
        }
        for (i, q) in aba.q.iter().enumerate().skip(1) {
            assert!((q - 0.2).abs() < 0.01, "hinge {i} at {q}");
        }
    }

    /// A light link (I ≈ 3e-5 kg·m² about its hinge, as a thorax or neck roll's) on a heavy root, driven far past its muscle
    /// cap toward a set point 0.5 rad away, at 240 Hz × 2: the capped drive stays bounded and settles there
    /// instead of banging between ± the cap.
    #[test]
    fn a_light_capped_hinge_stays_bounded() {
        use super::super::model::{Link, Passive};
        let link = |name: &str, parent, mass: f64, inertia: f64| Link {
            name: name.into(),
            parent,
            origin: DVec3::ZERO,
            mass,
            com: DVec3::new(0.0, 0.0, if parent.is_some() { 0.02 } else { 0.0 }),
            inertia: DMat3::IDENTITY * inertia,
            axis: DVec3::Z,
            lo: 0.0,
            hi: 0.0,
            shapes: Vec::new(),
            slide: false,
            passive: Passive::NONE,
            carry_cap: false,
        };
        let tree = Tree {
            links: vec![
                link("trunk", None, 4.0, 0.02),
                link("light", Some(0), 0.02, 2e-5),
            ],
        };
        let settings = Settings {
            gravity: 0.0,
            ..Settings::default()
        };
        let mut aba = Aba::new(tree, settings, DVec3::ZERO, DQuat::IDENTITY, &[0.0, 0.0]);
        aba.drives[1] = Drive::Law {
            k: 1e4,
            c: 1.0,
            theta_eq: -0.5,
            group: Some(Group::Shoulder),
        };
        let mut was_capped = false;
        for _ in 0..240 {
            aba.step(1.0 / 240.0);
            was_capped |= aba.capped[1];
            assert!(
                aba.q[1].is_finite() && aba.qd[1].abs() < 100.0,
                "θ {} θ̇ {}",
                aba.q[1],
                aba.qd[1]
            );
        }
        assert!(was_capped, "the drive never reached its cap");
        assert!(
            (aba.q[1] + 0.5).abs() < 0.01 && aba.qd[1].abs() < 0.1,
            "θ {} θ̇ {}",
            aba.q[1],
            aba.qd[1]
        );
    }

    /// A righting-like trace: the 31-body cat from the stance pose, falling 0.4 s at 240 Hz × 2 spun about
    /// its long axis at 6 rad/s, its hinges set turning at ± `spin`, every hinge driven as hard as `factor` ×
    /// the stance hold (`harness::stance`) toward a stop, or holding its stance angle if `hold`: a hinge with
    /// a muscle group capped by it, the others uncapped. Returns the over-cap substeps (each hinge's applied
    /// torque against its muscles' cap that way, at the substep's starting angle and the rate it ended the
    /// substep with, and, with `muscle::cap`, a drive pulling its hinge on past its muscles' shortening
    /// speed), the capped hinge-substeps and the fastest hinge rate.
    fn righting_replay(
        caps: Caps,
        factor: f64,
        hold: bool,
        spin: f64,
    ) -> (Vec<String>, usize, f64) {
        use super::super::harness::{HOLD_DAMPING_S, stance};
        let settings = Settings {
            substeps: 1,
            caps,
            ..Settings::default()
        };
        let mut aba = stance(Tree::anatomy31(), settings, Vec::new(), Vec3::ZERO);
        let n = aba.n();
        let groups: Vec<Option<Group>> = (0..n).map(|i| aba.tree.muscle_group(i)).collect();
        aba.root_vel = Motion {
            w: aba.root_rot * DVec3::X * 6.0,
            v: DVec3::ZERO,
        };
        for i in 1..n {
            let Drive::Law { k, .. } = aba.drives[i] else {
                continue;
            };
            let link = &aba.tree.links[i];
            let k = factor * k;
            let theta_eq = match (hold, i % 2) {
                (true, _) => aba.q[i],
                (false, 0) => link.hi,
                _ => link.lo,
            };
            aba.drives[i] = Drive::Law {
                k,
                c: k * HOLD_DAMPING_S,
                theta_eq,
                group: groups[i],
            };
            aba.qd[i] = if i % 2 == 0 { spin } else { -spin };
        }
        let (mut over, mut capped, mut fastest) = (Vec::new(), 0, 0.0f64);
        for step in 0..192 {
            let q = aba.q.clone();
            aba.step(1.0 / 480.0);
            fastest = aba.qd.iter().fold(fastest, |a, w| a.max(w.abs()));
            for i in 1..n {
                let Some(g) = groups[i] else { continue };
                let tau = aba.drive_torque[i];
                // The sweeps leave each row's rate within the solve's residual of the one its bound was
                // taken at: the cap is the largest within that of the end rate.
                let slack = aba.residual + 1e-9;
                let cap = [aba.qd[i] - slack, aba.qd[i] + slack]
                    .map(|w| {
                        let [down, up] = aba.caps.caps_moving(i, g, q[i], w, 1.0, aba.cap_rates());
                        if tau >= 0.0 { up } else { down }
                    })
                    .into_iter()
                    .fold(0.0, f64::max);
                capped += usize::from(aba.capped[i]);
                let (name, rate) = (&aba.tree.links[i].name, aba.qd[i]);
                // Within 1e-4 of it: the sweeps stop with each bound settled to about that.
                if tau.abs() > cap * (1.0 + 1e-4) + 1e-9 {
                    over.push(format!(
                        "{step} {name}: {tau:.6} N·m on {cap:.6} at {rate:.2} rad/s"
                    ));
                }
                let strength = crate::physcat::muscle::strength(g);
                let limit = if rate >= 0.0 {
                    strength.plus.omega_max()
                } else {
                    strength.minus.omega_max()
                };
                if caps == Caps::Muscle && tau * rate > 1e-9 && rate.abs() > f64::from(limit) {
                    over.push(format!(
                        "{step} {name}: {tau:.6} N·m driving it at {rate:.2} rad/s"
                    ));
                }
            }
        }
        (over, capped, fastest)
    }

    /// The righting-like replay, hinges pulled to a stop or holding, set turning at ± 8 or ± 20 rad/s, at
    /// 1, 3 and 10 × the stance hold, under either cap model: no muscle-driven hinge's applied torque passes
    /// its cap either way at the rate it ends with, none drives its hinge past its muscles' shortening
    /// speed, and the cat stays calm. Deciding the cap on the explicit law at the substep's start let the
    /// implicit torque at its end pass the cap (up to 13 ×), or pull against a cap of 0; taking the cap at
    /// the starting rate let a light hinge whipped backward pull on with the lengthening plateau and pass
    /// the shortening speed several times over.
    #[test]
    fn no_drive_passes_its_cap() {
        let (mut over, mut capped) = (Vec::new(), 0);
        for hold in [false, true] {
            for spin in [8.0, 20.0] {
                for factor in [1.0, 3.0, 10.0] {
                    for caps in [Caps::Muscle, Caps::Hill] {
                        let (o, c, fastest) = righting_replay(caps, factor, hold, spin);
                        assert!(
                            fastest < 100.0,
                            "{caps:?} ×{factor} hold {hold} spin {spin}: {fastest} rad/s"
                        );
                        over.extend(o);
                        capped += c;
                    }
                }
            }
        }
        assert!(capped > 0, "no drive reached its cap");
        assert!(
            over.is_empty(),
            "{} over the cap: {:?}",
            over.len(),
            &over[..over.len().min(8)]
        );
    }

    /// A muscle on a slide and a tendon over two hinges, on a heavy root with no gravity, each set
    /// stretching: each stops its joints where a spring of its stiffness would (stretch v·√(μ/k) for the
    /// effective mass μ), pulls them back, pulls only (no tension once slack), and the whole keeps its
    /// energy, kinetic and elastic, within what the implicit step damps.
    #[test]
    fn springs_pull_only_and_hold_their_energy() {
        use super::super::model::{Link, Passive};
        let link = |name: &str, parent, origin: DVec3, axis: DVec3, slide: bool, mass: f64| Link {
            name: name.into(),
            parent,
            origin,
            mass,
            com: origin + if slide { DVec3::ZERO } else { DVec3::Y * 0.1 },
            inertia: DMat3::IDENTITY * if parent.is_some() { 1e-4 } else { 10.0 },
            axis,
            lo: 0.0,
            hi: 0.0,
            shapes: Vec::new(),
            slide,
            passive: Passive::NONE,
            carry_cap: false,
        };
        let tree = Tree {
            links: vec![
                link("trunk", None, DVec3::ZERO, DVec3::Z, false, 1000.0),
                link("slider", Some(0), DVec3::X * 0.1, DVec3::X, true, 1.0),
                link("upper", Some(0), DVec3::Z * 0.1, DVec3::Z, false, 0.1),
                link("lower", Some(2), DVec3::Z * 0.2, DVec3::Z, false, 0.1),
            ],
        };
        let settings = Settings {
            gravity: 0.0,
            ..Settings::default()
        };
        let mut aba = Aba::new(tree, settings, DVec3::ZERO, DQuat::IDENTITY, &[0.0; 4]);
        let (k_muscle, k_tendon, arms) = (100.0, 2000.0, [0.01, 0.02]);
        aba.springs = vec![
            Spring {
                ends: Ends::Bodies {
                    a: 0,
                    at_a: DVec3::ZERO,
                    b: 1,
                    at_b: DVec3::X * 0.1,
                },
                k: k_muscle,
                c: 0.0,
                rest: 0.1,
            },
            Spring {
                ends: Ends::Joints(vec![(2, arms[0]), (3, arms[1])]),
                k: k_tendon,
                c: 0.0,
                rest: 0.0,
            },
        ];
        aba.qd = vec![0.0, 0.1, 1.0, 1.0];
        let stretch = |aba: &Aba| [aba.q[1], arms[0] * aba.q[2] + arms[1] * aba.q[3]];
        let energy = |aba: &mut Aba| {
            let x = stretch(aba);
            aba.energy().0
                + 0.5 * k_muscle * x[0].max(0.0).powi(2)
                + 0.5 * k_tendon * x[1].max(0.0).powi(2)
        };
        let start = energy(&mut aba);
        let (mut peak, mut slack_tension) = ([0.0f64; 2], 0.0f64);
        for _ in 0..240 {
            aba.step(1.0 / 240.0);
            let x = stretch(&aba);
            for s in 0..2 {
                peak[s] = peak[s].max(x[s]);
                assert!(aba.spring_tension[s] >= 0.0, "spring {s} pushes");
                if x[s] < -1e-4 {
                    slack_tension = slack_tension.max(aba.spring_tension[s]);
                }
            }
            let e = energy(&mut aba);
            assert!(
                e <= start * 1.001 && e >= start * 0.9,
                "energy {e} from {start}"
            );
        }
        // The slide's effective mass is the slider's against the root's; the muscle stops it at
        // v·√(μ/k).
        let mu = 1000.0 / 1001.0;
        let expected = 0.1 * (mu / k_muscle).sqrt();
        assert!(
            (peak[0] - expected).abs() < 0.03 * expected,
            "muscle stretch {} vs {expected}",
            peak[0]
        );
        assert!(
            peak[1] > 0.0 && stretch(&aba)[1] < peak[1],
            "the tendon never pulled back"
        );
        assert!(aba.qd[1] < 0.0, "the muscle never pulled back");
        assert!(slack_tension == 0.0, "{slack_tension} N while slack");
    }

    /// A tendon as a muscle row over two hinges, from an actuator, with the row's force law that of a spring
    /// (force k·x at the start, slope h·k, predicted speed 0).
    #[derive(Clone)]
    struct Tendon {
        arms: [f64; 2],
        k: f64,
        /// With no slope: the force k·x acts explicitly.
        explicit: bool,
        /// Each substep's row, impulse and end speed.
        log: Arc<std::sync::Mutex<Vec<(MuscleRow, f64, f64)>>>,
        last: Option<MuscleRow>,
    }

    impl Actuators for Tendon {
        fn rows(&mut self, q: &[f64], _qd_pred: &[f64], h: f64, out: &mut Vec<MuscleRow>) {
            let x = self.arms[0] * q[2] + self.arms[1] * q[3];
            let row = MuscleRow {
                joints: vec![(2, self.arms[0]), (3, self.arms[1])],
                force: (self.k * x).max(0.0),
                slope: if self.explicit || x < 0.0 {
                    0.0
                } else {
                    h * self.k
                },
                v_hat: 0.0,
            };
            self.last = Some(row.clone());
            out.push(row);
        }
        fn after(&mut self, _q: &[f64], _qd: &[f64], impulses: &[f64], v_end: &[f64], _h: f64) {
            let row = self.last.take().expect("rows before after");
            self.log.lock().unwrap().push((row, impulses[0], v_end[0]));
        }
        fn clone_box(&self) -> Box<dyn Actuators> {
            Box::new(self.clone())
        }
    }

    /// A muscle row from an actuator is the springs' own row: a tendon given as one follows the spring
    /// tendon's motion to round-off, each impulse is its force law at its own end speed,
    /// h·max(0, F̂ + slope·(v⁺ − v̂)), and with no slope it is h·F̂ exactly.
    #[test]
    fn a_muscle_row_is_its_force_law_at_its_end_speed() {
        use super::super::model::{Link, Passive};
        let link = |parent, origin: DVec3, mass: f64| Link {
            name: "link".into(),
            parent,
            origin,
            mass,
            com: origin + DVec3::Y * 0.1,
            inertia: DMat3::IDENTITY * if parent.is_some() { 1e-4 } else { 10.0 },
            axis: DVec3::Z,
            lo: 0.0,
            hi: 0.0,
            shapes: Vec::new(),
            slide: false,
            passive: Passive::NONE,
            carry_cap: false,
        };
        let tree = Tree {
            links: vec![
                link(None, DVec3::ZERO, 1000.0),
                link(Some(0), DVec3::Y * 0.1, 0.1),
                link(Some(0), DVec3::Z * 0.1, 0.1),
                link(Some(2), DVec3::Z * 0.2, 0.1),
            ],
        };
        let settings = Settings {
            gravity: 0.0,
            ..Settings::default()
        };
        let (k, arms) = (2000.0, [0.01, 0.02]);
        let start = || {
            let mut aba = Aba::new(
                tree.clone(),
                settings,
                DVec3::ZERO,
                DQuat::IDENTITY,
                &[0.0; 4],
            );
            aba.qd = vec![0.0, 0.0, 1.0, 1.0];
            aba
        };
        let mut spring = start();
        spring.springs = vec![Spring {
            ends: Ends::Joints(vec![(2, arms[0]), (3, arms[1])]),
            k,
            c: 0.0,
            rest: 0.0,
        }];
        let run = |explicit: bool| {
            let log = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut aba = start();
            aba.actuators = Some(Box::new(Tendon {
                arms,
                k,
                explicit,
                log: log.clone(),
                last: None,
            }));
            (aba, log)
        };
        let (mut muscle, log) = run(false);
        let (mut explicit, explicit_log) = run(true);
        let h = 1.0 / 240.0 / f64::from(settings.substeps);
        for _ in 0..240 {
            spring.step(1.0 / 240.0);
            muscle.step(1.0 / 240.0);
            explicit.step(1.0 / 240.0);
            for i in 2..4 {
                assert!(
                    (spring.q[i] - muscle.q[i]).abs() < 1e-12,
                    "hinge {i}: {} as a spring, {} as a muscle row",
                    spring.q[i],
                    muscle.q[i]
                );
            }
        }
        let log = log.lock().unwrap();
        assert!(
            log.iter().any(|(_, l, _)| *l > 0.0),
            "the tendon never pulled"
        );
        for (row, l, v) in log.iter() {
            let law = h * (row.force + row.slope * (v - row.v_hat)).max(0.0);
            assert!(
                (l - law).abs() <= 1e-9 * law.max(1e-6),
                "impulse {l} against its law {law}"
            );
        }
        for (row, l, _) in explicit_log.lock().unwrap().iter() {
            assert_eq!(*l, h * row.force, "an explicit pull");
        }
    }

    /// A row whose force law is curved, a·exp(v/c) on its lengthening speed v, linearised at the predicted
    /// speed and, with `relinearise`, again at each speed reached.
    #[derive(Clone)]
    struct Curved {
        arms: [f64; 2],
        a: f64,
        c: f64,
        relinearise: bool,
        /// Each substep's force law at its end speed, the force applied and the re-runs.
        log: Arc<std::sync::Mutex<Vec<(f64, f64)>>>,
    }

    impl Curved {
        fn row(&self, v: f64) -> MuscleRow {
            let force = self.a * (v / self.c).exp();
            MuscleRow {
                joints: vec![(2, self.arms[0]), (3, self.arms[1])],
                force,
                slope: force / self.c,
                v_hat: v,
            }
        }
    }

    impl Actuators for Curved {
        fn rows(&mut self, _q: &[f64], qd_pred: &[f64], _h: f64, out: &mut Vec<MuscleRow>) {
            out.push(self.row(self.arms[0] * qd_pred[2] + self.arms[1] * qd_pred[3]));
        }
        fn relinearise(&mut self, v_end: &[f64], rows: &mut [MuscleRow], _h: f64) -> bool {
            let want = self.a * (v_end[0] / self.c).exp();
            let had = rows[0].force + rows[0].slope * (v_end[0] - rows[0].v_hat);
            if !self.relinearise || (had - want).abs() <= 1e-9 * want {
                return false;
            }
            rows[0] = self.row(v_end[0]);
            true
        }
        fn after(&mut self, _q: &[f64], _qd: &[f64], impulses: &[f64], v_end: &[f64], h: f64) {
            let want = self.a * (v_end[0] / self.c).exp();
            self.log.lock().unwrap().push((want, impulses[0] / h));
        }
        fn clone_box(&self) -> Box<dyn Actuators> {
            Box::new(self.clone())
        }
    }

    /// Re-linearising a muscle row at the speed it reaches makes its force its law's there: a curved law
    /// linearised once misses by percents, re-linearised (Newton, at most `RELINEARISE_MAX` re-runs) it
    /// meets it to 1e-6.
    #[test]
    fn a_relinearised_muscle_row_meets_its_curved_law() {
        let mut worst = [0.0f64; 2];
        for (i, relinearise) in [false, true].into_iter().enumerate() {
            let mut aba = tumbling(
                Tree::cat(),
                Settings {
                    gravity: 0.0,
                    limits: false,
                    ..Settings::default()
                },
            );
            let log = Arc::new(std::sync::Mutex::new(Vec::new()));
            aba.actuators = Some(Box::new(Curved {
                arms: [0.01, 0.02],
                a: 2.0,
                c: 0.005,
                relinearise,
                log: log.clone(),
            }));
            for _ in 0..60 {
                aba.step(1.0 / 240.0);
                assert!(aba.relinearised <= RELINEARISE_MAX);
            }
            for (want, got) in log.lock().unwrap().iter() {
                worst[i] = worst[i].max((got - want).abs() / want);
            }
        }
        assert!(
            worst[0] > 1e-2,
            "the linear row already met the law: {}",
            worst[0]
        );
        assert!(worst[1] < 1e-6, "re-linearised, off by {}", worst[1]);
    }
}

#[cfg(test)]
mod mirror {
    use super::*;
    use crate::physcat::aba::harness;

    /// Reflection across the sagittal plane (x → −x) of a point and of a turn's axial vector.
    fn m(v: DVec3) -> DVec3 {
        DVec3::new(-v.x, v.y, v.z)
    }
    fn mw(v: DVec3) -> DVec3 {
        DVec3::new(v.x, -v.y, -v.z)
    }

    /// Each link's mirror partner, and the sign its angle takes across.
    fn partners(tree: &Tree) -> Vec<(usize, f64)> {
        let mirror = Mirror::of(tree).expect("a symmetric tree");
        mirror.link.into_iter().zip(mirror.sign).collect()
    }

    fn mirrored(src: &Aba) -> Aba {
        let p = partners(&src.tree);
        let mut dst = src.clone();
        dst.root_at = m(src.root_at);
        dst.root_rot = DQuat::from_xyzw(
            src.root_rot.x,
            -src.root_rot.y,
            -src.root_rot.z,
            src.root_rot.w,
        );
        dst.root_vel = Motion {
            w: mw(src.root_vel.w),
            v: m(src.root_vel.v),
        };
        for (i, &(j, s)) in p.iter().enumerate() {
            dst.q[j] = s * src.q[i];
            dst.qd[j] = s * src.qd[i];
            dst.drives[j] = match src.drives[i] {
                Drive::Free => Drive::Free,
                Drive::Law {
                    k,
                    c,
                    theta_eq,
                    group,
                } => Drive::Law {
                    k,
                    c,
                    theta_eq: s * theta_eq,
                    group,
                },
            };
        }
        for o in &mut dst.obstacles {
            o.at = m(o.at);
            o.rot = DQuat::from_xyzw(o.rot.x, -o.rot.y, -o.rot.z, o.rot.w);
            o.vel = m(o.vel);
        }
        dst
    }

    /// A cold copy: no warm starts or held momentum.
    fn cold(src: &Aba) -> Aba {
        let mut a = Aba::new(
            src.tree.clone(),
            src.settings,
            src.root_at,
            src.root_rot,
            &src.q,
        );
        a.qd.clone_from(&src.qd);
        a.root_vel = src.root_vel;
        a.drives.clone_from(&src.drives);
        a.obstacles = src.obstacles.clone();
        a.springs = src.springs.clone();
        a.caps = src.caps.clone();
        a
    }

    /// The largest gap between `a`'s links and `b`'s partners reflected, m and m/s.
    fn gap(a: &mut Aba, b: &mut Aba) -> (f64, f64) {
        let p = partners(&a.tree);
        let (sa, sb) = (a.states(), b.states());
        let (mut x, mut v) = (0.0f64, 0.0f64);
        for (i, &(j, _)) in p.iter().enumerate() {
            x = x.max(m(sa[i].0).distance(sb[j].0));
            v = v
                .max(m(sa[i].2).distance(sb[j].2))
                .max(mw(sa[i].3).distance(sb[j].3));
        }
        (x, v)
    }

    /// A fallen 31-body cat, settled on its side, every drive then free.
    fn fallen(settings: Settings, turn_deg: f64) -> Aba {
        let ground = vec![crate::physcat::plant::ground()];
        let mut aba = harness::stance(Tree::anatomy31(), settings, ground, Vec3::ZERO);
        let q = DQuat::from_rotation_z(turn_deg.to_radians());
        aba.root_rot = (q * aba.root_rot).normalize();
        aba.root_at.y = 0.12;
        for i in 1..aba.n() {
            if !aba.tree.is_sling(i) {
                aba.drives[i] = Drive::Law {
                    k: 0.4,
                    c: 0.12,
                    theta_eq: aba.q[i],
                    group: None,
                };
            }
        }
        for _ in 0..60 {
            aba.step(1.0 / 240.0);
        }
        aba.drives.fill(Drive::Free);
        aba
    }

    /// A fallen cat and its mirror image, both from a cold start with every drive free, stay each other's
    /// reflection: to the bit's neighbourhood (1e-14 m) after a step, and within 1e-10 m over 0.1 s. Past
    /// that the gap grows as round-off does on one cat alone: the same cat with one hinge's rate nudged by an
    /// ulp drifts as far (1e-6 to 1e-2 m by 0.5 s on its side or back), since its contacts and the solve's
    /// stop test are on–off decisions that turn round-off into a step's worth of difference.
    #[test]
    fn a_pose_and_its_mirror_step_as_reflections() {
        let dt = 1.0 / 240.0;
        assert!(Mirror::of(&Tree::anatomy31()).is_some());
        assert!(Mirror::of(&Tree::cat()).is_some());
        for pad in [None, Some(Pad::cat())] {
            for turn in [90.0, 168.0, -30.0] {
                let base = fallen(
                    Settings {
                        pad,
                        ..Settings::default()
                    },
                    turn,
                );
                let mut a = cold(&mirrored(&mirrored(&base)));
                let mut b = cold(&mirrored(&base));
                for step in 1..=24 {
                    a.step(dt);
                    b.step(dt);
                    let (x, v) = gap(&mut a, &mut b);
                    let bound = if step == 1 { 1e-14 } else { 1e-10 };
                    assert!(
                        x < bound && v < 1e3 * bound,
                        "pad {pad:?}, turned {turn}°, step {step}: {x:e} m, {v:e} m/s"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod reduce {
    use super::*;

    fn contact(body: usize, shape: usize, point: DVec3, gap: f64, paw: Option<usize>) -> Contact {
        Contact {
            body,
            touch: Touch {
                point,
                normal: DVec3::Y,
                gap,
            },
            obstacle_vel: DVec3::ZERO,
            friction: 0.8,
            restitution: 0.0,
            key: (body, shape, 0, 0),
            paw,
            weight: 1.0,
        }
    }

    /// A body lying on its points, as the fallen tapes bring them: some repeated a few 1e-8 m apart, more
    /// than four, a pad's points among them; and a second body's.
    fn pile() -> Vec<Contact> {
        let mut out = Vec::new();
        let spots = [
            (0.02, -1e-4),
            (-0.03, -3e-4),
            (0.05, -2e-4),
            (-0.01, -2e-4),
            (0.04, -0.5e-4),
            (0.0, -2.5e-4),
        ];
        for (k, &(x, gap)) in spots.iter().enumerate() {
            let p = DVec3::new(x, 0.0, 0.01 * k as f64 - 0.02);
            out.push(contact(3, k, p, gap, None));
            if k % 2 == 0 {
                out.push(contact(
                    3,
                    10 + k,
                    p + DVec3::new(2e-8, 0.0, -1e-8),
                    gap,
                    None,
                ));
            }
        }
        for k in 0..2 {
            let p = DVec3::new(0.01 * k as f64, 0.0, 0.03);
            out.push(contact(3, 20, p, -1e-4, Some(0)));
            out.push(contact(
                3,
                21,
                p + DVec3::new(0.0, 0.0, 3e-8),
                -1e-4,
                Some(0),
            ));
        }
        out.push(contact(7, 0, DVec3::new(0.1, 0.0, 0.1), -1e-4, None));
        for (k, c) in out.iter_mut().enumerate() {
            c.key.3 = k;
        }
        out
    }

    /// The kept points, each with its weight, by key.
    fn kept(contacts: Vec<Contact>) -> Vec<(ContactKey, DVec3, f64)> {
        let mut out: Vec<_> = reduce_contacts(contacts)
            .iter()
            .map(|c| (c.key, c.touch.point, c.weight))
            .collect();
        out.sort_by_key(|c| c.0);
        out
    }

    /// Repeats merge, a body keeps four points of a kind, every point counts for one kept, and neither
    /// parry's order nor the pose's handedness changes which.
    #[test]
    fn a_bodys_points_merge_and_cut_to_four_in_any_order_or_handedness() {
        let base = kept(pile());
        let rigid: Vec<_> = base.iter().filter(|c| c.0.0 == 3 && c.0.1 < 20).collect();
        let pad: Vec<_> = base.iter().filter(|c| c.0.1 >= 20).collect();
        assert_eq!(rigid.len(), KEEP_POINTS, "{base:?}");
        assert_eq!(rigid.iter().map(|c| c.2).sum::<f64>(), 9.0);
        assert_eq!(pad.len(), 2, "{base:?}");
        assert!(pad.iter().all(|c| c.2 == 2.0));
        assert_eq!(base.iter().filter(|c| c.0.0 == 7).count(), 1);
        // The deepest point is kept.
        assert!(rigid.iter().any(|c| c.0.1 == 1));

        let mut reversed = pile();
        reversed.reverse();
        let mut turned = pile();
        turned.rotate_left(5);
        for order in [reversed, turned] {
            assert_eq!(kept(order), base);
        }

        let mirrored: Vec<_> = pile()
            .into_iter()
            .map(|mut c| {
                c.touch.point.x = -c.touch.point.x;
                c
            })
            .collect();
        let back: Vec<_> = kept(mirrored)
            .into_iter()
            .map(|(k, p, w)| (k, DVec3::new(-p.x, p.y, p.z), w))
            .collect();
        assert_eq!(back, base);
    }
}
