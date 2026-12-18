//! The 31-body cat's axial controller: the spine, neck, head and tail hinges of `Tree::anatomy31` while
//! the stance controller owns the limbs. Every hinge gets one torque law, `Drive::Law`, capped by its
//! muscle group through the solver's cap model (`Aba::caps`, the Hill caps on `Live::on31`), so there is
//! no force path of its own. Each step builds the torque each hinge wants now, τ, and the law's implicit
//! stiffness k and damping c, then sets θ_eq so the law gives τ at the present state.
//!
//! - **Trunk** (lumbar and thoracic pitch, yaw and roll): the table's passive stiffness (`anatomy31`), whose
//!   torque at the end of each lumbar range (≈ 1.7–1.9 N·m) sits inside the 1–2 N·m that cat L7–S1 specimens
//!   bear before damage (Ianuzzi, Pickar & Khalsa 2009, Spine J 9:77, via their kinematics follow-up), plus
//!   postural tone `TRUNK_TONE` [E] about the stance configuration (the rest pose: Macpherson & Ye 1998's
//!   curvature), and on the pitch hinges carrying the front half the stance controller's own lumbar moment
//!   (its `FRONT` command's k·θ_eq: what bears on the front half), so the trunk holds its stance curve
//!   without a stiffer spine.
//! - **Head**: the vestibulocollic reflex (VCR) senses the head's turn in space (`REFLEX_LATENCY_S` [E]
//!   late) and asks the neck for the turn that undoes it; the cervicocollic reflex (CCR) holds the neck at
//!   its rest angles. Goldberg & Peterson 1986 (J Neurophysiol 56:857) found the two reflexes alike in
//!   dynamics and gain, and reflex torque, not the head's inertia, carrying head stabilisation below about
//!   4 Hz, where the platform translations' trunk turns lie. The neck's target is the VCR's share
//!   1 / (1 + `CCR_SHARE`) of the undoing turn, so the head keeps about `CCR_SHARE` / (1 + `CCR_SHARE`) of
//!   a slow trunk turn; the neck's muscles servo to it (`NECK_HZ`, `NECK_ZETA` [E]). The otoliths sense
//!   gravito-inertial acceleration, so the neck's tone carries the head and neck against gravity less the
//!   neck base's acceleration, as sensed. The gate's head/trunk ratio of at most 0.5 is its own [E]
//!   threshold: no cited ratio was found.
//! - **Tail**: each segment's passive spring (the table's stiffness, damping ratio 0.5), tone that carries
//!   its weight, and a slow counter-roll. Walker, Vierck & Ritz 1998 (Behav Brain Res 91:41) saw cats on a
//!   suddenly displaced beam move the tail opposite to the beam, which brought the hips back over it: the
//!   tail swings toward the side the hips sway to over their support, and its reaction pushes them back.
//!   The tail's yaw follows the hips' low-passed sway over the hocks that way (`TAIL_GAIN`, `TAIL_LAG_S`,
//!   `TAIL_HZ`, all [E]).

#[cfg(test)]
mod scenes;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use bevy::math::{DQuat, DVec3};

use super::PHYSICS_HZ;
use super::aba::solver::{Aba, Drive};
use super::anatomy31::Table;
use super::muscle::{Command, Group};

/// Delay of the head reflexes, sensing to torque, s [E]: the VCR's and CCR's short arcs plus the neck
/// muscles' electromechanical delay; no cat value in ms was found (Goldberg & Peterson 1986 give phase).
pub const REFLEX_LATENCY_S: f64 = 0.020;
/// The neck hinges' servo to their target, as a natural frequency of what each carries, Hz [E]: muscle and
/// segmental stiffness, on the angle now (only the target is late).
pub const NECK_HZ: f64 = 12.0;
/// Its damping ratio [E].
pub const NECK_ZETA: f64 = 1.0;
/// The CCR's weight against the VCR's [E] (Goldberg & Peterson 1986: alike in gain; taken lower, so the
/// head is held in space rather than on the trunk).
pub const CCR_SHARE: f64 = 0.25;
/// Postural tone of each trunk hinge, N·m/rad [E], on top of the table's passive stiffness.
pub const TRUNK_TONE: f64 = 8.0;
/// The tone's damping time, c = k × this, s [E].
pub const TRUNK_DAMPING_S: f64 = 0.04;
/// The tail's summed yaw per radian of the hips' sway over the hocks (sideways offset over height), toward
/// the side they sway to [E] (Walker et al. 1998 give the direction, no gain).
pub const TAIL_GAIN: f64 = 20.0;
/// Low-pass time constant of the hips' sway the tail answers, s [E]: the counter-roll is slow.
pub const TAIL_LAG_S: f64 = 0.15;
/// The tail's active yaw loop's natural frequency, Hz [E], and its damping ratio [E].
pub const TAIL_HZ: f64 = 2.0;
pub const TAIL_ZETA: f64 = 0.7;
/// The most summed yaw the counter-roll asks of the tail, rad [E]: past the swings a platform translation
/// draws (about 18°), so that the hips falling off their support (a tip, not a sway) doesn't fling the tail
/// to its stops.
pub const TAIL_MAX_RAD: f64 = 0.5;

const G: f64 = 9.81;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Region {
    Trunk,
    Head,
    Tail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis {
    Pitch,
    Yaw,
    Roll,
}

/// One axial hinge as the controller drives it.
#[derive(Debug, Clone)]
struct Hinge {
    link: usize,
    region: Region,
    axis: Axis,
    group: Group,
    /// Passive stiffness, N·m/rad, and damping, N·m·s/rad.
    k_passive: f64,
    c_passive: f64,
    /// Moment of inertia of everything the hinge carries, about its axis at rest, kg·m².
    inertia: f64,
    /// The bodies it carries (links with mass), itself included.
    carried: Vec<usize>,
    /// Its share of its region's motion about its axis (by range).
    share: f64,
    /// A trunk pitch hinge that carries the front half.
    front: bool,
}

/// One logged step, for the scene measurements.
#[derive(Debug, Clone)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "only the axial scenes' gates read the log")
)]
pub struct Sample {
    pub head: DQuat,
    pub thorax: DQuat,
    pub pelvis_at: DVec3,
    /// Each trunk pitch hinge's angle from rest, lumbar_1 to thorax_2, rad.
    pub trunk_pitch: [f64; 5],
    /// The tail's summed yaw, rad.
    pub tail_yaw: f64,
    /// Every link's world origin and rotation.
    pub pose: Vec<(DVec3, DQuat)>,
    /// Every hinge's angle, rad.
    pub q: Vec<f64>,
}

/// A shared log of every step the cat's axial hinges were driven, and the wall time spent choosing them.
#[derive(Clone, Default)]
pub struct Log(pub Rc<RefCell<(Vec<Sample>, f64)>>);

/// The axial controller of one `Tree::anatomy31` cat.
pub struct Axial {
    hinges: Vec<Hinge>,
    head: usize,
    thorax: usize,
    pelvis: usize,
    /// The head's orientation in the trunk's heading frame at the start.
    head_ref: DQuat,
    /// The hind legs' hocks: the support under the hips.
    hocks: [usize; 2],
    /// The pelvis's place over its hocks at the start, heading frame, m.
    sway_ref: DVec3,
    /// The neck's base joint (its first hinge), and its last two places.
    neck_base: usize,
    base_was: Option<(DVec3, DVec3)>,
    /// The head's turn on the trunk at rest (thorax to head).
    neck_rest: DQuat,
    /// The neck's turn (thorax frame, a rotation vector) that would put the head back on its reference in
    /// space, and the neck base's acceleration (world), oldest first.
    delayed: VecDeque<(DVec3, DVec3)>,
    /// The hips' sideways sway over the hocks, as an angle (+ toward +X, the cat's right), low-passed, rad.
    sway_lp: f64,
    log: Option<Log>,
}

/// `q`'s rotation vector the short way round (at most π): `q` and `-q` are the same turn, and the solver's
/// states may hand either.
pub(crate) fn rotation_vector(q: DQuat) -> DVec3 {
    if q.w < 0.0 { -q } else { q }.to_scaled_axis()
}

/// Rotation about +Y that takes −Z to the trunk's forward direction, flattened.
fn heading(rot: DQuat) -> DQuat {
    let f = rot * DVec3::NEG_Z;
    DQuat::from_rotation_y((-f.x).atan2(-f.z))
}

impl Axial {
    /// The controller of `aba`'s cat (a `Tree::anatomy31`), its references taken from the pose now (the
    /// axial hinges at rest).
    pub fn new(aba: &mut Aba, log: Option<Log>) -> Self {
        let table = Table::get();
        let tree = &aba.tree;
        let n = tree.links.len();
        let find = |name: &str| tree.index(name).unwrap_or_else(|| panic!("no link {name}"));
        let mut hinges = Vec::new();
        for s in table
            .segments
            .iter()
            .filter(|s| !s.region.ends_with("limb"))
        {
            let region = match s.region.as_str() {
                "lumbar" | "thorax" => Region::Trunk,
                "neck" | "head" => Region::Head,
                "tail" => Region::Tail,
                r => panic!("no axial region {r}"),
            };
            for d in &s.dofs {
                let (axis, name) = match d.name.as_str() {
                    "pitch" => (Axis::Pitch, format!("{}.pitch", s.id)),
                    "yaw" => (Axis::Yaw, format!("{}.yaw", s.id)),
                    "roll" => (Axis::Roll, s.id.clone()),
                    other => panic!("no axial dof {other}"),
                };
                let link = find(&name);
                // Everything below the hinge in the tree.
                let mut below = vec![false; n];
                below[link] = true;
                for i in link + 1..n {
                    below[i] = tree.links[i].parent.is_some_and(|p| below[p]);
                }
                let carried: Vec<usize> = (0..n)
                    .filter(|&i| below[i] && tree.links[i].mass > 0.0)
                    .collect();
                let l = &tree.links[link];
                let a = l.axis;
                let inertia: f64 = carried
                    .iter()
                    .map(|&i| {
                        let b = &tree.links[i];
                        let r = (b.com - l.origin).cross(a);
                        a.dot(b.inertia * a) + b.mass * r.length_squared()
                    })
                    .sum();
                let k_passive = d.stiffness_nm_per_rad.unwrap_or(0.0);
                let zeta = s.damping_ratio.unwrap_or(0.5);
                hinges.push(Hinge {
                    link,
                    region,
                    axis,
                    group: if axis == Axis::Pitch {
                        Group::Lumbar
                    } else {
                        Group::AxialRollYaw
                    },
                    k_passive,
                    c_passive: 2.0 * zeta * (k_passive * inertia).sqrt(),
                    inertia,
                    carried,
                    share: (d.hi_deg - d.lo_deg).to_radians(),
                    front: region == Region::Trunk && axis == Axis::Pitch && s.id != "thorax_2",
                });
            }
        }
        // Each hinge's share of its region's range about its axis.
        let totals: Vec<f64> = hinges
            .iter()
            .map(|h| {
                hinges
                    .iter()
                    .filter(|o| o.region == h.region && o.axis == h.axis)
                    .map(|o| o.share)
                    .sum()
            })
            .collect();
        for (h, total) in hinges.iter_mut().zip(totals) {
            h.share /= total;
        }
        let (head, thorax, pelvis) = (find("head"), find("thorax_2"), find("pelvis"));
        let neck_base = find("neck_1.pitch");
        let hocks = [find("tarsus_l"), find("tarsus_r")];
        let st = aba.states();
        let frame = heading(st[thorax].1);
        Self {
            hinges,
            head,
            thorax,
            pelvis,
            head_ref: frame.inverse() * st[head].1,
            hocks,
            sway_ref: frame.inverse() * (st[pelvis].0 - (st[hocks[0]].0 + st[hocks[1]].0) / 2.0),
            neck_base,
            base_was: None,
            neck_rest: st[thorax].1.inverse() * st[head].1,
            delayed: VecDeque::new(),
            sway_lp: 0.0,
            log,
        }
    }

    /// Forget the reflexes' history: another controller drove the hinges meanwhile (get-up).
    pub fn pause(&mut self) {
        self.delayed.clear();
        self.base_was = None;
        self.sway_lp = 0.0;
    }

    /// Every axial hinge's law for the next step. `lumbar` is the stance controller's lumbar command
    /// (`FRONT`), whose k·θ_eq is the moment it wants across the spine.
    pub fn drive(&mut self, aba: &mut Aba, lumbar: Option<Command>) {
        let start = std::time::Instant::now();
        let st = aba.states();
        let frame = heading(st[self.thorax].1);
        // The neck turn that puts the head on its reference in space, as the vestibular organs sense the
        // head's turn: the thorax to head turn wanted, from its turn at rest, in the thorax's frame.
        let head_rot = st[self.head].1;
        let want = frame * self.head_ref;
        let thorax_rot = st[self.thorax].1;
        let fix = rotation_vector((thorax_rot.inverse() * want) * self.neck_rest.inverse());
        // The neck base's acceleration, from its last three places.
        let base = st[self.neck_base].0;
        let accel = match self.base_was {
            Some((a, b)) => (base - 2.0 * b + a) * PHYSICS_HZ * PHYSICS_HZ,
            None => DVec3::ZERO,
        };
        self.base_was = Some((self.base_was.map_or(base, |w| w.1), base));
        self.delayed.push_back((fix, accel));
        let lag = (REFLEX_LATENCY_S * PHYSICS_HZ).round() as usize;
        while self.delayed.len() > lag + 1 {
            self.delayed.pop_front();
        }
        let (fix, accel) = self.delayed[0];
        let fix_rate = self
            .delayed
            .get(1)
            .map_or(DVec3::ZERO, |n| (n.0 - fix) * PHYSICS_HZ);
        let vcr = 1.0 / (1.0 + CCR_SHARE);
        let gravity_head = DVec3::NEG_Y * G - accel;
        let gravity_tail = DVec3::NEG_Y * G;
        // The hips' sway over the hocks, low-passed.
        let hocks = (st[self.hocks[0]].0 + st[self.hocks[1]].0) / 2.0;
        let over = frame.inverse() * (st[self.pelvis].0 - hocks) - self.sway_ref;
        let sway = over.x / self.sway_ref.y.max(0.05);
        self.sway_lp += (sway - self.sway_lp) / (TAIL_LAG_S * PHYSICS_HZ).max(1.0);
        let lumbar_moment = lumbar.map_or(0.0, |c| f64::from(c.k * c.theta_eq));
        let neck_w0 = 2.0 * std::f64::consts::PI * NECK_HZ;
        let tail_w0 = 2.0 * std::f64::consts::PI * TAIL_HZ;

        for h in &self.hinges {
            let at = st[h.link].0;
            let parent = aba.tree.links[h.link]
                .parent
                .expect("an axial hinge has a parent");
            let axis = st[parent].1 * aba.tree.links[h.link].axis;
            let (q, qd) = (aba.q[h.link], aba.qd[h.link]);
            // Gravity's moment about the hinge on what it carries.
            let gravity = |g: DVec3| -> f64 {
                h.carried
                    .iter()
                    .map(|&i| {
                        let (p, r, ..) = st[i];
                        let b = &aba.tree.links[i];
                        let com = p + r * (b.com - b.origin);
                        axis.dot((com - at).cross(g * b.mass))
                    })
                    .sum()
            };
            // τ wanted now, and the law's stiffness and damping.
            let (tau, k, c) = match h.region {
                Region::Trunk => {
                    let k = h.k_passive + TRUNK_TONE;
                    let c = h.c_passive + TRUNK_TONE * TRUNK_DAMPING_S;
                    let ff = if h.front { lumbar_moment } else { 0.0 };
                    (-k * q - c * qd + ff, k, c)
                }
                Region::Head => {
                    // The VCR's share of the turn that puts the head back, against the CCR's hold on the
                    // neck's rest angle: the target the neck's muscles servo to.
                    let a = aba.tree.links[h.link].axis;
                    let target = vcr * h.share * fix.dot(a);
                    let target_rate = vcr * h.share * fix_rate.dot(a);
                    let k_s = h.inertia * neck_w0 * neck_w0;
                    let c_s = 2.0 * NECK_ZETA * h.inertia * neck_w0;
                    let tau = k_s * (target - q) + c_s * (target_rate - qd)
                        - h.k_passive * q
                        - h.c_passive * qd
                        - gravity(gravity_head);
                    (tau, k_s + h.k_passive, c_s + h.c_passive)
                }
                Region::Tail => {
                    let mut tau = -h.k_passive * q - h.c_passive * qd - gravity(gravity_tail);
                    let (mut k, mut c) = (h.k_passive, h.c_passive);
                    if h.axis == Axis::Yaw {
                        let k_a = h.inertia * tail_w0 * tail_w0;
                        let c_a = 2.0 * TAIL_ZETA * h.inertia * tail_w0;
                        // +yaw swings the tail (along +Z) toward +X, the side the hips sway to.
                        let target =
                            (TAIL_GAIN * self.sway_lp).clamp(-TAIL_MAX_RAD, TAIL_MAX_RAD) * h.share;
                        tau += k_a * (target - q) - c_a * qd;
                        k += k_a;
                        c += c_a;
                    }
                    (tau, k, c)
                }
            };
            aba.drives[h.link] = Drive::Law {
                k,
                c,
                theta_eq: q + (tau + c * qd) / k,
                group: Some(h.group),
            };
        }
        if let Some(log) = &self.log {
            let mut log = log.0.borrow_mut();
            log.1 += start.elapsed().as_secs_f64();
            let pitch = |name: &str| {
                aba.tree
                    .index(&format!("{name}.pitch"))
                    .map_or(0.0, |i| aba.q[i])
            };
            let tail_yaw = self
                .hinges
                .iter()
                .filter(|h| h.region == Region::Tail && h.axis == Axis::Yaw)
                .map(|h| aba.q[h.link])
                .sum();
            log.0.push(Sample {
                head: head_rot,
                thorax: st[self.thorax].1,
                pelvis_at: st[self.pelvis].0,
                trunk_pitch: ["lumbar_1", "lumbar_2", "lumbar_3", "thorax_1", "thorax_2"]
                    .map(pitch),
                tail_yaw,
                pose: st.iter().map(|s| (s.0, s.1)).collect(),
                q: aba.q.clone(),
            });
        }
    }
}
