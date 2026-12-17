//! Air righting on the reduced-coordinate engine (`aba`): the 31-body cat (`anatomy31`), released upside
//! down from rest with no angular momentum, turns feet down by changing shape alone. Nothing outside the cat
//! acts on it but gravity: the controller only sets each hinge's drive (`Drive::Law`, capped by its muscle
//! group), never a force or a root velocity.
//!
//! The controller (`Righting`) is a timed sequence of postures (`Plan`), in the order Marey (1894) filmed and
//! Kane & Scher (1969) modelled (`righting.sequence` in the reference): the head turns first; the front half
//! turns with its forelimbs tucked and the hind limbs out, so the rear half, slow to turn, takes little of
//! the counter-turn; then the reverse, forelimbs out and hind limbs tucked, so the rear half follows; then
//! all four limbs reach and the back arches for the landing. The waist bends while the spine twists (Kane
//! and Scher's bend-and-twist), which turns the cat further than the twist alone. A posture is a few
//! channels (spine twist, waist pitch and yaw, head roll and pitch, each limb joint), each a share of its
//! joints' range of motion, so no target lies past a joint's limit; between postures the targets move along
//! a smoothstep. The plan's numbers come from a CMA-ES search (`tune`, an ignored test) on the drop
//! scored by `score`.
//!
//! `drop` runs one release and returns its `Trace`: each half's roll from feet-down, the momentum, each
//! hinge's torque against its cap and its rate, and the paws' forces once it lands. `report` (an ignored
//! test) measures the rest: righting time and sequence, the lowest drop that lands righted, the landings'
//! ground forces by height against Wang 2019, and clips (`draw`) seen from the side and from behind.
#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "measured in tests until the plant seam steps the ABA in the game"
    )
)]

#[cfg(test)]
mod draw;
// Written by the search, one key a line.
#[rustfmt::skip]
mod plan;
#[cfg(test)]
mod report;
#[cfg(test)]
mod tune;

use bevy::math::{DQuat, DVec3};

use super::FRICTION;
use super::aba::caps::{CapModel, Caps};
use super::aba::model::Tree;
use super::aba::solver::{Aba, Drive, Pad, Settings};
use super::aba::world::Obstacle;
use super::body::BODY;
use super::muscle::{self, Group};
use avian3d::prelude::Friction;

/// The controller's channels: what a posture sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// Spine roll (lumbar and both thoracic joints), + turns the front half's right side down.
    Twist,
    /// Waist pitch and yaw (lumbar and both thoracic joints).
    BendPitch,
    BendYaw,
    /// Neck and head roll, and pitch.
    HeadRoll,
    HeadPitch,
    Scapula,
    Shoulder,
    Elbow,
    ForeAbduction,
    Hip,
    Knee,
    Ankle,
    HindAbduction,
}

pub const CHANNELS: [Channel; 13] = [
    Channel::Twist,
    Channel::BendPitch,
    Channel::BendYaw,
    Channel::HeadRoll,
    Channel::HeadPitch,
    Channel::Scapula,
    Channel::Shoulder,
    Channel::Elbow,
    Channel::ForeAbduction,
    Channel::Hip,
    Channel::Knee,
    Channel::Ankle,
    Channel::HindAbduction,
];

/// A posture's channel values, each a share of its joints' range of motion from rest: +1 the upper limit,
/// −1 the lower, 0 rest.
pub type Posture = [f64; CHANNELS.len()];

/// The share of a joint's range a target may use: a target at the limit would ride the limit's
/// (inelastic) row.
const REACH: f64 = 0.9;

/// A plan: the posture to reach by each time after release, s (times increasing). Before the first, the
/// cat holds the posture it was released in.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub keys: Vec<(f64, Posture)>,
    /// After the last key, the cat reaches for the ground over this long, s: the posture it was released
    /// in (its standing limbs, a straight spine) moved by `reach`, its limbs flexed to give on landing.
    pub reach_s: f64,
    pub reach: Posture,
    /// How it lands when it yields (`Run::landing`).
    pub landing: Landing,
}

/// Which channel drives a link, if any, from its name in `Tree::anatomy31`.
fn channel_of(name: &str) -> Option<Channel> {
    let (body, axis) = name.split_once('.').unwrap_or((name, "roll"));
    let base = body.trim_end_matches("_l").trim_end_matches("_r");
    Some(match (base, axis) {
        ("lumbar_1" | "lumbar_2" | "lumbar_3" | "thorax_1" | "thorax_2", "roll") => Channel::Twist,
        ("lumbar_1" | "lumbar_2" | "lumbar_3" | "thorax_1" | "thorax_2", "pitch") => {
            Channel::BendPitch
        }
        ("lumbar_1" | "lumbar_2" | "lumbar_3" | "thorax_1" | "thorax_2", "yaw") => Channel::BendYaw,
        ("neck_1" | "neck_2" | "head", "roll") => Channel::HeadRoll,
        ("neck_1" | "neck_2" | "head", "pitch") => Channel::HeadPitch,
        ("scapula", _) => Channel::Scapula,
        ("fore_carrier", _) => Channel::ForeAbduction,
        ("humerus", _) => Channel::Shoulder,
        ("forearm", _) => Channel::Elbow,
        ("hind_carrier", _) => Channel::HindAbduction,
        ("femur", _) => Channel::Hip,
        ("tibia", _) => Channel::Knee,
        ("tarsus", _) => Channel::Ankle,
        _ => return None,
    })
}

/// The muscle group whose strength caps a link's drive: a limb's from `BODY`; the spine's and neck's, with
/// no measured strength of their own about every axis, the lumbar extensors' [E]; the tail none.
pub fn group_of(name: &str) -> Option<Group> {
    if let Some(s) = BODY.segments.iter().find(|s| s.name == name) {
        return s.hinge.map(|h| h.group);
    }
    (!name.starts_with("tail")).then_some(Group::Lumbar)
}

/// The mean of a group's two directions' peak torque, N·m.
fn mean_strength(group: Group) -> f64 {
    let s = muscle::strength(group);
    f64::from(0.5 * (s.plus.tau_max + s.minus.tau_max))
}

/// A drive's stiffness: its group's mean peak torque at this error, rad [E], so it pulls near its cap
/// whenever its target is this far away.
const SATURATE_RAD: f64 = 0.15;
/// Damping over stiffness, s [E].
const DAMPING_S: f64 = 0.012;
/// The tail, which righting does not need (`righting.tail_required`): held near straight, N·m/rad [E]. Much
/// looser and its light, barely damped links whip past what the engine's step holds.
const TAIL_K: f64 = 1.0;

/// The righting controller for one tree.
pub struct Righting {
    pub plan: Plan,
    /// Per link: its channel, the range it maps onto (lo, hi from rest), its group and drive gains.
    links: Vec<Option<Joint>>,
    /// The posture at release, in channel shares.
    start: Posture,
}

#[derive(Debug, Clone, Copy)]
struct Joint {
    channel: Option<Channel>,
    lo: f64,
    hi: f64,
    group: Option<Group>,
    k: f64,
    c: f64,
}

/// A value's share of `lo..hi` from 0 and back.
fn to_angle(share: f64, lo: f64, hi: f64) -> f64 {
    let s = share.clamp(-1.0, 1.0) * REACH;
    if s >= 0.0 {
        s * hi.max(0.0)
    } else {
        -s * lo.min(0.0)
    }
}

fn to_share(angle: f64, lo: f64, hi: f64) -> f64 {
    let s = if angle >= 0.0 {
        if hi > 0.0 { angle / hi } else { 0.0 }
    } else if lo < 0.0 {
        angle / -lo
    } else {
        0.0
    };
    s / REACH
}

fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl Righting {
    /// The controller for `tree` released at hinge angles `q`.
    pub fn new(tree: &Tree, plan: Plan, q: &[f64]) -> Self {
        let mut start = [0.0; CHANNELS.len()];
        let links: Vec<Option<Joint>> = tree
            .links
            .iter()
            .enumerate()
            .map(|(i, l)| {
                l.parent?;
                let channel = channel_of(&l.name);
                let group = group_of(&l.name);
                if let Some(ch) = channel {
                    let c = CHANNELS.iter().position(|x| *x == ch).expect("a channel");
                    start[c] = to_share(q[i], l.lo, l.hi);
                }
                let k = group.map_or(TAIL_K, |g| mean_strength(g) / SATURATE_RAD);
                Some(Joint {
                    channel,
                    lo: l.lo,
                    hi: l.hi,
                    group,
                    k,
                    c: k * DAMPING_S,
                })
            })
            .collect();
        Self { plan, links, start }
    }

    /// The posture asked for at `t` after release.
    pub fn posture(&self, t: f64) -> Posture {
        let mut from = (0.0, self.start);
        for &(at, to) in &self.plan.keys {
            if t < at {
                let x = smoothstep((t - from.0) / (at - from.0).max(1e-6));
                return std::array::from_fn(|c| from.1[c] + (to[c] - from.1[c]) * x);
            }
            from = (at, to);
        }
        let x = smoothstep((t - from.0) / self.plan.reach_s.max(1e-6));
        let reach = self.reach();
        std::array::from_fn(|c| from.1[c] + (reach[c] - from.1[c]) * x)
    }

    /// The posture the cat lands in.
    pub fn reach(&self) -> Posture {
        std::array::from_fn(|c| (self.start[c] + self.plan.reach[c]).clamp(-1.0, 1.0))
    }

    /// Every hinge's drive at `t` after release; once a paw has touched the ground (at `landed`), by
    /// `landing`.
    pub fn drive(&self, aba: &mut Aba, t: f64, landed: Option<f64>, landing: Landing) {
        let (p, scale, damping) = match (landed, landing) {
            (None, _) => (self.posture(t), 1.0, None),
            (Some(_), Landing::Held) => (self.reach(), 1.0, None),
            (
                Some(at),
                Landing::Yield {
                    stiffness,
                    damping_s,
                    recover_s,
                },
            ) => {
                // Give in the landing posture, then stand up as the gains return.
                let x = smoothstep((t - at - recover_s) / recover_s);
                let (reach, stand) = (self.reach(), self.start);
                (
                    std::array::from_fn(|c| reach[c] + (stand[c] - reach[c]) * x),
                    stiffness + (1.0 - stiffness) * x,
                    Some(damping_s + (DAMPING_S - damping_s) * x),
                )
            }
        };
        for (i, j) in self.links.iter().enumerate() {
            let Some(j) = j else { continue };
            let theta_eq = j.channel.map_or(0.0, |ch| {
                let c = CHANNELS.iter().position(|x| *x == ch).expect("a channel");
                to_angle(p[c], j.lo, j.hi)
            });
            let k = j.k * scale;
            aba.drives[i] = Drive::Law {
                k,
                c: damping.map_or(j.c, |d| k * d),
                theta_eq,
                group: j.group,
            };
        }
    }
}

/// What the joints do once a paw touches the ground.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Landing {
    /// Held in the landing posture with the flight's gains: the stiff landing.
    Held,
    /// Yielding: the landing posture at `stiffness` times the flight's stiffness, damped at `damping_s`
    /// times the stiffness, as a pre-landing reflex sets the joints to give (`landing.joint_excursion_deg`);
    /// from `recover_s` after touchdown, over as long again, back to standing at the flight's gains.
    Yield {
        stiffness: f64,
        damping_s: f64,
        recover_s: f64,
    },
}

/// One drop's setting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Run {
    /// The centre of mass's height over where it stands, m; `None`: no ground at all.
    pub height: Option<f64>,
    pub seconds: f64,
    /// The paws on the compliant pad, or rigid.
    pub pad: bool,
    /// The solver's flight momentum keeping (off shows the controller does not lean on it).
    pub keep_momentum: bool,
    /// Whether it lands yielding (the plan's `landing`), or held.
    pub yielding: bool,
    pub step_s: f64,
    /// Which cap model the solver uses (defaults to `Caps::current()`).
    pub caps: Caps,
}

impl Run {
    /// In flight, no ground, for `seconds`.
    pub fn flight(seconds: f64) -> Self {
        Self {
            height: None,
            seconds,
            pad: true,
            keep_momentum: true,
            yielding: true,
            step_s: ENGINE_STEP_S,
            caps: Caps::current(),
        }
    }

    pub fn from_height(height: f64, seconds: f64) -> Self {
        Self {
            height: Some(height),
            ..Self::flight(seconds)
        }
    }
}

/// Whether the solver lost the state: not finite, or spinning past any body's (rad/s, or m/s) [E].
fn blown_up(aba: &Aba) -> bool {
    const FAST: f64 = 1e4;
    !(aba.q.iter().all(|x| x.is_finite())
        && aba.qd.iter().all(|w| w.abs() < FAST)
        && aba.root_vel.w.abs().max_element() < FAST
        && aba.root_vel.v.abs().max_element() < FAST
        && aba.root_at.is_finite()
        && aba.root_rot.is_finite())
}

/// The engine's step as physcat runs it, 240 Hz × 2 substeps, taken here as one substep a step so each
/// drive's torque is known exactly from the step's start and end (the solver's backward Euler).
pub const ENGINE_STEP_S: f64 = 1.0 / 480.0;

/// A fine step, 3840 Hz, to check a result does not hang on the step.
pub const FINE_STEP_S: f64 = 1.0 / 3840.0;
/// A drop's samples are this far apart, s.
const SAMPLE_S: f64 = 1e-3;

/// The ground the cat lands on.
pub fn ground() -> Obstacle {
    Obstacle::cuboid(
        DVec3::new(0.0, -0.5, 0.0),
        DVec3::new(20.0, 1.0, 20.0),
        DQuat::IDENTITY,
    )
    .with_friction(Friction::new(FRICTION))
}

/// The release: the 31-body cat on its back (turned 180° about its long axis), every limb at `BODY`'s
/// standing angles, its centre of mass `height` above where it stands, at rest.
pub fn release(height: f64, settings: Settings, with_ground: bool) -> Aba {
    let tree = Tree::anatomy31();
    let standing = BODY.standing_angles();
    let q: Vec<f64> = tree
        .links
        .iter()
        .map(|l| {
            BODY.segments
                .iter()
                .position(|s| s.name == l.name)
                .map_or(0.0, |i| f64::from(standing[i]))
        })
        .collect();
    let root = tree.links[0].origin;
    let mut aba = Aba::new(tree, settings, root, DQuat::IDENTITY, &q);
    if settings.caps == Caps::Hill {
        use std::sync::{Arc, OnceLock};
        static HILL: OnceLock<Arc<dyn CapModel>> = OnceLock::new();
        aba.caps = Arc::clone(HILL.get_or_init(|| Caps::Hill.model(&aba.tree)));
    }
    let stand = com(&mut aba).y;
    aba.root_rot = DQuat::from_rotation_z(std::f64::consts::PI);
    let now = com(&mut aba);
    aba.root_at += DVec3::new(-now.x, stand + height - now.y, -now.z);
    if with_ground {
        aba.obstacles = vec![ground()];
    }
    aba
}

/// The cat's centre of mass, world.
pub fn com(aba: &mut Aba) -> DVec3 {
    let states = aba.states();
    let mut sum = DVec3::ZERO;
    let mut mass = 0.0;
    for (l, (at, rot, _, _)) in aba.tree.links.iter().zip(states) {
        sum += (at + rot * (l.com - l.origin)) * l.mass;
        mass += l.mass;
    }
    sum / mass
}

/// A body's roll from feet-down about its own long axis, rad in (−π, π]: the angle from the world's up,
/// seen down the body's long axis, to its back.
pub fn roll(rot: DQuat) -> f64 {
    let long = rot * DVec3::Z;
    let up = DVec3::Y - long * long.y;
    let (back, side) = (rot * DVec3::Y, rot * DVec3::X);
    up.dot(side).atan2(up.dot(back))
}

/// The angle between a body's back and the world's up, rad.
pub fn tilt(rot: DQuat) -> f64 {
    (rot * DVec3::Y).dot(DVec3::Y).clamp(-1.0, 1.0).acos()
}

/// One step of a drop.
#[derive(Debug, Clone)]
pub struct Sample {
    pub t: f64,
    /// Roll of the front half (`thorax_2`), the rear (`pelvis`) and the head, unwrapped from release, rad.
    pub front: f64,
    pub rear: f64,
    pub head: f64,
    /// Back-to-up angle of the front and rear halves, rad.
    pub front_tilt: f64,
    pub rear_tilt: f64,
    /// Angular momentum about the centre of mass, N·m·s.
    pub momentum: f64,
    pub com: DVec3,
    /// The ground's force on each paw, N.
    pub paws: [DVec3; 4],
    /// Each link's pose, for the clips (origin and rotation), and its hinge angle.
    pub pose: Vec<(DVec3, DQuat)>,
    pub q: Vec<f64>,
}

/// A drop's record and its peaks.
#[derive(Debug, Clone)]
pub struct Trace {
    pub samples: Vec<Sample>,
    /// Per link: the largest |torque| / cap over the drop (the cap at the state the torque acted in), the
    /// largest |torque|, N·m, and the largest |rate|, rad/s.
    pub torque_over_cap: Vec<f64>,
    pub torque: Vec<f64>,
    pub rate: Vec<f64>,
    /// The first ground contact, s, if any, and whether a paw made it.
    pub touchdown: Option<f64>,
    pub paws_first: bool,
    pub names: Vec<String>,
    /// Whether the run ended on a state that was not finite.
    pub blew_up: bool,
}

/// `now` (wrapped) unwrapped next to `prev`.
fn unwrap(prev: f64, now: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    prev + (now - prev + PI).rem_euclid(TAU) - PI
}

/// Releases the cat `height` above its standing height (or with no ground at all, `None`) and runs `plan`
/// for `seconds`. `pad` puts the paws on the compliant pad; `keep_momentum` is the solver's.
pub fn drop(plan: &Plan, run: Run) -> Trace {
    let settings = Settings {
        substeps: 1,
        keep_momentum: run.keep_momentum,
        pad: run.pad.then(Pad::cat),
        caps: run.caps,
        ..Settings::default()
    };
    let (step_s, seconds) = (run.step_s, run.seconds);
    let mut aba = release(run.height.unwrap_or(10.0), settings, run.height.is_some());
    let ctl = Righting::new(&aba.tree, plan.clone(), &aba.q);
    let n = aba.n();
    let names: Vec<String> = aba.tree.links.iter().map(|l| l.name.clone()).collect();
    let find = |s: &str| names.iter().position(|x| x == s).expect("a link");
    let (front, rear, head) = (find("thorax_2"), find("pelvis"), find("head"));
    let mut trace = Trace {
        samples: Vec::new(),
        torque_over_cap: vec![0.0; n],
        torque: vec![0.0; n],
        rate: vec![0.0; n],
        touchdown: None,
        paws_first: false,
        names: names.clone(),
        blew_up: false,
    };
    let mut rolls = [std::f64::consts::PI; 3];
    let steps = (seconds / step_s).round() as usize;
    let every = (SAMPLE_S / step_s).round().max(1.0) as usize;
    for s in 0..=steps {
        let t = s as f64 * step_s;
        // A paw on the pad may compress it before the pad pushes back.
        let paws = aba.max_pad > 0.0 || aba.paw_forces.iter().any(|f| f.length() > 0.0);
        if trace.touchdown.is_none() && (paws || aba.max_penetration > 0.0) {
            trace.touchdown = Some(t);
            trace.paws_first = paws;
        }
        if s % every == 0 || s == steps {
            let states = aba.states();
            let (ang, _) = aba.momenta();
            for (k, i) in [front, rear, head].into_iter().enumerate() {
                rolls[k] = unwrap(rolls[k], roll(states[i].1));
            }
            let at = com(&mut aba);
            trace.samples.push(Sample {
                t,
                front: rolls[0],
                rear: rolls[1],
                head: rolls[2],
                front_tilt: tilt(states[front].1),
                rear_tilt: tilt(states[rear].1),
                momentum: ang.length(),
                com: at,
                paws: aba.paw_forces,
                pose: states.iter().map(|s| (s.0, s.1)).collect(),
                q: aba.q.clone(),
            });
        }
        if s == steps {
            break;
        }
        ctl.drive(
            &mut aba,
            t,
            trace.touchdown,
            if run.yielding {
                plan.landing
            } else {
                Landing::Held
            },
        );
        let q0 = aba.q.clone();
        aba.step(step_s);
        // A state the solver could not hold (the capped drive on a light joint) ends the run, marked by a
        // last sample with no finite centre of mass.
        if blown_up(&aba) {
            let mut last = trace.samples.last().expect("a sample").clone();
            last.com = DVec3::NAN;
            last.front = f64::NAN;
            last.rear = f64::NAN;
            trace.samples.push(last);
            trace.blew_up = true;
            break;
        }
        // The torque each drive gave (the solver's, one substep a step), against its muscles' cap that way
        // at the step's starting angle and end rate.
        for i in 1..n {
            if let Drive::Law { group, .. } = aba.drives[i] {
                let tau = aba.drive_torque[i];
                let cap_now = group.map_or(f64::INFINITY, |g| {
                    let slack = aba.residual + 1e-9;
                    [aba.qd[i] - slack, aba.qd[i], aba.qd[i] + slack]
                        .map(|w| {
                            let [down, up] =
                                aba.caps.caps_moving(i, g, q0[i], w, 1.0, aba.cap_rates());
                            if tau >= 0.0 { up } else { down }
                        })
                        .into_iter()
                        .fold(0.0, f64::max)
                });
                trace.torque[i] = trace.torque[i].max(tau.abs());
                if cap_now.is_finite() {
                    let ratio = if tau.abs() <= 1e-9 {
                        0.0
                    } else {
                        tau.abs() / cap_now.max(1e-9)
                    };
                    trace.torque_over_cap[i] = trace.torque_over_cap[i].max(ratio);
                }
            }
            trace.rate[i] = trace.rate[i].max(aba.qd[i].abs());
        }
    }
    trace
}

/// Standing: the centre of mass at least this share of its standing height [E].
pub const STOOD_SHARE: f64 = 0.7;

/// The centre of mass's standing height, m.
pub fn standing_height() -> f64 {
    let mut aba = release(0.0, Settings::default(), false);
    aba.root_rot = DQuat::IDENTITY;
    aba.root_at = aba.tree.links[0].origin;
    com(&mut aba).y
}

/// Whether a body is righted: its back within this of the world's up [E].
pub const RIGHTED_TILT_RAD: f64 = 30.0 * std::f64::consts::PI / 180.0;

impl Trace {
    /// The first time from which both halves stay righted to the end of the flight (touchdown or the
    /// end), if any.
    pub fn righted_at(&self) -> Option<f64> {
        let end = self.touchdown.unwrap_or(f64::INFINITY);
        let flight: Vec<&Sample> = self.samples.iter().filter(|s| s.t <= end).collect();
        let mut at = None;
        for s in flight.iter().rev() {
            if s.front_tilt <= RIGHTED_TILT_RAD && s.rear_tilt <= RIGHTED_TILT_RAD {
                at = Some(s.t);
            } else {
                break;
            }
        }
        at
    }

    /// The paws' peak vertical force over the drop, % of the body weight `weight`: (fore, hind) peaks of
    /// the samples and of their 10 ms means (a force plate's view [E: plates filtered near 100 Hz]).
    pub fn paw_peaks(&self, weight: f64) -> ((f64, f64), (f64, f64)) {
        let f: Vec<[f64; 4]> = self
            .samples
            .iter()
            .map(|s| s.paws.map(|p| p.y / weight * 100.0))
            .collect();
        let raw = f.iter().fold((0.0f64, 0.0f64), |(a, b), x| {
            (a.max(x[0]).max(x[1]), b.max(x[2]).max(x[3]))
        });
        let window = (0.010 / SAMPLE_S).round() as usize;
        let mut mean = (0.0f64, 0.0f64);
        for w in f.windows(window) {
            let m = |leg: usize| w.iter().map(|x| x[leg]).sum::<f64>() / window as f64;
            mean = (mean.0.max(m(0)).max(m(1)), mean.1.max(m(2)).max(m(3)));
        }
        (raw, mean)
    }

    /// Whether it landed on its paws with both halves' backs within `RIGHTED_TILT_RAD` of up at the first
    /// ground contact.
    pub fn righted_at_contact(&self) -> bool {
        if !self.paws_first {
            return false;
        }
        let at = self
            .touchdown
            .and_then(|td| self.samples.iter().find(|s| s.t >= td));
        at.is_some_and(|s| s.front_tilt <= RIGHTED_TILT_RAD && s.rear_tilt <= RIGHTED_TILT_RAD)
    }

    /// Whether it ends standing: both halves' backs within `RIGHTED_TILT_RAD` of up and its centre of mass
    /// at least `STOOD_SHARE` of its standing height up.
    pub fn standing_at_end(&self, stand: f64) -> bool {
        let last = self.samples.last().expect("a sample");
        last.front_tilt < RIGHTED_TILT_RAD
            && last.rear_tilt < RIGHTED_TILT_RAD
            && last.com.y > STOOD_SHARE * stand
    }

    /// When a half's roll first came within `RIGHTED_TILT_RAD` of feet-down.
    pub fn turned_at(&self, half: impl Fn(&Sample) -> f64) -> Option<f64> {
        self.samples
            .iter()
            .find(|s| {
                let r = half(s);
                (r - (r / std::f64::consts::TAU).round() * std::f64::consts::TAU).abs()
                    <= RIGHTED_TILT_RAD
            })
            .map(|s| s.t)
    }
}

impl Plan {
    /// The plan `tune` found (`plan.rs`, which it writes; its first starting point was Marey's sequence
    /// by hand).
    pub fn tuned() -> Self {
        Self {
            keys: plan::TUNED.to_vec(),
            reach_s: plan::REACH_S,
            reach: plan::REACH,
            landing: plan::LANDING,
        }
    }

    /// The plan as `plan.rs`.
    pub fn code(&self) -> String {
        let mut s = String::from(
            "//! The righting plan `tune` found (written by it): per key, its time after release, s, and its\n\
             //! posture's channels in `CHANNELS`' order.\n\n\
             use super::{Landing, Posture};\n\n\
             pub const TUNED: &[(f64, Posture)] = &[\n",
        );
        for (t, p) in &self.keys {
            let v: Vec<String> = p.iter().map(|x| format!("{x:.4}")).collect();
            s += &format!("    ({t:.4}, [{}]),\n", v.join(", "));
        }
        let r: Vec<String> = self.reach.iter().map(|x| format!("{x:.4}")).collect();
        s + &format!(
            "];\n\npub const REACH_S: f64 = {:.4};\n\npub const REACH: Posture = [{}];\n\npub const LANDING: Landing = Landing::{:?};\n",
            self.reach_s,
            r.join(", "),
            self.landing
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gates, at the engine's step: released on its back from rest, the cat rights by shape change
    /// alone within `righting.righting_complete_s`'s range, its angular momentum stays nil, and no drive
    /// pulls past its muscles' cap (on Hill caps).
    #[test]
    fn rights_within_the_reference_time_on_its_muscles() {
        let range = &crate::reference::CatReference::get().righting["righting_complete_s"]["range"];
        let latest = range[1].as_f64().expect("a range");
        let trace = drop(
            &Plan::tuned(),
            Run {
                step_s: ENGINE_STEP_S,
                caps: Caps::Hill,
                ..Run::flight(0.4)
            },
        );
        assert!(!trace.blew_up, "Hill: blew up");
        let at = trace.righted_at().expect("Hill: did not right");
        assert!(at <= latest, "Hill: righted at {at} s, after {latest} s");
        let l = trace.samples.iter().map(|s| s.momentum).fold(0.0, f64::max);
        assert!(l < 1e-9, "Hill: angular momentum reached {l:e} N·m·s");
        for (i, over) in trace.torque_over_cap.iter().enumerate() {
            // The cap is f32 arithmetic in `muscle::cap`.
            assert!(
                *over <= 1.0 + 1e-4,
                "Hill {}: torque {over} × its cap",
                trace.names[i]
            );
        }
    }

    #[test]
    #[ignore = "a probe"]
    fn probe_clip() {
        let out = std::path::PathBuf::from(std::env::var("RIGHTING_OUT").expect("RIGHTING_OUT"));
        std::fs::create_dir_all(&out).expect("out");
        let tr = drop(&Plan::tuned(), Run::from_height(1.0, 0.6));
        let tree = Tree::anatomy31();
        for (v, name) in [(draw::View::Side, "side"), (draw::View::End, "end")] {
            draw::gif(
                &tree,
                &tr,
                v,
                name,
                10,
                4,
                &out.join(format!("probe-{name}.gif")),
            )
            .expect("gif");
        }
    }

    #[test]
    #[ignore = "a probe"]
    fn probe() {
        let tr = drop(&Plan::tuned(), Run::flight(0.4));
        for s in tr.samples.iter().step_by(24) {
            println!(
                "t {:.3} front {:6.1} rear {:6.1} head {:6.1} tilt {:5.1} {:5.1} L {:.1e}",
                s.t,
                s.front.to_degrees(),
                s.rear.to_degrees(),
                s.head.to_degrees(),
                s.front_tilt.to_degrees(),
                s.rear_tilt.to_degrees(),
                s.momentum
            );
        }
        for i in 0..tr.names.len() {
            println!(
                "{:18} τ/cap {:.2} τ {:.2} rate {:.1}",
                tr.names[i], tr.torque_over_cap[i], tr.torque[i], tr.rate[i]
            );
        }
    }
}
