//! The hybrid controller (Coros et al. 2011, "Locomotion skills for simulated quadrupeds"): the muscled body
//! tracks the measured joint-angle reference (`reference`) by joint PD through the Hill caps, with balance
//! feedback on top.
//!
//! - **Rhythm**: `clock::Clock` from the measured gait table. Each leg's stride phase picks its reference
//!   angles (time-warped to the row's duty) and whether it is in stance.
//! - **Tracking**: each tracked hinge's target moves it by the reference's error in the reference's own angle
//!   (measured on the posed skeleton, `reference::measured`), over the hinge's degrees per radian; its rate
//!   target is the reference's rate. Carpus, MCP and MTP have no hinge.
//! - **Stance** (Coros §5.3, virtual forces and gravity compensation): from trunk state `POSTURAL_DELAY_S`
//!   old, PD loops on the COM height, fore–aft speed and lateral place and on trunk pitch, roll and yaw ask
//!   a wrench, gravity included; the effort QP (`qp::Solver`) shares it over the stance paws on the ground,
//!   and each stance hinge adds its Jᵀ F and the weight of the limb below it to the PD.
//! - **Swing** (Coros §5.2, inverted-pendulum placement): the swing paw's touchdown moves by the IPM offset
//!   of the COM velocity's error, (v − v*)·√(h/g + (v − v*)²/4g²), fore–aft through the leg's pitch hinges
//!   (least-norm Jacobian step) and sideways through its ab/adduction hinge, eased in over the swing; the
//!   limb's weight is compensated; extensors preactivate before touchdown (`PREACTIVATION_S`).
//! - **Step width**: the ab/adduction hinges carry the paws to the measured walking step width.
//! - **Lumbar**: holds the standing posture against what bears on the front half.
//!
//! The cat moves only through hinge torques and contacts: no playback, no force on the root.

use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};

use bevy::prelude::*;

use super::clock::Clock;
use super::reference::{self, Gait, Joint, SLOPES};
use crate::physcat::PHYSICS_HZ;
use crate::physcat::body::{BODY, Body, FRONT, REAR, descends};
use crate::physcat::control::{
    POSTURAL_DELAY_S, PREACTIVATION_S, SegmentState, centre_of_mass, hinge_angle, paw_centre,
    pitch_inertia,
};
use crate::physcat::gait::{C_FLOOR, C_RAMP};
use crate::physcat::muscle::{self, Command, Group};
use crate::physcat::qp;
use crate::reference::CatReference;
use crate::telemetry::joints::{LEGS, Limb, Side};

const G: f32 = 9.81;
/// A paw is on the ground above this share of body weight (`physcat`'s `LOADED`).
pub const CONTACT_BW: f32 = 0.02;
/// The share of stance over which a paw's weight in the support centroid fades before lift-off [E].
const LIFT_FADE: f32 = 0.3;
/// Regularises the stance IK near a straight leg, m²/rad² [E].
const IK_REG: f32 = 1e-6;
/// The most the stance IK moves a paw against the trunk per step, m [E].
const IK_STEP_M: f32 = 0.03;
/// The lateral-place and roll virtual forces' latency, s: the spinal stretch-reflex path, the cat ankle
/// stretch reflex's 16-19 ms after contact [D, Prochazka 1977 via the anatomy dossier §5.2, unverified],
/// its low end. The other trunk loops keep `POSTURAL_DELAY_S` (the supraspinal and visual path). Coros
/// 2011 used no delay at all.
const REFLEX_DELAY_S: f32 = 0.016;
/// The walking fore step width, m: the shoulders' track (the review's ±40 mm).
const FORE_STEP_WIDTH_M: f32 = 0.08;
/// How far under the ground a landing stance paw reaches, m [E].
const REACH_SINK_M: f32 = 0.005;
/// The most the planned pose differs from now: COM height (m) and pitch or roll (rad) [E].
const PLAN_DH_M: f32 = 0.01;
const PLAN_RAD: f32 = 0.05;
/// The least share of the recordings' proximal sweep kept at short strides [E].
const SWEEP_MIN: f32 = 0.3;
/// How long the start shifts the COM onto the first tripod, s [E], and the leg that lifts first (the
/// clock's start).
const PRESHIFT_S: f32 = 0.5;
const FIRST_LIFT: usize = 2;

/// The tuned values (`shots/hybrid-walk/tuned-values.md`, each against its band).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Co-activation stiffness as a share of the hinge's isometric strength per rad (≤ 10, control.rs).
    /// The stance legs' PD toward their IK targets, the extensors' preactivation and the lumbar hold.
    pub stance_stiffness: f32,
    pub swing_stiffness: f32,
    /// Shares of the stance IK's paw hold and of its planned-pose correction (probe switches).
    pub ik_hold: f32,
    pub ik_plan: f32,
    /// Share of the COM's sideways offset from the support the planned pose moves it, per step.
    pub ik_shift: f32,
    /// The least normal force on a stance paw the QP keeps fully loaded (cᵢ = 1), in body weights
    /// (`qp::Problem::fz_min`), so the effort optimum doesn't unload a paw meant to stay down.
    pub fz_min_bw: f32,
    /// The load-gated lift (Coros 2011 §5.2, the walk's stuck raise, option b): the clock waits at a leg's
    /// lift until the QP gives that paw under this many body weights and the paws that stay hold the XcoM;
    /// 0 lifts on the clock alone.
    pub lift_fz_bw: f32,
    /// The longest the clock waits at one lift, s; then it lifts anyway.
    pub hold_max_s: f32,
    /// 1 starts the stand-to-reference blend with the preshift, so the first swing swings (the roll
    /// review's candidate 2); 0 starts it with the clock.
    pub blend_early: f32,
    /// 1 ramps a lifting paw's cᵢ down over the end of its stance whatever the XcoM, so its force leaves
    /// the QP gradually; the lift gate waits for it (the roll review's candidate 1). 0 ramps only while
    /// the staying paws hold the XcoM.
    pub ramp_always: f32,
    /// How far the sideways sway target goes from the stance paws' centroid toward the lifting paw's
    /// tripod's (0 none, 1 all the way).
    pub sway: f32,
    /// 1 holds the COM fore-aft over the support in the preshift; 0 leaves it free.
    pub preshift_along: f32,
    /// The window the trunk's pitch and roll rates are taken over, s: the girdles' mean spin jitters by
    /// ±6 rad/s step to step on contact while the trunk turns by a fraction of that.
    pub rate_s: f32,
    /// c/k, s (≤ 0.1, control.rs).
    pub damping_s: f32,
    /// Virtual-force loops: natural frequency (Hz) and damping ratio.
    pub height_hz: f32,
    pub height_zeta: f32,
    pub pitch_hz: f32,
    pub pitch_zeta: f32,
    pub roll_hz: f32,
    pub roll_zeta: f32,
    pub lateral_hz: f32,
    pub lateral_zeta: f32,
    pub yaw_hz: f32,
    /// Fore–aft speed loop, body weights per m/s.
    pub drive_p: f32,
    /// Share of the IPM offset stepped to.
    pub placement: f32,
    /// Walking step width, fore and hind, m (TreadmillPressure2025 band centres).
    pub step_width_m: [f32; 2],
}

impl Default for Settings {
    fn default() -> Self {
        let width = |limb: &str| {
            let (lo, hi) = CatReference::get().range(&format!("gaits.walk.step_width_m.{limb}"));
            ((lo + hi) / 2.0) as f32
        };
        Self {
            stance_stiffness: 3.0,
            swing_stiffness: 3.0,
            ik_hold: 0.3,
            ik_plan: 1.0,
            ik_shift: 0.0,
            fz_min_bw: 0.05,
            lift_fz_bw: 0.1,
            hold_max_s: 0.5,
            blend_early: 1.0,
            ramp_always: 1.0,
            sway: 1.0,
            preshift_along: 1.0,
            rate_s: 0.03,
            damping_s: 0.01,
            height_hz: 1.0,
            height_zeta: 1.0,
            pitch_hz: 0.0,
            pitch_zeta: 1.0,
            roll_hz: 0.0,
            roll_zeta: 1.0,
            lateral_hz: 0.7,
            lateral_zeta: 1.0,
            yaw_hz: 0.0,
            drive_p: 0.3,
            placement: 1.0,
            // Fore at the shoulders' ±40 mm: at the reference's 33.5 mm the paw sits 23 mm inside the
            // ab/adduction hinge and 0.6 BW asks more than its cap (the common-cause review, fix 4).
            step_width_m: [FORE_STEP_WIDTH_M, width("hind")],
        }
    }
}

/// Trunk state the virtual-force loops read.
#[derive(Debug, Clone, Copy, Default)]
struct Trunk {
    com: Vec3,
    com_vel: Vec3,
    pitch: f32,
    pitch_rate: f32,
    roll: f32,
    roll_rate: f32,
    yaw: f32,
    yaw_rate: f32,
}

/// What one step decided, for measurement and drawing.
#[derive(Debug, Clone, Default)]
pub struct Decision {
    /// The clock's stance, each leg's stride phase and its warped reference phase.
    pub stance: [bool; 4],
    pub phase: [f32; 4],
    /// The reference's own hinge targets (no placement), by segment: the overlay.
    pub reference: Vec<f32>,
    /// Each leg's tracked joints: measured (deg), and the reference's (mean, sd) at this phase.
    pub measured: [[f32; 3]; 4],
    pub band: [[(f32, f32); 3]; 4],
    pub qp: qp::Solution,
    /// Whether the clock waited at a lift this step.
    pub held: bool,
    /// The asked pitch, roll and yaw moments, N·m.
    pub moments: [f32; 3],
    /// Each stance paw's support weight cᵢ in the QP (0 off it).
    pub support: [f32; 4],
    /// The wrench asked of the stance, world: force (N) and moment about the COM (N·m).
    pub asked: [Vec3; 2],
}

#[derive(Debug, Clone)]
pub struct Controller {
    pub settings: Settings,
    pub clock: Clock,
    trunks: VecDeque<Trunk>,
    qp: qp::Solver,
    standing: Vec<f32>,
    /// COM height over the paws and whole-trunk pitch with the legs at the reference's mean stance, standing.
    height_ref: f32,
    pitch_ref: f32,
    pitch_inertia: f32,
    roll_inertia: f32,
    /// Each leg's ab/adduction offset from standing for the walking step width, rad.
    width_turn: [f32; 4],
    /// Time since the start, s.
    walking_s: f32,
    /// Time spent shifting onto the first tripod before the start, s.
    shifting_s: f32,
    /// The QP's normal force on each paw last step, N: the lift gate reads it.
    last_fz: [f32; 4],
    /// Each paw's support weight cᵢ last step: a paw ramping out (< 1) doesn't count as staying.
    last_support: [f32; 4],
    /// How long each leg's lift has waited, s.
    held_s: [f32; 4],
    /// Where each stance paw touched down, world.
    touchdown: [Option<Vec3>; 4],
}

/// Whether `p` lies inside the convex polygon of `pts` (any order; fewer than three never hold it).
fn inside(pts: &[Vec2], p: Vec2) -> bool {
    if pts.len() < 3 {
        return false;
    }
    let c = pts.iter().copied().sum::<Vec2>() / pts.len() as f32;
    let mut ring = pts.to_vec();
    ring.sort_by(|a, b| (*a - c).to_angle().total_cmp(&(*b - c).to_angle()));
    (0..ring.len()).all(|i| {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        (b - a).perp_dot(p - a) >= 0.0
    })
}

/// The torque a leg hinge needs to hold up the segments below it.
fn weight(body: &Body, s: &[SegmentState], seg: usize) -> f32 {
    let a = s[body.segments[seg].parent.expect("leg parent")].rot
        * body.segments[seg].hinge.expect("hinge").axis;
    let mut moment = Vec3::ZERO;
    for (i, part) in body.segments.iter().enumerate() {
        if descends(body, i, seg) {
            moment += (world(body, s, i, part.com) - s[seg].pos).cross(Vec3::NEG_Y * part.mass * G);
        }
    }
    -a.dot(moment)
}

fn world(body: &Body, s: &[SegmentState], i: usize, rest: Vec3) -> Vec3 {
    s[i].pos + s[i].rot * (rest - body.segments[i].origin)
}

/// The paw's velocity per unit rate of hinge `seg`.
fn column(body: &Body, s: &[SegmentState], seg: usize, at: Vec3) -> Vec3 {
    let p = body.segments[seg].parent.expect("leg parent");
    (s[p].rot * body.segments[seg].hinge.expect("hinge").axis).cross(at - s[seg].pos)
}

pub(super) fn contact_point(body: &Body, s: &[SegmentState], leg: usize) -> Vec3 {
    let (c, r) = paw_centre(body, s, leg);
    c - Vec3::Y * r
}

fn abduction(body: &Body, leg: usize) -> usize {
    *body.legs[leg]
        .iter()
        .find(|i| {
            matches!(
                body.segments[**i].hinge.map(|h| h.group),
                Some(Group::ForeAbduction | Group::HindAbduction)
            )
        })
        .expect("an ab/adduction hinge")
}

fn strength(body: &Body, seg: usize) -> f32 {
    let st = muscle::strength(body.segments[seg].hinge.expect("hinge").group);
    0.5 * (st.plus.tau_max + st.minus.tau_max)
}

/// Whole-trunk pitch (nose up) of segment states, rad: the halves' mass-weighted mean.
fn trunk_pitch(body: &Body, s: &[SegmentState]) -> f32 {
    let (m_r, m_f) = (body.segments[REAR].mass, body.segments[FRONT].mass);
    let half = |i: usize| {
        let f = s[i].rot * Vec3::NEG_Z;
        f.y.atan2(f.xz().length())
    };
    (m_r * half(REAR) + m_f * half(FRONT)) / (m_r + m_f)
}

/// The reference's angle (deg) and rate (deg per cycle of stride phase) for `joint` of `leg` at stride phase
/// `p` with duty `d`, walk and trot curves mixed by `trot`.
fn reference_at(
    leg: usize,
    joint: Joint,
    p: f32,
    d: f32,
    trot: f32,
    stride_m: f32,
) -> (f32, f32, f32) {
    let one = |gait: Gait, p: f32| {
        let r = reference::get(gait);
        let c = r.curve(joint);
        let (deg, sd) = c.at(r.warp(leg, p, d));
        // A shorter stride than the recordings' sweeps the proximal joints less about their mean.
        if joint.sweeps() {
            let k = (stride_m / r.stride_m).clamp(SWEEP_MIN, 1.0);
            let mean = c.cycle_mean();
            (mean + (deg - mean) * k, sd)
        } else {
            (deg, sd)
        }
    };
    let mixed = |p: f32| {
        let (w, t) = (one(Gait::Walk, p), one(Gait::Trot, p));
        (w.0 * (1.0 - trot) + t.0 * trot, w.1 * (1.0 - trot) + t.1 * trot)
    };
    let h = 1e-3;
    let rate = (mixed(p + h).0 - mixed(p - h).0) / (2.0 * h);
    let (mean, sd) = mixed(p);
    (mean, rate, sd)
}

impl Controller {
    /// Per leg, whether its lift gate is shut: the QP still loads the paw, or the paws that stay don't hold
    /// the XcoM (the trunk now, not delayed). `step` holds a lift the clock makes while it is shut, for at
    /// most `hold_max_s`; the other legs' clocks run on.
    fn lift_shut(&self, s: &[SegmentState], load: [f32; 4]) -> [bool; 4] {
        let set = self.settings;
        let Some(now) = self.trunks.back() else {
            return [false; 4];
        };
        if set.lift_fz_bw <= 0.0 {
            return [false; 4];
        }
        let body = &*BODY;
        let mg = body.total_mass * G;
        let xcom = (now.com + now.com_vel * (self.height_ref / G).sqrt()).xz();
        std::array::from_fn(|leg| {
            let stays: Vec<Vec2> = (0..4)
                .filter(|&l| {
                    l != leg && self.clock.stance(l) && load[l] > CONTACT_BW && self.last_support[l] >= 1.0
                })
                .map(|l| contact_point(body, s, l).xz())
                .collect();
            self.last_fz[leg] > set.lift_fz_bw * mg || !inside(&stays, xcom)
        })
    }

    pub fn new(settings: Settings) -> Self {
        let body = &*BODY;
        let standing = body.standing_angles();
        let st = reference::posed(body, &standing);
        // The legs at the reference walk's mean stance angles, standing: the height and pitch the joint
        // reference implies, so the virtual forces don't fight it.
        let walk = reference::get(Gait::Walk);
        let base = reference::measured(&st);
        let mut angles = standing.clone();
        for leg in 0..4 {
            let d = walk.duty[usize::from(LEGS[leg].1 == Limb::Hind)];
            for (k, j) in Joint::of(leg).iter().enumerate() {
                let c = walk.curve(*j);
                let n = 20;
                let mean = (0..n)
                    .map(|i| c.at(d * (i as f32 + 0.5) / n as f32).0)
                    .sum::<f32>()
                    / n as f32;
                angles[j.segment(body, leg)] += (mean - base[leg][k]) / SLOPES[leg][k];
            }
        }
        let posed = reference::posed(body, &angles);
        let (com, _) = centre_of_mass(body, &posed);
        let paws: Vec<Vec3> = (0..4).map(|l| contact_point(body, &posed, l)).collect();
        let fore_y = (paws[0].y + paws[1].y) / 2.0;
        let hind_y = (paws[2].y + paws[3].y) / 2.0;
        let fore_z = (paws[0].z + paws[1].z) / 2.0;
        let hind_z = (paws[2].z + paws[3].z) / 2.0;
        // The trunk tips nose-up by the slope between the fore and hind paws when both stand on the ground.
        let tilt = (fore_y - hind_y).atan2(hind_z - fore_z);
        let pitch_ref = trunk_pitch(body, &posed) - tilt;
        let height_ref = com.y - (fore_y + hind_y) / 2.0;

        // The step width: the turn of each ab/adduction hinge that brings its paw from the standing track
        // to the walking step width, about its hinge, at the paw's reach below it.
        let reference = CatReference::get();
        let width_turn = std::array::from_fn(|leg| {
            let (_, limb, _) = LEGS[leg];
            let (track, width) = match limb {
                Limb::Fore => (
                    reference.value("body.paw_track_width_stance_m.fore") as f32,
                    settings.step_width_m[0],
                ),
                Limb::Hind => (
                    reference.value("body.paw_track_width_stance_m.hind") as f32,
                    settings.step_width_m[1],
                ),
            };
            let reach = (st[abduction(body, leg)].pos.y - contact_point(body, &st, leg).y).max(0.05);
            (width - track) / 2.0 / reach
        });

        let com0 = body.com();
        let pose = body.pose(&standing);
        let roll_inertia: f32 = body
            .segments
            .iter()
            .zip(&pose)
            .map(|(seg, (at, rot))| {
                let r = *at + *rot * (seg.com - seg.origin) - com0;
                let rm = Mat3::from_quat(*rot);
                (rm * seg.inertia * rm.transpose()).z_axis.z + seg.mass * (r.x * r.x + r.y * r.y)
            })
            .sum();
        Self {
            settings,
            clock: Clock::default(),
            trunks: VecDeque::new(),
            qp: qp::Solver::default(),
            standing,
            height_ref,
            pitch_ref,
            pitch_inertia: pitch_inertia() + body.total_mass * height_ref * height_ref,
            roll_inertia: roll_inertia + body.total_mass * height_ref * height_ref,
            width_turn,
            walking_s: 0.0,
            shifting_s: 0.0,
            last_fz: [0.0; 4],
            held_s: [0.0; 4],
            last_support: [1.0; 4],
            touchdown: [None; 4],
        }
    }

    /// One control step on state `s` with paw loads `load` (BW), towards speed `v_star` along `heading`.
    pub fn step(
        &mut self,
        s: &[SegmentState],
        load: [f32; 4],
        v_star: f32,
        heading_yaw: f32,
    ) -> (Vec<Option<Command>>, Decision) {
        let body = &*BODY;
        let set = self.settings;
        let dt = 1.0 / PHYSICS_HZ as f32;
        let m = body.total_mass;
        // The start: asked to move, the COM first shifts onto the tripod that stays when the left hind
        // lifts (`PRESHIFT_S`), then the clock runs.
        let shifting = !self.clock.started() && v_star > 0.0 && self.shifting_s < PRESHIFT_S;
        if shifting {
            self.shifting_s += dt;
        } else {
            let shut = self.lift_shut(s, load);
            let before: [f64; 4] = std::array::from_fn(|l| self.clock.phase(l));
            let was: [bool; 4] = std::array::from_fn(|l| self.clock.started() && self.clock.stance(l));
            self.clock.step(f64::from(dt), f64::from(v_star));
            for leg in 0..4 {
                let lifting = was[leg] && !self.clock.stance(leg);
                if lifting && shut[leg] && self.held_s[leg] < set.hold_max_s {
                    self.clock.hold(leg, before[leg]);
                    self.held_s[leg] += dt;
                } else {
                    self.held_s[leg] = 0.0;
                }
            }
        }
        if self.clock.started() {
            self.walking_s += dt;
        }
        let timing = self.clock.timing();
        let trot = self.clock.trot_share();
        // The stride the asked speed takes at the clock's period.
        let stride_m = v_star.max(0.0) * timing.period_s as f32;
        let (com, com_vel) = centre_of_mass(body, s);

        // The trunk, delayed.
        let f = s[REAR].rot * Vec3::NEG_Z;
        let yaw = (-f.x).atan2(-f.z);
        let forward = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let right = forward.cross(Vec3::Y);
        let (m_r, m_f) = (body.segments[REAR].mass, body.segments[FRONT].mass);
        let ang = (s[REAR].ang * m_r + s[FRONT].ang * m_f) / (m_r + m_f);
        let up = (s[REAR].rot * Vec3::Y + s[FRONT].rot * Vec3::Y) * 0.5;
        let (now_pitch, now_roll) = (trunk_pitch(body, s), up.dot(right).atan2(up.y));
        // Pitch and roll rates from the angles' change over `Settings::rate_s`.
        let back = ((self.settings.rate_s * PHYSICS_HZ as f32).round() as usize).min(self.trunks.len());
        let rate = |now: f32, of: fn(&Trunk) -> f32| match back {
            0 => 0.0,
            k => (now - of(&self.trunks[self.trunks.len() - k])) / (k as f32 * dt),
        };
        let (pitch_rate, roll_rate) = (rate(now_pitch, |t| t.pitch), rate(now_roll, |t| t.roll));
        self.trunks.push_back(Trunk {
            com,
            com_vel,
            pitch: now_pitch,
            pitch_rate,
            roll: now_roll,
            roll_rate,
            yaw,
            yaw_rate: ang.y,
        });
        let delay = (POSTURAL_DELAY_S * PHYSICS_HZ as f32).round() as usize;
        while self.trunks.len() > delay + 1 {
            self.trunks.pop_front();
        }
        let trunk = self.trunks[0];
        // Lateral place and roll: the spinal stretch-reflex path, `REFLEX_DELAY_S` old.
        let reflex_steps = (REFLEX_DELAY_S * PHYSICS_HZ as f32).round() as usize;
        let reflex = self.trunks[self.trunks.len().saturating_sub(1 + reflex_steps)];

        // Each leg's phase and the reference's targets.
        let measured = reference::measured(s);
        let walking = self.clock.started();
        // The first stride blends from standing into the reference.
        let blend = ((self.walking_s + set.blend_early * self.shifting_s) / timing.period_s as f32)
            .clamp(0.0, 1.0);
        let mut decision = Decision {
            reference: vec![0.0; body.segments.len()],
            ..Default::default()
        };
        let mut target = self.standing.clone();
        let mut rate = vec![0.0; body.segments.len()];
        for leg in 0..4 {
            let p = self.clock.phase(leg) as f32;
            let d = self.clock.duty(leg) as f32;
            decision.stance[leg] = self.clock.stance(leg);
            decision.phase[leg] = p;
            for (k, j) in Joint::of(leg).iter().enumerate() {
                let seg = j.segment(body, leg);
                let (theta, _) = hinge_angle(body, s, seg);
                let slope = SLOPES[leg][k];
                let (deg, deg_per_cycle, sd) = reference_at(leg, *j, p, d, trot, stride_m);
                decision.measured[leg][k] = measured[leg][k];
                decision.band[leg][k] = (deg, sd);
                let tracked = theta + (deg - measured[leg][k]) / slope;
                decision.reference[seg] = tracked;
                if walking {
                    target[seg] = self.standing[seg] + (tracked - self.standing[seg]) * blend;
                    rate[seg] =
                        deg_per_cycle / slope / timing.period_s as f32 * blend;
                }
            }
            let ab = abduction(body, leg);
            target[ab] = self.standing[ab] + self.width_turn[leg] * if walking { blend } else { 0.0 };
            decision.reference[ab] = self.standing[ab] + self.width_turn[leg];
        }

        // Virtual forces (Coros §5.3): the wrench the trunk wants, gravity included.
        let contact: [bool; 4] = std::array::from_fn(|l| load[l] > CONTACT_BW);
        let stance: Vec<usize> = (0..4).filter(|l| decision.stance[*l] && contact[*l]).collect();
        let paw_ground = if stance.is_empty() {
            (0..4).map(|l| contact_point(body, s, l).y).sum::<f32>() / 4.0
        } else {
            stance.iter().map(|l| contact_point(body, s, *l).y).sum::<f32>() / stance.len() as f32
        };
        let pd = |hz: f32, zeta: f32, error: f32, rate_error: f32| {
            let w = TAU * hz;
            w * w * error + 2.0 * zeta * w * rate_error
        };
        let height = trunk.com.y - paw_ground;
        let f_height = m
            * (G + pd(
                set.height_hz,
                set.height_zeta,
                self.height_ref - height,
                -trunk.com_vel.y,
            ));
        let heading = forward;
        let speed = trunk.com_vel.dot(heading);
        // No forward drive before the first lift: driven while every paw is planted, the trunk leans the
        // COM onto the fores (the static fore share went 0.54 → 0.75 over the preshift).
        let push = if walking {
            m * G * set.drive_p * (v_star - speed)
        } else {
            0.0
        };
        // The support the COM is held over (Coros §5.3): the stance paws' centroid, each paw's weight
        // fading to 0 over the last `LIFT_FADE` of its stance, so the COM moves onto the paws that stay
        // before a paw lifts.
        let (sum, total) = stance.iter().fold((Vec3::ZERO, 0.0), |(sum, total), &l| {
            let left = if walking {
                1.0 - self.clock.phase(l) as f32 / self.clock.duty(l) as f32
            } else {
                1.0
            };
            let w = if shifting && l == FIRST_LIFT {
                1.0 - self.shifting_s / PRESHIFT_S
            } else {
                (left / LIFT_FADE).clamp(0.0, 1.0)
            };
            (sum + contact_point(body, s, l) * w, total + w)
        });
        let support = if total > 1e-3 { sum / total } else { reflex.com };
        // The sway goes `sway` of the way from the stance paws' plain centroid to the faded one: the whole
        // way puts the COM a third of the track toward the tripod's pair and unloads its lone paw.
        let plain = if stance.is_empty() {
            reflex.com
        } else {
            stance.iter().map(|&l| contact_point(body, s, l)).sum::<Vec3>() / stance.len() as f32
        };
        let support = plain + (support - plain) * set.sway;
        let lateral = m
            * pd(
                set.lateral_hz,
                set.lateral_zeta,
                (support - reflex.com).dot(right),
                -reflex.com_vel.dot(right),
            );
        // In the preshift the COM is held fore-aft over the support too, with the lateral loop's gains.
        let hold_along = if shifting && set.preshift_along > 0.0 {
            m * pd(
                set.lateral_hz,
                set.lateral_zeta,
                (support - reflex.com).dot(heading),
                -reflex.com_vel.dot(heading),
            )
        } else {
            0.0
        };
        // The trunk's pitch about its stride mean (the reference's, phased on the left hind's touchdown).
        let pitch_wave = {
            let r = reference::get(Gait::Walk);
            let p = self.clock.phase(2) as f32;
            if walking {
                r.trunk_pitch.at(p).0.to_radians() * blend
            } else {
                0.0
            }
        };
        let m_pitch = self.pitch_inertia
            * pd(
                set.pitch_hz,
                set.pitch_zeta,
                self.pitch_ref + pitch_wave - trunk.pitch,
                -trunk.pitch_rate,
            );
        // + lifts the right side: the dorsal side held up.
        let m_roll = self.roll_inertia * pd(set.roll_hz, set.roll_zeta, reflex.roll, reflex.roll_rate);
        let yaw_err = (heading_yaw - trunk.yaw + PI).rem_euclid(TAU) - PI;
        let m_yaw = self.pitch_inertia * pd(set.yaw_hz, 1.0, yaw_err, -trunk.yaw_rate);

        decision.moments = [m_pitch, m_roll, m_yaw];
        // The extrapolated COM (XcoM), on the reflex path.
        let xcom = reflex.com + reflex.com_vel * (self.height_ref / G).sqrt();
        let mut paws: [Option<qp::Paw>; 4] = Default::default();
        for &leg in &stance {
            let at = contact_point(body, s, leg);
            let (p, d) = (self.clock.phase(leg), self.clock.duty(leg));
            let left = if walking { 1.0 - p / d } else { 1.0 };
            // The lift ramp sheds the paw only when the paws that stay hold the XcoM; otherwise the QP keeps
            // it loaded (the walk's common-cause review, fix 1).
            let stays: Vec<Vec2> = stance
                .iter()
                .filter(|l| **l != leg)
                .map(|l| contact_point(body, s, *l).xz())
                .collect();
            let held = inside(&stays, xcom.xz());
            // A lift its gate holds keeps its full weight: never ramp a waiting lift (the walk's
            // common-cause review, fix 1).
            let waiting = self.held_s[leg] > 0.0;
            let support = if left < C_RAMP
                && !waiting
                && (held
                    || (set.ramp_always > 0.0
                        && stays.len() >= 3
                        && stance.iter().all(|&l| l == leg || self.last_support[l] >= 1.0)))
            {
                C_FLOOR + (1.0 - C_FLOOR) * left / C_RAMP
            } else {
                1.0
            } as f32;
            decision.support[leg] = support;
            let hinges = body.legs[leg]
                .iter()
                .map(|&seg| {
                    let group = body.segments[seg].hinge.expect("hinge").group;
                    let (theta, w) = hinge_angle(body, s, seg);
                    let g_j = weight(body, s, seg);
                    let (bound_plus, bound_minus) = qp::bounds(
                        muscle::cap(group, 1.0, theta, w),
                        muscle::cap(group, -1.0, theta, w),
                        g_j,
                    );
                    qp::Hinge {
                        lever: -column(body, s, seg, at),
                        cap_plus: muscle::cap(group, 1.0, theta, 0.0),
                        cap_minus: muscle::cap(group, -1.0, theta, 0.0),
                        bound_plus,
                        bound_minus,
                    }
                })
                .collect();
            paws[leg] = Some(qp::Paw {
                contact: at,
                hinges,
                support,
            });
        }
        let girdle = |l: usize| s[body.girdle(l)].pos;
        let girdles_m = ((girdle(0) + girdle(1)) / 2.0 - (girdle(2) + girdle(3)) / 2.0).length();
        decision.asked = [
            right * lateral + Vec3::Y * f_height + heading * (push + hold_along),
            right * m_pitch - heading * m_roll + Vec3::Y * m_yaw,
        ];
        let half_track = (stance
            .iter()
            .map(|&l| (contact_point(body, s, l) - com).dot(right).abs())
            .sum::<f32>()
            / stance.len().max(1) as f32)
            .max(0.02);
        let fz_min: [f32; 4] = std::array::from_fn(|l| match &paws[l] {
            Some(p) if p.support >= 1.0 => set.fz_min_bw * m * G,
            _ => 0.0,
        });
        decision.held = self.held_s.iter().any(|h| *h > 0.0);
        decision.qp = self.qp.solve(&qp::Problem {
            com,
            force: decision.asked[0],
            moment: decision.asked[1],
            weight: m * G,
            girdles_m,
            // Each axis's own lever (the common-cause review, fix 2): pitch the half girdle separation,
            // roll the half-track.
            pitch_m: girdles_m / 2.0,
            roll_m: half_track,
            friction: crate::physcat::FRICTION,
            right,
            heading,
            paws,
            fz_min,
        });
        self.last_support = std::array::from_fn(|l| {
            if decision.stance[l] && contact[l] {
                decision.support[l]
            } else {
                0.0
            }
        });
        self.last_fz = std::array::from_fn(|l| decision.qp.forces[l].dot(Vec3::Y));

        // Swing placement (Coros §5.2): the IPM offset of the COM velocity's error, eased in over the swing.
        let h = self.height_ref;
        let ipm = |dv: f32| dv * (h / G + dv * dv / (4.0 * G * G)).sqrt();
        let v_err = trunk.com_vel.with_y(0.0) - heading * v_star;
        let step_to = heading * ipm(v_err.dot(heading)) + right * ipm(v_err.dot(right));
        let step_to = step_to * set.placement;

        // The trunk's planned pose against now (stance IK): COM height, pitch on the reference, roll level,
        // and the COM moved sideways over the support (Coros §5.3's COM over the support, here kinematic).
        // `plan_back` turns a world point by the inverse of the turn from now to the plan, about the COM.
        let plan_dh = set.ik_plan * (self.height_ref - (com.y - paw_ground)).clamp(-PLAN_DH_M, PLAN_DH_M);
        let plan_pitch = set.ik_plan * (self.pitch_ref + pitch_wave - now_pitch).clamp(-PLAN_RAD, PLAN_RAD);
        let plan_roll = set.ik_plan * (-now_roll).clamp(-PLAN_RAD, PLAN_RAD);
        let plan_side = set.ik_shift * (support - com).dot(right).clamp(-PLAN_DH_M, PLAN_DH_M);
        let plan_move = Vec3::Y * plan_dh + right * plan_side;
        let plan_back = (Quat::from_axis_angle(right, plan_pitch)
            * Quat::from_axis_angle(forward, plan_roll))
        .inverse();

        let mut out: Vec<Option<Command>> = vec![None; body.segments.len()];
        let command = |seg: usize, stiff: f32, theta_eq: f32, theta_dot_ref: f32| {
            let k = stiff * strength(body, seg);
            Command {
                k,
                c: k * set.damping_s,
                theta_eq,
                theta_dot_ref,
            }
        };
        for leg in 0..4 {
            let segs = &body.legs[leg];
            let at = contact_point(body, s, leg);
            if !decision.stance[leg] || !contact[leg] {
                self.touchdown[leg] = None;
            }
            if decision.stance[leg] {
                // Stance (Coros §5.3): the PD holds the angles that keep the paw where it touched down with
                // the trunk at its planned pose, the reference posture filling the leg's null space; the
                // QP's paw force through Jᵀ and the limb's own weight on top.
                let force = decision.qp.forces[leg];
                // A stance paw still in the air reaches, fully, for just under the ground beneath it.
                let e = if contact[leg] {
                    let td = *self.touchdown[leg].get_or_insert(at);
                    let goal = com + plan_back.mul_vec3(td - com - plan_move);
                    (goal - at).clamp_length_max(IK_STEP_M) * set.ik_hold
                } else {
                    Vec3::Y * (paw_ground - REACH_SINK_M - at.y).clamp(-IK_STEP_M, 0.0)
                };
                let cols: Vec<Vec3> = segs.iter().map(|&seg| column(body, s, seg, at)).collect();
                let jjt = cols.iter().fold(Mat3::IDENTITY * IK_REG, |a, c| {
                    a + Mat3::from_cols(*c * c.x, *c * c.y, *c * c.z)
                });
                let inv = jjt.inverse();
                let theta: Vec<f32> = segs.iter().map(|&seg| hinge_angle(body, s, seg).0).collect();
                let post: Vec<f32> = segs.iter().zip(&theta).map(|(&seg, t)| target[seg] - t).collect();
                let j_post = cols.iter().zip(&post).map(|(c, d)| *c * *d).sum::<Vec3>();
                let pull = inv * (e - j_post);
                let slide = inv * (-heading * v_star * if walking { blend } else { 0.0 });
                for (k, &seg) in segs.iter().enumerate() {
                    let goal = theta[k] + post[k] + cols[k].dot(pull);
                    let mut cmd = command(seg, set.stance_stiffness, goal, cols[k].dot(slide));
                    let tau = -cols[k].dot(force) + weight(body, s, seg);
                    cmd.theta_eq += tau / cmd.k;
                    out[seg] = Some(cmd);
                }
                continue;
            }
            let (left_s, progress) = self.clock.swing(leg);
            let ease = {
                let x = progress as f32;
                x * x * (3.0 - 2.0 * x)
            };
            // Fore–aft: the least-norm turn of the pitch hinges that moves the paw along the heading, its
            // height held.
            let ab = abduction(body, leg);
            let pitch: Vec<usize> = segs.iter().copied().filter(|i| *i != ab).collect();
            let cols: Vec<Vec2> = pitch
                .iter()
                .map(|&i| {
                    let c = column(body, s, i, at);
                    Vec2::new(c.dot(heading), c.y)
                })
                .collect();
            let gram = cols
                .iter()
                .fold(Mat2::ZERO, |a, c| a + Mat2::from_cols(*c * c.x, *c * c.y));
            let want = Vec2::new(step_to.dot(heading) * ease, 0.0);
            if gram.determinant().abs() > 1e-12 {
                let y = gram.inverse() * want;
                for (&i, c) in pitch.iter().zip(&cols) {
                    target[i] += c.dot(y);
                }
            }
            // Sideways: the ab/adduction hinge, + moving the paw out.
            let out_dir = match LEGS[leg].2 {
                Side::Left => -right,
                Side::Right => right,
            };
            let reach = (s[ab].pos.y - at.y).max(0.05);
            target[ab] += step_to.dot(out_dir) * ease / reach;
            let (proximal, distal) = match LEGS[leg].1 {
                Limb::Fore => (segs[2], segs[3]),
                Limb::Hind => (segs[1], segs[3]),
            };
            for &seg in segs {
                let active = (seg == proximal && (left_s as f32) < PREACTIVATION_S[0])
                    || (seg == distal && (left_s as f32) < PREACTIVATION_S[1]);
                let stiff = if active {
                    set.stance_stiffness
                } else {
                    set.swing_stiffness
                };
                let mut cmd = command(seg, stiff, target[seg], rate[seg]);
                cmd.theta_eq += weight(body, s, seg) / cmd.k;
                out[seg] = Some(cmd);
            }
        }

        // Lumbar: the standing posture held against what bears on the front half.
        let a = s[REAR].rot * body.segments[FRONT].hinge.expect("lumbar").axis;
        let at = s[FRONT].pos;
        let mut moment = Vec3::ZERO;
        for (i, seg) in body.segments.iter().enumerate() {
            if descends(body, i, FRONT) {
                moment += (world(body, s, i, seg.com) - at).cross(Vec3::NEG_Y * seg.mass * G);
            }
        }
        for leg in 0..4 {
            if LEGS[leg].1 == Limb::Fore {
                moment += (contact_point(body, s, leg) - at).cross(decision.qp.forces[leg]);
            }
        }
        let mut lumbar = command(FRONT, set.stance_stiffness, self.standing[FRONT], 0.0);
        lumbar.theta_eq += -a.dot(moment) / lumbar.k;
        out[FRONT] = Some(lumbar);
        (out, decision)
    }

    /// The COM height over the paws the joint reference implies, m.
    pub fn height_ref(&self) -> f32 {
        self.height_ref
    }
}
