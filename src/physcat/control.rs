//! The controller (design §3–§5, coupling amendment §2–§3): the spinal network (`spinal`) owns each leg's
//! rhythm; stance virtual forces are shared over the stance paws by the effort QP; swing legs are aimed by
//! foot placement through closed-form IK. Its outputs are hinge commands (`muscle::Command`); avian does
//! the rest.
//!
//! - **Network** (amendment §2.4–§2.6): Danner 2017 at 1 ms steps. Each leg's paw load n̂ (contact normal
//!   force per body weight through a `LOAD_TAU_S` filter) inhibits its flexor and excites its extensor
//!   centre, and its hip (fore: shoulder) extension excites its flexor centre, 20 ms late (`Spinal`). The
//!   drive is α = α_ff(v*), open loop: 0.02 standing, linear between the four knots (`Gains::alpha`),
//!   capped at `ALPHA_CAP`. The controller never writes network state.
//! - **Leg states** (§2.5): F while the flexor centre is active (f(V_F) ≥ 0.1); then E1 until the paw
//!   touches; then stance until the next F.
//! - **Stance** (§3.1): from state 50 ms old, the postural loops want a wrench on the body: centre-of-mass
//!   height, lateral force, trunk pitch and roll moments, yaw-rate damping (no yaw position: heading
//!   belongs to placement) and one fore–aft term F_x* = m·(K_v·(v* − v) + K_x·∫(v* − v)), the only owner of
//!   fore–aft motion (standing, its integral holds position). The effort QP (`qp`, §3.2) shares it over the
//!   paws on the ground, each weighted by its support cᵢ = clamp(f(V_E)/0.15, 0.05, 1). A stance leg follows
//!   its paw: its set-point is its own posture plus (Jᵀ·(−F) + its segments' weight)/k, so it holds no
//!   posture of its own (an IK posture there pushed fore–aft against F_x*) and the hip extends as the trunk
//!   passes over the paw.
//! - **Swing** (F): the paw moves from where it lifted to the placement target (design §4, Kim et al. 2019:
//!   the girdle, plus half the leg's last stance time's travel, the capture term and the heading term) on
//!   a sine arc over s = (t − t_F,on)/T̂_F, clamped at 1, T̂_F the leg's last flexion. Before the predicted
//!   end of F the extensors preactivate (`PREACTIVATION_S`). **E1**: the leg reaches for the target at the
//!   stance stiffness until contact.
//!
//! Stiffness and damping scale with each hinge's strength, so one gain sets every hinge's co-activation.

use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use super::PHYSICS_HZ;
use super::body::{BODY, Body, FRONT, REAR};
use super::muscle::{self, Command};
use super::qp;
use super::spinal::{self, Spinal, Weights};
use crate::reference::CatReference;
use crate::telemetry::joints::{LEGS, Limb};

const G: f32 = 9.81;
/// The paw-load afferent's filter time constant τ_n, s (amendment §2.8 A [E]; within the 20 ms budget).
pub const LOAD_TAU_S: f32 = 0.010;
/// The support weight cᵢ = clamp(f(V_E)/`EXTENSOR_FULL`, `SUPPORT_FLOOR`, 1) (amendment §3.2): f(V_E) sits
/// near 0.15 through stance and at 0 in flexion.
const EXTENSOR_FULL: f64 = 0.15;
const SUPPORT_FLOOR: f32 = 0.05;
/// α standing (v* = 0), the model's floor (amendment §2.6), and the knots' speeds, m/s [E].
pub const ALPHA_STAND: f64 = 0.02;
pub const ALPHA_KNOTS_MPS: [f32; 4] = [0.3, 0.6, 1.5, 3.0];
/// The highest α commanded (amendment §2.8 B5, measured on this body).
pub const ALPHA_CAP: f64 = 0.4;
/// The network's sensory weights (amendment §2.8 B4): w_L 10 until calibration, the w_L that stood on the
/// physics body before P0.
pub const WEIGHTS: Weights = Weights {
    w_l: 10.0,
    ..Weights::UNCALIBRATED
};
/// The network's noise seed (amendment §2.7: fixed per scene).
pub const SPINAL_SEED: u64 = 1;
/// The network settles this long at α 0.02 and standing loads before the scene starts, s.
const SPINAL_SETTLE_S: f64 = 1.0;
/// Postural (trunk) delay, s (design §3). The spinal delay is the network's (`spinal::DELAY_STEPS`).
pub const POSTURAL_DELAY_S: f32 = 0.050;
/// The most co-activation stiffness a hinge can have, per rad, as a share of its isometric strength [E]:
/// full strength over 0.1 rad. More is a rigid statue, not a muscle.
pub const MAX_STIFFNESS_PER_RAD: f32 = 10.0;
/// Where a swing aims the paw's lowest point, below the ground, m [E]: so a late paw still meets it.
const TOUCHDOWN_SINK_M: f32 = 0.005;
/// Extensor preactivation before the predicted end of flexion, s (design §3, [D]): the proximal flexion
/// hinge (hip, and the shoulder alike) about 20 ms, the distal one (ankle, and the elbow alike) 60–80 ms.
pub const PREACTIVATION_S: [f32; 2] = [0.020, 0.070];

/// The controller's gains: what the optimiser tunes (`assets/tuning/physcat_gains.ron`). Never here: the
/// network's weights and drives, κ, w_L, w_H, the α cap, delays and caps (amendment §6.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gains {
    /// α_ff at `ALPHA_KNOTS_MPS` (made monotone, capped at `ALPHA_CAP`).
    pub alpha: [f32; 4],
    /// The fore–aft term: K_v per m/s of speed error (1/s), K_x per m of its integral (1/s²).
    pub speed_p: f32,
    pub speed_i: f32,
    /// Stance co-activation: stiffness as a share of the hinge's isometric strength, per rad.
    pub stance_stiffness: f32,
    /// Swing stiffness, the same way.
    pub swing_stiffness: f32,
    /// Damping time constants, s: c = k·τ.
    pub stance_damping_s: f32,
    pub swing_damping_s: f32,
    /// Height virtual force: natural frequency (Hz) and damping ratio of the centre of mass on it.
    pub height_hz: f32,
    pub height_zeta: f32,
    /// Pitch virtual force, the same way for trunk pitch.
    pub pitch_hz: f32,
    pub pitch_zeta: f32,
    /// Roll virtual moment, the same way for trunk roll (dorsal side up, Deliagina et al. 2006).
    pub roll_hz: f32,
    pub roll_zeta: f32,
    /// Lateral virtual force, the same way for the centre of mass over the stance paws.
    pub lateral_hz: f32,
    pub lateral_zeta: f32,
    /// Placement: share of the capture-point offset √(h/g)·(v − v*) stepped to.
    pub capture: f32,
    /// Heading gain K_ψ, 1/s.
    pub heading: f32,
    /// Swing apex over the ground, m.
    pub clearance_m: f32,
}

impl Default for Gains {
    /// The optimiser's starting point (each value an estimate it moves).
    fn default() -> Self {
        Self {
            alpha: [0.02, 0.05, 0.2, 0.4],
            speed_p: 10.0,
            speed_i: 5.0,
            stance_stiffness: 3.0,
            swing_stiffness: 0.3,
            stance_damping_s: 0.01,
            swing_damping_s: 0.01,
            height_hz: 1.0,
            height_zeta: 1.0,
            pitch_hz: 1.0,
            pitch_zeta: 1.0,
            roll_hz: 1.0,
            roll_zeta: 1.0,
            lateral_hz: 1.0,
            lateral_zeta: 1.0,
            capture: 1.0,
            heading: 2.0,
            clearance_m: 0.03,
        }
    }
}

impl Gains {
    /// The number of gains (amendment §6.1: 20 − σ̂, ω_min, ω_D + 4 α knots; the drive PI's two are K_v
    /// and K_x; yaw-rate damping rides on the pitch loop, so no K_ψ̇).
    pub const COUNT: usize = 21;

    /// The gains a cat could have: co-activation stiffness within `MAX_STIFFNESS_PER_RAD`.
    pub fn feasible(&self) -> bool {
        self.stance_stiffness <= MAX_STIFFNESS_PER_RAD
            && self.swing_stiffness <= MAX_STIFFNESS_PER_RAD
    }

    /// α_ff(v*) (amendment §2.6): `ALPHA_STAND` at 0, linear between the knots (each at least the one
    /// before), held past the last, at most `cap`.
    pub fn alpha_ff(&self, speed: f32, cap: f64) -> f64 {
        let v = speed.abs();
        let mut knots = [(0.0, ALPHA_STAND as f32); 5];
        for i in 0..4 {
            knots[i + 1] = (ALPHA_KNOTS_MPS[i], self.alpha[i].max(knots[i].1));
        }
        let a = match knots.iter().position(|(at, _)| *at > v) {
            None => knots[4].1,
            Some(i) => {
                let ((v0, a0), (v1, a1)) = (knots[i - 1], knots[i]);
                a0 + (a1 - a0) * (v - v0) / (v1 - v0)
            }
        };
        f64::from(a).min(cap)
    }
}

/// A leg's state, read from the network and the contacts (amendment §2.5).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LegState {
    /// The flexor centre is active: swing.
    Flexion,
    /// Flexion has ended and the paw is airborne: extending to search.
    Search,
    /// The paw is on the ground outside flexion.
    #[default]
    Stance,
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

/// Everything sensed in one step.
#[derive(Debug, Clone, Default)]
pub struct Sensed {
    pub segments: Vec<SegmentState>,
    /// Normal paw load per leg, per body weight.
    pub load: [f32; 4],
}

/// Trunk state the postural loops use.
#[derive(Debug, Clone, Copy, Default)]
struct Trunk {
    com: Vec3,
    com_vel: Vec3,
    pitch: f32,
    pitch_rate: f32,
    /// Roll: the dorsal axis's tilt to the right, rad, and its rate.
    roll: f32,
    roll_rate: f32,
    yaw: f32,
    yaw_rate: f32,
}

/// The balance state of one step, kept for measurement: the capture point and the base of support
/// across the heading, m, from the delayed trunk state.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Balance {
    /// Centre of mass and capture point ξ across the heading.
    pub com: f32,
    pub xi: f32,
    /// The stance paws' span across the heading, if any paw is in stance.
    pub base: Option<(f32, f32)>,
}

/// The controller's memory.
#[derive(Debug, Clone)]
pub struct Controller {
    pub gains: Gains,
    /// The spinal network, and the α cap this controller commands under.
    pub spinal: Spinal,
    pub alpha_cap: f64,
    /// A drive held whatever the intent (calibration only, amendment §2.8 B); `None` is α_ff(v*).
    pub fixed_alpha: Option<f64>,
    /// Cat time, s, and the network's time still to step.
    time: f64,
    spinal_due: f64,
    /// This step's α, each leg's filtered paw load n̂ (BW), hip signal (0–1) and state.
    pub alpha: f64,
    pub load: [f32; 4],
    pub hip: [f32; 4],
    pub state: [LegState; 4],
    /// Each leg's last flexion onset and stance onset, s, and its last flexion T̂_F and stance T̂_st, s.
    flexion_on: [f64; 4],
    stance_on: [f64; 4],
    flexion_s: [Option<f32>; 4],
    stance_s: [Option<f32>; 4],
    /// Each swing's start: the paw centre where it lifted.
    lift: [Vec3; 4],
    trunks: VecDeque<Trunk>,
    speed_integral: f32,
    /// Standing centre-of-mass height over the paws, m.
    pub standing_height: f32,
    /// The hip signal's angles (amendment §2.4): the girdle-to-paw line from vertical, standing and with
    /// the paw `paw_liftoff_behind_hip_m` behind the girdle, rad.
    hip_rest: [f32; 4],
    hip_limit: [f32; 4],
    /// `Body::standing_paws`, kept.
    standing_paws: [Vec3; 4],
    /// The roll moment's inertia: body mass at the standing paws' mean square half-track, kg·m².
    roll_inertia: f32,
    /// This step's balance state.
    pub balance: Balance,
    /// The effort QP's warm start and cap counter, and this step's solution.
    pub qp: qp::Solver,
    pub forces: qp::Solution,
}

/// The scene's wish (design §6): target speed along the heading and the heading.
#[derive(Debug, Clone, Copy, Default)]
pub struct Intent {
    pub speed: f32,
    pub heading: f32,
}

fn steps(seconds: f32) -> usize {
    (seconds * PHYSICS_HZ as f32).round() as usize
}

/// World position of `local` (rest root space) on segment `i`.
fn world(body: &Body, s: &[SegmentState], i: usize, rest: Vec3) -> Vec3 {
    s[i].pos + s[i].rot * (rest - body.segments[i].origin)
}

/// Paw sphere centre of `leg`, world.
pub fn paw_centre(body: &Body, s: &[SegmentState], leg: usize) -> (Vec3, f32) {
    let i = *body.legs[leg].last().expect("a leg");
    let (c, r) = body.segments[i].paw.expect("the last segment has the paw");
    (world(body, s, i, c), r)
}

/// Hinge angle of segment `i` from rest, rad, and its rate.
pub fn hinge_angle(body: &Body, s: &[SegmentState], i: usize) -> (f32, f32) {
    let seg = &body.segments[i];
    let (Some(h), Some(p)) = (seg.hinge, seg.parent) else {
        return (0.0, 0.0);
    };
    let rel = s[p].rot.inverse() * s[i].rot;
    let twist = Vec3::new(rel.x, rel.y, rel.z).dot(h.axis);
    let angle = 2.0 * twist.atan2(rel.w);
    let angle = (angle + PI).rem_euclid(TAU) - PI;
    let rate = (s[i].ang - s[p].ang).dot(s[p].rot * h.axis);
    (angle, rate)
}

/// Whole-body centre of mass and its velocity.
pub fn centre_of_mass(body: &Body, s: &[SegmentState]) -> (Vec3, Vec3) {
    let mut c = Vec3::ZERO;
    let mut v = Vec3::ZERO;
    for (i, seg) in body.segments.iter().enumerate() {
        c += world(body, s, i, seg.com) * seg.mass;
        v += s[i].vel * seg.mass;
    }
    (c / body.total_mass, v / body.total_mass)
}

fn yaw_of(rot: Quat) -> f32 {
    let f = rot * Vec3::NEG_Z;
    (-f.x).atan2(-f.z)
}

/// Where the girdle of `leg` is: the hip or shoulder (the leg's first hinge below the trunk).
fn girdle_point(body: &Body, leg: usize) -> usize {
    match LEGS[leg].1 {
        Limb::Fore => body.legs[leg][1],
        Limb::Hind => body.legs[leg][0],
    }
}

fn wrap(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

impl Controller {
    pub fn new(gains: Gains, standing_height: f32) -> Self {
        Self::with_network(gains, standing_height, WEIGHTS, ALPHA_CAP, SPINAL_SEED)
    }

    /// A controller on network weights `weights`, α capped at `alpha_cap`, the network noise seeded with
    /// `seed`. The network first settles at α 0.02 and standing loads.
    pub fn with_network(
        gains: Gains,
        standing_height: f32,
        weights: Weights,
        alpha_cap: f64,
        seed: u64,
    ) -> Self {
        let body = &*BODY;
        let standing = body.standing_loads().map(f64::from);
        let mut net = Spinal::new(weights, seed);
        while net.time() < SPINAL_SETTLE_S {
            net.step(ALPHA_STAND, standing, [0.0; 4]);
        }
        let pose = body.pose(&body.standing_angles());
        let paws = body.standing_paws();
        let behind = CatReference::get().value("gaits.walk.paw_liftoff_behind_hip_m") as f32;
        let mut hip_rest = [0.0; 4];
        let mut hip_limit = [0.0; 4];
        for leg in 0..4 {
            let i = *body.legs[leg].last().expect("a leg");
            let r = body.segments[i].paw.expect("paw").1;
            let girdle = pose[girdle_point(body, leg)].0;
            let paw = paws[leg] - Vec3::Y * r;
            let down = girdle.y - paw.y;
            // Standing faces −Z: behind is +Z.
            hip_rest[leg] = (paw.z - girdle.z).atan2(down);
            hip_limit[leg] = behind.atan2(down);
        }
        let (t_f, t_e) = spinal::timing(ALPHA_STAND);
        Self {
            gains,
            spinal: net,
            alpha_cap,
            fixed_alpha: None,
            time: 0.0,
            spinal_due: 0.0,
            alpha: ALPHA_STAND,
            load: body.standing_loads(),
            hip: [0.0; 4],
            state: [LegState::Stance; 4],
            flexion_on: [0.0; 4],
            stance_on: [0.0; 4],
            flexion_s: [Some(t_f as f32); 4],
            stance_s: [Some(t_e as f32); 4],
            lift: [Vec3::ZERO; 4],
            trunks: VecDeque::new(),
            speed_integral: 0.0,
            standing_height,
            hip_rest,
            hip_limit,
            standing_paws: paws,
            roll_inertia: body.total_mass * paws.iter().map(|p| p.x * p.x).sum::<f32>() / 4.0,
            balance: Balance::default(),
            qp: qp::Solver::default(),
            forces: qp::Solution::default(),
        }
    }

    pub fn in_stance(&self, leg: usize) -> bool {
        self.state[leg] == LegState::Stance
    }

    /// One step: commands for every segment's hinge (index by segment; `None` for the rear half).
    pub fn step(&mut self, sensed: &Sensed, intent: Intent) -> Vec<Option<Command>> {
        let body = &*BODY;
        let g = self.gains;
        let dt = 1.0 / PHYSICS_HZ as f32;
        let s = &sensed.segments;
        self.time += f64::from(dt);

        // Delayed trunk state.
        let (com, com_vel) = centre_of_mass(body, s);
        let axis = s[FRONT].pos - s[REAR].pos;
        let pitch = axis.y.atan2(axis.xz().length());
        let rest_axis = body.segments[FRONT].origin - body.segments[REAR].origin;
        let rest_pitch = rest_axis.y.atan2(rest_axis.xz().length());
        let yaw = yaw_of(s[REAR].rot);
        let forward = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
        // Nose up is a turn about the trunk's right.
        let pitch_rate = (s[REAR].ang + s[FRONT].ang).dot(forward.cross(Vec3::Y)) * 0.5;
        let up = (s[REAR].rot * Vec3::Y + s[FRONT].rot * Vec3::Y) * 0.5;
        self.trunks.push_back(Trunk {
            com,
            com_vel,
            pitch: pitch - rest_pitch,
            pitch_rate,
            roll: up.dot(forward.cross(Vec3::Y)).atan2(up.y),
            roll_rate: (s[REAR].ang + s[FRONT].ang).dot(forward) * 0.5,
            yaw,
            yaw_rate: (s[REAR].ang.y + s[FRONT].ang.y) * 0.5,
        });
        while self.trunks.len() > steps(POSTURAL_DELAY_S) + 1 {
            self.trunks.pop_front();
        }
        let trunk = self.trunks[0];

        let contact_of = |l: usize| {
            let (c, r) = paw_centre(body, s, l);
            c - Vec3::Y * r
        };

        // The afferents: filtered paw load, and the girdle-to-paw line's extension behind the girdle.
        let a = dt / (LOAD_TAU_S + dt);
        for leg in 0..4 {
            self.load[leg] += a * (sensed.load[leg] - self.load[leg]);
            let girdle = s[girdle_point(body, leg)].pos;
            let paw = contact_of(leg);
            let theta = (girdle - paw).dot(forward).atan2(girdle.y - paw.y);
            self.hip[leg] = ((theta - self.hip_rest[leg])
                / (self.hip_limit[leg] - self.hip_rest[leg]))
                .clamp(0.0, 1.0);
        }

        // The network, to now.
        self.alpha = self
            .fixed_alpha
            .unwrap_or_else(|| g.alpha_ff(intent.speed, self.alpha_cap));
        self.spinal_due += f64::from(dt);
        while self.spinal_due >= spinal::STEP_S * 0.5 {
            self.spinal.step(
                self.alpha,
                self.load.map(f64::from),
                self.hip.map(f64::from),
            );
            self.spinal_due -= spinal::STEP_S;
        }

        // Leg states.
        for leg in 0..4 {
            let before = self.state[leg];
            let after = if self.spinal.net.flexing(leg) {
                LegState::Flexion
            } else if sensed.load[leg] > 0.0 {
                LegState::Stance
            } else {
                LegState::Search
            };
            if after == before {
                continue;
            }
            if after == LegState::Flexion {
                self.lift[leg] = paw_centre(body, s, leg).0;
                self.flexion_on[leg] = self.time;
                if before == LegState::Stance {
                    self.stance_s[leg] = Some((self.time - self.stance_on[leg]) as f32);
                }
            }
            if before == LegState::Flexion {
                self.flexion_s[leg] = Some((self.time - self.flexion_on[leg]) as f32);
            }
            if after == LegState::Stance {
                self.stance_on[leg] = self.time;
            }
            self.state[leg] = after;
        }

        let mut out = vec![None; body.segments.len()];
        let strength = |seg: usize| {
            let h = body.segments[seg].hinge.expect("a hinge");
            let st = muscle::strength(h.group);
            0.5 * (st.plus.tau_max + st.minus.tau_max)
        };
        let command = |seg: usize, stiff: f32, damp_s: f32, theta_eq: f32| {
            let k = stiff * strength(seg);
            Command {
                k,
                c: k * damp_s,
                theta_eq,
            }
        };
        // Stance: the wanted wrench.
        let stance: Vec<usize> = (0..4).filter(|l| self.in_stance(*l)).collect();
        let paw_ground = if stance.is_empty() {
            0.0
        } else {
            stance.iter().map(|l| contact_of(*l).y).sum::<f32>() / stance.len() as f32
        };
        let m = body.total_mass;
        let wh = TAU * g.height_hz;
        let height = trunk.com.y - paw_ground;
        let f_height = m
            * (G + wh * wh * (self.standing_height - height)
                - 2.0 * g.height_zeta * wh * trunk.com_vel.y);
        let girdle_z = |hind: bool| {
            let legs: Vec<usize> = (0..4)
                .filter(|l| (LEGS[*l].1 == Limb::Hind) == hind)
                .collect();
            legs.iter()
                .map(|l| s[girdle_point(body, *l)].pos)
                .sum::<Vec3>()
                / legs.len() as f32
        };
        let heading = Vec3::new(-trunk.yaw.sin(), 0.0, -trunk.yaw.cos());
        let (fore_at, hind_at) = (girdle_z(false), girdle_z(true));
        let x_fore = (fore_at - com).dot(heading);
        let x_hind = (hind_at - com).dot(heading);
        // The trunk's pitch inertia on its girdles; yaw turns it about the same two, so its yaw-rate
        // damping takes the pitch loop's damping on that inertia.
        let trunk_inertia = m * x_fore * -x_hind;
        let wp = TAU * g.pitch_hz;
        // Nose-up moment wanted.
        let m_pitch =
            trunk_inertia * (-wp * wp * trunk.pitch - 2.0 * g.pitch_zeta * wp * trunk.pitch_rate);
        let m_yaw = -trunk_inertia * 2.0 * g.pitch_zeta * wp * trunk.yaw_rate;
        // The one fore–aft term (amendment §3.1).
        let error = intent.speed - trunk.com_vel.dot(heading);
        self.speed_integral += error * dt;
        let push = m * (g.speed_p * error + g.speed_i * self.speed_integral);
        // Lateral: the centre of mass held over the stance paws' centre.
        let right = heading.cross(Vec3::Y);
        let support = if stance.is_empty() {
            trunk.com
        } else {
            stance.iter().map(|l| contact_of(*l)).sum::<Vec3>() / stance.len() as f32
        };
        let wl = TAU * g.lateral_hz;
        let lateral = m
            * (wl * wl * (support - trunk.com).dot(right)
                - 2.0 * g.lateral_zeta * wl * trunk.com_vel.dot(right));
        // The roll moment wanted (+ lifts the right side), on the trunk's roll inertia over the standing
        // paws: the dorsal side held up.
        let wr = TAU * g.roll_hz;
        let m_roll =
            self.roll_inertia * (wr * wr * trunk.roll + 2.0 * g.roll_zeta * wr * trunk.roll_rate);

        // The effort QP over the paws on the ground, each at its support cᵢ = f(V_E) (a paw touching in
        // flexion is at the floor).
        let lever = |seg: usize, contact: Vec3| {
            let h = body.segments[seg].hinge.expect("leg hinge");
            let parent = body.segments[seg].parent.expect("leg parent");
            -(s[parent].rot * h.axis).cross(contact - s[seg].pos)
        };
        let paws = std::array::from_fn(|leg| {
            if sensed.load[leg] <= 0.0 {
                return None;
            }
            let support = (self.spinal.net.extensor(leg) / EXTENSOR_FULL) as f32;
            let contact = contact_of(leg);
            let hinges = body.legs[leg]
                .iter()
                .map(|&seg| {
                    let group = body.segments[seg].hinge.expect("leg hinge").group;
                    let theta = hinge_angle(body, s, seg).0;
                    qp::Hinge {
                        lever: lever(seg, contact),
                        cap_plus: muscle::cap(group, 1.0, theta, 0.0),
                        cap_minus: muscle::cap(group, -1.0, theta, 0.0),
                    }
                })
                .collect();
            Some(qp::Paw {
                contact,
                hinges,
                support: support.clamp(SUPPORT_FLOOR, 1.0),
            })
        });
        self.forces = self.qp.solve(&qp::Problem {
            com,
            force: right * lateral + Vec3::Y * f_height + heading * push,
            // Nose up is about the right; lifting the right side is about the tail.
            moment: right * m_pitch - heading * m_roll + Vec3::Y * m_yaw,
            weight: m * G,
            girdles_m: x_fore - x_hind,
            friction: super::FRICTION,
            right,
            heading,
            paws,
        });

        // The stance paws' span across the heading: the base of support.
        let base = stance.iter().map(|l| contact_of(*l).dot(right)).fold(
            None,
            |span: Option<(f32, f32)>, y| {
                Some(span.map_or((y, y), |(lo, hi)| (lo.min(y), hi.max(y))))
            },
        );

        // The capture point across the heading (Hof, Gazendam & Sinke 2005).
        let t_lip = (self.standing_height.max(0.05) / G).sqrt();
        let xi = (trunk.com + trunk.com_vel.with_y(0.0) * t_lip).dot(right);
        self.balance = Balance {
            com: trunk.com.dot(right),
            xi,
            base,
        };

        // The torque a leg hinge needs to hold up the segments below it (the lever's sign).
        let weight = |seg: usize| {
            let a = s[body.segments[seg].parent.expect("leg parent")].rot
                * body.segments[seg].hinge.expect("leg hinge").axis;
            let mut moment = Vec3::ZERO;
            for (i, part) in body.segments.iter().enumerate() {
                if super::body::descends(body, i, seg) {
                    moment += (world(body, s, i, part.com) - s[seg].pos)
                        .cross(Vec3::NEG_Y * part.mass * G);
                }
            }
            -a.dot(moment)
        };
        for leg in 0..4 {
            let segs = &body.legs[leg];
            let (_, r) = paw_centre(body, s, leg);
            let force = self.forces.forces[leg];
            let contact = contact_of(leg);
            match self.state[leg] {
                LegState::Stance => {
                    // The leg's own posture, so the set-point is Jᵀ F / k (and the leg's weight) alone: the QP
                    // owns height, pitch and F_x* (amendment §3.1); an IK posture here pushed fore–aft too.
                    let set = segs.iter().map(|&seg| hinge_angle(body, s, seg).0);
                    for (&seg, theta) in segs.iter().zip(set) {
                        let mut cmd = command(seg, g.stance_stiffness, g.stance_damping_s, theta);
                        cmd.theta_eq += (lever(seg, contact).dot(force) + weight(seg)) / cmd.k;
                        out[seg] = Some(cmd);
                    }
                }
                state => {
                    let s01 = match state {
                        LegState::Flexion => self.swing_progress(leg),
                        _ => 1.0,
                    };
                    let target = self.swing_target(s, leg, trunk, intent, r, s01);
                    let set = leg_ik(body, s, leg, target);
                    // Preactivation: time to the predicted end of flexion; in E1, all extensors.
                    let left = match state {
                        LegState::Flexion => {
                            self.flexion_s[leg].unwrap_or(0.0)
                                - (self.time - self.flexion_on[leg]) as f32
                        }
                        _ => 0.0,
                    };
                    let (proximal, distal) = match LEGS[leg].1 {
                        Limb::Fore => (segs[2], segs[3]),
                        Limb::Hind => (segs[1], segs[3]),
                    };
                    for (seg, theta) in segs.iter().zip(set) {
                        let active = state == LegState::Search
                            || (*seg == proximal && left < PREACTIVATION_S[0])
                            || (*seg == distal && left < PREACTIVATION_S[1]);
                        let mut cmd = if active {
                            command(*seg, g.stance_stiffness, g.stance_damping_s, theta)
                        } else {
                            command(*seg, g.swing_stiffness, g.swing_damping_s, theta)
                        };
                        // A flexing leg still on the ground bears what the QP left on it.
                        cmd.theta_eq += lever(*seg, contact).dot(force) / cmd.k;
                        out[*seg] = Some(cmd);
                    }
                }
            }
        }

        // The lumbar hinge holds the standing posture against the moment of what bears on the front half:
        // its subtree's weight and the fore paws' asked forces.
        let a = s[REAR].rot * body.segments[FRONT].hinge.expect("lumbar").axis;
        let at = s[FRONT].pos;
        let mut moment = Vec3::ZERO;
        for (i, seg) in body.segments.iter().enumerate() {
            if super::body::descends(body, i, FRONT) {
                moment += (world(body, s, i, seg.com) - at).cross(Vec3::NEG_Y * seg.mass * G);
            }
        }
        for leg in 0..4 {
            if LEGS[leg].1 == Limb::Fore {
                moment += (contact_of(leg) - at).cross(self.forces.forces[leg]);
            }
        }
        let mut lumbar = command(FRONT, g.stance_stiffness, g.stance_damping_s, 0.0);
        lumbar.theta_eq = -a.dot(moment) / lumbar.k;
        out[FRONT] = Some(lumbar);
        out
    }

    /// The swing's progress s = (t − t_F,on)/T̂_F, clamped at 1 (amendment §2.5).
    fn swing_progress(&self, leg: usize) -> f32 {
        let t_f = self.flexion_s[leg].unwrap_or_else(|| spinal::timing(self.alpha).0 as f32);
        (((self.time - self.flexion_on[leg]) as f32) / t_f.max(1e-3)).clamp(0.0, 1.0)
    }

    /// Where the swing of `leg` puts its paw centre at progress `s01`: from its lift to the placement
    /// target (design §4) on a sine arc.
    fn swing_target(
        &self,
        s: &[SegmentState],
        leg: usize,
        trunk: Trunk,
        intent: Intent,
        r: f32,
        s01: f32,
    ) -> Vec3 {
        let body = &*BODY;
        let g = self.gains;
        let girdle = girdle_point(body, leg);
        // The paw's standing place under its girdle, turned with the trunk's yaw.
        let rest_offset = self.standing_paws[leg] - body.segments[girdle].origin;
        let yaw = Quat::from_rotation_y(trunk.yaw);
        let under = s[girdle].pos + yaw * Vec3::new(rest_offset.x, 0.0, rest_offset.z);
        let h = self.standing_height.max(0.05);
        let t_lip = (h / G).sqrt();
        let v = trunk.com_vel.with_y(0.0);
        let heading = Vec3::new(-intent.heading.sin(), 0.0, -intent.heading.cos());
        let wanted = heading * intent.speed;
        let turn = g.heading * wrap(intent.heading - trunk.yaw);
        // The leg's last stance time (initially the isolated network's extension at α 0.02).
        let t_stance = self.stance_s[leg].unwrap_or(0.0);
        let target = under
            + v * (t_stance / 2.0)
            + (v - wanted) * t_lip * g.capture
            + 0.5 * t_lip * v.cross(Vec3::Y * turn);
        // Capture step (motion model §2.5): with the capture point ξ outside the base, the paw goes at or
        // beyond ξ across the heading.
        let side = heading.cross(Vec3::Y);
        let Balance { xi, base, .. } = self.balance;
        let now = target.dot(side);
        let across = match base {
            Some((_, hi)) if xi > hi => now.max(xi),
            Some((lo, _)) if xi < lo => now.min(xi),
            _ => now,
        };
        let target = (target + side * (across - now)).with_y(r - TOUCHDOWN_SINK_M);
        let ease = s01 * s01 * (3.0 - 2.0 * s01);
        let mut at = self.lift[leg].lerp(target, ease);
        at.y = self.lift[leg].y.lerp(target.y, ease) + g.clearance_m * (PI * s01).sin();
        at
    }
}

/// Hinge set-points (in `body.legs[leg]` order) that put the paw centre of `leg` at `target`: the scapula
/// and ankle held at rest, the ab/adduction from the target's side offset, and a two-link IK for the
/// rest (humerus and forearm, or femur and tibia with the tarsus).
fn leg_ik(body: &Body, s: &[SegmentState], leg: usize, target: Vec3) -> Vec<f32> {
    let segs = &body.legs[leg];
    let (carrier, upper, lower) = match LEGS[leg].1 {
        Limb::Fore => (segs[1], segs[2], segs[3]),
        Limb::Hind => (segs[0], segs[1], segs[2]),
    };
    let trunk = body.segments[carrier].parent.expect("carrier parent");
    let paw_seg = *segs.last().expect("leg");
    let (paw_rest, _) = body.segments[paw_seg].paw.expect("paw");
    let joint = body.segments[upper].origin;
    let knee = body.segments[lower].origin;
    // The target in the trunk segment's rest frame. For the fore leg the scapula is held at rest, so
    // the shoulder sits at its rest place in the front half's frame.
    let local = body.segments[trunk].origin + s[trunk].rot.inverse() * (target - s[trunk].pos);
    let d = local - joint;
    // Ab/adduction about the carrier's axis (±Z): the leg's plane through the joint tips to the target.
    let axis = body.segments[carrier].hinge.expect("carrier hinge").axis;
    let beta = d.x.atan2(-d.y);
    let abd = beta * axis.z;
    let unturned = Quat::from_rotation_z(-beta) * d;
    // Sagittal two-link IK in (y, z): angle of a vector is atan2(z, y), + about +X.
    let ang = |v: Vec3| v.z.atan2(v.y);
    let l1 = knee - joint;
    let l2 = paw_rest - knee;
    let (n1, n2) = (l1.yz().length(), l2.yz().length());
    let dist = unturned
        .yz()
        .length()
        .clamp((n1 - n2).abs() + 1e-3, n1 + n2 - 1e-3);
    let cos_a = ((n1 * n1 + dist * dist - n2 * n2) / (2.0 * n1 * dist)).clamp(-1.0, 1.0);
    let rest_bend = wrap(ang(l2) - ang(l1));
    let base = ang(unturned);
    // The upper link turns off the line to the target to the side that keeps the rest bend's sign.
    let sign = -rest_bend.signum();
    let a1 = base + sign * cos_a.acos();
    let elbow = Vec3::new(0.0, n1 * a1.cos(), n1 * a1.sin());
    let to_target =
        Vec3::new(0.0, unturned.y, unturned.z) / unturned.yz().length().max(1e-6) * dist;
    let a2 = ang(to_target - elbow);
    let theta_upper = wrap(a1 - ang(l1));
    let theta_lower = wrap(wrap(a2 - a1) - rest_bend);
    segs.iter()
        .map(|seg| {
            if *seg == carrier {
                abd
            } else if *seg == upper {
                theta_upper
            } else if *seg == lower {
                theta_lower
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rest_state() -> Vec<SegmentState> {
        BODY.segments
            .iter()
            .map(|s| SegmentState {
                pos: s.origin,
                rot: Quat::IDENTITY,
                ..default()
            })
            .collect()
    }

    /// Amendment §6.1: the optimiser moves 21 numbers, and w_H is not one of them.
    #[test]
    fn gains_count_twenty_one() {
        let text = ron::to_string(&Gains::default()).unwrap();
        let numbers = text
            .split(|c: char| "()[],:".contains(c))
            .filter(|t| t.trim().parse::<f32>().is_ok())
            .count();
        assert_eq!(numbers, Gains::COUNT);
        assert_eq!(Gains::COUNT, 21);
    }

    /// α_ff (amendment §2.6): 0.02 standing, monotone, capped.
    #[test]
    fn alpha_ff_is_monotone_and_capped() {
        let g = Gains {
            alpha: [0.1, 0.05, 0.3, 0.9],
            ..Gains::default()
        };
        assert!((g.alpha_ff(0.0, ALPHA_CAP) - ALPHA_STAND).abs() < 1e-6);
        let mut last = 0.0;
        for i in 0..40 {
            let a = g.alpha_ff(i as f32 * 0.1, ALPHA_CAP);
            assert!(a >= last && a <= ALPHA_CAP, "{i}: {a}");
            last = a;
        }
        assert!((g.alpha_ff(0.6, 1.0) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn standing_loads_put_more_on_the_fore_legs() {
        let loads = BODY.standing_loads();
        assert!((loads.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(loads[0] > loads[2], "{loads:?}");
        // A check, not a target: the reference's 58/42 split.
        let fore = loads[0] + loads[1];
        assert!((0.5..0.7).contains(&fore), "{fore}");
    }

    /// The fore–aft term holds the standing load split (amendment §3.1, R5): 30 s standing still from
    /// contact, the fore pair's share of the ground's vertical force, in 1 s means from 1 s on, within
    /// `SPLIT_BAND` of the standing share.
    #[test]
    fn standing_holds_the_load_split() {
        const SPLIT_BAND: f32 = 0.05;
        let loads = BODY.standing_loads();
        let standing = loads[0] + loads[1];
        let stand = super::super::scene("p-stand");
        let scene = super::super::Scene {
            name: "p-stand-still",
            seconds: 30.0,
            perturbations: Vec::new(),
            speed: Vec::new(),
            yaw: stand.yaw,
        };
        let run = super::super::run_on(
            &scene,
            Controller::new(super::super::gains(), 0.0),
            0.0,
            true,
        );
        assert_eq!(run.fell_at, None, "fell");
        let per_s = super::super::PHYSICS_HZ as usize;
        for (k, second) in run.trace.chunks(per_s).enumerate().skip(1) {
            let (fore, all) = second.iter().fold((0.0, 0.0), |(f, a), tr| {
                (
                    f + tr.grf[0].y + tr.grf[1].y,
                    a + tr.grf.iter().map(|g| g.y).sum::<f32>(),
                )
            });
            let share = fore / all;
            assert!(
                (share - standing).abs() <= SPLIT_BAND,
                "second {k}: fore share {share:.3}, standing {standing:.3}"
            );
        }
    }

    #[test]
    fn ik_at_the_rest_paw_gives_the_rest_pose() {
        let s = rest_state();
        for (leg, segs) in BODY.legs.iter().enumerate() {
            let (paw, _) = paw_centre(&BODY, &s, leg);
            for theta in leg_ik(&BODY, &s, leg, paw) {
                assert!(theta.abs() < 1e-3, "leg {leg}: {theta}");
            }
            // A target lifted and moved forward is reached: forward kinematics agree.
            let target = paw + Vec3::new(0.0, 0.03, -0.02);
            let set = leg_ik(&BODY, &s, leg, target);
            let mut moved = s.clone();
            for (seg, theta) in segs.iter().zip(&set) {
                let h = BODY.segments[*seg].hinge.unwrap();
                let turn = Quat::from_axis_angle(h.axis, *theta);
                let pivot = moved[*seg].pos;
                for (i, st) in moved.iter_mut().enumerate() {
                    if super::super::body::descends(&BODY, i, *seg) {
                        st.pos = pivot + turn * (st.pos - pivot);
                        st.rot = turn * st.rot;
                    }
                }
            }
            let (reached, _) = paw_centre(&BODY, &moved, leg);
            assert!(
                reached.distance(target) < 2e-3,
                "leg {leg}: {reached} vs {target}"
            );
        }
    }

    #[test]
    fn hinge_angle_reads_a_turn() {
        let mut s = rest_state();
        let i = BODY.index("tibia_l");
        s[i].rot = Quat::from_rotation_x(0.3);
        assert!((hinge_angle(&BODY, &s, i).0 - 0.3).abs() < 1e-5);
    }
}
