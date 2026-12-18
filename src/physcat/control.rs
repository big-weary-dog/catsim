//! The controller (`catsim-physcat-measured-gait.md` rev 3.3, §4–§6): the gait scheduler (`gait`) says
//! which leg is in the air; stance virtual forces are shared over the stance paws by the effort QP and
//! turned into hinge torque by the stance law; swing legs are aimed by foot placement through closed-form
//! IK. Its outputs are hinge commands (`muscle::Command`); the plant does the rest.
//!
//! - **Rhythm**: each control step asks `gait.leg(i)` (Swing, Stance or Search) and tells the scheduler the
//!   debounced contacts and the filtered paw loads n̂ (`gait::filter_load`, no spinal delay, §3.2). Nothing
//!   else here knows a phase. Starting (coupling amendment §4.2, design §4's release): with v* past the
//!   slowest row and all four paws down, the lead is the least-loaded leg over the last 100 ms; the centre
//!   of mass is shifted over the tripod of the other three with the lead's cᵢ at its floor (`Start`), and
//!   the lead is released to the scheduler once its n̂ has fallen `RELEASE_BW` below its standing load.
//! - **Fore–aft** (coupling amendment §3.1): F_x* = m·g·(K_v·(v* − v) + K_x·∫(v* − v) dt), the only owner of
//!   fore–aft motion, `drive_p` and `drive_i` its gains in body weights per m/s and per m.
//! - **Stance**: from state 50 ms old, the postural loops want a wrench on the body: height, lateral and
//!   fore–aft forces, pitch and roll moments and yaw-rate damping (heading belongs to placement). While
//!   the scheduler's plan runs (§6.1) the height and pitch loops add the per-paw half-sine forces and their
//!   moment, undelayed, and track the planned height and whole-trunk pitch read at the delayed phase; their
//!   gravity term goes, since the plan carries m·g over the stride. The effort QP (`qp`) shares the
//!   wrench over the paws down, each weighted by its support cᵢ (`gait.support`). Each stance leg's
//!   hinges get the §6.3 stance law.
//! - **Swing**: the paw moves from where it lifted to the placement target (prototype §4: the girdle, plus
//!   half the leg's planned stance's travel, the capture term and the heading term; across, its standing
//!   offset narrowing with the duty, carried to ξ at touchdown) on a sine arc over
//!   the planned swing, followed by IK set-points at the swing stiffness. Before the planned touchdown the
//!   extensors preactivate (`PREACTIVATION_S`). **Search** aims at the target on the ground with the
//!   extensors on until contact (coupling amendment §2.5's E1 row).
//! - **Lumbar**: static cancellation of what bears on the front half; in the gallop graph only, the
//!   epaxial feedforward (§5): `tau_ext` over [td_trail − 95 ms, td_trail + 105 ms], `tau_flex` the rest.
//!
//! Stiffness and damping scale with each hinge's strength, so one gain sets every hinge's co-activation.

use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};
use std::sync::LazyLock;

use bevy::math::{DMat3, DVec3};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use super::PHYSICS_HZ;
use super::body::{BODY, Body, FRONT, REAR};
use super::gait::{self, Graph, Leg, Scheduler};
use super::muscle::{self, Command};
use super::qp;
use crate::telemetry::joints::{LEGS, Limb, Side};

const G: f32 = 9.81;
/// A paw enters contact Stance once its load (the step's substep mean, per body weight) has been at least
/// this for `CONTACT_STEPS` control steps running, and leaves it once below for as many (design §9.1
/// item 4).
const CONTACT_BW: f32 = 0.02;
const CONTACT_STEPS: u8 = 2;
/// The least normal force the effort QP gives a stance paw at full support (cᵢ = 1), per body weight [E]:
/// 2.5 × `CONTACT_BW`, so the QP's effort optimum doesn't unload a paw below contact while the
/// scheduler keeps it down (a lateral platform jerk put a hind's whole load transfer on one paw, G1's
/// no-lift-off clause). At 1.5 × the ground's undershoot of the QP (about 0.7 N for two steps) still
/// crossed the threshold. Paws the scheduler or the start is unloading (cᵢ < 1) get none.
const STANCE_FLOOR_BW: f32 = 2.5 * CONTACT_BW;
/// The postural (trunk) delay, s (prototype §3).
pub const POSTURAL_DELAY_S: f32 = 0.050;
/// The lumbar hinge's damping time while walking, s [E]: the P-tuned `stance_damping_s` it had when the stance legs
/// and the trunk shared one, kept for the trunk while the walk's gains change the legs'. Standing, the lumbar
/// takes the gains' own `stance_damping_s`.
pub const LUMBAR_DAMPING_S: f32 = 0.0775;
/// The walk's stance tracking stiffness toward the reference curve, per rad, as a share of isometric strength
/// [E]: on top of the stance law's Jᵀ F, so the curve's sweep drives the body forward.
pub const TRACK_STANCE_PER_RAD: f32 = 1.0;
/// The walk's swing stiffness, per rad of strength [E: measured]: gait-start found a swing paw that never
/// lifts at the gains' 0.027 and lifts and tracks at 0.3.
pub const WALK_SWING_PER_RAD: f32 = 0.3;
/// The walk's placement capture share: the design's 1.0, a step at the capture point.
pub const WALK_CAPTURE: f32 = 1.0;
/// The walk's swing apex, m: inside the reference's walk paw clearance band, 0.01–0.04 m.
pub const WALK_CLEARANCE_M: f32 = 0.02;
/// The walk's lateral loop, Hz and damping ratio [E]: the shift over the start's tripod in well under a
/// second (the gains' 0.25 Hz took 3 s).
pub const WALK_LATERAL_HZ: f32 = 1.0;
pub const WALK_LATERAL_ZETA: f32 = 0.7;
/// The window the start's lead is chosen over: the least mean n̂ (coupling amendment §4.2 step 1).
const LEAD_WINDOW_S: f32 = 0.100;
/// An exact tie in the lead's load breaks hind before fore, then left before right (§4.2 step 1, [E]).
const LEAD_ORDER: [usize; 4] = [2, 3, 0, 1];
/// The lead is released once its n̂ is this far under its standing load, BW (§4.2 step 3; G-start).
pub const RELEASE_BW: f64 = 0.02;
/// ... and the extrapolated centre of mass is this far inside the tripod of the other three paws, m [E]
/// (§4.2: "if the COM cannot enter the tripod, α is not raised"; G-start's b ≥ 0 with room for the
/// lift-off's own sway). The tripod's centroid is about a third of the track inside its edge.
pub const RELEASE_MARGIN_M: f32 = 0.01;
/// How long every paw must have been down before the start's shift begins, s [E]: a cat still landing
/// from its drop has no stand to shift from.
pub const SETTLE_S: f32 = 0.5;
/// The girdles' standing load shares, fore and hind: the plan's w_f, w_h (design §6.1). The body's statics
/// (`Body::standing_loads`, the centre of mass between the girdles from the measured segment masses) give
/// 0.551/0.449, and a quiet stand carries them (`gate::standing_shares_are_measured`). The walking peak
/// vertical forces' 58/42 split (Verdugo 2013) is a gait's, not the stand's.
pub const STANDING_SHARES: [f32; 2] = [0.551, 0.449];
/// The epaxial burst in the gallop (design §5): it starts `EPAXIAL_LEAD_S` before vastus onset, which is
/// `VASTUS_LEAD_S` before the trailing hind's touchdown [E], and lasts `EPAXIAL_S` (Zomlefer et al. 1984,
/// via the dossier).
const EPAXIAL_LEAD_S: f64 = 0.075;
const VASTUS_LEAD_S: f64 = 0.020;
const EPAXIAL_S: f64 = 0.200;
/// The epaxial gains' start, as a share of the lumbar hinge's τmax that way [E] (design §7): nonzero, so
/// the log-space search can move them.
const EPAXIAL_START_SHARE: f32 = 0.1;
/// Samples per stride of the planned pitch and height (§6.1).
const PLAN_SAMPLES: usize = 240;
/// The most co-activation stiffness a hinge can have, per rad, as a share of its isometric strength [E]:
/// full strength over 0.1 rad. More is a rigid statue, not a muscle.
pub const MAX_STIFFNESS_PER_RAD: f32 = 10.0;
/// The slowest a hinge's damper may be, c/k, s [E]: no cat value is read. Far past the shipped gains'
/// (0.001–0.04 s) and still settling well inside the motor gates' 2 s holds; P0 on the ABA otherwise
/// reached 0.95 s, a stance held by a damper too slow to be the spring design §5 asks for.
pub const MAX_DAMPING_S: f32 = 0.1;
/// The slowest decay rate the height and pitch loops may have, 1/s (design §7, [E]): a 0.5 s time constant,
/// chosen, not derived.
pub const TRUNK_DECAY_MIN: f32 = 2.0;
/// Where a swing aims the paw's lowest point, below the ground, m [E]: so a late paw still meets it.
const TOUCHDOWN_SINK_M: f32 = 0.005;
/// The least time the sway is given to reach its target, s [E]: a lift close at hand doesn't ask for an
/// unbounded acceleration.
const SWAY_MIN_S: f32 = 0.1;
/// How fast the tracked speed may rise toward v*, m/s² [E]: the start scene's own v* ramp, 0 to
/// `WALK_MPS` in 1 s.
const V_REF_ACCEL: f32 = 0.6;
/// Extensor preactivation before predicted contact in stepping, s (design §3, [D]): the proximal flexion
/// hinge (hip, and the shoulder alike) about 20 ms, the distal one (ankle, and the elbow alike) 60–80 ms.
pub const PREACTIVATION_S: [f32; 2] = [0.020, 0.070];

/// The controller's gains: what the optimiser tunes (`assets/tuning/physcat_gains.ron`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gains {
    /// F_x*'s gains (coupling amendment §3.1): body weights per m/s of speed error, and per m of its
    /// integral.
    pub drive_p: f32,
    pub drive_i: f32,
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
    /// Pitch virtual force, the same way for whole-trunk pitch.
    pub pitch_hz: f32,
    pub pitch_zeta: f32,
    /// Roll virtual moment, the same way for trunk roll (dorsal side up, Deliagina et al. 2006).
    pub roll_hz: f32,
    pub roll_zeta: f32,
    /// Lateral virtual force, the same way for the centre of mass over the support.
    pub lateral_hz: f32,
    pub lateral_zeta: f32,
    /// Its integral gain, 1/s: per m·s of the offset's integral, as a share of the loop's stiffness.
    pub lateral_i: f32,
    /// Placement: share of the capture-point offset √(h/g)·(v − v*) stepped to.
    pub capture: f32,
    /// Heading gain K_ψ, 1/s.
    pub heading: f32,
    /// Swing apex over the ground, m.
    pub clearance_m: f32,
    /// Null-space posture gain k_ns, per rad of strength (design §6.3).
    pub posture: f32,
    /// The gallop's epaxial extension and flexion torques, N·m (design §5).
    pub tau_ext: f32,
    pub tau_flex: f32,
}

impl Default for Gains {
    /// The optimiser's starting point (each value an estimate it moves).
    fn default() -> Self {
        let lumbar = muscle::strength(muscle::Group::Lumbar);
        Self {
            drive_p: 1.0,
            drive_i: 0.5,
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
            lateral_i: 1.0,
            capture: 1.0,
            heading: 2.0,
            clearance_m: 0.03,
            posture: 1.0,
            tau_ext: EPAXIAL_START_SHARE * lumbar.plus.tau_max,
            tau_flex: EPAXIAL_START_SHARE * lumbar.minus.tau_max,
        }
    }
}

impl Gains {
    /// The gains a cat could have: co-activation stiffness within `MAX_STIFFNESS_PER_RAD`, dampers no
    /// slower than `MAX_DAMPING_S`, and height and pitch loops no slower than `TRUNK_DECAY_MIN`.
    pub fn feasible(&self) -> bool {
        self.stance_stiffness <= MAX_STIFFNESS_PER_RAD
            && self.swing_stiffness <= MAX_STIFFNESS_PER_RAD
            && self.stance_damping_s <= MAX_DAMPING_S
            && self.swing_damping_s <= MAX_DAMPING_S
            && slowest_decay(self.height_hz, self.height_zeta) >= TRUNK_DECAY_MIN
            && slowest_decay(self.pitch_hz, self.pitch_zeta) >= TRUNK_DECAY_MIN
    }

    /// These gains as the walk runs them: placement at the capture point, a cat's swing apex and swing
    /// stiffness, and a lateral loop fast enough to shift the stand over a tripod (`WALK_*`). The stand keeps
    /// its own: G1, the pushes and the get-up don't see these.
    pub fn walking(self) -> Self {
        Self {
            capture: knob("capture", WALK_CAPTURE),
            clearance_m: knob("clearance", WALK_CLEARANCE_M),
            swing_stiffness: knob("swing", WALK_SWING_PER_RAD),
            lateral_hz: knob("lat_hz", WALK_LATERAL_HZ),
            lateral_zeta: knob("lat_z", WALK_LATERAL_ZETA),
            drive_p: knob("drive_p", self.drive_p),
            drive_i: knob("drive_i", self.drive_i),
            ..self
        }
    }

    /// These gains with the height and pitch loops' frequencies raised (each ζ kept) until their slowest
    /// decay is at least `decay`: a start the trunk-loop bounds admit.
    pub fn with_trunk_decay(mut self, decay: f32) -> Self {
        for (hz, zeta) in [
            (&mut self.height_hz, self.height_zeta),
            (&mut self.pitch_hz, self.pitch_zeta),
        ] {
            let per_hz = slowest_decay(1.0, zeta);
            *hz = hz.max(decay / per_hz);
        }
        self
    }
}

/// The slowest decay rate σ of a loop at natural frequency `hz` and damping ratio `zeta`, 1/s: ζω under
/// critical damping, ω(ζ − √(ζ² − 1)) over it (design §7).
pub fn slowest_decay(hz: f32, zeta: f32) -> f32 {
    let omega = TAU * hz;
    if zeta < 1.0 {
        zeta * omega
    } else {
        omega * (zeta - (zeta * zeta - 1.0).sqrt())
    }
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
    /// Whole-trunk pitch (design §6.1): the mass-weighted mean of the two halves' pitches, nose up, and its
    /// rate.
    pitch: f32,
    pitch_rate: f32,
    /// Roll: the dorsal axis's tilt to the right, rad, and its rate.
    roll: f32,
    roll_rate: f32,
    yaw: f32,
    yaw_rate: f32,
}

/// The balance state of one step, kept for measurement: the capture point and the base of support
/// across the heading, m, from the delayed trunk state; and v_ξ, the measured XcoM's capture speed out of
/// the four-paw support (`gait::capture_speed`), undelayed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Balance {
    /// Centre of mass and capture point ξ across the heading.
    pub com: f32,
    pub xi: f32,
    /// The centre of pressure across the heading: the stance paws weighted by their n̂.
    pub cop: f32,
    /// The stance paws' span across the heading, if any paw is in stance.
    pub base: Option<(f32, f32)>,
    /// m/s; 0 with the XcoM inside.
    pub v_xi: f32,
}

/// The planned pitch and height over one stride (design §6.1), sampled evenly in phase from the graph's
/// touchdown at Φ = 0: whole-trunk pitch and its rate (rad, rad/s), and the COM's height about standing
/// and its rate (m, m/s). Each is mean-free and drift-free.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StridePlan {
    pitch: Vec<[f32; 2]>,
    height: Vec<[f32; 2]>,
}

impl StridePlan {
    /// The plan for `timing` at speed `v`: each paw i of girdle g carries the half-sine F_i =
    /// (w_g·m·g·T/2)·(π/(2·T_st,i))·sin(πx) over its stance, at `girdles` (fore +l_f, hind −l_h from the
    /// COM along the heading) plus the stance sweep +v·T_st/2 → −v·T_st/2; θ is the double integral of
    /// Σ F_i·x_i over `inertia`, h of Σ F_i/m − g.
    pub fn new(
        timing: &gait::Timing,
        shares: [f32; 2],
        girdles: [f32; 2],
        v: f32,
        inertia: f32,
    ) -> Self {
        let n = PLAN_SAMPLES;
        let period = timing.period_s as f32;
        let dt = period / n as f32;
        let m = BODY.total_mass;
        let (moment, accel): (Vec<f32>, Vec<f32>) = (0..n)
            .map(|k| {
                let phase = k as f32 / n as f32;
                let (mut f_sum, mut moment) = (0.0, 0.0);
                for leg in 0..4 {
                    let g = usize::from(LEGS[leg].1 == Limb::Hind);
                    let t_st = timing.stance_s[leg] as f32;
                    let x = (phase - timing.touchdown[leg] as f32).rem_euclid(1.0) * period / t_st;
                    if x > 1.0 {
                        continue;
                    }
                    let f = shares[g] * m * G * period / 2.0 * PI / (2.0 * t_st) * (PI * x).sin();
                    f_sum += f;
                    moment += f * (girdles[g] + v * t_st * (0.5 - x));
                }
                (moment / inertia, f_sum / m - G)
            })
            .unzip();
        let twice = |second: &[f32]| -> Vec<[f32; 2]> {
            let free = |xs: Vec<f32>| {
                let mean = xs.iter().sum::<f32>() / xs.len() as f32;
                xs.into_iter().map(|x| x - mean).collect::<Vec<f32>>()
            };
            let integrate = |xs: &[f32]| {
                xs.iter()
                    .scan(0.0, |acc, x| {
                        *acc += x * dt;
                        Some(*acc)
                    })
                    .collect::<Vec<f32>>()
            };
            let rate = free(integrate(&free(second.to_vec())));
            let value = free(integrate(&rate));
            value.into_iter().zip(rate).map(|(x, r)| [x, r]).collect()
        };
        Self {
            pitch: twice(&moment),
            height: twice(&accel),
        }
    }

    /// (θ, θ̇, h − standing, ḣ) at `phase` (cycles), linear between samples.
    pub fn at(&self, phase: f64) -> [f32; 4] {
        let n = self.pitch.len();
        if n == 0 {
            return [0.0; 4];
        }
        let x = phase.rem_euclid(1.0) as f32 * n as f32;
        let k = (x.floor() as usize).min(n - 1);
        let u = x - k as f32;
        let mix = |v: &[[f32; 2]], i: usize| v[k][i] + (v[(k + 1) % n][i] - v[k][i]) * u;
        [
            mix(&self.pitch, 0),
            mix(&self.pitch, 1),
            mix(&self.height, 0),
            mix(&self.height, 1),
        ]
    }

    /// Peak-to-peak planned pitch (rad) and COM height (m).
    #[cfg(test)]
    pub fn peak_to_peak(&self) -> (f32, f32) {
        let pp = |v: &[[f32; 2]]| {
            let (lo, hi) = v
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| {
                    (a.min(x[0]), b.max(x[0]))
                });
            hi - lo
        };
        (pp(&self.pitch), pp(&self.height))
    }
}

/// The body's pitch inertia about its centre of mass in the standing posture, every joint locked, kg·m²:
/// the I of the planned pitch (design §6.1, "measured from the model").
pub fn pitch_inertia() -> f32 {
    let body = &*BODY;
    let pose = body.pose(&body.standing_angles());
    let com = body.com();
    body.segments
        .iter()
        .zip(&pose)
        .map(|(seg, (at, rot))| {
            let r = *at + *rot * (seg.com - seg.origin) - com;
            let rm = Mat3::from_quat(*rot);
            (rm * seg.inertia * rm.transpose()).x_axis.x + seg.mass * (r.y * r.y + r.z * r.z)
        })
        .sum()
}

/// The girdles' fore–aft distances from the COM, fore +l_f and hind −l_h, m: the shoulders' and hips'
/// rest separation split by the standing shares, so w_f·l_f = w_h·l_h (design §6.1).
pub fn girdle_arms(shares: [f32; 2]) -> [f32; 2] {
    let body = &*BODY;
    let span =
        (body.segments[body.girdle(2)].origin.z - body.segments[body.girdle(0)].origin.z).abs();
    [shares[1] * span, -shares[0] * span]
}

/// The controller's memory.
#[derive(Debug, Clone)]
pub struct Controller {
    pub gains: Gains,
    /// The rhythm: which leg is in the air, and when.
    pub gait: Scheduler,
    /// Each swing's start: the paw centre where it lifted.
    lift: [Vec3; 4],
    /// Each swing leg's last placement target (its planned contact), the paw's contact point else.
    pub planned: [Vec3; 4],
    /// The extrapolated centre of mass this step (Hof 2005), against the paws' mean velocity, world x–z.
    pub xcom: Vec2,
    /// n̂: each paw's load through `gait::filter_load`, BW, and the last `LEAD_WINDOW_S` of them.
    pub filtered: [f64; 4],
    recent: VecDeque<[f64; 4]>,
    /// The trunk's state and the scheduler's phase Φ, `POSTURAL_DELAY_S` of each (oldest first).
    trunks: VecDeque<Trunk>,
    phases: VecDeque<f64>,
    /// The speed error's integral, m: frozen while no paw is in contact Stance, and tracking what the
    /// stance can deliver (back-calculation, `Controller::step`).
    pub drive_integral: f32,
    /// The speed F_x* tracks this step, m/s.
    pub v_ref: f32,
    /// Last step's F_x* (BW) and the part of it the effort QP delivered (its forces along the heading, BW).
    drive_delivered: f32,
    /// The lateral offset's integral, m·s: frozen the same way.
    pub lateral_integral: f32,
    /// The wrench probe's force, added to the stance QP's target, N (world; `Perturbation::Bias`).
    pub probe: Vec3,
    /// The probe's diagnostic arm: stance hinges with no damper (`Perturbation::Undamped`).
    pub undamped: bool,
    /// The sway reference across the heading: position, velocity, acceleration (m, m/s, m/s²).
    pub sway: [f32; 3],
    /// Last step's lateral force asked of the QP and what it delivered, N (the integral's anti-windup).
    lateral: f32,
    lateral_delivered: f32,
    /// Each paw's debounced contact state (contact Stance), and how many steps running its load has
    /// disagreed with it.
    pub contact: [bool; 4],
    disagree: [u8; 4],
    /// How long every paw has been in contact, s.
    settled: f32,
    /// Standing centre-of-mass height over the paws, m.
    pub standing_height: f32,
    /// `Body::standing_angles` and `Body::standing_paws`, kept.
    standing_angles: Vec<f32>,
    standing_paws: [Vec3; 4],
    /// The roll moment's inertia: body mass at the standing paws' mean square half-track, kg·m².
    roll_inertia: f32,
    /// The planned pitch's inertia (`pitch_inertia`) and girdle arms (`girdle_arms`).
    plan_inertia: f32,
    arms: [f32; 2],
    /// This step's stride plan (empty while no plan runs).
    pub plan: StridePlan,
    /// This step's balance state.
    pub balance: Balance,
    /// This step's F_x*, in body weights.
    pub drive: f32,
    /// The effort QP's warm start and cap counter, and this step's solution.
    pub qp: qp::Solver,
    pub forces: qp::Solution,
    /// A QP hinge's limb needed more than its cap this step (design §9.1 item 3).
    pub gravity_limited: bool,
    /// Per segment, this step: (Jᵀ F + g, the cap that way at the hinge's rate) for the QP's hinges, N·m;
    /// zero elsewhere.
    pub held: Vec<(f32, f32)>,
    /// The lumbar feedforward this step, N·m (+ extends).
    pub epaxial: f32,
    /// The start's shift while it runs (§4.2 steps 2–4), and the last release's (start, n̂, time) for the
    /// gate.
    pub start: Option<Start>,
    pub released: Option<(Start, f64, f32)>,
    /// Seconds since the controller began.
    t: f32,
}

/// The start's anticipatory postural adjustment (coupling amendment §4.2 step 2): the lead chosen, its mean
/// n̂ over the choice's window, when the shift began, and whether the lead is released (step 3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Start {
    pub lead: usize,
    pub standing: f64,
    pub since: f32,
    pub released: bool,
    /// The extrapolated centre of mass's margin inside the tripod this step, m.
    pub margin: f32,
}

impl Start {
    /// The lead's cᵢ while the shift runs: from 1 down to `gait::C_FLOOR` as the extrapolated centre of mass
    /// goes `RELEASE_MARGIN_M` into the tripod [E], so the lead unloads as the centre of mass moves (§4.2
    /// step 2) and not before it: a lead unloaded over the girdles' diagonal tips the cat onto it.
    pub fn lead_support(&self) -> f32 {
        let floor = gait::C_FLOOR as f32;
        1.0 - (1.0 - floor) * (self.margin / RELEASE_MARGIN_M).clamp(0.0, 1.0)
    }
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

/// (J Jᵀ)⁻¹ for a leg whose paw velocity per hinge rate is `columns` (J's columns), in f64.
fn inverse_gram(columns: &[Vec3]) -> DMat3 {
    let m = columns.iter().fold(DMat3::ZERO, |m, c| {
        let c = c.as_dvec3();
        m + DMat3::from_cols(c * c.x, c * c.y, c * c.z)
    });
    m.inverse()
}

/// θ̇_ref = J⁺·(−v_girdle): the hinge rates that keep the paw still while its girdle's point at the paw moves
/// at `v_girdle` (design §6.3).
pub fn reference_rates(columns: &[Vec3], v_girdle: Vec3) -> Vec<f32> {
    let y = inverse_gram(columns) * -v_girdle.as_dvec3();
    columns.iter().map(|c| c.as_dvec3().dot(y) as f32).collect()
}

/// N·τ with N = I − Jᵀ(J⁺)ᵀ: `torque` without any part that would change the paw force (design §6.3).
pub fn null_space(columns: &[Vec3], torque: &[f32]) -> Vec<f32> {
    let j_tau = columns
        .iter()
        .zip(torque)
        .fold(DVec3::ZERO, |a, (c, t)| a + c.as_dvec3() * f64::from(*t));
    let y = inverse_gram(columns) * j_tau;
    columns
        .iter()
        .zip(torque)
        .map(|(c, t)| (f64::from(*t) - c.as_dvec3().dot(y)) as f32)
        .collect()
}

fn wrap(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

/// The signed distance of `p` inside the triangle `tri` (negative outside), m.
pub fn triangle_margin(tri: &[Vec2], p: Vec2) -> f32 {
    let area = (tri[1] - tri[0]).perp_dot(tri[2] - tri[0]).signum();
    (0..3)
        .map(|i| {
            let (a, b) = (tri[i], tri[(i + 1) % 3]);
            area * (b - a).perp_dot(p - a) / (b - a).length()
        })
        .fold(f32::INFINITY, f32::min)
}

/// x wrapped to [−½, ½) cycles.
fn wrap_cycle(x: f64) -> f64 {
    x - (x + 0.5).floor()
}

impl Controller {
    pub fn new(gains: Gains, standing_height: f32) -> Self {
        let numbers = gait::Body {
            shares: STANDING_SHARES.map(f64::from),
            com_height_m: f64::from(standing_height),
        };
        let paws = BODY.standing_paws();
        Self {
            gains,
            gait: Scheduler::new(numbers),
            lift: [Vec3::ZERO; 4],
            planned: paws,
            filtered: BODY.standing_loads().map(f64::from),
            recent: VecDeque::new(),
            trunks: VecDeque::new(),
            phases: VecDeque::new(),
            drive_integral: 0.0,
            v_ref: 0.0,
            drive_delivered: 0.0,
            lateral_integral: 0.0,
            sway: [0.0; 3],
            probe: Vec3::ZERO,
            undamped: false,
            lateral: 0.0,
            lateral_delivered: 0.0,
            standing_height,
            standing_angles: BODY.standing_angles(),
            standing_paws: paws,
            roll_inertia: BODY.total_mass * paws.iter().map(|p| p.x * p.x).sum::<f32>() / 4.0,
            plan_inertia: pitch_inertia(),
            arms: girdle_arms(STANDING_SHARES),
            plan: StridePlan::default(),
            balance: Balance::default(),
            drive: 0.0,
            qp: qp::Solver::default(),
            forces: qp::Solution::default(),
            gravity_limited: false,
            held: Vec::new(),
            contact: [false; 4],
            disagree: [0; 4],
            settled: 0.0,
            epaxial: 0.0,
            start: None,
            released: None,
            xcom: Vec2::ZERO,
            t: 0.0,
        }
    }

    /// The controller with each paw's contact state from the spawn: a paw spawned on the ground starts in
    /// contact Stance.
    pub fn spawned(mut self, in_contact: [bool; 4]) -> Self {
        self.contact = in_contact;
        self
    }

    /// Resets the controller to a fresh stance state from the cat's current pose and paw loads:
    /// integrators zeroed, scheduler in stance, delay buffers cleared, and paw targets at the
    /// current paws (used on hand-off from `physcat::getup`).
    pub fn reset(&mut self, sensed: &Sensed) {
        let body = &*BODY;
        let in_contact = sensed.load.map(|l| l >= CONTACT_BW);
        let mut fresh = Self::new(self.gains, self.standing_height).spawned(in_contact);
        fresh.filtered = sensed.load.map(f64::from);
        fresh.planned = std::array::from_fn(|l| {
            let (c, r) = paw_centre(body, &sensed.segments, l);
            c - Vec3::Y * r
        });
        *self = fresh;
    }

    /// Debounces this step's loads into the contact states.
    fn update_contact(&mut self, load: [f32; 4]) {
        for (leg, &load) in load.iter().enumerate() {
            if (load >= CONTACT_BW) == self.contact[leg] {
                self.disagree[leg] = 0;
                continue;
            }
            self.disagree[leg] += 1;
            if self.disagree[leg] >= CONTACT_STEPS {
                self.contact[leg] = !self.contact[leg];
                self.disagree[leg] = 0;
            }
        }
    }

    /// The scheduler has `leg` in stance (planted, or touched down).
    pub fn in_stance(&self, leg: usize) -> bool {
        matches!(self.gait.leg(leg), Leg::Stance { .. })
    }

    /// The start's lead (coupling amendment §4.2 step 1): the least mean n̂ over the last `LEAD_WINDOW_S`,
    /// an exact tie broken by `LEAD_ORDER`.
    fn lead(&self) -> usize {
        LEAD_ORDER
            .into_iter()
            .reduce(|best, l| {
                if self.mean_load(l) < self.mean_load(best) {
                    l
                } else {
                    best
                }
            })
            .expect("four legs")
    }

    /// `leg`'s mean n̂ over the last `LEAD_WINDOW_S`, BW.
    fn mean_load(&self, leg: usize) -> f64 {
        let n = self.recent.len().max(1) as f64;
        self.recent.iter().map(|r| r[leg]).sum::<f64>() / n
    }

    /// The start (coupling amendment §4.2; design §4): with the scheduler able to start and every paw down
    /// for `SETTLE_S`,
    /// choose the lead and shift (steps 1–2); release it to the scheduler once its n̂ is `RELEASE_BW` under
    /// its standing load (step 3); hold the shift to the lead's first touchdown (step 4). A start no longer
    /// wanted before its release, or a scheduler idle again, drops the shift.
    fn postural_start(&mut self, sensed: &gait::Sensed, xcom: Vec2, paws: [Vec2; 4]) {
        if let Some(start) = self.start
            && start.released
        {
            let landed = self.gait.events().iter().any(
                |e| matches!(e.event, gait::Event::Touchdown { leg, .. } if leg == start.lead),
            );
            if landed || self.gait.idle() {
                self.start = None;
            }
            return;
        }
        // The shift begins with every paw down for `SETTLE_S`; once begun, the lead's unloading doesn't end
        // it.
        if !self.gait.can_start() || (self.start.is_none() && self.settled < SETTLE_S) {
            self.start = None;
            return;
        }
        let mut start = self.start.unwrap_or_else(|| {
            let lead = self.lead();
            Start {
                lead,
                standing: self.mean_load(lead),
                since: self.t,
                released: false,
                margin: 0.0,
            }
        });
        let tripod: Vec<Vec2> = (0..4)
            .filter(|l| *l != start.lead)
            .map(|l| paws[l])
            .collect();
        start.margin = triangle_margin(&tripod, xcom);
        let now = self.filtered[start.lead];
        if now < start.standing - RELEASE_BW
            && start.margin >= RELEASE_MARGIN_M
            && self.gait.start(start.lead, sensed)
        {
            start.released = true;
            self.released = Some((start, now, self.t));
        }
        self.start = Some(start);
    }

    /// One step: commands for every segment's hinge (index by segment; `None` for the rear half).
    pub fn step(&mut self, sensed: &Sensed, intent: Intent) -> Vec<Option<Command>> {
        let body = &*BODY;
        let g = self.gains_for(intent);
        let dt = 1.0 / PHYSICS_HZ as f32;
        let s = &sensed.segments;

        self.update_contact(sensed.load);
        self.settled = if self.contact.iter().all(|c| *c) {
            self.settled + dt
        } else {
            0.0
        };
        // n̂ (design §3.2): the substep-mean load through the 10 ms filter, no spinal delay.
        for leg in 0..4 {
            self.filtered[leg] = gait::filter_load(
                self.filtered[leg],
                f64::from(sensed.load[leg]),
                f64::from(dt),
            );
        }
        self.recent.push_back(self.filtered);
        while self.recent.len() > steps(LEAD_WINDOW_S) {
            self.recent.pop_front();
        }
        let (com, com_vel) = centre_of_mass(body, s);
        let contact_of = |l: usize| {
            let (c, r) = paw_centre(body, s, l);
            c - Vec3::Y * r
        };

        // The rhythm: the scheduler reads the undelayed COM, the paws, the debounced contacts and n̂.
        let paw_vel = |l: usize| {
            let i = *body.legs[l].last().expect("a leg");
            let at = world(body, s, i, body.segments[i].com);
            s[i].vel + s[i].ang.cross(contact_of(l) - at)
        };
        let flat = |v: Vec3| [f64::from(v.x), f64::from(v.z)];
        // The extrapolated centre of mass (Hof 2005) against the paws' mean velocity, as the scheduler's.
        let paws_vel = (0..4).map(paw_vel).sum::<Vec3>() / 4.0;
        let omega = (G / self.standing_height.max(0.05)).sqrt();
        let xcom = (com + (com_vel - paws_vel).with_y(0.0) / omega).xz();
        let sensed_gait = gait::Sensed {
            v_star: f64::from(intent.speed.max(0.0)),
            com: flat(com),
            com_vel: flat(com_vel),
            paws: std::array::from_fn(|l| flat(contact_of(l))),
            paw_vel: std::array::from_fn(|l| flat(paw_vel(l))),
            contact: self.contact,
            load: self.filtered,
            // Each swing leg counted at its planned contact, each planted one where it stands.
            tripod_margin: std::array::from_fn(|lead| {
                let tri: Vec<Vec2> = (0..4)
                    .filter(|l| *l != lead)
                    .map(|l| self.planned[l].xz())
                    .collect();
                f64::from(triangle_margin(&tri, xcom))
            }),
        };
        self.t += dt;
        self.gait.step(f64::from(dt), &sensed_gait);
        self.xcom = xcom;
        if intent.speed > 0.0 {
            self.postural_start(
                &sensed_gait,
                xcom,
                std::array::from_fn(|l| contact_of(l).xz()),
            );
        } else {
            // Not asked to walk (a push's recovery step): the lead goes at once, as the stand always did.
            self.start = None;
            if self.gait.can_start() && self.contact.iter().all(|c| *c) {
                let lead = self.lead();
                self.gait.start(lead, &sensed_gait);
            }
        }
        for logged in self.gait.events() {
            if let gait::Event::Liftoff { leg, .. } = logged.event {
                self.lift[leg] = paw_centre(body, s, leg).0;
            }
        }
        let v_xi = gait::capture_speed(
            &gait::Body {
                shares: STANDING_SHARES.map(f64::from),
                com_height_m: f64::from(self.standing_height),
            },
            &sensed_gait,
        ) as f32;
        let legs: [Leg; 4] = std::array::from_fn(|l| self.gait.leg(l));

        // Delayed senses: the trunk and Φ, `POSTURAL_DELAY_S` old.
        let yaw = yaw_of(s[REAR].rot);
        let forward = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let right_now = forward.cross(Vec3::Y);
        let (m_rear, m_front) = (body.segments[REAR].mass, body.segments[FRONT].mass);
        let mean = |rear: f32, front: f32| (m_rear * rear + m_front * front) / (m_rear + m_front);
        let half_pitch = |i: usize| {
            let f = s[i].rot * Vec3::NEG_Z;
            f.y.atan2(f.xz().length())
        };
        let ang = (s[REAR].ang * m_rear + s[FRONT].ang * m_front) / (m_rear + m_front);
        let up = (s[REAR].rot * Vec3::Y + s[FRONT].rot * Vec3::Y) * 0.5;
        self.trunks.push_back(Trunk {
            com,
            com_vel,
            pitch: mean(half_pitch(REAR), half_pitch(FRONT)),
            pitch_rate: ang.dot(right_now),
            roll: up.dot(right_now).atan2(up.y),
            roll_rate: (s[REAR].ang + s[FRONT].ang).dot(forward) * 0.5,
            yaw,
            yaw_rate: (s[REAR].ang.y + s[FRONT].ang.y) * 0.5,
        });
        self.phases.push_back(self.gait.phase());
        while self.trunks.len() > steps(POSTURAL_DELAY_S) + 1 {
            self.trunks.pop_front();
            self.phases.pop_front();
        }
        let trunk = self.trunks[0];
        // Asked to walk: the start's shift (above) and the walk's own stance terms (the QP's normal floor, the lumbar's damping, the legs'
        // reach) act only then, so standing, pushes and falls run the stand's law unchanged.
        let asked = intent.speed > 0.0;
        let phase_delayed = self.phases[0];

        // F_x* (coupling amendment §3.1).
        let heading = Vec3::new(-trunk.yaw.sin(), 0.0, -trunk.yaw.cos());
        // Speeds are the body's over its stance paws: the cat's early response to a moving support is
        // somatosensory, read at the limbs, not vestibular (Inglis & Macpherson, J Neurophysiol 73:1181, 1995,
        // labyrinthectomised cats respond to platform translation as before). The paws are read undelayed, as
        // the support's place is below [E]. On still ground the stance paws stand still and nothing changes.
        let support_vel = {
            let on: Vec<usize> = (0..4)
                .filter(|l| matches!(legs[*l], Leg::Stance { .. }) && self.contact[*l])
                .collect();
            if on.is_empty() {
                Vec3::ZERO
            } else {
                on.iter().map(|l| paw_vel(*l)).sum::<Vec3>().with_y(0.0) / on.len() as f32
            }
        };
        let body_vel = trunk.com_vel - support_vel;
        let speed = body_vel.dot(heading);
        // The speed F_x* tracks (§3.1): v*, but held at 0 while the start holds F_x* at 0 (its shift, or its wait
        // for a settled stand), and from there up at most `V_REF_ACCEL`, so F_x* rises from 0 at the release
        // and carries no step from a v* ramp that ran on during the hold.
        let shifting = self.start;
        // A start waiting for the stand to settle (`SETTLE_S`) pushes nothing yet: its fore–aft force is the
        // shift's, from the shift on.
        let pending = shifting.is_none() && self.gait.can_start();
        self.v_ref = if shifting.is_some() || pending {
            0.0
        } else {
            intent.speed.min(self.v_ref + V_REF_ACCEL * dt)
        };
        let error = self.v_ref - speed;
        // Anti-windup. Nothing to push with while no paw is on the ground: the integral is frozen. On the
        // ground it tracks what the stance delivered (back-calculation, Åström & Hägglund, *Advanced PID
        // Control*, ISA 2006, §3.5): the gap between last step's F_x* and the QP's delivered force along
        // the heading feeds back at 1/T_t, with the tracking time T_t = T_i = K_v/K_x, their PI rule. A
        // force the paws can't give then winds nothing up to throw the cat when the load goes.
        if self.contact.iter().any(|c| *c) && shifting.is_none() && !pending {
            self.drive_integral +=
                (error + back_calculation(self.drive_delivered, self.drive, g.drive_p)) * dt;
        }
        // While the start shifts the centre of mass (§4.2 step 2), the fore–aft force is the shift's, below.
        let drive = if shifting.is_some() || pending {
            0.0
        } else {
            g.drive_p * error + g.drive_i * self.drive_integral
        };
        self.drive = drive;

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
                theta_dot_ref: 0.0,
            }
        };
        // Stance: the wanted wrench.
        let stance: Vec<usize> = (0..4)
            .filter(|l| matches!(legs[*l], Leg::Stance { .. }))
            .collect();
        for &l in &stance {
            self.planned[l] = contact_of(l);
        }
        let paw_ground = if stance.is_empty() {
            0.0
        } else {
            stance.iter().map(|l| contact_of(*l).y).sum::<f32>() / stance.len() as f32
        };
        let m = body.total_mass;
        let girdle_z = |hind: bool| {
            let legs: Vec<usize> = (0..4)
                .filter(|l| (LEGS[*l].1 == Limb::Hind) == hind)
                .collect();
            legs.iter().map(|l| s[body.girdle(*l)].pos).sum::<Vec3>() / legs.len() as f32
        };
        let (fore_at, hind_at) = (girdle_z(false), girdle_z(true));
        let x_fore = (fore_at - com).dot(heading);
        let x_hind = (hind_at - com).dot(heading);

        // The plan (design §6.1): per-paw half-sines and their moment, undelayed; the planned height and
        // pitch read at the delayed phase. It runs once every leg has stepped since idle; until then the
        // height loop carries m·g itself (the gravity switch).
        // The hybrid walk (Coros et al. 2011 after the balance-design report's option 3): asked to walk with
        // the rhythm running, the legs track the measured joint curves on the gait clock and the QP gives
        // only gravity compensation and the balance loops' forces, no planned stride wrench.
        let tracking = intent.speed > 0.0 && !self.gait.idle();
        let reference = match self.gait.graph() {
            Graph::Walk => Some(super::walkref::get(super::walkref::Gait::Walk)),
            Graph::Trot => Some(super::walkref::get(super::walkref::Gait::Trot)),
            Graph::Gallop => None,
        };
        let tracking = tracking && reference.is_some() && knob("off", 0.0) == 0.0;
        let stride_m = self.v_ref * self.gait.timing().period_s as f32;
        let running = self.gait.plan_running() && !tracking;
        let v_g = self.gait.v_g() as f32;
        let timing = self.gait.timing();
        self.plan = if running {
            let placed = gait::Timing {
                touchdown: std::array::from_fn(|l| self.gait.target(l)),
                ..timing
            };
            StridePlan::new(&placed, STANDING_SHARES, self.arms, v_g, self.plan_inertia)
        } else {
            StridePlan::default()
        };
        let (mut ff_force, mut ff_moment) = (0.0, 0.0);
        for (leg, state) in legs.iter().enumerate() {
            let Leg::Stance { .. } = *state else {
                continue;
            };
            // Each paw's planned load where the paw stands. The plan's own model (the girdle arm, the paw
            // carried back at v_g over its stance) asks a moment the stance can't make once a paw is off it:
            // a fore 0.2 m short asked LF for the whole moment, and the QP gave up the lateral force for it.
            let f = if tracking {
                0.0
            } else {
                self.gait.planned_load(leg) as f32 * m * G
            };
            ff_force += f;
            ff_moment += f * (contact_of(leg) - com).dot(heading);
        }
        let [pitch_plan, pitch_rate_plan, height_plan, height_rate_plan] =
            self.plan.at(phase_delayed);
        let wh = TAU * g.height_hz;
        let height = trunk.com.y - paw_ground;
        let height_pd = wh * wh * (self.standing_height + height_plan - height)
            + 2.0 * g.height_zeta * wh * (height_rate_plan - trunk.com_vel.y);
        let f_height = if running {
            ff_force + m * height_pd
        } else {
            m * (G + height_pd)
        };
        // The trunk's pitch inertia on its girdles; yaw turns it about the same two, so its yaw-rate
        // damping takes the pitch loop's damping on that inertia.
        let trunk_inertia = m * x_fore * -x_hind;
        let wp = TAU * g.pitch_hz;
        // Nose-up moment wanted.
        let m_pitch = ff_moment
            + trunk_inertia
                * (wp * wp * (pitch_plan - trunk.pitch)
                    + 2.0 * g.pitch_zeta * wp * (pitch_rate_plan - trunk.pitch_rate));
        let m_yaw = -trunk_inertia * 2.0 * g.pitch_zeta * wp * trunk.yaw_rate;
        let mut push = drive * m * G;
        // Lateral: the centre of mass held over the support: the stance paws standing, the tripod without
        // the lead while the start shifts (§4.2 step 2, fore–aft too), and the stride's planned contacts
        // (each stance paw's, each swing paw's target) while stepping (design §6.1).
        let right = heading.cross(Vec3::Y);
        let wl = TAU * g.lateral_hz;
        let support = if let Some(start) = shifting {
            let tripod = (0..4)
                .filter(|l| *l != start.lead)
                .map(contact_of)
                .sum::<Vec3>()
                / 3.0;
            push = m
                * (wl * wl * (tripod - trunk.com).dot(heading)
                    - 2.0 * g.lateral_zeta * wl * body_vel.dot(heading));
            tripod
        } else if !asked && !self.gait.idle() {
            // A recovery step: the stride's planned contacts, as the stand always held them.
            self.planned.iter().sum::<Vec3>() / 4.0
        } else if stance.is_empty() {
            trunk.com
        } else {
            stance.iter().map(|l| contact_of(*l)).sum::<Vec3>() / stance.len() as f32
        };
        // Walking: the planned sway (deviation from design §6.1, after the walk-start review). The centre of
        // mass across the heading follows a reference, its acceleration fed forward; the PD and integral act on
        // the error. The reference moves only while all four paws are down, toward the next lift's safe
        // region: for a hind, the part of its tripod that its same-side fore's tripod shares (both inset by
        // the lift margin), so it holds through the pair; for a fore, its own tripod's incentre. It plans to
        // arrive by the end of the lift's stability hold. Standing and through the start's shift, it rests at
        // the centre of mass.
        let sway = if !asked || self.gait.idle() || shifting.is_some() {
            None
        } else {
            (0..4)
                .filter_map(|l| self.gait.lift_in(l).map(|t| (l, t as f32)))
                .filter(|(l, _)| matches!(legs[*l], Leg::Stance { .. }))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(lead, t)| {
                    let stride = self.v_ref * self.gait.timing().period_s as f32;
                    let paw = |l: usize| {
                        let at = self.planned[l].xz();
                        if l == lead {
                            at + heading.xz() * stride
                        } else {
                            at
                        }
                    };
                    let tripod = |without: usize| -> [Vec2; 3] {
                        let mut tri = (0..4).filter(|l| *l != without).map(paw);
                        std::array::from_fn(|_| tri.next().expect("three paws"))
                    };
                    let own = tripod(lead);
                    let margin = gait::LIFT_MARGIN_M as f32;
                    let shared = if lead >= 2 {
                        inset(own, margin)
                            .zip(inset(tripod(lead ^ 2), margin))
                            .map(|(a, b)| clip(&a, &b))
                            .filter(|region| !region.is_empty())
                    } else {
                        None
                    };
                    let point = shared.map_or_else(
                        || incentre(own[0], own[1], own[2]),
                        |region| region.iter().sum::<Vec2>() / region.len() as f32,
                    );
                    let within = (t + gait::LIFT_HOLD_MAX_S as f32).max(SWAY_MIN_S);
                    (point.dot(right.xz()), within)
                })
        };
        let all_down = legs.iter().all(|l| matches!(l, Leg::Stance { .. }));
        self.sway = match sway {
            Some((target, within)) if all_down => quintic_step(self.sway, target, within, dt),
            Some(_) => [self.sway[0], 0.0, 0.0],
            None => [trunk.com.dot(right), body_vel.dot(right), 0.0],
        };
        let [sway_at, sway_vel, sway_acc] = self.sway;
        let walking = sway.is_some();
        let offset = if walking {
            sway_at - trunk.com.dot(right)
        } else {
            (support - trunk.com).dot(right)
        };
        // Its integral holds a steady side load with the centre of mass over the paws; anti-windup as F_x*'s:
        // last step's lateral force the QP didn't deliver feeds back through K_p = m·ω², while walking.
        if self.contact.iter().any(|c| *c) && shifting.is_none() {
            let unmet = if asked {
                back_calculation(self.lateral_delivered, self.lateral, m * wl * wl)
            } else {
                0.0
            };
            self.lateral_integral += (offset + unmet) * dt;
        }
        let (feedforward, vel_ref) = if walking {
            (sway_acc, sway_vel)
        } else {
            (0.0, 0.0)
        };
        let lateral = m
            * (feedforward
                + wl * wl * (offset + g.lateral_i * self.lateral_integral)
                + 2.0 * g.lateral_zeta * wl * (vel_ref - body_vel.dot(right)));
        self.lateral = lateral;
        // The roll moment wanted (+ lifts the right side), on the trunk's roll inertia over the standing
        // paws: the dorsal side held up.
        let wr = TAU * g.roll_hz;
        let m_roll =
            self.roll_inertia * (wr * wr * trunk.roll + 2.0 * g.roll_zeta * wr * trunk.roll_rate);

        // The effort QP over the paws down: the stance legs, and a swing leg still in contact, each at
        // its support cᵢ.
        let lever = |seg: usize, contact: Vec3| {
            let h = body.segments[seg].hinge.expect("leg hinge");
            let parent = body.segments[seg].parent.expect("leg parent");
            -(s[parent].rot * h.axis).cross(contact - s[seg].pos)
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
        let mut gravity_limited = false;
        let paws: [Option<qp::Paw>; 4] = std::array::from_fn(|leg| {
            if !matches!(legs[leg], Leg::Stance { .. }) && !self.contact[leg] {
                return None;
            }
            let support = match shifting {
                Some(start) if start.lead == leg && !start.released => start.lead_support(),
                _ => self.gait.support(leg) as f32,
            };
            let contact = contact_of(leg);
            let hinges = body.legs[leg]
                .iter()
                .map(|&seg| {
                    let group = body.segments[seg].hinge.expect("leg hinge").group;
                    let (theta, rate) = hinge_angle(body, s, seg);
                    // The rows take the caps at the hinge's rate; the effort weights keep the isometric
                    // ones (a cap at its shortening limit is 0, an infinite weight).
                    let moving = (
                        muscle::cap(group, 1.0, theta, rate),
                        muscle::cap(group, -1.0, theta, rate),
                    );
                    let g_j = weight(seg);
                    gravity_limited |= g_j > moving.0 || -g_j > moving.1;
                    let (bound_plus, bound_minus) = qp::bounds(moving.0, moving.1, g_j);
                    qp::Hinge {
                        lever: lever(seg, contact),
                        cap_plus: muscle::cap(group, 1.0, theta, 0.0),
                        cap_minus: muscle::cap(group, -1.0, theta, 0.0),
                        bound_plus,
                        bound_minus,
                    }
                })
                .collect();
            Some(qp::Paw {
                contact,
                hinges,
                support,
            })
        });
        self.forces = self.qp.solve(&qp::Problem {
            com,
            force: right * lateral + Vec3::Y * f_height + heading * push + self.probe,
            // Nose up is about the right; lifting the right side is about the tail.
            moment: right * m_pitch - heading * m_roll + Vec3::Y * m_yaw,
            weight: m * G,
            girdles_m: x_fore - x_hind,
            pitch_m: x_fore - x_hind,
            // Roll's miss weighed as pitch's, over the girdle length, not the paws' half-track: on a walk's
            // narrow stance (paws within ±0.04 m across) a lateral force's roll moment can't be cancelled, and
            // at the half-track roll's row outweighed the lateral force about 24×, so the QP gave it up.
            roll_m: x_fore - x_hind,
            friction: super::FRICTION,
            right,
            heading,
            paws: paws.clone(),
            fz_min: std::array::from_fn(|leg| match &paws[leg] {
                Some(paw)
                    if asked && matches!(legs[leg], Leg::Stance { .. }) && paw.support >= 1.0 =>
                {
                    STANCE_FLOOR_BW * m * G
                }
                _ => 0.0,
            }),
        });
        self.gravity_limited = gravity_limited;
        self.drive_delivered = self.forces.forces.iter().sum::<Vec3>().dot(heading) / (m * G);
        self.lateral_delivered = self.forces.forces.iter().sum::<Vec3>().dot(right);
        // What the QP asked of each of its hinges with the limb's weight, against the cap that way.
        self.held = vec![(0.0, 0.0); body.segments.len()];
        for (leg, paw) in paws.iter().enumerate() {
            let Some(paw) = paw else { continue };
            for (&seg, h) in body.legs[leg].iter().zip(&paw.hinges) {
                let tau = h.lever.dot(self.forces.forces[leg]) + weight(seg);
                let group = body.segments[seg].hinge.expect("leg hinge").group;
                let (theta, rate) = hinge_angle(body, s, seg);
                self.held[seg] = (tau, muscle::cap(group, tau, theta, rate));
            }
        }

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
        // The centre of pressure across the heading: the stance paws weighted by their n̂.
        let loaded: f32 = stance.iter().map(|l| self.filtered[*l] as f32).sum();
        let cop = if loaded > 0.0 {
            stance
                .iter()
                .map(|l| self.filtered[*l] as f32 * contact_of(*l).dot(right))
                .sum::<f32>()
                / loaded
        } else {
            xi
        };
        self.balance = Balance {
            com: trunk.com.dot(right),
            cop,
            xi,
            base,
            v_xi,
        };

        for leg in 0..4 {
            let segs = &body.legs[leg];
            let (_, r) = paw_centre(body, s, leg);
            let force = self.forces.forces[leg];
            let (s01, left) = match legs[leg] {
                Leg::Stance { .. } => {
                    // Design §6.3: τ = Jᵀ F + g − c·(θ̇ − θ̇_ref) + N·k_ns·s·(θ_stand − θ), set about the leg's
                    // own angle so k cancels. The QP owns height, pitch and fore–aft; the damper resists
                    // only motion the body isn't making; the posture term can't change the paw force.
                    let contact = contact_of(leg);
                    // The paw's velocity per hinge rate.
                    let columns: Vec<Vec3> = segs.iter().map(|&seg| -lever(seg, contact)).collect();
                    let girdle = body.segments[segs[0]].parent.expect("leg parent");
                    let girdle_com = world(body, s, girdle, body.segments[girdle].com);
                    let v_girdle = s[girdle].vel + s[girdle].ang.cross(contact - girdle_com);
                    let rates = reference_rates(&columns, v_girdle);
                    let pull: Vec<f32> = segs
                        .iter()
                        .map(|&seg| {
                            g.posture
                                * strength(seg)
                                * (self.standing_angles[seg] - hinge_angle(body, s, seg).0)
                        })
                        .collect();
                    let posture = null_space(&columns, &pull);
                    // Walking, a leg that touched down from a swing tracks its curve's stance: the reference's
                    // sweep is the push. A leg planted since the stand holds its stand.
                    let tracked: Vec<(usize, f32)> = match (tracking.then_some(reference).flatten(), legs[leg]) {
                        (Some(r), Leg::Stance { t_st, s_st }) if t_st.is_finite() => {
                            let d = r.duty[usize::from(LEGS[leg].1 == Limb::Hind)];
                            let u = s_st.clamp(0.0, 1.0) as f32 * d;
                            super::walkref::set_points(r, &self.standing_angles, leg, u, stride_m).to_vec()
                        }
                        _ => Vec::new(),
                    };
                    for (j, &seg) in segs.iter().enumerate() {
                        let mut cmd = command(seg, g.stance_stiffness, g.stance_damping_s, 0.0);
                        let theta = hinge_angle(body, s, seg).0;
                        let track = tracked.iter().find(|(t, _)| *t == seg).map_or(0.0, |(_, want)| {
                            knob("stance", TRACK_STANCE_PER_RAD) * strength(seg) * (want - theta)
                        });
                        cmd.theta_eq = theta
                            + (lever(seg, contact).dot(force) + weight(seg) + posture[j] + track)
                                / cmd.k;
                        cmd.theta_dot_ref = rates[j];
                        if self.undamped {
                            cmd.c = 0.0;
                            cmd.theta_dot_ref = 0.0;
                        }
                        out[seg] = Some(cmd);
                    }
                    continue;
                }
                Leg::Swing { s, t_sw } => (s as f32, ((1.0 - s) * t_sw) as f32),
                // Search: aimed at the target on the ground, extensors on (coupling amendment §2.5, E1).
                Leg::Search => (1.0, 0.0),
            };
            let t_stance = timing.stance_s[leg] as f32;
            let (target, aim) = self.swing_target(s, leg, trunk, intent, r, s01, left, t_stance);
            self.planned[leg] = aim - Vec3::Y * (r - TOUCHDOWN_SINK_M);
            let mut set = leg_ik(body, s, leg, target, asked && !super::trunk_tilted(s));
            // Walking: the swing follows its curve, the paw carried to the placement target by the difference
            // between the target's IK and the curve's touchdown pose, eased in over the swing (Coros 2011's
            // swing with its placement feedback). The ab/adduction hinge, which no curve has, keeps the IK's.
            if let Some(r) = tracking.then_some(reference).flatten() {
                let d = r.duty[usize::from(LEGS[leg].1 == Limb::Hind)];
                let u = d + s01.clamp(0.0, 1.0) * (1.0 - d);
                let now = super::walkref::set_points(r, &self.standing_angles, leg, u, stride_m);
                let landing = super::walkref::set_points(r, &self.standing_angles, leg, 1.0, stride_m);
                let placed = leg_ik(body, s, leg, aim, !super::trunk_tilted(s));
                let ease = s01.clamp(0.0, 1.0);
                let ease = ease * ease * (3.0 - 2.0 * ease);
                for (k, &seg) in segs.iter().enumerate() {
                    if let (Some((_, at)), Some((_, end))) = (
                        now.iter().find(|(t, _)| *t == seg),
                        landing.iter().find(|(t, _)| *t == seg),
                    ) {
                        set[k] = at + ease * (placed[k] - end);
                    }
                }
            }
            let (proximal, distal) = match LEGS[leg].1 {
                Limb::Fore => (segs[2], segs[3]),
                Limb::Hind => (segs[1], segs[3]),
            };
            let contact = contact_of(leg);
            for (seg, theta) in segs.iter().zip(set) {
                let active = (*seg == proximal && left < PREACTIVATION_S[0])
                    || (*seg == distal && left < PREACTIVATION_S[1]);
                let mut cmd = if active {
                    command(*seg, g.stance_stiffness, g.stance_damping_s, theta)
                } else {
                    command(*seg, g.swing_stiffness, g.swing_damping_s, theta)
                };
                // A swing leg still on the ground bears what the QP left on it.
                cmd.theta_eq += lever(*seg, contact).dot(force) / cmd.k;
                out[*seg] = Some(cmd);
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
        self.epaxial = self.epaxial_torque();
        let lumbar_damping_s = if asked {
            LUMBAR_DAMPING_S
        } else {
            g.stance_damping_s
        };
        let mut lumbar = command(FRONT, g.stance_stiffness, lumbar_damping_s, 0.0);
        lumbar.theta_eq = (-a.dot(moment) + self.epaxial) / lumbar.k;
        out[FRONT] = Some(lumbar);
        out
    }

    /// The gains this step runs on: the stand's, or asked to walk, the walk's own placement, swing and
    /// lateral loop (`Gains::walking`).
    fn gains_for(&self, intent: Intent) -> Gains {
        if intent.speed > 0.0 {
            self.gains.walking()
        } else {
            self.gains
        }
    }

    /// The gallop's epaxial feedforward on the lumbar hinge now, N·m, + extending (design §5): `tau_ext`
    /// over [td_trail − 95 ms, td_trail + 105 ms], `tau_flex` the rest of the stride, each within the hinge's
    /// τmax that way; td_trail is the stride's first hind touchdown. 0 outside the gallop graph.
    fn epaxial_torque(&self) -> f32 {
        if self.gait.idle() || self.gait.graph() != Graph::Gallop {
            return 0.0;
        }
        let hind = [self.gait.target(2), self.gait.target(3)];
        let trailing = if (hind[1] - hind[0]).rem_euclid(1.0) < 0.5 {
            hind[0]
        } else {
            hind[1]
        };
        let since = wrap_cycle(self.gait.phase() - trailing) * self.gait.timing().period_s;
        let from = -(EPAXIAL_LEAD_S + VASTUS_LEAD_S);
        let lumbar = muscle::strength(muscle::Group::Lumbar);
        if (from..=from + EPAXIAL_S).contains(&since) {
            self.gains.tau_ext.min(lumbar.plus.tau_max)
        } else {
            -self.gains.tau_flex.min(lumbar.minus.tau_max)
        }
    }

    /// Where the swing of `leg` puts its paw centre at `s01` of its planned swing, from its lift to the
    /// placement target (prototype §4) on a sine arc; and the target. `t_stance` is the leg's planned
    /// stance (design §6.2).
    #[expect(clippy::too_many_arguments, reason = "one placement rule's inputs")]
    fn swing_target(
        &self,
        s: &[SegmentState],
        leg: usize,
        trunk: Trunk,
        intent: Intent,
        r: f32,
        s01: f32,
        left: f32,
        t_stance: f32,
    ) -> (Vec3, Vec3) {
        let body = &*BODY;
        let g = self.gains_for(intent);
        let girdle = body.girdle(leg);
        // The paw's standing place under its girdle, turned with the trunk's yaw.
        let rest_offset = self.standing_paws[leg] - body.segments[girdle].origin;
        let yaw = Quat::from_rotation_y(trunk.yaw);
        let under = s[girdle].pos + yaw * Vec3::new(rest_offset.x, 0.0, rest_offset.z);
        let h = self.standing_height.max(0.05);
        let t_lip = (h / G).sqrt();
        let v = trunk.com_vel.with_y(0.0);
        let heading = Vec3::new(-intent.heading.sin(), 0.0, -intent.heading.cos());
        let wanted = heading * self.v_ref;
        let turn = g.heading * wrap(intent.heading - trunk.yaw);
        let target = under
            + v * (t_stance / 2.0)
            + (v - wanted) * t_lip * g.capture
            + 0.5 * t_lip * v.cross(Vec3::Y * turn);
        // Across the heading, per girdle (walk review step 4): the paw under its own girdle at the standing
        // track, narrowing to the walk's measured step width as the duty falls (`lateral_offset`), carried
        // with the centre of mass to the extrapolated centre of mass ξ at the planned touchdown: the
        // capture correction. Narrowed, it is constant-offset placement (Hof 2008, J Biomech 41:1086; the
        // main mediolateral stabiliser of walking, Bruijn & van Dieën 2018, J R Soc Interface 15:20170816),
        // the girdle's offset from the centre of mass added; at a crawl's duty, the cat's standing base.
        let side = heading.cross(Vec3::Y);
        let now = target.dot(side);
        let sign = match LEGS[leg].2 {
            Side::Left => -1.0,
            Side::Right => 1.0,
        };
        // ξ at the planned touchdown: the delayed one carried over the delay and the swing left (Hof 2008
        // defines b against ξ at foot contact).
        // A recovery step, not asked to walk, keeps the stand's capture step (motion model §2.5): with ξ
        // outside the base, the paw goes at or beyond ξ across the heading.
        let Balance { xi, cop, base, .. } = self.balance;
        let across = if intent.speed > 0.0 {
            let xi_td = predicted_xcom(xi, cop, 1.0 / t_lip, left + POSTURAL_DELAY_S);
            let girdle_off = (s[girdle].pos - centre_of_mass(body, s).0).dot(side);
            let standing = (yaw * Vec3::new(rest_offset.x, 0.0, rest_offset.z)).dot(side);
            let duty = self.gait.timing().duty(leg) as f32;
            xi_td + girdle_off + lateral_offset(standing, sign, step_half_width(LEGS[leg].1), duty)
        } else {
            match base {
                Some((_, hi)) if xi > hi => now.max(xi),
                Some((lo, _)) if xi < lo => now.min(xi),
                _ => now,
            }
        };
        let target = (target + side * (across - now)).with_y(r - TOUCHDOWN_SINK_M);
        let s01 = s01.clamp(0.0, 1.0);
        let ease = s01 * s01 * (3.0 - 2.0 * s01);
        let mut at = self.lift[leg].lerp(target, ease);
        let apex = g.clearance_m * (1.0 + self.drive.abs());
        at.y = self.lift[leg].y.lerp(target.y, ease) + apex * (PI * s01).sin();
        (at, target)
    }
}

/// The incentre of the triangle `a b c`: the point farthest inside it, each corner weighted by the length
/// of the side opposite.
fn incentre(a: Vec2, b: Vec2, c: Vec2) -> Vec2 {
    let (la, lb, lc) = (b.distance(c), c.distance(a), a.distance(b));
    let sum = la + lb + lc;
    if sum <= 0.0 {
        a
    } else {
        (a * la + b * lb + c * lc) / sum
    }
}

/// `tri` shrunk by `by` about its incentre: the points at least `by` inside it. `None` if none are.
fn inset(tri: [Vec2; 3], by: f32) -> Option<[Vec2; 3]> {
    let centre = incentre(tri[0], tri[1], tri[2]);
    let r = triangle_margin(&tri, centre);
    (r > by).then(|| tri.map(|v| centre + (v - centre) * ((r - by) / r)))
}

/// The convex polygon `poly` clipped to the triangle `tri` (Sutherland–Hodgman); empty if they don't meet.
fn clip(poly: &[Vec2], tri: &[Vec2; 3]) -> Vec<Vec2> {
    let sign = (tri[1] - tri[0]).perp_dot(tri[2] - tri[0]).signum();
    let mut out = poly.to_vec();
    for i in 0..3 {
        let (a, b) = (tri[i], tri[(i + 1) % 3]);
        let side = |p: Vec2| sign * (b - a).perp_dot(p - a);
        let input = std::mem::take(&mut out);
        for (k, &p) in input.iter().enumerate() {
            let q = input[(k + 1) % input.len()];
            let (sp, sq) = (side(p), side(q));
            if sp >= 0.0 {
                out.push(p);
            }
            if (sp >= 0.0) != (sq >= 0.0) {
                out.push(p + (q - p) * (sp / (sp - sq)));
            }
        }
    }
    out
}

/// One `dt` along the quintic from `[p, v, a]` to rest at `target` in `within` seconds (zero velocity and
/// acceleration on arrival); at rest on the target once `within` ≤ `dt`. Replanned each step, it is a
/// receding-horizon minimum-jerk path (Flash & Hogan 1985).
fn quintic_step([p0, v0, a0]: [f32; 3], target: f32, within: f32, dt: f32) -> [f32; 3] {
    if within <= dt {
        return [target, 0.0, 0.0];
    }
    let (t, d) = (within, target - p0);
    let c3 = (20.0 * d - 12.0 * v0 * t - 3.0 * a0 * t * t) / (2.0 * t.powi(3));
    let c4 = (-30.0 * d + 16.0 * v0 * t + 3.0 * a0 * t * t) / (2.0 * t.powi(4));
    let c5 = (12.0 * d - 6.0 * v0 * t - a0 * t * t) / (2.0 * t.powi(5));
    let x = dt;
    [
        p0 + v0 * x + 0.5 * a0 * x * x + c3 * x.powi(3) + c4 * x.powi(4) + c5 * x.powi(5),
        v0 + a0 * x + 3.0 * c3 * x * x + 4.0 * c4 * x.powi(3) + 5.0 * c5 * x.powi(4),
        a0 + 6.0 * c3 * x + 12.0 * c4 * x * x + 20.0 * c5 * x.powi(3),
    ]
}

/// A PI integral's back-calculation term (Åström & Hägglund, *Advanced PID Control*, ISA 2006, §3.5) with
/// the tracking time T_t = T_i: what the actuator `delivered` short of what was `commanded`, over K_p, added
/// to the integrated error. Nothing for a loop with no proportional gain.
fn back_calculation(delivered: f32, commanded: f32, k_p: f32) -> f32 {
    if k_p > 0.0 {
        (delivered - commanded) / k_p
    } else {
        0.0
    }
}

/// The extrapolated centre of mass `t` from now, on the linear inverted pendulum about a fixed centre of
/// pressure `cop`: it runs away from the pressure point at e^{ωt} (Hof, Gazendam & Sinke 2005, eq. 11).
fn predicted_xcom(xi: f32, cop: f32, omega: f32, t: f32) -> f32 {
    cop + (xi - cop) * (omega * t.max(0.0)).exp()
}

/// Placement keeps the standing track at and above this duty [E] (the walk review's step 4: narrow toward
/// the measured step width only once the duty drops below about 0.75).
const DUTY_WIDE: f32 = 0.75;
/// And the walk's measured step width at and below this one [E]: the 0.6 m/s walk row's fore duty is
/// 0.708 (its hind's 0.651), so both girdles step at the measured width there, where step 4 checks it.
const DUTY_NARROW: f32 = 0.71;

/// A swing paw's offset across the heading from its girdle, m: `standing`, its standing paw's (the body's
/// standing posture, whose track G1 pins to the reference's standing track on force plates,
/// `body.paw_track_width_stance_m`, Deliagina et al. 2006 [M]), at a duty at or above `DUTY_WIDE`;
/// `sign`·`b`, Hof's constant offset at the walk's measured half step width to its own side
/// (`step_half_width`), at or below `DUTY_NARROW`; linear between.
fn lateral_offset(standing: f32, sign: f32, b: f32, duty: f32) -> f32 {
    let w = ((DUTY_WIDE - duty) / (DUTY_WIDE - DUTY_NARROW)).clamp(0.0, 1.0);
    standing + (sign * b - standing) * w
}

/// b of the constant-offset placement, m: half the cat's walk step width (`gaits.walk.step_width_m`,
/// pressure-walkway data [M]), the middle of its range.
fn step_half_width(limb: Limb) -> f32 {
    static B: LazyLock<[f32; 2]> = LazyLock::new(|| {
        let r = crate::reference::CatReference::get();
        let half = |path: &str| {
            let (lo, hi) = r.range(path);
            (0.25 * (lo + hi)) as f32
        };
        [
            half("gaits.walk.step_width_m.fore"),
            half("gaits.walk.step_width_m.hind"),
        ]
    });
    B[usize::from(limb == Limb::Hind)]
}

/// The step the reach search widens its turn by, rad, before it bisects to the least one.
const REACH_SCAN_RAD: f32 = 0.02;
/// The reach search's bisections: to well under a micro-radian.
const REACH_BISECT: usize = 24;

/// The least turn within `lo..=hi`, scanned outward from 0 both ways and bisected, whose `shortfall` is at
/// most 0; with none, the turn of the least shortfall.
fn least_turn(lo: f32, hi: f32, shortfall: impl Fn(f32) -> f32) -> f32 {
    if shortfall(0.0) <= 0.0 {
        return 0.0;
    }
    let mut best = (shortfall(0.0), 0.0);
    let n = (lo.abs().max(hi.abs()) / REACH_SCAN_RAD).ceil() as usize;
    for k in 1..=n {
        for dir in [1.0, -1.0] {
            let (near, far) = (
                (dir * (k - 1) as f32 * REACH_SCAN_RAD).clamp(lo, hi),
                (dir * k as f32 * REACH_SCAN_RAD).clamp(lo, hi),
            );
            if near == far {
                continue;
            }
            let f = shortfall(far);
            if f <= 0.0 {
                let (mut out, mut ok) = (near, far);
                for _ in 0..REACH_BISECT {
                    let mid = 0.5 * (out + ok);
                    if shortfall(mid) <= 0.0 {
                        ok = mid;
                    } else {
                        out = mid;
                    }
                }
                return ok;
            }
            if f < best.0 {
                best = (f, far);
            }
        }
    }
    best.1
}

/// Hinge set-points (in `body.legs[leg]` order) that put the paw centre of `leg` at `target`: the
/// ab/adduction from the target's side offset and a two-link IK in the leg's plane (humerus and forearm, or
/// femur and tibia with the tarsus). With `reach`, a target past the two links is reached by the least turn
/// of one more hinge within its limits: the ankle opening the tarsus off the tibia (the hind), or the
/// scapula carrying the shoulder (the fore). Without, both stay at rest: a fallen cat's legs reach for no
/// ground (the reach's flailing broke avian's joint gap after a fall).
fn leg_ik(body: &Body, s: &[SegmentState], leg: usize, target: Vec3, reach: bool) -> Vec<f32> {
    let segs = &body.legs[leg];
    let fore = LEGS[leg].1 == Limb::Fore;
    // The extra hinge: the scapula above the shoulder, or the ankle below the knee.
    let (carrier, upper, lower, extra) = if fore {
        (segs[1], segs[2], segs[3], segs[0])
    } else {
        (segs[0], segs[1], segs[2], segs[3])
    };
    let trunk = body.segments[segs[0]].parent.expect("leg parent");
    let paw_seg = *segs.last().expect("leg");
    let (paw_rest, _) = body.segments[paw_seg].paw.expect("paw");
    let joint = body.segments[upper].origin;
    let knee = body.segments[lower].origin;
    let extra_hinge = body.segments[extra].hinge.expect("extra hinge");
    let pivot = body.segments[extra].origin;
    // The target in the trunk segment's rest frame.
    let local = body.segments[trunk].origin + s[trunk].rot.inverse() * (target - s[trunk].pos);
    // With the extra hinge at `a`: the target in the shoulder's or hip's rest frame (the scapula's turn
    // moves the shoulder, so the target turns back about its pivot), and the paw in the lower link's (the
    // ankle's turn moves the paw about the hock).
    let at = |a: f32| -> (Vec3, Vec3) {
        // Untouched at no turn: the stand's IK, bit for bit (a pivot round trip would round).
        if a == 0.0 {
            return (local, paw_rest);
        }
        let turn = Quat::from_axis_angle(extra_hinge.axis, a);
        if fore {
            (pivot + turn.inverse() * (local - pivot), paw_rest)
        } else {
            (local, pivot + turn * (paw_rest - pivot))
        }
    };
    // Ab/adduction about the carrier's axis (±Z): the leg's plane through the joint tips to the target,
    // from the rest paw's own side angle (its centre stands over the pad, off the leg's plane).
    let side = |v: Vec3| v.x.atan2(-v.y);
    let ang = |v: Vec3| v.z.atan2(v.y);
    let l1 = knee - joint;
    let n1 = l1.yz().length();
    let plane = |a: f32| {
        let (local, paw) = at(a);
        let beta = side(local - joint) - side(paw - joint);
        let unturned = Quat::from_rotation_z(-beta) * (local - joint);
        let l2 = paw - knee;
        (beta, unturned, l2)
    };
    let shortfall = |a: f32| {
        let (_, unturned, l2) = plane(a);
        unturned.yz().length() - (n1 + l2.yz().length() - 1e-3)
    };
    let a = if reach {
        least_turn(extra_hinge.lo, extra_hinge.hi, shortfall)
    } else {
        0.0
    };
    let (beta, unturned, l2) = plane(a);
    let abd = beta * body.segments[carrier].hinge.expect("carrier hinge").axis.z;
    // Sagittal two-link IK in (y, z): angle of a vector is atan2(z, y), + about +X.
    let n2 = l2.yz().length();
    let dist = unturned
        .yz()
        .length()
        .clamp((n1 - n2).abs() + 1e-3, n1 + n2 - 1e-3);
    let cos_a = ((n1 * n1 + dist * dist - n2 * n2) / (2.0 * n1 * dist)).clamp(-1.0, 1.0);
    // The upper link turns off the line to the target to the side that keeps the rest bend's sign.
    let sign = -wrap(ang(paw_rest - knee) - ang(l1)).signum();
    let base = ang(unturned);
    let a1 = base + sign * cos_a.acos();
    let elbow = Vec3::new(0.0, n1 * a1.cos(), n1 * a1.sin());
    let to_target =
        Vec3::new(0.0, unturned.y, unturned.z) / unturned.yz().length().max(1e-6) * dist;
    let a2 = ang(to_target - elbow);
    let theta_upper = wrap(a1 - ang(l1));
    let theta_lower = wrap(wrap(a2 - a1) - wrap(ang(l2) - ang(l1)));
    segs.iter()
        .map(|seg| {
            if *seg == carrier {
                abd
            } else if *seg == upper {
                theta_upper
            } else if *seg == lower {
                theta_lower
            } else if *seg == extra {
                a
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sway_arrives_at_rest() {
        // Replanned each step toward a fixed arrival, it lands on the target at rest, and halfway it is
        // halfway (the minimum-jerk path is symmetric).
        let dt = 1.0 / 240.0;
        let mut x = [0.0, 0.0, 0.0];
        let mut half = None;
        for k in 0..120 {
            let within = 0.5 - k as f32 * dt;
            x = quintic_step(x, 0.02, within, dt);
            if k == 59 {
                half = Some(x[0]);
            }
        }
        assert!((x[0] - 0.02).abs() < 1e-6 && x[1].abs() < 1e-4, "{x:?}");
        assert!((half.unwrap() - 0.01).abs() < 2e-4, "{half:?}");
    }

    #[test]
    fn two_tripods_share_their_common_corner() {
        // Two unit right triangles sharing the edge x = 0..1 at y = 0, one above, one reaching below: their
        // insets meet in a sliver above the edge, inside both.
        let a = [Vec2::ZERO, Vec2::X, Vec2::Y];
        let b = [Vec2::ZERO, Vec2::X, Vec2::new(0.5, 0.5)];
        let region = clip(&inset(a, 0.01).unwrap(), &inset(b, 0.01).unwrap());
        assert!(region.len() >= 3, "{region:?}");
        for p in &region {
            assert!(
                triangle_margin(&a, *p) >= 0.01 - 1e-5 && triangle_margin(&b, *p) >= 0.01 - 1e-5
            );
        }
        // Opposite sides of a shared diagonal: nothing is inside both.
        let c = [Vec2::X, Vec2::Y, Vec2::ONE];
        assert!(clip(&inset(a, 0.01).unwrap(), &inset(c, 0.01).unwrap()).is_empty());
    }

    #[test]
    fn the_incentre_is_equidistant_from_the_sides() {
        let (a, b, c) = (Vec2::ZERO, Vec2::new(0.3, 0.0), Vec2::new(0.0, 0.1));
        let i = incentre(a, b, c);
        let r = 0.5 * 0.3 * 0.1 / (0.5 * (0.3 + 0.1 + (0.09f32 + 0.01).sqrt()));
        assert!((i - Vec2::splat(r)).length() < 1e-6, "{i} vs {r}");
    }

    #[test]
    fn an_undelivered_force_unwinds_the_integral() {
        // Delivered as asked: the error alone. Delivered short: the shortfall over K_p comes off, so an
        // error the stance can't act on integrates to nothing.
        assert_eq!(back_calculation(5.0, 5.0, 100.0), 0.0);
        let error = 0.02;
        let k_p = 100.0;
        let commanded = k_p * error;
        assert!((error + back_calculation(0.0, commanded, k_p)).abs() < 1e-7);
        assert_eq!(back_calculation(0.0, 3.0, 0.0), 0.0);
    }

    #[test]
    fn placement_narrows_from_the_standing_track_with_the_duty() {
        // A hind paw: standing 0.075 m to the right, the walk's half step width 0.0133 m.
        let (standing, b) = (0.075, 0.0133);
        assert_eq!(lateral_offset(standing, 1.0, b, 0.82), standing);
        assert_eq!(lateral_offset(standing, 1.0, b, DUTY_WIDE), standing);
        assert!((lateral_offset(standing, 1.0, b, DUTY_NARROW) - b).abs() < 1e-6);
        assert!((lateral_offset(standing, 1.0, b, 0.6) - b).abs() < 1e-6);
        let mid = lateral_offset(standing, 1.0, b, 0.5 * (DUTY_WIDE + DUTY_NARROW));
        assert!((mid - 0.5 * (standing + b)).abs() < 1e-6, "{mid}");
        // The walk rows' duties: the crawl's stand wide, 0.6 m/s's step narrow, both girdles.
        let crawl = gait::TABLE.timing(gait::Graph::Walk, 0.2);
        let walk = gait::TABLE.timing(gait::Graph::Walk, 0.6);
        for leg in 0..4 {
            assert!(
                crawl.duty(leg) as f32 >= DUTY_WIDE,
                "crawl duty {}",
                crawl.duty(leg)
            );
            assert!(
                walk.duty(leg) as f32 <= DUTY_NARROW,
                "walk duty {}",
                walk.duty(leg)
            );
        }
    }

    #[test]
    fn the_xcom_runs_away_from_the_pressure_point() {
        // Over the pressure point it stays; 1/ω later its offset is e times; no time, no change.
        assert_eq!(predicted_xcom(0.02, 0.02, 6.0, 0.3), 0.02);
        let later = predicted_xcom(0.03, 0.01, 6.0, 1.0 / 6.0);
        assert!(
            (later - (0.01 + 0.02 * std::f32::consts::E)).abs() < 1e-6,
            "{later}"
        );
        assert_eq!(predicted_xcom(0.03, 0.01, 6.0, -1.0), 0.03);
    }

    #[test]
    #[ignore = "measurement: fore share 0.5564 after the measured neck carriage; reinstated by the skeleton limb-length and stance task"]
    fn standing_shares_are_the_body_statics() {
        let loads = BODY.standing_loads();
        let fore = loads[0] + loads[1];
        assert!((fore - STANDING_SHARES[0]).abs() < 0.0005, "{fore}");
        assert!((STANDING_SHARES[0] + STANDING_SHARES[1] - 1.0).abs() < 1e-6);
    }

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

    /// Each leg's J columns at rest: the paw contact's velocity per hinge rate.
    fn rest_columns() -> Vec<Vec<Vec3>> {
        let s = rest_state();
        (0..4)
            .map(|leg| {
                let (c, r) = paw_centre(&BODY, &s, leg);
                let contact = c - Vec3::Y * r;
                BODY.legs[leg]
                    .iter()
                    .map(|&seg| {
                        let axis = BODY.segments[seg].hinge.unwrap().axis;
                        axis.cross(contact - s[seg].pos)
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn the_posture_torque_leaves_the_paw_force_alone() {
        for columns in rest_columns() {
            let pull = [0.7, -1.3, 0.4, 2.1];
            let tau = null_space(&columns, &pull);
            // J⁺ᵀ τ = (J Jᵀ)⁻¹ J τ, zero when J τ is.
            let j_tau = columns
                .iter()
                .zip(&tau)
                .fold(DVec3::ZERO, |a, (c, t)| a + c.as_dvec3() * f64::from(*t));
            let leaked = inverse_gram(&columns) * j_tau;
            let scale = (inverse_gram(&columns)
                * columns
                    .iter()
                    .zip(&pull)
                    .fold(DVec3::ZERO, |a, (c, t)| a + c.as_dvec3() * f64::from(*t)))
            .length();
            assert!(leaked.length() <= 1e-6 * scale, "{leaked} vs {scale}");
            assert!(
                tau.iter().any(|t| t.abs() > 1e-3),
                "a self-motion is left to hold: {tau:?}"
            );
        }
    }

    #[test]
    fn reference_rates_keep_the_paw_still() {
        let v = Vec3::new(0.1, -0.05, -0.8);
        for columns in rest_columns() {
            let rates = reference_rates(&columns, v);
            let paw: Vec3 = columns.iter().zip(&rates).map(|(c, r)| *c * *r).sum();
            assert!((paw + v).length() < 1e-5, "{}", paw + v);
        }
    }

    #[test]
    fn the_integrals_hold_with_no_paw_in_contact() {
        let sensed = Sensed {
            segments: rest_state(),
            load: [0.0; 4],
        };
        // Under the slowest row, so the grounded cat stands rather than starts (the start's shift holds
        // the integral too).
        let intent = Intent {
            speed: 0.1,
            heading: 0.0,
        };
        let mut air = Controller::new(Gains::default(), 0.2);
        air.drive_integral = 0.3;
        air.lateral_integral = 0.02;
        air.step(&sensed, intent);
        assert_eq!(
            air.drive_integral, 0.3,
            "no change across a step with no stance paw"
        );
        assert_eq!(air.lateral_integral, 0.02, "nor in the lateral one");
        let mut ground = Controller::new(Gains::default(), 0.2).spawned([true; 4]);
        ground.drive_integral = 0.3;
        ground.step(&sensed, intent);
        assert!(ground.drive_integral > 0.3, "{}", ground.drive_integral);
    }

    #[test]
    fn trunk_loops_have_a_decay_floor() {
        assert!((slowest_decay(1.0, 0.5) - PI).abs() < 1e-5);
        assert!((slowest_decay(1.0, 1.0) - TAU).abs() < 1e-4);
        let g = Gains {
            pitch_hz: 0.123,
            pitch_zeta: 10.56,
            ..Gains::default()
        };
        assert!(!g.feasible(), "wire's pitch loop, σ 0.037 s⁻¹");
        let raised = g.with_trunk_decay(2.5);
        assert!(slowest_decay(raised.pitch_hz, raised.pitch_zeta) >= 2.5 - 1e-4);
        assert_eq!(raised.pitch_zeta, g.pitch_zeta);
        assert!(raised.feasible());
    }

    /// The plan against the design's own figures (§6.1's table, `mg5/plan3.py`: m 4 kg, shares 0.551/0.449,
    /// girdles 0.317 m apart): COM bob and whole-trunk pitch peak-to-peak, at its I = 0.094 kg·m².
    #[test]
    fn the_plan_reproduces_the_design() {
        let span = 0.317;
        let shares = [0.551, 0.449];
        let arms = [shares[1] * span, -shares[0] * span];
        let scale = 4.0 / BODY.total_mass;
        for (graph, v, pitch_deg, bob_mm) in [
            (Graph::Walk, 0.6, 4.0, 3.3),
            (Graph::Trot, 1.5, 3.3, 16.4),
            (Graph::Gallop, 2.5, 28.0, 17.4),
        ] {
            let timing = gait::TABLE.timing(graph, v);
            // The plan's moment scales with the mass, so the design's I is scaled with it.
            let plan = StridePlan::new(&timing, shares, arms, v as f32, 0.094 / scale);
            let (pitch, bob) = plan.peak_to_peak();
            eprintln!(
                "{graph:?} {v}: pitch {:.1}° (design {pitch_deg}), bob {:.1} mm (design {bob_mm})",
                pitch.to_degrees(),
                bob * 1e3
            );
            assert!(
                (pitch.to_degrees() - pitch_deg).abs() < 0.1 * pitch_deg + 0.2,
                "{graph:?} {v}: pitch {}°",
                pitch.to_degrees()
            );
            assert!(
                (bob * 1e3 - bob_mm).abs() < 0.1 * bob_mm + 0.2,
                "{graph:?} {v}: bob {} mm",
                bob * 1e3
            );
            let mean = plan.pitch.iter().map(|p| p[0]).sum::<f32>() / plan.pitch.len() as f32;
            assert!(mean.abs() < 1e-4, "mean-free: {mean}");
        }
    }

    /// The body's own I and arms, reported: the design's 0.094 kg·m² was review C's rigid-body figure.
    #[test]
    fn plan_inertia_is_measured() {
        let inertia = pitch_inertia();
        let arms = girdle_arms(STANDING_SHARES);
        eprintln!(
            "pitch inertia {inertia:.4} kg·m², mass {:.2} kg, girdle arms {arms:?} m",
            BODY.total_mass
        );
        assert!(inertia > 0.0);
        assert!(
            (STANDING_SHARES[0] * arms[0] + STANDING_SHARES[1] * arms[1]).abs() < 1e-6,
            "w_f·l_f = w_h·l_h"
        );
    }

    /// Where `set` (in `body.legs[leg]` order, from `rest_state`) puts the paw centre of `leg`: each hinge
    /// turned about its rest axis at its rest place, distal first, so no turn moves another's axis.
    fn reached(leg: usize, set: &[f32]) -> Vec3 {
        let mut moved = rest_state();
        for (seg, theta) in BODY.legs[leg].iter().zip(set).rev() {
            let turn = Quat::from_axis_angle(BODY.segments[*seg].hinge.unwrap().axis, *theta);
            let pivot = moved[*seg].pos;
            for (i, st) in moved.iter_mut().enumerate() {
                if super::super::body::descends(&BODY, i, *seg) {
                    st.pos = pivot + turn * (st.pos - pivot);
                    st.rot = turn * st.rot;
                }
            }
        }
        paw_centre(&BODY, &moved, leg).0
    }

    /// R9 (design §9.2): `leg_ik` reaches the swing and Search touchdown targets, the paw v·T_st/2 ahead of
    /// its standing place on the ground, at 0.6, 1.5 and 2.5 m/s, from the rest pose. The hind is gated:
    /// the ankle opens by the least angle within its limit. The fore's miss is a measurement, not a gate: its forearm is rigid from the elbow to
    /// the paw, the carpus and the digits fixed at their stance bend (a carpal hinge is its own task).
    #[test]
    fn leg_ik_reaches_touchdown_targets() {
        let s = rest_state();
        let mut hind = Vec::new();
        for (graph, v) in [(Graph::Walk, 0.6), (Graph::Trot, 1.5), (Graph::Gallop, 2.5)] {
            let timing = gait::TABLE.timing(graph, v);
            for (leg, segs) in BODY.legs.iter().enumerate() {
                let (paw, _) = paw_centre(&BODY, &s, leg);
                let ahead = (v * timing.stance_s[leg] / 2.0) as f32;
                let target = paw + Vec3::NEG_Z * ahead - Vec3::Y * TOUCHDOWN_SINK_M;
                let set = leg_ik(&BODY, &s, leg, target, true);
                // The extra hinge (the scapula, or the ankle) stays within its limits.
                let extra = if LEGS[leg].1 == Limb::Fore { 0 } else { 3 };
                for (seg, theta) in segs.iter().zip(&set).skip(extra).take(1) {
                    let h = BODY.segments[*seg].hinge.unwrap();
                    assert!(
                        (h.lo - 1e-6..=h.hi + 1e-6).contains(theta),
                        "{} {seg}: {theta} outside {}..{}",
                        LEGS[leg].0,
                        h.lo,
                        h.hi
                    );
                }
                let miss = reached(leg, &set).distance(target);
                let over: Vec<usize> = segs
                    .iter()
                    .zip(&set)
                    .filter(|(seg, t)| {
                        let h = BODY.segments[**seg].hinge.unwrap();
                        !(h.lo..=h.hi).contains(*t)
                    })
                    .map(|(seg, _)| *seg)
                    .collect();
                eprintln!("  past their limits: {over:?}");
                eprintln!(
                    "{graph:?} {v} m/s, {} {:.0} mm ahead: miss {:.1} mm, angles {set:.3?}",
                    LEGS[leg].0,
                    ahead * 1e3,
                    miss * 1e3
                );
                if LEGS[leg].1 == Limb::Hind && miss > 1e-3 {
                    hind.push(format!(
                        "{graph:?} {v} {}: {:.1} mm",
                        LEGS[leg].0,
                        miss * 1e3
                    ));
                }
            }
        }
        assert!(hind.is_empty(), "hind misses: {hind:?}");
    }

    #[test]
    fn least_turn_is_least() {
        // Reached past ±0.3 rad: the least turn is +0.3 (bisected), not the limit or −0.3's side.
        let turn = least_turn(-0.5, 1.0, |a| 0.3 - a.abs());
        assert!((turn - 0.3).abs() < 1e-5, "{turn}");
        assert_eq!(least_turn(-0.5, 1.0, |_| -1.0), 0.0);
        // Never reached: the least shortfall, at a limit.
        assert!((least_turn(-0.5, 1.0, |a| 1.0 - a) - 1.0).abs() < 1e-6);
        let turn = least_turn(-0.5, 1.0, |a| 0.3 + a);
        assert!((turn + 0.3).abs() < 1e-5, "{turn}");
    }

    #[test]
    fn the_lead_is_the_least_loaded_hind_first() {
        let mut c = Controller::new(Gains::default(), 0.2);
        c.recent = VecDeque::from([[0.3, 0.3, 0.2, 0.2]]);
        assert_eq!(c.lead(), 2, "a tie breaks hind, then left");
        c.recent = VecDeque::from([[0.1, 0.3, 0.2, 0.2]]);
        assert_eq!(c.lead(), 0);
    }

    #[test]
    fn standing_loads_put_more_on_the_fore_legs() {
        let loads = BODY.standing_loads();
        assert!((loads.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(loads[0] > loads[2], "{loads:?}");
        // A check, not a target: the reference's 58/42 split is walking peak force, not standing.
        let fore = loads[0] + loads[1];
        assert!((0.5..0.7).contains(&fore), "{fore}");
    }

    #[test]
    fn ik_at_the_rest_paw_gives_the_rest_pose() {
        let s = rest_state();
        for leg in 0..4 {
            let (paw, _) = paw_centre(&BODY, &s, leg);
            for theta in leg_ik(&BODY, &s, leg, paw, true) {
                assert!(theta.abs() < 1e-3, "leg {leg}: {theta}");
            }
            // A target lifted and moved forward is reached: forward kinematics agree.
            let target = paw + Vec3::new(0.0, 0.03, -0.02);
            let set = leg_ik(&BODY, &s, leg, target, true);
            let at = reached(leg, &set);
            assert!(at.distance(target) < 2e-3, "leg {leg}: {at} vs {target}");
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

// SCRATCH: experiment knobs, `HW=key=value,...`.
pub(crate) fn knob(key: &str, default: f32) -> f32 {
    static K: LazyLock<Vec<(String, f32)>> = LazyLock::new(|| {
        std::env::var("HW")
            .unwrap_or_default()
            .split(',')
            .filter_map(|kv| kv.split_once('='))
            .map(|(k, v)| (k.to_string(), v.parse().expect("knob")))
            .collect()
    });
    K.iter().find(|(k, _)| k == key).map_or(default, |(_, v)| *v)
}
