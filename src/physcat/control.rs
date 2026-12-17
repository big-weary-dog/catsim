//! The standing controller (design §3–§5): per-leg phase oscillators fed by paw load, stance virtual
//! forces shared over the stance legs by Jacobian transpose, swing legs aimed by foot placement through
//! closed-form IK, and the drive. Its outputs are hinge commands (`muscle::Command`); avian does the rest.
//!
//! - **Oscillator** (Owaki & Ishiguro 2017): φ̇ = ω(D) − σ̂·ω₀·n̂(t − 20 ms)·cos φ, swing on [0, π), stance
//!   on [π, 2π). It is the only phase rule.
//! - **Drive**: D = D_ff(v*) + K_p·(v* − v) + K_i·∫(v* − v) along the heading (`drive_ff` ≡ 0 until
//!   physcat-sweep). It sets ω(D) = ω_min + ω_D·|D|, the push force D·m·g along the heading (within the
//!   friction cone), and swing flexion (the swing apex, `clearance_m`·(1 + |D|)).
//! - **Stance**: from state 50 ms old, the postural loops want a wrench on the body: centre-of-mass height,
//!   lateral and push forces, trunk pitch and roll moments and yaw-rate damping (no yaw position: heading
//!   belongs to placement). The effort QP (`qp`, coupling amendment §3.2) shares it over the stance paws,
//!   each weighted by its support cᵢ (interim: 1 in stance, 0.05 in swing); each leg's hinges get
//!   τ = Jᵀ·(−F) as a set-point shift on top of the standing posture (the rest pose).
//! - **Swing**: the paw moves from where it lifted to the placement target (design §4, Kim et al. 2019:
//!   the girdle, plus half the current stance time's travel, the capture term and the heading term) on a
//!   sine arc, followed by IK set-points at the swing stiffness. Before the predicted touchdown the
//!   extensors preactivate (`PREACTIVATION_S`): the hip or shoulder, then the ankle or elbow, take the
//!   stance stiffness.
//!
//! Stiffness and damping scale with each hinge's strength, so one gain sets every hinge's co-activation.

use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};

use bevy::math::{DMat3, DVec3};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use super::PHYSICS_HZ;
use super::body::{BODY, Body, FRONT, REAR};
use super::muscle::{self, Command};
use super::qp;
use crate::telemetry::joints::{LEGS, Limb};

const G: f32 = 9.81;
/// The oscillator's fixed reference rate ω₀, rad/s [E]: σ̂ is the optimiser's.
pub const OMEGA0: f32 = TAU;
/// Swing duration, fore and hind, s: Halbertsma 1983 (Table 3, cat SN, T_sw = 0.052·T_c + 0.177 fore and
/// 0.128·T_c + 0.160 hind) at a 1 s stride, a slow walk [D]. Swing shrinks far less with speed than stance
/// does (his Fig. 5): over 0.5–2 s strides it spans 0.20–0.28 s fore and 0.22–0.42 s hind.
pub const SWING_S: [f32; 2] = [0.229, 0.288];

/// The swing rate of `leg`, rad/s: half a cycle in its `SWING_S`.
pub fn swing_rate(leg: usize) -> f32 {
    PI / match LEGS[leg].1 {
        Limb::Fore => SWING_S[0],
        Limb::Hind => SWING_S[1],
    }
}
/// The load the stand condition must hold at: the least-loaded leg's standing share of body weight.
pub fn min_standing_load() -> f32 {
    BODY.standing_loads()
        .into_iter()
        .fold(f32::INFINITY, f32::min)
}
/// A paw enters contact Stance once its load (the step's substep mean, per body weight) has been at least
/// this for `CONTACT_STEPS` control steps running, and leaves it once below for as many (design §9.1
/// item 4). A swing leg in contact Stance stays in the effort QP at the support floor (coupling amendment
/// §3.2's interim cᵢ: 1 in stance, 0.05 in swing).
const CONTACT_BW: f32 = 0.02;
const CONTACT_STEPS: u8 = 2;
const SWING_SUPPORT: f32 = 0.05;
/// Spinal (load) and postural (trunk) delays, s (design §3).
pub const SPINAL_DELAY_S: f32 = 0.020;
pub const POSTURAL_DELAY_S: f32 = 0.050;
/// The most co-activation stiffness a hinge can have, per rad, as a share of its isometric strength [E]:
/// full strength over 0.1 rad. More is a rigid statue, not a muscle.
pub const MAX_STIFFNESS_PER_RAD: f32 = 10.0;
/// The slowest decay rate the height and pitch loops may have, 1/s (design §7, [E]): a 0.5 s time constant,
/// chosen, not derived.
pub const TRUNK_DECAY_MIN: f32 = 2.0;
/// Where a swing aims the paw's lowest point, below the ground, m [E]: so a late paw still meets it.
const TOUCHDOWN_SINK_M: f32 = 0.005;
/// Extensor preactivation before predicted contact in stepping, s (design §3, [D]): the proximal flexion
/// hinge (hip, and the shoulder alike) about 20 ms, the distal one (ankle, and the elbow alike) 60–80 ms.
pub const PREACTIVATION_S: [f32; 2] = [0.020, 0.070];

/// The drive's feedforward D_ff(v*): zero until physcat-sweep refits it from the model's own steady
/// drive (design §3).
pub fn drive_ff(_speed: f32) -> f32 {
    0.0
}

/// The controller's gains: what the optimiser tunes (`assets/tuning/physcat_gains.ron`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gains {
    /// Oscillator load gain σ̂ (per body weight, × `OMEGA0`).
    pub sigma: f32,
    /// Intrinsic stance rate at zero drive, rad/s (swing runs at `swing_rate`).
    pub omega_min: f32,
    /// Rise of the intrinsic rate per unit drive, rad/s.
    pub omega_drive: f32,
    /// Drive gains: per m/s of speed error, and per m of its integral.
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
    /// Pitch virtual force, the same way for trunk pitch.
    pub pitch_hz: f32,
    pub pitch_zeta: f32,
    /// Roll virtual moment, the same way for trunk roll (dorsal side up, Deliagina et al. 2006).
    pub roll_hz: f32,
    pub roll_zeta: f32,
    /// Lateral virtual force, the same way for the centre of mass over the stance paws.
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
}

impl Default for Gains {
    /// The optimiser's starting point (each value an estimate it moves).
    fn default() -> Self {
        Self {
            sigma: 16.0,
            omega_min: 6.0,
            omega_drive: 4.0,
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
        }
    }
}

impl Gains {
    /// Design §3: ω_min < ½·σ̂·ω₀·n̂_min, so a loaded standing leg is held in stance and only an unloaded one
    /// is carried into swing (which then runs at `swing_rate`, whatever the gains).
    pub fn stand_condition_holds(&self) -> bool {
        self.omega_min > 0.0 && self.omega_min < 0.5 * self.sigma * OMEGA0 * min_standing_load()
    }

    /// The gains a cat could have: the stand condition, co-activation stiffness within
    /// `MAX_STIFFNESS_PER_RAD`, and height and pitch loops no slower than `TRUNK_DECAY_MIN`.
    pub fn feasible(&self) -> bool {
        self.stand_condition_holds()
            && self.stance_stiffness <= MAX_STIFFNESS_PER_RAD
            && self.swing_stiffness <= MAX_STIFFNESS_PER_RAD
            && slowest_decay(self.height_hz, self.height_zeta) >= TRUNK_DECAY_MIN
            && slowest_decay(self.pitch_hz, self.pitch_zeta) >= TRUNK_DECAY_MIN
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
    pub phase: [f32; 4],
    /// Each swing's start: the paw centre where it lifted.
    lift: [Vec3; 4],
    loads: VecDeque<[f32; 4]>,
    trunks: VecDeque<Trunk>,
    /// The speed error's integral, m: frozen while no paw is in contact Stance.
    pub drive_integral: f32,
    /// The lateral offset's integral, m·s: frozen the same way.
    pub lateral_integral: f32,
    /// Each paw's debounced contact state (contact Stance), and how many steps running its load has
    /// disagreed with it.
    pub contact: [bool; 4],
    disagree: [u8; 4],
    /// Standing centre-of-mass height over the paws, m.
    pub standing_height: f32,
    /// `Body::standing_angles` and `Body::standing_paws`, kept.
    standing_angles: Vec<f32>,
    standing_paws: [Vec3; 4],
    /// The roll moment's inertia: body mass at the standing paws' mean square half-track, kg·m².
    roll_inertia: f32,
    /// This step's balance state.
    pub balance: Balance,
    /// This step's drive and stance rate ω(D).
    pub drive: f32,
    omega: f32,
    /// The effort QP's warm start and cap counter, and this step's solution.
    pub qp: qp::Solver,
    pub forces: qp::Solution,
    /// A QP hinge's limb needed more than its cap this step (design §9.1 item 3).
    pub gravity_limited: bool,
    /// Per segment, this step: (Jᵀ F + g, the cap that way at the hinge's rate) for the QP's hinges, N·m;
    /// zero elsewhere.
    pub held: Vec<(f32, f32)>,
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

impl Controller {
    pub fn new(gains: Gains, standing_height: f32) -> Self {
        let loads = BODY.standing_loads();
        // Start each leg where its standing load holds it.
        let phase = std::array::from_fn(|leg| {
            let hold = (gains.omega_min / (gains.sigma * OMEGA0 * loads[leg])).clamp(-1.0, 1.0);
            TAU - hold.acos()
        });
        Self {
            gains,
            phase,
            lift: [Vec3::ZERO; 4],
            loads: VecDeque::new(),
            trunks: VecDeque::new(),
            drive_integral: 0.0,
            lateral_integral: 0.0,
            standing_height,
            standing_angles: BODY.standing_angles(),
            standing_paws: BODY.standing_paws(),
            roll_inertia: BODY.total_mass
                * BODY.standing_paws().iter().map(|p| p.x * p.x).sum::<f32>()
                / 4.0,
            balance: Balance::default(),
            drive: 0.0,
            omega: gains.omega_min,
            qp: qp::Solver::default(),
            forces: qp::Solution::default(),
            gravity_limited: false,
            held: Vec::new(),
            contact: [false; 4],
            disagree: [0; 4],
        }
    }

    /// The controller with each paw's contact state from the spawn: a paw spawned on the ground starts in
    /// contact Stance.
    pub fn spawned(mut self, in_contact: [bool; 4]) -> Self {
        self.contact = in_contact;
        self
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

    pub fn in_stance(&self, leg: usize) -> bool {
        self.phase[leg] >= PI
    }

    /// One step: commands for every segment's hinge (index by segment; `None` for the rear half).
    pub fn step(&mut self, sensed: &Sensed, intent: Intent) -> Vec<Option<Command>> {
        let body = &*BODY;
        let g = self.gains;
        let dt = 1.0 / PHYSICS_HZ as f32;
        let s = &sensed.segments;

        self.update_contact(sensed.load);
        // Delayed senses.
        self.loads.push_back(sensed.load);
        while self.loads.len() > steps(SPINAL_DELAY_S) + 1 {
            self.loads.pop_front();
        }
        let load = self.loads[0];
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

        // Drive.
        let heading = Vec3::new(-trunk.yaw.sin(), 0.0, -trunk.yaw.cos());
        let speed = trunk.com_vel.dot(heading);
        let error = intent.speed - speed;
        // Anti-windup: nothing to push with while no paw is on the ground.
        if self.contact.iter().any(|c| *c) {
            self.drive_integral += error * dt;
        }
        let drive = drive_ff(intent.speed) + g.drive_p * error + g.drive_i * self.drive_integral;
        let omega = g.omega_min + g.omega_drive * drive.abs();
        self.drive = drive;
        self.omega = omega;

        // Oscillators.
        for leg in 0..4 {
            let before = self.phase[leg];
            // Swing at the leg's own rate (design §3), stance at the drive's.
            let free = if before < PI { swing_rate(leg) } else { omega };
            let rate = free - g.sigma * OMEGA0 * load[leg] * before.cos();
            let after = (before + rate * dt).rem_euclid(TAU);
            if before >= PI && after < PI {
                self.lift[leg] = paw_centre(body, s, leg).0;
            }
            self.phase[leg] = after;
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
                theta_dot_ref: 0.0,
            }
        };
        // Stance: the wanted wrench.
        let stance: Vec<usize> = (0..4).filter(|l| self.in_stance(*l)).collect();
        let contact_of = |l: usize| {
            let (c, r) = paw_centre(body, s, l);
            c - Vec3::Y * r
        };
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
        let push = drive * m * G;
        // Lateral: the centre of mass held over the stance paws' centre.
        let right = heading.cross(Vec3::Y);
        let support = if stance.is_empty() {
            trunk.com
        } else {
            stance.iter().map(|l| contact_of(*l)).sum::<Vec3>() / stance.len() as f32
        };
        let offset = (support - trunk.com).dot(right);
        // Its integral holds a steady side load with the centre of mass over the paws; anti-windup as the
        // drive's.
        if self.contact.iter().any(|c| *c) {
            self.lateral_integral += offset * dt;
        }
        let wl = TAU * g.lateral_hz;
        let lateral = m
            * (wl * wl * (offset + g.lateral_i * self.lateral_integral)
                - 2.0 * g.lateral_zeta * wl * trunk.com_vel.dot(right));
        // The roll moment wanted (+ lifts the right side), on the trunk's roll inertia over the standing
        // paws: the dorsal side held up.
        let wr = TAU * g.roll_hz;
        let m_roll =
            self.roll_inertia * (wr * wr * trunk.roll + 2.0 * g.roll_zeta * wr * trunk.roll_rate);

        // The effort QP over the paws on the ground: the stance legs, and a swing leg still loaded at its
        // support floor.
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
            let support = if self.in_stance(leg) {
                1.0
            } else if self.contact[leg] {
                SWING_SUPPORT
            } else {
                return None;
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
            force: right * lateral + Vec3::Y * f_height + heading * push,
            // Nose up is about the right; lifting the right side is about the tail.
            moment: right * m_pitch - heading * m_roll + Vec3::Y * m_yaw,
            weight: m * G,
            girdles_m: x_fore - x_hind,
            friction: super::FRICTION,
            right,
            heading,
            paws: paws.clone(),
        });
        self.gravity_limited = gravity_limited;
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
        self.balance = Balance {
            com: trunk.com.dot(right),
            xi,
            base,
        };

        for leg in 0..4 {
            let segs = &body.legs[leg];
            let (_, r) = paw_centre(body, s, leg);
            let force = self.forces.forces[leg];
            if self.in_stance(leg) {
                // Design §6.3: τ = Jᵀ F + g − c·(θ̇ − θ̇_ref) + N·k_ns·s·(θ_stand − θ), set about the leg's own
                // angle so k cancels. The QP owns height, pitch and fore–aft; the damper resists only motion
                // the body isn't making; the posture term can't change the paw force.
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
                for (j, &seg) in segs.iter().enumerate() {
                    let mut cmd = command(seg, g.stance_stiffness, g.stance_damping_s, 0.0);
                    cmd.theta_eq = hinge_angle(body, s, seg).0
                        + (lever(seg, contact).dot(force) + weight(seg) + posture[j]) / cmd.k;
                    cmd.theta_dot_ref = rates[j];
                    out[seg] = Some(cmd);
                }
            } else {
                let target = self.swing_target(s, leg, trunk, intent, r);
                let set = leg_ik(body, s, leg, target);
                // Preactivation: time to the predicted touchdown at the swing rate.
                let left = (PI - self.phase[leg]) / swing_rate(leg);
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

    /// Where the swing of `leg` puts its paw centre now: from its lift to the placement target (design
    /// §4) on a sine arc.
    fn swing_target(
        &self,
        s: &[SegmentState],
        leg: usize,
        trunk: Trunk,
        intent: Intent,
        r: f32,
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
        // The leg's current stance time: half a cycle at the drive's rate.
        let t_stance = PI / self.omega.max(0.1);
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
        let s01 = (self.phase[leg] / PI).clamp(0.0, 1.0);
        let ease = s01 * s01 * (3.0 - 2.0 * s01);
        let mut at = self.lift[leg].lerp(target, ease);
        let apex = g.clearance_m * (1.0 + self.drive.abs());
        at.y = self.lift[leg].y.lerp(target.y, ease) + apex * (PI * s01).sin();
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
    // Ab/adduction about the carrier's axis (±Z): the leg's plane through the joint tips to the target,
    // from the rest paw's own side angle (its centre stands over the pad, off the leg's plane).
    let axis = body.segments[carrier].hinge.expect("carrier hinge").axis;
    let side = |v: Vec3| v.x.atan2(-v.y);
    let beta = side(d) - side(paw_rest - joint);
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
        let intent = Intent {
            speed: 1.0,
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

    #[test]
    fn stand_condition_holds() {
        // Design §3, on the shipped gains.
        assert!(super::super::gains().stand_condition_holds());
        let mut g = Gains::default();
        g.omega_min = g.sigma * OMEGA0;
        assert!(!g.stand_condition_holds());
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
