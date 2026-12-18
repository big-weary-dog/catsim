//! A jump's measurements against the reference's `jump` section: take-off velocity and the centre of mass's
//! rise, the launch's duration, mean acceleration, hind ground force and power, the crouch and take-off
//! joint angles, the extension order, and each driven hinge's torque against its muscle cap.

use bevy::math::DVec3;

use super::{Cat, Controller, Joint, Phase};
use crate::physcat::aba::solver::{Aba, Drive};

/// The cat's centre of mass and its velocity, world.
pub fn com(aba: &mut Aba) -> (DVec3, DVec3) {
    let states = aba.states();
    let (mut m, mut c) = (0.0, DVec3::ZERO);
    for (l, (at, rot, _, _)) in aba.tree.links.iter().zip(&states) {
        m += l.mass;
        c += (*at + *rot * (l.com - l.origin)) * l.mass;
    }
    let (_, lin) = aba.momenta();
    (c / m, lin / m)
}

/// Each paw sphere's centre and radius, world, by leg (`telemetry::joints::LEGS`' order).
pub fn paws(aba: &mut Aba) -> [(DVec3, f64); 4] {
    let states = aba.states();
    let mut out = [(DVec3::ZERO, 0.0); 4];
    for (l, (at, rot, _, _)) in aba.tree.links.iter().zip(&states) {
        for shape in &l.shapes {
            if let Some(leg) = shape.paw {
                let radius = shape
                    .collider
                    .shape_scaled()
                    .as_ball()
                    .map_or(0.0, |b| f64::from(b.radius));
                out[leg] = (*at + *rot * shape.offset, radius);
            }
        }
    }
    out
}

/// One substep of a run.
#[derive(Debug, Clone)]
pub struct Sample {
    pub t: f64,
    pub phase: Phase,
    pub com: DVec3,
    pub vel: DVec3,
    /// The ground's force on each paw, N.
    pub paw: [DVec3; 4],
    /// The ground's whole force on the cat over the substep, N: m·Δv/h + m·g.
    pub ground: DVec3,
    /// Each paw's centre, world.
    pub paw_at: [DVec3; 4],
    /// The trunk's up axis (the front thorax body's), world.
    pub up: DVec3,
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    /// Each hinge's torque beyond its muscle cap at the substep's end rate, N·m (0 within it or free).
    pub over_cap: Vec<f64>,
}

/// Every substep of a run.
#[derive(Debug, Clone, Default)]
pub struct Log {
    pub samples: Vec<Sample>,
}

impl Log {
    /// Logs the substep just taken: `q0` is the hinges' angles at its start. A driven hinge's torque
    /// over its cap is its applied torque (`Aba::drive_torque`) beyond its muscles' cap that way at the
    /// substep's starting angle and the largest within the solve's residual of its end rate, the other
    /// hinges at the substep's starting rates (`Aba::cap_rates`), as the solver bounds its motor rows.
    pub fn push(&mut self, aba: &mut Aba, cat: &Cat, phase: Phase, t: f64, q0: &[f64], h: f64) {
        let over_cap = (0..aba.n())
            .map(|i| match aba.drives[i] {
                Drive::Law { group: Some(_), .. } => {
                    let tau = aba.drive_torque[i];
                    let slack = aba.residual + 1e-9;
                    let cap = [aba.qd[i] - slack, aba.qd[i] + slack]
                        .map(|w| cat.cap(&*aba.caps, i, tau, q0[i], w, aba.cap_rates()))
                        .into_iter()
                        .fold(0.0, f64::max);
                    (tau.abs() - cap).max(0.0)
                }
                _ => 0.0,
            })
            .collect();
        let (c, v) = com(aba);
        let paw_at = paws(aba).map(|p| p.0);
        let ground = match self.samples.last() {
            Some(prev) => cat.mass * ((v - prev.vel) / h + DVec3::Y * aba.settings.gravity),
            None => DVec3::Y * cat.mass * aba.settings.gravity,
        };
        let thorax = cat.link("thorax_1");
        let up = aba.states()[thorax].1 * DVec3::Y;
        self.samples.push(Sample {
            t,
            phase,
            com: c,
            vel: v,
            paw: aba.paw_forces,
            ground,
            paw_at,
            up,
            q: aba.q.clone(),
            qd: aba.qd.clone(),
            over_cap,
        });
    }
}

/// The reference's take-off speed for a centre-of-mass rise, m/s: `jump.takeoff_speed_vs_com_rise`, linear
/// between its rows (it is v = √(2·g·h) there).
pub fn reference_speed(rise: f64) -> f64 {
    let r = crate::reference::CatReference::get();
    let table = &r.jump["takeoff_speed_vs_com_rise"];
    let xs: Vec<f64> = serde_json::from_value(table["rise_m"].clone()).expect("rise_m");
    let ys: Vec<f64> = serde_json::from_value(table["speed_mps"].clone()).expect("speed_mps");
    if rise <= xs[0] {
        return ys[0] * (rise.max(0.0) / xs[0]).sqrt();
    }
    for k in 1..xs.len() {
        if rise <= xs[k] {
            let s = (rise - xs[k - 1]) / (xs[k] - xs[k - 1]);
            return ys[k - 1] + s * (ys[k] - ys[k - 1]);
        }
    }
    ys[ys.len() - 1]
}

/// A launch read from a run.
#[derive(Debug, Clone)]
pub struct Launch {
    /// From the extensors' first onset to the hind paws' last touch, s.
    pub start: f64,
    pub takeoff: f64,
    pub duration: f64,
    /// The centre of mass's velocity at take-off, m/s, and its rise from there to the flight's apex, m.
    pub velocity: DVec3,
    pub rise: f64,
    /// The centre of mass's height at take-off and at its lowest in the crouch, m.
    pub takeoff_height: f64,
    pub crouch_height: f64,
    /// Mean acceleration over the launch, |Δv|/duration, m/s².
    pub mean_accel: f64,
    /// Mean and peak vertical ground force on the hind limbs over the launch, body weights: the ground's
    /// whole force less the fore paws'.
    pub mean_hind_grf: f64,
    pub peak_hind_grf: f64,
    /// Mean power: the change in kinetic and potential energy over the launch per kg, W/kg.
    pub power: f64,
    /// Included angles (deg, mean of both sides) of hip, knee, ankle at the crouch's end and at take-off,
    /// and their extremes over the launch (hip, knee, ankle: least, then greatest).
    pub crouch: [f64; 3],
    pub at_takeoff: [f64; 3],
    pub least: [f64; 3],
    /// Each hind joint's extension onset (its opening rate first over `ONSET_RAD_S` in the launch) and its peak opening rate's time, s from the launch's start.
    pub onset: [f64; 3],
    pub peak: [f64; 3],
    /// When the fore paws last touched, s from the launch's start (negative: before it).
    pub fore_off: f64,
    /// The most torque beyond its cap of any driven hinge over the whole run, N·m, and its link.
    pub worst_over_cap: f64,
    pub worst_link: usize,
}

/// A joint's opening rate over this counts as its extension, rad/s [E].
pub const ONSET_RAD_S: f64 = 1.0;

impl Launch {
    pub fn speed(&self) -> f64 {
        self.velocity.length()
    }

    /// The take-off direction above horizontal, deg.
    pub fn angle(&self) -> f64 {
        self.velocity
            .y
            .atan2(self.velocity.with_y(0.0).length())
            .to_degrees()
    }

    /// Whether the extensions began hip, knee, ankle, and the ankle's peaked last.
    pub fn proximal_to_distal(&self) -> bool {
        self.onset[0] <= self.onset[1]
            && self.onset[1] <= self.onset[2]
            && self.peak[2] >= self.peak[0]
            && self.peak[2] >= self.peak[1]
    }

    /// The launch of `log`, run by `ctl`.
    pub fn read(log: &Log, ctl: &Controller, gravity: f64) -> Option<Self> {
        let s = &log.samples;
        let start = ctl.launch_at?;
        let cat = &ctl.cat;
        let weight = cat.mass * gravity;
        let i0 = s.iter().position(|x| x.t > start)?;
        // Take-off: the last substep before flight with the ground pushing (2% of body weight).
        let flight = s.iter().position(|x| x.phase == Phase::Flight)?;
        let i1 = (i0..flight)
            .rev()
            .find(|&i| s[i].ground.length() > 0.02 * weight)?
            + 1;
        let i1 = i1.min(s.len() - 1);
        let takeoff = s[i1].t;
        let duration = takeoff - start;
        let velocity = s[i1].vel;
        // The flight's apex: the highest centre of mass before the landing.
        let land = s
            .iter()
            .position(|x| x.phase == Phase::Land)
            .unwrap_or(s.len());
        let apex = s[i1..land]
            .iter()
            .map(|x| x.com.y)
            .fold(f64::NEG_INFINITY, f64::max);
        let hind: Vec<f64> = s[i0..=i1]
            .iter()
            .map(|x| (x.ground.y - x.paw[0].y - x.paw[1].y) / weight)
            .collect();
        let mean_hind_grf = hind.iter().sum::<f64>() / hind.len() as f64;
        let peak_hind_grf = hind.iter().copied().fold(0.0, f64::max);
        let energy = |x: &super::measure::Sample| 0.5 * x.vel.length_squared() + gravity * x.com.y;
        let power = (energy(&s[i1]) - energy(&s[i0 - 1])) / duration;
        let joints = [Joint::Hip, Joint::Knee, Joint::Ankle];
        let angle = |x: &Sample, j: Joint| {
            ["l", "r"]
                .iter()
                .map(|side| {
                    let i = cat.joint(j, side);
                    cat.included(i, x.q[i])
                })
                .sum::<f64>()
                / 2.0
        };
        let rate = |x: &Sample, j: Joint| {
            ["l", "r"]
                .iter()
                .map(|side| {
                    let i = cat.joint(j, side);
                    // Included degrees per hinge radian over 57.3: ±1, the opening sign.
                    let sign = (cat.included(i, 1.0) - cat.included(i, 0.0)).signum();
                    sign * x.qd[i]
                })
                .sum::<f64>()
                / 2.0
        };
        let mut onset = [0.0; 3];
        let mut peak = [0.0; 3];
        let mut least = [0.0; 3];
        for (k, j) in joints.iter().enumerate() {
            // The first substep of the launch whose opening rate is over the threshold (the ankle's early
            // dip closes it, so it counts from the dip's end).
            onset[k] = (i0..=i1)
                .find(|&i| rate(&s[i], *j) > ONSET_RAD_S)
                .map_or(f64::NAN, |i| s[i].t - start);
            let best = (i0..=i1)
                .max_by(|a, b| rate(&s[*a], *j).total_cmp(&rate(&s[*b], *j)))
                .expect("a launch");
            peak[k] = s[best].t - start;
            least[k] = (i0..=i1)
                .map(|i| angle(&s[i], *j))
                .fold(f64::INFINITY, f64::min);
        }
        let fore_off = (0..i1)
            .rev()
            .find(|&i| (s[i].paw[0] + s[i].paw[1]).length() > 1e-6)
            .map_or(f64::NEG_INFINITY, |i| s[i].t - start);
        let (mut worst_over_cap, mut worst_link) = (0.0, 0);
        for x in s {
            for (i, r) in x.over_cap.iter().enumerate() {
                if *r > worst_over_cap {
                    worst_over_cap = *r;
                    worst_link = i;
                }
            }
        }
        let crouch_height = s[..=i1]
            .iter()
            .filter(|x| x.t >= ctl.plan.settle_s)
            .map(|x| x.com.y)
            .fold(f64::INFINITY, f64::min);
        Some(Self {
            start,
            takeoff,
            duration,
            velocity,
            rise: apex - s[i1].com.y,
            takeoff_height: s[i1].com.y,
            crouch_height,
            mean_accel: (velocity - s[i0 - 1].vel).length() / duration,
            mean_hind_grf,
            peak_hind_grf,
            power,
            crouch: joints.map(|j| angle(&s[i0 - 1], j)),
            at_takeoff: joints.map(|j| angle(&s[i1], j)),
            least,
            onset,
            peak,
            fore_off,
            worst_over_cap,
            worst_link,
        })
    }
}

/// How a jump onto a ledge ended.
#[derive(Debug, Clone, Copy)]
pub struct Landing {
    /// Each paw's sole over the ledge's top at the end, m (negative: below it), and how far behind the near
    /// face it is, m (negative: in front of it, off the ledge).
    pub sole: [f64; 4],
    pub behind: [f64; 4],
    /// The centre of mass at the end: its height over the top, and how far behind the face.
    pub com_over: f64,
    pub com_behind: f64,
    /// The trunk's up axis's vertical part at the end.
    pub upright: f64,
    /// The fore paws' most horizontal travel over the run's last `SETTLED_S`, m.
    pub slide: f64,
    /// The fore paws' mean lead over the hind paws' at the end, and standing as the run began, m: with no
    /// step to walk them apart, a stance much shorter than standing's is a hunch (reported, not scored: no
    /// plan found lands spread and stays upright; REPORT.md).
    pub spread: f64,
    pub stance: f64,
}

/// The run's last this long counts as settled on the ledge, s.
pub const SETTLED_S: f64 = 0.5;
/// On the ledge: every sole on its top within this, m (the solver's slop and a pad's give) [E].
pub const ON_TOP_M: f64 = 0.005;
/// Settled: the fore paws travel less than this over `SETTLED_S`, m [E].
pub const SLIDE_M: f64 = 0.01;
/// Standing on the ledge: the centre of mass at least this high over its top, m [E: under half the
/// standing height, 0.23 m, so a crouch still counts].
pub const COM_OVER_M: f64 = 0.1;
/// Upright: the trunk's up axis at least this close to vertical [E: 37°].
pub const UPRIGHT: f64 = 0.8;
/// Not hunched: the paws' fore–hind spread at least this share of standing's [E].
pub const SPREAD_SHARE: f64 = 0.8;

impl Landing {
    /// Whether the end stance is a hunch: the paws' spread under `SPREAD_SHARE` of standing's.
    pub fn hunched(&self) -> bool {
        self.spread < SPREAD_SHARE * self.stance
    }
}

impl Landing {
    /// The end of `log` against a ledge `height` m tall whose near face is at z = `face` (the cat faces −Z).
    pub fn read(log: &Log, height: f64, face: f64, radii: [f64; 4]) -> Self {
        let s = &log.samples;
        let end = s.last().expect("a run");
        let from = end.t - SETTLED_S;
        let mut slide = 0.0f64;
        for leg in 0..2 {
            let at: Vec<DVec3> = s
                .iter()
                .filter(|x| x.t >= from)
                .map(|x| x.paw_at[leg].with_y(0.0))
                .collect();
            for p in &at {
                slide = slide.max(p.distance(at[0]));
            }
        }
        // The cat faces −Z: the fore paws lead at the lesser z.
        let lead = |p: &[DVec3; 4]| 0.5 * (p[2].z + p[3].z - p[0].z - p[1].z);
        Self {
            spread: lead(&end.paw_at),
            stance: lead(&s[0].paw_at),
            sole: std::array::from_fn(|leg| end.paw_at[leg].y - radii[leg] - height),
            behind: std::array::from_fn(|leg| face - end.paw_at[leg].z),
            com_over: end.com.y - height,
            com_behind: face - end.com.z,
            upright: end.up.y,
            slide,
        }
    }

    /// Whether the cat stands on the ledge: every paw on its top, the centre of mass over it, upright and
    /// settled.
    pub fn on_ledge(&self) -> bool {
        self.violation() == 0.0 && self.slide < SLIDE_M
    }

    /// How far from standing on the ledge, summed over its parts, m (0 when on it).
    pub fn violation(&self) -> f64 {
        let mut v = 0.0;
        for leg in 0..4 {
            v += (-ON_TOP_M - self.sole[leg]).max(0.0) + (-self.behind[leg]).max(0.0);
        }
        v + (COM_OVER_M - self.com_over).max(0.0)
            + (-self.com_behind).max(0.0)
            + 0.1 * (UPRIGHT - self.upright).max(0.0)
    }
}

/// The hind extensors' torque two ways at included angles `deg` (hip, knee, ankle) and opening rates
/// `rate` (rad/s), N·m per leg: the engine's cap (`muscle::cap`, which bounds every drive) and the Hill
/// model's (`hill`, PR #79), with every hind unit that opens the joint fully active at its quasi-static
/// equilibrium (biarticular units counted at each joint they open). The fore joints sit at the reference
/// rest pose (shoulder 105°, elbow 127°).
pub fn extensor_torques(cat: &Cat, deg: [f64; 3], rate: [f64; 3]) -> [(f64, f64); 3] {
    use crate::physcat::aba::caps::MuscleCaps;
    use crate::physcat::hill::{self, geometry::Joint as HJ};
    let model = hill::model();
    let mut q = [0.0, 0.0, 0.0, 105f64.to_radians(), 127f64.to_radians()];
    let mut qdot = [0.0; 5];
    for k in 0..3 {
        q[k] = deg[k].to_radians();
        qdot[k] = rate[k];
    }
    let joints = [Joint::Hip, Joint::Knee, Joint::Ankle];
    std::array::from_fn(|k| {
        let hj = [HJ::Hip, HJ::Knee, HJ::Ankle][k];
        let mut act = [0.0; hill::MUSCLES];
        for (a, m) in act.iter_mut().zip(&model.muscles) {
            if m.hind && m.arm(hj, &q) > 0.0 {
                *a = 1.0;
            }
        }
        let hill_tau = hill::joint_torques(&q, &qdot, &act)[k];
        let i = cat.joint(joints[k], "l");
        let theta = cat.theta(i, deg[k]);
        // Opening is − hinge rate where + closes the joint.
        let sign = (cat.included(i, 1.0) - cat.included(i, 0.0)).signum();
        let cap = cat.cap(&MuscleCaps, i, sign, theta, sign * rate[k], &[]);
        (cap, hill_tau)
    })
}
