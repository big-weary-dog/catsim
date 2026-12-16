//! Step 1's trunk and spring-leg model (coupling amendment §2.8 A): the network driving four massless
//! radial spring-damper legs under a rigid trunk held over a treadmill belt.
//!
//! - Trunk: heave, pitch and roll free; fore–aft, lateral and yaw kinematic (the belt frame). Mass and
//!   inertia from `BODY`; girdles at its hip and shoulder joints, the centre of mass placed for 42/58.
//! - Legs: rest length the girdle's standing height, k = 15·m·g/L₀ [E], damping ratio `LEG_ZETA` [E]. The
//!   load n̂ is the contact's vertical force / m·g, from the spring, so any number of contacts is
//!   determinate.
//! - Phases (§2.8 A): F while f(V_F) ≥ 0.1, the paw in the air (massless: its arc carries nothing); E1
//!   from F's end, the paw descending from `SWING_APEX_M` above the girdle's rest reach at `E1_DESCENT_MPS`
//!   [E] toward the touchdown point, until it meets the ground; stance while it is on the belt, moving back
//!   at V. A flexion that starts in E1 is an airborne re-flexion (counted; the leg is in F again).
//! - Touchdown fore–aft at V·T̂_st/2 ahead of the standing paw place (Raibert's neutral point, T̂_st the
//!   leg's last stance), at most `REACH_M`; laterally at the reference track (the standing paw).
//! - Afferents (§2.4) after a 20 ms delay: n̂ through a first-order filter (τ_n 10 ms [E]), plus seeded
//!   Gaussian contact noise σ_n on a planted paw; the hip (shoulder) signal from the leg's angle behind
//!   the vertical, 0 at the standing angle and 1 with the paw 0.151 m behind (Maas 2010), in stance only.
//! - Seeds draw the contact noise and an initial trunk perturbation (heave ±5 mm, pitch and roll ±2°); the
//!   network noise is 0.005 pA, its own streams.
//!
//! The mechanics run at `SUBSTEPS` per 1 ms cat step; the network takes one RK4 step of 1/κ model ms.

use std::sync::LazyLock;

use super::chacha::Stream;
use super::{Afferents, NOISE_PA, Network};
use crate::physcat::body::BODY;
use crate::reference::CatReference;

pub const G: f64 = 9.81;
/// Hind share of body weight the centre of mass is placed for (§2.8 A).
pub const HIND_SHARE: f64 = 0.42;
/// Dimensionless leg stiffness k·L₀/(m·g) [E] (Farley et al. 1993, not read).
pub const LEG_STIFFNESS: f64 = 15.0;
/// Leg damping ratio, each leg with a quarter of the mass [E].
pub const LEG_ZETA: f64 = 0.2;
/// Afferent delay and load filter, s (design's 20 ms spinal delay; τ_n [E]).
pub const DELAY_S: f64 = 0.020;
pub const LOAD_TAU_S: f64 = 0.010;
/// Paw height above the ground line at F's end, and its descent speed in E1 [E].
pub const SWING_APEX_M: f64 = 0.03;
pub const E1_DESCENT_MPS: f64 = 0.3;
/// Farthest touchdown ahead of the standing paw place, m [E]: the lift-off span (Maas 2010) mirrored.
pub const REACH_M: f64 = 0.151;
/// The belt ramps from rest to V over this long, s [E] (the scenes ramp v* the same way).
pub const RAMP_S: f64 = 2.0;
/// A run stops as collapsed when the trunk's height falls below this share of standing (G-start's trunk
/// touchdown threshold).
pub const COLLAPSE: f64 = 0.6;
/// Mechanics substeps per 1 ms step.
const SUBSTEPS: usize = 4;
const DT: f64 = 0.001;

/// The model's fixed geometry, from `BODY`. Coordinates: x right, y up, s forward; trunk-relative
/// vectors from the centre of mass.
#[derive(Clone, Debug)]
pub struct Geometry {
    pub mass: f64,
    pub i_pitch: f64,
    pub i_roll: f64,
    /// The centre of mass's standing height over the ground line.
    pub com_height: f64,
    /// Each leg's girdle point from the centre of mass (x, y, s), `LEGS` order.
    pub girdle: [[f64; 3]; 4],
    /// Each paw's standing place from its girdle point (x, s), and its rest length L₀.
    pub paw: [[f64; 2]; 4],
    pub rest: [f64; 4],
    pub stiffness: [f64; 4],
    pub damping: [f64; 4],
    /// The hip signal's angles (rad, behind the vertical): 0 and 1.
    pub hip_angle: [[f64; 2]; 4],
    /// Standing load per leg at 42/58, BW.
    pub standing_load: [f64; 4],
}

pub static GEOMETRY: LazyLock<Geometry> = LazyLock::new(|| {
    let b = &*BODY;
    let com = b.com();
    let mass = f64::from(b.total_mass);
    // Inertia about the whole body's centre of mass at rest, root axes (x right, y up, z back).
    let mut i = bevy::math::Mat3::ZERO;
    for s in &b.segments {
        let d = s.com - com;
        i += s.inertia
            + (bevy::math::Mat3::IDENTITY * d.length_squared()
                - bevy::math::Mat3::from_cols(d * d.x, d * d.y, d * d.z))
                * s.mass;
    }
    // Girdle joints: the humerus's and the femur's origins (the first hinge below each carrier).
    let joint = |leg: usize| b.segments[b.legs[leg][if leg < 2 { 2 } else { 1 }]].origin;
    let paws = b.standing_paws();
    let radius = |leg: usize| {
        f64::from(
            b.segments[*b.legs[leg].last().expect("a paw")]
                .paw
                .expect("paw")
                .1,
        )
    };
    let ground = (0..4)
        .map(|l| f64::from(paws[l].y) - radius(l))
        .sum::<f64>()
        / 4.0;
    let com_height = f64::from(com.y) - ground;
    let sep = f64::from(joint(2).z - joint(0).z);
    let maas = CatReference::get().value("gaits.walk.paw_liftoff_behind_hip_m");
    let mut g = Geometry {
        mass,
        i_pitch: f64::from(i.x_axis.x),
        i_roll: f64::from(i.z_axis.z),
        com_height,
        girdle: [[0.0; 3]; 4],
        paw: [[0.0; 2]; 4],
        rest: [0.0; 4],
        stiffness: [0.0; 4],
        damping: [0.0; 4],
        hip_angle: [[0.0; 2]; 4],
        standing_load: [
            (1.0 - HIND_SHARE) / 2.0,
            (1.0 - HIND_SHARE) / 2.0,
            HIND_SHARE / 2.0,
            HIND_SHARE / 2.0,
        ],
    };
    for leg in 0..4 {
        let j = joint(leg);
        let s = if leg < 2 {
            HIND_SHARE * sep
        } else {
            -(1.0 - HIND_SHARE) * sep
        };
        let y = f64::from(j.y - com.y);
        g.girdle[leg] = [f64::from(j.x), y, s];
        g.paw[leg] = [f64::from(paws[leg].x - j.x), -f64::from(paws[leg].z - j.z)];
        let l0 = com_height + y;
        g.rest[leg] = l0;
        g.stiffness[leg] = LEG_STIFFNESS * mass * G / l0;
        g.damping[leg] = LEG_ZETA * 2.0 * (g.stiffness[leg] * mass / 4.0).sqrt();
        g.hip_angle[leg] = [(-g.paw[leg][1]).atan2(l0), maas.atan2(l0)];
    }
    g
});

/// One run's settings.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub kappa: f64,
    pub w_l: f64,
    pub w_h: f64,
    pub alpha: f64,
    /// Belt speed, m/s.
    pub belt: f64,
    /// Contact noise on n̂, BW.
    pub sigma_n: f64,
    pub seed: u64,
    /// Paws stay planted whatever the network does (B1a).
    pub planted: bool,
    pub duration_s: f64,
    /// Measurement variants: hold roll, or pitch, kinematically level.
    pub lock_roll: bool,
    pub lock_pitch: bool,
    /// Paws start staggered at the isolated network's phase at this α over one stance span (else all at
    /// their standing places).
    pub stagger: bool,
}

/// What a leg is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    /// On the belt at (x, s) in the belt frame (s moves back at V).
    Stance { x: f64, s: f64 },
    /// Flexion: in the air.
    Swing,
    /// Extension before contact since `t0`, toward the touchdown place `x, s` from the girdle point.
    E1 { t0: f64, x: f64, s: f64 },
}

/// One recorded event, cat time s.
#[derive(Clone, Copy, Debug)]
pub enum Event {
    /// Flexion onset, with the leg's filtered contact load (no noise) and its phase before.
    Onset {
        leg: usize,
        t: f64,
        load: f64,
        from_stance: bool,
    },
    /// Paw contact.
    Touchdown { leg: usize, t: f64 },
    /// Lift-off (an onset from stance), with the paw's distance behind its girdle point, m.
    LiftOff { leg: usize, t: f64, behind: f64 },
    /// A flexion that started in E1.
    Reflexion { leg: usize, t: f64 },
}

/// A run's record.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub events: Vec<Event>,
    /// Lowest centre-of-mass height after the first second, m, and the standing height.
    pub min_height: f64,
    pub standing_height: f64,
    /// Mean centre-of-mass height over the run's second half, m.
    pub mean_height: f64,
    /// When the trunk fell below `COLLAPSE` × standing height (the run stops there), s.
    pub collapsed_at: Option<f64>,
}

/// Trunk state: heave y (centre of mass over the ground line), pitch (nose up +), roll (right down +).
#[derive(Clone, Copy, Debug)]
struct Trunk {
    y: f64,
    vy: f64,
    pitch: f64,
    w_pitch: f64,
    roll: f64,
    w_roll: f64,
}

impl Trunk {
    /// A trunk-relative point in the belt frame (x, y, s).
    fn point(&self, r: [f64; 3]) -> [f64; 3] {
        let (sp, cp) = self.pitch.sin_cos();
        let (sr, cr) = self.roll.sin_cos();
        let (x, y, s) = (r[0], r[1], r[2]);
        let (y1, s1) = (y * cp + s * sp, s * cp - y * sp);
        let (x2, y2) = (x * cr + y1 * sr, y1 * cr - x * sr);
        [x2, self.y + y2, s1]
    }

    /// The point's velocity.
    fn velocity(&self, r: [f64; 3]) -> [f64; 3] {
        let e = 1e-6;
        let a = self.point(r);
        let b = Trunk {
            y: self.y + e * self.vy,
            pitch: self.pitch + e * self.w_pitch,
            roll: self.roll + e * self.w_roll,
            ..*self
        }
        .point(r);
        std::array::from_fn(|i| (b[i] - a[i]) / e)
    }
}

/// The static height and pitch for the standing loads, all four legs on the ground.
fn standing_trunk(g: &Geometry, level: bool) -> Trunk {
    if level {
        // Every girdle sinks alike: the springs share the weight by stiffness.
        return Trunk {
            y: g.com_height - g.mass * G / g.stiffness.iter().sum::<f64>(),
            vy: 0.0,
            pitch: 0.0,
            w_pitch: 0.0,
            roll: 0.0,
            w_roll: 0.0,
        };
    }
    let sink = |leg: usize| g.standing_load[leg] * g.mass * G / g.stiffness[leg];
    let (fore, hind) = (sink(0), sink(2));
    let sep = g.girdle[0][2] - g.girdle[2][2];
    let pitch = (hind - fore) / sep;
    let y = g.com_height - (fore * (-g.girdle[2][2]) + hind * g.girdle[0][2]) / sep;
    Trunk {
        y,
        vy: 0.0,
        pitch,
        w_pitch: 0.0,
        roll: 0.0,
        w_roll: 0.0,
    }
}

pub fn run(p: &Params) -> Outcome {
    let g = &*GEOMETRY;
    let mut rng = Stream::new(p.seed, 1000);
    let mut trunk = standing_trunk(g, p.lock_pitch && p.lock_roll);
    let standing_height = trunk.y;
    let sym = |rng: &mut Stream, a: f64| a * (2.0 * rng.uniform() - 1.0);
    trunk.y += sym(&mut rng, 0.005);
    let (dp, dr) = (
        sym(&mut rng, 2f64.to_radians()),
        sym(&mut rng, 2f64.to_radians()),
    );
    if !p.lock_pitch {
        trunk.pitch += dp;
    }
    if !p.lock_roll {
        trunk.roll += dr;
    }
    let mut net = Network::with_noise(p.seed, NOISE_PA);
    let h = 1.0 / p.kappa;
    let delay = (DELAY_S / DT).round() as usize;
    let mut buf_load = vec![g.standing_load; delay + 1];
    let mut buf_hip = vec![[0.0; 4]; delay + 1];
    let mut filt = g.standing_load;
    // Paws start at their standing places under the standing trunk, or staggered: a leg whose isolated
    // onset phase (from LH's) is φ has φ·T of stance left, so its paw sits that far ahead of the stance
    // span's back end (span V·T_st, T_st the isolated extension), at most at its front end.
    let cycle = super::isolated_cycle(p.alpha);
    let (period, t_e) = (
        cycle.period * p.kappa / 1000.0,
        cycle.t_e() * p.kappa / 1000.0,
    );
    let phases = cycle.phases();
    let mut phase: [Phase; 4] = std::array::from_fn(|leg| {
        let a = trunk.point(g.girdle[leg]);
        let shift = if p.stagger {
            p.belt * ((phases[leg] * period).min(t_e) - t_e / 2.0)
        } else {
            0.0
        };
        Phase::Stance {
            x: a[0] + g.paw[leg][0],
            s: a[2] + g.paw[leg][1] + shift,
        }
    });
    let mut flexing: [bool; 4] = std::array::from_fn(|l| net.flexing(l));
    let mut t_touch = [0.0; 4];
    // T̂_st: the isolated network's extension until a stance is measured.
    let mut t_stance = [t_e; 4];
    let mut out = Outcome {
        standing_height,
        min_height: f64::MAX,
        ..Default::default()
    };
    let (mut height_sum, mut height_n) = (0.0, 0usize);
    let steps = (p.duration_s / DT).round() as usize;
    let dts = DT / SUBSTEPS as f64;
    for k in 0..steps {
        let t = k as f64 * DT;
        let belt = p.belt * (t / RAMP_S).min(1.0);
        let mut raw = [0.0; 4];
        for sub in 0..SUBSTEPS {
            let ts = t + sub as f64 * dts;
            // Leg forces on the trunk.
            let (mut fy, mut tp, mut tr) = (-g.mass * G, 0.0, 0.0);
            for leg in 0..4 {
                let Phase::Stance { x, s } = phase[leg] else {
                    continue;
                };
                let a = trunk.point(g.girdle[leg]);
                let va = trunk.velocity(g.girdle[leg]);
                let d = [a[0] - x, a[1], a[2] - s];
                let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if l >= g.rest[leg] {
                    continue;
                }
                let u = d.map(|c| c / l);
                let vp = [0.0, 0.0, -belt];
                let rate = (0..3).map(|i| u[i] * (va[i] - vp[i])).sum::<f64>();
                let f = (g.stiffness[leg] * (g.rest[leg] - l) - g.damping[leg] * rate).max(0.0);
                let force = u.map(|c| c * f);
                let r = [a[0], a[1] - trunk.y, a[2]];
                fy += force[1];
                tp += r[2] * force[1] - r[1] * force[2];
                tr += -r[0] * force[1] + r[1] * force[0];
                raw[leg] += force[1] / (g.mass * G) / SUBSTEPS as f64;
            }
            trunk.vy += fy / g.mass * dts;
            if !p.lock_pitch {
                trunk.w_pitch += tp / g.i_pitch * dts;
            }
            if !p.lock_roll {
                trunk.w_roll += tr / g.i_roll * dts;
            }
            trunk.y += trunk.vy * dts;
            trunk.pitch += trunk.w_pitch * dts;
            trunk.roll += trunk.w_roll * dts;
            for leg in 0..4 {
                match phase[leg] {
                    Phase::Stance { x, s } if !p.planted => {
                        phase[leg] = Phase::Stance {
                            x,
                            s: s - belt * dts,
                        };
                    }
                    Phase::E1 { t0, x, s } => {
                        let a = trunk.point(g.girdle[leg]);
                        let paw_y =
                            a[1] - (g.rest[leg] - SWING_APEX_M) - E1_DESCENT_MPS * (ts + dts - t0);
                        if paw_y <= 0.0 {
                            phase[leg] = Phase::Stance {
                                x: a[0] + x,
                                s: a[2] + s,
                            };
                            t_touch[leg] = ts + dts;
                            out.events.push(Event::Touchdown { leg, t: ts + dts });
                        }
                    }
                    _ => {}
                }
            }
        }
        let t1 = t + DT;
        // Afferents: filtered load with contact noise on a planted paw, and the hip signal.
        let mut seen = [0.0; 4];
        let mut hip = [0.0; 4];
        for leg in 0..4 {
            filt[leg] += (raw[leg] - filt[leg]) * DT / LOAD_TAU_S;
            seen[leg] = filt[leg];
            if let Phase::Stance { s, .. } = phase[leg] {
                seen[leg] = (filt[leg] + p.sigma_n * rng.gaussian()).max(0.0);
                let a = trunk.point(g.girdle[leg]);
                let angle = (a[2] - s).atan2(a[1]);
                let [h0, h1] = g.hip_angle[leg];
                hip[leg] = ((angle - h0) / (h1 - h0)).clamp(0.0, 1.0);
            }
        }
        buf_load[k % (delay + 1)] = seen;
        buf_hip[k % (delay + 1)] = hip;
        let old = (k + 1) % (delay + 1);
        let aff = Afferents::from_signals(p.w_l, p.w_h, buf_load[old], buf_hip[old]);
        net.step(h, p.alpha, &aff);
        for leg in 0..4 {
            let f = net.flexing(leg);
            if f && !flexing[leg] {
                let from_stance = matches!(phase[leg], Phase::Stance { .. });
                out.events.push(Event::Onset {
                    leg,
                    t: t1,
                    load: filt[leg],
                    from_stance,
                });
                if p.planted {
                    // B1a: the paws stay down; only the network's onsets count.
                } else if let Phase::Stance { s, .. } = phase[leg] {
                    let a = trunk.point(g.girdle[leg]);
                    out.events.push(Event::LiftOff {
                        leg,
                        t: t1,
                        behind: a[2] - s,
                    });
                    t_stance[leg] = t1 - t_touch[leg];
                    phase[leg] = Phase::Swing;
                } else if let Phase::E1 { .. } = phase[leg] {
                    out.events.push(Event::Reflexion { leg, t: t1 });
                    phase[leg] = Phase::Swing;
                }
            }
            if !f && flexing[leg] && phase[leg] == Phase::Swing {
                let ahead = (0.5 * belt * t_stance[leg]).min(REACH_M);
                phase[leg] = Phase::E1 {
                    t0: t1,
                    x: g.paw[leg][0],
                    s: g.paw[leg][1] + ahead,
                };
            }
            flexing[leg] = f;
        }
        if t1 > 1.0 {
            out.min_height = out.min_height.min(trunk.y);
        }
        if trunk.y < COLLAPSE * standing_height {
            out.collapsed_at = Some(t1);
            break;
        }
        if t1 > p.duration_s / 2.0 {
            height_sum += trunk.y;
            height_n += 1;
        }
    }
    out.mean_height = height_sum / height_n.max(1) as f64;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §2.7: the same seed gives a bit-identical run.
    #[test]
    fn same_seed_same_run() {
        let record = || {
            let o = run(&super::super::step1::params(1.0, 0.1, 0.05, 0.6, 3));
            let events: Vec<[u64; 3]> = o
                .events
                .iter()
                .map(|e| match *e {
                    Event::Onset {
                        leg,
                        t,
                        load,
                        from_stance,
                    } => [
                        leg as u64 | (from_stance as u64) << 8,
                        t.to_bits(),
                        load.to_bits(),
                    ],
                    Event::Touchdown { leg, t } => [16 + leg as u64, t.to_bits(), 0],
                    Event::LiftOff { leg, t, behind } => {
                        [32 + leg as u64, t.to_bits(), behind.to_bits()]
                    }
                    Event::Reflexion { leg, t } => [48 + leg as u64, t.to_bits(), 0],
                })
                .collect();
            let heights = [o.min_height, o.standing_height, o.mean_height].map(f64::to_bits);
            (events, heights, o.collapsed_at.map(f64::to_bits))
        };
        let a = record();
        assert!(a.0.len() > 20, "a run with events");
        assert_eq!(a, record());
    }
}
