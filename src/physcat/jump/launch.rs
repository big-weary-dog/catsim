//! The launch as a wrench: each step the push asks the ground for the force that brings the centre of
//! mass to its take-off velocity, and the moment that holds the trunk's pitch to its plan; the stance QP
//! (`qp`) shares that wrench over the paws down within each hinge's muscle cap, and each leg's hinges
//! take the torques that ask it of the ground (τ = Jᵀ·F, plus the limb's own weight), with a posture term
//! that changes no paw force (`control::null_space`).
//!
//! The take-off velocity is ballistic, recomputed from where the centre of mass is: the rise rate that
//! carries it to `apex` over the ground, and the fore–aft speed that brings it over `apex_z` there. A
//! jump onto a ledge asks no more than that, so the push is as hard as the ledge needs.

use bevy::math::{DQuat, DVec3, Vec3};

use super::Cat;
use crate::physcat::aba::solver::{Aba, Drive};
use crate::physcat::control::null_space;
use crate::physcat::qp;

/// Each leg's hinges, girdle to paw, as `Tree::anatomy31` links them (fore: scapula, ab/adduction,
/// shoulder, elbow; hind: ab/adduction, hip, knee, ankle), in `paws`' order.
pub fn leg_links(cat: &Cat) -> [Vec<usize>; 4] {
    let chain = |names: &[&str], side: &str| {
        names
            .iter()
            .map(|n| cat.link(&format!("{n}_{side}")))
            .collect::<Vec<_>>()
    };
    let fore = ["scapula", "fore_carrier", "humerus", "forearm"];
    let hind = ["hind_carrier", "femur", "tibia", "tarsus"];
    [
        chain(&fore, "l"),
        chain(&fore, "r"),
        chain(&hind, "l"),
        chain(&hind, "r"),
    ]
}

/// What the push aims at: the centre of mass's apex height over the ground (m) and its fore–aft place
/// there (world z), and the trunk's pitch change over the push (rad, nose up, from its pitch as the push
/// begins).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aim {
    pub apex: f64,
    pub apex_z: f64,
    pub pitch: f64,
    /// The push's planned length, s: the velocity error is closed over what is left of it.
    pub push_s: f64,
}

/// Gains [E]: the pitch loop's frequency (Hz) and damping ratio; the posture term's stiffness, as a share
/// of each hinge's hold (`Cat::hold`); the push's force ramp-in, s.
const PITCH_HZ: f64 = 4.0;
const PITCH_ZETA: f64 = 1.0;
const POSTURE: f64 = 0.3;
const RAMP_S: f64 = 0.03;
/// The least time over which a velocity error is closed, s [E]: a step's worth of force never jumps.
const LEAST_S: f64 = 0.04;
/// The push's acceleration at most, in g [E].
const MOST_G: f64 = 2.5;
/// A paw bears load past this share of body weight [E].
const LOADED: f64 = 0.01;

/// The trunk's pitch, rad (nose up): the line from the pelvis's origin to the second thoracic's.
pub fn pitch(cat: &Cat, states: &[(DVec3, DQuat, DVec3, DVec3)]) -> f64 {
    let d = states[cat.link("thorax_2")].0 - states[0].0;
    d.y.atan2(-d.z)
}

/// What the launch remembers between steps.
#[derive(Debug, Clone, Default)]
pub struct Push {
    qp: qp::Solver,
    last_pitch: Option<f64>,
    /// The trunk's pitch as the push began.
    start_pitch: Option<f64>,
    /// The last solve, for the measurements, and the wrench it was asked for (N, N·m).
    pub forces: qp::Solution,
    pub asked: (DVec3, f64),
}

impl Push {
    /// The launch's drives for the step starting `since` s into the push, toward `aim`, on hinges of
    /// legs whose paws are down; the others' entries are left as they are. `posture` is each hinge's
    /// target angle for the posture term. Returns which legs were pushing.
    #[allow(clippy::too_many_arguments)]
    pub fn drive(
        &mut self,
        aba: &mut Aba,
        cat: &Cat,
        aim: Aim,
        since: f64,
        dt: f64,
        posture: &[f64],
        drives: &mut [Drive],
    ) -> [bool; 4] {
        let g = aba.settings.gravity;
        let states = aba.states();
        let (com, vel) = super::measure::com(aba);
        let m = cat.mass;
        let weight = m * g;
        // The take-off velocity from here.
        let rise = (aim.apex - com.y).max(0.0);
        let vy = (2.0 * g * rise).sqrt();
        let t_apex = (vy / g).max(0.05);
        let v_aim = DVec3::new(0.0, vy, (aim.apex_z - com.z) / t_apex);
        let left = (aim.push_s - since).max(LEAST_S);
        let ramp = (since / RAMP_S).clamp(0.0, 1.0);
        let mut accel = (v_aim - vel) / left * ramp;
        // No more than the push can give [E: 3 g over body weight's, about the reference's mean hind GRF].
        let most = MOST_G * g;
        if accel.length() > most {
            accel *= most / accel.length();
        }
        let force = (accel + DVec3::Y * g) * m;
        // The pitch loop: a PD on the trunk's line, about the right (+x for a cat facing −z).
        let p = pitch(cat, &states);
        let rate = self.last_pitch.map_or(0.0, |q| (p - q) / dt);
        self.last_pitch = Some(p);
        let inertia: f64 = aba
            .tree
            .links
            .iter()
            .zip(&states)
            .map(|(l, (at, rot, _, _))| {
                let r = *at + *rot * (l.com - l.origin) - com;
                l.mass * (r.y * r.y + r.z * r.z)
            })
            .sum();
        let w = std::f64::consts::TAU * PITCH_HZ;
        let start = *self.start_pitch.get_or_insert(p);
        let target = start + aim.pitch * (since / aim.push_s.max(1e-3)).clamp(0.0, 1.0);
        let moment = inertia * (w * w * (target - p) - 2.0 * PITCH_ZETA * w * rate);

        let legs = leg_links(cat);
        let paws = super::measure::paws(aba);
        let axis = |i: usize| states[i].1 * aba.tree.links[i].axis;
        let lever = |i: usize, contact: DVec3| -axis(i).cross(contact - states[i].0);
        // The torque hinge `i` needs to hold up the links below it.
        let hold = |i: usize| {
            let mut moment = DVec3::ZERO;
            for (k, l) in aba.tree.links.iter().enumerate() {
                if descends(aba, k, i) {
                    let c = states[k].0 + states[k].1 * (l.com - l.origin);
                    moment += (c - states[i].0).cross(DVec3::NEG_Y * l.mass * g);
                }
            }
            -axis(i).dot(moment)
        };
        let down: [bool; 4] =
            std::array::from_fn(|leg| aba.paw_forces[leg].length() > LOADED * weight);
        let contact = |leg: usize| paws[leg].0 - DVec3::Y * paws[leg].1;
        let qp_paws: [Option<qp::Paw>; 4] = std::array::from_fn(|leg| {
            if !down[leg] {
                return None;
            }
            let hinges = legs[leg]
                .iter()
                .map(|&i| {
                    let [dn, up] = aba.caps.caps(i, cat.groups[i], aba.q[i], aba.qd[i], 1.0);
                    let [dn0, up0] = aba.caps.caps(i, cat.groups[i], aba.q[i], 0.0, 1.0);
                    let (bound_plus, bound_minus) =
                        qp::bounds(up as f32, dn as f32, hold(i) as f32);
                    qp::Hinge {
                        lever: lever(i, contact(leg)).as_vec3(),
                        cap_plus: (up0 as f32).max(1e-3),
                        cap_minus: (dn0 as f32).max(1e-3),
                        bound_plus,
                        bound_minus,
                    }
                })
                .collect();
            Some(qp::Paw {
                contact: contact(leg).as_vec3(),
                hinges,
                support: 1.0,
            })
        });
        self.asked = (force, moment);
        if down.iter().any(|d| *d) {
            let girdles = (states[cat.link("thorax_2")].0 - states[0].0).length();
            // Roll's lever: the paws down's RMS half-track about the centre of mass.
            let across: Vec<f64> = (0..4)
                .filter(|l| down[*l])
                .map(|l| (contact(l).x - com.x).powi(2))
                .collect();
            let half_track = (across.iter().sum::<f64>() / across.len() as f64).sqrt();
            self.forces = self.qp.solve(&qp::Problem {
                com: com.as_vec3(),
                force: force.as_vec3(),
                moment: Vec3::X * moment as f32,
                weight: weight as f32,
                girdles_m: girdles as f32,
                roll_m: half_track as f32,
                friction: crate::physcat::FRICTION,
                right: Vec3::X,
                heading: Vec3::NEG_Z,
                paws: qp_paws,
                fz_min: [0.0; 4],
            });
        }
        for leg in 0..4 {
            if !down[leg] {
                continue;
            }
            let f = self.forces.forces[leg].as_dvec3();
            let c = contact(leg);
            let columns: Vec<Vec3> = legs[leg]
                .iter()
                .map(|&i| (-lever(i, c)).as_vec3())
                .collect();
            let pull: Vec<f32> = legs[leg]
                .iter()
                .map(|&i| {
                    (POSTURE * cat.hold(i) * (posture[i] - aba.q[i])
                        - POSTURE * cat.hold(i) * super::HOLD_DAMPING_S * aba.qd[i])
                        as f32
                })
                .collect();
            let ns = null_space(&columns, &pull);
            for (j, &i) in legs[leg].iter().enumerate() {
                let tau = lever(i, c).dot(f) + hold(i) + f64::from(ns[j]);
                // An implicit law about the hinge's angle whose torque at the step's start is `tau`, soft so
                // the torque holds through the step's substeps [E: a tenth of the hold].
                let k = 0.1 * cat.hold(i);
                drives[i] = Drive::Law {
                    k,
                    c: 0.0,
                    theta_eq: aba.q[i] + tau / k,
                    group: Some(cat.groups[i]),
                };
            }
        }
        down
    }
}

/// Whether link `k` is `i` or below it.
fn descends(aba: &Aba, k: usize, i: usize) -> bool {
    let mut at = Some(k);
    while let Some(j) = at {
        if j == i {
            return true;
        }
        at = aba.tree.links[j].parent;
    }
    false
}
