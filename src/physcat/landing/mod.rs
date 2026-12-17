//! physcat's landing controller on the reduced-coordinate engine (`aba`), for the 31-body cat (`anatomy31`).
//!
//! A drop has four phases per leg, each a set of the engine's own hinge drives (`Drive::Law`), always
//! capped by the hinge's muscle group (`muscle::cap`):
//!
//! 1. **Reach.** In flight the legs extend towards the ground (`Posture::reach`), loosely held.
//! 2. **Preactivation.** A leg stiffens `PREACTIVATION_S` before its paw's predicted touchdown, from its
//!    height over the ground under it and its fall speed (what a cat sees). Extensor EMG starts 50–100 ms
//!    before contact (`landing.pre_activation_ms`, Prochazka 1977 and McKinley 1983, not read: [E]).
//! 3. **Absorb.** From its touchdown a leg yields: its set point moves to a crouch (`Posture::crouch`) on a
//!    weak spring, and a strong damper works against the flexion, so the extensors lengthen while they pull
//!    (eccentric work; the elbow is the fore limb's main absorber, Wu et al. 2019 Table 4). The fore legs
//!    land first because the drop releases the cat nose down (the scene's) and the hind legs reach less.
//! 4. **Recover.** Once the trunk stops falling, each leg's set point returns along a ramp to the standing
//!    posture, and its stiffness to the stance hold's.
//!
//! The spine, neck, head and tail are held at rest throughout. No axial muscle group has a strength in
//! `muscle` but the lumbar one, so every axial hinge is capped by it [E].

use bevy::math::DVec3;

use super::aba::solver::{Aba, Drive};
use super::body::BODY;
use super::muscle::{self, Group};
use crate::reference::CatReference;

#[cfg(test)]
mod scenes;

/// Stiffness of the stance hold, per N·m of the hinge group's mean strength, N·m/rad, and its damping time
/// (c = k × this, s): the engine bench's own hold (`aba::harness::HOLD_STIFFNESS`, [E]).
pub const HOLD_STIFFNESS: f64 = 7.9;
pub const HOLD_DAMPING_S: f64 = 0.03;
/// In flight, the reach's stiffness as a share of the hold's [E].
pub const REACH_SHARE: f64 = 0.5;
/// Preactivated, the stiffness as a share of the hold's [E].
pub const PREACTIVE_SHARE: f64 = 1.5;
/// Absorbing: the spring towards the crouch, per N·m of strength (N·m/rad), and the damper (N·m·s/rad per
/// N·m) [E: fitted on the drops, `scenes`].
pub const ABSORB_STIFFNESS: f64 = 2.0;
pub const ABSORB_DAMPING_S: f64 = 0.25;
/// How long the set points take back to the stance, s [E].
pub const RECOVER_S: f64 = 0.3;
/// A paw is down when the ground pushes on it with more than this share of body weight [E].
pub const TOUCH_BW: f64 = 0.05;

/// The preactivation lead before predicted touchdown, s: `landing.pre_activation_ms` (−60 ms, [E]).
pub fn preactivation_s() -> f64 {
    -CatReference::get().landing["pre_activation_ms"]["value"]
        .as_f64()
        .expect("landing.pre_activation_ms")
        / 1000.0
}

/// A leg's phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Reach,
    Preactive,
    Absorb,
    Recover,
}

/// Angles from rest of every limb hinge, by the 18-body cat's segment name, for a posture.
#[derive(Debug, Clone, Copy)]
pub struct Pose {
    pub scapula: f64,
    pub shoulder: f64,
    pub elbow: f64,
    pub hip: f64,
    pub knee: f64,
    pub ankle: f64,
}

/// The landing's postures [E: fitted on the drops; the reference has touchdown and peak angles as graphs
/// only, `landing.not_read`].
pub struct Posture;

impl Posture {
    /// Pre-landing extension: fore legs reaching forward and down, hind legs a little less.
    pub fn reach() -> Pose {
        Pose {
            scapula: 0.1,
            shoulder: 0.2,
            elbow: -0.35,
            hip: 0.05,
            knee: 0.15,
            ankle: -0.1,
        }
    }

    /// Where the absorbing spring pulls: a deep crouch.
    pub fn crouch() -> Pose {
        Pose {
            scapula: -0.1,
            shoulder: -0.3,
            elbow: 1.2,
            hip: 0.6,
            knee: -0.9,
            ankle: 0.7,
        }
    }
}

/// One leg's hinges (link indices) by role, and its paw.
#[derive(Debug, Clone)]
pub struct Leg {
    pub fore: bool,
    /// (link, group, role).
    pub hinges: Vec<(usize, Group, Role)>,
    /// The paw's link and its shape's centre in the link's rest frame (from its origin) and radius.
    pub paw: (usize, DVec3, f64),
}

/// What a limb hinge does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Scapula,
    Abduction,
    Shoulder,
    Elbow,
    Hip,
    Knee,
    Ankle,
}

impl Role {
    fn of(group: Group) -> Self {
        match group {
            Group::Scapula => Role::Scapula,
            Group::ForeAbduction | Group::HindAbduction => Role::Abduction,
            Group::Shoulder => Role::Shoulder,
            Group::Elbow => Role::Elbow,
            Group::Hip => Role::Hip,
            Group::Knee => Role::Knee,
            Group::Ankle => Role::Ankle,
            Group::Lumbar => unreachable!("not a limb hinge"),
        }
    }

    fn angle(self, pose: &Pose, stand: f64) -> f64 {
        match self {
            Role::Scapula => pose.scapula,
            Role::Abduction => stand,
            Role::Shoulder => pose.shoulder,
            Role::Elbow => pose.elbow,
            Role::Hip => pose.hip,
            Role::Knee => pose.knee,
            Role::Ankle => pose.ankle,
        }
    }
}

/// The landing controller's state.
#[derive(Debug, Clone)]
pub struct Landing {
    pub legs: [Leg; 4],
    /// Every hinge's standing angle and group (limb hinges) or none (axial), by link.
    stand: Vec<f64>,
    groups: Vec<Option<Group>>,
    weight: f64,
    pub phase: [Phase; 4],
    /// When each leg preactivated and touched down, s.
    pub preactivated: [Option<f64>; 4],
    pub touchdown: [Option<f64>; 4],
    /// When the trunk stopped falling and recovery began, s, and the set points then.
    pub recover_from: Option<(f64, Vec<f64>)>,
    pub t: f64,
}

/// A mean strength, N·m.
fn mean_strength(group: Group) -> f64 {
    let s = muscle::strength(group);
    f64::from(0.5 * (s.plus.tau_max + s.minus.tau_max))
}

impl Landing {
    /// The controller for `aba`'s cat, standing at `stand` (by link).
    pub fn new(aba: &Aba, stand: Vec<f64>) -> Self {
        let tree = &aba.tree;
        let groups: Vec<Option<Group>> = tree
            .links
            .iter()
            .map(|l| {
                BODY.segments
                    .iter()
                    .find(|s| s.name == l.name)
                    .and_then(|s| s.hinge)
                    .map(|h| h.group)
            })
            .collect();
        let legs = std::array::from_fn(|leg| {
            let (paw_link, shape) = tree
                .links
                .iter()
                .enumerate()
                .find_map(|(i, l)| l.shapes.iter().find(|s| s.paw == Some(leg)).map(|s| (i, s)))
                .expect("a paw");
            let radius = f64::from(
                shape
                    .collider
                    .shape_scaled()
                    .as_ball()
                    .map_or(0.0, |b| b.radius),
            );
            let mut hinges = Vec::new();
            let mut at = Some(paw_link);
            while let Some(i) = at {
                if let Some(g) = groups[i] {
                    if g == Group::Lumbar {
                        break;
                    }
                    hinges.push((i, g, Role::of(g)));
                }
                at = tree.links[i].parent;
            }
            hinges.reverse();
            Leg {
                fore: hinges.iter().any(|h| h.2 == Role::Elbow),
                hinges,
                paw: (paw_link, shape.offset, radius),
            }
        });
        let weight = tree.links.iter().map(|l| l.mass).sum::<f64>() * aba.settings.gravity;
        Self {
            legs,
            stand,
            groups,
            weight,
            phase: [Phase::Reach; 4],
            preactivated: [None; 4],
            touchdown: [None; 4],
            recover_from: None,
            t: 0.0,
        }
    }

    /// Body weight, N.
    pub fn weight(&self) -> f64 {
        self.weight
    }

    /// Each paw's lowest point, world, and its velocity.
    pub fn paws(&self, states: &[(DVec3, bevy::math::DQuat, DVec3, DVec3)]) -> [(DVec3, DVec3); 4] {
        std::array::from_fn(|leg| {
            let (link, offset, r) = self.legs[leg].paw;
            let (at, rot, v, w) = states[link];
            let c = at + rot * offset;
            (c - DVec3::Y * r, v + w.cross(c - at))
        })
    }

    /// Sets every hinge's drive for the next step of `dt` from the cat's state: what it sees (each paw's
    /// height over the ground under it) and feels (each paw's ground force, from the last substep).
    pub fn step(&mut self, aba: &mut Aba, dt: f64) {
        let states = aba.states();
        let paws = self.paws(&states);
        let g = aba.settings.gravity;
        let lead = preactivation_s();
        // The trunk's vertical speed: its bodies' mass-weighted mean.
        let (mut mv, mut m) = (0.0, 0.0);
        for (i, l) in aba.tree.links.iter().enumerate() {
            if l.name.starts_with("lumbar") || l.name.starts_with("thorax") || l.name == "pelvis" {
                mv += l.mass * states[i].2.y;
                m += l.mass;
            }
        }
        let trunk_vy = mv / m;
        for leg in 0..4 {
            let (at, v) = paws[leg];
            let down = aba.paw_forces[leg].y > TOUCH_BW * self.weight;
            if down && self.touchdown[leg].is_none() {
                self.touchdown[leg] = Some(self.t);
                self.phase[leg] = Phase::Absorb;
                self.preactivated[leg].get_or_insert(self.t);
            }
            if self.phase[leg] == Phase::Reach {
                let ground = aba
                    .obstacles
                    .iter()
                    .filter_map(|o| o.top_below(at, 0.0))
                    .fold(f64::NEG_INFINITY, f64::max);
                // Time to contact: at − ground = −v·t + g·t²/2.
                let d = (at.y - ground).max(0.0);
                let fall = (-v.y).max(0.0);
                let tc = (-fall + (fall * fall + 2.0 * g * d).sqrt()) / g;
                if tc <= lead && fall > 0.5 {
                    self.phase[leg] = Phase::Preactive;
                    self.preactivated[leg] = Some(self.t);
                }
            }
        }
        // Recovery: every leg that has landed, once the trunk stops falling.
        if self.recover_from.is_none()
            && self.touchdown.iter().all(Option::is_some)
            && trunk_vy > -0.05
        {
            self.recover_from = Some((self.t, aba.q.clone()));
            self.phase = [Phase::Recover; 4];
        }

        // Axial hinges: held at rest, capped by the lumbar muscles [E].
        for i in 1..aba.n() {
            if self.groups[i].is_none() {
                let k = HOLD_STIFFNESS * mean_strength(Group::Lumbar);
                aba.drives[i] = Drive::Law {
                    k,
                    c: k * HOLD_DAMPING_S,
                    theta_eq: self.stand[i],
                    group: Some(Group::Lumbar),
                };
            }
        }
        for leg in 0..4 {
            for &(i, group, role) in &self.legs[leg].hinges {
                let s = mean_strength(group);
                let hold = HOLD_STIFFNESS * s;
                let (k, c, theta_eq) = match self.phase[leg] {
                    Phase::Reach => (
                        REACH_SHARE * hold,
                        REACH_SHARE * hold * HOLD_DAMPING_S,
                        role.angle(&Posture::reach(), self.stand[i]),
                    ),
                    Phase::Preactive => (
                        PREACTIVE_SHARE * hold,
                        PREACTIVE_SHARE * hold * HOLD_DAMPING_S,
                        role.angle(&Posture::reach(), self.stand[i]),
                    ),
                    Phase::Absorb => (
                        ABSORB_STIFFNESS * s,
                        ABSORB_DAMPING_S * s,
                        role.angle(&Posture::crouch(), self.stand[i]),
                    ),
                    Phase::Recover => {
                        let (t0, from) = self.recover_from.as_ref().expect("recovering");
                        let u = ((self.t - t0) / RECOVER_S).clamp(0.0, 1.0);
                        let u = u * u * (3.0 - 2.0 * u);
                        (
                            hold,
                            hold * HOLD_DAMPING_S,
                            from[i] + (self.stand[i] - from[i]) * u,
                        )
                    }
                };
                aba.drives[i] = Drive::Law {
                    k,
                    c,
                    theta_eq,
                    group: Some(group),
                };
            }
        }
        self.t += dt;
    }
}
