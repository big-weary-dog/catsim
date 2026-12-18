//! physcat's landing controller on the reduced-coordinate engine (`aba`), for the 31-body cat (`anatomy31`).
//!
//! Every hinge is driven only through the engine's own drive (`Drive::Law`), always capped by what its
//! muscles can pull (the engine's cap model, `aba::caps`; the drops use the Hill units). A drop has four
//! phases per leg, and a fifth for a hind leg that comes up short of a ledge:
//!
//! 1. **Reach.** In flight the legs extend towards the ground (`Tuning::reach`), loosely held.
//! 2. **Preactivation.** A leg stiffens `preactivation_s` before its paw's predicted touchdown, from its
//!    height over the ground under it and its fall speed (what a cat sees). Extensor EMG starts 50–100 ms
//!    before contact (`landing.pre_activation_ms`; Prochazka 1977 and McKinley 1983 not read: [E]).
//! 3. **Absorb.** From its touchdown a leg pushes on the ground with its share of the vertical force that
//!    stops each girdle at a constant deceleration just above the ground under its paws (what its legs push
//!    on; past a ledge's edge the ground under the girdle itself is a step lower): the front girdle's sternum
//!    `Tuning::sternum_low_m` over it, the pelvis `Tuning::pelvis_low_m` over it. The girdles' vertical
//!    forces, the fore-aft brake (horizontal momentum stopped over the vertical stop's time, so the planned
//!    deceleration points back along the velocity, within friction) and the roll, yaw and lateral restoring
//!    wrench are distributed across the stance paws through
//!    the body-force QP (`qp::Solver`), so an asymmetric or rolled landing carries a restoring moment
//!    without an early paw taking 100%. Each step the vertical deceleration is the one that stops the
//!    girdle's present fall in the height left, a = v²/(2·Δy), so the force stays flat over the whole
//!    stroke, the least peak for the stroke. The leg's hinges carry their paw's force as the torques that
//!    hold it (Jᵀ·F); a weak spring towards a crouch (`Tuning::crouch`) shapes how the leg folds. The legs
//!    flex while their extensors pull: eccentric work, the elbow foremost (Wu et al. 2019, Table 4). The
//!    fore legs land first because the drop releases the cat nose down (the scene's).
//! 4. **Scramble** (hind legs only). When the fore paws have landed on ground more than
//!    `Tuning::scramble_step_m` above a hind paw's (a ledge caught with the hind paws below or behind its
//!    edge), that leg tucks (`Tuning::scramble`) instead of reaching for the floor and, touching the face,
//!    pushes up it within friction; over the top it reaches and lands as the others. A joint-space tuck: it
//!    doesn't yet reach the face in the ledge catch (`scenes`).
//! 5. **Recover.** Once the trunk stops falling, each girdle is raised back to its standing height on a
//!    critically damped vertical spring, and the hinges' set points return to the standing posture on the
//!    stance hold's stiffness, both along a `Tuning::recover_s` ramp.
//!
//! The spine, neck, head and tail are held at their standing angles throughout. `muscle` has no cited
//! domestic-cat epaxial or cervical extensor group (Cuff et al. 2016 I gives felid scaling fits only and
//! the primary tables are paywalled), so the landing hold caps `thorax_1`/`thorax_2` at `THORAX_HOLD_NM`
//! (12.0 N·m [E], carrying the forelimb-to-trunk bending moment in 0.7–1.0 m drops) and the cervical/head
//! hinges at `NECK_HOLD_NM` (5.0 N·m [E]) — strong enough to keep the anterior thorax and head clear of
//! the ground across flat 0.7–1.0 m drops without folding to the joint stops. The remaining axial hinges
//! (lumbar, tail) stay capped by `Group::Lumbar` [E].
//!
//! Nothing outside tests steps it yet: the engine is not yet the game's plant. `scenes` holds the drops,
//! their gates and the report.
#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the game will step it once the engine is its plant"
    )
)]

use bevy::math::{DQuat, DVec3};

use super::FRICTION;
use super::aba::solver::{Aba, Drive};
use super::aba::world::Obstacle;
use super::body::BODY;
use super::muscle::{self, Group};
use super::qp;
use crate::reference::CatReference;

#[cfg(test)]
mod scenes;

/// The landing's postures, as angles from rest of each kind of limb hinge, rad.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub scapula: f64,
    pub shoulder: f64,
    pub elbow: f64,
    pub hip: f64,
    pub knee: f64,
    pub ankle: f64,
}

/// The controller's constants. Every one is [E]: fitted on the drops (`scenes`), as the reference has
/// touchdown and peak joint angles as graphs only (`landing.not_read`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tuning {
    /// Pre-landing extension, and where the absorbing legs' weak spring pulls. The reach sets the stroke: the
    /// fore legs reach to the elbow's extension stop, the sternum furthest over the fore paws the joints allow,
    /// and the hind legs as far as they keep the fore paws landing first.
    pub reach: Pose,
    pub crouch: Pose,
    /// The stance hold, per N·m of the hinge group's mean strength (N·m/rad), and its damping time
    /// (c = k × this, s): the engine bench's stiffness (`aba::harness::HOLD_STIFFNESS`), but five times its
    /// damping: with less, the landed cat rocks fore and aft for over a second [E].
    pub hold: f64,
    pub hold_damping_s: f64,
    /// In flight and preactivated, the stiffness as a share of the hold's.
    pub reach_share: f64,
    pub preactive_share: f64,
    /// Absorbing, the posture spring per N·m of strength (N·m/rad) and its damping time, s.
    pub absorb: f64,
    pub absorb_damping_s: f64,
    /// Where each girdle's fall is planned to stop, over the ground under its paws, m.
    pub sternum_low_m: f64,
    pub pelvis_low_m: f64,
    /// Recovery: its ramp, s, and the girdles' vertical spring, Hz (critically damped).
    pub recover_s: f64,
    pub recover_hz: f64,
    /// Roll, lateral and yaw balance loops for the stance wrench QP, Hz (critically damped) [E].
    pub roll_hz: f64,
    pub lateral_hz: f64,
    /// The fore-aft row's shortest stop, s: once the girdles' vertical stop is (nearly) done, horizontal
    /// momentum is braked over no less than this. Wu et al. 2019's fore buffer, about 47 ms [M].
    pub brake_floor_s: f64,
    /// A hind leg scrambles when the landed fore paws' ground is more than this above its paw's ground,
    /// m [E: paw scale].
    pub scramble_step_m: f64,
    /// The scrambling hind leg's tuck (hip, knee and ankle flexed: the paw brought up to the edge) [E:
    /// "the hind legs tuck and scramble up", cat-motion.md, footage].
    pub scramble: Pose,
    /// The scrambling paw's planned push on the face: the rear girdle's weight times (1 + this) upwards,
    /// pressed into the face hard enough for friction to carry it [E; under the jump's mean take-off
    /// acceleration, 23 m/s², jump design §7].
    pub scramble_lift_g: f64,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            reach: Pose {
                scapula: -0.35,
                shoulder: 0.84,
                elbow: -0.62,
                hip: -0.1,
                knee: 0.60,
                ankle: -0.52,
            },
            crouch: Pose {
                scapula: -0.45,
                shoulder: 0.45,
                elbow: 0.15,
                hip: 0.25,
                knee: -0.25,
                ankle: 0.25,
            },
            hold: 7.9,
            hold_damping_s: 0.15,
            reach_share: 0.5,
            preactive_share: 0.60,
            absorb: 3.2,
            absorb_damping_s: 0.030,
            sternum_low_m: 0.080,
            pelvis_low_m: 0.140,
            recover_s: 0.3,
            recover_hz: 3.0,
            roll_hz: 11.0,
            lateral_hz: 1.2,
            brake_floor_s: 0.047,
            scramble_step_m: 0.05,
            scramble: Pose {
                scapula: 0.0,
                shoulder: 0.0,
                elbow: 0.0,
                hip: 0.9,
                knee: -1.2,
                ankle: 1.2,
            },
            scramble_lift_g: 1.0,
        }
    }
}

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
    /// A hind leg whose paw is below or behind a ledge the fore paws landed on: it tucks to the edge and,
    /// on the face, pushes up.
    Scramble,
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
            Group::Lumbar | Group::AxialRollYaw => unreachable!("not a limb hinge"),
        }
    }

    /// This hinge's angle in `pose`; ab/adduction keeps its standing angle.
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

/// One leg's hinges (link, group, role), proximal first, and its paw: link, sphere centre from the link's
/// origin in rest axes, radius.
#[derive(Debug, Clone)]
pub struct Leg {
    pub fore: bool,
    pub hinges: Vec<(usize, Group, Role)>,
    pub paw: (usize, DVec3, f64),
}

/// A point fixed on a link: its place in rest root space.
#[derive(Debug, Clone, Copy)]
pub struct Mark {
    pub link: usize,
    pub rest: DVec3,
}

/// Each link's state as `Aba::states` gives it: origin, rotation, centre-of-mass velocity, angular velocity.
pub type States = [(DVec3, DQuat, DVec3, DVec3)];

impl Mark {
    /// The point's place and velocity, world.
    pub fn at(&self, aba: &Aba, states: &States) -> (DVec3, DVec3) {
        let l = &aba.tree.links[self.link];
        let (at, rot, v, w) = states[self.link];
        let p = at + rot * (self.rest - l.origin);
        let com = at + rot * (l.com - l.origin);
        (p, v + w.cross(p - com))
    }
}

/// The highest top of `obstacles` under `at`, or up to `PROBE_REACH_M` above it (a point sunk into a surface); or −∞.
pub fn ground_under(obstacles: &[Obstacle], at: DVec3) -> f64 {
    obstacles
        .iter()
        .filter_map(|o| o.top_below(at, PROBE_REACH_M))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// How far above a point the ground probe starts, m: a point sunk into a surface still finds its top.
const PROBE_REACH_M: f64 = 0.2;

/// The sternum's points, by link: the chest's skin at chest depth below the withers
/// (`body_shape.measures.chest_depth_over_withers_height` × `body.withers_height_m`, [E]), from the
/// shoulder joints back to the middle of the first thoracic segment.
pub fn sternum(aba: &Aba) -> Vec<Mark> {
    let r = CatReference::get();
    let y = r.value("body.withers_height_m")
        * (1.0 - r.value("body_shape.measures.chest_depth_over_withers_height"));
    let link = |n: &str| {
        aba.tree
            .links
            .iter()
            .position(|l| l.name == n)
            .unwrap_or_else(|| panic!("no link {n}"))
    };
    let (t1, t2, hum) = (link("thorax_1"), link("thorax_2"), link("humerus_l"));
    let front = aba.tree.links[hum].origin.z;
    let mid = aba.tree.links[t2].origin.z;
    let back = aba.tree.links[t1].origin.z;
    vec![
        Mark {
            link: t2,
            rest: DVec3::new(0.0, y, front),
        },
        Mark {
            link: t2,
            rest: DVec3::new(0.0, y, mid),
        },
        Mark {
            link: t1,
            rest: DVec3::new(0.0, y, (mid + back) / 2.0),
        },
    ]
}

/// The cat's mass, centre of mass and its velocity.
pub fn centre_of_mass(aba: &Aba, states: &States) -> (f64, DVec3, DVec3) {
    let (mut m, mut c, mut v) = (0.0, DVec3::ZERO, DVec3::ZERO);
    for (i, l) in aba.tree.links.iter().enumerate() {
        let (at, rot, vel, _) = states[i];
        m += l.mass;
        c += (at + rot * (l.com - l.origin)) * l.mass;
        v += vel * l.mass;
    }
    (m, c / m, v / m)
}

/// A girdle: the point whose fall it brakes, the mass it carries, and its standing height over the paws.
#[derive(Debug, Clone, Copy)]
struct Girdle {
    mark: Mark,
    mass: f64,
    stand_m: f64,
    low_m: f64,
}

/// The landing controller.
#[derive(Debug, Clone)]
pub struct Landing {
    pub tuning: Tuning,
    pub legs: [Leg; 4],
    /// The standing angle of every hinge, and each hinge's muscle group (none for the axial ones).
    stand: Vec<f64>,
    groups: Vec<Option<Group>>,
    /// Front (fore legs) and rear (hind legs).
    girdles: [Girdle; 2],
    mass: f64,
    weight: f64,
    girdles_m: f64,
    roll_inertia: f64,
    yaw_inertia: f64,
    qp: qp::Solver,
    pub forces: qp::Solution,
    pub phase: [Phase; 4],
    /// When each leg preactivated and touched down, s.
    pub preactivated: [Option<f64>; 4],
    pub touchdown: [Option<f64>; 4],
    /// When recovery began, s, and each girdle's height over the ground then.
    pub recover_from: Option<(f64, [f64; 2])>,
    pub t: f64,
}

/// A group's mean strength, N·m.
fn mean_strength(group: Group) -> f64 {
    let s = muscle::strength(group);
    f64::from(0.5 * (s.plus.tau_max + s.minus.tau_max))
}

/// Each leg's hinges and paw on `aba`'s tree, and each link's group.
fn legs_of(aba: &Aba) -> ([Leg; 4], Vec<Option<Group>>) {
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
            match groups[i] {
                Some(Group::Lumbar) => break,
                Some(g) => hinges.push((i, g, Role::of(g))),
                None => {}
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
    (legs, groups)
}

impl Landing {
    /// The controller for `aba`'s cat, whose standing posture is `standing`'s (the same tree, standing on
    /// level ground).
    pub fn new(aba: &Aba, standing: &mut Aba, tuning: Tuning) -> Self {
        let (legs, groups) = legs_of(aba);
        let states = standing.states();
        let (mass, com, _) = centre_of_mass(standing, &states);
        let paw = |leg: usize| {
            let (link, offset, r) = legs[leg].paw;
            let (at, rot, ..) = states[link];
            at + rot * offset - DVec3::Y * r
        };
        let paws: [DVec3; 4] = std::array::from_fn(paw);
        let floor = paws.iter().map(|p| p.y).sum::<f64>() / 4.0;
        let (fz, hz) = ((paws[0].z + paws[1].z) / 2.0, (paws[2].z + paws[3].z) / 2.0);
        // The fore legs' share of standing weight: the centre of mass between the paw pairs.
        let front = ((hz - com.z) / (hz - fz)).clamp(0.0, 1.0);
        let sternum = sternum(aba)[0];
        let pelvis = Mark {
            link: 0,
            rest: aba.tree.links[0].origin,
        };
        let height = |m: Mark| m.at(standing, &states).0.y - floor;
        let girdles = [
            Girdle {
                mark: sternum,
                mass: mass * front,
                stand_m: height(sternum),
                low_m: tuning.sternum_low_m,
            },
            Girdle {
                mark: pelvis,
                mass: mass * (1.0 - front),
                stand_m: height(pelvis),
                low_m: tuning.pelvis_low_m,
            },
        ];
        let girdles_m = (hz - fz).abs().max(0.1);
        let roll_inertia = mass * paws.iter().map(|p| (p.x - com.x).powi(2)).sum::<f64>() / 4.0;
        let yaw_inertia = mass * (girdles_m * 0.5).powi(2);
        Self {
            tuning,
            legs,
            stand: standing.q.clone(),
            groups,
            girdles,
            mass,
            weight: mass * aba.settings.gravity,
            girdles_m,
            roll_inertia,
            yaw_inertia,
            qp: qp::Solver::default(),
            forces: qp::Solution::default(),
            phase: [Phase::Reach; 4],
            preactivated: [None; 4],
            touchdown: [None; 4],
            recover_from: None,
            t: 0.0,
        }
    }

    /// Whether either paw under girdle `k` (0 front, 1 rear) stands.
    fn landed_girdle(&self, k: usize, stance: &[bool; 4]) -> bool {
        (0..4).any(|l| self.legs[l].fore == (k == 0) && stance[l])
    }

    /// Body weight, N.
    pub fn weight(&self) -> f64 {
        self.weight
    }

    /// Each paw's lowest point and its velocity, world.
    pub fn paws(&self, aba: &Aba, states: &States) -> [(DVec3, DVec3); 4] {
        std::array::from_fn(|leg| {
            let (link, offset, r) = self.legs[leg].paw;
            let c = Mark {
                link,
                rest: aba.tree.links[link].origin + offset,
            }
            .at(aba, states);
            (c.0 - DVec3::Y * r, c.1)
        })
    }

    /// Sets every hinge's drive for the next step of `dt` from the cat's state: what it sees (each paw's
    /// and girdle's height over the ground under it) and feels (each paw's ground force, from the last
    /// substep).
    pub fn step(&mut self, aba: &mut Aba, dt: f64) {
        let tune = self.tuning;
        let states = aba.states();
        let paws = self.paws(aba, &states);
        let g = aba.settings.gravity;
        let lead = preactivation_s();
        let under: [f64; 4] = std::array::from_fn(|l| ground_under(&aba.obstacles, paws[l].0));
        // The ground the landed fore paws stand on: a hind paw whose own ground is a step below it is below
        // or behind the ledge's edge, and scrambles (`Phase::Scramble`) rather than reaching for the floor.
        let fore_top = {
            let landed: Vec<f64> = (0..4)
                .filter(|&l| self.legs[l].fore && self.touchdown[l].is_some())
                .map(|l| under[l])
                .collect();
            (!landed.is_empty()).then(|| landed.iter().sum::<f64>() / landed.len() as f64)
        };
        for (leg, (at, v)) in paws.iter().enumerate() {
            let below = !self.legs[leg].fore
                && fore_top.is_some_and(|top| top - under[leg] > tune.scramble_step_m);
            match self.phase[leg] {
                Phase::Reach | Phase::Preactive if below => self.phase[leg] = Phase::Scramble,
                Phase::Scramble if !below => self.phase[leg] = Phase::Reach,
                _ => {}
            }
            // A scrambling paw's contact is with the face, not ground it stands on.
            let down = aba.paw_forces[leg].y > TOUCH_BW * self.weight
                && self.phase[leg] != Phase::Scramble;
            if down && self.touchdown[leg].is_none() {
                self.touchdown[leg] = Some(self.t);
                self.phase[leg] = Phase::Absorb;
            }
            if self.phase[leg] == Phase::Reach {
                // Time to contact: height = fall·t + g·t²/2.
                let d = (at.y - under[leg]).max(0.0);
                let fall = (-v.y).max(0.0);
                let tc = (-fall + (fall * fall + 2.0 * g * d).sqrt()) / g;
                if tc <= lead && fall > 0.5 {
                    self.phase[leg] = Phase::Preactive;
                    self.preactivated[leg] = Some(self.t);
                }
            }
        }
        // Each girdle's height over the ground under its paws, which is what its legs push on (the ground under
        // the girdle itself may be a step lower, past a ledge's edge), and its vertical speed.
        let girdle: [(f64, f64); 2] = std::array::from_fn(|k| {
            let (p, v) = self.girdles[k].mark.at(aba, &states);
            let under: Vec<f64> = (0..4)
                .filter(|&l| self.legs[l].fore == (k == 0))
                .map(|l| ground_under(&aba.obstacles, paws[l].0))
                .collect();
            (p.y - under.iter().sum::<f64>() / under.len() as f64, v.y)
        });
        let (_, _, com_v) = centre_of_mass(aba, &states);
        if self.recover_from.is_none()
            && self.touchdown.iter().all(Option::is_some)
            && com_v.y > -0.05
        {
            self.recover_from = Some((self.t, [girdle[0].0, girdle[1].0]));
            self.phase = [Phase::Recover; 4];
        }
        // Each girdle's vertical force from the ground, N.
        let force: [f64; 2] = std::array::from_fn(|k| {
            let gd = &self.girdles[k];
            let (y, vy) = girdle[k];
            match &self.recover_from {
                None => {
                    // Constant deceleration to a stop at the low mark: a = v²/(2·Δy),
                    // capped so nearing the floor does not ask the QP for an unbounded force.
                    let left = (y - gd.low_m).max(0.01);
                    let a = if vy < 0.0 {
                        (vy * vy / (2.0 * left)).min(20.0 * g)
                    } else {
                        0.0
                    };
                    gd.mass * (g + a)
                }
                Some((t0, from)) => {
                    let u = ((self.t - t0) / tune.recover_s).clamp(0.0, 1.0);
                    let s = u * u * (3.0 - 2.0 * u);
                    let ds = 6.0 * u * (1.0 - u) / tune.recover_s;
                    let target = from[k] + (gd.stand_m - from[k]) * s;
                    let rate = (gd.stand_m - from[k]) * ds;
                    let w = std::f64::consts::TAU * tune.recover_hz;
                    gd.mass * (g + w * w * (target - y) + 2.0 * w * (rate - vy)).max(0.0)
                }
            }
        });

        // Distribute the girdles' vertical forces and roll/yaw/lateral restoring wrench across the
        // stance paws through the body-force QP (`qp::Solver`).
        let (_, com, _) = centre_of_mass(aba, &states);
        let (front_link, rear_link) = (self.girdles[0].mark.link, self.girdles[1].mark.link);
        let fwd_raw =
            (states[front_link].1 * DVec3::NEG_Z + states[rear_link].1 * DVec3::NEG_Z).with_y(0.0);
        let heading = fwd_raw.try_normalize().unwrap_or(DVec3::NEG_Z);
        let right = heading.cross(DVec3::Y).normalize();
        let up_front = states[front_link].1 * DVec3::Y;
        let up_rear = states[rear_link].1 * DVec3::Y;
        let up_avg = (up_front + up_rear).try_normalize().unwrap_or(DVec3::Y);
        let ang_avg = 0.5 * (states[front_link].3 + states[rear_link].3);
        let roll = up_avg.dot(right).atan2(up_avg.dot(DVec3::Y));
        let front_roll = up_front.dot(right).atan2(up_front.dot(DVec3::Y));
        let rear_roll = up_rear.dot(right).atan2(up_rear.dot(DVec3::Y));
        let roll_rate = ang_avg.dot(heading);
        let yaw_rate = ang_avg.dot(DVec3::Y);
        let roll_spread = roll
            .abs()
            .max(front_roll.abs())
            .max(rear_roll.abs())
            .max((roll + 0.08 * roll_rate).abs());

        let stance_paws: [bool; 4] =
            std::array::from_fn(|leg| matches!(self.phase[leg], Phase::Absorb | Phase::Recover));
        let (mut f_y, mut m_pitch) = (0.0, 0.0);
        for (k, pair) in [[0, 1], [2, 3]].into_iter().enumerate() {
            let landed: Vec<usize> = pair.into_iter().filter(|&l| stance_paws[l]).collect();
            if !landed.is_empty() {
                let paw_mid =
                    landed.iter().map(|&l| paws[l].0).sum::<DVec3>() / landed.len() as f64;
                let fk = force[k] * (landed.len() as f64 / 2.0);
                f_y += fk;
                m_pitch += (paw_mid - com).dot(heading) * fk;
            }
        }
        let stance_count = stance_paws.iter().filter(|&&b| b).count();
        let support = if stance_count > 0 {
            stance_paws
                .iter()
                .enumerate()
                .filter(|&(_, &b)| b)
                .map(|(l, _)| paws[l].0)
                .sum::<DVec3>()
                / stance_count as f64
        } else {
            com
        };
        let wl = std::f64::consts::TAU * tune.lateral_hz;
        let lateral = if self.recover_from.is_some() {
            self.mass * (wl * wl * (support - com).dot(right) - 2.0 * wl * com_v.dot(right))
        } else {
            -self.mass * 2.0 * wl * com_v.dot(right)
        };
        // A scrambling hind paw on the face: the force it plans to take from it (`Tuning::scramble_lift_g`),
        // up, and pressed into the face (the wall's push on it points along the contact's horizontal force,
        // away from the face) as hard as friction needs to carry that, on the QP's pyramid edge.
        let edge = f64::from(FRICTION) / std::f64::consts::SQRT_2;
        let push: [Option<DVec3>; 4] = std::array::from_fn(|leg| {
            let contact = aba.paw_forces[leg];
            (self.phase[leg] == Phase::Scramble && contact.length() > TOUCH_BW * self.weight).then(
                || {
                    let lift = 0.5 * self.girdles[1].mass * g * (1.0 + tune.scramble_lift_g);
                    let away = contact.with_y(0.0).try_normalize().unwrap_or(-heading);
                    DVec3::Y * lift + away * (lift / edge)
                },
            )
        });
        let pushed = push.iter().flatten().sum::<DVec3>();
        let fore_aft = if self.recover_from.is_some() {
            self.mass * (wl * wl * (support - com).dot(heading) - 2.0 * wl * com_v.dot(heading))
        } else if stance_count > 0 {
            // The fore-aft row: the cat's horizontal momentum is stopped over the time the girdles' planned
            // vertical stop still takes (no less than `Tuning::brake_floor_s`), so the planned deceleration
            // points back along the centre of mass's velocity, as a landing animal's leg force does (Lee et
            // al. 2025). Within what friction on the stance paws allows; less what a scrambling paw pushes.
            let stop = (0..2)
                .filter(|&k| self.landed_girdle(k, &stance_paws))
                .filter_map(|k| {
                    let (_, vy) = girdle[k];
                    let a = force[k] / self.girdles[k].mass - g;
                    (vy < 0.0 && a > 0.0).then(|| -vy / a)
                })
                .fold(tune.brake_floor_s, f64::max);
            let want = -self.mass * com_v.dot(heading) / stop - pushed.dot(heading);
            want.clamp(-edge * f_y, edge * f_y)
        } else {
            0.0
        };
        if self.recover_from.is_none() {
            // The braking force acts at the paws, below the centre of mass: its moment is part of the
            // wrench asked for, so the trunk pivots over the fore paws (Zhang et al. 2014) rather than the
            // QP trading vertical force to cancel it.
            m_pitch += (support - com).cross(heading * fore_aft).dot(right);
        }
        let wr = std::f64::consts::TAU * tune.roll_hz;
        // Clamp the requested roll moment to what the vertical forces on the stance paws can
        // carry: asking for more forces the QP to push `com` sideways in the direction of the
        // fall to fake extra roll torque via `(-h) × F_x`.
        let (dx_min, dx_max) = stance_paws
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b)
            .map(|(l, _)| (paws[l].0 - com).dot(right))
            .fold((0.0_f64, 0.0_f64), |(lo, hi), dx| (lo.min(dx), hi.max(dx)));
        let m_roll_raw = self.roll_inertia * (wr * wr * roll + 2.0 * wr * roll_rate);
        let m_roll = m_roll_raw.clamp(f_y * dx_min * 0.9, f_y * dx_max * 0.9);
        let m_yaw = -self.yaw_inertia * 2.0 * wr * yaw_rate;

        let qp_paws: [Option<qp::Paw>; 4] = std::array::from_fn(|leg| {
            if !stance_paws[leg] {
                return None;
            }
            let contact = paws[leg].0;
            let hinges = self.legs[leg]
                .hinges
                .iter()
                .map(|&(i, group, role)| {
                    let (at, rot, ..) = states[i];
                    let axis = rot * aba.tree.links[i].axis;
                    let lever = -axis.cross(contact - at);
                    let s = muscle::strength(group);
                    // Bound sagittal hinges by the Katz lengthening plateau (1.5× isometric;
                    // `aba.drives` enforces the exact instantaneous Hill cap per substep). Leave
                    // abduction (resting on its passive stop in rolled landings) and scapula
                    // (single-hinge stand-in for the #93 sling) open so they do not throttle
                    // the leg's vertical force.
                    let (bound_plus, bound_minus) =
                        if matches!(role, Role::Abduction | Role::Scapula) {
                            (1e3, 1e3)
                        } else {
                            qp::bounds(1.5 * s.plus.tau_max, 1.5 * s.minus.tau_max, 0.0)
                        };
                    qp::Hinge {
                        lever: lever.as_vec3(),
                        cap_plus: s.plus.tau_max.max(1e-3),
                        cap_minus: s.minus.tau_max.max(1e-3),
                        bound_plus,
                        bound_minus,
                    }
                })
                .collect();
            Some(qp::Paw {
                contact: contact.as_vec3(),
                hinges,
                support: 1.0,
            })
        });
        self.forces = self.qp.solve(&qp::Problem {
            com: com.as_vec3(),
            force: (right * lateral + DVec3::Y * f_y + heading * fore_aft).as_vec3(),
            moment: (right * m_pitch - heading * m_roll + DVec3::Y * m_yaw).as_vec3(),
            weight: self.weight as f32,
            girdles_m: self.girdles_m as f32,
            // One lever for every moment axis, as before the per-axis levers.
            pitch_m: self.girdles_m as f32,
            roll_m: self.girdles_m as f32,
            friction: FRICTION,
            right: right.as_vec3(),
            heading: heading.as_vec3(),
            paws: qp_paws,
            fz_min: [0.0; 4],
        });
        let solution = self.forces;

        // Axial hinges: held at their standing angles. `thorax_1`/`thorax_2` and the cervical/head
        // hinges use [E] epaxial / neck extensor strengths: the project's papers have no domestic-cat
        // neck or thoracic extensor values (Cuff et al. 2016 I gives felid scaling fits only; primary
        // tables paywalled), so 12.0 N·m on `thorax_1`/`thorax_2` (carrying the forelimb-to-trunk
        // bending moment) and 5.0 N·m on neck/head [E] keep the anterior thorax and head clear across
        // flat 0.7–1.0 m drops without folding to their stops. The remaining axial hinges (lumbar,
        // tail) stay capped by `Group::Lumbar`.
        const THORAX_HOLD_NM: f64 = 12.0;
        const NECK_HOLD_NM: f64 = 5.0;
        for i in 1..aba.n() {
            if self.groups[i].is_none() {
                let name = aba.tree.links[i].name.as_str();
                let axial_cap = if name.starts_with("thorax") {
                    Some(THORAX_HOLD_NM)
                } else if name.starts_with("neck") || name.starts_with("head") {
                    Some(NECK_HOLD_NM)
                } else {
                    None
                };
                if let Some(tau_max) = axial_cap {
                    let k = tune.hold * tau_max;
                    let c = k * tune.hold_damping_s;
                    let (q, qd) = (aba.q[i], aba.qd[i]);
                    let target = self.stand[i];
                    let tau_cmd = k * (target - q) - c * qd;
                    let theta_eq = if tau_cmd.abs() > tau_max {
                        q + (tau_cmd.clamp(-tau_max, tau_max) + c * qd) / k
                    } else {
                        target
                    };
                    aba.drives[i] = Drive::Law {
                        k,
                        c,
                        theta_eq,
                        group: None,
                    };
                } else {
                    let k = tune.hold * mean_strength(Group::Lumbar);
                    aba.drives[i] = Drive::Law {
                        k,
                        c: k * tune.hold_damping_s,
                        theta_eq: self.stand[i],
                        group: Some(Group::Lumbar),
                    };
                }
            }
        }
        for leg in 0..4 {
            let p = paws[leg].0;
            let f_paw = push[leg].unwrap_or(solution.forces[leg].as_dvec3());
            for &(i, group, role) in &self.legs[leg].hinges {
                let s = mean_strength(group);
                let hold = tune.hold * s;
                // The torque that holds the ground's force on the paw: −(axis × (paw − hinge))·F.
                let (at, rot, ..) = states[i];
                let axis = rot * aba.tree.links[i].axis;
                let tau = (-axis.cross(p - at)).dot(f_paw);
                let (k, c, theta_eq) = match self.phase[leg] {
                    Phase::Reach | Phase::Preactive => {
                        let share = if self.phase[leg] == Phase::Reach {
                            tune.reach_share
                        } else {
                            tune.preactive_share
                        };
                        // Abduct symmetrically by |roll| (and predicted roll from roll_rate) in
                        // flight: zero net angular momentum, identical to standing at 0° roll,
                        // and widens the support polygon so the downhill paw lands outside the
                        // centre of mass at 5–15° roll or after righting.
                        let (k_limb, target) = if role == Role::Abduction {
                            let l = &aba.tree.links[i];
                            (hold, (self.stand[i] + 2.0 * roll_spread).clamp(l.lo, l.hi))
                        } else {
                            (share * hold, role.angle(&tune.reach, self.stand[i]))
                        };
                        (k_limb, k_limb * tune.hold_damping_s, target)
                    }
                    Phase::Absorb => {
                        let k = tune.absorb * s;
                        (
                            k,
                            k * tune.absorb_damping_s,
                            role.angle(&tune.crouch, self.stand[i]) + tau / k,
                        )
                    }
                    Phase::Scramble => {
                        if push[leg].is_some() {
                            // On the face: push, extending towards the reach as Absorb does to the crouch.
                            let k = tune.absorb * s;
                            (
                                k,
                                k * tune.absorb_damping_s,
                                role.angle(&tune.reach, self.stand[i]) + tau / k,
                            )
                        } else {
                            (
                                hold,
                                hold * tune.hold_damping_s,
                                role.angle(&tune.scramble, self.stand[i]),
                            )
                        }
                    }
                    Phase::Recover => {
                        let (t0, _) = self.recover_from.as_ref().expect("recovering");
                        let u = ((self.t - t0) / tune.recover_s).clamp(0.0, 1.0);
                        let k = tune.absorb * s + (hold - tune.absorb * s) * u;
                        (k, k * tune.hold_damping_s, self.stand[i] + tau / k)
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
