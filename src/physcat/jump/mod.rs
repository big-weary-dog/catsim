//! Physical jumping on the reduced-coordinate engine (`aba`, REPORT.md) with the 31-body cat (`anatomy31`):
//! a take-off controller and its measurements against the reference's `jump` section.
//!
//! The controller (`Controller`) schedules every hinge's drive (`aba::solver::Drive::Law`), each capped by
//! its muscle group (`muscle::cap`), through five phases:
//!
//! 1. **Settle**: the stance hold (the scale bench's law) on the standing pose.
//! 2. **Crouch** (the preparatory phase, `jump.crouch_prep_s`): the hind limb folds toward the plan's crouch
//!    angles, the fore limb folds and the trunk lowers.
//! 3. **Launch**: the push (`launch::Push`) aims the centre of mass at a ballistic apex, holds the trunk's
//!    pitch and spreads the ground force over the loaded paws within every hinge's cap, while the posture
//!    opens from crouch toward the take-off angles (`jump.joint_angles_deg.takeoff`). A limb whose paws
//!    leave the ground lifts (fore) or opens toward take-off (hind).
//! 4. **Flight**, from the hind paws' lift-off: the hind limb tucks, the fore limb reaches up and forward.
//! 5. **Land**, from the first paw's touch on the ledge: the fore paws hook its top and hold and the hind
//!    limb stays tucked for `Plan::land_tuck_s`; then the get-up (`getup::Getup`) stands the cat onto the
//!    stance hold from however it came down.
//!
//! The push never asks a hinge for more than its cap, so the controller never asks more than a muscle can
//! give. On the Hill caps, read at every hinge's rate, it takes off at up to about 2 m/s and lands on a
//! 0.25 m ledge (`Plan::ledge_25`; REPORT.md). `measure` reads a run against
//! the reference; `view` draws its side view.
#![cfg_attr(
    not(test),
    allow(dead_code, reason = "the plant seam will step the jumping cat")
)]

pub mod launch;
pub mod measure;

use measure::Log;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod view;

use bevy::math::{DQuat, DVec3};

use super::aba::caps::{CapModel, Caps};
use super::aba::model::{Tree, d3};
use super::aba::solver::{Aba, Drive, Settings};
use super::aba::world::Obstacle;
use super::body::{BODY, REAR};
use super::getup::{self, Getup};
use super::muscle::{self, Group};
use super::{DROP_M, PHYSICS_HZ};

/// The get-up takes over once the centre of mass is slower than this after the landing, m/s [E], or this
/// long after the first touch at the latest, s [E].
const SETTLED_MPS: f64 = 0.1;
const STAND_BY_S: f64 = 1.0;

/// The engine's step and substeps: physcat's 240 Hz, 2 substeps (REPORT.md).
pub const STEP_S: f64 = 1.0 / PHYSICS_HZ;

/// The stance hold, as the scale bench's (`aba::harness`, test-only there): k = this × the hinge group's
/// mean strength, c = k × `HOLD_DAMPING_S` [E].
pub const HOLD_STIFFNESS: f64 = 7.9;
pub const HOLD_DAMPING_S: f64 = 0.03;

/// A push's damping, N·m·s/rad [E]: light beside its stiffness, `Plan::k_max`.
pub const PUSH_DAMPING: f64 = 0.2;

/// A joint the controller names: its link on each side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Joint {
    Hip,
    Knee,
    Ankle,
    Shoulder,
    Elbow,
}

impl Joint {
    /// The `BODY` body whose hinge this joint is.
    fn body(self) -> &'static str {
        match self {
            Joint::Hip => "femur",
            Joint::Knee => "tibia",
            Joint::Ankle => "tarsus",
            Joint::Shoulder => "humerus",
            Joint::Elbow => "forearm",
        }
    }
}

/// The 31-body cat's links as the controller drives them.
#[derive(Debug, Clone)]
pub struct Cat {
    /// Each link's muscle group: a limb hinge's `BODY` group; every axial hinge (spine, neck, head, tail)
    /// takes the lumbar spine's [E: the only axial row of `muscle::STRENGTH`].
    pub groups: Vec<Group>,
    /// The standing angle of each link, rad from rest.
    pub standing: Vec<f64>,
    /// Each sagittal limb hinge's included angle at rest (deg) and its sign: included = rest + sign × θ.
    included: Vec<Option<(f64, f64)>>,
    pub names: Vec<String>,
    /// The bodies' masses, kg.
    pub mass: f64,
}

impl Cat {
    pub fn new(tree: &Tree) -> Self {
        let standing_body = BODY.standing_angles();
        let of = |name: &str| BODY.segments.iter().position(|s| s.name == name);
        let mut groups = Vec::new();
        let mut standing = Vec::new();
        let mut included = Vec::new();
        for l in &tree.links {
            let seg = of(&l.name);
            let hinge = seg.and_then(|i| BODY.segments[i].hinge);
            groups.push(hinge.map_or(Group::Lumbar, |h| h.group));
            standing.push(seg.map_or(0.0, |i| f64::from(standing_body[i])));
            // + closes the hip, ankle and elbow, opens the knee and shoulder (`muscle::Group`). The joint's
            // fully open angle is the limit on its opening side, so rest = open − sign × that limit.
            let sign = match hinge.map(|h| h.group) {
                Some(Group::Hip | Group::Ankle | Group::Elbow) => Some(-1.0),
                Some(Group::Knee | Group::Shoulder) => Some(1.0),
                _ => None,
            };
            included.push(sign.map(|s: f64| {
                let rom = match hinge.expect("a hinge").group {
                    Group::Hip => "hip",
                    Group::Knee => "stifle",
                    Group::Ankle => "tarsus",
                    Group::Shoulder => "shoulder",
                    _ => "elbow",
                };
                let open = crate::reference::CatReference::get()
                    .value(&format!("joint_rom.{rom}.extension_deg"));
                let at = if s > 0.0 { l.hi } else { l.lo };
                (open - s * at.to_degrees(), s)
            }));
        }
        Self {
            groups,
            standing,
            included,
            names: tree.links.iter().map(|l| l.name.clone()).collect(),
            mass: tree.links.iter().map(|l| l.mass).sum(),
        }
    }

    pub fn link(&self, name: &str) -> usize {
        self.names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("no link {name}"))
    }

    /// A joint's link on side `side` (`"l"` or `"r"`).
    pub fn joint(&self, joint: Joint, side: &str) -> usize {
        self.link(&format!("{}_{side}", joint.body()))
    }

    /// A sagittal limb hinge's included angle (deg) at hinge angle `theta`.
    pub fn included(&self, link: usize, theta: f64) -> f64 {
        let (rest, sign) = self.included[link].expect("a sagittal limb hinge");
        rest + sign * theta.to_degrees()
    }

    /// The hinge angle at which a sagittal limb hinge's included angle is `deg`.
    pub fn theta(&self, link: usize, deg: f64) -> f64 {
        let (rest, sign) = self.included[link].expect("a sagittal limb hinge");
        ((deg - rest) * sign).to_radians()
    }

    /// The stance hold's stiffness on `link`.
    pub fn hold(&self, link: usize) -> f64 {
        let s = muscle::strength(self.groups[link]);
        HOLD_STIFFNESS * 0.5 * f64::from(s.plus.tau_max + s.minus.tau_max)
    }

    /// The most `link`'s muscles can pull it the way `tau` asks, at `theta` and `rate`, by the cap model
    /// `caps` (the solver's, `Aba::caps`), the agonists fully active, with the plant's other hinges turning
    /// at `rates` (`CapModel::caps_moving`, as the solver reads its caps: `Aba::cap_rates`).
    pub fn cap(
        &self,
        caps: &dyn CapModel,
        link: usize,
        tau: f64,
        theta: f64,
        rate: f64,
        rates: &[f64],
    ) -> f64 {
        let [down, up] = caps.caps_moving(link, self.groups[link], theta, rate, 1.0, rates);
        if tau >= 0.0 { up } else { down }
    }
}

/// The 31-body cat standing on the ground plane y = `floor`, facing −Z, its pelvis at `x`, `z`: the
/// 18-body cat's standing root (as the harness spawns it, its lowest paw `DROP_M` up) with every hinge at its
/// standing angle and held there.
pub fn spawn(settings: Settings, obstacles: Vec<Obstacle>, floor: f64, x: f64, z: f64) -> Aba {
    let tree = Tree::anatomy31();
    let cat = Cat::new(&tree);
    let body = &*BODY;
    let pose = body.pose(&body.standing_angles());
    let lowest = body
        .standing_paws()
        .iter()
        .zip(&body.legs)
        .map(|(c, segs)| {
            f64::from(c.y)
                - f64::from(
                    body.segments[*segs.last().expect("a leg")]
                        .paw
                        .expect("paw")
                        .1,
                )
        })
        .fold(f64::INFINITY, f64::min);
    let (at, rot) = pose[REAR];
    let root = d3(at) + DVec3::new(x, floor + f64::from(DROP_M) - lowest, z);
    let mut aba = Aba::new(
        tree,
        settings,
        root,
        rot.as_dquat().normalize(),
        &cat.standing,
    );
    aba.obstacles = obstacles;
    for i in 1..aba.n() {
        let k = cat.hold(i);
        aba.drives[i] = Drive::Law {
            k,
            c: k * HOLD_DAMPING_S,
            theta_eq: cat.standing[i],
            group: Some(cat.groups[i]),
        };
    }
    aba
}

/// The world's ground: a box whose top is y = 0, as the harness's, with physcat's paw friction.
pub fn ground() -> Obstacle {
    use avian3d::prelude::Friction;
    Obstacle::cuboid(
        DVec3::new(0.0, -0.5, 0.0),
        DVec3::new(20.0, 1.0, 20.0),
        DQuat::IDENTITY,
    )
    .with_friction(Friction::new(super::FRICTION))
}

/// A box ledge `height` m tall whose near face is at z = `face` (the cat faces −Z, so the box lies beyond).
pub fn ledge(height: f64, face: f64) -> Obstacle {
    use avian3d::prelude::Friction;
    let depth = 0.6;
    Obstacle::cuboid(
        DVec3::new(0.0, height / 2.0, face - depth / 2.0),
        DVec3::new(1.0, height, depth),
        DQuat::IDENTITY,
    )
    .with_friction(Friction::new(super::FRICTION))
}

/// The jump's plan: its timings, angles and drive settings. Angles are included degrees for the sagittal
/// limb joints and rad from rest elsewhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
    /// The stance before the crouch, s.
    pub settle_s: f64,
    /// The crouch's fold, then its hold, s (`jump.crouch_prep_s`).
    pub crouch_s: f64,
    pub hold_s: f64,
    /// Crouch angles, deg: hip, knee, ankle; shoulder, elbow. The reference's maximal-jump crouch
    /// (`jump.joint_angles_deg.crouch`: 90°, 45°, 80°) puts the knee where its Hill cap is least; a ledge
    /// needs less, so the hind angles are searched from a shallower crouch [E].
    pub crouch: [f64; 5],
    /// Take-off targets, deg: hip, knee, ankle (`jump.joint_angles_deg.takeoff`).
    pub takeoff: [f64; 3],
    /// The fore limb's lift once its paws carry nothing, deg: shoulder, elbow.
    pub fore_lift: [f64; 2],
    /// The spine's pitch during launch, rad per pitch hinge (+ lifts the front).
    pub spine_launch: f64,
    /// Flight: hind tuck (hip, knee, ankle) and fore reach (shoulder, elbow), deg.
    pub tuck: [f64; 3],
    pub reach: [f64; 2],
    /// Land: the hind limb stays tucked this long after the first touch, so its paws come up over the edge,
    /// then stands, s.
    pub land_tuck_s: f64,
    /// Stiffness of a drive at its cap, N·m/rad: far beyond any cap, so the cap is the torque.
    pub k_max: f64,
    /// The push (`launch`): the centre of mass's apex over the ledge's top (or over standing, with no
    /// ledge), m; its place past the ledge's face there, m; the trunk's pitch change over the push, rad; the
    /// push's planned length, s.
    pub apex_over: f64,
    pub apex_past: f64,
    pub pitch: f64,
    pub push_s: f64,
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            settle_s: 0.3,
            crouch_s: 0.4,
            hold_s: 0.1,
            crouch: [90.0, 95.0, 100.0, 80.0, 80.0],
            takeoff: [164.0, 160.0, 150.0],
            fore_lift: [70.0, 60.0],
            spine_launch: 0.05,
            tuck: [70.0, 50.0, 60.0],
            reach: [150.0, 150.0],
            land_tuck_s: 0.1,
            k_max: 400.0,
            apex_over: 0.4,
            apex_past: 0.0,
            pitch: 0.2,
            push_s: 0.3,
        }
    }
}

/// `Plan::ledge_25`'s searched part (`Plan::as_vec`): CMA-ES's best onto a 0.25 m ledge whose face is 0.10 m
/// ahead of the standing fore paws (`tests::explore`, seed 23, 150 generations from the max-effort plan,
/// on the Hill caps).
const LEDGE_25: [f64; 20] = [
    0.3450, 0.0772, 79.8638, 116.1843, 25.0000, 153.1679, 0.1500, 25.0000, 143.8153, 66.3489,
    25.0000, 170.0000, 0.1688, 0.4000, 0.3689, 0.2583, 0.1913, 86.0124, 25.0000, 90.0362,
];

impl Plan {
    /// The jump onto a 0.25 m ledge 0.10 m ahead (`LEDGE_25`).
    pub fn ledge_25() -> Self {
        Self::default().with_vec(&LEDGE_25)
    }

    /// The searched part of a plan as a vector (the search's order), and back. The hind limb's take-off
    /// angles are the reference's and stay out of it.
    pub fn as_vec(self) -> Vec<f64> {
        let mut v = vec![self.crouch_s, self.hold_s, self.crouch[3], self.crouch[4]];
        v.extend([self.fore_lift[0], self.fore_lift[1], self.spine_launch]);
        v.extend(self.tuck);
        v.extend(self.reach);
        v.push(self.land_tuck_s);
        v.extend([self.apex_over, self.apex_past, self.pitch, self.push_s]);
        v.extend([self.crouch[0], self.crouch[1], self.crouch[2]]);
        v
    }

    /// A plan from `as_vec`'s vector over `self`, each value held within its joint's range of motion and
    /// sane timings.
    pub fn with_vec(self, v: &[f64]) -> Self {
        let deg = |x: f64| x.clamp(25.0, 170.0);
        let crouch = [deg(v[17]), deg(v[18]), deg(v[19]), deg(v[2]), deg(v[3])];
        Self {
            crouch_s: v[0].clamp(0.15, 1.5),
            hold_s: v[1].clamp(0.0, 0.5),
            crouch,
            fore_lift: [deg(v[4]), deg(v[5])],
            spine_launch: v[6].clamp(-0.15, 0.15),
            tuck: [deg(v[7]), deg(v[8]), deg(v[9])],
            reach: [deg(v[10]), deg(v[11])],
            land_tuck_s: v[12].clamp(0.0, 0.5),
            apex_over: v[13].clamp(0.0, 0.4),
            apex_past: v[14].clamp(-0.1, 0.4),
            pitch: v[15].clamp(-0.3, 1.0),
            push_s: v[16].clamp(0.08, 0.4),
            ..self
        }
    }
}

/// Where the jump is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Settle,
    Crouch,
    Launch,
    Flight,
    Land,
}

/// The take-off controller: sets every hinge's drive each step from the phase and the paws' loads.
#[derive(Debug, Clone)]
pub struct Controller {
    pub cat: Cat,
    pub plan: Plan,
    pub phase: Phase,
    /// When the launch began and the hind paws left, s.
    pub launch_at: Option<f64>,
    pub flight_at: Option<f64>,
    pub land_at: Option<f64>,
    /// A counterfactual for measurement only: the pushes' muscles `strength` times as strong. A push then
    /// becomes a constant torque each step of `strength` × its cap at the step's start (`muscle::cap`), as
    /// an uncapped engine drive of unit stiffness. `None`, the default, leaves every drive to the engine's
    /// cap.
    pub strength: Option<f64>,
    /// The ground's whole force on the cat over the last step, N: `run` sets it from the cat's change in
    /// momentum (m·Δv/Δt + m·g), so a shin or a tarsus on the ground counts as well as a paw.
    pub ground: DVec3,
    /// The ledge, if any: its height and its near face's z.
    pub ledge: Option<(f64, f64)>,
    /// The centre of mass's height standing, m, read as the crouch begins.
    pub stand_com: Option<f64>,
    /// The push's memory.
    pub push: launch::Push,
    /// The stand once landed (`getup::Getup`, built on the standing cat as the crouch begins), and when it
    /// took over, s: the hind limb's `Plan::land_tuck_s` after the first touch.
    pub getup: Option<Getup>,
    pub stand_at: Option<f64>,
}

/// The smoothstep from 0 to 1 over `x` in 0..1.
fn ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl Controller {
    pub fn new(cat: Cat, plan: Plan) -> Self {
        Self {
            cat,
            plan,
            phase: Phase::Settle,
            launch_at: None,
            flight_at: None,
            land_at: None,
            strength: None,
            ground: DVec3::ZERO,
            ledge: None,
            stand_com: None,
            push: launch::Push::default(),
            getup: None,
            stand_at: None,
        }
    }

    /// A hold toward `theta` at `k`, capped by the link's muscles: damped over `HOLD_DAMPING_S` as the
    /// stance hold, or by `PUSH_DAMPING` at the push's stiffness, so the damper does not eat the push.
    fn law(&self, link: usize, theta: f64, k: f64) -> Drive {
        Drive::Law {
            k,
            c: if k >= self.plan.k_max {
                PUSH_DAMPING
            } else {
                k * HOLD_DAMPING_S
            },
            theta_eq: theta,
            group: Some(self.cat.groups[link]),
        }
    }

    /// Sets `aba`'s drives for the step starting at time `t` (s from the run's start).
    pub fn drive(&mut self, aba: &mut Aba, t: f64) {
        let p = self.plan;
        let weight = self.cat.mass * aba.settings.gravity;
        let load = |leg: usize| aba.paw_forces[leg].length() / weight;
        // The ground's whole push (paws, and any other body touching), from the cat's change in momentum.
        let pushed = self.ground.length() / weight;
        let hind_down = load(2) + load(3) > 0.02 || pushed > 0.02;
        let crouch_at = p.settle_s;
        let launch_at = p.settle_s + p.crouch_s + p.hold_s;
        self.phase = match self.phase {
            Phase::Settle if t >= crouch_at => {
                self.stand_com = Some(measure::com(aba).0.y);
                let mut standing = aba.clone();
                self.getup = Some(Getup::new(aba, &mut standing, getup::Tuning::default()));
                Phase::Crouch
            }
            Phase::Crouch if t >= launch_at => {
                self.launch_at = Some(t);
                Phase::Launch
            }
            // The hind paws have pushed and left (a step past the onsets, so a crouch's lightness does not
            // count).
            Phase::Launch if !hind_down && t > launch_at + 0.05 => {
                self.flight_at = Some(t);
                Phase::Flight
            }
            Phase::Flight if (0..4).any(|leg| load(leg) > 0.05) || pushed > 0.05 => {
                self.land_at = Some(t);
                Phase::Land
            }
            phase => phase,
        };
        // Landed, the hind limb's tuck over and the centre of mass settled (or `STAND_BY_S` gone): the
        // get-up stands the cat from however it came down, girdle by girdle onto the stance hold, the ledge's
        // top as its ground. Engaged with a hind paw still coming over the edge, it gathers, then rolls.
        let since = t - self.land_at.unwrap_or(t);
        let settled = measure::com(aba).1.length() < SETTLED_MPS;
        if self.phase == Phase::Land
            && (self.stand_at.is_some()
                || (since >= p.land_tuck_s && settled)
                || since >= STAND_BY_S)
            && let Some(getup) = self.getup.as_mut()
        {
            if self.stand_at.is_none() {
                self.stand_at = Some(t);
                getup.engage(aba);
                let st = aba.states();
                eprintln!(
                    "TEMPGETUP engage t {t:.3} phase {:?} down {:?}",
                    getup.phase(),
                    getup.sense_down(aba, &st)
                );
            }
            let before = getup.phase();
            getup.step(aba, STEP_S);
            if getup.phase() != before {
                eprintln!("TEMPGETUP t {t:.3} -> {:?}", getup.phase());
            }
            return;
        }
        let sides = ["l", "r"];
        let standing = self.cat.standing.clone();
        // Everything holds its standing angle unless the phase says otherwise.
        let mut drives: Vec<Drive> = (0..aba.n())
            .map(|i| self.law(i, standing[i], self.cat.hold(i)))
            .collect();
        drives[0] = Drive::Free;
        let set = |drives: &mut Vec<Drive>, joint: Joint, deg: f64, k: Option<f64>| {
            for side in sides {
                let i = self.cat.joint(joint, side);
                let k = k.unwrap_or_else(|| self.cat.hold(i));
                drives[i] = self.law(i, self.cat.theta(i, deg), k);
            }
        };
        let stand_deg = |joint: Joint| {
            let i = self.cat.joint(joint, "l");
            self.cat.included(i, standing[i])
        };
        let hind = [Joint::Hip, Joint::Knee, Joint::Ankle];
        let fore = [Joint::Shoulder, Joint::Elbow];
        match self.phase {
            Phase::Settle => {}
            Phase::Crouch => {
                let s = ease((t - crouch_at) / p.crouch_s);
                for (j, joint) in hind.iter().chain(&fore).enumerate() {
                    let a = stand_deg(*joint);
                    set(&mut drives, *joint, a + (p.crouch[j] - a) * s, None);
                }
            }
            Phase::Launch => {
                let since = t - launch_at;
                // Off the ground, the fore limb lifts and the hind limb opens toward take-off.
                set(&mut drives, Joint::Shoulder, p.fore_lift[0], None);
                set(&mut drives, Joint::Elbow, p.fore_lift[1], None);
                for (j, joint) in hind.iter().enumerate() {
                    set(&mut drives, *joint, p.takeoff[j], None);
                }
                self.spine(&mut drives, p.spine_launch);
                // The posture each pushing leg keeps: the hind limb from crouch to take-off with the push.
                let mut posture = standing.clone();
                let s = ease(since / p.push_s);
                for (j, joint) in hind.iter().enumerate() {
                    for side in sides {
                        let i = self.cat.joint(*joint, side);
                        posture[i] = self
                            .cat
                            .theta(i, p.crouch[j] + (p.takeoff[j] - p.crouch[j]) * s);
                    }
                }
                for (j, joint) in fore.iter().enumerate() {
                    for side in sides {
                        let i = self.cat.joint(*joint, side);
                        posture[i] = self.cat.theta(i, p.crouch[3 + j]);
                    }
                }
                let stand = self.stand_com.unwrap_or(0.2);
                let aim = match self.ledge {
                    Some((height, face)) => launch::Aim {
                        apex: height + p.apex_over,
                        apex_z: face - p.apex_past,
                        pitch: p.pitch,
                        push_s: p.push_s,
                    },
                    None => launch::Aim {
                        apex: stand + p.apex_over,
                        apex_z: measure::com(aba).0.z - p.apex_past,
                        pitch: p.pitch,
                        push_s: p.push_s,
                    },
                };
                let cat = self.cat.clone();
                self.push
                    .drive(aba, &cat, aim, since, STEP_S, &posture, &mut drives);
            }
            Phase::Flight => {
                for (j, joint) in hind.iter().enumerate() {
                    set(&mut drives, *joint, p.tuck[j], Some(p.k_max));
                }
                set(&mut drives, Joint::Shoulder, p.reach[0], Some(p.k_max));
                set(&mut drives, Joint::Elbow, p.reach[1], Some(p.k_max));
            }
            Phase::Land => {
                for joint in fore {
                    set(&mut drives, joint, stand_deg(joint), None);
                }
                // Until the get-up takes over, the hind limb stays tucked so its paws come over the edge.
                for (j, joint) in hind.iter().enumerate() {
                    set(&mut drives, *joint, p.tuck[j], Some(p.k_max));
                }
            }
        }
        if let Some(scale) = self.strength {
            for (i, d) in drives.iter_mut().enumerate() {
                if let Drive::Law { k, c, theta_eq, .. } = *d
                    && k >= p.k_max
                {
                    let (th, w) = (aba.q[i], aba.qd[i]);
                    let law = k * (theta_eq - th) - c * w;
                    let cap = self.cat.cap(&*aba.caps, i, law, th, w, &aba.qd);
                    let tau = law.signum() * (scale * cap).min(law.abs());
                    *d = Drive::Law {
                        k: 1.0,
                        c: 0.0,
                        theta_eq: th + tau,
                        group: None,
                    };
                }
            }
        }
        aba.drives = drives;
    }

    /// The spine's pitch hinges (lumbar and thorax) each held `pitch` rad from standing.
    fn spine(&self, drives: &mut [Drive], pitch: f64) {
        for seg in ["lumbar_1", "lumbar_2", "lumbar_3", "thorax_1"] {
            let i = self.cat.link(&format!("{seg}.pitch"));
            drives[i] = self.law(i, self.cat.standing[i] + pitch, self.cat.hold(i));
        }
    }
}

/// One `HillCaps` for every run in the process: its cap tables fill lazily, so a fresh one per run would
/// refill them each time. Every run's tree is `Tree::anatomy31`.
fn shared_hill_caps(tree: &Tree) -> std::sync::Arc<dyn CapModel> {
    static SHARED: std::sync::OnceLock<std::sync::Arc<dyn CapModel>> = std::sync::OnceLock::new();
    SHARED.get_or_init(|| Caps::Hill.model(tree)).clone()
}

/// One run of a jump: the controller over `seconds` on `obstacles`, every substep logged, with the pushes'
/// muscles `strength` times as strong (`Controller::strength`, for measurement; `None`: as they are). The
/// engine steps at `STEP_S` in `settings.substeps` substeps, taken one at a time so each is logged; the drives
/// are set once a step, as `Aba::step` would take them.
pub fn run_with(
    plan: Plan,
    settings: Settings,
    obstacles: Vec<Obstacle>,
    ledge: Option<(f64, f64)>,
    seconds: f64,
    strength: Option<f64>,
) -> (Controller, Log, Aba) {
    run_each(
        plan,
        settings,
        obstacles,
        ledge,
        seconds,
        strength,
        |_, _, _| {},
    )
}

/// `run_with` (`ledge`: the ledge's height and near face's z, for the push's aim), calling `each` after every step with the cat, the controller and the step's end time.
#[allow(clippy::too_many_arguments)]
pub fn run_each(
    plan: Plan,
    settings: Settings,
    obstacles: Vec<Obstacle>,
    ledge: Option<(f64, f64)>,
    seconds: f64,
    strength: Option<f64>,
    mut each: impl FnMut(&mut Aba, &Controller, f64),
) -> (Controller, Log, Aba) {
    let substeps = settings.substeps.max(1);
    let mut aba = spawn(
        Settings {
            substeps: 1,
            ..settings
        },
        obstacles,
        0.0,
        0.0,
        0.0,
    );
    if matches!(settings.caps, Caps::Hill) {
        aba.caps = shared_hill_caps(&aba.tree);
    }
    let mut ctl = Controller::new(Cat::new(&aba.tree), plan);
    ctl.strength = strength;
    ctl.ledge = ledge;
    let mut log = Log::default();
    let h = STEP_S / f64::from(substeps);
    let steps = (seconds / STEP_S).round() as usize;
    for k in 0..steps {
        let t = k as f64 * STEP_S;
        ctl.drive(&mut aba, t);
        for sub in 0..substeps {
            let q0 = aba.q.clone();
            aba.step(h);
            let at = t + h * f64::from(sub + 1);
            log.push(&mut aba, &ctl.cat, ctl.phase, at, &q0, h);
        }
        ctl.ground = log.samples.last().map_or(DVec3::ZERO, |x| x.ground);
        each(&mut aba, &ctl, t + STEP_S);
    }
    (ctl, log, aba)
}
