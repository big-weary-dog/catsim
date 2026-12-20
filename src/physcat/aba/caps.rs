//! What a muscle-driven hinge's muscles can pull, each way: the solver's cap model, chosen once per plant
//! (`Settings::caps`). The drive is boxed by it and the cap decided at the substep's end rate
//! (`solver::Aba::substep`).
//!
//! - `HillCaps`, the default: `muscle::cap`, physcat's one source of strength, which the controller and
//!   its effort QP read too. For the hip, knee, ankle, shoulder and elbow hinges it is the Hill
//!   muscle–tendon units (`physcat::hill`, `hill_cap`): the muscles pulling the way asked at the agonists'
//!   activation, the others at `hill::mtu::A_MIN`, each at its quasi-static equilibrium at the hinge's angle
//!   and rate; the cap is their net torque that way (none if it pulls the other way). A unit crossing two
//!   of the leg's joints shortens at both joints' rates where the plant's are given
//!   (`CapModel::caps_moving`; `muscle::cap` holds the other joint still), the other joint at its rest
//!   angle. The scapula, ab/adduction and axial hinges have no Hill units and take `muscle::lumped_cap`,
//!   scaled on a joint whose caps are held to what it carries (`link_cap`).
//! - `MuscleCaps`: every hinge on `muscle::lumped_cap`, each group's lumped strength with no force–length
//!   term: a comparison, not what physcat runs.

use std::fmt::Debug;
use std::sync::{LazyLock, OnceLock};

use super::model::Tree;
use crate::physcat::body::BODY;
use crate::physcat::hill::curves::Passive;
use crate::physcat::hill::geometry::Joint;
use crate::physcat::hill::mtu::{A_MIN, Eval};
use crate::physcat::hill::params::Muscle;
#[cfg(test)]
use crate::physcat::hill::tests::TAIL_JUMP;
use crate::physcat::hill::{self, MUSCLES};
use crate::physcat::muscle::{self, Group};

/// Hill's elbow angle reads this much less than the reference rest pose's (Rahmati et al.'s convention
/// against the joint centres', `docs/reference/cat-anatomy-dossier.md`: about 15° in stance) [E].
const HILL_ELBOW_OFFSET_DEG: f64 = -15.0;

/// A cap model: the most hinge `link`'s muscles (group `group`) can pull it, down then up (N·m, ≥ 0), at
/// angle `theta` from rest and rate `theta_dot`, with the agonists at `activation` (0–1).
pub trait CapModel: Debug + Send + Sync {
    fn caps(
        &self,
        link: usize,
        group: Group,
        theta: f64,
        theta_dot: f64,
        activation: f64,
    ) -> [f64; 2];

    /// `caps` with the plant's other hinges turning at `rates` (by link): a muscle crossing another
    /// hinge too shortens at both rates. `caps` holds them still.
    fn caps_moving(
        &self,
        link: usize,
        group: Group,
        theta: f64,
        theta_dot: f64,
        activation: f64,
        _rates: &[f64],
    ) -> [f64; 2] {
        self.caps(link, group, theta, theta_dot, activation)
    }

    /// `caps_moving` at `theta` with the other hinges at `rates`, as a function of this hinge's rate
    /// alone (`RateCurve::at`), giving the same values: for a solve that reads one hinge's caps at many of
    /// its rates, so what the rate does not change is worked out once.
    fn by_rate<'a>(
        &'a self,
        link: usize,
        group: Group,
        theta: f64,
        activation: f64,
        rates: &'a [f64],
    ) -> RateCurve<'a>;
}

/// A hinge's caps, down then up, by its rate (`CapModel::by_rate`): what the rate does not change, held
/// inline so a solve can make one per capped hinge each substep without touching the heap.
#[expect(
    clippy::large_enum_variant,
    reason = "made on the stack per capped hinge each substep; boxing the table is the allocation this avoids"
)]
pub enum RateCurve<'a> {
    /// `caps_moving` called outright at each rate.
    Moving {
        model: &'a dyn CapModel,
        link: usize,
        group: Group,
        theta: f64,
        activation: f64,
        rates: &'a [f64],
    },
    /// A Hill hinge's full-activation tables (`HillHinge::table_by_rate`).
    Table(TableCurve),
}

impl RateCurve<'_> {
    /// The caps down then up at this hinge's rate `theta_dot`.
    pub fn at(&self, theta_dot: f64) -> [f64; 2] {
        match self {
            RateCurve::Moving {
                model,
                link,
                group,
                theta,
                activation,
                rates,
            } => model.caps_moving(*link, *group, *theta, theta_dot, *activation, rates),
            RateCurve::Table(curve) => curve.at(theta_dot),
        }
    }
}

/// Which cap model a plant uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Caps {
    /// `MuscleCaps`.
    Muscle,
    /// `HillCaps`.
    #[default]
    Hill,
    /// `HillCaps`, with the hind ankles driven by their muscle–tendon units instead (`ankles::Ankles`,
    /// M6.0's first muscled hinges; their caps are then unused).
    Ankles,
}

/// The environment variable that picks the cap model for the physcat plant (`muscle`, `hill` or `ankles`;
/// `hill` when absent).
pub const CAPS_ENV: &str = "PHYSCAT_CAPS";

impl Caps {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "muscle" => Ok(Caps::Muscle),
            "hill" => Ok(Caps::Hill),
            "ankles" => Ok(Caps::Ankles),
            other => Err(format!(
                "`{CAPS_ENV}` takes muscle, hill or ankles, not `{other}`"
            )),
        }
    }

    /// This process's cap model (`CAPS_ENV`), read once.
    pub fn current() -> Self {
        static CURRENT: std::sync::OnceLock<Caps> = std::sync::OnceLock::new();
        *CURRENT.get_or_init(|| match std::env::var(CAPS_ENV) {
            Ok(name) => Self::parse(&name).unwrap_or_else(|e| panic!("{e}")),
            Err(_) => Caps::default(),
        })
    }

    /// The model for `tree`'s hinges.
    pub fn model(self, tree: &Tree) -> std::sync::Arc<dyn CapModel> {
        match self {
            Caps::Muscle => std::sync::Arc::new(MuscleCaps),
            Caps::Hill | Caps::Ankles => std::sync::Arc::new(HillCaps::new(tree)),
        }
    }
}

/// `muscle::lumped_cap`, scaled by the activation.
#[derive(Debug, Clone, Copy)]
pub struct MuscleCaps;

impl CapModel for MuscleCaps {
    fn caps(
        &self,
        _link: usize,
        group: Group,
        _theta: f64,
        theta_dot: f64,
        activation: f64,
    ) -> [f64; 2] {
        [-1.0, 1.0].map(|pull| activation * muscle::lumped_cap(group, pull, theta_dot))
    }

    fn by_rate<'a>(
        &'a self,
        link: usize,
        group: Group,
        theta: f64,
        activation: f64,
        rates: &'a [f64],
    ) -> RateCurve<'a> {
        RateCurve::Moving {
            model: self,
            link,
            group,
            theta,
            activation,
            rates,
        }
    }
}

/// A hinge as the Hill units see it.
#[derive(Debug, Clone)]
pub(super) struct HillHinge {
    pub(super) joint: Joint,
    /// Hill's joint angles (rad, included) with this hinge's limb at rest: the angles of the joints it
    /// does not move, for the units that cross two [E: the other joint held at rest].
    pub(super) rest: [f64; 5],
    /// Included angle per radian of hinge turn: ±1, negative when + closes the joint.
    pub(super) slope: f64,
    /// The units crossing this joint, in parts each read from its own table: first those crossing no
    /// other joint of the leg, then each crossing another, alone (its rate here is its own).
    parts: Vec<Vec<usize>>,
}

/// The table a hinge's full-activation caps are read from, in Hill's angle (`TABLE_ANGLE_STEP` from 0 to
/// π) and rate (steps of `TABLE_RATE_STEP` in asinh(q̇ / `TABLE_RATE_SCALE`), to ± `TABLE_RATE_NODES`
/// steps): filled from when the first `HillCaps` is made (`prefill`), and bilinear between nodes [E: a Hill
/// cap call costs about 10 µs, the solver asks for each capped hinge's twice a substep].
const TABLE_ANGLE_STEP: f64 = 2.0 * std::f64::consts::PI / 180.0;
const TABLE_ANGLES: usize = 91;
const TABLE_RATE_SCALE: f64 = 2.0;
const TABLE_RATE_STEP: f64 = 0.125;
const TABLE_RATE_NODES: usize = 36;

/// A part's table: by (angle node, rate node), its units' net torque at full activation (+ opening)
/// pulling closing, then opening.
#[derive(Debug)]
struct Table(Vec<OnceLock<[f64; 2]>>);

/// Each Hill-backed group's hinge and its parts' full-activation tables, built once: the fore groups from
/// the left fore leg, the hind from the left hind (the legs mirror, so their right twins read the same).
static GROUPS: LazyLock<Vec<(Group, HillHinge, Vec<Table>)>> = LazyLock::new(|| {
    let mut out = Vec::new();
    for leg in [0, 2] {
        for &seg in &BODY.legs[leg] {
            let Some(hinge) = hill_hinge(seg) else {
                continue;
            };
            let group = BODY.segments[seg].hinge.expect("a limb hinge").group;
            let rates = 2 * TABLE_RATE_NODES + 1;
            let tables = hinge
                .parts
                .iter()
                .map(|_| Table((0..TABLE_ANGLES * rates).map(|_| OnceLock::new()).collect()))
                .collect();
            out.push((group, hinge, tables));
        }
    }
    out
});

/// The Hill joint of a group with Hill units.
fn joint_of(group: Group) -> Option<Joint> {
    match group {
        Group::Hip => Some(Joint::Hip),
        Group::Knee => Some(Joint::Knee),
        Group::Ankle => Some(Joint::Ankle),
        Group::Shoulder => Some(Joint::Shoulder),
        Group::Elbow => Some(Joint::Elbow),
        _ => None,
    }
}

/// `BODY` segment `seg`'s hinge as the Hill units see it, if its group has them.
pub(super) fn hill_hinge(seg: usize) -> Option<HillHinge> {
    let segment = &BODY.segments[seg];
    let joint = joint_of(segment.hinge?.group)?;
    let inc = BODY.included(seg)?;
    // The leg's rest angles, in Hill's convention, and its joints.
    let mut rest = [std::f64::consts::FRAC_PI_2; 5];
    let mut in_leg = [false; 5];
    for &other in &BODY.legs[segment.leg?] {
        let (Some(h), Some(inc)) = (BODY.segments[other].hinge, BODY.included(other)) else {
            continue;
        };
        let j = joint_of(h.group).expect("a limb joint");
        let offset = if j == Joint::Elbow {
            HILL_ELBOW_OFFSET_DEG
        } else {
            0.0
        };
        rest[j.index()] = (f64::from(inc.rest_deg) + offset).to_radians();
        in_leg[j.index()] = true;
    }
    let model = hill::model();
    let crosses = |m: usize, k: Joint| model.muscles[m].arm(k, &rest) != 0.0;
    let (mut one, mut two) = (Vec::new(), Vec::new());
    for m in (0..MUSCLES).filter(|&m| crosses(m, joint)) {
        let other = Joint::ALL
            .iter()
            .any(|&k| k != joint && in_leg[k.index()] && crosses(m, k));
        if other {
            two.push(vec![m]);
        } else {
            one.push(m);
        }
    }
    Some(HillHinge {
        joint,
        rest,
        slope: f64::from(inc.deg_per_rad).to_radians(),
        parts: std::iter::once(one).chain(two).collect(),
    })
}

/// An axial joint's muscles can pull at most this many times the gravity moment of what it carries, held
/// horizontal (`link_cap`) [E: no cat N·m or PCSA for the neck, head or tail muscles was found (Cuff et al.
/// 2016 J Anat 229, Wickland, Baker & Peterson 1991, Walker, Vierck & Ritz 1998 give no readable values); a
/// cat holds its head and tail up against gravity and whips them, and 4× leaves room to lift and swing].
pub const CARRY_CAP_FACTOR: f64 = 4.0;

/// Gravity for `link_cap`'s moment, m/s² (the solver's default `Settings::gravity`).
const GRAVITY: f64 = 9.81;

/// Link `i`'s muscles' isometric caps, down then up (N·m): its muscle group's (`Tree::muscle_group`,
/// `muscle::strength`'s τmax each way), and on a joint whose caps are held to what it carries
/// (`Link::carry_cap`: `Tree::anatomy31_tissue`'s axial joints) at most `CARRY_CAP_FACTOR` × the gravity
/// moment of what it carries held horizontal (its carried mass × g × the carried centre of mass's distance
/// from the joint's axis, at rest). This is what keeps a 13 g tail tip from a 2.3 N·m cap. `None` for a link
/// with no group. `HillCaps` scales a lumped cap by this over the group's τmax, the way it pulls; the learned
/// env's hold stiffness reads it.
pub fn link_cap(tree: &Tree, i: usize) -> Option<[f64; 2]> {
    let s = muscle::strength(tree.muscle_group(i)?);
    let group = [s.minus.tau_max, s.plus.tau_max].map(f64::from);
    let l = &tree.links[i];
    if !l.carry_cap {
        return Some(group);
    }
    let (mass, com) = tree.carried_mass(i);
    let r = com - l.origin;
    let lever = (r - l.axis * r.dot(l.axis)).length();
    let most = CARRY_CAP_FACTOR * mass * GRAVITY * lever;
    Some(group.map(|g| g.min(most)))
}

/// `group`'s Hill caps at full activation, down then up (N·m, ≥ 0), at `theta` from rest and rate
/// `theta_dot`; `None` for a group with no Hill units. `muscle::cap` reads this.
#[cfg(test)]
pub fn hill_cap(group: Group, theta: f64, theta_dot: f64) -> Option<[f64; 2]> {
    let (_, hinge, tables) = GROUPS.iter().find(|(g, ..)| *g == group)?;
    prefill();
    Some(hinge.hinge_caps(theta, theta_dot, [0.0; 5], 1.0, Some(tables)))
}

/// The Hill units' caps where a hinge has them, `muscle::lumped_cap` elsewhere: `muscle::cap`, at the
/// agonists' activation.
#[derive(Debug)]
pub struct HillCaps {
    /// By link: its group's place in `GROUPS`, if it has Hill units, and its leg's hinges by Hill joint
    /// (the tree's link and its slope).
    hinges: Vec<Option<(usize, Leg)>>,
    /// By link: true for non-limb axial roll/yaw hinges (bilateral muscles: `Group::AxialRollYaw`).
    axial_roll_yaw: Vec<bool>,
    /// By link: its lumped caps' share of its group's, down then up (`link_cap`); 1 but where the joint's
    /// caps are held to what it carries.
    share: Vec<[f64; 2]>,
}

/// A leg's hinges by Hill joint: the tree's link turning it and its slope.
type Leg = [Option<(usize, f64)>; 5];

/// How far from a hinge's standing node `prefill` fills before it returns, in angle nodes then rate nodes
/// (±16°, and ±2.35 rad/s at the hinge's own rate): a standing or walking cat reads only these, about 5% of
/// the nodes [E: the game's 2 s load rule; the full fill took 1.6–3.6 s at load, 4 to 16 cores].
const NEAR_ANGLES: usize = 8;
const NEAR_RATES: usize = 8;

/// Fill `GROUPS`' tables, once: the nodes near each hinge's standing pose (`NEAR_ANGLES`, `NEAR_RATES`) on
/// all cores before returning, then the rest on background threads nearest first, leaving a core to the
/// game. A node read before it is filled is computed by its reader, as `table_node` does; the values are
/// the same whoever fills them [E: a lazily filled node cost about 0.1 ms, and a cold fallen cat reads
/// hundreds a frame].
fn prefill() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let rates = 2 * TABLE_RATE_NODES + 1;
        let mut nodes: Vec<_> = GROUPS
            .iter()
            .flat_map(|(_, hinge, tables)| {
                let stand = (hinge.rest[hinge.joint.index()] / TABLE_ANGLE_STEP).round() as usize;
                hinge
                    .parts
                    .iter()
                    .zip(tables)
                    .flat_map(move |(part, table)| {
                        (0..table.0.len()).map(move |i| {
                            let a = (i / rates).abs_diff(stand);
                            let r = (i % rates).abs_diff(TABLE_RATE_NODES);
                            // Rings around the standing node, scaled so the near box is ring 0.
                            let ring = (a.saturating_sub(1) / NEAR_ANGLES)
                                .max(r.saturating_sub(1) / NEAR_RATES);
                            let near = a <= NEAR_ANGLES && r <= NEAR_RATES;
                            (
                                !near as usize * (1 + ring),
                                hinge,
                                part.as_slice(),
                                table,
                                i,
                            )
                        })
                    })
            })
            .collect();
        // Stable, so each ring keeps every group's nodes interleaved below.
        nodes.sort_by_key(|n| n.0);
        let split = nodes.partition_point(|n| n.0 == 0);
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let fill =
            |nodes: &[(usize, &HillHinge, &[usize], &Table, usize)], t: usize, threads: usize| {
                // Interleaved, so each thread gets every group's costly and cheap nodes alike.
                for &(_, hinge, part, table, i) in nodes.iter().skip(t).step_by(threads) {
                    hinge.table_node(part, table, i);
                }
            };
        let (near, far) = nodes.split_at(split);
        std::thread::scope(|scope| {
            for t in 0..cores {
                scope.spawn(move || fill(near, t, cores));
            }
        });
        let far: std::sync::Arc<[_]> = far.into();
        let threads = cores.saturating_sub(1).max(1);
        for t in 0..threads {
            let far = std::sync::Arc::clone(&far);
            std::thread::Builder::new()
                .name("cap-tables".into())
                .spawn(move || fill(&far, t, threads))
                .expect("a cap-table thread");
        }
    });
}

/// Every node of `GROUPS`' tables, filled now on this thread where the background has not reached it: for
/// measurements that must not share the cores with the fill.
#[cfg(test)]
pub(crate) fn fill_now() {
    prefill();
    for (_, hinge, tables) in GROUPS.iter() {
        for (part, table) in hinge.parts.iter().zip(tables) {
            for i in 0..table.0.len() {
                hinge.table_node(part, table, i);
            }
        }
    }
}

impl HillCaps {
    /// The caps for `tree`'s links, matched to `BODY`'s segments by name, their tables filled (`prefill`).
    pub fn new(tree: &Tree) -> Self {
        prefill();
        let link_of = |seg: usize| {
            let name = &BODY.segments[seg].name;
            tree.links.iter().position(|l| l.name == *name)
        };
        let leg_of = |leg: usize| {
            let mut out: Leg = [None; 5];
            for &seg in &BODY.legs[leg] {
                let (Some(hinge), Some(link)) = (hill_hinge(seg), link_of(seg)) else {
                    continue;
                };
                out[hinge.joint.index()] = Some((link, hinge.slope));
            }
            out
        };
        let hinges: Vec<_> = tree
            .links
            .iter()
            .map(|link| {
                let seg = BODY.segments.iter().position(|s| s.name == link.name)?;
                let segment = &BODY.segments[seg];
                let group = segment.hinge?.group;
                let k = GROUPS.iter().position(|(g, ..)| *g == group)?;
                Some((k, leg_of(segment.leg?)))
            })
            .collect();
        let axial_roll_yaw = (0..tree.links.len())
            .map(|i| tree.muscle_group(i) == Some(Group::AxialRollYaw))
            .collect();
        let share = (0..tree.links.len())
            .map(|i| match (link_cap(tree, i), tree.muscle_group(i)) {
                (Some(cap), Some(g)) if tree.links[i].carry_cap => {
                    let s = muscle::strength(g);
                    let group = [s.minus.tau_max, s.plus.tau_max].map(f64::from);
                    [cap[0] / group[0], cap[1] / group[1]]
                }
                _ => [1.0; 2],
            })
            .collect();
        Self {
            hinges,
            axial_roll_yaw,
            share,
        }
    }
}

impl HillHinge {
    /// The net torque (+ opening) of `units` at this hinge's joint pulling `way` (+1 opening, −1 closing),
    /// with the units that pull that way at `activation` and the rest at `A_MIN`, at Hill angle `q` here,
    /// the leg's joints turning at Hill rates `rates`.
    fn pull(&self, units: &[usize], way: f64, q: f64, rates: &[f64; 5], activation: f64) -> f64 {
        self.pull_by(units, way, q, rates, activation, Muscle::equilibrium)
    }

    /// `pull`, each unit's state from `solve` (`Muscle::equilibrium` or a reference to test it by).
    fn pull_by(
        &self,
        units: &[usize],
        way: f64,
        q: f64,
        rates: &[f64; 5],
        activation: f64,
        solve: impl Fn(&Muscle, &Passive, f64, f64, f64) -> Eval,
    ) -> f64 {
        let model = hill::model();
        let mut angles = self.rest;
        angles[self.joint.index()] = q;
        let mut tau = 0.0;
        for m in units.iter().map(|&m| &model.muscles[m]) {
            let arm = m.arm(self.joint, &angles);
            if arm == 0.0 {
                continue;
            }
            let a = if arm * way > 0.0 {
                activation.max(A_MIN)
            } else {
                A_MIN
            };
            let force = solve(
                m,
                &model.passive,
                m.length(&angles),
                m.speed(&angles, rates),
                a,
            )
            .force;
            tau += arm * force;
        }
        tau
    }

    /// The caps closing and opening at Hill angle `q`, the leg turning at Hill rates `rates`, at
    /// `activation`.
    fn caps(&self, q: f64, rates: &[f64; 5], activation: f64) -> [f64; 2] {
        let units = self.parts.concat();
        [-1.0, 1.0].map(|way| (way * self.pull(&units, way, q, rates, activation)).max(0.0))
    }

    /// The hinge's caps down then up at `theta` from rest and rate `theta_dot`, the leg's other joints at
    /// Hill rates `others` (this joint's entry unread), at `activation`: from `tables` at full activation
    /// when given, else computed outright.
    fn hinge_caps(
        &self,
        theta: f64,
        theta_dot: f64,
        others: [f64; 5],
        activation: f64,
        tables: Option<&[Table]>,
    ) -> [f64; 2] {
        let j = self.joint.index();
        let q = self.rest[j] + self.slope * theta;
        let mut rates = others;
        rates[j] = self.slope * theta_dot;
        let [closing, opening] = match tables {
            Some(tables) if activation == 1.0 => self.table_caps(tables, q, &rates),
            _ => self.caps(q, &rates, activation),
        };
        // The hinge pulled + turns the joint by `slope`: opening where it is positive.
        let scale = self.slope.abs();
        if self.slope > 0.0 {
            [closing * scale, opening * scale]
        } else {
            [opening * scale, closing * scale]
        }
    }

    /// The rate at this joint alone that shortens `part`'s units as the leg's `rates` do: for a unit
    /// crossing another joint, its arm there over its arm here, at `q`, times that joint's rate, added.
    fn part_rate(&self, part: &[usize], q: f64, rates: &[f64; 5]) -> f64 {
        let j = self.joint.index();
        let [m] = part else {
            return rates[j];
        };
        let m = &hill::model().muscles[*m];
        let mut angles = self.rest;
        angles[j] = q;
        let here = m.arm(self.joint, &angles);
        if here == 0.0 {
            return rates[j];
        }
        -m.speed(&angles, rates) / here
    }

    /// `caps` at full activation, from `tables` (one per part, each read at the part's own rate).
    fn table_caps(&self, tables: &[Table], q: f64, rates: &[f64; 5]) -> [f64; 2] {
        let mut tau = [0.0; 2];
        for (part, table) in self.parts.iter().zip(tables) {
            let t = self.table_read(part, table, q, self.part_rate(part, q, rates));
            tau = [tau[0] + t[0], tau[1] + t[1]];
        }
        [(-tau[0]).max(0.0), tau[1].max(0.0)]
    }

    /// `hinge_caps` from `tables` at full activation, at `theta` with the leg's other joints at Hill rates
    /// `others`, as a function of the hinge's rate: each two-joint unit's moment arms at this angle are
    /// read once, and its rate here (`part_rate`) summed from them in the same order, so the values are
    /// `hinge_caps`'s to the bit.
    fn table_by_rate(
        &'static self,
        theta: f64,
        others: [f64; 5],
        tables: &'static [Table],
    ) -> TableCurve {
        let j = self.joint.index();
        let q = self.rest[j] + self.slope * theta;
        let mut angles = self.rest;
        angles[j] = q;
        assert!(
            self.parts.len() <= MAX_PARTS,
            "a Hill hinge of more than {MAX_PARTS} parts"
        );
        // By part: for a lone two-joint unit with an arm here, its arms (joint, value) in its own order.
        let mut arms = [None; MAX_PARTS];
        for (slot, part) in arms.iter_mut().zip(&self.parts) {
            let [m] = part.as_slice() else {
                continue;
            };
            let m = &hill::model().muscles[*m];
            assert!(
                m.arms.len() <= MAX_ARMS,
                "a Hill unit of more than {MAX_ARMS} arms"
            );
            let mut unit = UnitArms {
                n: m.arms.len(),
                here: 0.0,
                arms: [(0, 0.0); MAX_ARMS],
            };
            for (out, a) in unit.arms.iter_mut().zip(&m.arms) {
                *out = (a.joint.index(), a.shape.arm(angles[a.joint.index()]));
            }
            unit.here = unit.arms[..unit.n]
                .iter()
                .filter(|(k, _)| *k == j)
                .map(|(_, a)| *a)
                .sum();
            if unit.here != 0.0 {
                *slot = Some(unit);
            }
        }
        TableCurve {
            hinge: self,
            tables,
            j,
            at: self.table_angle(q),
            others,
            arms,
        }
    }

    /// `table`'s node `i` (angle node by rate node) for `part`, computed the first time it is read.
    fn table_node(&self, part: &[usize], table: &Table, i: usize) -> [f64; 2] {
        *table.0[i].get_or_init(|| {
            let rates = 2 * TABLE_RATE_NODES + 1;
            let q = (i / rates) as f64 * TABLE_ANGLE_STEP;
            let s = ((i % rates) as f64 - TABLE_RATE_NODES as f64) * TABLE_RATE_STEP;
            let mut still = [0.0; 5];
            still[self.joint.index()] = TABLE_RATE_SCALE * s.sinh();
            [-1.0, 1.0].map(|way| self.pull(part, way, q, &still, 1.0))
        })
    }

    /// `part`'s net torque pulling closing then opening at Hill angle `q` and rate `qdot` here (the leg's
    /// other joints still), from `table`.
    fn table_read(&self, part: &[usize], table: &Table, q: f64, qdot: f64) -> [f64; 2] {
        self.table_read_at(part, table, self.table_angle(q), qdot)
    }

    /// Where Hill angle `q` falls in the tables: its lower angle node and the fraction past it.
    fn table_angle(&self, q: f64) -> (usize, f64) {
        let max_a = (TABLE_ANGLES - 1) as f64;
        let a = (q / TABLE_ANGLE_STEP).clamp(0.0, max_a);
        let a0 = (a.floor() as usize).min(TABLE_ANGLES - 2);
        (a0, a - a0 as f64)
    }

    /// `table_read` at the angle `table_angle` gave.
    fn table_read_at(
        &self,
        part: &[usize],
        table: &Table,
        (a0, fa): (usize, f64),
        qdot: f64,
    ) -> [f64; 2] {
        let rates = 2 * TABLE_RATE_NODES + 1;
        let max_r = (rates - 1) as f64;
        let r = ((qdot / TABLE_RATE_SCALE).asinh() / TABLE_RATE_STEP + TABLE_RATE_NODES as f64)
            .clamp(0.0, max_r);
        let r0 = (r.floor() as usize).min(rates - 2);
        let fr = r - r0 as f64;
        let node = |ai: usize, ri: usize| self.table_node(part, table, ai * rates + ri);
        let (c00, c01, c10, c11) = (
            node(a0, r0),
            node(a0, r0 + 1),
            node(a0 + 1, r0),
            node(a0 + 1, r0 + 1),
        );
        [0, 1].map(|k| {
            (c00[k] * (1.0 - fr) + c01[k] * fr) * (1.0 - fa)
                + (c10[k] * (1.0 - fr) + c11[k] * fr) * fa
        })
    }
}

/// The most parts a Hill hinge's caps are read in, and arms a unit has: `TableCurve` holds them inline.
const MAX_PARTS: usize = 8;
const MAX_ARMS: usize = 5;

/// A lone two-joint unit's moment arms at a curve's angle, (joint, value) in its own order, and their sum
/// at the curve's joint.
#[derive(Debug, Clone, Copy)]
struct UnitArms {
    n: usize,
    here: f64,
    arms: [(usize, f64); MAX_ARMS],
}

/// A Hill hinge's caps at one angle with the leg's other joints at fixed rates, by its own rate
/// (`HillHinge::table_by_rate`).
pub struct TableCurve {
    hinge: &'static HillHinge,
    tables: &'static [Table],
    j: usize,
    at: (usize, f64),
    others: [f64; 5],
    arms: [Option<UnitArms>; MAX_PARTS],
}

impl TableCurve {
    fn at(&self, theta_dot: f64) -> [f64; 2] {
        let (hinge, j) = (self.hinge, self.j);
        let mut rates = self.others;
        rates[j] = hinge.slope * theta_dot;
        let mut tau = [0.0; 2];
        for ((part, table), arms) in hinge.parts.iter().zip(self.tables).zip(&self.arms) {
            let rate = match arms {
                Some(unit) => {
                    let speed = -unit.arms[..unit.n]
                        .iter()
                        .map(|(k, a)| a * rates[*k])
                        .sum::<f64>();
                    -speed / unit.here
                }
                None => rates[j],
            };
            let t = hinge.table_read_at(part, table, self.at, rate);
            tau = [tau[0] + t[0], tau[1] + t[1]];
        }
        let [closing, opening] = [(-tau[0]).max(0.0), tau[1].max(0.0)];
        let scale = hinge.slope.abs();
        if hinge.slope > 0.0 {
            [closing * scale, opening * scale]
        } else {
            [opening * scale, closing * scale]
        }
    }
}

/// The Hill rates of `leg`'s joints at the plant's `rates` (by link; still where absent).
fn leg_rates(leg: &Leg, rates: &[f64]) -> [f64; 5] {
    leg.map(|hinge| {
        hinge.map_or(0.0, |(link, slope)| {
            slope * rates.get(link).copied().unwrap_or(0.0)
        })
    })
}

impl CapModel for HillCaps {
    fn caps(
        &self,
        link: usize,
        group: Group,
        theta: f64,
        theta_dot: f64,
        activation: f64,
    ) -> [f64; 2] {
        self.caps_moving(link, group, theta, theta_dot, activation, &[])
    }

    fn caps_moving(
        &self,
        link: usize,
        group: Group,
        theta: f64,
        theta_dot: f64,
        activation: f64,
        rates: &[f64],
    ) -> [f64; 2] {
        let Some((k, leg)) = self.hinges.get(link).and_then(Option::as_ref) else {
            let group = if group == Group::Lumbar
                && self.axial_roll_yaw.get(link).copied().unwrap_or(false)
            {
                Group::AxialRollYaw
            } else {
                group
            };
            let caps = MuscleCaps.caps(link, group, theta, theta_dot, activation);
            return match self.share.get(link) {
                Some(&[down, up]) => [caps[0] * down, caps[1] * up],
                None => caps,
            };
        };
        let (_, hinge, tables) = &GROUPS[*k];
        let others = leg_rates(leg, rates);
        hinge.hinge_caps(theta, theta_dot, others, activation, Some(tables))
    }

    fn by_rate<'a>(
        &'a self,
        link: usize,
        group: Group,
        theta: f64,
        activation: f64,
        rates: &'a [f64],
    ) -> RateCurve<'a> {
        match self.hinges.get(link).and_then(Option::as_ref) {
            Some((k, leg)) if activation == 1.0 => {
                let (_, hinge, tables) = &GROUPS[*k];
                RateCurve::Table(hinge.table_by_rate(theta, leg_rates(leg, rates), tables))
            }
            _ => RateCurve::Moving {
                model: self,
                link,
                group,
                theta,
                activation,
                rates,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// physcat-landing's case: the old `muscle::cap` had a force–length peaked at the rest angle, so the
    /// elbow extensors fell to a few tenths of a N·m with the elbow closed to 47° (included); the Hill
    /// units have them strongest flexed, and `muscle::cap` is now theirs. Every limb hinge has Hill caps
    /// both ways, matching its own leg's (left and right alike) and `muscle::cap`; the others take
    /// `muscle::lumped_cap`.
    #[test]
    fn hill_elbow_extensors_hold_flexed() {
        let tree = Tree::cat();
        let hill = HillCaps::new(&tree);
        let elbow = tree
            .links
            .iter()
            .position(|l| l.name == "forearm_l")
            .expect("an elbow");
        let inc = BODY.included(BODY.index("forearm_l")).expect("an elbow");
        let flexed = f64::from((47.0 - inc.rest_deg) / inc.deg_per_rad);
        // + flexes the elbow, so the extensors pull it down.
        let [hill_ext, _] = hill.caps(elbow, Group::Elbow, flexed, 0.0, 1.0);
        assert!(hill_ext > 2.0, "Hill {hill_ext} N·m");
        for (i, link) in tree.links.iter().enumerate() {
            let Some(seg) = BODY.segments.iter().position(|s| s.name == link.name) else {
                continue;
            };
            let Some(h) = BODY.segments[seg].hinge else {
                continue;
            };
            for theta in [-0.3, 0.0, 0.2] {
                let [down, up] = hill.caps(i, h.group, theta, 0.0, 1.0);
                assert!(down > 0.0 && up > 0.0, "{}: {down} {up}", link.name);
                let one =
                    [-1.0, 1.0].map(|way| f64::from(muscle::cap(h.group, way, theta as f32, 0.0)));
                for k in 0..2 {
                    assert!(
                        (one[k] - [down, up][k]).abs() < 1e-4,
                        "{}: muscle::cap {one:?}, Hill {:?}",
                        link.name,
                        [down, up]
                    );
                }
                if let Some(own) = hill_hinge(seg) {
                    let exact = own.hinge_caps(theta, 0.0, [0.0; 5], 1.0, None);
                    let read = hill.caps(i, h.group, theta, 0.0, 0.999_999_9);
                    for k in 0..2 {
                        assert!(
                            (exact[k] - read[k]).abs() < 1e-4 * exact[k].max(1.0),
                            "{}: its own leg {exact:?}, its group's {read:?}",
                            link.name
                        );
                    }
                } else {
                    assert_eq!(
                        [down, up],
                        MuscleCaps.caps(i, h.group, theta, 0.0, 1.0),
                        "{}",
                        link.name
                    );
                }
            }
        }
        // Each fore leg's shoulder and elbow, each hind leg's hip, knee and ankle.
        assert_eq!(hill.hinges.iter().flatten().count(), 10);
    }

    /// The table reads within 0.05 N·m (or 3%) of the Hill units computed outright, across each limb
    /// hinge's range and rates to ± 30 rad/s, the leg's other hinges turning to ± 15 rad/s.
    #[test]
    fn the_table_matches_the_units() {
        let tree = Tree::cat();
        let hill = HillCaps::new(&tree);
        let mut worst = (0.0f64, String::new());
        for (i, link) in tree.links.iter().enumerate() {
            let Some((k, leg)) = &hill.hinges[i] else {
                continue;
            };
            let (_, hinge, tables) = &GROUPS[*k];
            let j = hinge.joint.index();
            for k in 0..40 {
                let theta = link.lo + (link.hi - link.lo) * (k as f64 + 0.37) / 40.0;
                let rate = 30.0 * ((k * 7) % 13) as f64 / 6.0 - 30.0;
                let plant: Vec<f64> = (0..tree.links.len())
                    .map(|l| 15.0 * (((k + 3 * l) * 5) % 11) as f64 / 5.0 - 15.0)
                    .collect();
                let q = hinge.rest[j] + hinge.slope * theta;
                let mut rates = leg_rates(leg, &plant);
                rates[j] = hinge.slope * rate;
                let (read, exact) = (
                    hinge.table_caps(tables, q, &rates),
                    hinge.caps(q, &rates, 1.0),
                );
                for w in 0..2 {
                    let err = (read[w] - exact[w]).abs() - 0.03 * exact[w];
                    if err > worst.0 {
                        worst = (
                            err,
                            format!(
                                "{} θ {theta:.2} θ̇ {rate:.1}: {read:?} vs {exact:?}",
                                link.name
                            ),
                        );
                    }
                }
            }
        }
        assert!(worst.0 < 0.05, "{}", worst.1);
    }

    /// Every group's table nodes, sampled, are what the bisected equilibrium the fast one replaced gives:
    /// within 1e-9 relative, or, where a unit sits on its balance's jump (`hill`'s equivalence test),
    /// within that jump's `TAIL_JUMP` F0 times its arm.
    #[test]
    fn the_table_matches_the_bisected_reference() {
        let model = hill::model();
        let rates = 2 * TABLE_RATE_NODES + 1;
        let (mut nodes, mut tail, mut worst) = (0, 0, 0.0_f64);
        for (group, hinge, tables) in GROUPS.iter() {
            for (part, table) in hinge.parts.iter().zip(tables) {
                for ai in (0..TABLE_ANGLES).step_by(9) {
                    for ri in (0..rates).step_by(6) {
                        let i = ai * rates + ri;
                        let node = hinge.table_node(part, table, i);
                        let q = ai as f64 * TABLE_ANGLE_STEP;
                        let s = (ri as f64 - TABLE_RATE_NODES as f64) * TABLE_RATE_STEP;
                        let mut still = [0.0; 5];
                        still[hinge.joint.index()] = TABLE_RATE_SCALE * s.sinh();
                        let mut angles = hinge.rest;
                        angles[hinge.joint.index()] = q;
                        // Σ |arm|·F0: the slack tail's allowance, and the floor 1e-9 relative is taken from.
                        let span: f64 = part
                            .iter()
                            .map(|&m| {
                                let mu = &model.muscles[m];
                                mu.arm(hinge.joint, &angles).abs() * mu.f0
                            })
                            .sum();
                        for (w, way) in [-1.0, 1.0].into_iter().enumerate() {
                            let exact = hinge.pull_by(
                                part,
                                way,
                                q,
                                &still,
                                1.0,
                                Muscle::equilibrium_bisected,
                            );
                            nodes += 1;
                            let err = (node[w] - exact).abs();
                            if err <= 1e-9 * exact.abs().max(1e-6 * span) {
                                continue;
                            }
                            assert!(
                                err <= TAIL_JUMP * span,
                                "{group:?} part {part:?} node ({ai}, {ri}): {} vs {exact}",
                                node[w]
                            );
                            tail += 1;
                            worst = worst.max(err / span);
                        }
                    }
                }
            }
        }
        println!("{tail} of {nodes} nodes on a balance jump, worst {worst:.2e} of Σ|arm|·F0");
        assert!(
            tail * 100 < nodes,
            "{tail} of {nodes} nodes on a balance jump"
        );
    }

    /// The gastrocnemius and plantaris cross the knee too, so with the knee extending as the ankle does
    /// (the jump's push) they shorten slower and the ankle's extension cap is higher: at the jump's ankle
    /// take-off (105°, extending at 5.7 rad/s), the knee extending at 5.7 rad/s raises it from 1.52 to
    /// 2.70 N·m. Units crossing the ankle alone (soleus, the long digital flexors, tibialis anterior) do not see the knee.
    #[test]
    fn a_two_joint_unit_shortens_at_both_rates() {
        let tree = Tree::cat();
        let hill = HillCaps::new(&tree);
        let link = |name: &str| tree.links.iter().position(|l| l.name == name).expect(name);
        let (ankle, knee) = (link("tarsus_l"), link("tibia_l"));
        let slope = |name: &str| {
            f64::from(BODY.included(BODY.index(name)).expect(name).deg_per_rad).to_radians()
        };
        let inc = BODY.included(BODY.index("tarsus_l")).expect("an ankle");
        let theta = f64::from((105.0 - inc.rest_deg) / inc.deg_per_rad);
        let way = usize::from(slope("tarsus_l") > 0.0);
        let mut plant = vec![0.0; tree.links.len()];
        let at = |plant: &[f64]| {
            hill.caps_moving(
                ankle,
                Group::Ankle,
                theta,
                5.7 / slope("tarsus_l"),
                1.0,
                plant,
            )[way]
        };
        let still = at(&plant);
        assert_eq!(
            still,
            hill.caps(ankle, Group::Ankle, theta, 5.7 / slope("tarsus_l"), 1.0)[way]
        );
        plant[knee] = 5.7 / slope("tibia_l");
        let moving = at(&plant);
        assert!(
            (still - 1.52).abs() < 0.02 && (moving - 2.70).abs() < 0.02,
            "{still} -> {moving} N·m"
        );
        let names = |parts: &[Vec<usize>]| -> Vec<Vec<String>> {
            parts
                .iter()
                .map(|p| {
                    p.iter()
                        .map(|&m| hill::model().muscles[m].id.clone())
                        .collect()
                })
                .collect()
        };
        let (k, _) = hill.hinges[ankle].as_ref().expect("Hill units");
        let hinge = &GROUPS[*k].1;
        assert_eq!(
            names(&hinge.parts),
            [
                vec!["SOL", "FHL", "FDL", "TA"],
                vec!["MG"],
                vec!["LG"],
                vec!["PLA"]
            ]
        );
    }

    /// `cargo test --lib cap_plots -- --ignored`: each Hill hinge's caps both ways against its included
    /// angle, at rest rate, Hill's against `muscle::cap`'s, as `caps.png` in `PHYSCAT_ABA_OUT` (default
    /// `shots/caps`).
    #[test]
    #[ignore = "writes a PNG"]
    fn cap_plots() {
        use crate::physcat::hill::plots::{COLORS, Series, chart, range, save_in};
        use plotters::prelude::*;
        use plotters::style::register_font;
        let _ = register_font(
            "sans-serif",
            FontStyle::Normal,
            include_bytes!("../../../assets/fonts/NotoSans-Regular.ttf"),
        );
        let tree = Tree::cat();
        let hill = HillCaps::new(&tree);
        let hinges = ["humerus_l", "forearm_l", "femur_l", "tibia_l", "tarsus_l"];
        let dir = std::env::var("PHYSCAT_ABA_OUT").unwrap_or_else(|_| "shots/caps".into());
        save_in(&dir, "caps", 1500, 900, |root| {
            let panels = root.split_evenly((2, 3));
            for (panel, name) in panels.iter().zip(hinges) {
                let i = tree
                    .links
                    .iter()
                    .position(|l| l.name == name)
                    .expect("a hinge");
                let seg = BODY.index(name);
                let group = BODY.segments[seg].hinge.expect("a hinge").group;
                let inc = BODY.included(seg).expect("a limb hinge");
                let (lo, hi) = (tree.links[i].lo, tree.links[i].hi);
                let included =
                    |theta: f64| f64::from(inc.rest_deg) + theta * f64::from(inc.deg_per_rad);
                let mut series: Vec<Series> = Vec::new();
                let curves = [
                    ("Hill, - way", 0, true),
                    ("Hill, + way", 1, true),
                    ("lumped, - way", 0, false),
                    ("lumped, + way", 1, false),
                ];
                for (k, (label, way, is_hill)) in curves.into_iter().enumerate() {
                    let points = range(120, lo, hi)
                        .map(|theta| {
                            let caps = if is_hill {
                                hill.caps(i, group, theta, 0.0, 1.0)
                            } else {
                                MuscleCaps.caps(i, group, theta, 0.0, 1.0)
                            };
                            (included(theta), caps[way])
                        })
                        .collect();
                    series.push((label.to_string(), COLORS[k], points));
                }
                let (a, b) = (included(lo), included(hi));
                chart(
                    panel,
                    &format!(
                        "{name} ({group:?}; + {})",
                        if inc.deg_per_rad > 0.0 {
                            "opens"
                        } else {
                            "closes"
                        }
                    ),
                    "included angle, °",
                    a.min(b)..a.max(b),
                    0.0..6.0,
                    series,
                );
            }
        });
    }

    /// Force–velocity: in both models, every capped hinge's cap in the way it is turning falls as it turns
    /// faster and is gone by its muscles' shortening limit (the group's unloaded speed for `muscle::cap`;
    /// for the Hill units the fastest joint rate any unit crossing the hinge can still shorten at,
    /// `hill_limit`), while the cap against the turn (lengthening) stays.
    #[test]
    fn caps_fall_to_nothing_at_the_shortening_limit() {
        let tree = Tree::cat();
        let models: [(&str, Arc<dyn CapModel>); 2] = [
            ("muscle", Caps::Muscle.model(&tree)),
            ("hill", Caps::Hill.model(&tree)),
        ];
        let hill = HillCaps::new(&tree);
        let mut checked = 0;
        for (name, model) in &models {
            for (i, link) in tree.links.iter().enumerate() {
                let Some(seg) = BODY.segments.iter().position(|s| s.name == link.name) else {
                    continue;
                };
                let Some(hinge) = BODY.segments[seg].hinge else {
                    continue;
                };
                let s = muscle::strength(hinge.group);
                for (way, muscles) in [(1usize, &s.plus), (0, &s.minus)] {
                    let sign = if way == 1 { 1.0 } else { -1.0 };
                    let limit = match &hill.hinges[i] {
                        Some((k, _)) if *name == "hill" => hill_limit(&GROUPS[*k].1),
                        _ => f64::from(muscles.omega_max()),
                    };
                    let at = |w: f64| model.caps(i, hinge.group, 0.0, sign * w, 1.0);
                    let still = at(0.0)[way];
                    let mut last = still;
                    for k in 1..=20 {
                        let now = at(limit * k as f64 / 20.0)[way];
                        assert!(
                            now <= last + 1e-6,
                            "{name} {}: cap rose with speed",
                            link.name
                        );
                        last = now;
                    }
                    assert!(
                        last <= 0.01 * still.max(0.1),
                        "{name} {} way {way}: {last} of {still} left at {limit} rad/s",
                        link.name
                    );
                    let braking = at(limit)[1 - way];
                    assert!(braking > 0.0, "{name} {}: no braking at speed", link.name);
                    checked += 1;
                }
            }
        }
        assert!(checked >= 40, "{checked}");
    }

    /// Each hinge's own caps (`link_cap`): on `anatomy31` and the 18-body cat its group's τmax; on
    /// `anatomy31_tissue` an axial joint's at most `CARRY_CAP_FACTOR` × its carried weight's moment held
    /// horizontal, so the tail's fall along it to the tip's few hundredths of a N·m, and the Hill caps scale
    /// its lumped caps by that share at every rate.
    #[test]
    fn axial_caps_follow_what_they_carry() {
        let group = |g: Group| {
            let s = muscle::strength(g);
            [s.minus.tau_max, s.plus.tau_max].map(f64::from)
        };
        for tree in [Tree::cat(), Tree::anatomy31()] {
            for i in 0..tree.links.len() {
                assert_eq!(link_cap(&tree, i), tree.muscle_group(i).map(group));
            }
        }
        let tree = Tree::anatomy31_tissue();
        let hill = HillCaps::new(&tree);
        let bare = HillCaps::new(&Tree::anatomy31());
        let mut tail = Vec::new();
        for (i, l) in tree.links.iter().enumerate() {
            let Some(g) = tree.muscle_group(i) else {
                continue;
            };
            let cap = link_cap(&tree, i).unwrap();
            let full = group(g);
            assert!(cap[0] <= full[0] && cap[1] <= full[1], "{}", l.name);
            assert_eq!(l.carry_cap, l.passive != super::super::model::Passive::NONE);
            if !l.carry_cap {
                assert_eq!(cap, full, "{}", l.name);
            }
            for w in [-3.0, 0.0, 2.0] {
                let [d, u] = hill.caps(i, g, 0.1, w, 1.0);
                let [bd, bu] = bare.caps(i, g, 0.1, w, 1.0);
                assert!((d - bd * cap[0] / full[0]).abs() < 1e-12, "{}", l.name);
                assert!((u - bu * cap[1] / full[1]).abs() < 1e-12, "{}", l.name);
            }
            if l.name.starts_with("tail_") && l.name.ends_with(".pitch") {
                tail.push(cap[1]);
            }
            if l.carry_cap {
                println!("{:>16}: {:.3} / {:.3} N·m", l.name, cap[0], cap[1]);
            }
        }
        assert_eq!(tail.len(), 6);
        assert!(tail.windows(2).all(|w| w[1] < w[0]), "{tail:?}");
        assert!(tail[0] < 1.0 && tail[5] < 0.05, "{tail:?}");
    }

    /// The joint rate past which no Hill unit crossing `hinge` can shorten, with the leg at rest: each
    /// unit's unloaded speed Vmax·L0 over its moment arm there (a rigid tendon in line with its fibres; the
    /// smallest arm sets it), a quarter over for the pennation and tendon that slow the fibre against the
    /// joint [E].
    fn hill_limit(hinge: &HillHinge) -> f64 {
        let model = hill::model();
        let fastest = model
            .muscles
            .iter()
            .take(MUSCLES)
            .filter_map(|m| {
                let arm = m.arm(hinge.joint, &hinge.rest).abs();
                (arm > 0.0).then(|| m.vmax * m.l0 / arm)
            })
            .fold(0.0, f64::max);
        1.25 * fastest / hinge.slope.abs()
    }

    #[test]
    fn hill_caps_axial_roll_yaw_symmetric() {
        let tree = Tree::anatomy31();
        let hill = HillCaps::new(&tree);
        let mut checked = 0usize;
        for (i, link) in tree.links.iter().enumerate().skip(1) {
            if link.name.starts_with("tail") || tree.muscle_group(i) != Some(Group::AxialRollYaw) {
                continue;
            }
            for w in [-6.0, 0.0, 6.0] {
                let a = hill.caps(i, Group::AxialRollYaw, 0.0, w, 1.0);
                let b = hill.caps(i, Group::AxialRollYaw, 0.0, -w, 1.0);
                assert!(
                    (a[0] - b[1]).abs() < 1e-6 && (a[1] - b[0]).abs() < 1e-6,
                    "{} asymmetric at w={w}: {a:?} vs {b:?}",
                    link.name
                );
                let mapped = hill.caps(i, Group::Lumbar, 0.0, w, 1.0);
                assert!(
                    (mapped[0] - a[0]).abs() < 1e-6 && (mapped[1] - a[1]).abs() < 1e-6,
                    "{} Group::Lumbar not mapped to AxialRollYaw: {mapped:?} vs {a:?}",
                    link.name
                );
            }
            checked += 1;
        }
        assert!(
            checked >= 10,
            "expected >=10 axial roll/yaw links, got {checked}"
        );
    }
}
