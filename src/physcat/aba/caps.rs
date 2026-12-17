//! What a muscle-driven hinge's muscles can pull, each way: the solver's cap model, chosen once per plant
//! (`Settings::caps`). The drive is boxed by it and the cap decided at the substep's end rate
//! (`solver::Aba::substep`).
//!
//! - `MuscleCaps`, the default: `muscle::cap`, each group's lumped strength with a Gaussian force–length
//!   peaked at the rest angle.
//! - `HillCaps`: the Hill muscle–tendon units (`physcat::hill`) for the hip, knee, ankle, shoulder and
//!   elbow hinges. The muscles pulling the way asked are at the agonists' activation, the others at
//!   `hill::mtu::A_MIN`, each at its quasi-static equilibrium at the hinge's angle and rate; the cap is
//!   their net torque that way (none if it pulls the other way). A unit crossing two joints shortens at
//!   both joints' rates (`CapModel::caps_moving`, given the plant's), its other joint at its rest angle.
//!   The scapula, ab/adduction and axial hinges have no Hill units and fall back to `muscle::cap`.

use std::fmt::Debug;
use std::sync::OnceLock;

use super::model::Tree;
use crate::physcat::body::BODY;
use crate::physcat::hill::geometry::Joint;
use crate::physcat::hill::mtu::A_MIN;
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
}

/// Which cap model a plant uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Caps {
    /// `MuscleCaps`.
    #[default]
    Muscle,
    /// `HillCaps`.
    Hill,
}

/// The environment variable that picks the cap model for the physcat plant (`muscle` or `hill`; `muscle`
/// when absent).
pub const CAPS_ENV: &str = "PHYSCAT_CAPS";

impl Caps {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "muscle" => Ok(Caps::Muscle),
            "hill" => Ok(Caps::Hill),
            other => Err(format!("`{CAPS_ENV}` takes muscle or hill, not `{other}`")),
        }
    }

    /// This process's cap model (`CAPS_ENV`), read once.
    pub fn current() -> Self {
        static CURRENT: std::sync::OnceLock<Caps> = std::sync::OnceLock::new();
        *CURRENT.get_or_init(|| match std::env::var(CAPS_ENV) {
            Ok(name) => Self::parse(&name).unwrap_or_else(|e| panic!("{e}")),
            Err(_) => Caps::Muscle,
        })
    }

    /// The model for `tree`'s hinges.
    pub fn model(self, tree: &Tree) -> std::sync::Arc<dyn CapModel> {
        match self {
            Caps::Muscle => std::sync::Arc::new(MuscleCaps),
            Caps::Hill => std::sync::Arc::new(HillCaps::new(tree)),
        }
    }
}

/// `muscle::cap`, scaled by the activation.
#[derive(Debug, Clone, Copy)]
pub struct MuscleCaps;

impl CapModel for MuscleCaps {
    fn caps(
        &self,
        _link: usize,
        group: Group,
        theta: f64,
        theta_dot: f64,
        activation: f64,
    ) -> [f64; 2] {
        [-1.0, 1.0].map(|pull| {
            activation * f64::from(muscle::cap(group, pull, theta as f32, theta_dot as f32))
        })
    }
}

/// A hinge as the Hill units see it.
#[derive(Debug, Clone)]
struct HillHinge {
    joint: Joint,
    /// Hill's joint angles (rad, included) with this hinge's limb at rest: the angles of the joints it
    /// does not move, for the units that cross two [E: the other joint held at rest].
    rest: [f64; 5],
    /// Included angle per radian of hinge turn: ±1, negative when + closes the joint.
    slope: f64,
    /// By Hill joint, the leg's link turning it and that hinge's `slope`.
    leg: [Option<(usize, f64)>; 5],
    /// The units crossing this joint, in parts each read from its own table: first those crossing no
    /// other joint of the leg, then each crossing another, alone (its rate there is its own).
    parts: Vec<Vec<usize>>,
}

/// The table a hinge's full-activation caps are read from, in Hill's angle (`TABLE_ANGLE_STEP` from 0 to
/// π) and rate (steps of `TABLE_RATE_STEP` in asinh(q̇ / `TABLE_RATE_SCALE`), to ± `TABLE_RATE_NODES`
/// steps): each node computed the first time it is read, and bilinear between nodes [E: a Hill cap call
/// costs about 0.1 ms, the solver asks for each capped hinge's twice a substep].
const TABLE_ANGLE_STEP: f64 = 2.0 * std::f64::consts::PI / 180.0;
const TABLE_ANGLES: usize = 91;
const TABLE_RATE_SCALE: f64 = 2.0;
const TABLE_RATE_STEP: f64 = 0.125;
const TABLE_RATE_NODES: usize = 36;

/// A part's table: by (angle node, rate node), its units' net torque at full activation pulling
/// closing, then opening (signed, + opening).
#[derive(Debug)]
struct Table(Vec<OnceLock<[f64; 2]>>);

/// The Hill units' caps where a hinge has them, `muscle::cap` elsewhere.
#[derive(Debug)]
pub struct HillCaps {
    /// By link: the hinge's Hill joint, if it has one, and a table per part.
    hinges: Vec<Option<(HillHinge, Vec<Table>)>>,
}

impl HillCaps {
    /// The caps for `tree`'s links, matched to `BODY`'s segments by name.
    pub fn new(tree: &Tree) -> Self {
        let joint_of = |group: Group| match group {
            Group::Hip => Some(Joint::Hip),
            Group::Knee => Some(Joint::Knee),
            Group::Ankle => Some(Joint::Ankle),
            Group::Shoulder => Some(Joint::Shoulder),
            Group::Elbow => Some(Joint::Elbow),
            _ => None,
        };
        // Each leg's rest angles, in Hill's convention.
        let rest_of = |leg: usize| {
            let mut q = [std::f64::consts::FRAC_PI_2; 5];
            for &seg in &BODY.legs[leg] {
                let (Some(hinge), Some(inc)) = (BODY.segments[seg].hinge, BODY.included(seg))
                else {
                    continue;
                };
                let joint = joint_of(hinge.group).expect("a limb joint");
                let offset = if joint == Joint::Elbow {
                    HILL_ELBOW_OFFSET_DEG
                } else {
                    0.0
                };
                q[joint.index()] = (f64::from(inc.rest_deg) + offset).to_radians();
            }
            q
        };
        // Each leg's hinges by Hill joint: the tree's link and its slope.
        let leg_of = |leg: usize| {
            let mut out = [None; 5];
            for &seg in &BODY.legs[leg] {
                let segment = &BODY.segments[seg];
                let (Some(hinge), Some(inc)) = (segment.hinge, BODY.included(seg)) else {
                    continue;
                };
                let (Some(joint), Some(link)) = (
                    joint_of(hinge.group),
                    tree.links.iter().position(|l| l.name == segment.name),
                ) else {
                    continue;
                };
                out[joint.index()] = Some((link, f64::from(inc.deg_per_rad).to_radians()));
            }
            out
        };
        let model = hill::model();
        let hinges = tree
            .links
            .iter()
            .map(|link| {
                let seg = BODY.segments.iter().position(|s| s.name == link.name)?;
                let segment = &BODY.segments[seg];
                let joint = joint_of(segment.hinge?.group)?;
                let inc = BODY.included(seg)?;
                let rest = rest_of(segment.leg?);
                let leg = leg_of(segment.leg?);
                let crosses = |m: usize, j: Joint| model.muscles[m].arm(j, &rest) != 0.0;
                let (mut one, mut two) = (Vec::new(), Vec::new());
                for m in (0..MUSCLES).filter(|&m| crosses(m, joint)) {
                    let other = Joint::ALL
                        .iter()
                        .any(|&k| k != joint && leg[k.index()].is_some() && crosses(m, k));
                    if other {
                        two.push(vec![m])
                    } else {
                        one.push(m)
                    }
                }
                let parts: Vec<Vec<usize>> = std::iter::once(one).chain(two).collect();
                let rates = 2 * TABLE_RATE_NODES + 1;
                let tables = parts
                    .iter()
                    .map(|_| Table((0..TABLE_ANGLES * rates).map(|_| OnceLock::new()).collect()))
                    .collect();
                Some((
                    HillHinge {
                        joint,
                        rest,
                        slope: f64::from(inc.deg_per_rad).to_radians(),
                        leg,
                        parts,
                    },
                    tables,
                ))
            })
            .collect();
        Self { hinges }
    }

    /// The net torque (+ opening) of `units` at `hinge`'s joint pulling `way` (+1 opening, −1 closing),
    /// with the units that pull that way at `activation` and the rest at `A_MIN`, at Hill angle `q` there,
    /// the leg's joints turning at Hill rates `rates`.
    fn pull(
        hinge: &HillHinge,
        units: &[usize],
        way: f64,
        q: f64,
        rates: &[f64; 5],
        activation: f64,
    ) -> f64 {
        let model = hill::model();
        let j = hinge.joint.index();
        let mut angles = hinge.rest;
        angles[j] = q;
        let mut tau = 0.0;
        for m in units.iter().map(|&m| &model.muscles[m]) {
            let arm = m.arm(hinge.joint, &angles);
            if arm == 0.0 {
                continue;
            }
            let a = if arm * way > 0.0 {
                activation.max(A_MIN)
            } else {
                A_MIN
            };
            let force = m
                .equilibrium(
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
}

impl HillHinge {
    /// The leg's Hill joint rates: this joint's `qdot`, the others' from the plant's `rates` (by link; still
    /// where absent).
    fn rates(&self, qdot: f64, plant: &[f64]) -> [f64; 5] {
        let mut out = [0.0; 5];
        for (k, hinge) in self.leg.iter().enumerate() {
            if let Some((link, slope)) = hinge {
                out[k] = slope * plant.get(*link).copied().unwrap_or(0.0);
            }
        }
        out[self.joint.index()] = qdot;
        out
    }

    /// The caps closing and opening at Hill angle `q`, the leg turning at Hill rates `rates`, at
    /// `activation`.
    fn caps(&self, q: f64, rates: &[f64; 5], activation: f64) -> [f64; 2] {
        let units: Vec<usize> = self.parts.concat();
        [-1.0, 1.0]
            .map(|way| (way * HillCaps::pull(self, &units, way, q, rates, activation)).max(0.0))
    }

    /// The rate at this joint alone that shortens `part`'s units as the leg's `rates` do (a unit crossing
    /// another joint: its arm there over its arm here, at `q`, times that joint's rate, added).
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

    /// `caps` at full activation, from `tables`.
    fn table_caps(&self, tables: &[Table], q: f64, rates: &[f64; 5]) -> [f64; 2] {
        let mut tau = [0.0; 2];
        for (part, table) in self.parts.iter().zip(tables) {
            let qdot = self.part_rate(part, q, rates);
            let t = self.table_read(part, table, q, qdot);
            tau = [tau[0] + t[0], tau[1] + t[1]];
        }
        [(-tau[0]).max(0.0), tau[1].max(0.0)]
    }

    /// `part`'s net torque pulling closing then opening at Hill angle `q`, rate `qdot` here (the leg's
    /// other joints still), from `table`.
    fn table_read(&self, part: &[usize], table: &Table, q: f64, qdot: f64) -> [f64; 2] {
        let rates = 2 * TABLE_RATE_NODES + 1;
        let max_a = (TABLE_ANGLES - 1) as f64;
        let max_r = (rates - 1) as f64;
        let a = (q / TABLE_ANGLE_STEP).clamp(0.0, max_a);
        let r = ((qdot / TABLE_RATE_SCALE).asinh() / TABLE_RATE_STEP + TABLE_RATE_NODES as f64)
            .clamp(0.0, max_r);
        let (a0, r0) = (
            (a.floor() as usize).min(TABLE_ANGLES - 2),
            (r.floor() as usize).min(rates - 2),
        );
        let (fa, fr) = (a - a0 as f64, r - r0 as f64);
        let node = |ai: usize, ri: usize| {
            *table.0[ai * rates + ri].get_or_init(|| {
                let q = ai as f64 * TABLE_ANGLE_STEP;
                let s = (ri as f64 - TABLE_RATE_NODES as f64) * TABLE_RATE_STEP;
                let mut still = [0.0; 5];
                still[self.joint.index()] = TABLE_RATE_SCALE * s.sinh();
                [-1.0, 1.0].map(|way| HillCaps::pull(self, part, way, q, &still, 1.0))
            })
        };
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
        plant: &[f64],
    ) -> [f64; 2] {
        let Some((hinge, tables)) = self.hinges.get(link).and_then(Option::as_ref) else {
            return MuscleCaps.caps(link, group, theta, theta_dot, activation);
        };
        let j = hinge.joint.index();
        let q = hinge.rest[j] + hinge.slope * theta;
        let rates = hinge.rates(hinge.slope * theta_dot, plant);
        let [closing, opening] = if activation == 1.0 {
            hinge.table_caps(tables, q, &rates)
        } else {
            hinge.caps(q, &rates, activation)
        };
        // The hinge pulled + turns the joint by `slope`: opening where it is positive.
        let scale = hinge.slope.abs();
        if hinge.slope > 0.0 {
            [closing * scale, opening * scale]
        } else {
            [opening * scale, closing * scale]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// physcat-landing's case: `muscle::cap`'s force–length peaks at the rest angle, so the elbow
    /// extensors fall to a few tenths of a N·m with the elbow closed to 47° (included); the Hill units
    /// have them strongest flexed. Every limb hinge has Hill caps both ways; the others fall back to
    /// `muscle::cap`.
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
        let [lumped_ext, _] = MuscleCaps.caps(elbow, Group::Elbow, flexed, 0.0, 1.0);
        assert!(
            hill_ext > 2.0 && lumped_ext < 0.5,
            "Hill {hill_ext}, lumped {lumped_ext} N·m"
        );
        for (i, link) in tree.links.iter().enumerate() {
            let Some(seg) = BODY.segments.iter().find(|s| s.name == link.name) else {
                continue;
            };
            let Some(h) = seg.hinge else { continue };
            let [down, up] = hill.caps(i, h.group, 0.0, 0.0, 1.0);
            assert!(down > 0.0 && up > 0.0, "{}: {down} {up}", link.name);
            if hill.hinges[i].is_none() {
                assert_eq!(
                    [down, up],
                    MuscleCaps.caps(i, h.group, 0.0, 0.0, 1.0),
                    "{}",
                    link.name
                );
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
            let Some((hinge, tables)) = &hill.hinges[i] else {
                continue;
            };
            let j = hinge.joint.index();
            for k in 0..40 {
                let theta = link.lo + (link.hi - link.lo) * (k as f64 + 0.37) / 40.0;
                let rate = 30.0 * ((k * 7) % 13) as f64 / 6.0 - 30.0;
                let plant: Vec<f64> = (0..tree.links.len())
                    .map(|l| 15.0 * (((k + 3 * l) * 5) % 11) as f64 / 5.0 - 15.0)
                    .collect();
                let q = hinge.rest[j] + hinge.slope * theta;
                let rates = hinge.rates(hinge.slope * rate, &plant);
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

    /// The gastrocnemius and plantaris cross the knee too, so with the knee extending as the ankle does
    /// (the jump's push) they shorten slower and the ankle's extension cap is higher: at the jump's ankle
    /// take-off (105°, extending at 5.7 rad/s), the knee extending at 5.7 rad/s raises it from 0.70 to
    /// 1.29 N·m. Units crossing the ankle alone (soleus) do not see the knee.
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
            (still - 0.70).abs() < 0.02 && (moving - 1.29).abs() < 0.02,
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
        let (hinge, _) = hill.hinges[ankle].as_ref().expect("Hill units");
        assert_eq!(
            names(&hinge.parts),
            [vec!["SOL", "TA"], vec!["MG"], vec!["PLA"]]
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
                    ("muscle::cap, - way", 0, false),
                    ("muscle::cap, + way", 1, false),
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
                        Some((hinge, _)) if *name == "hill" => hill_limit(hinge),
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
}
