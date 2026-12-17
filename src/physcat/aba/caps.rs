//! What a muscle-driven hinge's muscles can pull, each way: the solver's cap model, chosen once per plant
//! (`Settings::caps`). The drive is boxed by it and the cap decided at the substep's end rate
//! (`solver::Aba::substep`).
//!
//! - `HillCaps`, the default: `muscle::cap`, physcat's one source of strength, which the controller and
//!   its effort QP read too. For the hip, knee, ankle, shoulder and elbow hinges it is the Hill
//!   muscle–tendon units (`physcat::hill`, `hill_cap`): the muscles pulling the way asked at the agonists'
//!   activation, the others at `hill::mtu::A_MIN`, each at its quasi-static equilibrium at the hinge's angle
//!   and rate; the cap is their net torque that way (none if it pulls the other way). The scapula,
//!   ab/adduction and axial hinges have no Hill units and take `muscle::lumped_cap`.
//! - `MuscleCaps`: every hinge on `muscle::lumped_cap`, each group's lumped strength with no force–length
//!   term: a comparison, not what physcat runs.

use std::fmt::Debug;
use std::sync::{LazyLock, OnceLock};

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
        [-1.0, 1.0]
            .map(|pull| activation * f64::from(muscle::lumped_cap(group, pull, theta_dot as f32)))
    }
}

/// A hinge as the Hill units see it.
#[derive(Debug, Clone, Copy)]
pub(super) struct HillHinge {
    pub(super) joint: Joint,
    /// Hill's joint angles (rad, included) with this hinge's limb at rest: the angles of the joints it
    /// does not move, for the units that cross two [E: the other joint held at rest].
    pub(super) rest: [f64; 5],
    /// Included angle per radian of hinge turn: ±1, negative when + closes the joint.
    pub(super) slope: f64,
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

/// A hinge's table: by (angle node, rate node), its caps closing then opening.
#[derive(Debug)]
struct Table(Vec<OnceLock<[f64; 2]>>);

/// Each Hill-backed group's hinge and its full-activation table, built once: the fore groups from the
/// left fore leg, the hind from the left hind (the legs mirror, so their right twins read the same).
static GROUPS: LazyLock<Vec<(Group, HillHinge, Table)>> = LazyLock::new(|| {
    let mut out = Vec::new();
    for leg in [0, 2] {
        for &seg in &BODY.legs[leg] {
            let Some(hinge) = hill_hinge(seg) else {
                continue;
            };
            let group = BODY.segments[seg].hinge.expect("a limb hinge").group;
            let rates = 2 * TABLE_RATE_NODES + 1;
            let table = Table((0..TABLE_ANGLES * rates).map(|_| OnceLock::new()).collect());
            out.push((group, hinge, table));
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
    // The leg's rest angles, in Hill's convention.
    let mut rest = [std::f64::consts::FRAC_PI_2; 5];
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
    }
    Some(HillHinge {
        joint,
        rest,
        slope: f64::from(inc.deg_per_rad).to_radians(),
    })
}

/// `group`'s Hill caps at full activation, down then up (N·m, ≥ 0), at `theta` from rest and rate
/// `theta_dot`; `None` for a group with no Hill units. `muscle::cap` reads this.
pub fn hill_cap(group: Group, theta: f64, theta_dot: f64) -> Option<[f64; 2]> {
    let (_, hinge, table) = GROUPS.iter().find(|(g, ..)| *g == group)?;
    Some(hinge.hinge_caps(theta, theta_dot, 1.0, Some(table)))
}

/// The Hill units' caps where a hinge has them, `muscle::lumped_cap` elsewhere: `muscle::cap`, at the
/// agonists' activation.
#[derive(Debug)]
pub struct HillCaps {
    /// By link: its group's place in `GROUPS`, if it has Hill units.
    hinges: Vec<Option<usize>>,
}

impl HillCaps {
    /// The caps for `tree`'s links, matched to `BODY`'s segments by name.
    pub fn new(tree: &Tree) -> Self {
        let hinges = tree
            .links
            .iter()
            .map(|link| {
                let seg = BODY.segments.iter().position(|s| s.name == link.name)?;
                let group = BODY.segments[seg].hinge?.group;
                GROUPS.iter().position(|(g, ..)| *g == group)
            })
            .collect();
        Self { hinges }
    }
}

impl HillHinge {
    /// Hill's net torque at this hinge's joint pulling `way` (+1 opening, −1 closing), with the muscles that
    /// pull that way at `activation` and the rest at `A_MIN`, at Hill angle `q` and rate `qdot` there.
    fn pull(&self, way: f64, q: f64, qdot: f64, activation: f64) -> f64 {
        let model = hill::model();
        let j = self.joint.index();
        let (mut angles, mut rates) = (self.rest, [0.0; 5]);
        angles[j] = q;
        rates[j] = qdot;
        let mut tau = 0.0;
        for m in model.muscles.iter().take(MUSCLES) {
            let arm = m.arm(self.joint, &angles);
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
                    m.speed(&angles, &rates),
                    a,
                )
                .force;
            tau += arm * force;
        }
        (tau * way).max(0.0)
    }

    /// The caps closing and opening at Hill angle `q`, rate `qdot`, at `activation`.
    fn caps(&self, q: f64, qdot: f64, activation: f64) -> [f64; 2] {
        [-1.0, 1.0].map(|way| self.pull(way, q, qdot, activation))
    }

    /// The hinge's caps down then up at `theta` from rest and rate `theta_dot`, at `activation`: from
    /// `table` at full activation when given, else computed outright.
    fn hinge_caps(
        &self,
        theta: f64,
        theta_dot: f64,
        activation: f64,
        table: Option<&Table>,
    ) -> [f64; 2] {
        let j = self.joint.index();
        let (q, qdot) = (self.rest[j] + self.slope * theta, self.slope * theta_dot);
        let [closing, opening] = match table {
            Some(table) if activation == 1.0 => self.table_caps(table, q, qdot),
            _ => self.caps(q, qdot, activation),
        };
        // The hinge pulled + turns the joint by `slope`: opening where it is positive.
        let scale = self.slope.abs();
        if self.slope > 0.0 {
            [closing * scale, opening * scale]
        } else {
            [opening * scale, closing * scale]
        }
    }

    /// `caps` at full activation, from `table`.
    fn table_caps(&self, table: &Table, q: f64, qdot: f64) -> [f64; 2] {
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
                self.caps(q, TABLE_RATE_SCALE * s.sinh(), 1.0)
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
        let Some(k) = self.hinges.get(link).copied().flatten() else {
            return MuscleCaps.caps(link, group, theta, theta_dot, activation);
        };
        let (_, hinge, table) = &GROUPS[k];
        hinge.hinge_caps(theta, theta_dot, activation, Some(table))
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
                    let exact = own.hinge_caps(theta, 0.0, 1.0, None);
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
    /// hinge's range and rates to ± 30 rad/s.
    #[test]
    fn the_table_matches_the_units() {
        let tree = Tree::cat();
        let hill = HillCaps::new(&tree);
        let mut worst = (0.0f64, String::new());
        for (i, link) in tree.links.iter().enumerate() {
            let Some(k) = hill.hinges[i] else {
                continue;
            };
            let (_, hinge, table) = &GROUPS[k];
            let j = hinge.joint.index();
            for k in 0..40 {
                let theta = link.lo + (link.hi - link.lo) * (k as f64 + 0.37) / 40.0;
                let rate = 30.0 * ((k * 7) % 13) as f64 / 6.0 - 30.0;
                let (q, qdot) = (hinge.rest[j] + hinge.slope * theta, hinge.slope * rate);
                let (read, exact) = (hinge.table_caps(table, q, qdot), hinge.caps(q, qdot, 1.0));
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
                    let limit = match hill.hinges[i] {
                        Some(k) if *name == "hill" => hill_limit(&GROUPS[k].1),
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
