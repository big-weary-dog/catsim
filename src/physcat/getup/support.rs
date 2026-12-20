//! The pose, link and ground helpers get-up shares: limb hinge roles, paws, marks on links, the sternum,
//! the centre of mass and the ground probe.

use bevy::math::{DQuat, DVec3};

use crate::physcat::aba::solver::Aba;
use crate::physcat::aba::world::Obstacle;
use crate::physcat::muscle::Group;
use crate::reference::CatReference;

/// Postures, as angles from rest of each kind of limb hinge, rad.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub scapula: f64,
    pub shoulder: f64,
    pub elbow: f64,
    pub hip: f64,
    pub knee: f64,
    pub ankle: f64,
}

/// A paw is down when the ground pushes on it with more than this share of body weight [E].
pub const TOUCH_BW: f64 = 0.05;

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
