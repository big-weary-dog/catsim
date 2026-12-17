//! The articulated cat as the solver reads it: physcat's `BODY` (18 bodies, 17 hinges) read only, in f64,
//! plus a 31-body variant for cost.

use bevy::math::{DMat3, DVec3};
use bevy::prelude::*;

use crate::cat::skeleton::rest_root_space;
use crate::physcat::body::{BODY, FRONT, REAR};

/// One body and the hinge to its parent, everything in rest root space (`body.rs`'s conventions: the
/// body's origin is its hinge, and at rest every body is unrotated).
#[derive(Debug, Clone)]
pub struct Link {
    pub parent: Option<usize>,
    pub origin: DVec3,
    pub mass: f64,
    pub com: DVec3,
    /// About the centre of mass, root axes.
    pub inertia: DMat3,
    /// Hinge axis (root space) and angle limits from rest, rad.
    pub axis: DVec3,
    pub lo: f64,
    pub hi: f64,
    /// Contact shapes: a sphere (centre, radius) or a capsule (end, end, radius), rest root space.
    pub spheres: Vec<(DVec3, f64)>,
    pub capsule: Option<(DVec3, DVec3, f64)>,
    /// The leg whose paw this sphere is, when it is one.
    pub paw: Option<usize>,
}

/// Parents first.
#[derive(Debug, Clone)]
pub struct Tree {
    pub links: Vec<Link>,
}

pub fn d3(v: Vec3) -> DVec3 {
    v.as_dvec3()
}

fn dm3(m: Mat3) -> DMat3 {
    m.as_dmat3()
}

/// The trunk halves' capsule radius and span, as physcat's harness collides them (`mod.rs`'s
/// `TRUNK_RADIUS_M` and `trunk_span`, private there).
const TRUNK_RADIUS_M: f64 = 0.035;

fn trunk_span(seg: usize) -> (DVec3, DVec3) {
    let rest = rest_root_space();
    let at = |b: &str| d3(rest[b].translation) - DVec3::Y * TRUNK_RADIUS_M;
    if seg == REAR {
        (at("pelvis"), at("thoracolumbar"))
    } else {
        (at("thoracolumbar"), at("chest"))
    }
}

impl Tree {
    /// physcat's cat.
    pub fn cat() -> Self {
        let links = BODY
            .segments
            .iter()
            .enumerate()
            .map(|(i, s)| Link {
                parent: s.parent,
                origin: d3(s.origin),
                mass: f64::from(s.mass),
                com: d3(s.com),
                inertia: dm3(s.inertia),
                axis: s.hinge.map_or(DVec3::X, |h| d3(h.axis)),
                lo: s.hinge.map_or(0.0, |h| f64::from(h.lo)),
                hi: s.hinge.map_or(0.0, |h| f64::from(h.hi)),
                spheres: s
                    .paw
                    .map(|(c, r)| vec![(d3(c), f64::from(r))])
                    .unwrap_or_default(),
                capsule: (i == REAR || i == FRONT).then(|| {
                    let (a, b) = trunk_span(i);
                    (a, b, TRUNK_RADIUS_M)
                }),
                paw: s.paw.and(s.leg),
            })
            .collect();
        Self { links }
    }

    /// physcat's cat with a 10-link tail on the rear half and a two-link neck and head on the front: 31
    /// bodies, for cost. The tail takes 2% of body mass from the rear half, neck and head 4.9% and 7.9% from
    /// the front (design §2's shares); the halves keep their centres of mass and scale their inertia by the
    /// mass they keep [E]. Each new hinge pitches about +X with ±0.3 rad limits [E].
    pub fn cat31() -> Self {
        let mut tree = Self::cat();
        let total = f64::from(BODY.total_mass);
        let rest = rest_root_space();
        let at = |b: &str| d3(rest[b].translation);
        let mut carve = |seg: usize, m: f64| {
            let l = &mut tree.links[seg];
            l.inertia *= (l.mass - m) / l.mass;
            l.mass -= m;
        };
        carve(REAR, 0.02 * total);
        carve(FRONT, (0.049 + 0.079) * total);
        let rod = |m: f64, a: DVec3, b: DVec3| {
            let len = a.distance(b);
            let it = m * len * len / 12.0;
            DMat3::from_diagonal(DVec3::splat(it.max(1e-7)))
        };
        let chain = |tree: &mut Tree, parent: usize, points: Vec<DVec3>, masses: Vec<f64>| {
            let mut p = parent;
            for (pair, m) in points.windows(2).zip(masses) {
                tree.links.push(Link {
                    parent: Some(p),
                    origin: pair[0],
                    mass: m,
                    com: (pair[0] + pair[1]) / 2.0,
                    inertia: rod(m, pair[0], pair[1]),
                    axis: DVec3::X,
                    lo: -0.3,
                    hi: 0.3,
                    spheres: Vec::new(),
                    capsule: None,
                    paw: None,
                });
                p = tree.links.len() - 1;
            }
        };
        let (base, tip) = (at("tail_1"), at("tail_tip"));
        let tail: Vec<DVec3> = (0..=10).map(|k| base.lerp(tip, k as f64 / 10.0)).collect();
        chain(&mut tree, REAR, tail, vec![0.02 * total / 10.0; 10]);
        let nose = at("nose");
        let neck = vec![at("neck_1"), at("neck_2"), at("head"), nose];
        chain(
            &mut tree,
            FRONT,
            neck,
            vec![0.049 * total / 2.0, 0.049 * total / 2.0, 0.079 * total],
        );
        tree
    }
}
