//! The world as the solver meets it: obstacles with avian colliders at any pose (rotated boxes, platforms),
//! and the narrowphase between them and the cat's shapes, avian's own (`contact_manifolds`, parry's
//! shape-pair dispatch).

use avian3d::collision::collider::contact_query::contact_manifolds;
use avian3d::prelude::{
    Collider, ColliderAabb, ContactManifold, Friction, Restitution, SimpleCollider,
};
use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;

/// One shape of the world, moving at `vel` (a platform) or still.
#[derive(Debug, Clone)]
pub struct Obstacle {
    pub collider: Collider,
    pub at: DVec3,
    pub rot: DQuat,
    pub vel: DVec3,
    pub friction: Friction,
    pub restitution: Restitution,
}

impl Obstacle {
    /// A box of `size` centred at `centre`, turned `rot`, with avian's default material (as physcat's
    /// world blocks, which carry none).
    pub fn cuboid(centre: DVec3, size: DVec3, rot: DQuat) -> Self {
        let s = size.as_vec3();
        Self {
            collider: Collider::cuboid(s.x, s.y, s.z),
            at: centre,
            rot,
            vel: DVec3::ZERO,
            friction: Friction::default(),
            restitution: Restitution::default(),
        }
    }

    pub fn with_friction(mut self, friction: Friction) -> Self {
        self.friction = friction;
        self
    }

    /// The height of the obstacle's top under `at` (along a vertical line from `reach` above it), if any.
    pub fn top_below(&self, at: DVec3, reach: f64) -> Option<f64> {
        let from = (at + DVec3::Y * reach).as_vec3();
        self.collider
            .cast_ray(
                self.at.as_vec3(),
                self.rot.as_quat(),
                from,
                Vec3::NEG_Y,
                f32::MAX,
                false,
            )
            .map(|(t, _)| at.y + reach - f64::from(t))
    }

    /// The obstacle's bounds in the world.
    pub fn bounds(&self) -> ColliderAabb {
        self.collider
            .aabb(self.at.as_vec3(), self.rot.as_quat(), 0.0)
    }
}

/// Whether two boxes meet (the broad phase).
pub fn overlap(a: &ColliderAabb, b: &ColliderAabb) -> bool {
    a.min.cmple(b.max).all() && b.min.cmple(a.max).all()
}

/// A shape's box at `at`, `rot`, grown by `margin`: what `touches_near` takes and the broad phase tests.
pub fn shape_bounds(collider: &Collider, at: DVec3, rot: DQuat, margin: f64) -> ColliderAabb {
    collider.aabb(at.as_vec3(), rot.as_quat(), margin as f32)
}

/// A contact point between a cat shape and an obstacle: on the obstacle's surface, its outward normal there,
/// and the gap along it (negative when they overlap).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Touch {
    pub point: DVec3,
    pub normal: DVec3,
    pub gap: f64,
}

/// How far past a shape and its margin the part of a box it meets reaches (m).
const CLIP_PAD_M: f64 = 0.05;

/// The touches between `collider` at `at`, `rot` and `obstacle`, within `margin`, into `out` (cleared).
/// `scratch` is reused between calls.
#[cfg(test)]
pub fn touches(
    collider: &Collider,
    at: DVec3,
    rot: DQuat,
    obstacle: &Obstacle,
    margin: f64,
    scratch: &mut Vec<ContactManifold>,
    out: &mut Vec<Touch>,
) {
    out.clear();
    let b = shape_bounds(collider, at, rot, margin);
    if !overlap(&b, &obstacle.bounds()) {
        return;
    }
    touches_near(collider, at, rot, &b, obstacle, margin, scratch, out);
}

/// `touches` past the broad phase: `b` is the shape's `shape_bounds`, known to meet the obstacle's.
#[allow(clippy::too_many_arguments)]
pub fn touches_near(
    collider: &Collider,
    at: DVec3,
    rot: DQuat,
    b: &ColliderAabb,
    obstacle: &Obstacle,
    margin: f64,
    scratch: &mut Vec<ContactManifold>,
    out: &mut Vec<Touch>,
) {
    out.clear();
    let (p, r) = (at.as_vec3(), rot.as_quat());
    // parry works in f32, and against a box far larger than the shape (the 500 m ground) its answers drift
    // by millimetres, both the manifold and the distance: a sunk capsule end goes missing, or a point is
    // found 4 mm off. So a box meets the shape as the part of it near the shape: clipped, in the box's own
    // frame, to a cube about the shape's centre that reaches past the shape and the margin by `CLIP_PAD_M`.
    // The faces near the shape are the box's own; the cut faces are out of reach.
    let (o_at, o_collider) = match obstacle.collider.shape_scaled().as_cuboid() {
        Some(cuboid) => {
            let half = cuboid.half_extents.as_dvec3();
            let reach = f64::from((b.max - b.min).length()) / 2.0 + CLIP_PAD_M;
            let centre = obstacle.rot.inverse() * (DVec3::from(b.center()) - obstacle.at);
            let (lo, hi) = ((centre - reach).max(-half), (centre + reach).min(half));
            let size = hi - lo;
            let part = Collider::cuboid(size.x as f32, size.y as f32, size.z as f32);
            (obstacle.at + obstacle.rot * ((lo + hi) / 2.0), part)
        }
        None => (obstacle.at, obstacle.collider.clone()),
    };
    contact_manifolds(
        collider,
        p,
        r,
        &o_collider,
        o_at.as_vec3(),
        obstacle.rot.as_quat(),
        margin as f32,
        scratch,
    );
    for manifold in scratch.iter() {
        // avian's normal points from the first shape (the cat's) into the second; ours out of the obstacle.
        let normal = -manifold.normal.as_dvec3();
        for c in &manifold.points {
            let gap = -f64::from(c.penetration);
            // `point` is midway between the two surfaces: step back to the obstacle's.
            let point = c.point.as_dvec3() - normal * gap / 2.0;
            out.push(Touch { point, normal, gap });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sphere over a box turned 30° about z meets its sloped top along the slope's normal, at the right gap.
    #[test]
    fn a_sphere_on_a_turned_box() {
        let rot = DQuat::from_rotation_z(30f64.to_radians());
        let slab = Obstacle::cuboid(DVec3::ZERO, DVec3::new(2.0, 0.2, 2.0), rot);
        let normal = rot * DVec3::Y;
        let ball = Collider::sphere(0.05);
        let centre = normal * (0.1 + 0.05 + 0.004);
        let (mut scratch, mut out) = (Vec::new(), Vec::new());
        touches(
            &ball,
            centre,
            DQuat::IDENTITY,
            &slab,
            0.01,
            &mut scratch,
            &mut out,
        );
        assert_eq!(out.len(), 1, "{out:?}");
        let t = out[0];
        assert!((t.gap - 0.004).abs() < 1e-5, "{t:?}");
        assert!(t.normal.distance(normal) < 1e-5, "{t:?}");
        assert!(t.point.distance(normal * 0.1) < 1e-5, "{t:?}");
        // Out of reach: nothing.
        touches(
            &ball,
            centre * 2.0,
            DQuat::IDENTITY,
            &slab,
            0.01,
            &mut scratch,
            &mut out,
        );
        assert!(out.is_empty());
        // Sunk 3 mm: a negative gap.
        touches(
            &ball,
            normal * (0.15 - 0.003),
            DQuat::IDENTITY,
            &slab,
            0.01,
            &mut scratch,
            &mut out,
        );
        assert!((out[0].gap + 0.003).abs() < 1e-5, "{out:?}");
        assert!(
            (slab.top_below(DVec3::new(0.0, 1.0, 0.0), 0.5).unwrap()
                - 0.1 / 30f64.to_radians().cos())
            .abs()
                < 1e-5
        );
    }

    /// A capsule lying on a box touches it at both ends (and parry may add points between).
    #[test]
    fn a_capsule_lying_on_a_box() {
        let floor = Obstacle::cuboid(DVec3::NEG_Y * 0.5, DVec3::ONE, DQuat::IDENTITY);
        let rod = Collider::capsule_endpoints(0.02, Vec3::NEG_X * 0.1, Vec3::X * 0.1);
        let (mut scratch, mut out) = (Vec::new(), Vec::new());
        touches(
            &rod,
            DVec3::Y * 0.021,
            DQuat::IDENTITY,
            &floor,
            0.01,
            &mut scratch,
            &mut out,
        );
        let xs: Vec<f64> = out.iter().map(|t| t.point.x).collect();
        assert!(
            xs.iter().any(|x| (x + 0.1).abs() < 1e-5) && xs.iter().any(|x| (x - 0.1).abs() < 1e-5),
            "{out:?}"
        );
        for t in &out {
            assert!(
                (t.gap - 0.001).abs() < 1e-5 && t.normal.distance(DVec3::Y) < 1e-5,
                "{t:?}"
            );
            assert!(t.point.y.abs() < 1e-5, "{t:?}");
        }
    }

    /// A femur's capsule sunk 4 mm into the 500 m ground at a slant, a pose where parry, given the whole
    /// ground, finds no touch: it touches 4 mm deep, along the ground's normal, on the ground's top.
    #[test]
    fn a_capsule_sunk_into_the_long_ground() {
        let ground = crate::physcat::plant::ground();
        let rod =
            Collider::capsule_endpoints(0.024, Vec3::ZERO, Vec3::new(0.0, -0.097_437, -0.022_495));
        let at = DVec3::new(-0.039_06, 0.112_39, 0.219_88);
        let rot = DQuat::from_array([0.003_995, -0.022_088, -0.161_002, 0.986_699]).normalize();
        let (mut scratch, mut out) = (Vec::new(), Vec::new());
        touches(&rod, at, rot, &ground, 0.02, &mut scratch, &mut out);
        let deepest = out.iter().map(|t| t.gap).fold(f64::MAX, f64::min);
        assert!((deepest + 0.004).abs() < 2e-4, "{out:?}");
        for t in &out {
            assert!(
                t.normal.distance(DVec3::Y) < 1e-5 && t.point.y.abs() < 1e-5,
                "{t:?}"
            );
        }
    }
}
