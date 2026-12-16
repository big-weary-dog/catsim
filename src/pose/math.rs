//! The small easing and angle helpers every pose file uses, and the one body pivot.

use std::f32::consts::{PI, TAU};

use bevy::prelude::*;

/// Where the body pitches about, from the pelvis joint: about the middle of the trunk.
pub const BODY_PIVOT: Vec3 = Vec3::new(0.0, 0.0, -0.18);

/// Fraction of the way to close in `dt` for exponential smoothing with time constant `tau`.
pub fn ease(dt: f32, tau: f32) -> f32 {
    if tau <= 0.0 {
        1.0
    } else {
        1.0 - (-dt / tau).exp()
    }
}

/// 0 at or below `edge0`, 1 at or above `edge1`, a smooth S between.
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `base` towards `target` by `w`: translation and rotation; the scale stays `base`'s.
pub fn blend(base: Transform, target: Transform, w: f32) -> Transform {
    Transform {
        translation: base.translation.lerp(target.translation, w),
        rotation: base.rotation.slerp(target.rotation, w),
        scale: base.scale,
    }
}

/// `to - from`, wrapped into [-π, π].
pub fn angle_diff(from: f32, to: f32) -> f32 {
    (to - from + PI).rem_euclid(TAU) - PI
}

/// `from` moved towards `to` by at most `step`.
pub fn step_toward(from: f32, to: f32, step: f32) -> f32 {
    from + (to - from).clamp(-step, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_hit_their_ends() {
        assert_eq!(ease(0.1, 0.0), 1.0);
        assert!((ease(0.1, 0.1) - (1.0 - (-1f32).exp())).abs() < 1e-6);
        assert_eq!(smoothstep(0.0, 1.0, -1.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 0.5), 0.5);
        assert_eq!(smoothstep(2.0, 4.0, 5.0), 1.0);
        assert!((angle_diff(3.0, -3.0) - (TAU - 6.0)).abs() < 1e-5);
        assert_eq!(step_toward(0.0, 1.0, 0.2), 0.2);
        assert_eq!(step_toward(0.9, 1.0, 0.5), 1.0);
        assert_eq!(step_toward(0.1, 0.0, 0.5), 0.0);
    }

    #[test]
    fn blend_ends_are_its_inputs() {
        let base = Transform::from_xyz(1.0, 2.0, 3.0);
        let target = Transform::from_xyz(0.0, 0.0, 1.0).with_rotation(Quat::from_rotation_x(1.0));
        assert_eq!(blend(base, target, 0.0), base);
        let full = blend(base, target, 1.0);
        assert!(full.translation.abs_diff_eq(target.translation, 1e-6));
        assert!(full.rotation.abs_diff_eq(target.rotation, 1e-6));
    }
}
