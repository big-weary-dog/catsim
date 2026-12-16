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

/// A rendered frame's time for the pose sources: its length, and how far the rendered body is behind
/// the last fixed step. The cat's transform is interpolated (`TransformInterpolation`): between steps it
/// shows the step before the last one eased towards the last by the overstep fraction. Sources timed by
/// a fixed-step clock (`Movement::time_in_state`, the righting's and the climb's) read it through `back`,
/// so the pose is on the clock the root shows.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Clock {
    /// The frame's length, s.
    pub dt: f32,
    lag_s: f32,
}

impl Clock {
    pub fn of(time: &Time, fixed: &Time<Fixed>) -> Self {
        Self {
            dt: time.delta_secs(),
            lag_s: (1.0 - fixed.overstep_fraction()) * fixed.timestep().as_secs_f32(),
        }
    }

    /// A frame `dt` s long, with the body on the last fixed step.
    #[cfg(test)]
    pub fn frame(dt: f32) -> Self {
        Self { dt, lag_s: 0.0 }
    }

    /// The fixed-step clock `t` (s) at the moment the rendered body shows.
    pub fn back(self, t: f32) -> f32 {
        (t - self.lag_s).max(0.0)
    }
}

/// Yaw of a horizontal direction, with yaw 0 facing -Z (the cat's forward).
pub fn yaw_of(dir: Vec3) -> f32 {
    (-dir.x).atan2(-dir.z)
}

/// The horizontal unit direction of `yaw` (yaw 0 faces -Z).
pub fn dir_of(yaw: f32) -> Vec3 {
    Vec3::new(-yaw.sin(), 0.0, -yaw.cos())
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
        let mut fixed = Time::<Fixed>::from_hz(50.0);
        let time = Time::default();
        assert!((Clock::of(&time, &fixed).back(1.0) - 0.98).abs() < 1e-6);
        fixed.accumulate_overstep(std::time::Duration::from_millis(10));
        assert!((Clock::of(&time, &fixed).back(1.0) - 0.99).abs() < 1e-6);
        assert_eq!(Clock::of(&time, &fixed).back(0.0), 0.0);
        for yaw in [-3.0, -1.0, 0.0, 0.5, 2.0] {
            assert!((yaw_of(dir_of(yaw)) - yaw).abs() < 1e-5);
        }
        assert!(dir_of(0.0).abs_diff_eq(Vec3::NEG_Z, 1e-6));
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
