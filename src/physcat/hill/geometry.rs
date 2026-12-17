//! Moment arms and the muscle–tendon length they integrate to. Angles are included joint angles in
//! radians; a moment arm is + where the muscle opens the joint, so d(length)/d(angle) = −moment arm and every
//! shape's `length` is that integral (up to a constant: only differences are used).

use std::f64::consts::{PI, TAU};

use serde::Deserialize;

/// Which joint of the limb an arm crosses, in `joint_torques`' order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Joint {
    Hip,
    Knee,
    Ankle,
    Shoulder,
    Elbow,
}

impl Joint {
    pub const ALL: [Joint; 5] = [
        Joint::Hip,
        Joint::Knee,
        Joint::Ankle,
        Joint::Shoulder,
        Joint::Elbow,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        ["hip", "knee", "ankle", "shoulder", "elbow"][self.index()]
    }
}

/// How a moment arm varies with the joint angle θ.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// The same arm at every angle.
    Constant { r: f64 },
    /// r = r_at · sin θ / sin θ_at.
    Lever { r_at: f64, at: f64 },
    /// Rahmati et al. (2025) Fig. 2B: origin `a1` from the joint at `phi1` off the proximal segment,
    /// insertion `a2` at `phi2` off the distal one, a straight path unless it meets the wrapping circle of
    /// radius `r_wrap`; `side` picks which way round the joint the muscle runs.
    Wrap {
        a1: f64,
        a2: f64,
        phi1: f64,
        phi2: f64,
        r_wrap: f64,
        side: f64,
    },
    /// Straight lines between (angle, arm) points, constant outside them.
    Linear { points: Vec<(f64, f64)> },
}

impl Shape {
    /// Moment arm at θ (m).
    pub fn arm(&self, th: f64) -> f64 {
        match self {
            Shape::Constant { r } => *r,
            Shape::Lever { r_at, at } => r_at * th.sin() / at.sin(),
            Shape::Wrap {
                a1,
                a2,
                phi1,
                phi2,
                r_wrap,
                side,
            } => {
                let psi = wrap_psi(th, *phi1, *phi2, *side);
                -side * wrap_path(*a1, *a2, *r_wrap, psi).1
            }
            Shape::Linear { points } => {
                let (first, last) = (points[0], points[points.len() - 1]);
                if th <= first.0 {
                    return first.1;
                }
                if th >= last.0 {
                    return last.1;
                }
                let i = points.windows(2).position(|w| th <= w[1].0).unwrap();
                let (p, q) = (points[i], points[i + 1]);
                p.1 + (q.1 - p.1) * (th - p.0) / (q.0 - p.0)
            }
        }
    }

    /// Muscle–tendon length at θ, up to a constant (m).
    pub fn length(&self, th: f64) -> f64 {
        match self {
            Shape::Constant { r } => -r * th,
            Shape::Lever { r_at, at } => r_at / at.sin() * th.cos(),
            Shape::Wrap {
                a1,
                a2,
                phi1,
                phi2,
                r_wrap,
                side,
            } => wrap_path(*a1, *a2, *r_wrap, wrap_psi(th, *phi1, *phi2, *side)).0,
            Shape::Linear { points } => {
                // −∫ arm from the first point, the arm held flat outside the points.
                let (first, last) = (points[0], points[points.len() - 1]);
                let mut l = 0.0;
                if th < first.0 {
                    return -first.1 * (th - first.0);
                }
                for w in points.windows(2) {
                    let (p, q) = (w[0], w[1]);
                    let end = th.min(q.0);
                    if end > p.0 {
                        let r_end = p.1 + (q.1 - p.1) * (end - p.0) / (q.0 - p.0);
                        l -= 0.5 * (p.1 + r_end) * (end - p.0);
                    }
                }
                if th > last.0 {
                    l -= last.1 * (th - last.0);
                }
                l
            }
        }
    }
}

/// The angle ψ between origin and insertion on the muscle's side of the joint, in [0, 2π).
fn wrap_psi(th: f64, phi1: f64, phi2: f64, side: f64) -> f64 {
    let gamma = (th - phi1 + phi2).rem_euclid(TAU);
    if side > 0.0 { gamma } else { TAU - gamma }
}

/// Path length and d(length)/dψ for origin and insertion `a1`, `a2` from the joint centre, ψ apart, round a
/// circle of radius `r`: straight until the line meets the circle, then tangent, arc, tangent.
fn wrap_path(a1: f64, a2: f64, r: f64, psi: f64) -> (f64, f64) {
    let (t1, t2) = ((r / a1).acos(), (r / a2).acos());
    if psi < t1 + t2 && psi <= PI {
        let l = (a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * psi.cos()).sqrt();
        (l, a1 * a2 * psi.sin() / l)
    } else {
        let tangents = (a1 * a1 - r * r).sqrt() + (a2 * a2 - r * r).sqrt();
        (tangents + r * (psi - t1 - t2), r)
    }
}

/// One joint an MTU crosses.
#[derive(Debug, Clone, PartialEq)]
pub struct Arm {
    pub joint: Joint,
    pub shape: Shape,
}
