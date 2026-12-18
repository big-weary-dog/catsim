//! The measured joint-angle reference the walk tracks (`assets/reference/cat-gait-angles.json`, #128; ported from feat/hybrid-walk): per gait and joint, the
//! mean and SD at 51 phase points from the limb's own touchdown, time-warped onto the gait table's duty, and
//! the same joints measured on the cat (`measured`) by the reference's own definitions
//! (`telemetry::joints::Skeleton::leg`), so tracking and checking read one convention.
//!
//! The 18-body cat has six hinged reference joints per side (scapula, shoulder and elbow fore; hip, knee and
//! ankle hind). Carpus, MCP, MTP and the head have no hinge: they stay at rest and are not tracked.

use std::sync::LazyLock;

use bevy::prelude::*;
use serde_json::Value;

use crate::physcat::body::{BODY, Body};
use crate::physcat::control::SegmentState;
use crate::physcat::muscle::Group;
use crate::telemetry::joints::{LEGS, Limb, Skeleton};

/// A tracked joint, by the reference's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Joint {
    Scapula,
    Shoulder,
    Elbow,
    Hip,
    Knee,
    Ankle,
}

impl Joint {
    pub const FORE: [Joint; 3] = [Joint::Scapula, Joint::Shoulder, Joint::Elbow];
    pub const HIND: [Joint; 3] = [Joint::Hip, Joint::Knee, Joint::Ankle];

    /// Whether the joint sets the paw's fore–aft sweep (the proximal ones), so its swing about the stride
    /// mean scales with stride length.
    pub fn sweeps(self) -> bool {
        matches!(self, Joint::Scapula | Joint::Shoulder | Joint::Hip)
    }

    /// The leg's three tracked joints.
    pub fn of(leg: usize) -> [Joint; 3] {
        match LEGS[leg].1 {
            Limb::Fore => Self::FORE,
            Limb::Hind => Self::HIND,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Joint::Scapula => "scapula",
            Joint::Shoulder => "shoulder",
            Joint::Elbow => "elbow",
            Joint::Hip => "hip",
            Joint::Knee => "knee",
            Joint::Ankle => "ankle",
        }
    }

    /// `Skeleton::leg`'s name for it.
    fn skeleton_name(self) -> &'static str {
        match self {
            Joint::Scapula => "scapula_tilt",
            Joint::Knee => "stifle",
            Joint::Ankle => "hock",
            other => other.name(),
        }
    }

    fn group(self) -> Group {
        match self {
            Joint::Scapula => Group::Scapula,
            Joint::Shoulder => Group::Shoulder,
            Joint::Elbow => Group::Elbow,
            Joint::Hip => Group::Hip,
            Joint::Knee => Group::Knee,
            Joint::Ankle => Group::Ankle,
        }
    }

    /// The segment whose hinge moves this joint on `leg`.
    pub fn segment(self, body: &Body, leg: usize) -> usize {
        *body.legs[leg]
            .iter()
            .find(|i| body.segments[**i].hinge.map(|h| h.group) == Some(self.group()))
            .expect("a tracked joint's hinge")
    }
}

/// Which measured curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gait {
    Walk,
    Trot,
}

/// One joint's curve: mean and SD, deg, at `POINTS` phases 0..1 from the limb's touchdown.
#[derive(Debug, Clone)]
pub struct Curve {
    pub mean: Vec<f32>,
    pub sd: Vec<f32>,
}

/// The walk recordings' stride length, m: Prilutsky's measured stride (0.437 m at 0.64 m/s), the
/// sources' self-selected 0.64-0.65 m/s.
const WALK_STRIDE_M: f32 = 0.437;
/// The trot recordings' stride length, m [E]: Halbertsma's trots at 2.1-2.4 m/s, at a cat trot's ~2.7 Hz
/// stride frequency (the sources give no period).
const TROT_STRIDE_M: f32 = 0.8;

/// Points per curve (0 and 1 both touchdown).
const POINTS: usize = 51;

impl Curve {
    /// The stride mean, deg.
    pub fn cycle_mean(&self) -> f32 {
        // The first and last points are both touchdown: count it once.
        self.mean[..POINTS - 1].iter().sum::<f32>() / (POINTS - 1) as f32
    }

    /// (mean, sd) at reference phase `u` (cycles), linear between points.
    pub fn at(&self, u: f32) -> (f32, f32) {
        let x = u.rem_euclid(1.0) * (POINTS - 1) as f32;
        let k = (x.floor() as usize).min(POINTS - 2);
        let f = x - k as f32;
        let mix = |v: &[f32]| v[k] + (v[k + 1] - v[k]) * f;
        (mix(&self.mean), mix(&self.sd))
    }
}

/// One gait's curves and the duty its sources were recorded at.
#[derive(Debug, Clone)]
pub struct Reference {
    /// Fore and hind duty of the recordings.
    pub duty: [f32; 2],
    curves: Vec<(Joint, Curve)>,
    pub trunk_pitch: Curve,
    /// The recordings' stride length, m.
    pub stride_m: f32,
}

pub static WALK: LazyLock<Reference> = LazyLock::new(|| load(Gait::Walk));
pub static TROT: LazyLock<Reference> = LazyLock::new(|| load(Gait::Trot));

pub fn get(gait: Gait) -> &'static Reference {
    match gait {
        Gait::Walk => &WALK,
        Gait::Trot => &TROT,
    }
}

fn load(gait: Gait) -> Reference {
    let all: Value = serde_json::from_str(include_str!(
        "../../assets/reference/cat-gait-angles.json"
    ))
    .expect("cat-gait-angles.json parses");
    let g = &all["gaits"][match gait {
        Gait::Walk => "walk",
        Gait::Trot => "trot",
    }];
    let list = |v: &Value| -> Vec<f32> {
        v.as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().expect("a number") as f32)
            .collect()
    };
    let curve = |name: &str| {
        let j = &g["joints"][name];
        let c = Curve {
            mean: list(&j["mean"]),
            sd: list(&j["sd"]),
        };
        assert_eq!(c.mean.len(), POINTS, "{name}");
        c
    };
    let duty = |limb: &str| g["duty"][limb].as_f64().expect("duty") as f32;
    Reference {
        duty: [duty("fore"), duty("hind")],
        curves: Joint::FORE
            .iter()
            .chain(&Joint::HIND)
            .map(|j| (*j, curve(j.name())))
            .collect(),
        trunk_pitch: curve("trunk_pitch"),
        stride_m: match gait {
            Gait::Walk => WALK_STRIDE_M,
            Gait::Trot => TROT_STRIDE_M,
        },
    }
}

impl Reference {
    pub fn curve(&self, joint: Joint) -> &Curve {
        &self.curves.iter().find(|(j, _)| *j == joint).expect("joint").1
    }

    /// The reference phase for a leg at stride phase `p` of a stride whose duty is `duty`: stance 0..duty
    /// onto the recording's stance, swing onto its swing.
    pub fn warp(&self, leg: usize, p: f32, duty: f32) -> f32 {
        let d = self.duty[usize::from(LEGS[leg].1 == Limb::Hind)];
        let p = p.rem_euclid(1.0);
        if p < duty {
            p / duty * d
        } else {
            d + (p - duty) / (1.0 - duty) * (1.0 - d)
        }
    }
}

/// The hinge set-points of `leg`'s tracked joints at reference phase `u`, by segment: each hinge at its
/// standing angle `stand`, moved by the curve's deviation from its stride mean (deg, through `SLOPES`), the
/// sweeping joints' deviation scaled by `stride_m` over the recordings' stride. Anchored at the stand, so the
/// stance QP's model of the leg holds through the stride.
pub fn set_points(reference: &Reference, stand: &[f32], leg: usize, u: f32, stride_m: f32) -> [(usize, f32); 3] {
    let body = &*BODY;
    let scale = (stride_m / reference.stride_m).clamp(0.0, 1.5);
    let joints = Joint::of(leg);
    std::array::from_fn(|k| {
        let j = joints[k];
        let seg = j.segment(body, leg);
        let curve = reference.curve(j);
        let dev = curve.at(u).0 - curve.cycle_mean();
        let dev = if j.sweeps() { dev * scale } else { dev };
        (seg, stand[seg] + dev / SLOPES[leg][k])
    })
}

/// Each leg's tracked joints as the reference defines them, deg, on the cat in state `s`.
pub fn measured(s: &[SegmentState]) -> [[f32; 3]; 4] {
    let (bones, _) = crate::physcat::bones(s);
    let sk = Skeleton(&bones.world);
    std::array::from_fn(|leg| {
        let (_, limb, side) = LEGS[leg];
        let (joints, _) = sk.leg(limb, side);
        Joint::of(leg).map(|j| joints[j.skeleton_name()])
    })
}

/// The body posed at `angles` (by segment), standing still, as segment states.
pub fn posed(body: &Body, angles: &[f32]) -> Vec<SegmentState> {
    body.pose(angles)
        .into_iter()
        .map(|(pos, rot)| SegmentState {
            pos,
            rot,
            ..default()
        })
        .collect()
}

/// Degrees of each tracked joint per radian of its hinge, at the standing posture, by leg.
pub static SLOPES: LazyLock<[[f32; 3]; 4]> = LazyLock::new(|| {
    let body = &*BODY;
    let stand = body.standing_angles();
    let base = measured(&posed(body, &stand));
    let step = 0.01;
    std::array::from_fn(|leg| {
        let mut out = [0.0; 3];
        for (k, j) in Joint::of(leg).iter().enumerate() {
            let mut a = stand.clone();
            a[j.segment(body, leg)] += step;
            out[k] = (measured(&posed(body, &a))[leg][k] - base[leg][k]) / step;
        }
        out
    })
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tracked_joint_moves_with_its_hinge() {
        for leg in 0..4 {
            for (k, j) in Joint::of(leg).iter().enumerate() {
                let slope = SLOPES[leg][k];
                assert!(
                    slope.abs() > 40.0 && slope.abs() < 75.0,
                    "{} leg {leg}: {slope} deg/rad",
                    j.name()
                );
            }
        }
    }

    #[test]
    fn the_warp_maps_stance_onto_stance() {
        let r = get(Gait::Walk);
        assert!((r.warp(0, 0.5, 0.75) - 0.5 / 0.75 * r.duty[0]).abs() < 1e-6);
        assert!((r.warp(2, 0.75, 0.75) - r.duty[1]).abs() < 1e-6);
        assert!((r.warp(2, 0.999, 0.75) - 1.0).abs() < 1e-2);
    }
}
