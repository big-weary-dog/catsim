//! The muscle table, built once from the reference's `hill` section (each value's source and confidence
//! is there, made by `docs/reference/cat-reference-gen.py`).

use std::collections::BTreeMap;

use serde::Deserialize;

use super::curves::{FibreCurves, Passive};
use super::geometry::{Arm, Joint, Shape};
use crate::reference::CatReference;

/// One muscle–tendon unit, SI units, angles in radians.
#[derive(Debug, Clone)]
pub struct Muscle {
    pub id: String,
    pub hind: bool,
    /// This muscle's fibre-type curves, already at its own unloaded shortening speed.
    pub curves: FibreCurves,
    /// Unloaded shortening speed, L0/s (positive).
    pub vmax: f64,
    pub f0: f64,
    /// Optimal fibre length L0.
    pub l0: f64,
    pub pennation_at_l0: f64,
    /// The fibre's constant thickness across the tendon line, L0·sin(pennation at L0).
    pub height: f64,
    /// Unloaded tendon length (FSE = `ltr` there).
    pub tendon_slack: f64,
    /// Tendon length at F0, L0T.
    pub tendon_at_f0: f64,
    /// The longest fibre length over the reference ranges of motion, rigid tendon at slack.
    pub lmax: f64,
    pub arms: Vec<Arm>,
    /// The joint angles where the MTU length is `length_ref`.
    pub q_ref: [f64; 5],
    pub length_ref: f64,
}

impl Muscle {
    /// Muscle–tendon length at joint angles `q`.
    pub fn length(&self, q: &[f64; 5]) -> f64 {
        self.length_ref
            + self
                .arms
                .iter()
                .map(|a| {
                    let j = a.joint.index();
                    a.shape.length(q[j]) - a.shape.length(self.q_ref[j])
                })
                .sum::<f64>()
    }

    /// Moment arm at joint `joint` and angles `q` (0 if the muscle doesn't cross it).
    pub fn arm(&self, joint: Joint, q: &[f64; 5]) -> f64 {
        self.arms
            .iter()
            .filter(|a| a.joint == joint)
            .map(|a| a.shape.arm(q[joint.index()]))
            .sum()
    }

    /// MTU lengthening speed at angles `q`, angular speeds `qdot`.
    pub fn speed(&self, q: &[f64; 5], qdot: &[f64; 5]) -> f64 {
        -self
            .arms
            .iter()
            .map(|a| a.shape.arm(q[a.joint.index()]) * qdot[a.joint.index()])
            .sum::<f64>()
    }
}

/// The whole model: shared curves, activation constants, and the muscles in table order.
#[derive(Debug)]
pub struct Model {
    pub passive: Passive,
    pub tau_act: f64,
    pub tau_deact: f64,
    pub muscles: Vec<Muscle>,
    /// Each joint's reference range of motion (radians, flexed then extended).
    pub rom: [(f64, f64); 5],
}

#[derive(Deserialize)]
struct RawArm {
    joint: Joint,
    shape: String,
    r_m: Option<f64>,
    at_deg: Option<f64>,
    a1_m: Option<f64>,
    a2_m: Option<f64>,
    phi1_rad: Option<f64>,
    phi2_rad: Option<f64>,
    r_wrap_m: Option<f64>,
    side: Option<f64>,
    points_deg_m: Option<Vec<(f64, f64)>>,
}

#[derive(Deserialize)]
struct RawRef {
    rule: String,
    pose_deg: Option<BTreeMap<String, f64>>,
    fibre_over_l0: Option<f64>,
    ranges_deg: Option<BTreeMap<String, (f64, f64)>>,
    mtu_m: Option<f64>,
}

#[derive(Deserialize)]
struct RawMuscle {
    id: String,
    limb: String,
    fibre: String,
    vmax_l0_per_s: f64,
    l0_m: f64,
    pennation_deg: f64,
    tendon_slack_m: f64,
    f0_n: f64,
    arms: Vec<RawArm>,
    mtu_ref: RawRef,
}

#[derive(Deserialize)]
struct Fpe1 {
    c1: f64,
    k1: f64,
    lr1: f64,
    eta: f64,
}
#[derive(Deserialize)]
struct Fpe2 {
    c2: f64,
    k2: f64,
    lr2: f64,
}
#[derive(Deserialize)]
struct Fse {
    ct: f64,
    kt: f64,
    ltr: f64,
}
#[derive(Deserialize)]
struct RawCurves {
    slow: FibreCurves,
    fast: FibreCurves,
    passive_fpe1: Fpe1,
    thick_filament_fpe2: Fpe2,
    tendon_fse: Fse,
}
#[derive(Deserialize)]
struct RawActivation {
    tau_act_s: f64,
    tau_deact_s: f64,
}
#[derive(Deserialize)]
struct RawHill {
    curves: RawCurves,
    activation: RawActivation,
    muscles: Vec<RawMuscle>,
}
#[derive(Deserialize)]
struct Rom {
    flexion_deg: f64,
    extension_deg: f64,
}

fn shape(a: &RawArm) -> Shape {
    let need =
        |v: Option<f64>, what: &str| v.unwrap_or_else(|| panic!("{} arm lacks {what}", a.shape));
    match a.shape.as_str() {
        "constant" => Shape::Constant {
            r: need(a.r_m, "r_m"),
        },
        "lever" => Shape::Lever {
            r_at: need(a.r_m, "r_m"),
            at: need(a.at_deg, "at_deg").to_radians(),
        },
        "wrap" => Shape::Wrap {
            a1: need(a.a1_m, "a1_m"),
            a2: need(a.a2_m, "a2_m"),
            phi1: need(a.phi1_rad, "phi1_rad"),
            phi2: need(a.phi2_rad, "phi2_rad"),
            r_wrap: need(a.r_wrap_m, "r_wrap_m"),
            side: need(a.side, "side"),
        },
        "linear" => Shape::Linear {
            points: a
                .points_deg_m
                .as_ref()
                .expect("linear arm lacks points_deg_m")
                .iter()
                .map(|&(d, r)| (d.to_radians(), r))
                .collect(),
        },
        other => panic!("unknown arm shape {other}"),
    }
}

/// Every corner of the box `ranges` spans over the joints in `joints`, other joints at `base`.
fn corners(joints: &[Joint], ranges: &[(f64, f64); 5], base: [f64; 5]) -> Vec<[f64; 5]> {
    let mut out = vec![base];
    for j in joints {
        let (lo, hi) = ranges[j.index()];
        out = out
            .into_iter()
            .flat_map(|q| {
                let (mut a, mut b) = (q, q);
                a[j.index()] = lo;
                b[j.index()] = hi;
                [a, b]
            })
            .collect();
    }
    out
}

pub(super) fn build() -> Model {
    let reference = CatReference::get();
    let raw: RawHill =
        serde_json::from_value(reference.section("hill").clone()).expect("hill matches its schema");
    let rom_raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(reference.section("joint_rom").clone()).expect("joint_rom is a map");
    let rom = ["hip", "stifle", "tarsus", "shoulder", "elbow"].map(|k| {
        let r: Rom = serde_json::from_value(rom_raw[k].clone()).expect("joint_rom entry");
        (r.flexion_deg.to_radians(), r.extension_deg.to_radians())
    });
    let c = &raw.curves;
    let passive = Passive {
        c1: c.passive_fpe1.c1,
        k1: c.passive_fpe1.k1,
        lr1: c.passive_fpe1.lr1,
        eta: c.passive_fpe1.eta,
        c2: c.thick_filament_fpe2.c2,
        k2: c.thick_filament_fpe2.k2,
        lr2: c.thick_filament_fpe2.lr2,
        ct: c.tendon_fse.ct,
        kt: c.tendon_fse.kt,
        ltr: c.tendon_fse.ltr,
    };
    let half_pi = std::f64::consts::FRAC_PI_2;
    let muscles = raw
        .muscles
        .iter()
        .map(|m| {
            let base = match m.fibre.as_str() {
                "slow" => c.slow,
                "fast" => c.fast,
                other => panic!("unknown fibre type {other}"),
            };
            let arms: Vec<Arm> = m
                .arms
                .iter()
                .map(|a| Arm {
                    joint: a.joint,
                    shape: shape(a),
                })
                .collect();
            let joints: Vec<Joint> = arms.iter().map(|a| a.joint).collect();
            let pen = m.pennation_deg.to_radians();
            let height = m.l0_m * pen.sin();
            let geo = |q: &[f64; 5]| -> f64 {
                arms.iter()
                    .map(|a| a.shape.length(q[a.joint.index()]))
                    .sum()
            };
            let (q_ref, length_ref) = match m.mtu_ref.rule.as_str() {
                "pose" => {
                    let pose = m
                        .mtu_ref
                        .pose_deg
                        .as_ref()
                        .expect("pose rule lacks pose_deg");
                    let mut q = [half_pi; 5];
                    for j in Joint::ALL {
                        if let Some(d) = pose.get(j.name()) {
                            q[j.index()] = d.to_radians();
                        }
                    }
                    let lf = m
                        .mtu_ref
                        .fibre_over_l0
                        .expect("pose rule lacks fibre_over_l0")
                        * m.l0_m;
                    (q, (lf * lf - height * height).sqrt() + m.tendon_slack_m)
                }
                "walking_max" => {
                    let ranges = m
                        .mtu_ref
                        .ranges_deg
                        .as_ref()
                        .expect("walking_max lacks ranges_deg");
                    let mut box_ = [(half_pi, half_pi); 5];
                    for j in Joint::ALL {
                        if let Some(&(lo, hi)) = ranges.get(j.name()) {
                            box_[j.index()] = (lo.to_radians(), hi.to_radians());
                        }
                    }
                    let q = corners(&joints, &box_, [half_pi; 5])
                        .into_iter()
                        .max_by(|a, b| geo(a).total_cmp(&geo(b)))
                        .unwrap();
                    (q, m.mtu_ref.mtu_m.expect("walking_max lacks mtu_m"))
                }
                other => panic!("unknown mtu_ref rule {other}"),
            };
            let mut muscle = Muscle {
                id: m.id.clone(),
                hind: m.limb == "hind",
                curves: base.at_speed(m.vmax_l0_per_s),
                vmax: m.vmax_l0_per_s,
                f0: m.f0_n,
                l0: m.l0_m,
                pennation_at_l0: pen,
                height,
                tendon_slack: m.tendon_slack_m,
                tendon_at_f0: m.tendon_slack_m / passive.ltr,
                lmax: 0.0,
                arms,
                q_ref,
                length_ref,
            };
            muscle.lmax = corners(&joints, &rom, q_ref)
                .iter()
                .map(|q| {
                    let x = (muscle.length(q) - muscle.tendon_slack).max(0.0);
                    (x * x + height * height).sqrt()
                })
                .fold(0.0, f64::max);
            muscle
        })
        .collect();
    Model {
        passive,
        tau_act: raw.activation.tau_act_s,
        tau_deact: raw.activation.tau_deact_s,
        muscles,
        rom,
    }
}
