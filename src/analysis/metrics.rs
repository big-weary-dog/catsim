//! Scores a telemetry run against the reference: `score(scene, telemetry)` returns one `Metric` per
//! number measurable from that scene, with its band and pass/fail.
//!
//! - **Reference checks** (`cat-reference.json` `checks`, by id): bone ratios and standing pose from the
//!   settled stand at the start of any scene, ROM in every scene, gait numbers from the steady part of
//!   `a-walk`, `a-trot`, `a-gallop` and `a-prowl`, jump numbers from `a-charge` and `a-jump-*`, landing
//!   numbers from `a-drop-*` and `a-jump-long`, righting from `a-righting`, and lean and lateral bend from
//!   `a-turn-*`. `NOT_SCORED` lists the checks no single scene measures.
//! - **Invariants** (`docs/reference/catsim-feel-audit.md` §5), ids `inv_*`, in every scene. Bands the
//!   audit leaves open are the `*_BOUND` / `*_EPS` constants below. Paw, hover, body, lean and continuity checks
//!   start once all four paws first touch down (scenes place the cat above the ground); camera checks
//!   skip the declared cuts, the scene's start and its scripted views.
//! - **Joint-curve error** (`curve_walk_<joint>`): each walk joint angle resampled by its own leg's stride
//!   phase (paw contact to paw contact), averaged over strides and both sides, against
//!   `gaits.walk.joint_curves`; RMS in degrees, passing under `CURVE_BAND_DEG` (the curves give no range).
//!
//! Paw contact (`footfalls`) is the one source of stances, strides, footfall phases and duty factors, and
//! so of each stride's gait label (`label_gaits`). The gait metrics take their window (`score_gait`): a
//! scene's `gait_window`, or a run of labelled strides (`label_windows`); `transitions` scores the
//! walk-trot and trot-gallop speeds from the labels.
//! A value of NaN means the scene should have measured it but the run never showed it; it fails.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cat::bone_def;
use crate::reference::{CatReference, JointCurve, Rom};
use crate::telemetry::joints::{LEGS, Limb, MASSES, Side, Skeleton, bone_of};
use crate::telemetry::record::{Record, RecordKind, Telemetry};
use crate::telemetry::scenes::lab_scenes;

/// A paw touches down when lower than this above the ground, m, and slower than `CONTACT_ON_MPS`.
pub const CONTACT_ON_M: f32 = 0.01;
/// A paw in contact lifts off when higher than this, m, or faster than `CONTACT_OFF_MPS`.
pub const CONTACT_OFF_M: f32 = 0.015;
/// Horizontal paw speed under which a low paw touches down, m/s.
pub const CONTACT_ON_MPS: f32 = 0.15;
/// Horizontal paw speed over which a paw in contact lifts off, m/s.
pub const CONTACT_OFF_MPS: f32 = 0.3;

/// A stance slips less than this, m (audit §5 "Slip").
pub const SLIP_BOUND_M: f64 = 0.01;
/// A planted paw is at most this high, m (audit §5 "Paw contact").
pub const PLANTED_BOUND_M: f64 = 0.01;
/// No paw goes deeper than this below the ground, m (audit §5 "Paw contact").
pub const BELOW_BOUND_M: f64 = 0.005;
/// A paw is planted (for `inv_paw_planted`) when its 3D speed stays under this for `PLANTED_FRAMES`.
pub const PLANTED_MPS: f32 = 0.05;
pub const PLANTED_FRAMES: usize = 3;
/// How far the pelvis may move from its standing place on the physics body, m (estimate).
pub const PELVIS_BAND_M: f64 = 0.03;
/// The lowest paw while grounded, m (audit §5 "No hover").
pub const HOVER_BOUND_M: f64 = 0.01;
/// Per rendered frame, root and pelvis move at most speed x dt plus this, m (estimate).
pub const CONTINUITY_EPS_M: f64 = 0.01;
/// The fastest joint-angle change at a state hand-over, deg/s: 20 deg per frame at 60 Hz (estimate).
pub const HANDOVER_BOUND_DEG_S: f64 = 1200.0;
/// Frames after a hand-over that `inv_pose_continuity` looks at.
pub const HANDOVER_FRAMES: usize = 4;
/// How much faster than the cat the camera eye may move, m/s (estimate).
pub const CAMERA_EYE_BOUND_MPS: f64 = 1.5;
/// The camera's fastest turn, deg/s (estimate: a gallop circle turns the cat about 95 deg/s).
pub const CAMERA_TURN_BOUND_DEG_S: f64 = 180.0;
/// A straight stick with no look input keeps its path within this many degrees (estimate).
pub const STRAFE_DRIFT_BOUND_DEG: f64 = 5.0;
/// The body leans at most this far, deg (audit §5 "Lean and bend").
pub const LEAN_BOUND_DEG: f64 = 25.0;
/// Band for joint-curve RMS error, deg: the curves are estimates without ranges.
pub const CURVE_BAND_DEG: f64 = 10.0;

/// Checks no single scene measures, and why.
pub const NOT_SCORED: &[(&str, &str)] = &[
    ("walk_trot_transition", "needs a speed sweep"),
    ("trot_gallop_transition", "needs a speed sweep"),
    ("halfbound_hind_sep", "no half-bound scene"),
    (
        "jump_takeoff_angle_ledge",
        "no scene measures the take-off angle yet",
    ),
    (
        "jump_apex_matches_takeoff",
        "no scene measures the apex against take-off velocity yet",
    ),
    (
        "landing_peak_vgrf_fore_30cm",
        "no scene measures per-limb ground force yet",
    ),
    (
        "landing_peak_vgrf_hind_30cm",
        "no scene measures per-limb ground force yet",
    ),
    (
        "landing_peak_vgrf_fore_90cm",
        "no scene measures per-limb ground force yet",
    ),
    (
        "landing_peak_vgrf_hind_90cm",
        "no scene measures per-limb ground force yet",
    ),
    (
        "landing_elbow_rom_1m",
        "no 1 m drop scene measures the elbow range yet",
    ),
    (
        "landing_preactivation_lead",
        "no model of muscle activation before touchdown",
    ),
    (
        "righting_front_turn_before_rear",
        "no scene measures per-half rotation yet",
    ),
    (
        "anatomy31_mass_sum",
        "a table check, tested in physcat::anatomy31",
    ),
    (
        "anatomy31_trunk_mass_share",
        "a table check, tested in physcat::anatomy31",
    ),
    (
        "anatomy31_thoracic_torsion_deg",
        "a table check, tested in physcat::anatomy31",
    ),
    ("hill_soleus_vmax", "a table check, tested in physcat::hill"),
    ("hill_mg_vmax", "a table check, tested in physcat::hill"),
    (
        "hill_tendon_strain_at_f0",
        "a table check, tested in physcat::hill",
    ),
    (
        "hill_ankle_extensor_peak_nm",
        "a check of the muscle model against its own [E] curves, tested in physcat::hill",
    ),
    (
        "hill_soleus_best_ankle_deg",
        "a check of the muscle model against its own [E] curves, tested in physcat::hill",
    ),
    (
        "hill_ssc_tendon_return",
        "a check of the muscle model against its own [E] curves, tested in physcat::hill",
    ),
];

const G: f64 = 9.81;
const AUDIT: &str = "catsim-feel-audit §5";
/// Seconds of steady path skipped at the start of a straight-stick stretch, and its shortest length.
const STRAFE_SKIP_S: f32 = 0.5;
const STRAFE_MIN_S: f32 = 1.5;
/// Window for path heading, turn rate and lean smoothing, s.
const SMOOTH_S: f32 = 0.25;
/// A settled stand: body slower than this, m/s.
const SETTLED_MPS: f32 = 0.05;
/// The trunk is upright when its mean dorsal axis (`trunk_upright`) is within this of vertical, deg.
pub const UPRIGHT_DEG: f32 = 30.0;
/// A stride gets a gait label only on a body upright and supported (`supported`): its hip joints over the
/// ground within this band, as shares of the reference standing hip height (`stance_hip_height`, its min
/// and max). The low end is the crouched walk's least hip height over standing (Trank 1996,
/// `crouch_hip_height_ratio`), so a prowl is still on its legs; the high end allows a gallop's flight [E].
pub const SUPPORTED_HIP_RATIO: (f64, f64) = (0.5, 1.25);
/// How long after fore touchdown the fore cushioning is looked for, s.
const BUFFER_WINDOW_S: f32 = 0.3;

/// Outcome of scoring a metric against its reference band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Pass,
    Fail,
    /// The scene's speed falls outside every speed span backed by the check's sources; the measured
    /// value is reported visibly, distinct from both pass and fail.
    OutsideSourcedSpeedSpan,
}

impl Status {
    /// Human-readable label for tables, check output and baselines.
    pub fn label(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "FAIL",
            Self::OutsideSourcedSpeedSpan => "outside sourced speed span",
        }
    }
}

/// One scored number.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Metric {
    pub id: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub unit: &'static str,
    pub pass: bool,
    pub status: Status,
    /// Where the band comes from.
    pub source: String,
}

impl Metric {
    pub(crate) fn new(
        id: impl Into<String>,
        value: f64,
        min: f64,
        max: f64,
        unit: &'static str,
    ) -> Self {
        let pass = value >= min && value <= max;
        Self {
            id: id.into(),
            value,
            min,
            max,
            unit,
            pass,
            status: if pass { Status::Pass } else { Status::Fail },
            source: String::new(),
        }
    }

    pub(crate) fn outside_sourced_speed_span(
        id: impl Into<String>,
        value: f64,
        min: f64,
        max: f64,
        unit: &'static str,
    ) -> Self {
        Self {
            id: id.into(),
            value,
            min,
            max,
            unit,
            pass: false,
            status: Status::OutsideSourcedSpeedSpan,
            source: String::new(),
        }
    }

    pub(crate) fn from(mut self, source: impl Into<String>) -> Self {
        self.source = source.into();
        self
    }
}

/// One stance of one paw, indices into the records given to `footfalls`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stance {
    /// First record in contact.
    pub on: usize,
    /// First record out of contact again; `None` if the records end in contact.
    pub off: Option<usize>,
    pub t_on: f32,
    pub t_off: Option<f32>,
}

/// One stride: from an LH touchdown to the next.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stride {
    pub i0: usize,
    pub i1: usize,
    pub t0: f32,
    pub t1: f32,
}

/// Paw contact over a run of records. Legs are in `LEGS` order (LF, RF, LH, RH).
#[derive(Debug, Clone, PartialEq)]
pub struct Footfalls {
    /// Stances that start with a touchdown seen in the records.
    pub stances: [Vec<Stance>; 4],
    pub strides: Vec<Stride>,
    /// Touchdown phase relative to LH, 0..1, circular mean over strides; NaN without strides.
    pub phase: [f64; 4],
    /// Stance time over stride time, from complete stances; NaN without them.
    pub duty: [f64; 4],
}

impl Footfalls {
    pub fn period(&self) -> f64 {
        mean(self.strides.iter().map(|s| f64::from(s.t1 - s.t0)))
    }
}

/// Stances, strides, phases and duty factors from paw contact: a paw touches down when under
/// `CONTACT_ON_M` and slower than `CONTACT_ON_MPS`, and lifts off when over `CONTACT_OFF_M` or faster
/// than `CONTACT_OFF_MPS`. A paw in contact at the first record has no touchdown and is not counted.
pub fn footfalls(records: &[&Record]) -> Footfalls {
    let stances: [Vec<Stance>; 4] = std::array::from_fn(|leg| {
        let name = LEGS[leg].0;
        let mut out = Vec::new();
        let mut contact = false;
        let mut counted = false;
        for (i, r) in records.iter().enumerate() {
            let paw = r.paws.get(name);
            let height = paw.and_then(|p| p.height_m);
            let speed = paw.map_or(f32::INFINITY, |p| p.velocity.length());
            let now = match height {
                None => false,
                Some(h) if contact => h <= CONTACT_OFF_M && speed <= CONTACT_OFF_MPS,
                Some(h) => h < CONTACT_ON_M && speed < CONTACT_ON_MPS,
            };
            if now && !contact {
                counted = i > 0;
                if counted {
                    out.push(Stance {
                        on: i,
                        off: None,
                        t_on: r.t,
                        t_off: None,
                    });
                }
            } else if !now && contact && counted {
                let last = out.last_mut().expect("a counted stance is open");
                last.off = Some(i);
                last.t_off = Some(r.t);
            }
            contact = now;
        }
        out
    });
    Footfalls::from_stances(stances)
}

impl Footfalls {
    /// Strides, phases and duty factors of `stances` (legs in `LEGS` order), whatever contact signal
    /// they came from.
    pub fn from_stances(stances: [Vec<Stance>; 4]) -> Self {
        let strides: Vec<Stride> = stances[2]
            .windows(2)
            .map(|w| Stride {
                i0: w[0].on,
                i1: w[1].on,
                t0: w[0].t_on,
                t1: w[1].t_on,
            })
            .collect();
        let period = mean(strides.iter().map(|s| f64::from(s.t1 - s.t0)));
        let phase = std::array::from_fn(|leg| {
            let phases: Vec<f64> = strides
                .iter()
                .filter_map(|s| {
                    let touch = stances[leg]
                        .iter()
                        .find(|st| st.t_on >= s.t0 && st.t_on < s.t1)?;
                    Some(f64::from((touch.t_on - s.t0) / (s.t1 - s.t0)))
                })
                .collect();
            circular_mean(&phases)
        });
        let duty = std::array::from_fn(|leg| {
            let (Some(first), Some(last)) = (strides.first(), strides.last()) else {
                return f64::NAN;
            };
            mean(
                stances[leg]
                    .iter()
                    .filter(|st| st.t_on >= first.t0 && st.t_on < last.t1)
                    .filter_map(|st| st.t_off.map(|off| f64::from(off - st.t_on))),
            ) / period
        });
        Self {
            stances,
            strides,
            phase,
            duty,
        }
    }
}

/// The largest horizontal distance a paw moves from where it touched down, per stance, m.
pub fn slips(records: &[&Record], ff: &Footfalls) -> Vec<f64> {
    let mut out = Vec::new();
    for (leg, stances) in ff.stances.iter().enumerate() {
        let name = LEGS[leg].0;
        for st in stances {
            let end = st.off.unwrap_or(records.len());
            let Some(start) = records[st.on].paws.get(name).map(|p| p.contact.xz()) else {
                continue;
            };
            let slip = records[st.on..end]
                .iter()
                .filter_map(|r| r.paws.get(name))
                .map(|p| f64::from(p.contact.xz().distance(start)))
                .fold(0.0, f64::max);
            out.push(slip);
        }
    }
    out
}

/// A joint angle of one leg sampled at `pct` (0..100) of that leg's own strides (touchdown to the next
/// touchdown), averaged over strides; `None` without a stride or the joint.
pub fn stride_curve(
    records: &[&Record],
    ff: &Footfalls,
    leg: usize,
    joint: &str,
    pct: &[f64],
) -> Option<Vec<f64>> {
    let curves = stride_curves(records, ff, leg, joint, pct);
    let n = curves.len() as f64;
    (n > 0.0).then(|| {
        (0..pct.len())
            .map(|k| curves.iter().map(|c| c[k]).sum::<f64>() / n)
            .collect()
    })
}

/// A joint angle of one leg sampled at `pct` (0..100) of each of that leg's own strides, one curve per
/// stride that has the joint throughout.
pub fn stride_curves(
    records: &[&Record],
    ff: &Footfalls,
    leg: usize,
    joint: &str,
    pct: &[f64],
) -> Vec<Vec<f64>> {
    let name = LEGS[leg].0;
    let angle = |r: &Record| r.legs.get(name)?.joints.get(joint).copied();
    ff.stances[leg]
        .windows(2)
        .filter_map(|w| {
            let (t0, t1) = (f64::from(w[0].t_on), f64::from(w[1].t_on));
            pct.iter()
                .map(|p| sample(records, (t0 + p / 100.0 * (t1 - t0)) as f32, angle))
                .collect()
        })
        .collect()
}

/// Every metric measurable from `scene` in `t`.
pub fn score(scene: &str, t: &Telemetry) -> Vec<Metric> {
    let reference = CatReference::get();
    let frames: Vec<&Record> = by_kind(t, RecordKind::Frame);
    let fixed: Vec<&Record> = by_kind(t, RecordKind::Fixed);
    let mut out = Vec::new();

    if let Some(first) = frames.iter().find(|r| !r.bones.is_empty()) {
        for (id, value) in bone_ratios(first) {
            out.push(checked(id, value, "ratio"));
        }
    }
    let standing = settled(&frames);
    if !standing.is_empty() {
        for (id, value, unit) in stance(&standing) {
            out.push(checked(id, value, unit));
        }
    }
    out.push(checked(
        "rom_all_joints",
        rom_violation(reference, &frames),
        "deg",
    ));

    if let Some((gait, state)) = gait_of(scene) {
        out.extend(score_gait(gait, &gait_window(&frames, state), &standing));
    }
    if ["a-charge", "a-jump-ledge", "a-jump-long"].contains(&scene) {
        let since = frames.get(placed(&frames)).map_or(0.0, |r| r.t);
        let frames: Vec<&Record> = frames.iter().copied().filter(|r| r.t >= since).collect();
        let fixed: Vec<&Record> = fixed.iter().copied().filter(|r| r.t >= since).collect();
        let (speed, launch, gravity) = jump(&frames, &fixed);
        out.push(checked("jump_takeoff_speed", speed, "m/s"));
        out.push(checked("jump_launch_duration", launch, "s"));
        out.push(checked("jump_gravity", gravity, "m/s^2"));
    }
    if ["a-drop-05", "a-drop-10", "a-jump-long"].contains(&scene) {
        let (fore_first, buffer) = landing(&frames);
        out.push(checked("landing_fore_first", fore_first, "s"));
        out.push(checked("landing_fore_buffer", buffer, "s"));
    }
    if scene == "a-righting" {
        let (front_before_rear, total) = righting(&frames);
        out.push(checked(
            "righting_front_before_rear",
            front_before_rear,
            "s",
        ));
        out.push(checked("righting_total", total, "s"));
    }
    let bend = max_bend(&frames);
    if scene.starts_with("a-turn-") {
        out.push(checked("turn_lean", lean_error(&frames), "deg"));
        out.push(checked("spine_lateral_per_joint", bend, "deg"));
    }

    out.extend(invariants(scene, t, &frames, &fixed, bend));
    if gait_of(scene).is_some_and(|(gait, _)| gait == Gait::Walk) {
        out.extend(curve_errors(reference, &gait_window(&frames, "Walk")));
    }
    out
}

/// Reference check `id` at `value`, with its band and sources.
fn checked(id: &str, value: f64, unit: &'static str) -> Metric {
    checked_at_speed(id, value, unit, None)
}

/// Reference check `id` at `value`, scoped by horizontal `speed_mps` when the check names speed spans.
fn checked_at_speed(id: &str, value: f64, unit: &'static str, speed_mps: Option<f64>) -> Metric {
    let c = CatReference::get().check(id);
    let src = format!("checks.{id} [{}]", c.src.join(", "));
    if let Some(speed) = speed_mps.filter(|s| s.is_finite())
        && !c.covers_speed(speed)
    {
        let spans = c
            .speed_spans_mps
            .iter()
            .map(|[lo, hi]| format!("{lo:.1}-{hi:.1}"))
            .collect::<Vec<_>>()
            .join(", ");
        return Metric::outside_sourced_speed_span(id, value, c.min, c.max, unit)
            .from(format!("{src} ({speed:.2} vs {spans} m/s)"));
    }
    Metric::new(id, value, c.min, c.max, unit).from(src)
}

/// Mean horizontal body speed over `window`, m/s.
fn window_speed(window: &[&Record]) -> Option<f64> {
    let v = mean(
        window
            .iter()
            .filter_map(|r| r.body.map(|b| f64::from(b.velocity.xz().length()))),
    );
    v.is_finite().then_some(v)
}

/// One frame of a physcat gait's tracking, in neutral terms: what the rhythm commands and what the body
/// does. Legs are in `LEGS` order (LF, RF, LH, RH); girdles are (fore, hind). The tracking metrics read
/// only this, never a `Record`; the paws' `contact` is the debounced physics contact, never a kinematic
/// threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct GaitSample {
    pub t: f32,
    /// Commanded touchdown phase of each leg in the stride, LH = 0, cycles.
    pub phase: [f64; 4],
    /// Commanded duty factor of each girdle.
    pub duty: [f64; 2],
    /// Commanded stride frequency, Hz.
    pub frequency_hz: f64,
    /// Commanded speed v*, m/s.
    pub speed_mps: f64,
    /// Name of the commanded phase graph (walk, trot, gallop...).
    pub graph: String,
    /// How long each leg's lift-off has been held by the load gate, s.
    pub load_wait_s: [f32; 4],
    /// Each paw's measured contact.
    pub contact: [bool; 4],
    /// Measured horizontal body speed, m/s.
    pub measured_speed_mps: f64,
}

impl GaitSample {
    /// The sample of `r`; `None` unless it carries a commanded rhythm, a body, and a measured contact on
    /// every paw.
    pub fn from_record(r: &Record) -> Option<Self> {
        let g = r.gait.as_ref()?;
        let body = r.body?;
        let mut contact = [false; 4];
        for (c, (name, ..)) in contact.iter_mut().zip(LEGS) {
            *c = r.paws.get(name)?.in_contact?;
        }
        Some(Self {
            t: r.t,
            phase: g.touchdown_phase,
            duty: g.duty,
            frequency_hz: g.frequency_hz,
            speed_mps: g.speed_mps,
            graph: g.graph.clone(),
            load_wait_s: g.load_wait_s,
            contact,
            measured_speed_mps: f64::from(body.velocity.xz().length()),
        })
    }
}

/// `track_gait` over the physcat records of a steady window; empty if any record lacks the commanded
/// rhythm or the measured contact (a run without a rhythm has nothing to track).
pub fn track_records(records: &[&Record]) -> Vec<Metric> {
    let samples: Option<Vec<GaitSample>> =
        records.iter().map(|r| GaitSample::from_record(r)).collect();
    samples.map_or_else(Vec::new, |s| track_gait(&s))
}

/// The tracking checks (`gait_track_f`, `gait_track_duty`, `gait_track_phase`, `speed_track`) over a
/// steady window of `samples`: each measured from contact and body speed against the commanded values the
/// samples carry (their mean over the window; phases by circular mean). A paw already in contact at the
/// first sample has no touchdown. Values are NaN when the window holds no complete stride. The window's
/// mean measured speed scopes each check like any gait check.
pub fn track_gait(samples: &[GaitSample]) -> Vec<Metric> {
    let stances: [Vec<Stance>; 4] = std::array::from_fn(|leg| {
        let mut out: Vec<Stance> = Vec::new();
        for (i, w) in samples.windows(2).enumerate() {
            let (prev, now) = (w[0].contact[leg], w[1].contact[leg]);
            if now && !prev {
                out.push(Stance {
                    on: i + 1,
                    off: None,
                    t_on: w[1].t,
                    t_off: None,
                });
            } else if !now
                && prev
                && let Some(open) = out.last_mut().filter(|st| st.off.is_none())
            {
                open.off = Some(i + 1);
                open.t_off = Some(w[1].t);
            }
        }
        out
    });
    let ff = Footfalls::from_stances(stances);
    let over = |f: &dyn Fn(&GaitSample) -> f64| mean(samples.iter().map(f));
    let measured_f = 1.0 / ff.period();
    let f_error = (measured_f / over(&|s| s.frequency_hz) - 1.0).abs();
    let girdle_duty = |a: usize, b: usize| (ff.duty[a] + ff.duty[b]) / 2.0;
    let duty_error = [(girdle_duty(0, 1), 0), (girdle_duty(2, 3), 1)]
        .iter()
        .map(|&(measured, girdle)| (measured - over(&|s| s.duty[girdle])).abs())
        .fold(0.0, worst);
    let phase_error = (0..4)
        .map(|leg| {
            let commanded =
                circular_mean(&samples.iter().map(|s| s.phase[leg]).collect::<Vec<_>>());
            phase_gap(ff.phase[leg], commanded)
        })
        .fold(0.0, worst);
    let speed = over(&|s| s.measured_speed_mps);
    let speed_error = (speed / over(&|s| s.speed_mps) - 1.0).abs();
    let speed = Some(speed);
    vec![
        checked_at_speed("gait_track_f", f_error, "ratio", speed),
        checked_at_speed("gait_track_duty", duty_error, "cycle", speed),
        checked_at_speed("gait_track_phase", phase_error, "cycle", speed),
        checked_at_speed("speed_track", speed_error, "ratio", speed),
    ]
}

/// The larger of two errors, NaN if either is: `f64::max` would drop a NaN and pass a leg that never landed.
fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// The metrics of `gait` measured over `window`: a scene's `gait_window`, or a run of strides from
/// `label_windows`. `standing` is the settled stand a prowl's crouch is measured against.
pub fn score_gait(gait: Gait, window: &[&Record], standing: &[&Record]) -> Vec<Metric> {
    let speed = window_speed(window);
    gait_metrics(gait, window, standing)
        .into_iter()
        .map(|(id, value, unit)| checked_at_speed(id, value, unit, speed))
        .collect()
}

/// A markdown table of `metrics`.
pub fn table(metrics: &[Metric]) -> String {
    let mut s = String::from("| metric | value | band | unit | status |\n|---|---|---|---|---|\n");
    for m in metrics {
        let band = match m.status {
            Status::OutsideSourcedSpeedSpan => "outside sourced speed span".into(),
            Status::Pass | Status::Fail => format!("{} .. {}", m.min, m.max),
        };
        s += &format!(
            "| {} | {:.4} | {} | {} | {} |\n",
            m.id,
            m.value,
            band,
            m.unit,
            m.status.label()
        );
    }
    s
}

/// A gait: one of Hildebrand's footfall patterns (`label_gaits`), or the prowl a scene measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gait {
    Walk,
    Trot,
    Pace,
    HalfBound,
    Gallop,
    Prowl,
}

/// The movement state a gait scene measures, by name (`MoveState`).
pub fn gait_state(scene: &str) -> Option<&'static str> {
    gait_of(scene).map(|(_, state)| state)
}

/// A gait scene's gait, and the movement state whose steady run (`gait_window`) measures it.
fn gait_of(scene: &str) -> Option<(Gait, &'static str)> {
    match scene {
        "a-walk" => Some((Gait::Walk, "Walk")),
        "a-trot" => Some((Gait::Trot, "Trot")),
        "a-gallop" => Some((Gait::Gallop, "Gallop")),
        "a-prowl" => Some((Gait::Prowl, "Prowl")),
        _ => None,
    }
}

/// Scenes place the cat a little above the ground: paw, body and jump measures start at the first
/// record with all four paws down (from the start if there is none, so a cat that always hovers fails).
fn placed(frames: &[&Record]) -> usize {
    frames
        .iter()
        .position(|r| {
            r.paws.len() == 4
                && r.paws
                    .values()
                    .all(|p| p.height_m.is_some_and(|h| h < CONTACT_ON_M))
        })
        .unwrap_or(0)
}

pub fn by_kind(t: &Telemetry, kind: RecordKind) -> Vec<&Record> {
    let of_kind: Vec<&Record> = t.records.iter().filter(|r| r.kind == kind).collect();
    if of_kind.is_empty() {
        t.records.iter().collect()
    } else {
        of_kind
    }
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values.fold((0.0, 0), |(s, n), v| (s + v, n + 1));
    if n == 0 { f64::NAN } else { sum / f64::from(n) }
}

fn circular_mean(phases: &[f64]) -> f64 {
    if phases.is_empty() {
        return f64::NAN;
    }
    let (s, c) = phases.iter().fold((0.0, 0.0), |(s, c), p| {
        (s + (TAU * p).sin(), c + (TAU * p).cos())
    });
    (s.atan2(c) / TAU).rem_euclid(1.0)
}

/// Distance between two phases on the cycle, 0..0.5.
fn phase_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(1.0);
    d.min(1.0 - d)
}

/// Peak-to-peak of `f` over each stride, averaged.
fn per_stride_pp(records: &[&Record], ff: &Footfalls, f: impl Fn(&Record) -> Option<f32>) -> f64 {
    mean(ff.strides.iter().filter_map(|s| {
        let values: Vec<f32> = records[s.i0..=s.i1].iter().filter_map(|r| f(r)).collect();
        let (lo, hi) = values
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(*v), hi.max(*v))
            });
        (!values.is_empty()).then(|| f64::from(hi - lo))
    }))
}

/// `f` at time `t`, linear between records.
fn sample(records: &[&Record], t: f32, f: impl Fn(&Record) -> Option<f32>) -> Option<f64> {
    let i = records.partition_point(|r| r.t < t);
    let b = records.get(i)?;
    if i == 0 || b.t == t {
        return f(b).map(f64::from);
    }
    let a = records[i - 1];
    let (va, vb) = (f(a)?, f(b)?);
    let k = (t - a.t) / (b.t - a.t);
    Some(f64::from(va + (vb - va) * k))
}

pub fn skeleton_map(r: &Record) -> BTreeMap<String, Transform> {
    r.bones
        .iter()
        .map(|(name, pose)| {
            (
                name.clone(),
                Transform::from_translation(pose.at).with_rotation(pose.rotation),
            )
        })
        .collect()
}

/// Mean of a joint over both sides.
fn both_sides(sk: &Skeleton, joint: &str) -> Option<Vec3> {
    Some((sk.point(joint, Side::Left)? + sk.point(joint, Side::Right)?) / 2.0)
}

/// Height of the ground under the cat, from the paws.
fn ground_y(r: &Record) -> Option<f32> {
    let ys: Vec<f32> = r
        .paws
        .values()
        .filter_map(|p| Some(p.contact.y - p.height_m?))
        .collect();
    (!ys.is_empty()).then(|| ys.iter().sum::<f32>() / ys.len() as f32)
}

fn speed(r: &Record) -> f32 {
    r.body.map_or(0.0, |b| b.velocity.length())
}

/// Records of a settled stand: idle, still, all four paws down.
fn settled<'a>(records: &[&'a Record]) -> Vec<&'a Record> {
    records
        .iter()
        .copied()
        .filter(|r| {
            r.state == "Idle"
                && speed(r) < SETTLED_MPS
                && r.paws.len() == 4
                && r.paws
                    .values()
                    .all(|p| p.height_m.is_some_and(|h| h.abs() < CONTACT_ON_M))
        })
        .collect()
}

fn bone_ratios(r: &Record) -> Vec<(&'static str, f64)> {
    bone_ratios_of(&skeleton_map(r))
}

/// The bone-ratio checks of a skeleton: bone name to its transform, all in one space.
pub(crate) fn bone_ratios_of(map: &BTreeMap<String, Transform>) -> Vec<(&'static str, f64)> {
    let sk = Skeleton(map);
    let len = |a: &str, b: &str| -> f64 {
        match (sk.point(a, Side::Left), sk.point(b, Side::Left)) {
            (Some(a), Some(b)) => f64::from(a.distance(b)),
            _ => f64::NAN,
        }
    };
    let humerus = len("shoulder", "elbow");
    let radius = len("elbow", "carpus");
    let fore = humerus + radius + len("carpus", "mcp") + len("mcp", "fore_toe_tip");
    let femur = len("hip", "stifle");
    let tibia = len("stifle", "hock");
    let hind = femur + tibia + len("hock", "mtp") + len("mtp", "hind_toe_tip");
    let shoulder_hip = len("shoulder", "hip");
    vec![
        ("bone_ratio_brachial", radius / humerus),
        ("bone_ratio_crural", tibia / femur),
        ("bone_ratio_hind_fore", hind / fore),
        ("humerus_over_shoulder_hip", humerus / shoulder_hip),
        ("femur_over_shoulder_hip", femur / shoulder_hip),
    ]
}

/// Mean of a leg joint or segment over `legs` and `records`.
fn leg_mean(records: &[&Record], legs: &[&str], joint: &str, segment: bool) -> f64 {
    mean(records.iter().flat_map(|r| {
        legs.iter().filter_map(move |leg| {
            let rec = r.legs.get(*leg)?;
            let map = if segment { &rec.segments } else { &rec.joints };
            map.get(joint).map(|v| f64::from(*v))
        })
    }))
}

/// Mean height above the ground of a joint (both sides) over `records`.
fn joint_height(records: &[&Record], joint: &str) -> f64 {
    mean(records.iter().filter_map(|r| {
        let map = skeleton_map(r);
        let at = both_sides(&Skeleton(&map), joint)?;
        Some(f64::from(at.y - ground_y(r)?))
    }))
}

pub(crate) fn stance(standing: &[&Record]) -> Vec<(&'static str, f64, &'static str)> {
    let fore = ["LF", "RF"];
    let hind = ["LH", "RH"];
    vec![
        (
            "stance_withers_height",
            joint_height(standing, "scapula_top"),
            "m",
        ),
        ("stance_hip_height", joint_height(standing, "hip"), "m"),
        (
            "stance_shoulder_joint_height",
            joint_height(standing, "shoulder"),
            "m",
        ),
        (
            "stance_elbow_deg",
            leg_mean(standing, &fore, "elbow", false),
            "deg",
        ),
        (
            "stance_carpus_deg",
            leg_mean(standing, &fore, "carpus", false),
            "deg",
        ),
        (
            "stance_stifle_deg",
            leg_mean(standing, &hind, "stifle", false),
            "deg",
        ),
        (
            "stance_hock_deg",
            leg_mean(standing, &hind, "hock", false),
            "deg",
        ),
        (
            "stance_humerus_seg_deg",
            leg_mean(standing, &fore, "humerus", true),
            "deg",
        ),
        (
            "stance_femur_seg_deg",
            leg_mean(standing, &hind, "femur", true),
            "deg",
        ),
        (
            "stance_scapula_tilt_deg",
            leg_mean(standing, &fore, "scapula_tilt", false),
            "deg",
        ),
    ]
}

/// Each recorded leg joint with a passive range, by its telemetry name.
pub fn rom_limits(reference: &CatReference) -> [(&'static str, &Rom); 7] {
    let rom = &reference.joint_rom;
    [
        ("shoulder", &rom.shoulder),
        ("elbow", &rom.elbow),
        ("carpus", &rom.carpus),
        ("hip", &rom.hip),
        ("stifle", &rom.stifle),
        ("hock", &rom.tarsus),
        ("mtp", &rom.mtp),
    ]
}

/// The largest excursion of any recorded leg joint past its passive range, deg (0 when inside).
fn rom_violation(reference: &CatReference, records: &[&Record]) -> f64 {
    let limits = rom_limits(reference);
    let mut worst = 0.0_f64;
    for r in records {
        for leg in r.legs.values() {
            for (joint, rom) in limits {
                if let Some(v) = leg.joints.get(joint).map(|v| f64::from(*v)) {
                    worst = worst.max(rom.flexion_deg - v).max(v - rom.extension_deg);
                }
            }
        }
    }
    worst
}

/// The longest run of consecutive records in `state`.
fn longest_run<'a>(records: &[&'a Record], state: &str) -> Vec<&'a Record> {
    let mut best: &[&Record] = &[];
    let mut start = None;
    for i in 0..=records.len() {
        let inside = records.get(i).is_some_and(|r| r.state == state);
        match (inside, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                if i - s > best.len() {
                    best = &records[s..i];
                }
                start = None;
            }
            _ => {}
        }
    }
    best.to_vec()
}

/// The steady part of a gait: its longest run of records, from the end of its first stride.
pub fn gait_window<'a>(records: &[&'a Record], state: &str) -> Vec<&'a Record> {
    let run = longest_run(records, state);
    let ff = footfalls(&run);
    match ff.strides.first() {
        Some(first) if ff.strides.len() >= 3 => run[first.i1 - 1..].to_vec(),
        _ => run,
    }
}

/// One stride (`Footfalls::strides`, LH touchdown to the next) and the gait its footfalls make; `None` when
/// a paw does not touch down inside it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Labelled {
    pub stride: Stride,
    pub gait: Option<Gait>,
}

/// A body standing on its legs: the whole trunk upright (`trunk_upright`), the hip joints over the ground
/// within `SUPPORTED_HIP_RATIO` of the reference standing hip height, and every paw below its girdle's
/// joint (shoulder or hip).
pub fn supported(r: &Record) -> bool {
    let map = skeleton_map(r);
    let sk = Skeleton(&map);
    if trunk_upright(&sk) != Some(true) {
        return false;
    }
    let (Some(hip), Some(shoulder), Some(ground)) = (
        both_sides(&sk, "hip"),
        both_sides(&sk, "shoulder"),
        ground_y(r),
    ) else {
        return false;
    };
    let standing = CatReference::get().check("stance_hip_height");
    let (lo, hi) = SUPPORTED_HIP_RATIO;
    let height = f64::from(hip.y - ground);
    let paws_below = LEGS.iter().all(|(name, limb, _)| {
        let girdle = match limb {
            Limb::Fore => shoulder.y,
            Limb::Hind => hip.y,
        };
        r.paws.get(*name).is_some_and(|p| p.contact.y < girdle)
    });
    (lo * standing.min..=hi * standing.max).contains(&height) && paws_below
}

/// Labels each stride of `records` (from `footfalls`) by Hildebrand's footfall patterns: each paw's
/// touchdown phase in the stride (LH = 0) against the reference's `gaits.*.footfall_phase` for walk,
/// trot, pace, half-bound and the rotary and transverse gallops, as recorded and mirrored left for right;
/// the nearest pattern, by summed phase distance, names the stride. The phases alone separate these
/// gaits; duty factor does not change the label. A stride whose body is not `supported` on every record
/// from its first touchdown to its last (a fallen cat's paws still touch down) has no gait.
pub fn label_gaits(records: &[&Record]) -> Vec<Labelled> {
    let g = &CatReference::get().gaits;
    let patterns = [
        (Gait::Walk, &g.walk.footfall_phase),
        (Gait::Trot, &g.trot.footfall_phase),
        (Gait::Pace, &g.pace.footfall_phase),
        (Gait::HalfBound, &g.half_bound.footfall_phase),
        (Gait::Gallop, &g.gallop_rotary.footfall_phase),
        (Gait::Gallop, &g.gallop_transverse.footfall_phase),
    ]
    .map(|(gait, p)| (gait, [p.lf, p.rf, p.lh, p.rh]));
    let ff = footfalls(records);
    ff.strides
        .iter()
        .map(|s| {
            let touches: Option<Vec<Stance>> = ff
                .stances
                .iter()
                .map(|stances| {
                    stances
                        .iter()
                        .find(|st| st.t_on >= s.t0 && st.t_on < s.t1)
                        .copied()
                })
                .collect();
            // Its touchdowns run from its own LH one to the next stride's.
            let upright = records[s.i0..=s.i1].iter().all(|r| supported(r));
            let phases = touches.filter(|_| upright).map(|touches| {
                touches
                    .iter()
                    .map(|st| f64::from((st.t_on - s.t0) / (s.t1 - s.t0)))
                    .collect::<Vec<f64>>()
            });
            let gait = phases.map(|p| {
                let [lf, rf, _, rh] = [p[0], p[1], p[2], p[3]];
                // Left for right: RH becomes the stride's start.
                let mirrored = [rf - rh, lf - rh, 0.0, -rh];
                let distance = |pattern: &[f64; 4]| {
                    [[lf, rf, 0.0, rh], mirrored]
                        .iter()
                        .map(|q| {
                            (0..4)
                                .map(|leg| phase_gap(q[leg], pattern[leg]))
                                .sum::<f64>()
                        })
                        .fold(f64::INFINITY, f64::min)
                };
                patterns
                    .iter()
                    .min_by(|a, b| distance(&a.1).total_cmp(&distance(&b.1)))
                    .map_or(Gait::Walk, |(gait, _)| *gait)
            });
            Labelled { stride: *s, gait }
        })
        .collect()
}

/// The runs of consecutive strides labelled `gait`, each as the records `score_gait` measures it over:
/// from the record before its first touchdown (so `footfalls` sees that touchdown) to its last stride's
/// closing touchdown.
pub fn label_windows<'a>(
    records: &[&'a Record],
    labels: &[Labelled],
    gait: Gait,
) -> Vec<Vec<&'a Record>> {
    labels
        .chunk_by(|a, b| a.gait == b.gait)
        .filter(|run| run[0].gait == Some(gait))
        .map(|run| records[run[0].stride.i0 - 1..=run[run.len() - 1].stride.i1].to_vec())
        .collect()
}

/// `walk_trot_transition` and `trot_gallop_transition`: the body's mean speed over the two strides where
/// the label first changes between those gaits, in either direction (strides of other gaits, or
/// unlabelled, are skipped). For the trot-gallop change "gallop" is the first asymmetrical gait, half-bound
/// or gallop. NaN when the labels never make the change.
pub fn transitions(records: &[&Record], labels: &[Labelled]) -> [Metric; 2] {
    let change = |slow: &[Gait], fast: &[Gait]| {
        let side = |l: &Labelled| match l.gait {
            Some(g) if slow.contains(&g) => Some((false, l.stride)),
            Some(g) if fast.contains(&g) => Some((true, l.stride)),
            _ => None,
        };
        let sides: Vec<(bool, Stride)> = labels.iter().filter_map(side).collect();
        sides
            .windows(2)
            .find(|w| w[0].0 != w[1].0)
            .map_or(f64::NAN, |w| {
                let (a, b) = (w[0].1, w[1].1);
                mean(
                    records[a.i0..=a.i1]
                        .iter()
                        .chain(&records[b.i0..=b.i1])
                        .filter_map(|r| r.body.map(|b| f64::from(b.velocity.xz().length()))),
                )
            })
    };
    [
        checked(
            "walk_trot_transition",
            change(&[Gait::Walk], &[Gait::Trot]),
            "m/s",
        ),
        checked(
            "trot_gallop_transition",
            change(&[Gait::Trot], &[Gait::HalfBound, Gait::Gallop]),
            "m/s",
        ),
    ]
}

fn gait_metrics(
    gait: Gait,
    window: &[&Record],
    standing: &[&Record],
) -> Vec<(&'static str, f64, &'static str)> {
    let ff = footfalls(window);
    let period = ff.period();
    let frequency = 1.0 / period;
    let stride_length = mean(ff.strides.iter().map(|s| {
        f64::from(
            window[s.i0]
                .root
                .at
                .xz()
                .distance(window[s.i1].root.at.xz()),
        )
    }));
    let duty_all = mean(ff.duty.iter().copied());
    let pelvis_y = |r: &Record| r.bones.get("pelvis").map(|p| p.at.y);
    let spine_pitch = |r: &Record| -> Option<f32> {
        let trunk = r
            .spine
            .iter()
            .filter(|s| !matches!(s.joint.as_str(), "neck_base" | "neck_mid" | "head"));
        let (sum, n) = trunk.fold((0.0, 0), |(s, n), j| (s + j.pitch, n + 1));
        (n > 0).then_some(sum)
    };
    let [lf, rf, lh, rh] = [0, 1, 2, 3];
    match gait {
        Gait::Walk => {
            let withers_y = |r: &Record| {
                let map = skeleton_map(r);
                both_sides(&Skeleton(&map), "scapula_top").map(|p| p.y)
            };
            let (width, register) = prints(window, &ff, stride_length);
            vec![
                ("walk_stride_length_at_0.6", stride_length, "m"),
                ("walk_frequency_at_0.6", frequency, "Hz"),
                ("walk_swing_s", period * (1.0 - duty_all), "s"),
                (
                    "walk_duty_hind",
                    (ff.duty[lh] + ff.duty[rh]) / 2.0,
                    "fraction",
                ),
                (
                    "walk_duty_fore_minus_hind",
                    (ff.duty[lf] + ff.duty[rf] - ff.duty[lh] - ff.duty[rh]) / 2.0,
                    "fraction",
                ),
                ("walk_LF_phase", ff.phase[lf], "phase"),
                ("walk_RH_phase", ff.phase[rh], "phase"),
                ("walk_step_width", width, "m"),
                ("walk_register", register, "fraction"),
                (
                    "foot_slip_stance",
                    slips(window, &ff).into_iter().fold(f64::NAN, f64::max),
                    "m",
                ),
                ("walk_paw_clearance", clearance(window, &ff), "m"),
                ("walk_com_bob_pp", per_stride_pp(window, &ff, pelvis_y), "m"),
                (
                    "walk_shoulder_bob_pp",
                    per_stride_pp(window, &ff, withers_y),
                    "m",
                ),
                (
                    "walk_head_vertical_pp",
                    per_stride_pp(window, &ff, |r| r.bones.get("head").map(|p| p.at.y)),
                    "m",
                ),
                (
                    "walk_head_pitch_pp",
                    per_stride_pp(window, &ff, |r| Some(r.head.pitch_deg)),
                    "deg",
                ),
                (
                    "walk_spine_pitch_pp",
                    per_stride_pp(window, &ff, spine_pitch),
                    "deg",
                ),
            ]
        }
        Gait::Trot => vec![
            ("trot_duty", duty_all, "fraction"),
            (
                "trot_diagonal_sync",
                phase_gap(ff.phase[rf], ff.phase[lh]),
                "phase",
            ),
            ("trot_frequency", frequency, "Hz"),
        ],
        Gait::Pace => Vec::new(),
        Gait::HalfBound => vec![(
            "halfbound_hind_sep",
            phase_gap(ff.phase[rh], ff.phase[lh]),
            "phase",
        )],
        Gait::Gallop => vec![
            ("gallop_frequency", frequency, "Hz"),
            ("gallop_duty", duty_all, "fraction"),
            (
                "gallop_hind_sep",
                phase_gap(ff.phase[rh], ff.phase[lh]),
                "phase",
            ),
            (
                "gallop_fore_sep",
                phase_gap(ff.phase[rf], ff.phase[lf]),
                "phase",
            ),
            (
                "gallop_com_bob_pp",
                per_stride_pp(window, &ff, pelvis_y),
                "m",
            ),
            (
                "gallop_spine_pitch_pp",
                per_stride_pp(window, &ff, spine_pitch),
                "deg",
            ),
        ],
        Gait::Prowl => {
            let speed = mean(
                window
                    .iter()
                    .map(|r| f64::from(r.body.map_or(0.0, |b| b.velocity.xz().length()))),
            );
            // A normal walk's stride at this speed: `gaits.walk.stride_length_m.formula`.
            let walk_stride = 0.54 * speed.powf(0.41);
            vec![
                (
                    "crouch_hip_height_ratio",
                    joint_height(window, "hip") / joint_height(standing, "hip"),
                    "ratio",
                ),
                ("crouch_stride_scale", stride_length / walk_stride, "ratio"),
                ("stalk_speed", speed, "m/s"),
            ]
        }
    }
}

/// Step width (mean over fore and hind pairs of the lateral distance between left and right prints, m)
/// and register (hind print ahead of its same-side fore print, fraction of `stride`). A print is the
/// paw at mid-stance.
fn prints(records: &[&Record], ff: &Footfalls, stride: f64) -> (f64, f64) {
    let (Some(first), Some(last)) = (records.first(), records.last()) else {
        return (f64::NAN, f64::NAN);
    };
    let heading = (last.root.at - first.root.at).xz().normalize_or_zero();
    let lateral = heading.perp();
    let at: [Vec<Vec2>; 4] = std::array::from_fn(|leg| {
        ff.stances[leg]
            .iter()
            .filter_map(|st| {
                let mid = (st.on + st.off?) / 2;
                records[mid].paws.get(LEGS[leg].0).map(|p| p.contact.xz())
            })
            .collect()
    });
    let side = |leg: usize| mean(at[leg].iter().map(|p| f64::from(p.dot(lateral))));
    let width = ((side(0) - side(1)).abs() + (side(2) - side(3)).abs()) / 2.0;
    let register = mean([(2, 0), (3, 1)].iter().flat_map(|&(hind, fore)| {
        let fores = &at[fore];
        at[hind].iter().filter_map(move |h| {
            let along = h.dot(heading);
            let nearest = fores
                .iter()
                .map(|f| f.dot(heading))
                .min_by(|a, b| (a - along).abs().total_cmp(&(b - along).abs()))?;
            Some(f64::from(along - nearest) / stride)
        })
    }));
    (width, register)
}

/// Mean peak paw height over swings (between consecutive stances), m.
fn clearance(records: &[&Record], ff: &Footfalls) -> f64 {
    mean(ff.stances.iter().enumerate().flat_map(|(leg, stances)| {
        stances.windows(2).filter_map(move |w| {
            let swing = &records[w[0].off?..w[1].on];
            swing
                .iter()
                .filter_map(|r| r.paws.get(LEGS[leg].0)?.height_m)
                .map(f64::from)
                .reduce(f64::max)
        })
    }))
}

/// Take-off speed (m/s), launch duration (s) and flight vertical acceleration (m/s², + down) of the
/// first jump.
fn jump(frames: &[&Record], fixed: &[&Record]) -> (f64, f64, f64) {
    let airborne = |records: &[&Record]| records.iter().position(|r| r.state == "Airborne");
    let speed = airborne(fixed).map_or(f64::NAN, |i| {
        fixed[i..(i + 3).min(fixed.len())]
            .iter()
            .map(|r| f64::from(speed(r)))
            .fold(0.0, f64::max)
    });

    // Launch: from the deepest hind coil (the hip angle's last minimum) to both hind paws leaving.
    let launch = airborne(frames)
        .and_then(|start| {
            let hind_up = |r: &Record| {
                ["LH", "RH"].iter().all(|leg| {
                    r.paws
                        .get(*leg)
                        .and_then(|p| p.height_m)
                        .is_some_and(|h| h > CONTACT_OFF_M)
                })
            };
            let off =
                (0..frames.len()).find(|i| *i >= start.saturating_sub(1) && hind_up(frames[*i]))?;
            let hip = |r: &Record| leg_mean(&[r], &["LH", "RH"], "hip", false);
            let mut i = off;
            while i > 0 && hip(frames[i - 1]) < hip(frames[i]) - 0.5 {
                i -= 1;
            }
            Some(f64::from(frames[off].t - frames[i].t))
        })
        .unwrap_or(f64::NAN);

    // Flight: the slope of vertical velocity over the first airborne stretch, its ends trimmed.
    let gravity = airborne(fixed).map_or(f64::NAN, |start| {
        let end = fixed[start..]
            .iter()
            .position(|r| r.state != "Airborne")
            .map_or(fixed.len(), |n| start + n);
        let flight: Vec<(f64, f64)> = fixed[start..end]
            .iter()
            .filter_map(|r| Some((f64::from(r.t), f64::from(r.body?.velocity.y))))
            .collect();
        if flight.len() < 5 {
            return f64::NAN;
        }
        -slope(&flight[1..flight.len() - 1])
    });
    (speed, launch, gravity)
}

fn slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p.0).sum::<f64>() / n;
    let my = points.iter().map(|p| p.1).sum::<f64>() / n;
    let sxy: f64 = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let sxx: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
    sxy / sxx
}

/// After the first moment all four paws are off the ground: hind touchdown minus fore touchdown (s),
/// and fore buffering, fore touchdown to the fore elbows' deepest flex within `BUFFER_WINDOW_S` (s).
fn landing(frames: &[&Record]) -> (f64, f64) {
    let height = |r: &Record, leg: &str| r.paws.get(leg).and_then(|p| p.height_m);
    let Some(flying) = frames.iter().position(|r| {
        r.state == "Airborne"
            && LEGS
                .iter()
                .all(|(leg, ..)| height(r, leg).is_some_and(|h| h > CONTACT_OFF_M))
    }) else {
        return (f64::NAN, f64::NAN);
    };
    let touch = |legs: [&str; 2]| {
        (flying..frames.len()).find(|i| {
            legs.iter()
                .any(|leg| height(frames[*i], leg).is_some_and(|h| h < CONTACT_ON_M))
        })
    };
    let (Some(fore), hind) = (touch(["LF", "RF"]), touch(["LH", "RH"])) else {
        return (f64::NAN, f64::NAN);
    };
    let fore_first = hind.map_or(f64::NAN, |h| f64::from(frames[h].t - frames[fore].t));
    let t0 = frames[fore].t;
    let deepest = frames[fore..]
        .iter()
        .take_while(|r| r.t <= t0 + BUFFER_WINDOW_S)
        .map(|r| (r.t, leg_mean(&[r], &["LF", "RF"], "elbow", false)))
        .filter(|(_, v)| !v.is_nan())
        .min_by(|a, b| a.1.total_cmp(&b.1));
    (
        fore_first,
        deepest.map_or(f64::NAN, |(t, _)| f64::from(t - t0)),
    )
}

/// Whether the front or rear half of the trunk is upright: its dorsal axis (`trunk_up`) within
/// `UPRIGHT_DEG` of vertical. `None` without its girdle bone.
pub fn upright(sk: &Skeleton, front: bool) -> Option<bool> {
    trunk_up(sk, front).map(|up| up.y >= UPRIGHT_DEG.to_radians().cos())
}

/// The trunk is upright when the mass-weighted mean of its two halves' dorsal axes (`trunk_up`, weights
/// from `MASSES`) is within `UPRIGHT_DEG` of vertical. A bent spine tilts the halves against each other but
/// is not a fall; on a straight spine this is each half's own tilt.
pub fn trunk_upright(sk: &Skeleton) -> Option<bool> {
    let weight = |from: &str| MASSES.iter().find(|m| m.from == from).map(|m| m.fraction);
    let mean_up =
        trunk_up(sk, true)? * weight("thoracolumbar")? + trunk_up(sk, false)? * weight("pelvis")?;
    let up = mean_up.try_normalize()?;
    Some(up.y >= UPRIGHT_DEG.to_radians().cos())
}

/// The dorsal axis of the front (chest) or rear (pelvis) half of the trunk: the girdle bone's world
/// rotation away from its rest orientation under the root, applied to up.
pub fn trunk_up(sk: &Skeleton, front: bool) -> Option<Vec3> {
    let girdle = if front { "fore_girdle" } else { "hind_girdle" };
    let (name, _) = bone_of(girdle, Side::Left)?;
    let mut rest = Quat::IDENTITY;
    let mut bone = Some(name);
    while let Some(def) = bone.and_then(bone_def) {
        rest = def.rest_rotation() * rest;
        bone = def.parent;
    }
    let world = sk.bone(girdle, Side::Left)?.rotation;
    (world * rest.inverse() * Vec3::Y).try_normalize()
}

/// Front half upright minus rear half upright (s), and the later of the two from the start (s).
fn righting(frames: &[&Record]) -> (f64, f64) {
    let upright = |front: bool| {
        frames.iter().find_map(|r| {
            let map = skeleton_map(r);
            upright(&Skeleton(&map), front)?.then_some(f64::from(r.t))
        })
    };
    let start = frames.first().map_or(0.0, |r| f64::from(r.t));
    match (upright(true), upright(false)) {
        (Some(front), Some(rear)) => (rear - front, front.max(rear) - start),
        _ => (f64::NAN, f64::NAN),
    }
}

/// The cat's horizontal forward direction.
fn heading(r: &Record) -> Vec2 {
    (r.root.rotation * Vec3::NEG_Z).xz().normalize_or_zero()
}

/// Per record: leftward lean of the trunk, deg, from the mean of its two halves' dorsal axes.
fn leans(frames: &[&Record]) -> Vec<Option<f64>> {
    frames
        .iter()
        .map(|r| {
            let map = skeleton_map(r);
            let sk = Skeleton(&map);
            let up = (trunk_up(&sk, true)? + trunk_up(&sk, false)?).normalize_or_zero();
            let h = heading(r);
            let right = Vec3::new(h.x, 0.0, h.y).cross(Vec3::Y);
            Some(f64::from((-up.dot(right)).atan2(up.y).to_degrees()))
        })
        .collect()
}

/// Indices `SMOOTH_S` / 2 either side of `i`.
fn around(frames: &[&Record], i: usize) -> (usize, usize) {
    let half = SMOOTH_S / 2.0;
    let t = frames[i].t;
    let a = frames[..i]
        .iter()
        .rposition(|r| r.t < t - half)
        .map_or(0, |a| a + 1);
    let b = frames[i..]
        .iter()
        .position(|r| r.t > t + half)
        .map_or(frames.len() - 1, |b| i + b - 1);
    (a, b)
}

/// Largest |lean - atan(v ω / g)| over walk, trot and gallop frames, all smoothed over `SMOOTH_S`, deg.
fn lean_error(frames: &[&Record]) -> f64 {
    let lean = leans(frames);
    let yaw = |r: &Record| {
        let h = heading(r);
        (-h.x).atan2(-h.y)
    };
    let mut worst = f64::NAN;
    for i in 0..frames.len() {
        if !matches!(frames[i].state.as_str(), "Walk" | "Trot" | "Gallop") {
            continue;
        }
        let (a, b) = around(frames, i);
        let dt = f64::from(frames[b].t - frames[a].t);
        if b <= a || dt <= 0.0 {
            continue;
        }
        let mut turned = 0.0;
        for k in a..b {
            let d = yaw(frames[k + 1]) - yaw(frames[k]);
            turned += f64::from(
                (d + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI,
            );
        }
        let omega = turned / dt;
        let v = f64::from(frames[b].root.at.xz().distance(frames[a].root.at.xz())) / dt;
        let lean = mean(lean[a..=b].iter().flatten().copied());
        let error = (lean - (v * omega / G).atan().to_degrees()).abs();
        if !error.is_nan() {
            worst = if worst.is_nan() {
                error
            } else {
                worst.max(error)
            };
        }
    }
    worst
}

/// Largest lateral bend (yaw) of any trunk spine joint, deg.
fn max_bend(frames: &[&Record]) -> f64 {
    frames
        .iter()
        .flat_map(|r| r.spine.iter())
        .filter(|s| !matches!(s.joint.as_str(), "neck_base" | "neck_mid" | "head"))
        .map(|s| f64::from(s.yaw.abs()))
        .fold(0.0, f64::max)
}

fn inv(id: &str, value: f64, min: f64, max: f64, unit: &'static str) -> Metric {
    Metric::new(format!("inv_{id}"), value, min, max, unit).from(AUDIT)
}

fn invariants(
    scene: &str,
    t: &Telemetry,
    frames: &[&Record],
    fixed: &[&Record],
    bend: f64,
) -> Vec<Metric> {
    let reference = CatReference::get();
    let mut out = Vec::new();
    let ff = footfalls(frames);
    let height = |p: &crate::telemetry::record::PawRecord| p.height_m.map(f64::from);
    let placed = placed(frames);
    let placed_at = frames.get(placed).map_or(0.0, |r| r.t);
    let on_feet = &frames[placed..];
    let fixed: Vec<&Record> = fixed.iter().copied().filter(|r| r.t >= placed_at).collect();

    // Planted: a paw nearly still in 3D for a few frames while the cat is on the ground.
    let mut planted_max = 0.0_f64;
    for (leg, ..) in LEGS {
        let mut still = 0;
        for i in 1..on_feet.len() {
            let (a, b) = (on_feet[i - 1], on_feet[i]);
            let (Some(pa), Some(pb)) = (a.paws.get(leg), b.paws.get(leg)) else {
                still = 0;
                continue;
            };
            let dt = b.t - a.t;
            let moving = dt <= 0.0 || pa.contact.distance(pb.contact) / dt >= PLANTED_MPS;
            still = if moving || !grounded(&b.state) {
                0
            } else {
                still + 1
            };
            if still >= PLANTED_FRAMES {
                planted_max = planted_max.max(height(pb).unwrap_or(f64::NAN));
            }
        }
    }
    out.push(inv(
        "paw_planted",
        planted_max,
        -BELOW_BOUND_M,
        PLANTED_BOUND_M,
        "m",
    ));
    let below = on_feet
        .iter()
        .flat_map(|r| r.paws.values())
        .filter_map(height)
        .fold(0.0, |d: f64, h| d.max(-h));
    out.push(inv("paw_below", below, 0.0, BELOW_BOUND_M, "m"));
    let slip = slips(frames, &ff).into_iter().fold(0.0, f64::max);
    out.push(inv("slip", slip, 0.0, SLIP_BOUND_M, "m"));
    let trunk = frames
        .iter()
        .filter_map(|r| r.trunk?.height_m)
        .fold(0.0, |d: f64, h| d.max(-f64::from(h)));
    out.push(inv("trunk_below", trunk, 0.0, 0.0, "m"));

    // Pelvis on the physics body, in the body's frame, against its place at the settled stand.
    let offset = |r: &Record| {
        let body = r.body?;
        Some(body.rotation.inverse() * (r.bones.get("pelvis")?.at - body.position))
    };
    let rest = settled(&fixed)
        .iter()
        .chain(fixed.iter())
        .find_map(|r| offset(r));
    if let Some(rest) = rest {
        let drift = fixed
            .iter()
            .filter_map(|r| offset(r))
            .map(|o| f64::from(o.distance(rest)))
            .fold(0.0, f64::max);
        out.push(inv("pelvis_body_offset", drift, 0.0, PELVIS_BAND_M, "m"));
    }

    let hover = on_feet
        .iter()
        .filter(|r| hover_state(&r.state))
        .filter_map(|r| r.paws.values().filter_map(height).reduce(f64::min))
        .fold(f64::NEG_INFINITY, f64::max);
    out.push(inv(
        "no_hover",
        hover,
        f64::NEG_INFINITY,
        HOVER_BOUND_M,
        "m",
    ));

    let (root, pelvis) = continuity(on_feet);
    out.push(inv(
        "root_continuity",
        root,
        f64::NEG_INFINITY,
        CONTINUITY_EPS_M,
        "m",
    ));
    out.push(inv(
        "pelvis_continuity",
        pelvis,
        f64::NEG_INFINITY,
        CONTINUITY_EPS_M,
        "m",
    ));
    out.push(inv(
        "pose_continuity",
        handover_rate(frames),
        0.0,
        HANDOVER_BOUND_DEG_S,
        "deg/s",
    ));

    if let Some((eye, turn)) = camera(scene, t, frames) {
        out.push(inv(
            "camera_eye",
            eye,
            f64::NEG_INFINITY,
            CAMERA_EYE_BOUND_MPS,
            "m/s",
        ));
        out.push(inv(
            "camera_turn",
            turn,
            0.0,
            CAMERA_TURN_BOUND_DEG_S,
            "deg/s",
        ));
    }
    if let Some(drift) = strafe_drift(frames) {
        out.push(inv(
            "strafe_drift",
            drift,
            0.0,
            STRAFE_DRIFT_BOUND_DEG,
            "deg",
        ));
    }

    let lean = leans(on_feet)
        .into_iter()
        .zip(on_feet)
        .filter(|(_, r)| grounded(&r.state))
        .filter_map(|(lean, _)| lean)
        .map(f64::abs)
        .fold(0.0, f64::max);
    out.push(inv("lean", lean, 0.0, LEAN_BOUND_DEG, "deg"));
    let bend_limit = reference.joint_rom.other["spine"]["lateral_flexion_per_joint_deg_max"]
        .as_f64()
        .expect("spine lateral limit is a number");
    out.push(
        inv("bend", bend, 0.0, bend_limit, "deg")
            .from("joint_rom.spine.lateral_flexion_per_joint_deg_max"),
    );
    out
}

/// On its feet and moving on the ground (where a paw may be planted).
fn grounded(state: &str) -> bool {
    matches!(
        state,
        "Idle" | "Prowl" | "Walk" | "Trot" | "Gallop" | "Crouch" | "Land"
    )
}

/// Grounded states with a paw always down; trot and gallop may have a flight phase.
fn hover_state(state: &str) -> bool {
    matches!(state, "Idle" | "Prowl" | "Walk" | "Crouch" | "Land")
}

/// Largest step of the root and of the pelvis beyond body speed x dt between rendered frames, m.
fn continuity(frames: &[&Record]) -> (f64, f64) {
    let mut worst = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for w in frames.windows(2) {
        let (a, b) = (w[0], w[1]);
        let allowed = f64::from(speed(a).max(speed(b)) * (b.t - a.t));
        worst.0 = worst
            .0
            .max(f64::from(a.root.at.distance(b.root.at)) - allowed);
        if let (Some(pa), Some(pb)) = (a.bones.get("pelvis"), b.bones.get("pelvis")) {
            worst.1 = worst.1.max(f64::from(pa.at.distance(pb.at)) - allowed);
        }
    }
    worst
}

/// Fastest leg joint-angle change in the frames from each state hand-over, deg/s. Starts at `placed`,
/// as the paw and body measures do: the drop from where a scene places the cat is not a hand-over.
fn handover_rate(frames: &[&Record]) -> f64 {
    let frames = &frames[placed(frames)..];
    let mut worst = 0.0_f64;
    for i in 1..frames.len() {
        if frames[i].state == frames[i - 1].state {
            continue;
        }
        for j in i..(i + HANDOVER_FRAMES).min(frames.len()) {
            let (a, b) = (frames[j - 1], frames[j]);
            let dt = b.t - a.t;
            if dt <= 0.0 {
                continue;
            }
            for (leg, rb) in &b.legs {
                let Some(ra) = a.legs.get(leg) else { continue };
                for (joint, vb) in &rb.joints {
                    if let Some(va) = ra.joints.get(joint) {
                        worst = worst.max(f64::from((vb - va).abs() / dt));
                    }
                }
            }
        }
    }
    worst
}

/// Camera eye speed beyond the cat's (m/s) and turn rate (deg/s), largest over frames, skipping the
/// declared cuts: the scene's start and each scripted view of a lab scene.
fn camera(scene: &str, t: &Telemetry, frames: &[&Record]) -> Option<(f64, f64)> {
    let cuts: Vec<f32> = lab_scenes()
        .into_iter()
        .find(|s| s.name == scene)
        .map(|s| s.views.iter().map(|v| v.at).collect())
        .unwrap_or_default();
    let frame_dt = 1.0 / t.render_hz.max(1.0);
    let mut worst: Option<(f64, f64)> = None;
    for w in frames.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (Some(ca), Some(cb)) = (a.camera, b.camera) else {
            continue;
        };
        let dt = b.t - a.t;
        if dt <= 0.0
            || cuts
                .iter()
                .any(|c| *c > a.t - frame_dt && *c <= b.t + frame_dt)
        {
            continue;
        }
        let eye = f64::from(ca.eye.distance(cb.eye) / dt - speed(a).max(speed(b)));
        let turn = f64::from(ca.aim.angle_between(cb.aim).to_degrees() / dt);
        let (e, r) = worst.unwrap_or((f64::NEG_INFINITY, 0.0));
        worst = Some((e.max(eye), r.max(turn)));
    }
    worst
}

/// Largest change in path heading over a stretch of one held stick and no look input, deg; `None`
/// without a stretch of `STRAFE_MIN_S`.
fn strafe_drift(frames: &[&Record]) -> Option<f64> {
    let mut worst: Option<f64> = None;
    let mut start = 0;
    for i in 1..=frames.len() {
        let same = frames.get(i).is_some_and(|r| {
            let s = frames[start];
            r.input.move_dir == s.input.move_dir && r.input.look == Vec2::ZERO
        });
        if same {
            continue;
        }
        let stretch = &frames[start..i];
        let held =
            frames[start].input.move_dir != Vec2::ZERO && frames[start].input.look == Vec2::ZERO;
        start = i;
        let (Some(first), Some(last)) = (stretch.first(), stretch.last()) else {
            continue;
        };
        if !held || last.t - first.t < STRAFE_MIN_S {
            continue;
        }
        let from = first.t + STRAFE_SKIP_S;
        let headings: Vec<Vec2> = (0..stretch.len())
            .filter(|k| stretch[*k].t >= from)
            .filter_map(|k| {
                let ahead = stretch[k..]
                    .iter()
                    .find(|r| r.t >= stretch[k].t + SMOOTH_S)?;
                (ahead.root.at - stretch[k].root.at).xz().try_normalize()
            })
            .collect();
        let Some(first) = headings.first() else {
            continue;
        };
        let drift = headings
            .iter()
            .map(|h| f64::from(first.angle_to(*h).abs().to_degrees()))
            .fold(0.0, f64::max);
        worst = Some(worst.map_or(drift, |w| w.max(drift)));
    }
    worst
}

/// Each `gaits.walk.joint_curves` curve by joint, with the legs (`LEGS` indices) it describes.
pub fn walk_curves(reference: &CatReference) -> [(&'static str, &JointCurve, [usize; 2]); 7] {
    let curves = &reference.gaits.walk.joint_curves;
    [
        ("hip", &curves.hip, [2, 3]),
        ("stifle", &curves.stifle, [2, 3]),
        ("hock", &curves.hock, [2, 3]),
        ("mtp", &curves.mtp, [2, 3]),
        ("shoulder", &curves.shoulder, [0, 1]),
        ("elbow", &curves.elbow, [0, 1]),
        ("carpus", &curves.carpus, [0, 1]),
    ]
}

/// RMS error of each walk joint's stride curve against `gaits.walk.joint_curves`, deg.
fn curve_errors(reference: &CatReference, window: &[&Record]) -> Vec<Metric> {
    let ff = footfalls(window);
    walk_curves(reference)
        .iter()
        .map(|(joint, curve, legs)| {
            let sides: Vec<Vec<f64>> = legs
                .iter()
                .filter_map(|leg| stride_curve(window, &ff, *leg, joint, &curve.pct))
                .collect();
            let rms = if sides.is_empty() {
                f64::NAN
            } else {
                let errors = curve.deg.iter().enumerate().map(|(k, want)| {
                    let got = mean(sides.iter().map(|s| s[k]));
                    (got - want).powi(2)
                });
                mean(errors).sqrt()
            };
            Metric::new(
                format!("curve_walk_{joint}"),
                rms,
                0.0,
                CURVE_BAND_DEG,
                "deg",
            )
            .from(format!(
                "gaits.walk.joint_curves.{joint}, ±{CURVE_BAND_DEG}° band"
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::cat::skeleton::rest_root_space;
    use crate::telemetry::record::{
        BodyRecord, CameraRecord, GaitRecord, HeadRecord, PawRecord, Pose, Recorder, record_step,
    };

    const HZ: f32 = 120.0;

    fn record(t: f32, state: &str) -> Record {
        Record {
            kind: RecordKind::Frame,
            t,
            state: state.into(),
            input: default(),
            root: Pose::default(),
            body: Some(BodyRecord::default()),
            bones: BTreeMap::new(),
            legs: BTreeMap::new(),
            spine: Vec::new(),
            head: HeadRecord::default(),
            paws: BTreeMap::new(),
            trunk: None,
            centre_of_mass: None,
            camera: None,
            gait: None,
        }
    }

    fn telemetry(records: Vec<Record>) -> Telemetry {
        Telemetry {
            render_hz: HZ,
            fixed_hz: HZ,
            records,
            ..default()
        }
    }

    /// Sets each paw's horizontal velocity from the previous record, as the recorder does.
    fn with_paw_velocities(mut records: Vec<Record>) -> Vec<Record> {
        for i in (1..records.len()).rev() {
            let dt = records[i].t - records[i - 1].t;
            let before = records[i - 1].paws.clone();
            for (leg, paw) in &mut records[i].paws {
                let d = (paw.contact - before[leg].contact) / dt;
                paw.velocity = Vec2::new(d.x, d.z);
            }
        }
        records
    }

    /// A walk along +X at `speed` with stride period `period`, LH first, each leg touching down at its
    /// `phase` and standing for `duty` of the stride. `slide` moves the LF paw this far over each stance.
    fn walk(phase: [f32; 4], duty: f32, slide: f32) -> Vec<Record> {
        with_paw_velocities(stepping(phase, duty, slide, 0.6, 0.0))
    }

    /// `walk`'s paws at `speed` for 6 s from game time `from`, without paw velocities.
    fn stepping(phase: [f32; 4], duty: f32, slide: f32, speed: f32, from: f32) -> Vec<Record> {
        let (period, seconds) = (0.75, 6.0);
        let stride = speed * period;
        let rest = rest_root_space();
        (0..(seconds * HZ) as usize)
            .map(|i| {
                let t = from + i as f32 / HZ;
                let mut r = record(t, "Walk");
                r.root.at = Vec3::new(speed * t, 0.0, 0.0);
                r.bones = skeleton(&rest, r.root.at, Quat::IDENTITY);
                r.input.move_dir = Vec2::X;
                r.body = Some(BodyRecord {
                    velocity: Vec3::X * speed,
                    ..default()
                });
                for (leg, (name, ..)) in LEGS.iter().enumerate() {
                    let cycle = t / period - phase[leg] + 1.0;
                    let (k, s) = (cycle.floor(), cycle.fract());
                    let (x, y) = if s < duty {
                        let slip = if leg == 0 { slide * s / duty } else { 0.0 };
                        (k * stride + slip, 0.0)
                    } else {
                        let u = (s - duty) / (1.0 - duty);
                        let eased = u * u * (3.0 - 2.0 * u);
                        let slip = if leg == 0 { slide * (1.0 - eased) } else { 0.0 };
                        (
                            k * stride + stride * eased + slip,
                            0.03 * (u * std::f32::consts::PI).sin(),
                        )
                    };
                    let z = if leg % 2 == 0 { -0.03 } else { 0.03 };
                    r.paws.insert(
                        (*name).into(),
                        PawRecord {
                            contact: Vec3::new(x, y, z),
                            height_m: Some(y),
                            velocity: Vec2::ZERO,
                            in_contact: None,
                        },
                    );
                }
                r
            })
            .collect()
    }

    /// The rest skeleton (`rest`, from `rest_root_space`) turned by `turn` about `at`, its root there.
    fn skeleton(
        rest: &std::collections::HashMap<&'static str, Transform>,
        at: Vec3,
        turn: Quat,
    ) -> BTreeMap<String, Pose> {
        rest.iter()
            .map(|(name, t)| {
                let pose = Pose {
                    at: at + turn * t.translation,
                    rotation: turn * t.rotation,
                };
                ((*name).to_string(), pose)
            })
            .collect()
    }

    const LATERAL_SEQUENCE: [f32; 4] = [0.2, 0.7, 0.0, 0.5];

    fn find<'a>(metrics: &'a [Metric], id: &str) -> &'a Metric {
        metrics
            .iter()
            .find(|m| m.id == id)
            .unwrap_or_else(|| panic!("no metric `{id}`"))
    }

    /// Touchdown phases (LF, RF, LH, RH) of the reference's patterns, and a right-lead rotary gallop.
    const TROT: [f32; 4] = [0.52, 0.02, 0.0, 0.5];
    const PACE: [f32; 4] = [0.05, 0.55, 0.0, 0.5];
    const HALF_BOUND: [f32; 4] = [0.5, 0.75, 0.0, 0.02];
    const GALLOP_RIGHT_LEAD: [f32; 4] = [0.5, 0.25, 0.0, 0.89];

    fn labels_of(records: &[Record]) -> Vec<Option<Gait>> {
        let refs: Vec<&Record> = records.iter().collect();
        label_gaits(&refs).iter().map(|l| l.gait).collect()
    }

    #[test]
    fn strides_are_labelled_by_their_footfall_pattern() {
        for (phase, duty, want) in [
            (LATERAL_SEQUENCE, 0.65, Gait::Walk),
            (TROT, 0.45, Gait::Trot),
            (PACE, 0.6, Gait::Pace),
            (HALF_BOUND, 0.3, Gait::HalfBound),
            (GALLOP_RIGHT_LEAD, 0.3, Gait::Gallop),
        ] {
            let labels = labels_of(&walk(phase, duty, 0.0));
            assert!(labels.len() >= 6, "{want:?}: {labels:?}");
            assert!(
                labels.iter().all(|l| *l == Some(want)),
                "{want:?}: {labels:?}"
            );
        }
    }

    #[test]
    fn a_fallen_body_has_no_gait() {
        // On its side (rolled a quarter turn about its long axis), the trunk at ground level, while the
        // paws keep touching down in each gait's pattern.
        let rest = rest_root_space();
        let side = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        for (phase, duty) in [
            (LATERAL_SEQUENCE, 0.65),
            (TROT, 0.45),
            (PACE, 0.6),
            (HALF_BOUND, 0.3),
            (GALLOP_RIGHT_LEAD, 0.3),
        ] {
            let mut records = walk(phase, duty, 0.0);
            for r in &mut records {
                r.bones = skeleton(&rest, r.root.at + Vec3::Y * 0.05, side);
            }
            let labels = labels_of(&records);
            assert!(labels.len() >= 6, "{labels:?}");
            assert!(labels.iter().all(Option::is_none), "{labels:?}");
            assert!(!records.iter().any(supported));
        }
        // Upright, the same footfalls are supported (`strides_are_labelled_by_their_footfall_pattern`).
        assert!(walk(LATERAL_SEQUENCE, 0.65, 0.0).iter().all(supported));
    }

    #[test]
    fn a_labelled_walk_window_scores_as_the_scene_does() {
        let records = walk(LATERAL_SEQUENCE, 0.65, 0.0);
        let refs: Vec<&Record> = records.iter().collect();
        let labels = label_gaits(&refs);
        let windows = label_windows(&refs, &labels, Gait::Walk);
        assert_eq!(windows.len(), 1);
        assert!(label_windows(&refs, &labels, Gait::Trot).is_empty());
        let metrics = score_gait(Gait::Walk, &windows[0], &[]);
        let ff = footfalls(&windows[0]);
        assert_eq!(
            ff.strides.len(),
            labels.len(),
            "the window keeps every stride"
        );
        for id in [
            "walk_LF_phase",
            "walk_RH_phase",
            "walk_duty_hind",
            "walk_frequency_at_0.6",
        ] {
            assert!(find(&metrics, id).pass, "{:?}", find(&metrics, id));
        }
    }

    #[test]
    fn transitions_are_the_speed_where_the_label_changes_either_way() {
        let up = |a: [f32; 4], da: f32, b: [f32; 4], db: f32, v: [f32; 2]| {
            let mut records = stepping(a, da, 0.0, v[0], 0.0);
            records.extend(stepping(b, db, 0.0, v[1], 6.0));
            with_paw_velocities(records)
        };
        let score = |records: Vec<Record>| {
            let refs: Vec<&Record> = records.iter().collect();
            transitions(&refs, &label_gaits(&refs)).map(|m| m.value)
        };
        let between = |v: f64, lo: f64, hi: f64| v > lo && v < hi;

        let [walk_trot, trot_gallop] = score(up(LATERAL_SEQUENCE, 0.65, TROT, 0.45, [0.8, 1.2]));
        assert!(
            between(walk_trot, 0.8, 1.2) && trot_gallop.is_nan(),
            "{walk_trot} {trot_gallop}"
        );
        let [walk_trot, _] = score(up(TROT, 0.45, LATERAL_SEQUENCE, 0.65, [1.2, 0.8]));
        assert!(between(walk_trot, 0.8, 1.2), "{walk_trot}");
        let [walk_trot, trot_gallop] = score(up(TROT, 0.45, HALF_BOUND, 0.3, [1.6, 2.4]));
        assert!(
            walk_trot.is_nan() && between(trot_gallop, 1.6, 2.4),
            "{trot_gallop}"
        );
        let [_, trot_gallop] = score(up(GALLOP_RIGHT_LEAD, 0.3, TROT, 0.45, [2.4, 1.6]));
        assert!(between(trot_gallop, 1.6, 2.4), "{trot_gallop}");
    }

    #[test]
    fn footfalls_of_a_lateral_sequence_walk() {
        let records = walk(LATERAL_SEQUENCE, 0.65, 0.0);
        let refs: Vec<&Record> = records.iter().collect();
        let ff = footfalls(&refs);
        assert!(ff.strides.len() >= 6, "{}", ff.strides.len());
        assert!((ff.period() - 0.75).abs() < 1e-3, "{}", ff.period());
        for (leg, want) in LATERAL_SEQUENCE.iter().enumerate() {
            assert!(
                phase_gap(ff.phase[leg], f64::from(*want)) < 0.01,
                "{leg}: {}",
                ff.phase[leg]
            );
            assert!(
                (ff.duty[leg] - 0.65).abs() < 0.02,
                "{leg}: {}",
                ff.duty[leg]
            );
        }
    }

    #[test]
    fn a_perfect_walk_scores_its_phases_and_duty() {
        let metrics = score("a-walk", &telemetry(walk(LATERAL_SEQUENCE, 0.65, 0.0)));
        let lf = find(&metrics, "walk_LF_phase");
        assert!((lf.value - 0.20).abs() < 0.01 && lf.pass, "{lf:?}");
        let rh = find(&metrics, "walk_RH_phase");
        assert!((rh.value - 0.50).abs() < 0.01 && rh.pass, "{rh:?}");
        let duty = find(&metrics, "walk_duty_hind");
        assert!((duty.value - 0.65).abs() < 0.02 && duty.pass, "{duty:?}");
        let stride = find(&metrics, "walk_stride_length_at_0.6");
        assert!(
            (stride.value - 0.45).abs() < 0.005 && stride.pass,
            "{stride:?}"
        );
        assert!(find(&metrics, "walk_frequency_at_0.6").pass);
        let width = find(&metrics, "walk_step_width");
        assert!((width.value - 0.06).abs() < 1e-4, "{width:?}");
        let clearance = find(&metrics, "walk_paw_clearance");
        assert!(
            (clearance.value - 0.03).abs() < 0.001 && clearance.pass,
            "{clearance:?}"
        );
        let slip = find(&metrics, "foot_slip_stance");
        // Contact ends a frame into the swing (hysteresis), which moves the paw a little.
        assert!(slip.value < 0.0005 && slip.pass, "{slip:?}");
        assert!(find(&metrics, "inv_no_hover").pass && find(&metrics, "inv_slip").pass);
        assert!(find(&metrics, "inv_strafe_drift").pass);
    }

    #[test]
    fn speed_scoped_gallop_duty_reports_outside_sourced_speed_span() {
        let in_span_pass = checked_at_speed("gallop_duty", 0.35, "fraction", Some(2.2));
        assert_eq!(in_span_pass.status, Status::Pass);
        assert!(in_span_pass.pass);

        let in_span_fail = checked_at_speed("gallop_duty", 0.25, "fraction", Some(2.2));
        assert_eq!(in_span_fail.status, Status::Fail);
        assert!(!in_span_fail.pass);

        let out_of_span = checked_at_speed("gallop_duty", 0.2669, "fraction", Some(5.0));
        assert_eq!(out_of_span.status, Status::OutsideSourcedSpeedSpan);
        assert!(!out_of_span.pass);
        assert!((out_of_span.value - 0.2669).abs() < 1e-9);
        assert!(out_of_span.source.contains("5.00 vs 2.0-2.6 m/s"));

        let md = table(&[out_of_span]);
        assert!(md.contains("outside sourced speed span"));
        assert!(md.contains("0.2669"));
    }

    #[test]
    fn a_sliding_paw_slips_by_its_slide() {
        let metrics = score("a-walk", &telemetry(walk(LATERAL_SEQUENCE, 0.65, 0.005)));
        let slip = find(&metrics, "foot_slip_stance");
        assert!(
            (slip.value - 0.005).abs() < 0.0005 && !slip.pass,
            "{slip:?}"
        );
        let inv = find(&metrics, "inv_slip");
        assert!((inv.value - 0.005).abs() < 0.0005 && inv.pass, "{inv:?}");

        let metrics = score("a-walk", &telemetry(walk(LATERAL_SEQUENCE, 0.65, 0.02)));
        assert!(!find(&metrics, "inv_slip").pass);
    }

    /// The camera trails the cat at 1 m/s; `snap` jumps it this far at 1 s.
    fn followed(snap: f32) -> Telemetry {
        let records = (0..(2.0 * HZ) as usize)
            .map(|i| {
                let t = i as f32 / HZ;
                let mut r = record(t, "Trot");
                r.root.at = Vec3::X * t;
                r.body = Some(BodyRecord {
                    velocity: Vec3::X,
                    ..default()
                });
                let back = if t >= 1.0 { 3.0 - snap } else { 3.0 };
                r.camera = Some(CameraRecord {
                    eye: r.root.at + Vec3::new(-back, 1.0, 0.0),
                    aim: Vec3::X,
                    fov_deg: 60.0,
                    distance_m: back,
                });
                r
            })
            .collect();
        telemetry(records)
    }

    #[test]
    fn a_camera_snap_fails_continuity() {
        let smooth = score("test", &followed(0.0));
        let eye = find(&smooth, "inv_camera_eye");
        assert!(eye.pass && eye.value.abs() < 1e-3, "{eye:?}");
        assert!(find(&smooth, "inv_camera_turn").pass);
        assert!(find(&smooth, "inv_root_continuity").pass);

        let snapped = score("test", &followed(2.0));
        let eye = find(&snapped, "inv_camera_eye");
        assert!(!eye.pass && eye.value > 100.0, "{eye:?}");
    }

    #[test]
    fn a_scripted_view_is_a_declared_cut() {
        // `a-walk` moves its camera to a view at 4 s.
        let mut t = followed(0.0);
        for r in &mut t.records {
            if let Some(c) = r.camera.as_mut() {
                c.eye += Vec3::Y * if r.t >= 4.0 - 0.5 / HZ { 1.0 } else { 0.0 };
            }
        }
        for r in &mut t.records {
            r.t += 3.0;
        }
        assert!(find(&score("a-walk", &t), "inv_camera_eye").pass);
    }

    #[test]
    fn every_check_is_scored_by_some_lab_scene() {
        // A rest skeleton, sampled the way a capture run samples it.
        let mut world = World::new();
        world.insert_resource(Time::<()>::default());
        world.init_resource::<crate::input::CatInput>();
        world.init_resource::<Recorder>();
        world.init_resource::<avian3d::collider_tree::ColliderTrees>();
        let cat = world.spawn((crate::cat::Cat, Transform::default())).id();
        crate::cat::skeleton::spawn_skeleton(&mut world.commands(), cat);
        world.flush();
        world
            .resource_mut::<Recorder>()
            .start("a", "lab", 60.0, 60.0, 0.0);
        record_step(&mut world, RecordKind::Frame);
        let rest = world.resource_mut::<Recorder>().stop().unwrap().records[0].clone();

        let standing: Vec<Record> = (0..60)
            .map(|i| {
                let mut r = Record {
                    t: i as f32 / 60.0,
                    state: "Idle".into(),
                    ..rest.clone()
                };
                for (leg, ..) in LEGS {
                    r.paws.insert(
                        leg.into(),
                        PawRecord {
                            height_m: Some(0.0),
                            ..default()
                        },
                    );
                }
                r
            })
            .collect();
        let t = telemetry(standing);
        let scored: BTreeSet<String> = lab_scenes()
            .iter()
            .flat_map(|s| score(&s.name, &t))
            .map(|m| m.id)
            .collect();
        let mut scored = scored;
        scored.extend(track_gait(&tracked(1.0, 0.0)).into_iter().map(|m| m.id));
        for check in &CatReference::get().checks {
            let skipped = NOT_SCORED.iter().any(|(id, _)| *id == check.id);
            assert!(
                scored.contains(&check.id) != skipped,
                "`{}` scored: {}, in NOT_SCORED: {skipped}",
                check.id,
                scored.contains(&check.id)
            );
        }
    }

    /// A trot-like sampled run, 6 s at 240 Hz: commanded f 2.5 Hz, duty 0.45, LF/RF/LH/RH phases from
    /// `TROT`, v* 1.5 m/s. The body measures `rate` times that frequency, `duty_shift` more duty, and 1.5 m/s.
    fn tracked(rate: f64, duty_shift: f64) -> Vec<GaitSample> {
        tracked_with(rate, duty_shift, TROT, 1.5)
    }

    fn tracked_with(rate: f64, duty_shift: f64, phase: [f32; 4], measured: f64) -> Vec<GaitSample> {
        let (f, duty) = (2.5, 0.45);
        (0..1440)
            .map(|i| {
                let t = i as f32 / 240.0;
                let cycle = f64::from(t) * f * rate;
                GaitSample {
                    t,
                    phase: TROT.map(f64::from),
                    duty: [duty, duty],
                    frequency_hz: f,
                    speed_mps: 1.5,
                    graph: "trot".into(),
                    load_wait_s: [0.0; 4],
                    contact: std::array::from_fn(|leg| {
                        (cycle - f64::from(phase[leg]) + 1.0).fract() < duty + duty_shift
                    }),
                    measured_speed_mps: measured,
                }
            })
            .collect()
    }

    /// The records a rhythm source and the physics would write for `samples`.
    fn records_of(samples: &[GaitSample]) -> Vec<Record> {
        samples
            .iter()
            .map(|s| {
                let mut r = record(s.t, "Physcat");
                r.body = Some(BodyRecord {
                    velocity: Vec3::new(s.measured_speed_mps as f32, 0.0, 0.0),
                    ..default()
                });
                for ((name, ..), contact) in LEGS.iter().zip(s.contact) {
                    r.paws.insert(
                        (*name).into(),
                        PawRecord {
                            in_contact: Some(contact),
                            ..default()
                        },
                    );
                }
                r.gait = Some(GaitRecord {
                    touchdown_phase: s.phase,
                    duty: s.duty,
                    frequency_hz: s.frequency_hz,
                    speed_mps: s.speed_mps,
                    graph: s.graph.clone(),
                    load_wait_s: s.load_wait_s,
                });
                r
            })
            .collect()
    }

    #[test]
    fn records_score_the_same_as_the_samples_they_carry() {
        let samples = tracked(1.0, 0.0);
        let records = records_of(&samples);
        let refs: Vec<&Record> = records.iter().collect();
        assert_eq!(track_records(&refs), track_gait(&samples));
        let mut slow = records_of(&tracked(1.08, 0.0));
        let refs: Vec<&Record> = slow.iter().collect();
        assert!(!find(&track_records(&refs), "gait_track_f").pass);
        // Without a measured paw contact there is nothing to score.
        slow[0].paws.get_mut("LF").unwrap().in_contact = None;
        let refs: Vec<&Record> = slow.iter().collect();
        assert!(track_records(&refs).is_empty());
    }

    #[test]
    fn a_short_physcat_run_records_the_physics_contact_of_every_paw() {
        use crate::physcat::{gains, run, scene};
        let mut stand = scene("p-stand");
        stand.seconds = 0.5;
        let telemetry = run(&stand, gains(), true).telemetry.expect("record");
        assert!(!telemetry.records.is_empty());
        let last = telemetry.records.last().unwrap();
        for (name, ..) in LEGS {
            assert!(last.paws[name].in_contact.is_some(), "{name}");
        }
        // A quiet stand has all four paws down, and no rhythm commands anything.
        assert!(
            LEGS.iter()
                .all(|(n, ..)| last.paws[*n].in_contact == Some(true))
        );
        assert!(last.gait.is_none() && GaitSample::from_record(last).is_none());
    }

    #[test]
    fn a_body_on_its_commanded_rhythm_passes_every_tracking_check() {
        let metrics = track_gait(&tracked(1.0, 0.0));
        assert_eq!(metrics.len(), 4);
        for m in &metrics {
            assert!(m.pass, "{} = {}", m.id, m.value);
        }
        assert!(find(&metrics, "gait_track_f").value < 0.01);
    }

    #[test]
    fn each_tracking_check_fails_on_its_own_error() {
        let fails = |samples: Vec<GaitSample>, id: &str| {
            let metrics = track_gait(&samples);
            let m = find(&metrics, id);
            assert!(!m.pass, "{id} = {}", m.value);
            assert_eq!(metrics.iter().filter(|m| !m.pass).count(), 1, "{metrics:?}");
        };
        fails(tracked(1.08, 0.0), "gait_track_f");
        fails(tracked(1.0, 0.07), "gait_track_duty");
        fails(
            tracked_with(1.0, 0.0, [0.52, 0.02, 0.0, 0.58], 1.5),
            "gait_track_phase",
        );
        fails(tracked_with(1.0, 0.0, TROT, 1.2), "speed_track");
    }

    #[test]
    fn a_window_without_a_stride_fails_tracking() {
        let metrics = track_gait(&tracked(1.0, 0.0)[..40]);
        assert!(
            ["gait_track_f", "gait_track_duty", "gait_track_phase"]
                .iter()
                .all(|id| !find(&metrics, id).pass)
        );
    }

    #[test]
    fn a_leg_that_never_lands_fails_phase_tracking() {
        let mut samples = tracked(1.0, 0.0);
        for s in &mut samples {
            s.contact[0] = false;
        }
        let metrics = track_gait(&samples);
        assert!(!find(&metrics, "gait_track_phase").pass);
        assert!(!find(&metrics, "gait_track_duty").pass);
    }

    #[test]
    fn tracking_scopes_by_the_measured_speed_like_any_gait_check() {
        // The tracking checks name no span today; a scoped check reports outside, never pass.
        let c = CatReference::get().check("gait_track_f");
        assert!(c.covers_speed(1.5) && c.speed_spans_mps.is_empty());
        let m = checked_at_speed("gallop_duty", 0.35, "cycle", Some(3.0));
        assert_eq!(m.status, Status::OutsideSourcedSpeedSpan);
        assert!(!m.pass);
    }

    #[test]
    fn the_label_ignores_the_commanded_gait() {
        // Records say trot (state and sprint input) while the paws walk: the label is walk.
        let mut records = walk(LATERAL_SEQUENCE, 0.65, 0.0);
        for r in &mut records {
            r.state = "Trot".into();
            r.input.sprint = true;
        }
        let labels = labels_of(&records);
        assert!(labels.len() >= 6);
        assert!(labels.iter().all(|l| *l == Some(Gait::Walk)), "{labels:?}");
    }

    #[test]
    fn a_bent_spine_is_upright_and_a_pitched_trunk_is_not() {
        let rest = rest_root_space();
        let pitch = |front: f32, rear: f32| {
            let mut map = skeleton(&rest, Vec3::ZERO, Quat::IDENTITY);
            for (girdle, deg) in [("fore_girdle", front), ("hind_girdle", rear)] {
                let (bone, _) = bone_of(girdle, Side::Left).unwrap();
                let pose = map.get_mut(bone).unwrap();
                pose.rotation = Quat::from_rotation_x(deg.to_radians()) * pose.rotation;
            }
            let transforms = skeleton_map(&Record {
                bones: map,
                ..record(0.0, "Gallop")
            });
            let sk = Skeleton(&transforms);
            (trunk_upright(&sk), upright(&sk, true), upright(&sk, false))
        };
        assert_eq!(pitch(0.0, 0.0), (Some(true), Some(true), Some(true)));
        // Halves 40 degrees apart: each half alone is past `UPRIGHT_DEG`, the whole trunk is not.
        assert_eq!(pitch(40.0, -40.0), (Some(true), Some(false), Some(false)));
        // The whole trunk pitched past it is a fall.
        assert_eq!(pitch(40.0, 40.0).0, Some(false));
    }

    #[test]
    fn a_hovering_stand_fails() {
        let records: Vec<Record> = (0..60)
            .map(|i| {
                let mut r = record(i as f32 / 60.0, "Crouch");
                for (leg, ..) in LEGS {
                    r.paws.insert(
                        leg.into(),
                        PawRecord {
                            contact: Vec3::Y * 0.2,
                            height_m: Some(0.2),
                            ..default()
                        },
                    );
                }
                r
            })
            .collect();
        let metrics = score("test", &telemetry(records));
        assert!(!find(&metrics, "inv_no_hover").pass);
        assert!(!find(&metrics, "inv_paw_planted").pass);
    }

    /// Prints the scored table of a recorded run: `CATSIM_TELEMETRY=<file> cargo test -- --ignored`.
    #[test]
    #[ignore = "reads a telemetry file named by CATSIM_TELEMETRY"]
    fn score_a_telemetry_file() {
        let path = std::env::var("CATSIM_TELEMETRY").expect("CATSIM_TELEMETRY is set");
        let t = Telemetry::read(std::path::Path::new(&path)).unwrap();
        println!("{}", table(&score(&t.scene, &t)));
    }
}
