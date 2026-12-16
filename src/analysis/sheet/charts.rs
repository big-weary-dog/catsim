//! What a sheet charts, as plain data: `charts(scene, telemetry)` picks the charts for the scene and fills
//! them from the telemetry and the scene's scored metrics (for their bands), measuring strides and contact with `metrics` so the charts show what the
//! metric table scores.

use bevy::math::Vec3;
use plotters::style::RGBColor;

use crate::analysis::metrics::{
    self, BELOW_BOUND_M, CAMERA_EYE_BOUND_MPS, CURVE_BAND_DEG, Footfalls, Gait, Metric,
    SLIP_BOUND_M, UPRIGHT_DEG,
};
use crate::reference::CatReference;
use crate::telemetry::joints::{FORE_ANGLES, HIND_ANGLES, LEGS, Side, Skeleton};
use crate::telemetry::record::{Record, RecordKind, Telemetry};

/// The cat's own lines and bands.
pub const CAT: RGBColor = RGBColor(31, 100, 200);
/// Reference lines and bands.
pub const REFERENCE: RGBColor = RGBColor(40, 150, 70);
/// Limits and bounds (never red: red marks failures in the table).
pub const BOUND: RGBColor = RGBColor(230, 140, 0);
/// One colour per leg, in `LEGS` order.
pub const LEG_COLORS: [RGBColor; 4] = [
    RGBColor(31, 100, 200),
    RGBColor(120, 170, 235),
    RGBColor(120, 60, 160),
    RGBColor(190, 140, 220),
];
const GREY: RGBColor = RGBColor(110, 110, 110);

/// Stride phase samples, percent.
const PCT_STEP: usize = 2;
/// Shown range of the vertical acceleration trace, m/s² (contacts spike far past it).
const ACCEL_RANGE: (f64, f64) = (-10.0, 30.0);

/// A line; NaN values break it.
#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    pub label: String,
    pub color: RGBColor,
    pub points: Vec<(f64, f64)>,
    pub dashed: bool,
}

/// A shaded band between two lines over the same x values.
#[derive(Debug, Clone, PartialEq)]
pub struct Band {
    pub label: String,
    pub color: RGBColor,
    /// (x, low, high).
    pub points: Vec<(f64, f64, f64)>,
}

/// One row of bars: spans of x, solid or (for the reference) hatched.
#[derive(Debug, Clone, PartialEq)]
pub struct BarRow {
    pub label: String,
    pub color: RGBColor,
    pub spans: Vec<(f64, f64)>,
    pub hatched: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Plot {
    Lines {
        bands: Vec<Band>,
        series: Vec<Series>,
        /// A fixed y range instead of one fitted to the data.
        y_range: Option<(f64, f64)>,
    },
    /// Rows top to bottom over `x_range`, with a vertical line at `marker`.
    Bars {
        rows: Vec<BarRow>,
        x_range: (f64, f64),
        marker: Option<f64>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chart {
    pub title: String,
    pub x_label: &'static str,
    pub y_label: &'static str,
    pub plot: Plot,
}

impl Chart {
    fn lines(title: impl Into<String>, x: &'static str, y: &'static str) -> Self {
        Self {
            title: title.into(),
            x_label: x,
            y_label: y,
            plot: Plot::Lines {
                bands: Vec::new(),
                series: Vec::new(),
                y_range: None,
            },
        }
    }

    fn series(
        mut self,
        label: impl Into<String>,
        color: RGBColor,
        points: Vec<(f64, f64)>,
    ) -> Self {
        self.push(Series {
            label: label.into(),
            color,
            points,
            dashed: false,
        });
        self
    }

    /// A dashed horizontal line at `y` across `x`.
    fn level(mut self, label: impl Into<String>, y: f64, x: (f64, f64)) -> Self {
        self.push(Series {
            label: label.into(),
            color: BOUND,
            points: vec![(x.0, y), (x.1, y)],
            dashed: true,
        });
        self
    }

    fn band(
        mut self,
        label: impl Into<String>,
        color: RGBColor,
        points: Vec<(f64, f64, f64)>,
    ) -> Self {
        if let Plot::Lines { bands, .. } = &mut self.plot {
            bands.push(Band {
                label: label.into(),
                color,
                points,
            });
        }
        self
    }

    fn y_range(mut self, range: (f64, f64)) -> Self {
        if let Plot::Lines { y_range, .. } = &mut self.plot {
            *y_range = Some(range);
        }
        self
    }

    fn push(&mut self, s: Series) {
        if let Plot::Lines { series, .. } = &mut self.plot {
            series.push(s);
        }
    }
}

/// The charts for `scene`: stride charts for a gait scene, time traces for the others, then the traces
/// every scene shares.
pub fn charts(scene: &str, t: &Telemetry, scored: &[Metric]) -> Vec<Chart> {
    let frames = metrics::by_kind(t, RecordKind::Frame);
    let fixed = metrics::by_kind(t, RecordKind::Fixed);
    let span = match (frames.first(), frames.last()) {
        (Some(a), Some(b)) => (f64::from(a.t), f64::from(b.t).max(f64::from(a.t) + 1e-3)),
        _ => (0.0, 1.0),
    };
    let mut out = match metrics::gait_state(scene) {
        Some(state) => {
            let window = metrics::gait_window(&frames, state);
            let ff = metrics::footfalls(&window);
            let mut out = joint_charts(scene, &window, &ff);
            let gait = match scene {
                "a-trot" => Gait::Trot,
                "a-gallop" => Gait::Gallop,
                _ => Gait::Walk,
            };
            out.push(footfall_chart(gait, &ff));
            out
        }
        None => vec![
            speed_chart(scored, &fixed, span),
            accel_chart(scored, &fixed, span),
            contact_chart(&frames, span),
            righting_chart(&frames, span),
        ],
    };
    out.push(height_chart(&frames));
    out.push(slip_chart(&frames, span));
    out.push(penetration_chart(&frames, span));
    out.push(camera_distance_chart(&frames));
    out.push(eye_speed_chart(&frames));
    out
}

fn mean_sd(values: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = values.clone().count() as f64;
    let mean = values.clone().sum::<f64>() / n;
    let var = values.map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt())
}

/// Each limb joint against its leg's stride phase: the cat's mean and ±1 SD over strides of both sides,
/// over `gaits.walk.joint_curves` ±`CURVE_BAND_DEG` in a walk, or the joint's passive range otherwise.
fn joint_charts(scene: &str, window: &[&Record], ff: &Footfalls) -> Vec<Chart> {
    let reference = CatReference::get();
    let pct: Vec<f64> = (0..=100).step_by(PCT_STEP).map(|p| p as f64).collect();
    let limbs = [("fore", [0, 1], FORE_ANGLES), ("hind", [2, 3], HIND_ANGLES)];
    let mut out = Vec::new();
    for (limb, legs, angles) in limbs {
        for angle in angles {
            let joint = angle.name;
            let curves: Vec<Vec<f64>> = legs
                .iter()
                .flat_map(|leg| metrics::stride_curves(window, ff, *leg, joint, &pct))
                .collect();
            let mut chart = Chart::lines(
                format!("{limb} {joint} ({} strides)", curves.len()),
                "stride phase, % from own touchdown",
                "angle, deg",
            );
            let walk_curve = (scene == "a-walk")
                .then(|| {
                    metrics::walk_curves(reference)
                        .into_iter()
                        .find(|(name, ..)| *name == joint)
                })
                .flatten();
            if let Some((_, curve, _)) = walk_curve {
                let band = curve
                    .pct
                    .iter()
                    .zip(&curve.deg)
                    .map(|(p, d)| (*p, d - CURVE_BAND_DEG, d + CURVE_BAND_DEG))
                    .collect();
                let line = curve
                    .pct
                    .iter()
                    .copied()
                    .zip(curve.deg.iter().copied())
                    .collect();
                chart = chart
                    .band(format!("reference ±{CURVE_BAND_DEG}°"), REFERENCE, band)
                    .series("reference", REFERENCE, line);
            } else if let Some((_, rom)) = metrics::rom_limits(reference)
                .into_iter()
                .find(|(name, _)| *name == joint)
            {
                chart = chart
                    .level("passive range", rom.flexion_deg, (0.0, 100.0))
                    .level("", rom.extension_deg, (0.0, 100.0));
            }
            if !curves.is_empty() {
                let stats: Vec<(f64, f64)> = (0..pct.len())
                    .map(|k| mean_sd(curves.iter().map(|c| c[k])))
                    .collect();
                let band = pct
                    .iter()
                    .zip(&stats)
                    .map(|(p, (m, sd))| (*p, m - sd, m + sd))
                    .collect();
                let line = pct.iter().zip(&stats).map(|(p, (m, _))| (*p, *m)).collect();
                chart = chart
                    .band("cat ±1 SD", CAT, band)
                    .series("cat mean", CAT, line);
            }
            out.push(chart);
        }
    }
    out
}

/// The reference footfalls of `gait`: its `gaits.*` key, touchdown phases in `LEGS` order (LH = 0, as
/// recorded) and the middle of its duty-factor range. A gallop is the rotary one; a prowl, the walk.
pub fn reference_footfalls(gait: Gait) -> (&'static str, [f64; 4], f64) {
    let reference = CatReference::get();
    let gaits = &reference.gaits;
    let (key, p) = match gait {
        Gait::Walk | Gait::Prowl => ("walk", &gaits.walk.footfall_phase),
        Gait::Trot => ("trot", &gaits.trot.footfall_phase),
        Gait::Pace => ("pace", &gaits.pace.footfall_phase),
        Gait::HalfBound => ("half_bound", &gaits.half_bound.footfall_phase),
        Gait::Gallop => ("gallop_rotary", &gaits.gallop_rotary.footfall_phase),
    };
    let (lo, hi) = reference.range(&format!("gaits.{key}.duty_factor"));
    (key, [p.lf, p.rf, p.lh, p.rh], (lo + hi) / 2.0)
}

/// Stance of each paw over the stride (LH touchdown = 0), the cat's mean bar above the reference's
/// (`reference_footfalls`), hatched.
pub fn footfall_chart(gait: Gait, ff: &Footfalls) -> Chart {
    let (key, ref_phase, ref_duty) = reference_footfalls(gait);
    let wrap = |on: f64, duty: f64| -> Vec<(f64, f64)> {
        if on.is_nan() || duty.is_nan() {
            return Vec::new();
        }
        let on = on.rem_euclid(1.0);
        let off = on + duty.clamp(0.0, 1.0);
        if off <= 1.0 {
            vec![(on, off)]
        } else {
            vec![(on, 1.0), (0.0, off - 1.0)]
        }
    };
    let mut rows = Vec::new();
    for (leg, (name, ..)) in LEGS.iter().enumerate() {
        rows.push(BarRow {
            label: format!("{name} cat"),
            color: CAT,
            spans: wrap(ff.phase[leg], ff.duty[leg]),
            hatched: false,
        });
        rows.push(BarRow {
            label: format!("{name} ref"),
            color: REFERENCE,
            spans: wrap(ref_phase[leg], ref_duty),
            hatched: true,
        });
    }
    Chart {
        title: format!(
            "footfalls ({} strides; ref gaits.{key}, duty {ref_duty:.2})",
            ff.strides.len()
        ),
        x_label: "stride phase (LH touchdown = 0)",
        y_label: "",
        plot: Plot::Bars {
            rows,
            x_range: (0.0, 1.0),
            marker: None,
        },
    }
}

fn trace(records: &[&Record], f: impl Fn(&Record) -> Option<f32>) -> Vec<(f64, f64)> {
    records
        .iter()
        .map(|r| (f64::from(r.t), f(r).map_or(f64::NAN, f64::from)))
        .collect()
}

fn withers(r: &Record) -> Option<Vec3> {
    let map = metrics::skeleton_map(r);
    let sk = Skeleton(&map);
    Some((sk.point("scapula_top", Side::Left)? + sk.point("scapula_top", Side::Right)?) / 2.0)
}

fn height_chart(frames: &[&Record]) -> Chart {
    Chart::lines(
        "pelvis, withers, head and centre of mass",
        "time, s",
        "height (world y), m",
    )
    .series(
        "pelvis",
        CAT,
        trace(frames, |r| Some(r.bones.get("pelvis")?.at.y)),
    )
    .series(
        "withers",
        LEG_COLORS[1],
        trace(frames, |r| Some(withers(r)?.y)),
    )
    .series(
        "head",
        LEG_COLORS[2],
        trace(frames, |r| Some(r.bones.get("head")?.at.y)),
    )
    .series(
        "centre of mass",
        REFERENCE,
        trace(frames, |r| Some(r.centre_of_mass?.y)),
    )
}

/// Each paw's horizontal distance from where it touched down, through each stance (`metrics::footfalls`).
fn slip_chart(frames: &[&Record], span: (f64, f64)) -> Chart {
    let ff = metrics::footfalls(frames);
    let mut chart = Chart::lines("paw slip in stance", "time, s", "from touchdown, m");
    for (leg, (name, ..)) in LEGS.iter().enumerate() {
        let mut points = Vec::new();
        for st in &ff.stances[leg] {
            let end = st.off.unwrap_or(frames.len());
            let Some(start) = frames[st.on].paws.get(*name).map(|p| p.contact) else {
                continue;
            };
            for r in &frames[st.on..end] {
                if let Some(p) = r.paws.get(*name) {
                    let d = (p.contact - start).with_y(0.0).length();
                    points.push((f64::from(r.t), f64::from(d)));
                }
            }
            points.push((f64::NAN, f64::NAN));
        }
        chart = chart.series(*name, LEG_COLORS[leg], points);
    }
    chart.level("bound", SLIP_BOUND_M, span)
}

fn penetration_chart(frames: &[&Record], span: (f64, f64)) -> Chart {
    let lowest_paw = |r: &Record| {
        r.paws
            .values()
            .filter_map(|p| p.height_m)
            .min_by(f32::total_cmp)
    };
    Chart::lines("penetration", "time, s", "above ground, m")
        .series("lowest paw", CAT, trace(frames, lowest_paw))
        .series(
            "trunk lowest",
            LEG_COLORS[2],
            trace(frames, |r| r.trunk?.height_m),
        )
        .level("deepest allowed", -BELOW_BOUND_M, span)
        .y_range((-0.05, 0.15))
}

fn camera_distance_chart(frames: &[&Record]) -> Chart {
    Chart::lines("camera distance", "time, s", "eye to cat, m").series(
        "distance",
        CAT,
        trace(frames, |r| Some(r.camera?.distance_m)),
    )
}

/// Eye speed per frame against the cat's speed plus `CAMERA_EYE_BOUND_MPS`, up to twice the highest bound
/// (a declared cut jumps the eye far past it).
fn eye_speed_chart(frames: &[&Record]) -> Chart {
    let speed = |r: &Record| r.body.map_or(0.0, |b| f64::from(b.velocity.length()));
    let mut eye = Vec::new();
    let mut bound = Vec::new();
    for w in frames.windows(2) {
        let t = f64::from(w[1].t);
        let dt = w[1].t - w[0].t;
        let v = match (w[0].camera, w[1].camera) {
            (Some(a), Some(b)) if dt > 0.0 => f64::from(a.eye.distance(b.eye) / dt),
            _ => f64::NAN,
        };
        eye.push((t, v));
        bound.push((t, speed(w[0]).max(speed(w[1])) + CAMERA_EYE_BOUND_MPS));
    }
    let top = bound
        .iter()
        .map(|p| p.1)
        .fold(CAMERA_EYE_BOUND_MPS, f64::max);
    let mut chart = Chart::lines("camera eye speed (cuts run off the top)", "time, s", "m/s")
        .series("eye", CAT, eye)
        .series(
            "cat",
            GREY,
            trace(frames, |r| Some(r.body?.velocity.length())),
        );
    chart.push(Series {
        label: "bound (cat + margin)".into(),
        color: BOUND,
        points: bound,
        dashed: true,
    });
    chart.y_range((0.0, 2.0 * top))
}

/// The band of a scored metric, if the scene scores it.
fn check_band(scored: &[Metric], id: &str) -> Option<(f64, f64)> {
    scored.iter().find(|m| m.id == id).map(|m| (m.min, m.max))
}

/// Body speed and vertical velocity, per fixed step: take-off speed.
fn speed_chart(scored: &[Metric], fixed: &[&Record], span: (f64, f64)) -> Chart {
    let mut chart = Chart::lines("body speed (take-off)", "time, s", "m/s")
        .series(
            "speed",
            CAT,
            trace(fixed, |r| Some(r.body?.velocity.length())),
        )
        .series(
            "vertical",
            LEG_COLORS[2],
            trace(fixed, |r| Some(r.body?.velocity.y)),
        );
    if let Some((lo, hi)) = check_band(scored, "jump_takeoff_speed") {
        chart = chart.level("take-off band", lo, span).level("", hi, span);
    }
    chart
}

/// Downward acceleration of the body per fixed step: flight is gravity.
fn accel_chart(scored: &[Metric], fixed: &[&Record], span: (f64, f64)) -> Chart {
    let points = fixed
        .windows(2)
        .map(|w| {
            let dt = w[1].t - w[0].t;
            let a = match (w[0].body, w[1].body) {
                (Some(a), Some(b)) if dt > 0.0 => f64::from(-(b.velocity.y - a.velocity.y) / dt),
                _ => f64::NAN,
            };
            (f64::from(w[1].t), a)
        })
        .collect();
    let mut chart = Chart::lines("flight acceleration", "time, s", "down, m/s²")
        .series("body", CAT, points)
        .y_range(ACCEL_RANGE);
    chart = match check_band(scored, "jump_gravity") {
        Some((lo, hi)) => chart.level("gravity band", lo, span).level("", hi, span),
        None => chart.level("g", 9.81, span),
    };
    chart
}

/// When each paw is down (`metrics::footfalls`), fore above hind.
fn contact_chart(frames: &[&Record], span: (f64, f64)) -> Chart {
    let ff = metrics::footfalls(frames);
    let end = span.1;
    let rows = LEGS
        .iter()
        .enumerate()
        .map(|(leg, (name, ..))| BarRow {
            label: (*name).into(),
            color: LEG_COLORS[leg],
            spans: ff.stances[leg]
                .iter()
                .map(|s| (f64::from(s.t_on), s.t_off.map_or(end, f64::from)))
                .collect(),
            hatched: false,
        })
        .collect();
    Chart {
        title: "paw contact (fore and hind)".into(),
        x_label: "time, s",
        y_label: "",
        plot: Plot::Bars {
            rows,
            x_range: span,
            marker: None,
        },
    }
}

/// Front and rear trunk halves' tilt from upright.
fn righting_chart(frames: &[&Record], span: (f64, f64)) -> Chart {
    let tilt = |front: bool| {
        trace(frames, move |r| {
            let map = metrics::skeleton_map(r);
            let up = metrics::trunk_up(&Skeleton(&map), front)?;
            Some(up.y.clamp(-1.0, 1.0).acos().to_degrees())
        })
    };
    Chart::lines("righting: trunk tilt from upright", "time, s", "deg")
        .series("front half", CAT, tilt(true))
        .series("rear half", LEG_COLORS[2], tilt(false))
        .level("upright", f64::from(UPRIGHT_DEG), span)
        .y_range((0.0, 180.0))
}
