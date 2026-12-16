//! Clips of a recording (design §9, `physcat::clips` picks them): each a run of records with the gait its
//! strides were labelled, drawn without a renderer.
//!
//! - `frame`: one moment, a side-view stick figure of the skeleton over the clip's footfall strip (the
//!   cat's stances solid, the reference's for the clip's gait hatched, laid on the cat's own strides) with
//!   a cursor at the moment. The view follows the root and looks at the cat's right side, the far legs
//!   paler; ground ticks every `TICK_M` show it move.
//! - `write_page`: `<scene>-clips.png`, a sheet (`draw`) with a still from each clip, each labelled
//!   clip's stride footfall chart against its reference, and `score_gait` over each labelled clip.

use std::path::Path;

use bevy::math::Vec3;
use plotters::prelude::*;

use super::charts::{
    BarRow, CAT, Chart, LEG_COLORS, Plot, REFERENCE, footfall_chart, reference_footfalls,
};
use super::draw::{self, Area, Frame, TEXT, err, font};
use crate::analysis::metrics::{self, Footfalls, Gait, Metric};
use crate::cat::skeleton::BONES;
use crate::telemetry::joints::LEGS;
use crate::telemetry::record::{Record, Telemetry};

/// A clip's frame size, px.
pub const FRAME_W: u32 = 960;
pub const FRAME_H: u32 = 720;
/// The stick figure's share of the frame's height; the footfall strip has the rest.
const FIGURE_SHARE: f32 = 0.55;
/// The view: metres behind and ahead of the root, and below the ground line.
const BEHIND_M: f32 = 0.5;
const AHEAD_M: f32 = 0.7;
const BELOW_M: f32 = 0.04;
/// Ground tick spacing, m.
const TICK_M: f32 = 0.1;
const GROUND: RGBColor = RGBColor(150, 150, 150);
const FAR: RGBColor = RGBColor(170, 170, 170);
const NEAR: RGBColor = RGBColor(25, 25, 25);

/// A run of records and the gait its strides were labelled (`None`: not a labelled gait).
pub struct Clip<'a> {
    pub name: String,
    pub gait: Option<Gait>,
    pub records: Vec<&'a Record>,
}

impl Clip<'_> {
    /// The direction the cat faces over the clip: its root's mean horizontal heading.
    fn forward(&self) -> Vec3 {
        let sum: Vec3 = self
            .records
            .iter()
            .map(|r| {
                (r.root.rotation * Vec3::NEG_Z)
                    .with_y(0.0)
                    .normalize_or_zero()
            })
            .sum();
        sum.try_normalize().unwrap_or(Vec3::NEG_Z)
    }

    fn span(&self) -> (f64, f64) {
        match (self.records.first(), self.records.last()) {
            (Some(a), Some(b)) => (f64::from(a.t), f64::from(b.t).max(f64::from(a.t) + 1e-3)),
            _ => (0.0, 1.0),
        }
    }
}

/// The clip's moment `i` (an index into its records), `w` × `h` px.
pub fn frame(
    scene: &str,
    clip: &Clip,
    ff: &Footfalls,
    i: usize,
    w: u32,
    h: u32,
) -> Result<Frame, String> {
    draw::register();
    let mut rgb = vec![255u8; (w * h * 3) as usize];
    {
        let root = BitMapBackend::with_buffer(&mut rgb, (w, h)).into_drawing_area();
        let split = (h as f32 * FIGURE_SHARE) as u32;
        let (figure, strip) = root.split_vertically(split);
        stick_figure(&figure, clip, ff, i)?;
        draw::draw_chart(&strip, &strip_chart(clip, ff, i))?;
        let r = clip.records[i];
        let speed = r
            .body
            .as_ref()
            .map_or(f32::NAN, |b| b.velocity.with_y(0.0).length());
        root.draw(&Text::new(
            format!("{scene} · {} · {:.2} s · {speed:.2} m/s", clip.name, r.t),
            (16, 12),
            font(28, TEXT),
        ))
        .map_err(err)?;
        root.present().map_err(err)?;
    }
    Ok(Frame {
        width: w,
        height: h,
        rgb,
        label: String::new(),
    })
}

/// The skeleton seen from the cat's right, each bone a line to its parent; far legs pale, paws in stance
/// filled.
fn stick_figure(area: &Area, clip: &Clip, ff: &Footfalls, i: usize) -> Result<(), String> {
    let (w, h) = area.dim_in_pixel();
    let scale = w as f32 / (BEHIND_M + AHEAD_M);
    let r = clip.records[i];
    let forward = clip.forward();
    let centre = r.root.at;
    let px = |x: f32, y: f32| -> (i32, i32) {
        (
            ((x + BEHIND_M) * scale) as i32,
            (h as f32 - (y + BELOW_M) * scale) as i32,
        )
    };
    let project = |p: Vec3| px((p - centre).dot(forward), p.y);
    // The ground, with ticks fixed in the world.
    let ground_y = px(0.0, 0.0).1;
    area.draw(&PathElement::new(
        vec![(0, ground_y), (w as i32, ground_y)],
        GROUND.stroke_width(2),
    ))
    .map_err(err)?;
    let along = centre.dot(forward);
    let first = ((along - BEHIND_M) / TICK_M).ceil() as i32;
    let last = ((along + AHEAD_M) / TICK_M).floor() as i32;
    for k in first..=last {
        let x = px(k as f32 * TICK_M - along, 0.0).0;
        area.draw(&PathElement::new(
            vec![(x, ground_y), (x, ground_y + 10)],
            GROUND.stroke_width(2),
        ))
        .map_err(err)?;
    }
    // Far side first, so the near side draws over it.
    for far in [true, false] {
        let color = if far { FAR } else { NEAR };
        for def in BONES.iter() {
            let Some(parent) = def.parent else { continue };
            if def.name.ends_with("_l") != far {
                continue;
            }
            let (Some(a), Some(b)) = (r.bones.get(def.name), r.bones.get(parent)) else {
                continue;
            };
            area.draw(&PathElement::new(
                vec![project(b.at), project(a.at)],
                color.stroke_width(if far { 3 } else { 4 }),
            ))
            .map_err(err)?;
        }
    }
    for (leg, (name, ..)) in LEGS.iter().enumerate() {
        let Some(paw) = r.paws.get(*name) else {
            continue;
        };
        let down = ff.stances[leg]
            .iter()
            .any(|s| s.on <= i && s.off.is_none_or(|off| i < off));
        let style = if down {
            LEG_COLORS[leg].filled()
        } else {
            LEG_COLORS[leg].stroke_width(2)
        };
        area.draw(&Circle::new(project(paw.contact), 7, style))
            .map_err(err)?;
    }
    Ok(())
}

/// Each paw's stances over the clip's time, the reference's for its gait hatched under them, and a cursor
/// at moment `i`.
fn strip_chart(clip: &Clip, ff: &Footfalls, i: usize) -> Chart {
    let span = clip.span();
    let reference = clip.gait.map(reference_footfalls);
    let mut rows = Vec::new();
    for (leg, (name, ..)) in LEGS.iter().enumerate() {
        rows.push(BarRow {
            label: format!("{name} cat"),
            color: CAT,
            spans: ff.stances[leg]
                .iter()
                .map(|s| (f64::from(s.t_on), s.t_off.map_or(span.1, f64::from)))
                .collect(),
            hatched: false,
        });
        if let Some((_, phase, duty)) = reference {
            rows.push(BarRow {
                label: format!("{name} ref"),
                color: REFERENCE,
                spans: ff
                    .strides
                    .iter()
                    .map(|s| {
                        let (t0, period) = (f64::from(s.t0), f64::from(s.t1 - s.t0));
                        let on = t0 + phase[leg].rem_euclid(1.0) * period;
                        (on, (on + duty * period).min(span.1))
                    })
                    .collect(),
                hatched: true,
            });
        }
    }
    let title = match reference {
        Some((key, _, duty)) => {
            format!("cat solid, ref gaits.{key} hatched (duty {duty:.2})")
        }
        None => "footfalls (no gait label)".into(),
    };
    Chart {
        title,
        x_label: "time, s",
        y_label: "",
        plot: Plot::Bars {
            rows,
            x_range: span,
            marker: Some(f64::from(clip.records[i].t)),
        },
    }
}

/// Writes `<scene>-clips.png` at `path`: a still from the middle of each clip (up to `draw::MAX_FRAMES`),
/// each labelled clip's stride footfalls against its reference, and `score_gait` over it.
pub fn write_page(path: &Path, telemetry: &Telemetry, clips: &[Clip]) -> Result<(), String> {
    let footfalls: Vec<Footfalls> = clips
        .iter()
        .map(|c| metrics::footfalls(&c.records))
        .collect();
    let mut charts = Vec::new();
    let mut scored: Vec<Metric> = Vec::new();
    for (clip, ff) in clips.iter().zip(&footfalls) {
        let Some(gait) = clip.gait else { continue };
        let mut chart = footfall_chart(gait, ff);
        chart.title = format!("{}: {}", clip.name, chart.title);
        charts.push(chart);
        scored.extend(metrics::score_gait(gait, &clip.records, &[]));
    }
    let stills = clips.len().min(draw::MAX_FRAMES);
    let layout = draw::Layout::new(stills, (FRAME_W, FRAME_H), charts.len(), scored.len());
    let frames = clips
        .iter()
        .zip(&footfalls)
        .zip(&layout.frames)
        .map(|((clip, ff), rect)| {
            frame(
                &telemetry.scene,
                clip,
                ff,
                clip.records.len() / 2,
                rect.w,
                rect.h,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;
    let sheet = draw::Sheet {
        title: format!(
            "{} clips · {} · physics {:.0} Hz",
            telemetry.scene, telemetry.course, telemetry.fixed_hz
        ),
        frames: &frames,
        charts: &charts,
        metrics: &scored,
    };
    let rgb = draw::draw(&sheet, &layout)?;
    super::save_rgb(path, layout.width, layout.height, rgb)
}

/// Saves a clip frame as a PNG.
pub fn save_frame(path: &Path, frame: &Frame) -> Result<(), String> {
    super::save_rgb(path, frame.width, frame.height, frame.rgb.clone())
}

/// The size of the PNG at `path`, px.
#[cfg(test)]
pub fn png_size(path: &Path) -> Result<(u32, u32), String> {
    super::read_png(path).map(|i| (i.width(), i.height()))
}
