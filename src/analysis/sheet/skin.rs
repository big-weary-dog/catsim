//! The skin page of a scene: what the pose does to the skin (`shape::PosedSkin`), drawn from the telemetry
//! alone. It shows:
//! - up to four close-ups of the posed skin, side-on, each at the frame where one measure is worst: the
//!   stretch (its two rings in orange), and, when the measure is out of its bound, the faces turned
//!   inside out (red), the rings that cross (purple) and the ring that collapses most (blue);
//! - the shortest and the longest edge against rest over time, with the bound;
//! - each measure's worst value in the scene against its bound.

use std::path::Path;

use bevy::prelude::Vec3;
use plotters::prelude::*;

use super::draw::{self, Area, FAIL, PAD, ROW_H, Rect, TEXT, WIDTH, err, font, sub};
use super::proportions::equal_scale;
use crate::analysis::metrics::Metric;
use crate::analysis::shape::{BACK_CLEARANCE_M, FrameIntegrity, PosedSkin, Site};
use crate::cat::mesh::DualQuat;
use crate::reference::CatReference;
use crate::telemetry::record::Telemetry;

const HEADER_H: u32 = 96;
const PANEL_H: u32 = 460;
const CHART_H: u32 = 420;
const SKIN: RGBColor = RGBColor(244, 196, 156);
const STRETCH: RGBColor = RGBColor(235, 120, 0);
const INSIDE_OUT: RGBColor = RGBColor(210, 20, 20);
const CROSSED: RGBColor = RGBColor(130, 40, 190);
const COLLAPSED: RGBColor = RGBColor(20, 90, 220);
/// Half the width of a close-up, m.
const REACH: f32 = 0.12;

/// What a line of the chart takes from a frame.
type Pick = fn(&FrameIntegrity) -> f32;

/// One close-up: a frame, the sites to mark in a colour, and what it shows.
struct Panel {
    title: String,
    record: usize,
    focus: Site,
    marks: Vec<(Site, RGBColor)>,
    faces: bool,
}

/// Writes the skin page of `telemetry` to `path`.
pub fn write(path: &Path, telemetry: &Telemetry) -> Result<(), String> {
    let skin = PosedSkin::new();
    let frames = skin.integrity(telemetry);
    if frames.is_empty() {
        return Err("no rendered frames".into());
    }
    let bounds = Bounds::new();
    let table = table(&frames, &bounds);
    let panels = panels(&skin, &frames, &bounds);
    let n = panels.len() as u32;
    let cell = (WIDTH - (n + 1) * PAD) / n;
    let row = PAD + HEADER_H + PAD;
    let cells: Vec<Rect> = (0..n)
        .map(|i| Rect {
            x: PAD + i * (cell + PAD),
            y: row,
            w: cell,
            h: PANEL_H,
        })
        .collect();
    let chart = Rect {
        x: PAD,
        y: row + PANEL_H + PAD,
        w: WIDTH - 2 * PAD,
        h: CHART_H,
    };
    let table_rect = Rect {
        x: PAD,
        y: chart.y + CHART_H + PAD,
        w: WIDTH - 2 * PAD,
        h: ROW_H * (table.len() as u32 + 1),
    };
    let (w, h) = (WIDTH, table_rect.y + table_rect.h + PAD);
    let mut buffer = vec![255u8; (w * h * 3) as usize];
    draw::register();
    {
        let root = BitMapBackend::with_buffer(&mut buffer, (w, h)).into_drawing_area();
        let passed = table.iter().filter(|m| m.pass).count();
        root.draw(&Text::new(
            format!(
                "Skin · {} · what the pose does to the skin",
                telemetry.scene
            ),
            (PAD as i32, PAD as i32),
            font(44, TEXT),
        ))
        .map_err(err)?;
        root.draw(&Text::new(
            format!("{passed} of {} skin bounds hold", table.len()),
            (PAD as i32, PAD as i32 + 54),
            font(30, if passed < table.len() { FAIL } else { TEXT }),
        ))
        .map_err(err)?;
        for (panel, rect) in panels.iter().zip(&cells) {
            let record = &telemetry.records[panel.record];
            let dqs = skin.skin_dqs(record);
            let pose = skin.pose_with(&dqs);
            close_up(&sub(&root, rect), &skin, &pose, &dqs, panel)?;
        }
        stretch_chart(&sub(&root, &chart), &frames, &bounds)?;
        draw::draw_table(&sub(&root, &table_rect), &table)?;
        root.present().map_err(err)?;
    }
    super::save_rgb(path, w, h, buffer)
}

/// The skin integrity bounds of the reference.
struct Bounds {
    stretch: [f64; 2],
    cosine: [f64; 2],
    crossings: [f64; 2],
    area: [f64; 2],
}

impl Bounds {
    fn new() -> Self {
        let r = CatReference::get();
        Self {
            stretch: r.integrity("skin_stretch_ratio").range,
            cosine: r.integrity("skin_normal_cosine").range,
            crossings: r.integrity("skin_ring_crossings").range,
            area: r.integrity("skin_ring_area_ratio").range,
        }
    }
}

/// The worst of each measure over the scene, against its bound.
fn table(frames: &[FrameIntegrity], b: &Bounds) -> Vec<Metric> {
    let stretch = frames
        .iter()
        .map(|f| f.stretch_worst().value)
        .max_by(|a, b| dev(*a).total_cmp(&dev(*b)))
        .unwrap_or(1.0);
    let cosine = frames
        .iter()
        .map(|f| f.normal_cos.value)
        .fold(1.0, f32::min);
    let crossings = frames.iter().map(|f| f.crossings.len()).max().unwrap_or(0);
    let area = frames
        .iter()
        .map(|f| f.area_ratio.value)
        .fold(f32::MAX, f32::min);
    let back = frames
        .iter()
        .map(|f| f.dorsal.value)
        .fold(f32::MIN, f32::max);
    let row = |id: &str, value: f64, band: [f64; 2], unit| {
        Metric::new(id, value, band[0], band[1], unit)
            .from(format!("body_shape.skin_integrity [{}]", "E"))
    };
    vec![
        row("skin_stretch_ratio", f64::from(stretch), b.stretch, "ratio"),
        row("skin_normal_cosine", f64::from(cosine), b.cosine, "cosine"),
        row(
            "skin_ring_crossings",
            crossings as f64,
            b.crossings,
            "rings",
        ),
        row("skin_ring_area_ratio", f64::from(area), b.area, "ratio"),
        Metric::new(
            "skin_back_clearance",
            f64::from(back),
            -1.0,
            f64::from(BACK_CLEARANCE_M),
            "m",
        )
        .from("body_shape.skin_integrity [E]".to_string()),
    ]
}

/// How far a stretch ratio is from rest, as a factor of at least 1.
fn dev(ratio: f32) -> f32 {
    if ratio < 1.0 { ratio.recip() } else { ratio }
}

fn panels(skin: &PosedSkin, frames: &[FrameIntegrity], b: &Bounds) -> Vec<Panel> {
    let name = |s: Site| format!("{} section {}", skin.tube(s.tube), s.section);
    let mut out = Vec::new();
    let worst = frames
        .iter()
        .max_by(|a, b| dev(a.stretch_worst().value).total_cmp(&dev(b.stretch_worst().value)))
        .expect("there are frames");
    let w = worst.stretch_worst();
    out.push(Panel {
        title: format!(
            "worst stretch ×{:.2} · {} · {:.2} s",
            w.value,
            name(w.site),
            worst.t
        ),
        record: worst.record,
        focus: w.site,
        marks: vec![
            (w.site, STRETCH),
            (
                Site {
                    section: w.site.section + 1,
                    ..w.site
                },
                STRETCH,
            ),
        ],
        faces: false,
    });
    if let Some(f) = frames
        .iter()
        .min_by(|a, b| a.normal_cos.value.total_cmp(&b.normal_cos.value))
        .filter(|f| f64::from(f.normal_cos.value) < b.cosine[0])
    {
        out.push(Panel {
            title: format!(
                "inside out · cosine {:.2} · {} · {:.2} s",
                f.normal_cos.value,
                name(f.normal_cos.site),
                f.t
            ),
            record: f.record,
            focus: f.normal_cos.site,
            marks: vec![(f.normal_cos.site, INSIDE_OUT)],
            faces: true,
        });
    }
    if let Some(f) = frames
        .iter()
        .max_by_key(|f| f.crossings.len())
        .filter(|f| f.crossings.len() as f64 > b.crossings[1])
    {
        out.push(Panel {
            title: format!(
                "{} rings cross · {} · {:.2} s",
                f.crossings.len(),
                name(f.crossings[0].site),
                f.t
            ),
            record: f.record,
            focus: f.crossings[0].site,
            marks: f.crossings.iter().map(|c| (c.site, CROSSED)).collect(),
            faces: false,
        });
    }
    if let Some(f) = frames
        .iter()
        .min_by(|a, b| a.area_ratio.value.total_cmp(&b.area_ratio.value))
        .filter(|f| f64::from(f.area_ratio.value) < b.area[0])
    {
        out.push(Panel {
            title: format!(
                "ring collapsed to {:.2} · {} · {:.2} s",
                f.area_ratio.value,
                name(f.area_ratio.site),
                f.t
            ),
            record: f.record,
            focus: f.area_ratio.site,
            marks: vec![(f.area_ratio.site, COLLAPSED)],
            faces: false,
        });
    }
    if let Some(f) = frames
        .iter()
        .max_by(|a, b| a.dorsal.value.total_cmp(&b.dorsal.value))
        .filter(|f| f.dorsal.value > BACK_CLEARANCE_M)
    {
        out.push(Panel {
            title: format!(
                "limb {:.0} mm above the back · {} · {:.2} s",
                f.dorsal.value * 1000.0,
                name(f.dorsal.site),
                f.t
            ),
            record: f.record,
            focus: f.dorsal.site,
            marks: vec![(f.dorsal.site, COLLAPSED)],
            faces: false,
        });
    }
    out
}

/// The skin's colour on a face, darker where it faces away from the light (above and in front).
fn shade(face: &[Vec3; 3]) -> RGBColor {
    let n = (face[1] - face[0])
        .cross(face[2] - face[0])
        .normalize_or_zero();
    let light = (0.5 + 0.5 * n.dot(Vec3::new(-0.4, 0.8, -0.45).normalize())).clamp(0.0, 1.0);
    let k = 0.55 + 0.45 * light;
    RGBColor(
        (f32::from(SKIN.0) * k) as u8,
        (f32::from(SKIN.1) * k) as u8,
        (f32::from(SKIN.2) * k) as u8,
    )
}

/// The posed skin side-on (nose to the left) about the panel's ring, its marked rings thick.
fn close_up(
    area: &Area,
    skin: &PosedSkin,
    pose: &[Vec3],
    dqs: &[DualQuat],
    panel: &Panel,
) -> Result<(), String> {
    area.fill(&WHITE).map_err(err)?;
    let (title, inner) = area.split_vertically(44);
    title
        .draw(&Text::new(panel.title.clone(), (8, 6), font(24, TEXT)))
        .map_err(err)?;
    let ring =
        |site: Site| -> Vec<Vec3> { skin.ring(site).vertices.iter().map(|v| pose[*v]).collect() };
    let points = ring(panel.focus);
    let centre = points.iter().sum::<Vec3>() / points.len() as f32;
    let r = f64::from(REACH);
    let (cz, cy) = (f64::from(centre.z), f64::from(centre.y));
    let (x, y) = equal_scale(&inner, (cz - r, cz + r), (cy - r, cy + r));
    let mut chart = ChartBuilder::on(&inner)
        .margin(8)
        .build_cartesian_2d(x.0..x.1, y.0..y.1)
        .map_err(err)?;
    let at = |p: Vec3| (f64::from(p.z), f64::from(p.y));
    // Seen from the cat's left, so the far (right) side first.
    let mut faces: Vec<(f32, [Vec3; 3], bool)> = pose
        .chunks(3)
        .zip(skin.rest().chunks(3))
        .enumerate()
        .map(|(i, (p, rest))| {
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let n0 = (rest[1] - rest[0])
                .cross(rest[2] - rest[0])
                .normalize_or_zero();
            let expected = skin.expected_normal(dqs, &[3 * i, 3 * i + 1, 3 * i + 2], n0);
            let flipped = panel.faces && n.dot(expected) < 0.0;
            (
                (p[0].x + p[1].x + p[2].x) / 3.0,
                [p[0], p[1], p[2]],
                flipped,
            )
        })
        .collect();
    faces.sort_by(|a, b| b.0.total_cmp(&a.0));
    chart
        .draw_series(faces.iter().map(|(_, t, flipped)| {
            let colour = if *flipped { INSIDE_OUT } else { shade(t) };
            Polygon::new(
                t.iter().map(|p| at(*p)).collect::<Vec<_>>(),
                colour.filled(),
            )
        }))
        .map_err(err)?;
    for (site, colour) in &panel.marks {
        if !skin
            .rings
            .iter()
            .any(|r| r.tube == site.tube && r.section == site.section)
        {
            continue;
        }
        let mut line: Vec<(f64, f64)> = ring(*site).iter().map(|p| at(*p)).collect();
        line.push(line[0]);
        chart
            .draw_series(std::iter::once(PathElement::new(
                line,
                colour.stroke_width(4),
            )))
            .map_err(err)?;
    }
    Ok(())
}

/// The shortest and the longest edge against rest over time, with the bound.
fn stretch_chart(area: &Area, frames: &[FrameIntegrity], b: &Bounds) -> Result<(), String> {
    area.fill(&WHITE).map_err(err)?;
    let t_end = frames.last().map_or(1.0, |f| f64::from(f.t)).max(0.1);
    let lo = frames
        .iter()
        .map(|f| f64::from(f.stretch_low.value))
        .fold(b.stretch[0], f64::min);
    let hi = frames
        .iter()
        .map(|f| f64::from(f.stretch_high.value))
        .fold(b.stretch[1], f64::max);
    let mut chart = ChartBuilder::on(area)
        .caption(
            "Shortest and longest edge against rest, over time (red: bound)",
            font(26, TEXT),
        )
        .margin(8)
        .x_label_area_size(36)
        .y_label_area_size(70)
        .build_cartesian_2d(0.0..t_end, (lo * 0.95)..(hi * 1.05))
        .map_err(err)?;
    chart
        .configure_mesh()
        .x_desc("s")
        .label_style(font(20, TEXT))
        .axis_desc_style(font(20, TEXT))
        .draw()
        .map_err(err)?;
    for bound in b.stretch {
        chart
            .draw_series(std::iter::once(PathElement::new(
                vec![(0.0, bound), (t_end, bound)],
                FAIL.stroke_width(2),
            )))
            .map_err(err)?;
    }
    let series: [(Pick, RGBColor); 2] = [
        (|f| f.stretch_low.value, COLLAPSED),
        (|f| f.stretch_high.value, STRETCH),
    ];
    for (pick, colour) in series {
        chart
            .draw_series(LineSeries::new(
                frames.iter().map(|f| (f64::from(f.t), f64::from(pick(f)))),
                colour.stroke_width(2),
            ))
            .map_err(err)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stretch_is_as_far_from_rest_whichever_way() {
        assert!((dev(0.5) - 2.0).abs() < 1e-6 && (dev(2.0) - 2.0).abs() < 1e-6);
    }
}
