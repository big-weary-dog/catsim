//! Lays out and draws a sheet into an RGB pixel buffer with `plotters`: a header, up to `MAX_FRAMES` large
//! frames in a row, the charts in `COLUMNS` columns, and the metric table with failures in red. Text uses
//! the bundled `FONT`, registered once, so nothing looks up system fonts.

use std::sync::Once;

use plotters::coord::Shift;
use plotters::coord::ranged1d::SegmentValue;
use plotters::prelude::*;
use plotters::style::register_font;

use super::charts::{Chart, Plot};
use crate::analysis::metrics::{Metric, Status};

/// Sheet width, px.
pub const WIDTH: u32 = 1920;
pub const MAX_FRAMES: usize = 3;
pub const COLUMNS: u32 = 3;
pub const PAD: u32 = 24;
const HEADER_H: u32 = 96;
const CHART_H: u32 = 440;
pub const ROW_H: u32 = 36;
pub const FAIL: RGBColor = RGBColor(210, 20, 20);
const FAIL_ROW: RGBColor = RGBColor(253, 228, 228);
const UNSCOPED: RGBColor = RGBColor(135, 92, 18);
const UNSCOPED_ROW: RGBColor = RGBColor(250, 243, 224);
const RULE: RGBColor = RGBColor(225, 225, 225);
pub const TEXT: RGBColor = RGBColor(25, 25, 25);
const FAMILY: &str = "sans-serif";
/// Noto Sans Regular, SIL Open Font License (`assets/fonts/OFL.txt`).
const FONT: &[u8] = include_bytes!("../../../assets/fonts/NotoSans-Regular.ttf");

/// Table columns: header and left edge, px from the table's left.
const TABLE_COLUMNS: [(&str, u32); 5] = [
    ("metric", 0),
    ("value", 560),
    ("band", 800),
    ("unit", 1130),
    ("source", 1260),
];

/// A pixel rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    #[cfg(test)]
    pub fn right(&self) -> u32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> u32 {
        self.y + self.h
    }

    #[cfg(test)]
    fn overlaps(&self, other: &Rect) -> bool {
        self.x < other.right()
            && other.x < self.right()
            && self.y < other.bottom()
            && other.y < self.bottom()
    }
}

/// Where everything goes on a sheet.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub width: u32,
    pub height: u32,
    pub header: Rect,
    pub frames: Vec<Rect>,
    pub charts: Vec<Rect>,
    pub table: Rect,
}

impl Layout {
    /// `frames` frames (at most `MAX_FRAMES` are placed) of `frame_size`, `charts` charts and a table of
    /// `rows` metrics.
    pub fn new(frames: usize, frame_size: (u32, u32), charts: usize, rows: usize) -> Self {
        let cell_w = (WIDTH - PAD * (COLUMNS + 1)) / COLUMNS;
        let header = Rect {
            x: PAD,
            y: PAD,
            w: WIDTH - 2 * PAD,
            h: HEADER_H,
        };
        let mut y = header.bottom() + PAD;
        let frame_h = cell_w * frame_size.1.max(1) / frame_size.0.max(1);
        let frames: Vec<Rect> = (0..frames.min(MAX_FRAMES) as u32)
            .map(|i| Rect {
                x: PAD + i * (cell_w + PAD),
                y,
                w: cell_w,
                h: frame_h,
            })
            .collect();
        if !frames.is_empty() {
            y += frame_h + PAD;
        }
        let charts: Vec<Rect> = (0..charts as u32)
            .map(|i| Rect {
                x: PAD + (i % COLUMNS) * (cell_w + PAD),
                y: y + (i / COLUMNS) * (CHART_H + PAD),
                w: cell_w,
                h: CHART_H,
            })
            .collect();
        y += (charts.len() as u32).div_ceil(COLUMNS) * (CHART_H + PAD);
        let table = Rect {
            x: PAD,
            y,
            w: WIDTH - 2 * PAD,
            h: ROW_H * (rows as u32 + 1),
        };
        Self {
            width: WIDTH,
            height: table.bottom() + PAD,
            header,
            frames,
            charts,
            table,
        }
    }

    #[cfg(test)]
    /// Every placed rectangle.
    pub fn rects(&self) -> Vec<Rect> {
        let mut all = vec![self.header, self.table];
        all.extend(&self.frames);
        all.extend(&self.charts);
        all
    }

    #[cfg(test)]
    /// Whether every rectangle is inside the sheet and none overlap.
    pub fn fits(&self) -> bool {
        let all = self.rects();
        all.iter()
            .all(|r| r.w > 0 && r.h > 0 && r.right() <= self.width && r.bottom() <= self.height)
            && all
                .iter()
                .enumerate()
                .all(|(i, a)| all[i + 1..].iter().all(|b| !a.overlaps(b)))
    }
}

/// A decoded frame: tightly packed RGB8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub label: String,
}

/// What a sheet shows.
pub struct Sheet<'a> {
    pub title: String,
    pub frames: &'a [Frame],
    pub charts: &'a [Chart],
    pub metrics: &'a [Metric],
}

pub fn font(size: u32, color: RGBColor) -> TextStyle<'static> {
    (FAMILY, size).into_font().color(&color)
}

pub type Area<'b> = DrawingArea<BitMapBackend<'b>, Shift>;

/// Registers the bundled font, once, before any text is drawn.
pub fn register() {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        if register_font(FAMILY, FontStyle::Normal, FONT).is_err() {
            panic!("the bundled font does not parse");
        }
    });
}

/// Draws `sheet` into an RGB8 buffer laid out by `layout`; frames must be `layout`'s frame size.
pub fn draw(sheet: &Sheet, layout: &Layout) -> Result<Vec<u8>, String> {
    register();
    let (w, h) = (layout.width, layout.height);
    let mut buffer = vec![255u8; (w * h * 3) as usize];
    for (frame, rect) in sheet.frames.iter().zip(&layout.frames) {
        blit(&mut buffer, w, frame, rect);
    }
    {
        let root = BitMapBackend::with_buffer(&mut buffer, (w, h)).into_drawing_area();
        let header = &layout.header;
        let passed = sheet
            .metrics
            .iter()
            .filter(|m| m.status == Status::Pass)
            .count();
        let failed = sheet
            .metrics
            .iter()
            .filter(|m| m.status == Status::Fail)
            .count();
        let unscoped = sheet
            .metrics
            .iter()
            .filter(|m| m.status == Status::OutsideSourcedSpeedSpan)
            .count();
        root.draw(&Text::new(
            sheet.title.clone(),
            (header.x as i32, header.y as i32),
            font(44, TEXT),
        ))
        .map_err(err)?;
        let summary = if unscoped > 0 {
            format!(
                "{passed} of {} scored metrics pass ({unscoped} outside sourced speed span)",
                passed + failed
            )
        } else {
            format!("{passed} of {} metrics pass", sheet.metrics.len())
        };
        let summary_color = if failed > 0 {
            FAIL
        } else if unscoped > 0 {
            UNSCOPED
        } else {
            TEXT
        };
        root.draw(&Text::new(
            summary,
            (header.x as i32, header.y as i32 + 54),
            font(30, summary_color),
        ))
        .map_err(err)?;
        for (frame, rect) in sheet.frames.iter().zip(&layout.frames) {
            root.draw(&Text::new(
                frame.label.clone(),
                (rect.x as i32 + 10, rect.y as i32 + 8),
                font(28, TEXT),
            ))
            .map_err(err)?;
        }
        for (chart, rect) in sheet.charts.iter().zip(&layout.charts) {
            let area = sub(&root, rect);
            draw_chart(&area, chart).map_err(|e| format!("{}: {e}", chart.title))?;
        }
        draw_table(&sub(&root, &layout.table), sheet.metrics).map_err(err)?;
        root.present().map_err(err)?;
    }
    Ok(buffer)
}

pub fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub fn sub<'b>(root: &Area<'b>, rect: &Rect) -> Area<'b> {
    root.clone().shrink((rect.x, rect.y), (rect.w, rect.h))
}

/// Copies `frame` into `rect` of an RGB8 buffer `width` wide, clipped to the rectangle.
pub fn blit(buffer: &mut [u8], width: u32, frame: &Frame, rect: &Rect) {
    for y in 0..frame.height.min(rect.h) {
        let n = (frame.width.min(rect.w) * 3) as usize;
        let from = (y * frame.width * 3) as usize;
        let to = (((rect.y + y) * width + rect.x) * 3) as usize;
        buffer[to..to + n].copy_from_slice(&frame.rgb[from..from + n]);
    }
}

fn finite_range(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    values.filter(|v| v.is_finite()).fold(None, |r, v| {
        Some(r.map_or((v, v), |(lo, hi): (f64, f64)| (lo.min(v), hi.max(v))))
    })
}

/// A range with some room around it, never empty.
fn padded((lo, hi): (f64, f64)) -> (f64, f64) {
    let room = ((hi - lo) * 0.08).max(1e-3);
    (lo - room, hi + room)
}

pub fn draw_chart(area: &Area, chart: &Chart) -> Result<(), String> {
    area.fill(&WHITE).map_err(err)?;
    area.draw(&Rectangle::new(
        [
            (0, 0),
            (
                area.dim_in_pixel().0 as i32 - 1,
                area.dim_in_pixel().1 as i32 - 1,
            ),
        ],
        RULE.stroke_width(2),
    ))
    .map_err(err)?;
    let mut builder = ChartBuilder::on(area);
    builder
        .caption(&chart.title, font(28, TEXT))
        .margin(12)
        .x_label_area_size(56)
        .y_label_area_size(if chart.y_label.is_empty() { 110 } else { 84 });
    match &chart.plot {
        Plot::Lines {
            bands,
            series,
            y_range,
        } => {
            let xs = series
                .iter()
                .flat_map(|s| s.points.iter().map(|p| p.0))
                .chain(bands.iter().flat_map(|b| b.points.iter().map(|p| p.0)));
            let ys = series
                .iter()
                .flat_map(|s| s.points.iter().map(|p| p.1))
                .chain(
                    bands
                        .iter()
                        .flat_map(|b| b.points.iter().flat_map(|p| [p.1, p.2])),
                );
            let (x0, x1) = finite_range(xs).unwrap_or((0.0, 1.0));
            let (x1, y_fit) = (x1.max(x0 + 1e-3), finite_range(ys).unwrap_or((0.0, 1.0)));
            let (y0, y1) = y_range.unwrap_or_else(|| padded(y_fit));
            let mut ctx = builder.build_cartesian_2d(x0..x1, y0..y1).map_err(err)?;
            let (x_span, y_span) = (x1 - x0, y1 - y0);
            ctx.configure_mesh()
                .x_desc(chart.x_label)
                .y_desc(chart.y_label)
                .x_label_formatter(&|v| tick(*v, x_span))
                .y_label_formatter(&|v| tick(*v, y_span))
                .label_style(font(20, TEXT))
                .axis_desc_style(font(22, TEXT))
                .light_line_style(RULE.mix(0.5))
                .draw()
                .map_err(err)?;
            for band in bands {
                let mut outline: Vec<(f64, f64)> = band
                    .points
                    .iter()
                    .filter(|p| p.1.is_finite() && p.2.is_finite())
                    .map(|p| (p.0, p.2.clamp(y0, y1)))
                    .collect();
                outline.extend(
                    band.points
                        .iter()
                        .rev()
                        .filter(|p| p.1.is_finite() && p.2.is_finite())
                        .map(|p| (p.0, p.1.clamp(y0, y1))),
                );
                let color = band.color;
                ctx.draw_series(std::iter::once(Polygon::new(outline, color.mix(0.18))))
                    .map_err(err)?
                    .label(band.label.clone())
                    .legend(move |(x, y)| {
                        Rectangle::new([(x, y - 8), (x + 24, y + 8)], color.mix(0.25).filled())
                    });
            }
            for s in series {
                let color = s.color;
                let style = color.stroke_width(3);
                // NaN breaks a line into pieces, each drawn on its own.
                let pieces = s
                    .points
                    .split(|p| !p.0.is_finite() || !p.1.is_finite())
                    .filter(|piece| !piece.is_empty());
                let mut first = true;
                for piece in pieces {
                    let points: Vec<(f64, f64)> =
                        piece.iter().map(|p| (p.0, p.1.clamp(y0, y1))).collect();
                    // Solid lines go segment by segment: plotters mitres the joins of a thick path, and
                    // a sharp spike's mitre shoots far outside the chart.
                    let drawn = if s.dashed {
                        ctx.draw_series(DashedLineSeries::new(points, 10, 6, style))
                    } else if points.len() == 1 {
                        ctx.draw_series(std::iter::once(Circle::new(points[0], 2, style.filled())))
                    } else {
                        ctx.draw_series(
                            points
                                .windows(2)
                                .map(|w| PathElement::new(vec![w[0], w[1]], style)),
                        )
                    }
                    .map_err(err)?;
                    if first && !s.label.is_empty() {
                        drawn.label(s.label.clone()).legend(move |(x, y)| {
                            PathElement::new(vec![(x, y), (x + 24, y)], color.stroke_width(3))
                        });
                    }
                    first = false;
                }
            }
            ctx.configure_series_labels()
                .label_font(font(18, TEXT))
                .background_style(WHITE.mix(0.8))
                .border_style(RULE)
                .position(SeriesLabelPosition::UpperRight)
                .draw()
                .map_err(err)?;
        }
        Plot::Bars {
            rows,
            x_range,
            marker,
        } => {
            let n = rows.len() as i32;
            let labels: Vec<String> = rows.iter().map(|r| r.label.clone()).collect();
            let mut ctx = builder
                .build_cartesian_2d(x_range.0..x_range.1, (0..n).into_segmented())
                .map_err(err)?;
            let x_span = x_range.1 - x_range.0;
            ctx.configure_mesh()
                .x_desc(chart.x_label)
                .x_label_formatter(&|v| tick(*v, x_span))
                .label_style(font(20, TEXT))
                .axis_desc_style(font(22, TEXT))
                .light_line_style(RULE.mix(0.5))
                .y_labels(rows.len())
                .y_label_formatter(&|v: &SegmentValue<i32>| match v {
                    SegmentValue::CenterOf(i) | SegmentValue::Exact(i) => labels
                        .get((n - 1 - i) as usize)
                        .cloned()
                        .unwrap_or_default(),
                    SegmentValue::Last => String::new(),
                })
                .draw()
                .map_err(err)?;
            for (i, row) in rows.iter().enumerate() {
                // Rows go top to bottom; the axis counts up.
                let at = n - 1 - i as i32;
                let color = row.color;
                if row.hatched {
                    // Outlined, with 45° stripes, in pixels from the area's corner.
                    let base = area.get_base_pixel();
                    for (a, b) in &row.spans {
                        let (x0, y0) = ctx.backend_coord(&(*a, SegmentValue::Exact(at + 1)));
                        let (x1, y1) = ctx.backend_coord(&(*b, SegmentValue::Exact(at)));
                        let rect = [(x0 - base.0, y0 - base.1), (x1 - base.0, y1 - base.1)];
                        area.draw(&Rectangle::new(rect, color.stroke_width(2)))
                            .map_err(err)?;
                        for stripe in hatch(rect, HATCH_PX) {
                            area.draw(&PathElement::new(stripe, color.stroke_width(2)))
                                .map_err(err)?;
                        }
                    }
                } else {
                    ctx.draw_series(row.spans.iter().map(|(a, b)| {
                        Rectangle::new(
                            [
                                (*a, SegmentValue::Exact(at)),
                                (*b, SegmentValue::Exact(at + 1)),
                            ],
                            color.filled(),
                        )
                    }))
                    .map_err(err)?;
                }
            }
            if let Some(x) = marker {
                ctx.draw_series(std::iter::once(PathElement::new(
                    vec![(*x, SegmentValue::Exact(0)), (*x, SegmentValue::Exact(n))],
                    TEXT.stroke_width(3),
                )))
                .map_err(err)?;
            }
        }
    }
    Ok(())
}

/// Spacing of a hatched bar's stripes, px.
const HATCH_PX: i32 = 8;

/// 45° stripes `spacing` apart across the pixel rectangle `[(x0, y0), (x1, y1)]` (y0 above y1), each
/// clipped to it.
fn hatch([(x0, y0), (x1, y1)]: [(i32, i32); 2], spacing: i32) -> Vec<Vec<(i32, i32)>> {
    let h = y1 - y0;
    // A stripe from (c, y1) up to (c + h, y0), clipped to x0..=x1.
    (x0 - h..x1)
        .step_by(spacing.max(1) as usize)
        .filter_map(|c| {
            let (s0, s1) = ((x0 - c).max(0), (x1 - c).min(h));
            (s0 < s1).then(|| vec![(c + s0, y1 - s0), (c + s1, y1 - s1)])
        })
        .collect()
}

/// A tick label with as many decimals as an axis spanning `span` needs.
fn tick(v: f64, span: f64) -> String {
    let decimals = (1.0 - span.log10().floor()).clamp(0.0, 4.0) as usize;
    format!("{v:.decimals$}")
}

/// `text` cut to `chars` characters, with an ellipsis if cut.
fn fit(text: &str, chars: usize) -> String {
    if text.chars().count() <= chars {
        text.into()
    } else {
        let cut: String = text.chars().take(chars.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

fn number(v: f64) -> String {
    if v.is_nan() {
        "NaN".into()
    } else if v.abs() >= 1000.0 || (v != 0.0 && v.abs() < 0.001) {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

/// One row per metric: id, value, band, unit and source; failing rows are red, and rows outside
/// every sourced speed span are amber so they stay distinct from both pass and fail.
pub fn draw_table(area: &Area, metrics: &[Metric]) -> Result<(), String> {
    let (w, _) = area.dim_in_pixel();
    let row_top = |i: usize| (i as u32 * ROW_H) as i32;
    for (name, x) in TABLE_COLUMNS {
        area.draw(&Text::new(name, (x as i32 + 6, 4), font(26, TEXT)))
            .map_err(err)?;
    }
    area.draw(&PathElement::new(
        vec![(0, ROW_H as i32 - 2), (w as i32, ROW_H as i32 - 2)],
        TEXT.stroke_width(2),
    ))
    .map_err(err)?;
    for (i, m) in metrics.iter().enumerate() {
        let y = row_top(i + 1);
        let (ground, ink) = match m.status {
            Status::Pass => (WHITE, TEXT),
            Status::Fail => (FAIL_ROW, FAIL),
            Status::OutsideSourcedSpeedSpan => (UNSCOPED_ROW, UNSCOPED),
        };
        area.draw(&Rectangle::new(
            [(0, y), (w as i32, y + ROW_H as i32 - 1)],
            ground.filled(),
        ))
        .map_err(err)?;
        area.draw(&PathElement::new(
            vec![(0, y + ROW_H as i32 - 1), (w as i32, y + ROW_H as i32 - 1)],
            RULE,
        ))
        .map_err(err)?;
        let band = match m.status {
            Status::OutsideSourcedSpeedSpan => m.status.label().to_string(),
            Status::Pass | Status::Fail => format!("{} .. {}", number(m.min), number(m.max)),
        };
        let cells = [
            fit(&m.id, 36),
            number(m.value),
            band,
            m.unit.to_string(),
            fit(&m.source, 58),
        ];
        for ((_, x), cell) in TABLE_COLUMNS.iter().zip(cells) {
            area.draw(&Text::new(cell, (*x as i32 + 6, y + 4), font(24, ink)))
                .map_err(err)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::sheet::charts::{BarRow, Series};

    fn metric(id: &str, value: f64, pass: bool) -> Metric {
        Metric {
            id: id.into(),
            value,
            min: 0.0,
            max: 1.0,
            unit: "m",
            pass,
            status: if pass { Status::Pass } else { Status::Fail },
            source: "test".into(),
        }
    }

    fn unscoped_metric(id: &str, value: f64) -> Metric {
        Metric {
            id: id.into(),
            value,
            min: 0.29,
            max: 0.44,
            unit: "fraction",
            pass: false,
            status: Status::OutsideSourcedSpeedSpan,
            source: "checks.gallop_duty [AfeltKasicki1975] (5.00 vs 2.0-2.6 m/s)".into(),
        }
    }

    const STEP: f64 = 1.0 / 60.0;

    fn line_chart() -> Chart {
        Chart {
            title: "line".into(),
            x_label: "x",
            y_label: "y",
            plot: Plot::Lines {
                bands: Vec::new(),
                series: vec![Series {
                    label: "a".into(),
                    color: RGBColor(31, 100, 200),
                    // A landing's acceleration: a spike past the range one step in, then calm; and
                    // a lone point after a gap.
                    points: [(0.0, -1.5), (STEP, 32.6), (2.0 * STEP, -8.9)]
                        .into_iter()
                        .chain((3..780).map(|i| (f64::from(i) * STEP, 0.0)))
                        .chain([(f64::NAN, f64::NAN), (13.5, 0.5)])
                        .collect(),
                    dashed: false,
                }],
                y_range: Some((-10.0, 30.0)),
            },
        }
    }

    fn bar_chart() -> Chart {
        Chart {
            title: "bars".into(),
            x_label: "x",
            y_label: "",
            plot: Plot::Bars {
                rows: vec![BarRow {
                    label: "LF".into(),
                    color: RGBColor(31, 100, 200),
                    spans: vec![(0.1, 0.6)],
                    hatched: true,
                }],
                x_range: (0.0, 1.0),
                marker: Some(0.3),
            },
        }
    }

    #[test]
    fn hatch_stripes_stay_inside_their_bar() {
        let rect = [(10, 20), (50, 36)];
        let stripes = hatch(rect, 8);
        assert!(stripes.len() >= 5, "{stripes:?}");
        for stripe in &stripes {
            for (x, y) in stripe {
                assert!((10..=50).contains(x) && (20..=36).contains(y), "{stripe:?}");
            }
            // 45°: as far across as up.
            let [(xa, ya), (xb, yb)] = [stripe[0], stripe[1]];
            assert_eq!(xb - xa, ya - yb);
        }
    }

    #[test]
    fn layout_places_three_frames_and_every_chart_inside() {
        for charts in [0, 1, 9, 14, 20] {
            let layout = Layout::new(5, (1280, 720), charts, 40);
            assert_eq!(layout.frames.len(), MAX_FRAMES);
            assert_eq!(layout.charts.len(), charts);
            assert!(layout.fits(), "{charts} charts: {layout:?}");
            assert_eq!(layout.width, WIDTH);
        }
        let none = Layout::new(0, (1280, 720), 4, 3);
        assert!(none.frames.is_empty() && none.fits());
        // A frame keeps its aspect and is large: a third of the sheet, less padding.
        let f = Layout::new(3, (1280, 720), 0, 0).frames[0];
        assert!(f.w > 600 && f.h == f.w * 720 / 1280, "{f:?}");
    }

    /// Pixels in `rect` that are strongly red.
    fn red_pixels(buffer: &[u8], width: u32, rect: &Rect) -> usize {
        (rect.y..rect.bottom())
            .flat_map(|y| (rect.x..rect.right()).map(move |x| ((y * width + x) * 3) as usize))
            .filter(|i| buffer[*i] > 170 && buffer[i + 1] < 90 && buffer[i + 2] < 90)
            .count()
    }

    #[test]
    fn failing_metric_renders_red_and_lines_stay_in_their_charts() {
        let charts = [line_chart(), bar_chart()];
        let frame = Frame {
            width: 16,
            height: 9,
            rgb: vec![128; 16 * 9 * 3],
            label: "f".into(),
        };
        let render = |metrics: &[Metric]| {
            let layout = Layout::new(1, (16, 9), charts.len(), metrics.len());
            let sheet = Sheet {
                title: "test".into(),
                frames: std::slice::from_ref(&frame),
                charts: &charts,
                metrics,
            };
            (draw(&sheet, &layout).unwrap(), layout)
        };

        let (buffer, layout) = render(&[
            metric("ok", 0.5, true),
            metric("bad", f64::NAN, false),
            unscoped_metric("gallop_duty", 0.2669),
        ]);
        assert_eq!(buffer.len(), (layout.width * layout.height * 3) as usize);
        let row = |i: u32| Rect {
            y: layout.table.y + ROW_H * (i + 1),
            h: ROW_H,
            ..layout.table
        };
        assert_eq!(red_pixels(&buffer, layout.width, &row(0)), 0);
        assert!(red_pixels(&buffer, layout.width, &row(1)) > 50);
        assert_eq!(red_pixels(&buffer, layout.width, &row(2)), 0);
        let unscoped_bg = (row(2).y..row(2).bottom())
            .flat_map(|y| {
                (row(2).x..row(2).right()).map(move |x| ((y * layout.width + x) * 3) as usize)
            })
            .filter(|i| buffer[*i..*i + 3] == [UNSCOPED_ROW.0, UNSCOPED_ROW.1, UNSCOPED_ROW.2])
            .count();
        assert!(
            unscoped_bg > 1000,
            "unscoped row must be distinct from pass"
        );

        // The line chart's spike stays inside its chart: the padding above it (less the border's spill)
        // is still white.
        let above = Rect {
            y: layout.charts[0].y - PAD,
            h: PAD - 2,
            ..layout.charts[0]
        };
        let ink = (above.y..above.bottom())
            .flat_map(|y| {
                (above.x..above.right()).map(move |x| ((y * layout.width + x) * 3) as usize)
            })
            .filter(|i| buffer[*i..*i + 3] != [255, 255, 255])
            .count();
        assert_eq!(ink, 0, "a line ran out of its chart");

        let (buffer, layout) = render(&[metric("ok", 0.5, true), metric("ok2", 1.0, true)]);
        assert_eq!(red_pixels(&buffer, layout.width, &layout.table), 0);
        // The frame landed where the layout put it.
        let f = layout.frames[0];
        let at = (((f.y + 3) * layout.width + f.x + 3) * 3) as usize;
        assert_eq!(&buffer[at..at + 3], &[128, 128, 128]);
    }
}
