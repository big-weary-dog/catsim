//! Headless side-view and end-view clip and contact-sheet renderer for `physcat::getup`.
//!
//! Renders the 31-body ABA cat's capsules and paw spheres plus ground/ledge obstacles directly via
//! `plotters`, without a window or Bevy renderer. Front half is blue, rear half orange, mid-trunk grey,
//! head teal, and a black dot marks the dorsal back of the chest and pelvis so roll orientation is obvious.

use std::path::Path;

use avian3d::parry::shape::TypedShape;
use avian3d::prelude::SimpleCollider;
use bevy::math::{DQuat, DVec3};
use plotters::prelude::*;
use plotters::style::{FontStyle, register_font};

use crate::physcat::aba::model::Tree;
use crate::physcat::aba::world::Obstacle;

/// One sampled frame of a get-up run.
#[derive(Debug, Clone)]
pub struct Frame {
    pub t: f64,
    pub com: DVec3,
    pub pose: Vec<(DVec3, DQuat)>,
    pub phase: &'static str,
}

/// Which direction the camera looks from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    /// From +X looking at the cat's right side (forward -Z to the right, +Y up).
    Side,
    /// From +Z looking from behind the cat (cat's left -X on the left, +Y up).
    End,
}

impl View {
    pub fn name(self) -> &'static str {
        match self {
            View::Side => "side",
            View::End => "end",
        }
    }
}

const SPAN_M: f64 = 0.72;
const W: u32 = 420;
const H: u32 = 340;
const FAMILY: &str = "getup-sans";
/// Noto Sans Regular, SIL Open Font License (`assets/fonts/OFL.txt`).
const FONT: &[u8] = include_bytes!("../../../assets/fonts/NotoSans-Regular.ttf");

const FRONT: RGBColor = RGBColor(55, 110, 200);
const HEAD: RGBColor = RGBColor(30, 155, 145);
const REAR: RGBColor = RGBColor(225, 135, 35);
const MID: RGBColor = RGBColor(140, 140, 140);
const GROUND: RGBColor = RGBColor(110, 110, 110);
const LEDGE: RGBColor = RGBColor(180, 180, 190);

fn register_getup_font() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        if register_font(FAMILY, FontStyle::Normal, FONT).is_err() {
            panic!("the bundled font does not parse");
        }
    });
}

fn colour(name: &str) -> RGBColor {
    let base = name.split('.').next().unwrap_or(name);
    if base == "head" {
        HEAD
    } else if base == "thorax_1" {
        MID
    } else if base.starts_with("thorax_2")
        || base.starts_with("neck")
        || base.starts_with("scapula")
        || base.starts_with("fore_")
        || base.starts_with("humerus")
        || base.starts_with("forearm")
    {
        FRONT
    } else {
        REAR
    }
}

struct Piece {
    a: DVec3,
    b: DVec3,
    r: f64,
    colour: RGBColor,
    depth: f64,
}

fn pieces(tree: &Tree, pose: &[(DVec3, DQuat)], view: View) -> Vec<Piece> {
    let toward = match view {
        View::Side => DVec3::X,
        View::End => DVec3::Z,
    };
    let mut out = Vec::new();
    for (l, (at, rot)) in tree.links.iter().zip(pose) {
        for s in &l.shapes {
            let place = |p: DVec3| *at + *rot * (s.offset + p);
            let (a, b, r) = match s.collider.shape().as_typed_shape() {
                TypedShape::Capsule(c) => (
                    place(c.segment.a.as_dvec3()),
                    place(c.segment.b.as_dvec3()),
                    f64::from(c.radius),
                ),
                TypedShape::Ball(ball) => (
                    place(DVec3::ZERO),
                    place(DVec3::ZERO),
                    f64::from(ball.radius),
                ),
                _ => continue,
            };
            out.push(Piece {
                a,
                b,
                r,
                colour: colour(&l.name),
                depth: ((a + b) / 2.0).dot(toward),
            });
        }
    }
    out.sort_by(|x, y| x.depth.total_cmp(&y.depth));
    out
}

fn draw_panel<DB: DrawingBackend>(
    area: &DrawingArea<DB, plotters::coord::Shift>,
    tree: &Tree,
    obstacles: &[Obstacle],
    frame: &Frame,
    view: View,
    label: &str,
) -> Result<(), String> {
    let (w, h) = area.dim_in_pixel();
    let scale = f64::from(h.saturating_sub(44)) / SPAN_M;
    let bottom = (frame.com.y - 0.30).clamp(-0.08, 0.0);
    let across = |p: DVec3| match view {
        View::Side => -(p.z - frame.com.z),
        View::End => p.x - frame.com.x,
    };
    let px = |p: DVec3| {
        (
            (f64::from(w) / 2.0 + across(p) * scale) as i32,
            (f64::from(h) - 18.0 - (p.y - bottom) * scale) as i32,
        )
    };

    // Ground line at y = 0.
    let gy = px(DVec3::ZERO).1;
    area.draw(&PathElement::new(
        vec![(0, gy), (w as i32, gy)],
        GROUND.stroke_width(2),
    ))
    .map_err(|e| format!("{e:?}"))?;

    // Draw elevated obstacles (e.g. ledge) beyond the base ground plane.
    for obs in obstacles.iter().skip(1) {
        let aabb = obs.collider.aabb(obs.at.as_vec3(), obs.rot.as_quat(), 0.0);
        let top_y = f64::from(aabb.max.y);
        let bot_y = f64::from(aabb.min.y).max(0.0);
        let (c0, c1) = match view {
            View::Side => (
                DVec3::new(0.0, top_y, f64::from(aabb.max.z)),
                DVec3::new(0.0, bot_y, f64::from(aabb.min.z)),
            ),
            View::End => (
                DVec3::new(f64::from(aabb.min.x), top_y, 0.0),
                DVec3::new(f64::from(aabb.max.x), bot_y, 0.0),
            ),
        };
        let p0 = px(c0);
        let p1 = px(c1);
        area.draw(&Rectangle::new(
            [
                (p0.0.min(p1.0), p0.1.min(p1.1)),
                (p0.0.max(p1.0), p0.1.max(p1.1)),
            ],
            LEDGE.filled(),
        ))
        .map_err(|e| format!("{e:?}"))?;
        area.draw(&Rectangle::new(
            [
                (p0.0.min(p1.0), p0.1.min(p1.1)),
                (p0.0.max(p1.0), p0.1.max(p1.1)),
            ],
            GROUND.stroke_width(2),
        ))
        .map_err(|e| format!("{e:?}"))?;
    }

    for p in pieces(tree, &frame.pose, view) {
        let width = ((2.0 * p.r * scale) as u32).max(2);
        let (a, b) = (px(p.a), px(p.b));
        let style = p.colour.filled();
        area.draw(&Circle::new(a, (width / 2).max(1), style))
            .map_err(|e| format!("{e:?}"))?;
        area.draw(&Circle::new(b, (width / 2).max(1), style))
            .map_err(|e| format!("{e:?}"))?;
        area.draw(&PathElement::new(vec![a, b], p.colour.stroke_width(width)))
            .map_err(|e| format!("{e:?}"))?;
    }

    // Dorsal dots on chest and pelvis.
    for name in ["thorax_2", "pelvis"] {
        if let Some(k) = tree.index(name) {
            let (at, rot) = frame.pose[k];
            let l = &tree.links[k];
            let back = at + rot * (l.com - l.origin + DVec3::Y * 0.042);
            area.draw(&Circle::new(px(back), 4, BLACK.filled()))
                .map_err(|e| format!("{e:?}"))?;
        }
    }

    let font = (FAMILY, 15).into_font().color(&BLACK);
    area.draw(&Text::new(
        format!("{label} · {:.2}s · {}", frame.t, frame.phase),
        (8, 6),
        font,
    ))
    .map_err(|e| format!("{e:?}"))?;
    Ok(())
}

/// Writes an animated GIF of `frames` from `view` to `out`.
pub fn write_gif(
    tree: &Tree,
    obstacles: &[Obstacle],
    frames: &[Frame],
    view: View,
    label: &str,
    delay_cs: u32,
    out: &Path,
) -> Result<(), String> {
    register_getup_font();
    let dir = out.with_extension("frames");
    if dir.exists() {
        std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
    }
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    for (n, f) in frames.iter().enumerate() {
        let mut rgb = vec![255u8; (W * H * 3) as usize];
        {
            let root = BitMapBackend::with_buffer(&mut rgb, (W, H)).into_drawing_area();
            draw_panel(&root, tree, obstacles, f, view, label)?;
        }
        let mut ppm = format!("P6\n{W} {H}\n255\n").into_bytes();
        ppm.extend_from_slice(&rgb);
        let path = dir.join(format!("{n:04}.ppm"));
        std::fs::write(&path, ppm).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let status = std::process::Command::new("convert")
        .args([
            "-limit",
            "memory",
            "512MiB",
            "-delay",
            &delay_cs.to_string(),
            "-loop",
            "0",
        ])
        .arg(dir.join("*.ppm"))
        .args(["-layers", "Optimize"])
        .arg(out)
        .status()
        .map_err(|e| format!("convert: {e}"))?;
    std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
    status
        .success()
        .then_some(())
        .ok_or_else(|| format!("convert failed: {status}"))
}

/// One row of the contact sheet: scenario name, obstacles, and keyframes (start, roll, gather, rise, stand).
pub struct SheetRow<'a> {
    pub label: &'a str,
    pub obstacles: &'a [Obstacle],
    pub frames: Vec<&'a Frame>,
}

/// Writes a PNG contact sheet with one row per pose and 5 keyframe columns (side view).
pub fn write_contact_sheet(tree: &Tree, rows: &[SheetRow<'_>], out: &Path) -> Result<(), String> {
    register_getup_font();
    if rows.is_empty() {
        return Ok(());
    }
    let cols = rows.iter().map(|r| r.frames.len()).max().unwrap_or(1);
    let cell_w = 260u32;
    let cell_h = 200u32;
    let total_w = cell_w * cols as u32;
    let total_h = cell_h * rows.len() as u32;
    let mut rgb = vec![255u8; (total_w * total_h * 3) as usize];
    {
        let root = BitMapBackend::with_buffer(&mut rgb, (total_w, total_h)).into_drawing_area();
        let cells = root.split_evenly((rows.len(), cols));
        for (r_idx, row) in rows.iter().enumerate() {
            for (c_idx, frame) in row.frames.iter().enumerate() {
                let cell = &cells[r_idx * cols + c_idx];
                cell.draw(&Rectangle::new(
                    [(0, 0), (cell_w as i32 - 1, cell_h as i32 - 1)],
                    RGBColor(220, 220, 220).stroke_width(1),
                ))
                .map_err(|e| format!("{e:?}"))?;
                let title = if c_idx == 0 { row.label } else { "" };
                draw_panel(cell, tree, row.obstacles, frame, View::Side, title)?;
            }
        }
    }
    let ppm_path = out.with_extension("ppm");
    let mut ppm = format!("P6\n{total_w} {total_h}\n255\n").into_bytes();
    ppm.extend_from_slice(&rgb);
    std::fs::write(&ppm_path, ppm).map_err(|e| format!("{}: {e}", ppm_path.display()))?;
    let status = std::process::Command::new("convert")
        .arg(&ppm_path)
        .arg(out)
        .status()
        .map_err(|e| format!("convert: {e}"))?;
    let _ = std::fs::remove_file(&ppm_path);
    status
        .success()
        .then_some(())
        .ok_or_else(|| format!("convert failed: {status}"))
}
