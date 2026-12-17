//! A drop's clips, drawn without a renderer: each body's collision shapes (capsules and paw spheres)
//! projected flat, from the cat's right side or from behind, farthest first. The front half is blue, the
//! rear orange, the mid-trunk grey; a black dot on the back of the chest and of the pelvis shows which way
//! up each half is. Frames are written as PPM and joined into a GIF by ImageMagick's `convert`.

use std::path::Path;

use avian3d::parry::shape::TypedShape;
use bevy::math::{DQuat, DVec3};
use plotters::prelude::*;
use plotters::style::{FontStyle, register_font};

use super::{Trace, Tree};

/// Which way the camera looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    /// At the cat's right side (from +x): the long axis across, up up.
    Side,
    /// From behind (from +z, the cat facing −z): its left on the left.
    End,
}

/// The view's height, m.
const SPAN_M: f64 = 0.8;
const W: u32 = 480;
const H: u32 = 600;
const FAMILY: &str = "righting-sans";
/// Noto Sans Regular, SIL Open Font License (`assets/fonts/OFL.txt`), as the analysis sheets use it.
const FONT: &[u8] = include_bytes!("../../../assets/fonts/NotoSans-Regular.ttf");

const FRONT: RGBColor = RGBColor(60, 110, 200);
const REAR: RGBColor = RGBColor(230, 140, 40);
const MID: RGBColor = RGBColor(140, 140, 140);
const GROUND: RGBColor = RGBColor(120, 120, 120);

fn colour(name: &str) -> RGBColor {
    let base = name.split('.').next().unwrap_or(name);
    if base == "thorax_1" {
        MID
    } else if base.starts_with("thorax_2")
        || base.starts_with("neck")
        || base.starts_with("head")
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

/// A drawn piece: a segment (a = b for a sphere) with its radius, colour and depth (towards the camera).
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

/// Writes frame `n` of `trace` (sample `i`) from `view` to `path` (PPM).
fn frame(
    tree: &Tree,
    trace: &Trace,
    i: usize,
    view: View,
    label: &str,
    path: &Path,
) -> Result<(), String> {
    let s = &trace.samples[i];
    let mut rgb = vec![255u8; (W * H * 3) as usize];
    {
        let root = BitMapBackend::with_buffer(&mut rgb, (W, H)).into_drawing_area();
        // Metres to pixels: the view spans `SPAN_M` tall, following the centre of mass down to the ground.
        let scale = f64::from(H - 60) / SPAN_M;
        let bottom = (s.com.y - SPAN_M / 2.0).max(-0.05);
        let across = |p: DVec3| match view {
            View::Side => -(p.z - s.com.z),
            View::End => p.x - s.com.x,
        };
        let px = |p: DVec3| {
            (
                (f64::from(W) / 2.0 + across(p) * scale) as i32,
                (f64::from(H) - 20.0 - (p.y - bottom) * scale) as i32,
            )
        };
        let ground = px(DVec3::ZERO).1;
        root.draw(&PathElement::new(
            vec![(0, ground), (W as i32, ground)],
            GROUND.stroke_width(2),
        ))
        .map_err(|e| format!("{e:?}"))?;
        for p in pieces(tree, &s.pose, view) {
            let width = ((2.0 * p.r * scale) as u32).max(2);
            let (a, b) = (px(p.a), px(p.b));
            let style = p.colour.filled();
            root.draw(&Circle::new(a, width / 2, style))
                .map_err(|e| format!("{e:?}"))?;
            root.draw(&Circle::new(b, width / 2, style))
                .map_err(|e| format!("{e:?}"))?;
            root.draw(&PathElement::new(vec![a, b], p.colour.stroke_width(width)))
                .map_err(|e| format!("{e:?}"))?;
        }
        // The backs of the chest and the pelvis.
        for name in ["thorax_2", "pelvis"] {
            let k = trace.names.iter().position(|n| n == name).expect("a link");
            let (at, rot) = s.pose[k];
            let l = &tree.links[k];
            let back = at + rot * (l.com - l.origin + DVec3::Y * 0.045);
            root.draw(&Circle::new(px(back), 5, BLACK.filled()))
                .map_err(|e| format!("{e:?}"))?;
        }
        let font = (FAMILY, 18).into_font().color(&BLACK);
        root.draw(&Text::new(
            format!("{label} · {:.3} s", s.t),
            (12, 10),
            font,
        ))
        .map_err(|e| format!("{e:?}"))?;
    }
    let mut file = format!("P6\n{W} {H}\n255\n").into_bytes();
    file.extend_from_slice(&rgb);
    std::fs::write(path, file).map_err(|e| format!("{}: {e}", path.display()))
}

/// The clip of `trace` from `view` as `out` (a GIF), a frame every `every` samples, `delay_cs` apart.
pub fn gif(
    tree: &Tree,
    trace: &Trace,
    view: View,
    label: &str,
    every: usize,
    delay_cs: u32,
    out: &Path,
) -> Result<(), String> {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        if register_font(FAMILY, FontStyle::Normal, FONT).is_err() {
            panic!("the bundled font does not parse");
        }
    });
    let dir = out.with_extension("frames");
    if dir.exists() {
        std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
    }
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    for (n, i) in (0..trace.samples.len()).step_by(every).enumerate() {
        frame(
            tree,
            trace,
            i,
            view,
            label,
            &dir.join(format!("{n:04}.ppm")),
        )?;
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
