//! A jump's side view, seen from the cat's right: each body a line from its hinge to its child's (or, at a
//! chain's end, through its centre of mass), the paws as circles, the ground and the ledge, the centre of
//! mass as a dot. Frames are PNGs; the measurement turns them into GIFs with ImageMagick.

use std::path::Path;

use bevy::asset::RenderAssetUsages;
use bevy::image::Image;
use bevy::math::DVec3;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use plotters::prelude::*;
use plotters::style::register_font;

use super::measure::paws;
use crate::physcat::aba::solver::Aba;

/// A frame's size, px, and its scale, px per metre.
pub const W: u32 = 640;
pub const H: u32 = 480;
const SCALE: f64 = 300.0;
/// The frames' font: the sheets' bundled Noto Sans (`assets/fonts/OFL.txt`), under its own family name.
const FAMILY: &str = "jump-sans";
const FONT: &[u8] = include_bytes!("../../../assets/fonts/NotoSans-Regular.ttf");

/// What a frame draws of the cat at one moment.
#[derive(Debug, Clone)]
pub struct Pose {
    pub bones: Vec<(DVec3, DVec3, bool)>,
    pub paws: Vec<(DVec3, f64, bool)>,
    pub com: DVec3,
    pub label: String,
}

impl Pose {
    /// The cat as `aba` holds it now; `label` heads the frame.
    pub fn of(aba: &mut Aba, com: DVec3, label: String) -> Self {
        let states = aba.states();
        let links = &aba.tree.links;
        // A body's far end: its first body descendant's hinge, else twice its centre of mass.
        let mut bones = Vec::new();
        for (i, l) in links.iter().enumerate() {
            if !l.is_body() {
                continue;
            }
            let (at, rot) = (states[i].0, states[i].1);
            let child = (i + 1..links.len()).find(|&c| {
                links[c].is_body()
                    && {
                        let mut p = links[c].parent;
                        while let Some(k) = p {
                            if links[k].is_body() {
                                break;
                            }
                            p = links[k].parent;
                        }
                        p == Some(i)
                    }
                    && !links[c].name.contains("carrier")
            });
            let end = match child {
                Some(c) => states[c].0,
                None => at + rot * (2.0 * (l.com - l.origin)),
            };
            let far = l.name.ends_with("_l");
            bones.push((at, end, far));
        }
        let paws = paws(aba)
            .iter()
            .enumerate()
            .map(|(leg, (c, r))| (*c, *r, leg % 2 == 0))
            .collect();
        Self {
            bones,
            paws,
            com,
            label,
        }
    }
}

/// Draws `pose` with the ledges `boxes` ((near face z, far face z, top y)), the view centred at `centre`
/// (z, y), and saves it at `path`.
pub fn save(
    pose: &Pose,
    boxes: &[(f64, f64, f64)],
    centre: (f64, f64),
    path: &Path,
) -> Result<(), String> {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        if register_font(FAMILY, FontStyle::Normal, FONT).is_err() {
            panic!("the bundled font does not parse");
        }
    });
    let mut rgb = vec![255u8; (W * H * 3) as usize];
    {
        let root = BitMapBackend::with_buffer(&mut rgb, (W, H)).into_drawing_area();
        // The cat faces −Z: forward is to the right.
        let px = |z: f64, y: f64| -> (i32, i32) {
            (
                (f64::from(W) / 2.0 + (centre.0 - z) * SCALE) as i32,
                (f64::from(H) * 0.75 - (y - centre.1) * SCALE) as i32,
            )
        };
        let err = |e: DrawingAreaErrorKind<_>| e.to_string();
        let grey = RGBColor(200, 200, 205);
        for (near, far, top) in boxes {
            root.draw(&Rectangle::new(
                [px(*near, *top), px(*far, 0.0)],
                grey.filled(),
            ))
            .map_err(err)?;
        }
        root.draw(&PathElement::new(
            vec![px(centre.0 + 5.0, 0.0), px(centre.0 - 5.0, 0.0)],
            BLACK.stroke_width(2),
        ))
        .map_err(err)?;
        for far in [true, false] {
            let color = if far {
                RGBColor(150, 170, 220)
            } else {
                RGBColor(20, 50, 140)
            };
            for (a, b, f) in &pose.bones {
                if *f == far {
                    root.draw(&PathElement::new(
                        vec![px(a.z, a.y), px(b.z, b.y)],
                        color.stroke_width(4),
                    ))
                    .map_err(err)?;
                }
            }
            for (c, r, f) in &pose.paws {
                if *f == far {
                    root.draw(&Circle::new(
                        px(c.z, c.y),
                        (r * SCALE) as i32,
                        color.filled(),
                    ))
                    .map_err(err)?;
                }
            }
        }
        root.draw(&Circle::new(px(pose.com.z, pose.com.y), 5, RED.filled()))
            .map_err(err)?;
        root.draw(&Text::new(
            pose.label.clone(),
            (12, 10),
            (FAMILY, 20).into_font().color(&BLACK),
        ))
        .map_err(err)?;
        root.present().map_err(err)?;
    }
    let rgba: Vec<u8> = rgb
        .chunks(3)
        .flat_map(|c| [c[0], c[1], c[2], 255])
        .collect();
    Image::new(
        Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
    .try_into_dynamic()
    .map_err(|e| e.to_string())?
    .to_rgb8()
    .save(path)
    .map_err(|e| e.to_string())
}
