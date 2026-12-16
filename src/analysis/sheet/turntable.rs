//! The turntable page: the cat-gallery's front, three-quarter, side and top views of the skin before
//! and after a change (the `before` folder beside the run's pictures, when there is one), over the
//! silhouette panel of the skin as it is now against the reference's outlines.

use std::path::Path;

use plotters::prelude::*;

use super::draw::{self, PAD, Rect, TEXT, WIDTH, err, font};
use super::proportions::{SILHOUETTE_H, silhouettes};
use crate::analysis::shape::Skin;
use crate::reference::CatReference;

/// The views, by label and the gallery picture they are.
const VIEWS: [(&str, &str); 4] = [
    ("front", "turn-000"),
    ("three-quarter", "turn-045"),
    ("side", "turn-090"),
    ("top", "top"),
];
const ROW_LABEL_H: u32 = 44;

/// The gallery picture `view` in the folder `dir`.
fn picture(dir: &Path, view: &str) -> std::path::PathBuf {
    dir.join(format!("cat-gallery-{view}.png"))
}

/// Draws the page to `path` from the gallery pictures in `after` and, if given, `before`.
pub fn write(path: &Path, after: &Path, before: Option<&Path>) -> Result<(), String> {
    let cell_w = (WIDTH - 5 * PAD) / 4;
    let cell_h = cell_w * 9 / 16;
    let mut rows: Vec<(&str, &Path)> = Vec::new();
    if let Some(before) = before {
        rows.push(("before", before));
    }
    rows.push(("after", after));
    let mut y = PAD;
    let mut cells = Vec::new();
    let mut labels = Vec::new();
    for (label, dir) in &rows {
        labels.push((*label, y));
        y += ROW_LABEL_H;
        for (i, (name, view)) in VIEWS.iter().enumerate() {
            let rect = Rect {
                x: PAD + i as u32 * (cell_w + PAD),
                y,
                w: cell_w,
                h: cell_h,
            };
            cells.push((format!("{label}: {name}"), picture(dir, view), rect));
        }
        y += cell_h + PAD;
    }
    let silhouette_y = y + ROW_LABEL_H;
    let silhouette: Vec<Rect> = (0..3)
        .map(|i| Rect {
            x: PAD + i * (cell_w + PAD),
            y: silhouette_y,
            w: cell_w,
            h: SILHOUETTE_H,
        })
        .collect();
    let (w, h) = (WIDTH, silhouette_y + SILHOUETTE_H + PAD);
    let mut buffer = vec![255u8; (w * h * 3) as usize];
    let frames = cells
        .iter()
        .map(|(label, file, rect)| super::load_frame(file, rect.w, rect.h, label))
        .collect::<Result<Vec<_>, String>>()?;
    for (frame, (_, _, rect)) in frames.iter().zip(&cells) {
        draw::blit(&mut buffer, w, frame, rect);
    }
    draw::register();
    {
        let root = BitMapBackend::with_buffer(&mut buffer, (w, h)).into_drawing_area();
        for (label, top) in &labels {
            root.draw(&Text::new(
                format!("Cat gallery, {label}"),
                (PAD as i32, *top as i32 + 4),
                font(32, TEXT),
            ))
            .map_err(err)?;
        }
        root.draw(&Text::new(
            "Silhouettes: the skin as it is now against the reference outlines",
            (PAD as i32, silhouette_y as i32 - ROW_LABEL_H as i32 + 4),
            font(32, TEXT),
        ))
        .map_err(err)?;
        silhouettes(&root, &silhouette, CatReference::get(), &Skin::rest())?;
        root.present().map_err(err)?;
    }
    super::save_rgb(path, w, h, buffer)
}
