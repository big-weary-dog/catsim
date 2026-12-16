//! The proportions page: the cat at rest against the reference, drawn from the skeleton and the skin
//! themselves rather than a render. It shows:
//! - the skeleton (midline and left limbs) over the skin side-on, with each reference joint height
//!   (`rest_pose.derived_heights_m`) marked beside its joint and each limb segment's angle from vertical
//!   against the reference's mid-stance angle;
//! - the silhouette panel: the skin's side, top and front outlines over the reference's schematic ones
//!   (`body_shape.outlines`), at the same scale;
//! - the gallery's side-on photo, when there is one;
//! - the bone-ratio checks and every `body_shape` measure, failures in red.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use bevy::prelude::{Transform, Vec3};
use plotters::prelude::*;

use super::draw::{self, Area, FAIL, PAD, ROW_H, Rect, TEXT, WIDTH, err, font, sub};
use crate::analysis::metrics::{Metric, bone_ratios_of};
use crate::analysis::shape::{self, Skin};
use crate::cat::skeleton::{BONES, rest_root_space};
use crate::reference::CatReference;

const HEADER_H: u32 = 96;
const SIDE_H: u32 = 820;
pub(super) const SILHOUETTE_H: u32 = 420;
const SKIN: RGBColor = RGBColor(244, 196, 156);
const BONE: RGBColor = RGBColor(40, 40, 40);
const REFERENCE: RGBColor = RGBColor(200, 30, 30);

/// Projects a point of the skin onto a silhouette's plane, scaled as its reference outline.
type Project = Box<dyn Fn(Vec3) -> (f32, f32)>;

/// Reference joint heights: name in `rest_pose.derived_heights_m`, and the bone whose joint it is.
const HEIGHTS: [(&str, &str); 7] = [
    ("withers_scapula_top", "scapula_l"),
    ("shoulder_joint", "humerus_l"),
    ("elbow", "radius_l"),
    ("carpus", "front_paw_l"),
    ("hip_joint", "femur_l"),
    ("stifle", "tibia_l"),
    ("hock", "tarsus_l"),
];
/// Limb segments: name in `rest_pose.segment_angles_from_vertical_deg.midstance`, and their joints.
const SEGMENTS: [(&str, &str, &str); 6] = [
    ("humerus", "humerus_l", "radius_l"),
    ("radius", "radius_l", "front_paw_l"),
    ("metacarpus", "front_paw_l", "front_toes_l"),
    ("femur", "femur_l", "tibia_l"),
    ("tibia", "tibia_l", "tarsus_l"),
    ("metatarsus", "tarsus_l", "hind_paw_l"),
];

/// Draws the page to `path`, with `photo` (the gallery's side view) if it is given.
pub fn write(path: &Path, photo: Option<&Path>) -> Result<(), String> {
    let reference = CatReference::get();
    let rest = rest_root_space();
    let skin = Skin::rest();
    let table = metrics(reference, &rest, &skin);
    let side = Rect {
        x: PAD,
        y: PAD + HEADER_H + PAD,
        w: WIDTH - 2 * PAD,
        h: SIDE_H,
    };
    let cell = (WIDTH - 5 * PAD) / 4;
    let row = side.y + side.h + PAD;
    let cells: Vec<Rect> = (0..4)
        .map(|i| Rect {
            x: PAD + i * (cell + PAD),
            y: row,
            w: cell,
            h: SILHOUETTE_H,
        })
        .collect();
    let table_rect = Rect {
        x: PAD,
        y: row + SILHOUETTE_H + PAD,
        w: WIDTH - 2 * PAD,
        h: ROW_H * (table.len() as u32 + 1),
    };
    let (w, h) = (WIDTH, table_rect.y + table_rect.h + PAD);
    let mut buffer = vec![255u8; (w * h * 3) as usize];
    let photo = photo
        .map(|p| super::load_frame(p, cells[0].w, cells[0].h, "gallery, side"))
        .transpose()?;
    if let Some(frame) = &photo {
        draw::blit(&mut buffer, w, frame, &cells[0]);
    }
    draw::register();
    {
        let root = BitMapBackend::with_buffer(&mut buffer, (w, h)).into_drawing_area();
        let passed = table.iter().filter(|m| m.pass).count();
        root.draw(&Text::new(
            "Proportions · the cat at rest against the reference",
            (PAD as i32, PAD as i32),
            font(44, TEXT),
        ))
        .map_err(err)?;
        root.draw(&Text::new(
            format!("{passed} of {} checks pass", table.len()),
            (PAD as i32, PAD as i32 + 54),
            font(30, if passed < table.len() { FAIL } else { TEXT }),
        ))
        .map_err(err)?;
        side_view(&sub(&root, &side), reference, &rest, &skin)?;
        if let Some(frame) = &photo {
            root.draw(&Text::new(
                frame.label.clone(),
                (cells[0].x as i32 + 10, cells[0].y as i32 + 8),
                font(28, TEXT),
            ))
            .map_err(err)?;
        }
        silhouettes(&root, &cells[1..], reference, &skin)?;
        draw::draw_table(&sub(&root, &table_rect), &table)?;
        root.present().map_err(err)?;
    }
    super::save_rgb(path, w, h, buffer)
}

/// The rows of the table: the bone-ratio checks on the rest skeleton, then the shape measures.
fn metrics(
    reference: &CatReference,
    rest: &HashMap<&'static str, Transform>,
    skin: &Skin,
) -> Vec<Metric> {
    let map: BTreeMap<String, Transform> = rest.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    let mut out: Vec<Metric> = bone_ratios_of(&map)
        .into_iter()
        .map(|(id, value)| {
            let c = reference.check(id);
            Metric::new(id, value, c.min, c.max, "ratio")
                .from(format!("checks.{id} [{}]", c.src.join(", ")))
        })
        .collect();
    for (id, value) in shape::measure(skin) {
        let m = reference.shape(&id);
        let unit = if id.ends_with("_m") {
            "m"
        } else if id.ends_with("_deg") {
            "deg"
        } else {
            "ratio"
        };
        let band = Metric::new(id.as_str(), f64::from(value), m.range[0], m.range[1], unit);
        out.push(band.from(format!("body_shape [{}]", m.conf)));
    }
    out
}

/// Ranges for `area` holding `x` and `y` at one scale, with the data centred.
pub(super) fn equal_scale(area: &Area, x: (f64, f64), y: (f64, f64)) -> ((f64, f64), (f64, f64)) {
    let (w, h) = area.dim_in_pixel();
    let per_px = ((x.1 - x.0) / f64::from(w)).max((y.1 - y.0) / f64::from(h));
    let grow = |(lo, hi): (f64, f64), px: u32| {
        let room = (per_px * f64::from(px) - (hi - lo)) / 2.0;
        (lo - room, hi + room)
    };
    (grow(x, w), grow(y, h))
}

fn side_view(
    area: &Area,
    reference: &CatReference,
    rest: &HashMap<&'static str, Transform>,
    skin: &Skin,
) -> Result<(), String> {
    area.fill(&WHITE).map_err(err)?;
    let (title, inner) = area.split_vertically(48);
    title
        .draw(&Text::new(
            "Side-on: skeleton over the skin · red: reference joint height and mid-stance segment angle",
            (8, 8),
            font(28, TEXT),
        ))
        .map_err(err)?;
    let (x, y) = equal_scale(&inner, (-0.29, 0.54), (-0.01, 0.40));
    let mut chart = ChartBuilder::on(&inner)
        .margin(8)
        .build_cartesian_2d(x.0..x.1, y.0..y.1)
        .map_err(err)?;
    let at = |p: Vec3| (f64::from(p.z), f64::from(p.y));
    chart
        .draw_series(
            skin.triangles()
                .map(|t| Polygon::new(t.iter().map(|p| at(*p)).collect::<Vec<_>>(), SKIN.filled())),
        )
        .map_err(err)?;
    chart
        .draw_series(std::iter::once(PathElement::new(
            vec![(x.0, 0.0), (x.1, 0.0)],
            BONE.stroke_width(1),
        )))
        .map_err(err)?;
    let shown = |name: &str| !name.ends_with("_r");
    for bone in BONES.iter().filter(|b| shown(b.name)) {
        let Some(parent) = bone.parent else { continue };
        chart
            .draw_series(std::iter::once(PathElement::new(
                vec![
                    at(rest[parent].translation),
                    at(rest[bone.name].translation),
                ],
                BONE.stroke_width(3),
            )))
            .map_err(err)?;
    }
    chart
        .draw_series(
            BONES
                .iter()
                .filter(|b| shown(b.name))
                .map(|b| Circle::new(at(rest[b.name].translation), 4, BONE.filled())),
        )
        .map_err(err)?;
    for (name, bone) in HEIGHTS {
        let want = reference.value(&format!("rest_pose.derived_heights_m.{name}"));
        let joint = rest[bone].translation;
        let z = f64::from(joint.z);
        chart
            .draw_series(std::iter::once(PathElement::new(
                vec![(z - 0.025, want), (z + 0.025, want)],
                REFERENCE.stroke_width(3),
            )))
            .map_err(err)?;
        chart
            .draw_series(std::iter::once(Text::new(
                format!(
                    "{} {:.1} / {:.1} cm",
                    name.split('_').next().unwrap_or(name),
                    joint.y * 100.0,
                    want * 100.0
                ),
                (z + 0.03, want + 0.004),
                font(20, REFERENCE),
            )))
            .map_err(err)?;
    }
    let mid = &reference
        .rest_pose
        .segment_angles_from_vertical_deg
        .midstance;
    for (name, a, b) in SEGMENTS {
        let (a, b) = (rest[a].translation, rest[b].translation);
        let d = b - a;
        // From vertical, positive with the distal end in front (-Z).
        let deg = (-d.z).atan2(-d.y).to_degrees();
        let middle = a.lerp(b, 0.5);
        chart
            .draw_series(std::iter::once(Text::new(
                format!("{name} {deg:+.0}° / {:+.0}°", mid[name]),
                (f64::from(middle.z) - 0.075, f64::from(middle.y)),
                font(20, REFERENCE),
            )))
            .map_err(err)?;
    }
    Ok(())
}

/// The silhouette panel: the skin's side, top and front outlines over the reference's, one per cell of
/// `cells`, at the same scale.
pub(super) fn silhouettes(
    root: &Area,
    cells: &[Rect],
    reference: &CatReference,
    skin: &Skin,
) -> Result<(), String> {
    let outlines = &reference.body_shape.outlines;
    let (nose, tail, withers) = skin.frame();
    let body = tail - nose;
    // Side and top over head-body length from the nose tip; front over the withers' height.
    let views: [(&str, &Vec<[f64; 2]>, Project); 3] = [
        (
            "side",
            &outlines.side,
            Box::new(move |p: Vec3| ((p.z - nose) / body, p.y / body)),
        ),
        (
            "top",
            &outlines.top,
            Box::new(move |p: Vec3| ((p.z - nose) / body, -p.x / body)),
        ),
        (
            "front",
            &outlines.front,
            Box::new(move |p: Vec3| (-p.x / withers, p.y / withers)),
        ),
    ];
    for ((name, outline, project), rect) in views.iter().zip(cells) {
        silhouette(&sub(root, rect), name, outline, skin, project)?;
    }
    Ok(())
}

/// One silhouette: the skin's triangles projected by `project`, under the reference `outline`.
fn silhouette(
    area: &Area,
    name: &str,
    outline: &[[f64; 2]],
    skin: &Skin,
    project: &dyn Fn(Vec3) -> (f32, f32),
) -> Result<(), String> {
    area.fill(&WHITE).map_err(err)?;
    let (title, inner) = area.split_vertically(40);
    title
        .draw(&Text::new(
            format!("{name}: skin, reference in red"),
            (8, 6),
            font(26, TEXT),
        ))
        .map_err(err)?;
    let at = |p: Vec3| {
        let (x, y) = project(p);
        (f64::from(x), f64::from(y))
    };
    let mut points: Vec<(f64, f64)> = skin.triangles().flatten().map(|p| at(*p)).collect();
    points.extend(outline.iter().map(|p| (p[0], p[1])));
    let bounds = |f: fn(&(f64, f64)) -> f64| {
        points
            .iter()
            .map(f)
            .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)))
    };
    let (x, y) = equal_scale(&inner, bounds(|p| p.0), bounds(|p| p.1));
    let mut chart = ChartBuilder::on(&inner)
        .margin(8)
        .build_cartesian_2d(x.0..x.1, y.0..y.1)
        .map_err(err)?;
    chart
        .draw_series(
            skin.triangles()
                .map(|t| Polygon::new(t.iter().map(|p| at(*p)).collect::<Vec<_>>(), SKIN.filled())),
        )
        .map_err(err)?;
    let mut line: Vec<(f64, f64)> = outline.iter().map(|p| (p[0], p[1])).collect();
    line.extend(line.first().copied());
    chart
        .draw_series(std::iter::once(PathElement::new(
            line,
            REFERENCE.stroke_width(3),
        )))
        .map_err(err)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_has_the_ratios_and_every_shape_measure() {
        let reference = CatReference::get();
        let rows = metrics(reference, &rest_root_space(), &Skin::rest());
        assert_eq!(rows.len(), 5 + reference.body_shape.measures.len());
        assert!(rows.iter().all(|m| m.value.is_finite()));
    }

    #[test]
    fn equal_scale_keeps_one_scale_and_holds_the_data() {
        let mut buffer = vec![0u8; 400 * 100 * 3];
        let area = BitMapBackend::with_buffer(&mut buffer, (400, 100)).into_drawing_area();
        let (x, y) = equal_scale(&area, (0.0, 1.0), (0.0, 1.0));
        assert!(((x.1 - x.0) / 400.0 - (y.1 - y.0) / 100.0).abs() < 1e-9);
        assert!(x.0 <= 0.0 && x.1 >= 1.0 && y.0 <= 0.0 && y.1 >= 1.0);
    }
}
