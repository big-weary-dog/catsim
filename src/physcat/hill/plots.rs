//! `cargo test hill_plots -- --ignored`: the model's curves as PNGs in `HILL_PLOTS` (default `shots/hill`).

use bevy::asset::RenderAssetUsages;
use bevy::prelude::Image;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use plotters::prelude::*;
use plotters::style::register_font;

use super::geometry::Joint;
use super::tests::ssc_cycle;
use super::{MUSCLES, joint_torques, model};

pub(crate) type Series = (String, RGBColor, Vec<(f64, f64)>);

pub(crate) const COLORS: [RGBColor; 6] = [
    RGBColor(31, 100, 200),
    RGBColor(220, 90, 40),
    RGBColor(120, 60, 160),
    RGBColor(40, 150, 70),
    RGBColor(200, 40, 120),
    RGBColor(90, 90, 90),
];

pub(crate) fn chart(
    area: &DrawingArea<BitMapBackend, plotters::coord::Shift>,
    caption: &str,
    x_desc: &str,
    x: std::ops::Range<f64>,
    y: std::ops::Range<f64>,
    series: Vec<Series>,
) {
    let mut c = ChartBuilder::on(area)
        .caption(caption, ("sans-serif", 22))
        .margin(14)
        .x_label_area_size(40)
        .y_label_area_size(60)
        .build_cartesian_2d(x, y)
        .unwrap();
    c.configure_mesh()
        .x_desc(x_desc)
        .label_style(("sans-serif", 16))
        .draw()
        .unwrap();
    for (label, color, pts) in series {
        c.draw_series(LineSeries::new(pts, color.stroke_width(2)))
            .unwrap()
            .label(label)
            .legend(move |(x, y)| PathElement::new([(x, y), (x + 20, y)], color.stroke_width(4)));
    }
    c.configure_series_labels()
        .border_style(BLACK)
        .background_style(WHITE.mix(0.85))
        .label_font(("sans-serif", 15))
        .draw()
        .unwrap();
}

fn save(
    name: &str,
    w: u32,
    h: u32,
    draw: impl FnOnce(&DrawingArea<BitMapBackend, plotters::coord::Shift>),
) {
    let dir = std::env::var("HILL_PLOTS").unwrap_or_else(|_| "shots/hill".into());
    save_in(&dir, name, w, h, draw);
}

/// `w`×`h` px of `draw` as `dir/name.png`.
pub(crate) fn save_in(
    dir: &str,
    name: &str,
    w: u32,
    h: u32,
    draw: impl FnOnce(&DrawingArea<BitMapBackend, plotters::coord::Shift>),
) {
    std::fs::create_dir_all(dir).unwrap();
    let mut rgb = vec![255u8; (w * h * 3) as usize];
    {
        let root = BitMapBackend::with_buffer(&mut rgb, (w, h)).into_drawing_area();
        draw(&root);
        root.present().unwrap();
    }
    let rgba: Vec<u8> = rgb
        .chunks(3)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    let path = format!("{dir}/{name}.png");
    Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
    .try_into_dynamic()
    .unwrap()
    .to_rgb8()
    .save(&path)
    .unwrap();
    eprintln!("wrote {path}");
}

pub(crate) fn range(n: usize, a: f64, b: f64) -> impl Iterator<Item = f64> {
    (0..=n).map(move |k| a + (b - a) * k as f64 / n as f64)
}

#[test]
#[ignore = "writes PNGs"]
fn hill_plots() {
    let _ = register_font(
        "sans-serif",
        FontStyle::Normal,
        include_bytes!("../../../assets/fonts/NotoSans-Regular.ttf"),
    );
    let m = model();
    let find = |id: &str| m.muscles.iter().position(|mu| mu.id == id).unwrap();
    let p = &m.passive;

    save("hill-curves", 1400, 1000, |root| {
        let panels = root.split_evenly((2, 2));
        let sol = &m.muscles[find("SOL")].curves;
        let mg = &m.muscles[find("MG")].curves;
        chart(
            &panels[0],
            "force-length (Cheng 2000), fibre length / L0",
            "L / L0",
            0.4..1.8,
            -0.2..1.6,
            vec![
                (
                    "FL slow".into(),
                    COLORS[0],
                    range(200, 0.4, 1.8).map(|l| (l, sol.fl(l))).collect(),
                ),
                (
                    "FL fast".into(),
                    COLORS[1],
                    range(200, 0.4, 1.8).map(|l| (l, mg.fl(l))).collect(),
                ),
                (
                    "FPE2".into(),
                    COLORS[2],
                    range(200, 0.4, 1.8).map(|l| (l, p.fpe2(l))).collect(),
                ),
                (
                    "FPE1 (L/Lmax)".into(),
                    COLORS[3],
                    range(200, 0.4, 1.8).map(|l| (l, p.fpe1(l, 0.0))).collect(),
                ),
            ],
        );
        chart(
            &panels[1],
            "force-velocity at L0: soleus 4.8, MG 12.8 L0/s (Spector via Cheng)",
            "fibre speed (L0/s, + lengthening)",
            -13.0..5.0,
            0.0..1.8,
            vec![
                (
                    "SOL".into(),
                    COLORS[0],
                    range(400, -4.8, 5.0).map(|v| (v, sol.fv(v, 1.0))).collect(),
                ),
                (
                    "MG".into(),
                    COLORS[1],
                    range(400, -12.8, 5.0).map(|v| (v, mg.fv(v, 1.0))).collect(),
                ),
            ],
        );
        chart(
            &panels[2],
            "tendon FSE (Cheng 2000): 3.7% strain at F0",
            "tendon strain from slack",
            -0.01..0.06,
            0.0..1.8,
            vec![(
                "FSE".into(),
                COLORS[0],
                range(200, -0.01, 0.06)
                    .map(|e| (e, p.fse(p.ltr * (1.0 + e))))
                    .collect(),
            )],
        );
        let ssc = ssc_cycle(0.3).2;
        chart(
            &panels[3],
            "[E] MG hop-like cycle: tendon force against tendon length",
            "tendon length (mm)",
            ssc.iter().map(|s| s.2 * 1e3).fold(f64::MAX, f64::min) - 0.2
                ..ssc.iter().map(|s| s.2 * 1e3).fold(f64::MIN, f64::max) + 0.2,
            0.0..ssc.iter().map(|s| s.1).fold(0.0, f64::max) * 1.1,
            vec![(
                "F (N)".into(),
                COLORS[1],
                ssc.iter().map(|s| (s.2 * 1e3, s.1)).collect(),
            )],
        );
    });

    save("hill-torque-angle", 1400, 1000, |root| {
        let panels = root.split_evenly((2, 2));
        let sweep = |ids: &[&str], joint: Joint, a: f64, b: f64| -> Vec<(f64, f64)> {
            let mut act = [0.0; MUSCLES];
            for id in ids {
                act[find(id)] = 1.0;
            }
            range(140, a, b)
                .map(|d| {
                    let mut q = [90.0, 100.0, 110.0, 105.0, 96.0].map(f64::to_radians);
                    q[joint.index()] = d.to_radians();
                    let pas = joint_torques(&q, &[0.0; 5], &[0.0; MUSCLES])[joint.index()];
                    (d, joint_torques(&q, &[0.0; 5], &act)[joint.index()] - pas)
                })
                .collect()
        };
        let one = |ids: &[&str], joint, a, b| -> Vec<Series> {
            ids.iter()
                .enumerate()
                .map(|(i, id)| ((*id).into(), COLORS[i], sweep(&[id], joint, a, b)))
                .collect()
        };
        let mut ankle = one(&["SOL", "MG", "PLA", "TA"], Joint::Ankle, 40.0, 170.0);
        ankle.push((
            "SOL+MG+PLA".into(),
            BLACK,
            sweep(&["SOL", "MG", "PLA"], Joint::Ankle, 40.0, 170.0),
        ));
        chart(
            &panels[0],
            "[E] ankle: active torque at full activation, knee 100",
            "ankle (deg)",
            40.0..170.0,
            -1.0..3.0,
            ankle,
        );
        chart(
            &panels[1],
            "[E] knee: hip 90, ankle 110",
            "knee (deg)",
            30.0..165.0,
            -4.0..5.0,
            one(
                &["RF", "VL", "VM", "VI", "HAM", "SMP", "MG", "LG", "PLA"],
                Joint::Knee,
                30.0,
                165.0,
            ),
        );
        chart(
            &panels[2],
            "[E] hip: knee 100",
            "hip (deg)",
            35.0..165.0,
            -3.0..6.0,
            one(
                &["IP", "RF", "BFA", "HAM", "AM", "SMA", "SMP"],
                Joint::Hip,
                35.0,
                165.0,
            ),
        );
        let mut fore = one(&["SHP", "SHR", "BB", "TLONG"], Joint::Shoulder, 40.0, 160.0);
        fore.extend(
            one(&["ELE", "ELF"], Joint::Elbow, 40.0, 160.0)
                .into_iter()
                .map(|(n, _, s)| {
                    (
                        format!("{n} (elbow)"),
                        if n == "ELE" { COLORS[4] } else { COLORS[5] },
                        s,
                    )
                }),
        );
        chart(
            &panels[3],
            "fore: shoulder units (shoulder), elbow units (elbow)",
            "joint (deg)",
            40.0..160.0,
            -6.0..8.0,
            fore,
        );
    });

    save("hill-moment-arms", 1400, 500, |root| {
        let panels = root.split_evenly((1, 2));
        let arm = |id: &str, joint: Joint, a: f64, b: f64| -> Vec<(f64, f64)> {
            let mu = &m.muscles[find(id)];
            range(100, a, b)
                .map(|d| {
                    let mut q = [90.0, 100.0, 110.0, 105.0, 96.0].map(f64::to_radians);
                    q[joint.index()] = d.to_radians();
                    (d, mu.arm(joint, &q) * 1e3)
                })
                .collect()
        };
        chart(
            &panels[0],
            "shoulder moment arms (mm), walking 87-124",
            "shoulder (deg)",
            60.0..150.0,
            -16.0..14.0,
            ["SHP", "SHR", "BB", "TLONG"]
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    (
                        (*id).into(),
                        COLORS[i],
                        arm(id, Joint::Shoulder, 60.0, 150.0),
                    )
                })
                .collect(),
        );
        chart(
            &panels[1],
            "elbow moment arms (mm), walking 78.5-113.5",
            "elbow (deg)",
            50.0..140.0,
            -14.0..14.0,
            ["ELE", "ELF", "BB", "TLONG"]
                .iter()
                .enumerate()
                .map(|(i, id)| ((*id).into(), COLORS[i], arm(id, Joint::Elbow, 50.0, 140.0)))
                .collect(),
        );
    });
}
