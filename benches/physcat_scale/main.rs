//! Will the physics scale to a 31-body cat? Builds physcat's 18-body cat and 24- and 31-body cats with a
//! flexible spine, neck and tail (`model`), stands each on four paw spheres, and runs the same 4 s scene in
//! each engine setting: a 2 cm drop, a sideways push, then a travelling wave along the axial hinges.
//! Reports the step cost per 60 Hz game frame (four 240 Hz control steps) and how far the joints open.
//!
//! `cargo bench --bench physcat_scale -- [--quick] [--only <engine>] [--push <m/s>] [--wave <rad>] [--bodies <n>]
//! [--out <dir>]` (run through `heavy`).
//! `--quick` runs the 18-body cat only; `--only avian|rapier|ABA` one engine. `PHYSCAT_SCALE_TRACE=1` prints
//! each run's root height, trunk tilt, gap and sink every quarter second. With `--out` it writes `results.md`, `results.csv` and `scale.png` there.
//!
//! Engines: physcat's own two, stepped through its plant seam (`physcat`): avian3d as physcat runs it and
//! physcat's articulated-body solver (ABA); and rapier3d multibodies (`rapier`) as a reference. Reported
//! in `benches/physcat_scale/REPORT.md`.

mod model;
mod physcat;
mod rapier;

use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use bevy::math::{Quat, Vec3};

use model::Seg;

/// physcat's control rate, Hz (`PHYSICS_HZ`), and the game's frame rate: four steps per frame.
pub const CONTROL_HZ: f64 = 240.0;
pub const STEPS_PER_FRAME: usize = 4;
/// The scene, s, and the sideways push: at `PUSH_S`, every body gains `PUSH_MPS` along +X [E].
const SCENE_S: f32 = 4.0;
const PUSH_S: f32 = 1.0;
const PUSH_MPS: f32 = 0.15;
/// physcat's G1 joint gap limit, m (design §8, `gate.rs` `MAX_JOINT_GAP_M`).
const MAX_JOINT_GAP_M: f32 = 0.001;
/// The game's physics budget per 60 Hz frame, ms (the brief).
const BUDGET_MS: f64 = 2.0;
/// Runs per setting; the cost is the quietest run's (the machine is shared).
const REPEATS: usize = 3;

/// One engine set up with one cat.
pub trait Sim {
    /// One 240 Hz control step: set the hinge targets for time `t`, then step the physics.
    fn step(&mut self, t: f32);
    /// Each body's frame (its hinge) in world space.
    fn poses(&mut self) -> Vec<(Vec3, Quat)>;
    /// Adds `dv` to every body's velocity.
    fn push(&mut self, dv: Vec3);
    /// Each body's centre of mass velocity.
    fn velocities(&mut self) -> Vec<Vec3>;
}

/// One run's measures.
#[derive(Debug, Clone)]
struct Outcome {
    engine: &'static str,
    setting: String,
    bodies: usize,
    /// Step cost per game frame, ms: median and 95th percentile.
    ms_median: f64,
    ms_p95: f64,
    /// Largest hinge pivot gap, mm, and axis misalignment, deg, over the run.
    gap_mm: f32,
    axis_deg: f32,
    /// Deepest paw penetration, mm.
    sink_mm: f32,
    /// Push response: the centre of mass velocity along +X one step after the push, m/s (near `PUSH_MPS`).
    pushed: f32,
    /// How far the root has sunk from its start by the push, mm: the drop plus the stance's sag.
    sag_mm: f32,
    /// Stood the whole run: finite, trunk up, root height within 30% of its start [E].
    stood: bool,
}

impl Outcome {
    fn tight(&self) -> bool {
        self.gap_mm * 1e-3 < MAX_JOINT_GAP_M
    }
    fn stable(&self) -> bool {
        self.stood && self.tight()
    }
}

/// Runs the scene `REPEATS` times: measures from the first, cost from the quietest (lowest median).
fn run<S: Sim>(
    engine: &'static str,
    setting: String,
    segs: &[Seg],
    push_mps: f32,
    build: impl Fn() -> S,
) -> Outcome {
    let mut best = once(engine, setting.clone(), segs, push_mps, build());
    for _ in 1..REPEATS {
        let again = once(engine, setting.clone(), segs, push_mps, build());
        if again.ms_median < best.ms_median {
            best.ms_median = again.ms_median;
            best.ms_p95 = again.ms_p95;
        }
    }
    eprintln!("{}", row(&best));
    best
}

fn once(
    engine: &'static str,
    setting: String,
    segs: &[Seg],
    push_mps: f32,
    mut sim: impl Sim,
) -> Outcome {
    let steps = (SCENE_S * CONTROL_HZ as f32) as usize;
    let push_step = (PUSH_S * CONTROL_HZ as f32) as usize;
    let start = sim.poses();
    let root_y = start[0].0.y;
    let mut step_ms = Vec::with_capacity(steps);
    let (mut gap, mut axis, mut sink) = (0.0f32, 0.0f32, 0.0f32);
    let mut pushed = 0.0;
    let mut sag = 0.0;
    let mut stood = true;
    let trace = std::env::var("PHYSCAT_SCALE_TRACE").is_ok();
    for i in 0..steps {
        let t = i as f32 / CONTROL_HZ as f32;
        if i == push_step {
            sim.push(Vec3::X * push_mps);
            sag = (root_y - sim.poses()[0].0.y) * 1e3;
        }
        let clock = Instant::now();
        sim.step(t);
        step_ms.push(clock.elapsed().as_secs_f64() * 1e3);
        if i == push_step {
            let v = sim.velocities();
            let m = model::total_mass(segs);
            pushed = segs.iter().zip(&v).map(|(s, v)| s.mass * v.x).sum::<f32>() / m;
        }
        let poses = sim.poses();
        for (k, s) in segs.iter().enumerate() {
            let (at, rot) = poses[k];
            if !at.is_finite() || !rot.is_finite() {
                stood = false;
                continue;
            }
            if let Some(p) = s.parent {
                let (pat, prot) = poses[p];
                gap = gap.max((pat + prot * (s.origin - segs[p].origin)).distance(at) * 1e3);
                let a = (prot * s.axis).angle_between(rot * s.axis);
                axis = axis.max(a.to_degrees());
            }
            if let Some((c, r)) = s.paw {
                let y = (at + rot * (c - s.origin)).y;
                sink = sink.max((r - y) * 1e3);
            }
        }
        let (root, rot) = poses[0];
        if trace && i % 60 == 0 {
            eprintln!(
                "  t {t:.2}: root y {:.4} (start {root_y:.4}) up.y {:.3} gap {gap:.3} sink {sink:.2}",
                root.y,
                (rot * Vec3::Y).y
            );
            for (k, s) in segs.iter().enumerate() {
                let Some(p) = s.parent else { continue };
                let rel = poses[p].1.inverse() * poses[k].1;
                let theta = 2.0 * rel.xyz().dot(s.axis).atan2(rel.w);
                let want = model::target(segs, k, t);
                if (theta - want).abs() > 0.05 {
                    eprintln!("    {} at {theta:.3}, target {want:.3}", s.name);
                }
            }
        }
        if !root.is_finite() || (rot * Vec3::Y).y < 0.7 || (root.y - root_y).abs() > 0.3 * root_y {
            stood = false;
        }
    }
    let mut frames: Vec<f64> = step_ms
        .chunks(STEPS_PER_FRAME)
        .map(|c| c.iter().sum())
        .collect();
    frames.sort_by(f64::total_cmp);
    let at = |q: f64| frames[((frames.len() - 1) as f64 * q).round() as usize];
    Outcome {
        engine,
        setting,
        bodies: segs.len(),
        ms_median: at(0.5),
        ms_p95: at(0.95),
        gap_mm: if gap.is_finite() { gap } else { f32::INFINITY },
        axis_deg: axis,
        sink_mm: sink,
        pushed,
        sag_mm: sag,
        stood,
    }
}

fn row(o: &Outcome) -> String {
    format!(
        "| {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.2} | {:.2} | {:.1} | {:.2} | {} | {} |",
        o.bodies,
        o.engine,
        o.setting,
        o.ms_median,
        o.ms_p95,
        o.gap_mm,
        o.axis_deg,
        o.sink_mm,
        o.sag_mm,
        o.pushed,
        if o.stood { "yes" } else { "no" },
        match (o.stable(), o.ms_median <= BUDGET_MS) {
            (true, true) => "**yes, in budget**",
            (true, false) => "yes",
            (false, _) => "no",
        }
    )
}

const HEADER: &str = "| bodies | engine | setting | ms/frame (median) | ms/frame (p95) | max joint gap (mm) | max axis error (deg) | max paw sink (mm) | root drop at push (mm) | push response (m/s) | stood | stable (stood, gap < 1 mm) |\n|---|---|---|---|---|---|---|---|---|---|---|---|";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "--quick");
    let out = args
        .iter()
        .position(|a| a == "--out")
        .map(|i| PathBuf::from(&args[i + 1]));
    let sizes: Vec<usize> = match args.iter().position(|a| a == "--bodies") {
        Some(i) => vec![args[i + 1].parse().expect("--bodies n")],
        None if quick => vec![18],
        None => vec![18, 24, 31],
    };
    let only = args
        .iter()
        .position(|a| a == "--only")
        .map(|i| args[i + 1].clone());
    let push_mps = args
        .iter()
        .position(|a| a == "--push")
        .map_or(PUSH_MPS, |i| args[i + 1].parse().expect("--push m/s"));
    if let Some(i) = args.iter().position(|a| a == "--wave") {
        let _ = model::WAVE.set(args[i + 1].parse().expect("--wave rad"));
    }
    let wanted = |engine: &str| only.as_ref().is_none_or(|o| engine.contains(o.as_str()));
    eprintln!("{HEADER}");
    let mut results = Vec::new();
    for &n in &sizes {
        let segs = model::cat(n);
        for (substeps, iterations) in [(32, 3), (16, 3), (16, 6), (8, 6), (8, 12), (4, 12)] {
            if !wanted("avian") {
                break;
            }
            let setting = format!("{substeps} substeps × {iterations} joint passes");
            results.push(run("avian", setting, &segs, push_mps, || {
                physcat::avian(&segs, substeps, iterations)
            }));
        }
        for (iterations, pgs) in [(1, 1), (2, 1), (4, 1), (8, 1), (4, 2)] {
            if !wanted("rapier") {
                break;
            }
            let setting = format!("{iterations} iterations × {pgs} PGS");
            results.push(run("rapier multibody", setting, &segs, push_mps, || {
                rapier::Rapier::new(&segs, iterations, pgs)
            }));
        }
        for substeps in [2, 4, 8, 16] {
            if !wanted("ABA") {
                break;
            }
            let setting = format!("{substeps} substeps");
            results.push(run("physcat ABA", setting, &segs, push_mps, || {
                physcat::aba(&segs, substeps)
            }));
        }
    }
    let mut md = format!("{HEADER}\n");
    for o in &results {
        let _ = writeln!(md, "{}", row(o));
    }
    if wanted("avian") {
        let _ = writeln!(md);
        for substeps in [4, 32] {
            let ms = physcat::empty_avian_ms_per_frame(substeps, 240, REPEATS);
            let line = format!(
                "avian with an empty world (ground only), {substeps} substeps: {ms:.3} ms/frame"
            );
            eprintln!("{line}");
            let _ = writeln!(md, "{line}\n");
        }
    }
    println!("{md}");
    if let Some(dir) = out {
        std::fs::create_dir_all(&dir).expect("out dir");
        std::fs::write(dir.join("results.md"), &md).expect("write");
        let mut csv = String::from(
            "bodies,engine,setting,ms_median,ms_p95,gap_mm,axis_deg,sink_mm,sag_mm,pushed,stood,stable\n",
        );
        for o in &results {
            let _ = writeln!(
                csv,
                "{},{},{},{:.4},{:.4},{:.4},{:.3},{:.3},{:.2},{:.3},{},{}",
                o.bodies,
                o.engine,
                o.setting,
                o.ms_median,
                o.ms_p95,
                o.gap_mm,
                o.axis_deg,
                o.sink_mm,
                o.sag_mm,
                o.pushed,
                o.stood,
                o.stable()
            );
        }
        std::fs::write(dir.join("results.csv"), csv).expect("write");
        plot(&results, &dir.join("scale.png"));
    }
}

/// Two panels: each engine's cheapest stable setting's cost against body count, and every run's cost
/// against its joint gap.
fn plot(results: &[Outcome], path: &std::path::Path) {
    use plotters::prelude::*;
    use plotters::style::register_font;

    let _ = register_font(
        "sans-serif",
        FontStyle::Normal,
        include_bytes!("../../assets/fonts/NotoSans-Regular.ttf"),
    );
    let engines = [
        ("avian", RGBColor(31, 100, 200)),
        ("rapier multibody", RGBColor(220, 90, 40)),
        ("physcat ABA", RGBColor(40, 150, 70)),
    ];
    let (w, h) = (1600u32, 700u32);
    let mut rgb = vec![255u8; (w * h * 3) as usize];
    {
        let root = BitMapBackend::with_buffer(&mut rgb, (w, h)).into_drawing_area();
        let (left, right) = root.split_horizontally(w / 2);
        let top = results
            .iter()
            .map(|o| o.ms_median)
            .fold(BUDGET_MS, f64::max)
            * 1.1;
        let mut c = ChartBuilder::on(&left)
            .caption(
                "cheapest stable setting: ms per 60 Hz frame",
                ("sans-serif", 24),
            )
            .margin(16)
            .x_label_area_size(40)
            .y_label_area_size(60)
            .build_cartesian_2d(16f64..33f64, 0f64..top)
            .expect("chart");
        c.configure_mesh()
            .x_desc("bodies")
            .y_desc("ms / frame")
            .label_style(("sans-serif", 16))
            .draw()
            .expect("mesh");
        c.draw_series(LineSeries::new(
            [(16.0, BUDGET_MS), (33.0, BUDGET_MS)],
            BLACK.stroke_width(1),
        ))
        .expect("budget")
        .label("2 ms budget")
        .legend(|(x, y)| PathElement::new([(x, y), (x + 20, y)], BLACK));
        for (engine, color) in engines {
            let points: Vec<(f64, f64)> = [18, 24, 31]
                .iter()
                .filter_map(|n| {
                    results
                        .iter()
                        .filter(|o| o.engine == engine && o.bodies == *n && o.stable())
                        .map(|o| o.ms_median)
                        .min_by(f64::total_cmp)
                        .map(|ms| (*n as f64, ms))
                })
                .collect();
            c.draw_series(LineSeries::new(points.clone(), color.stroke_width(3)))
                .expect("line")
                .label(engine)
                .legend(move |(x, y)| PathElement::new([(x, y), (x + 20, y)], color));
            c.draw_series(points.iter().map(|p| Circle::new(*p, 5, color.filled())))
                .expect("points");
        }
        c.configure_series_labels()
            .background_style(WHITE)
            .border_style(BLACK)
            .label_font(("sans-serif", 16))
            .draw()
            .expect("legend");

        let mut c = ChartBuilder::on(&right)
            .caption(
                "every run: cost against max joint gap (31 bodies filled)",
                ("sans-serif", 24),
            )
            .margin(16)
            .x_label_area_size(40)
            .y_label_area_size(60)
            .build_cartesian_2d(
                (0.0005f64..100f64).log_scale(),
                (0.01f64..top.max(10.0)).log_scale(),
            )
            .expect("chart");
        c.configure_mesh()
            .x_desc("max joint gap, mm (floored at 0.001)")
            .y_desc("ms / frame")
            .label_style(("sans-serif", 16))
            .draw()
            .expect("mesh");
        c.draw_series(LineSeries::new(
            [(1.0, 0.01), (1.0, top.max(10.0))],
            BLACK.stroke_width(1),
        ))
        .expect("gap limit");
        c.draw_series(LineSeries::new(
            [(0.0005, BUDGET_MS), (100.0, BUDGET_MS)],
            BLACK.stroke_width(1),
        ))
        .expect("budget");
        for (engine, color) in engines {
            c.draw_series(results.iter().filter(|o| o.engine == engine).map(|o| {
                let p = (
                    f64::from(o.gap_mm.clamp(0.001, 99.0)),
                    o.ms_median.max(0.011),
                );
                let style = if o.bodies == 31 {
                    color.filled()
                } else {
                    color.stroke_width(2)
                };
                Circle::new(p, if o.stood { 6 } else { 3 }, style)
            }))
            .expect("points");
        }
    }
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for px in rgb.chunks(3) {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    let image = bevy::image::Image::new(
        bevy::render::render_resource::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        rgba,
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        bevy::asset::RenderAssetUsages::default(),
    );
    image
        .try_into_dynamic()
        .expect("image")
        .to_rgb8()
        .save(path)
        .expect("save");
    eprintln!("wrote {}", path.display());
}
