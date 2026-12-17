//! The landing's drops and gates, on the engine at physcat's rate (240 Hz × 2 substeps): the 31-body cat,
//! its paws on the pad, released at rest nose down (`PITCH_RAD`) with its lowest paw `height` over flat
//! ground or over a ledge whose edge is `LEDGE_EDGE_M` ahead of its fore paws.
//!
//! `landing_gates` runs every drop and asserts the gates; `landing_report` (ignored, with
//! `PHYSCAT_LANDING_OUT` set) writes the table and the side-view clips:
//!
//!     PHYSCAT_LANDING_OUT=$PWD/out HEAVY_NOBROWSER=1 heavy cargo test --release physcat::landing -- --ignored --nocapture

use std::path::PathBuf;

use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;

use super::{Landing, Tuning, centre_of_mass, ground_under, sternum};
use crate::analysis::metrics::UPRIGHT_DEG;
use crate::physcat::PHYSICS_HZ;
use crate::physcat::aba::harness;
use crate::physcat::plant;
use crate::physcat::aba::model::Tree;
use crate::physcat::aba::solver::{Aba, Pad, Settings};
use crate::physcat::aba::world::Obstacle;
use crate::reference::CatReference;
use crate::telemetry::record::{LastPaws, Record, RecordKind, SCHEMA_VERSION, Telemetry};

/// The release's nose-down pitch, rad [E]: Wang 2019's cats fall from a flip board, which tips them nose
/// down; the landing's fore-first order (`landing.contact_order`) follows from it.
pub const PITCH_RAD: f64 = 0.25;
/// The ledge: its top over the ground, m, and its edge ahead of where the fore paws touch down in the same
/// drop onto flat ground, m [E].
pub const LEDGE_TOP_M: f64 = 0.3;
pub const LEDGE_EDGE_M: f64 = 0.03;
/// Every drop runs this long after its first touchdown, s.
pub const AFTER_S: f64 = 1.5;
/// Standing: every paw loaded, the trunk within `UPRIGHT_DEG` of upright, the centre of mass slower than
/// `STILL_MPS` and at least `HEIGHT_SHARE` of its standing height over the paws' surface [E].
pub const STILL_MPS: f64 = 0.05;
pub const HEIGHT_SHARE: f64 = 0.85;
/// A hinge may sit past its stop by at most this, rad: the limit rows' own give [E].
pub const RANGE_SLACK_RAD: f64 = 0.01;
/// A force plate's view: the peak of `PLATE_S` means [E: plates read near 100 Hz], as the engine's report.
pub const PLATE_S: f64 = 0.010;

/// Wang 2019's heights, m: the gated ones.
pub const WANG_M: [f64; 4] = [0.3, 0.5, 0.7, 0.9];

/// Where the cat lands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Surface {
    Flat,
    Ledge,
}

impl Surface {
    /// The landing surface's height, m.
    pub fn top(self) -> f64 {
        match self {
            Surface::Flat => 0.0,
            Surface::Ledge => LEDGE_TOP_M,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Surface::Flat => "flat",
            Surface::Ledge => "ledge",
        }
    }
}

/// A drop's measures.
#[derive(Debug, Clone)]
pub struct Drop {
    pub height: f64,
    pub surface: Surface,
    /// Per leg: peak vertical force over the substeps and of the plate means, BW.
    pub peak: [f64; 4],
    pub plate: [f64; 4],
    pub touchdown: [Option<f64>; 4],
    pub preactivated: [Option<f64>; 4],
    /// Hind touchdown after fore, s (earliest of each pair).
    pub fore_lead: Option<f64>,
    /// Fore buffering: from the first fore touchdown to the fore elbows' deepest flexion, s.
    pub fore_buffer: Option<f64>,
    /// The worst overrun of any hinge past its range, rad, and its link.
    pub overrun: (f64, String),
    /// Elbow flexion range during absorption, deg.
    pub elbow_rom_deg: f64,
    /// The sternum's least height over the surface under it, m.
    pub sternum: f64,
    /// When the cat stood for good, s after its first touchdown.
    pub stood: Option<f64>,
    pub telemetry: Telemetry,
}

/// The cat standing on level ground, as the engine's bench stands it.
pub fn standing(settings: Settings) -> Aba {
    harness::stance(Tree::anatomy31(), settings, Vec::new(), Vec3::ZERO)
}

/// The cat posed for the drop: standing, turned `PITCH_RAD` nose down about its centre of mass, its lowest
/// paw `height` over the landing surface; and the obstacles. A ledge's edge is at `edge_z`.
pub fn release(height: f64, surface: Surface, edge_z: f64, settings: Settings) -> Aba {
    let mut aba = standing(settings);
    // Turn about the centre of mass (the cat faces −Z; a turn about −X takes the nose down).
    let turn = DQuat::from_rotation_x(-PITCH_RAD);
    let states = aba.states();
    let (_, com, _) = centre_of_mass(&aba, &states);
    aba.root_at = com + turn * (aba.root_at - com);
    aba.root_rot = (turn * aba.root_rot).normalize();
    let control = Landing::new(&aba, &mut standing(settings), Tuning::default());
    let states = aba.states();
    let paws = control.paws(&aba, &states);
    let lowest = paws.iter().map(|p| p.0.y).fold(f64::INFINITY, f64::min);
    aba.root_at.y += surface.top() + height - lowest;
    aba.obstacles = vec![plant::ground()];
    if surface == Surface::Ledge {
        let edge = edge_z;
        let depth = 1.0;
        aba.obstacles.push(Obstacle::cuboid(
            DVec3::new(0.0, LEDGE_TOP_M / 2.0, edge + depth / 2.0),
            DVec3::new(1.0, LEDGE_TOP_M, depth),
            DQuat::IDENTITY,
        ));
    }
    aba
}

/// Where the foremost fore paw touches down in the same drop onto flat ground, z.
fn fore_touchdown_z(height: f64, tuning: Tuning) -> f64 {
    let s = settings();
    let mut aba = release(height, Surface::Flat, 0.0, s);
    let mut control = Landing::new(&aba, &mut standing(s), tuning);
    let dt = 1.0 / PHYSICS_HZ;
    for _ in 0..(3.0 / dt) as usize {
        control.step(&mut aba, dt);
        aba.step(dt);
        let states = aba.states();
        let paws = control.paws(&aba, &states);
        if aba.paw_forces[0].y > 0.0 || aba.paw_forces[1].y > 0.0 {
            return paws[0].0.z.min(paws[1].0.z);
        }
    }
    panic!("no fore touchdown from {height} m");
}

/// The engine's settings for the drops: its defaults, paws on the pad.
pub fn settings() -> Settings {
    Settings {
        pad: Some(Pad::cat()),
        ..Settings::default()
    }
}

/// One drop, the controller stepping at `PHYSICS_HZ` and the engine at `settings().substeps` per step.
/// Each substep is stepped on its own (the same motion: drives are set once a step) to read its paw forces.
pub fn drop(height: f64, surface: Surface, tuning: Tuning) -> Drop {
    let s = settings();
    let substeps = s.substeps;
    let edge_z = match surface {
        Surface::Flat => 0.0,
        Surface::Ledge => fore_touchdown_z(height, tuning) - LEDGE_EDGE_M,
    };
    let mut aba = release(
        height,
        surface,
        edge_z,
        Settings {
            substeps: 1,
            ..s
        },
    );
    let mut stand = standing(s);
    let mut control = Landing::new(&aba, &mut stand, tuning);
    let weight = control.weight();
    let dt = 1.0 / PHYSICS_HZ;
    let h = dt / f64::from(substeps);
    let sternum = sternum(&aba);
    let elbows: Vec<usize> = ["forearm_l", "forearm_r"]
        .iter()
        .map(|n| aba.tree.links.iter().position(|l| l.name == *n).expect("elbow"))
        .collect();
    let standing_com = {
        let states = stand.states();
        let paws = control.paws(&stand, &states);
        centre_of_mass(&stand, &states).1.y - paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0
    };
    let mut forces: Vec<[f64; 4]> = Vec::new();
    let mut peak = [0.0f64; 4];
    let mut overrun = (0.0f64, String::new());
    let mut sternum_min = f64::INFINITY;
    let mut elbow_track: Vec<(f64, f64)> = Vec::new();
    let mut stood_since: Option<f64> = None;
    let mut telemetry = Telemetry {
        version: SCHEMA_VERSION,
        scene: format!("p-land-{}-{:.0}cm", surface.name(), height * 100.0),
        course: "physcat".into(),
        render_hz: PHYSICS_HZ as f32,
        fixed_hz: PHYSICS_HZ as f32,
        records: Vec::new(),
    };
    let mut last: LastPaws = None;
    let mut step = 0usize;
    let first = |c: &Landing| c.touchdown.iter().flatten().copied().reduce(f64::min);
    let trace = std::env::var_os("TRACE").is_some();
    loop {
        let t = step as f64 * dt;
        if first(&control).is_some_and(|t0| t > t0 + AFTER_S) || t > 3.0 {
            break;
        }
        control.step(&mut aba, dt);
        for _ in 0..substeps {
            aba.step(h);
            let f = aba.paw_forces.map(|f| f.y / weight);
            for leg in 0..4 {
                peak[leg] = peak[leg].max(f[leg]);
            }
            forces.push(f);
        }
        step += 1;
        let t = step as f64 * dt;
        // Ranges, sternum, elbows, standing.
        for (i, l) in aba.tree.links.iter().enumerate().skip(1) {
            let over = (aba.q[i] - l.hi).max(l.lo - aba.q[i]);
            if over > overrun.0 {
                overrun = (over, l.name.clone());
            }
        }
        let states = aba.states();
        for m in &sternum {
            let (w, _) = m.at(&aba, &states);
            sternum_min = sternum_min.min(w.y - ground_under(&aba.obstacles, w));
        }
        if first(&control).is_some() {
            let flex = elbows.iter().map(|i| aba.q[*i]).sum::<f64>() / 2.0;
            elbow_track.push((t, flex));
        }
        let (_, c, v) = centre_of_mass(&aba, &states);
        let paws = control.paws(&aba, &states);
        let paws_y = paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
        let up = |n: &str| {
            let i = aba.tree.links.iter().position(|l| l.name == n).expect(n);
            (states[i].1 * DVec3::Y).y
        };
        let upright = f64::from(UPRIGHT_DEG).to_radians().cos();
        let standing = aba.paw_forces.iter().all(|f| f.y > super::TOUCH_BW * weight)
            && up("pelvis") > upright
            && up("thorax_2") > upright
            && v.length() < STILL_MPS
            && c.y - paws_y > HEIGHT_SHARE * standing_com
            && (paws_y - surface.top()).abs() < 0.03;
        if !standing {
            stood_since = None;
        } else if stood_since.is_none() {
            stood_since = Some(t);
        }
        if trace && first(&control).is_some_and(|t0| t < t0 + 0.4) && step % 2 == 0 {
            let f = aba.paw_forces.map(|f| f.y / weight);
            println!(
                "{t:.3} {:?} F {:.2} {:.2} {:.2} {:.2} com y {:.3} vy {:.2} sternum {:.3} q {}",
                control.phase[0],
                f[0], f[1], f[2], f[3],
                c.y - surface.top(),
                v.y,
                sternum.iter().map(|m| m.at(&aba, &states).0.y).fold(f64::INFINITY, f64::min) - surface.top(),
                control.legs[0].hinges.iter().chain(&control.legs[2].hinges)
                    .map(|(i, _, _)| format!("{:.2}{}", aba.q[*i], if aba.capped[*i] { "C" } else { "" }))
                    .collect::<Vec<_>>().join(" "),
            );
        }
        let (bones, root) = harness::tree_bones(&mut aba);
        let mut record = Record::from_bones(
            RecordKind::Fixed,
            t as f32,
            &bones,
            root,
            None,
            &plant::BoxGround(&aba.obstacles),
            &mut last,
        );
        record.state = "Physcat".into();
        telemetry.records.push(record);
    }
    let window = (PLATE_S / h).round() as usize;
    let mut plate = [0.0f64; 4];
    for w in forces.windows(window) {
        for (leg, p) in plate.iter_mut().enumerate() {
            *p = p.max(w.iter().map(|f| f[leg]).sum::<f64>() / window as f64);
        }
    }
    let t0 = first(&control);
    let td = control.touchdown;
    let earliest = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        _ => None,
    };
    let fore = earliest(td[0], td[1]);
    let hind = earliest(td[2], td[3]);
    // Buffering ends at the elbows' deepest flexion before recovery.
    let (deepest_t, deepest) = elbow_track
        .iter()
        .copied()
        .take_while(|(t, _)| control.recover_from.as_ref().is_none_or(|r| *t <= r.0))
        .fold((0.0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
    let at_touch = elbow_track.first().map_or(0.0, |e| e.1);
    Drop {
        height,
        surface,
        peak,
        plate,
        touchdown: td,
        preactivated: control.preactivated,
        fore_lead: fore.zip(hind).map(|(f, h)| h - f),
        fore_buffer: fore.map(|f| deepest_t - f),
        overrun,
        elbow_rom_deg: (deepest - at_touch).to_degrees(),
        sternum: sternum_min,
        stood: t0.zip(stood_since).map(|(t0, s)| s - t0),
        telemetry,
    }
}

/// Wang 2019's band at `cm` for a limb: the union of left and right mean ± SD, BW
/// (`landing.wang2019_peak_vgrf_pct_bw_mean_sd`).
pub fn wang_band(cm: u32, fore: bool) -> (f64, f64) {
    let table = &CatReference::get().landing["wang2019_peak_vgrf_pct_bw_mean_sd"];
    let sides = if fore {
        ["fore_left", "fore_right"]
    } else {
        ["hind_left", "hind_right"]
    };
    let mut band = (f64::INFINITY, f64::NEG_INFINITY);
    for side in sides {
        let ms = &table[side][format!("{cm}cm")];
        let (m, sd) = (ms[0].as_f64().expect("mean"), ms[1].as_f64().expect("sd"));
        band = (band.0.min(m - sd), band.1.max(m + sd));
    }
    (band.0 / 100.0, band.1 / 100.0)
}

/// [E] An extrapolation of Wang's band to `height`: the bands' centres fitted linear in impact speed
/// √(2·g·h) over Wang's four heights, ± the 90 cm band's half-width. Not a measurement; reported, not gated.
pub fn extrapolated_band(height: f64, fore: bool) -> (f64, f64) {
    let speed = |h: f64| (2.0 * 9.81 * h).sqrt();
    let points: Vec<(f64, f64)> = WANG_M
        .iter()
        .map(|h| {
            let b = wang_band((h * 100.0).round() as u32, fore);
            (speed(*h), (b.0 + b.1) / 2.0)
        })
        .collect();
    let n = points.len() as f64;
    let (sx, sy) = points.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
    let (mx, my) = (sx / n, sy / n);
    let slope = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>()
        / points.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    let centre = my + slope * (speed(height) - mx);
    let b90 = wang_band(90, fore);
    let half = (b90.1 - b90.0) / 2.0;
    (centre - half, centre + half)
}

/// The scenes: Wang's heights and 1.0 and 1.5 m on flat ground, and 0.5, 1.0 and 1.5 m onto the ledge.
pub fn scenes() -> Vec<(f64, Surface)> {
    let mut out: Vec<(f64, Surface)> = WANG_M.iter().map(|h| (*h, Surface::Flat)).collect();
    out.extend([(1.0, Surface::Flat), (1.5, Surface::Flat)]);
    out.extend([0.5, 1.0, 1.5].map(|h| (h, Surface::Ledge)));
    out
}

/// A drop's failed gates, by name; empty when it passes.
pub fn failures(d: &Drop) -> Vec<String> {
    let mut out = Vec::new();
    let cm = (d.height * 100.0).round() as u32;
    if WANG_M.iter().any(|h| (h - d.height).abs() < 1e-9) {
        for leg in 0..4 {
            let (lo, hi) = wang_band(cm, leg < 2);
            if !(lo..=hi).contains(&d.plate[leg]) {
                out.push(format!(
                    "leg {leg} peak {:.2} BW outside {lo:.2}–{hi:.2}",
                    d.plate[leg]
                ));
            }
        }
    }
    let order = CatReference::get().check("landing_fore_first");
    match d.fore_lead {
        Some(l) if (order.min..=order.max).contains(&l) => {}
        other => out.push(format!(
            "fore lead {other:?} s outside {}–{}",
            order.min, order.max
        )),
    }
    if d.overrun.0 > RANGE_SLACK_RAD {
        out.push(format!(
            "{} {:.3} rad past its range",
            d.overrun.1, d.overrun.0
        ));
    }
    if d.sternum <= 0.0 {
        out.push(format!("sternum {:.3} m", d.sternum));
    }
    match d.stood {
        Some(s) if s <= 1.0 => {}
        other => out.push(format!("stood {other:?}")),
    }
    out
}

fn fmt(v: Option<f64>, scale: f64) -> String {
    v.map_or("—".into(), |v| format!("{:.0}", v * scale))
}

/// One table row.
pub fn row(d: &Drop) -> String {
    let cm = (d.height * 100.0).round() as u32;
    let gated = WANG_M.iter().any(|h| (h - d.height).abs() < 1e-9);
    let band = |fore: bool| {
        if gated {
            let b = wang_band(cm, fore);
            format!("{:.2}–{:.2}", b.0, b.1)
        } else {
            let b = extrapolated_band(d.height, fore);
            format!("[E] {:.2}–{:.2}", b.0, b.1)
        }
    };
    let pre = |leg: usize| d.touchdown[leg].zip(d.preactivated[leg]).map(|(t, p)| t - p);
    let f = failures(d);
    format!(
        "| {} | {cm} | {:.2} / {:.2} | {:.2} / {:.2} | {} / {} | {:.1} / {:.1} / {:.1} / {:.1} | {} | {} / {} | {} | {:.0} | {:.1} ({}) | {:.0} | {} | {} |\n",
        match d.surface {
            Surface::Flat => "flat",
            Surface::Ledge => "ledge",
        },
        d.plate[0].max(d.plate[1]),
        d.plate[2].max(d.plate[3]),
        d.peak[0].max(d.peak[1]),
        d.peak[2].max(d.peak[3]),
        band(true),
        band(false),
        d.plate[0],
        d.plate[1],
        d.plate[2],
        d.plate[3],
        fmt(d.fore_lead, 1e3),
        fmt(pre(0).zip(pre(1)).map(|(a, b)| a.min(b)), 1e3),
        fmt(pre(2).zip(pre(3)).map(|(a, b)| a.min(b)), 1e3),
        fmt(d.fore_buffer, 1e3),
        d.elbow_rom_deg,
        d.overrun.0.to_degrees(),
        d.overrun.1,
        d.sternum * 1e3,
        d.stood.map_or("no".into(), |s| format!("{s:.2}")),
        if f.is_empty() {
            "pass".into()
        } else {
            f.join("; ")
        },
    )
}

pub const HEADER: &str = "| surface | drop (cm) | peak fore / hind, plate (BW) | peak fore / hind, substep (BW) | band fore / hind (BW) | plate LF / RF / LH / RH (×0.01 BW ÷ 100) | hind after fore (ms) | preactivation lead fore / hind (ms) | fore buffer (ms) | elbow flexion (°) | worst overrun (°, hinge) | sternum clearance (mm) | stood after (s) | gates |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";

fn out_dir() -> Option<PathBuf> {
    std::env::var_os("PHYSCAT_LANDING_OUT").map(PathBuf::from)
}

/// Every drop, its table, and its clips: a side view slowed 6× (every other step at 20 frames a second),
/// from 0.1 s before the first touchdown to 1 s after.
#[test]
#[ignore = "a measurement: writes the report and clips"]
fn landing_report() {
    let mut text = String::from(HEADER);
    for (height, surface) in scenes() {
        let d = drop(height, surface, Tuning::default());
        text += &row(&d);
        println!("{}", row(&d));
        let Some(dir) = out_dir() else { continue };
        let t0 = d.touchdown.iter().flatten().copied().fold(f64::INFINITY, f64::min) as f32;
        let cut = Telemetry {
            records: d
                .telemetry
                .records
                .iter()
                .filter(|r| (t0 - 0.1..t0 + 1.0).contains(&r.t))
                .cloned()
                .collect(),
            fixed_hz: 2.0 * crate::physcat::clips::FPS as f32,
            ..d.telemetry.clone()
        };
        let clips = dir.join("clips");
        std::fs::create_dir_all(&clips).expect("clips dir");
        for (dir, delay) in crate::physcat::clips::write(&cut, &clips).expect("clips") {
            println!("clip {} {delay}", dir.display());
        }
    }
    println!("{text}");
    if let Some(dir) = out_dir() {
        std::fs::write(dir.join("landing.md"), &text).expect("write");
    }
}

/// The gates, on every drop.
#[test]
#[ignore = "slow: 9 drops of the 31-body cat; run in release"]
fn landing_gates() {
    let mut failed = Vec::new();
    for (height, surface) in scenes() {
        let d = drop(height, surface, Tuning::default());
        let f = failures(&d);
        if !f.is_empty() {
            failed.push(format!("{surface:?} {height} m: {}", f.join("; ")));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
#[ignore = "scratch"]
fn probe() {
    let hs: Vec<f64> = std::env::var("H").unwrap_or("0.5".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let ledge = std::env::var("LEDGE").is_ok();
    print!("{HEADER}");
    for h in hs {
        let d = drop(h, if ledge { Surface::Ledge } else { Surface::Flat }, tuning());
        print!("{}", row(&d));
        println!("td {:?} pre {:?}", d.touchdown, d.preactivated);
    }
}

/// Scratch: the default tuning with `T=field=value,...` overrides.
fn tuning() -> Tuning {
    let mut t = Tuning::default();
    for kv in std::env::var("T").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').unwrap();
        let v: f64 = v.parse().unwrap();
        match k {
            "rs" => t.reach.scapula = v, "rsh" => t.reach.shoulder = v, "re" => t.reach.elbow = v,
            "rh" => t.reach.hip = v, "rk" => t.reach.knee = v, "ra" => t.reach.ankle = v,
            "cs" => t.crouch.scapula = v, "csh" => t.crouch.shoulder = v, "ce" => t.crouch.elbow = v,
            "ch" => t.crouch.hip = v, "ck" => t.crouch.knee = v, "ca" => t.crouch.ankle = v,
            "reach" => t.reach_share = v, "pre" => t.preactive_share = v,
            "ab" => t.absorb = v, "abd" => t.absorb_damping_s = v,
            "sl" => t.sternum_low_m = v, "pl" => t.pelvis_low_m = v,
            "rec" => t.recover_s = v, "hz" => t.recover_hz = v,
            _ => panic!("{k}"),
        }
    }
    t
}

#[test]
#[ignore = "scratch"]
fn hill_vs_cap() {
    use crate::physcat::hill;
    use crate::physcat::muscle::{self, Group};
    let m = hill::model();
    for (j, group, rest, sign) in [(4usize, Group::Elbow, 127.0f64, 1.0f64), (1, Group::Knee, 115.0, -1.0), (2, Group::Ankle, 114.0, 1.0), (0, Group::Hip, 100.0, 1.0), (3, Group::Shoulder, 105.0, -1.0)] {
        for incl in [rest + 10.0, rest, rest - 20.0, rest - 40.0, rest - 60.0, rest - 80.0] {
            let mut q = [100f64.to_radians(), 115f64.to_radians(), 114f64.to_radians(), 105f64.to_radians(), 127f64.to_radians()];
            q[j] = incl.to_radians();
            let act: [f64; hill::MUSCLES] = std::array::from_fn(|k| if m.muscles[k].arm(hill::geometry::Joint::ALL[j], &q) > 0.0 { 1.0 } else { 0.01 });
            let iso = hill::joint_torques(&q, &[0.0; 5], &act)[j];
            let mut qd = [0.0; 5];
            qd[j] = -3.0;
            let ecc = hill::joint_torques(&q, &qd, &act)[j];
            // The hinge: + flexion for the elbow (closes); theta from rest.
            let theta = (sign * (rest - incl).to_radians()) as f32;
            // Extensor pulling against flexion: tau sign opposite to the flexing direction.
            let tau = -sign as f32;
            let cap_iso = muscle::cap(group, tau, theta, 0.0);
            let cap_ecc = muscle::cap(group, tau, theta, sign as f32 * 3.0);
            println!("{group:?} incl {incl:.0} hill iso {iso:.2} ecc {ecc:.2} | cap iso {cap_iso:.2} ecc {cap_ecc:.2}");
        }
    }
}
