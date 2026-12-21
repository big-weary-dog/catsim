//! `--gap <dir>`: the engine-gap probe. Each run is made twice, on the game's solver and on MuJoCo
//! (`CATSIM_MUJOCO`), every substep logged; the game's also steps MuJoCo once from each of its states. Per run
//! it writes `<row>-<seed>.csv` (the substeps, both engines) and appends a line to `gap.jsonl`: when each
//! quantity first parted between the two runs, and how far apart one substep from the same state lands.
//! The battery's table is then the solver's; the MuJoCo run's outcome is in the line.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

use bevy::math::DVec3;
use catsim::bench::mj::{Mode, Substep, setup, take_log};
use catsim::bench::walk::Setup;

use super::Outcome;

/// The solver's substep, s, and the cat's weight, N.
const H: f64 = 1.0 / 480.0;
const WEIGHT: f64 = 4.0 * 9.81;
/// A paw under this share of body weight isn't on the floor.
const DOWN: f64 = 0.05;
/// Substeps written to the CSV (12 s).
const CSV_ROWS: usize = 5760;

pub fn both(dir: &Path, row: &str, seed: usize, run: impl Fn() -> Outcome) -> Outcome {
    let logged = |mode: Mode| {
        setup(Mode { log: true, ..mode });
        let out = run();
        (out, take_log())
    };
    let (out, game) = logged(Mode {
        shadow: true,
        ..Mode::default()
    });
    let (mj_out, mj) = logged(Mode {
        mujoco: true,
        ..Mode::default()
    });
    setup(Mode::default());
    let names: Vec<String> = {
        let s = Setup::new(true);
        let links = &s.proto.aba.tree.links;
        links.iter().map(|l| l.name.clone()).collect()
    };
    let name = row.replace([' ', '/', '.'], "_");
    std::fs::create_dir_all(dir).expect("the gap folder");
    std::fs::write(dir.join(format!("{name}-{seed}.csv")), csv(&game, &mj)).expect("a csv");
    let line = serde_json::json!({
        "row": row, "seed": seed, "game_pass": out.pass, "mujoco_pass": mj_out.pass,
        "game_fell": out.fell, "mujoco_fell": mj_out.fell,
        "parted_s": parted(&game, &mj), "one_substep": one_substep(&game, &names),
        "game": gait(&game), "mujoco": gait(&mj),
    });
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("gap.jsonl"))
        .expect("gap.jsonl");
    writeln!(f, "{line}").expect("a line");
    out
}

fn rms(x: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0);
    for v in x {
        s += v * v;
        n += 1;
    }
    (s / f64::from(n.max(1))).sqrt()
}

fn apart(a: &[f64], b: &[f64]) -> f64 {
    rms(a.iter().zip(b).map(|(x, y)| x - y))
}

fn load(s: &Substep) -> [f64; 4] {
    s.paw_forces.map(|f| f.y / WEIGHT)
}

fn shear(s: &Substep) -> [f64; 4] {
    s.paw_forces.map(|f| f.x.hypot(f.z) / WEIGHT)
}

/// A loaded paw's slip, m/s (0 off the floor).
fn slip(s: &Substep) -> [f64; 4] {
    let l = load(s);
    std::array::from_fn(|i| if l[i] > DOWN { s.slip[i] } else { 0.0 })
}

/// When the two runs' quantities first differ by a tenth of the solver run's own size (its rms over the
/// run), and the same after the first paw touches: s from the start, null if never.
fn parted(a: &[Substep], b: &[Substep]) -> serde_json::Value {
    let first = |get: &dyn Fn(&Substep) -> Vec<f64>| {
        let size = rms(a.iter().flat_map(get)).max(1e-9);
        a.iter()
            .zip(b)
            .position(|(x, y)| apart(&get(x), &get(y)) > 0.1 * size)
            .map(|i| i as f64 * H)
    };
    let touch = |log: &[Substep]| {
        log.iter()
            .position(|s| s.paw_forces.iter().any(|f| f.y > 0.0))
            .map(|i| i as f64 * H)
    };
    serde_json::json!({
        "touch_game": touch(a), "touch_mujoco": touch(b),
        "torque": first(&|s| s.torque.clone()),
        "load": first(&|s| load(s).to_vec()),
        "shear": first(&|s| shear(s).to_vec()),
        "slip": first(&|s| slip(s).to_vec()),
        "rate": first(&|s| s.qd.clone()),
        "angle": first(&|s| s.q.clone()),
    })
}

/// The gap one substep opens from the same state, over the solver's run: rms, and as a share of the solver's
/// rms; the caps' disagreement; the hinges whose torque differs most.
fn one_substep(log: &[Substep], names: &[String]) -> serde_json::Value {
    let pairs: Vec<(&Substep, &Substep)> = log
        .iter()
        .filter_map(|s| Some((s, s.shadow.as_deref()?)))
        .collect();
    let gap = |get: &dyn Fn(&Substep) -> Vec<f64>| {
        let d = rms(pairs.iter().map(|(a, b)| apart(&get(a), &get(b))));
        let size = rms(pairs.iter().flat_map(|(a, _)| get(a)));
        [d, d / size.max(1e-9)]
    };
    let n = pairs.len().max(1) as f64;
    let hinges = names.len() as f64;
    let share = |f: &dyn Fn(bool, bool) -> bool| {
        pairs
            .iter()
            .flat_map(|(a, b)| a.capped.iter().zip(&b.capped))
            .filter(|(x, y)| f(**x, **y))
            .count() as f64
            / (n * hinges)
    };
    let mut worst: Vec<(f64, &String)> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let d = rms(pairs.iter().map(|(a, b)| a.torque[i] - b.torque[i]));
            (d, name)
        })
        .collect();
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    serde_json::json!({
        "torque_nm": gap(&|s| s.torque.clone()), "load_bw": gap(&|s| load(s).to_vec()),
        "shear_bw": gap(&|s| shear(s).to_vec()), "slip_mps": gap(&|s| slip(s).to_vec()),
        "rate": gap(&|s| s.qd.clone()),
        "capped_game": share(&|a, _| a), "capped_mujoco": share(&|_, b| b),
        "capped_differ": share(&|a, b| a != b),
        "worst_torque_nm": worst.iter().take(6).map(|(d, n)| (n, d)).collect::<Vec<_>>(),
    })
}

/// A run's own gait: torque rms, loads, slip and sink while a paw is down.
fn gait(log: &[Substep]) -> serde_json::Value {
    let down = || {
        log.iter().flat_map(|s| {
            let l = load(s);
            (0..4).filter(move |&i| l[i] > DOWN).map(move |i| (s, i))
        })
    };
    let mean = |x: &dyn Fn(&Substep, usize) -> f64| {
        let (s, n) = down().fold((0.0, 0), |(s, n), (a, i)| (s + x(a, i), n + 1));
        s / f64::from(n.max(1))
    };
    let mut loads: Vec<f64> = down().map(|(s, i)| load(s)[i]).collect();
    loads.sort_by(f64::total_cmp);
    let seconds = log.len() as f64 * H;
    let landings: usize = log
        .windows(2)
        .map(|w| {
            let (a, b) = (load(&w[0]), load(&w[1]));
            (0..4).filter(|&i| a[i] <= DOWN && b[i] > DOWN).count()
        })
        .sum();
    serde_json::json!({
        "seconds": seconds, "torque_rms_nm": rms(log.iter().flat_map(|s| s.torque.clone())),
        "load_p99_bw": loads.get(loads.len() * 99 / 100), "slip_down_mps": mean(&|s, i| s.slip[i]),
        "shear_over_load": mean(&|s, i| shear(s)[i] / load(s)[i]),
        "landings_per_s": landings as f64 / seconds.max(1e-9),
    })
}

fn csv(a: &[Substep], b: &[Substep]) -> String {
    let mut out = String::from("t");
    for e in ["game", "mj"] {
        for leg in ["lf", "rf", "lh", "rh"] {
            for q in ["load", "shear", "slip", "low_mm"] {
                let _ = write!(out, ",{e}_{leg}_{q}");
            }
        }
        let _ = write!(out, ",{e}_torque_rms,{e}_root_x,{e}_root_y,{e}_root_z");
    }
    out.push('\n');
    for (i, (x, y)) in a.iter().zip(b).take(CSV_ROWS).enumerate() {
        let _ = write!(out, "{:.5}", (i + 1) as f64 * H);
        for s in [x, y] {
            let (l, t) = (load(s), shear(s));
            for leg in 0..4 {
                let low = 1000.0 * s.low[leg];
                let _ = write!(
                    out,
                    ",{:.4},{:.4},{:.4},{low:.3}",
                    l[leg], t[leg], s.slip[leg]
                );
            }
            let DVec3 { x, y, z } = s.root;
            let torque = rms(s.torque.iter().copied());
            let _ = write!(out, ",{torque:.4},{x:.4},{y:.4},{z:.4}");
        }
        out.push('\n');
    }
    out
}
