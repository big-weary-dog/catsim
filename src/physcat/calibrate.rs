//! The calibration of coupling amendment §2.8 B on the physics body (moved here from physcat-spinal step 1,
//! whose spring legs went slack behind the hip), and its predictions C. Measurements, not gates:
//! `calibration_report` writes `.scratch/calibrate/<stage>.md`.
//!
//! - Each cell runs the shipped gains held fixed (no tuning inside the calibration), the network on the
//!   cell's w_L and w_H, its α fixed, 20 s, the first 8 s discarded (§2.8 A). v* is 0 to 1 s (the drop and
//!   its settling), ramps to the cell's V by 2 s and holds. A cell that falls before 20 s fails.
//! - Seeds: the network's noise seed, and a velocity kick to both trunk halves at t = 0 standing in for
//!   §2.8 A's heave, pitch and roll spawn draws (an approximation: the harness spawns one pose, and a kick
//!   moves the trunk but cannot tilt it). The kick is drawn from the seed: horizontal direction uniform,
//!   horizontal size uniform on [0, `KICK_MPS`], vertical uniform on ±`KICK_MPS`. The same seeds in every
//!   cell. Contact noise is the body's own (σ_n measured in `sigma_n`).
//! - Leg events come from the controller's states: lift-off is a flexion onset (§7 G-start), touchdown a
//!   move into stance, swing is F + E1 (onset to touchdown), stance is touchdown to the next onset.
//!
//! Stages (`$CAL_STAGE`): `b` (B1–B4 over the w_L × w_H grid), `b5` and `c` (at `$CAL_WL`, `$CAL_WH`;
//! `c` also at `$CAL_CAP`), `sigma` (σ_n on the wired body).

use std::f64::consts::TAU;
use std::fmt::Write as _;

use bevy::prelude::*;

use super::control::{ALPHA_STAND, Controller, LOAD_TAU_S, LegState};
use super::spinal::Weights;
use super::spinal::chacha::Stream;
use super::{COURSE_YAW, DROP_M, PHYSICS_HZ, Perturbation, Run, Scene, gains, run_on, scene};
use crate::analysis::run::Slot;
use crate::reference::CatReference;

const W_L: [f64; 7] = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0];
const W_H: [f64; 7] = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0];
const SEEDS: [u64; 4] = [1, 2, 3, 4];
/// B2's belt speeds, m/s.
const B2_SPEEDS: [f32; 5] = [0.3, 0.45, 0.6, 0.8, 1.0];
/// B1(a)'s drives.
const B1_ALPHAS: [f64; 3] = [0.02, 0.05, 0.1];
/// B5's drives and speeds.
const B5_ALPHAS: [f64; 11] = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6];
const B5_SPEEDS: [f32; 3] = [1.0, 1.5, 2.5];
/// C's speeds.
const C_SPEEDS: [f32; 6] = [0.3, 0.6, 1.0, 1.5, 2.0, 2.5];
const SECONDS: f32 = 20.0;
const DISCARD_S: f32 = 8.0;
/// The seed kick's size, m/s.
const KICK_MPS: f64 = 0.05;
/// B1(b): a loaded onset carries n̂ ≥ this, BW; at most `LOADED_SHARE` of onsets may.
const LOADED_BW: f32 = 0.10;
const LOADED_SHARE: f32 = 0.05;
/// B2: T_st(0.3)/T_st(1.0) ≥ 2; swing varies ≤ 20% across V.
const STANCE_RATIO: f32 = 2.0;
const SWING_SPREAD: f32 = 0.20;
/// B3: lift-off within ±10% of the reference distance behind the hip.
const LIFTOFF_BAND: f32 = 0.10;
/// B5: duty at least this on every leg.
const DUTY_MIN: f32 = 0.15;
const NAMES: [&str; 4] = ["LF", "RF", "LH", "RH"];

/// α_w (§2.8 B1): the α at which the isolated κ-scaled network's period equals the cat's at 0.6 m/s
/// (1.37 Hz); the network's floor (0.02) is already slower than that, so α_w = 0.02.
fn alpha_walk() -> f64 {
    let period = super::spinal::isolated_cycle(ALPHA_STAND).period * *super::spinal::KAPPA / 1000.0;
    assert!(
        1.0 / period <= 1.37 + 0.05,
        "the floor's {} Hz is faster than the cat's",
        1.0 / period
    );
    ALPHA_STAND
}

/// One cell's run.
#[derive(Clone, Copy, Debug)]
struct Cell {
    w_l: f64,
    w_h: f64,
    alpha: f64,
    speed: f32,
    seed: u64,
    seconds: f32,
    /// The lowest paw's spawn height, m.
    drop_m: f32,
}

/// One leg's events in the kept window.
#[derive(Clone, Debug, Default)]
struct Leg {
    /// Flexion onsets: time, filtered n̂ there (BW), paw distance behind the girdle along the heading (m).
    onsets: Vec<(f32, f32, f32)>,
    touchdowns: Vec<f32>,
    /// Completed stances and swings (F + E1), s.
    stances: Vec<f32>,
    swings: Vec<f32>,
    /// Flexions starting from E1 (airborne re-flexion).
    reflexions: usize,
    duty: f32,
}

#[derive(Clone, Debug)]
struct Outcome {
    fell: Option<f32>,
    legs: [Leg; 4],
    /// The fore paws' contact switches (load zero <-> nonzero), both summed: before 1 s (the drop and
    /// settling) and from 1 s on.
    chatter: [usize; 2],
}

impl Outcome {
    fn onsets(&self) -> impl Iterator<Item = &(f32, f32, f32)> {
        self.legs.iter().flat_map(|l| &l.onsets)
    }
    fn mean_stance(&self) -> Option<f32> {
        mean(self.legs.iter().flat_map(|l| l.stances.iter().copied()))
    }
    fn mean_swing(&self) -> Option<f32> {
        mean(self.legs.iter().flat_map(|l| l.swings.iter().copied()))
    }
    fn reflexions(&self) -> usize {
        self.legs.iter().map(|l| l.reflexions).sum()
    }
    fn min_duty(&self) -> f32 {
        self.legs
            .iter()
            .map(|l| l.duty)
            .fold(f32::INFINITY, f32::min)
    }
    /// Stride frequency: LH's onsets over the window, Hz.
    fn frequency(&self) -> Option<f32> {
        let o = &self.legs[2].onsets;
        (o.len() >= 2).then(|| (o.len() - 1) as f32 / (o[o.len() - 1].0 - o[0].0))
    }
}

fn mean(it: impl Iterator<Item = f32>) -> Option<f32> {
    let v: Vec<f32> = it.collect();
    (!v.is_empty()).then(|| v.iter().sum::<f32>() / v.len() as f32)
}

/// The cell's scene: standing to 1 s, a ramp to V by 2 s, held; the seed's kick at t = 0.
fn cell_scene(c: &Cell) -> Scene {
    let mut rng = Stream::new(c.seed, 7000);
    let dir = TAU * rng.uniform();
    let size = KICK_MPS * rng.uniform();
    let up = KICK_MPS * (2.0 * rng.uniform() - 1.0);
    let kick = Vec3::new(
        (size * dir.cos()) as f32,
        up as f32,
        (size * dir.sin()) as f32,
    );
    Scene {
        name: "p-calibrate",
        seconds: c.seconds,
        perturbations: vec![(0.0, Perturbation::Push(kick))],
        speed: if c.speed > 0.0 {
            vec![(0.0, 0.0), (1.0, 0.0), (2.0, c.speed)]
        } else {
            Vec::new()
        },
        yaw: COURSE_YAW,
    }
}

fn run_cell(c: &Cell) -> Run {
    let mut ctl = Controller::with_network(
        gains(),
        0.0,
        Weights {
            w_l: c.w_l,
            w_h: c.w_h,
        },
        1.0,
        c.seed,
    );
    ctl.fixed_alpha = Some(c.alpha);
    let _slot = Slot::take();
    run_on(&cell_scene(c), ctl, c.drop_m, true)
}

/// The leg events of `run` from `from` s on.
fn outcome(run: &Run, from: f32) -> Outcome {
    let dt = 1.0 / PHYSICS_HZ as f32;
    let a = dt / (LOAD_TAU_S + dt);
    let heading = Vec3::new(-COURSE_YAW.sin(), 0.0, -COURSE_YAW.cos());
    let mut legs: [Leg; 4] = Default::default();
    let mut filtered = [0.0f32; 4];
    let mut last_onset = [None::<f32>; 4];
    let mut last_td = [None::<f32>; 4];
    let mut stance_steps = [0usize; 4];
    let mut kept = 0usize;
    let mut chatter = [0usize; 2];
    for w in run.trace.windows(2) {
        let (p, tr) = (&w[0], &w[1]);
        for l in 0..2 {
            if (p.load[l] > 0.0) != (tr.load[l] > 0.0) {
                chatter[usize::from(tr.t >= 1.0)] += 1;
            }
        }
        for l in 0..4 {
            filtered[l] += a * (tr.load[l] - filtered[l]);
        }
        if tr.t < from {
            continue;
        }
        kept += 1;
        for (l, leg) in legs.iter_mut().enumerate() {
            let (was, now) = (p.state[l], tr.state[l]);
            if now == LegState::Stance {
                stance_steps[l] += 1;
            }
            if was == now {
                continue;
            }
            if now == LegState::Flexion {
                let behind = (tr.girdles[l] - tr.paws[l]).dot(heading);
                leg.onsets.push((tr.t, filtered[l], behind));
                if was == LegState::Search {
                    leg.reflexions += 1;
                }
                if let Some(td) = last_td[l].take() {
                    leg.stances.push(tr.t - td);
                }
                last_onset[l] = Some(tr.t);
            }
            if now == LegState::Stance && was != LegState::Stance {
                leg.touchdowns.push(tr.t);
                if let Some(on) = last_onset[l].take() {
                    leg.swings.push(tr.t - on);
                }
                last_td[l] = Some(tr.t);
            }
        }
    }
    for l in 0..4 {
        legs[l].duty = stance_steps[l] as f32 / kept.max(1) as f32;
    }
    Outcome {
        fell: run.fell_at,
        legs,
        chatter,
    }
}

/// Runs `cells` on threads (each takes a harness slot), outcomes in order.
fn par(cells: &[Cell]) -> Vec<Outcome> {
    par_from(cells, DISCARD_S)
}

/// Runs `cells` on threads, events from `from` s on.
fn par_from(cells: &[Cell], from: f32) -> Vec<Outcome> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<Outcome>>> =
        cells.iter().map(|_| Default::default()).collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(c) = cells.get(i) else { break };
                    let o = outcome(&run_cell(c), from);
                    *out[i].lock().expect("a slot") = Some(o);
                }
            });
        }
    });
    out.into_iter()
        .map(|m| m.into_inner().expect("a slot").expect("an outcome"))
        .collect()
}

/// Circular mean phase of `leg`'s touchdowns in LH's strides (LH touchdown to the next), 0–1.
fn touchdown_phase(o: &Outcome, leg: usize) -> Option<f64> {
    let lh = &o.legs[2].touchdowns;
    let (mut re, mut im, mut n) = (0.0, 0.0, 0);
    for w in lh.windows(2) {
        let (a, b) = (f64::from(w[0]), f64::from(w[1]));
        if let Some(t) = o.legs[leg]
            .touchdowns
            .iter()
            .map(|t| f64::from(*t))
            .find(|t| *t >= a && *t < b)
        {
            let th = TAU * (t - a) / (b - a);
            re += th.cos();
            im += th.sin();
            n += 1;
        }
    }
    (n > 0).then(|| (im.atan2(re) / TAU).rem_euclid(1.0))
}

fn gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(1.0);
    d.min(1.0 - d)
}

fn opt(x: Option<f32>) -> String {
    x.map_or("–".into(), |x| format!("{x:.3}"))
}

fn env_f64(k: &str) -> f64 {
    std::env::var(k)
        .unwrap_or_else(|_| panic!("${k}"))
        .parse()
        .expect("a number")
}

#[test]
#[ignore = "a measurement, not a gate"]
fn calibration_report() {
    let stage = std::env::var("CAL_STAGE").unwrap_or_else(|_| "b".into());
    let r = match stage.as_str() {
        "b" => stage_b(),
        "b1" => stage_b1(),
        "b5" => stage_b5(env_f64("CAL_WL"), env_f64("CAL_WH")),
        "c" => stage_c(env_f64("CAL_WL"), env_f64("CAL_WH"), env_f64("CAL_CAP")),
        "sigma" => sigma_n(),
        "fall" => fall_trace(),
        "foreaft" => fore_aft(),
        "limits" => limits(),
        other => panic!("no stage {other}"),
    };
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".scratch/calibrate");
    std::fs::create_dir_all(&dir).expect("a scratch folder");
    std::fs::write(dir.join(format!("{stage}.md")), &r).expect("the report");
    println!("{r}");
}

/// σ_n (§7 G0b): each leg's paw load through the network's filter, its standard deviation over quiet
/// standing (1–10 s of p-stand) on the shipped gains, BW; and the raw load's.
fn sigma_n() -> String {
    let run = {
        let _slot = Slot::take();
        super::run(&scene("p-stand"), gains(), true)
    };
    let dt = 1.0 / PHYSICS_HZ as f32;
    let mut r = format!(
        "# sigma_n on the wired body\n\np-stand, shipped gains, quiet standing 1–10 s; fell {:?}.\n\n| leg | mean n̂ | sd raw | sd filtered (tau_n {LOAD_TAU_S} s) | min filtered |\n|---|---|---|---|---|\n",
        run.fell_at
    );
    let a = dt / (LOAD_TAU_S + dt);
    let mut f = run.trace[0].load;
    let mut raw: [Vec<f32>; 4] = Default::default();
    let mut fil: [Vec<f32>; 4] = Default::default();
    for tr in &run.trace {
        for l in 0..4 {
            f[l] += a * (tr.load[l] - f[l]);
            if (1.0..10.0).contains(&tr.t) {
                raw[l].push(tr.load[l]);
                fil[l].push(f[l]);
            }
        }
    }
    let sd = |x: &[f32]| {
        let m = x.iter().sum::<f32>() / x.len() as f32;
        (
            m,
            (x.iter().map(|v| (v - m).powi(2)).sum::<f32>() / x.len() as f32).sqrt(),
        )
    };
    for l in 0..4 {
        let (m, s_raw) = sd(&raw[l]);
        let (_, s_fil) = sd(&fil[l]);
        let lo = fil[l].iter().copied().fold(f32::INFINITY, f32::min);
        let _ = writeln!(
            r,
            "| {} | {m:.4} | {s_raw:.5} | {s_fil:.5} | {lo:.4} |",
            NAMES[l]
        );
    }
    let flexions = run
        .trace
        .windows(2)
        .filter(|w| {
            (1.0..10.0).contains(&w[1].t)
                && (0..4).any(|l| {
                    w[0].state[l] != LegState::Flexion && w[1].state[l] == LegState::Flexion
                })
        })
        .count();
    let _ = writeln!(r, "\nflexion onsets in 1–10 s: {flexions}");
    r
}

/// Standing still 30 s, facing as p-stand does.
fn still() -> Scene {
    Scene {
        name: "p-stand-still",
        seconds: 30.0,
        perturbations: Vec::new(),
        speed: Vec::new(),
        yaw: scene("p-stand").yaw,
    }
}

/// p-stand on the shipped gains for a diagnostic (with `$CAL_WL`, 30 s standing still instead): `$CAL_WL` (w_H 0) and `$CAL_DROP` swap the weights and
/// the spawn height (seed 1, no kick); without them, the shipped controller and the scenes' drop.
fn diagnostic_run() -> Run {
    match (std::env::var("CAL_WL"), std::env::var("CAL_DROP")) {
        (Ok(w), Ok(d)) => {
            let ctl = Controller::with_network(
                gains(),
                0.0,
                Weights {
                    w_l: w.parse().expect("a number"),
                    w_h: 0.0,
                },
                1.0,
                1,
            );
            let _slot = Slot::take();
            run_on(&still(), ctl, d.parse().expect("a number"), true)
        }
        _ => {
            let _slot = Slot::take();
            super::run(&scene("p-stand"), gains(), true)
        }
    }
}

/// The fore–aft balance of a diagnostic run every 0.25 s: the centre of mass along the heading from the
/// stance paws' centre, the fore–aft force the QP asked (Σ F·heading) against what the ground gave, each
/// girdle's asked and given fore–aft force, and the fore share of the vertical load asked and given.
fn fore_aft() -> String {
    let run = diagnostic_run();
    let yaw = scene("p-stand").yaw;
    let heading = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
    let mut r = format!(
        "# Fore-aft balance, p-stand; fell {:?}\n\nx: COM - paw centre along the heading, mm. F_x asked / given: all four, fore pair, hind pair, N. Fore share of vertical load asked / given. Pitch: front half's dorsal axis tilt toward the heading, deg.\n\n| t | x mm | F_x all | F_x fore | F_x hind | fore share | pitch | QP residual | asked pitch moment about the COM: total, of F_y, of F_x, N m | F_y sum asked, N | fore/hind paws from COM, mm | world along the heading: COM, fore pair, hind pair, mm |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n",
        run.fell_at
    );
    let end = run.fell_at.unwrap_or(f32::INFINITY);
    let mut next = 0.0;
    for tr in &run.trace {
        if tr.t < next || tr.t > end {
            continue;
        }
        next += std::env::var("CAL_EVERY").map_or(0.25, |v| v.parse().expect("a number"));
        let paws = tr.paws.iter().sum::<Vec3>() / 4.0;
        let x = (tr.com - paws).dot(heading) * 1000.0;
        let sum = |f: &[Vec3; 4], legs: &[usize]| legs.iter().map(|l| f[*l]).sum::<Vec3>();
        let q = &tr.qp.forces;
        let fx = |f: &[Vec3; 4], legs: &[usize]| sum(f, legs).dot(heading);
        let share = |f: &[Vec3; 4]| {
            let all = sum(f, &[0, 1, 2, 3]).y;
            if all > 0.0 {
                sum(f, &[0, 1]).y / all
            } else {
                0.0
            }
        };
        let pitch = tr.up[1].dot(heading).asin().to_degrees();
        let right = heading.cross(Vec3::Y);
        let (mut m_tot, mut m_y, mut m_x) = (0.0, 0.0, 0.0);
        for l in 0..4 {
            let d = tr.paws[l] - tr.com;
            m_tot += d.cross(q[l]).dot(right);
            m_y += d.cross(Vec3::Y * q[l].y).dot(right);
            m_x += d.cross(heading * q[l].dot(heading)).dot(right);
        }
        let fore_d = ((tr.paws[0] + tr.paws[1]) / 2.0 - tr.com).dot(heading) * 1000.0;
        let hind_d = ((tr.paws[2] + tr.paws[3]) / 2.0 - tr.com).dot(heading) * 1000.0;
        let _ = writeln!(
            r,
            "| {:.2} | {x:.1} | {:.2} / {:.2} | {:.2} / {:.2} | {:.2} / {:.2} | {:.2} / {:.2} | {pitch:.1} | {:.3} | {m_tot:.3} {m_y:.3} {m_x:.3} | {:.1} | {fore_d:.0} / {hind_d:.0} | {:.0} {:.0} {:.0} |",
            tr.t,
            fx(q, &[0, 1, 2, 3]),
            fx(&tr.grf, &[0, 1, 2, 3]),
            fx(q, &[0, 1]),
            fx(&tr.grf, &[0, 1]),
            fx(q, &[2, 3]),
            fx(&tr.grf, &[2, 3]),
            share(q),
            share(&tr.grf),
            tr.qp.residual,
            sum(q, &[0, 1, 2, 3]).y,
            tr.com.dot(heading) * 1000.0,
            (tr.paws[0] + tr.paws[1]).dot(heading) * 500.0,
            (tr.paws[2] + tr.paws[3]).dot(heading) * 500.0
        );
    }
    r
}

/// Each leg hinge's angle against its limits and its commanded torque against its cap, every 0.5 s of a
/// diagnostic run: hinges within 0.02 rad of a limit or at 95% of the cap.
fn limits() -> String {
    let run = diagnostic_run();
    let body = &*super::body::BODY;
    let mut r = format!(
        "# Hinges near a limit or cap, p-stand; fell {:?}\n\n",
        run.fell_at
    );
    let mut next = 0.0;
    for tr in &run.trace {
        if tr.t < next {
            continue;
        }
        next += 0.5;
        let _ = write!(r, "- {:.1} s:", tr.t);
        for (l, segs) in body.legs.iter().enumerate() {
            for &seg in segs {
                let Some(h) = body.segments[seg].hinge else {
                    continue;
                };
                let a = tr.angles[seg];
                let (tau, cap) = tr.hinges[seg];
                let near = a - h.lo < 0.02 || h.hi - a < 0.02;
                if near || (cap > 0.0 && tau.abs() >= 0.95 * cap) {
                    let _ = write!(
                        r,
                        " {} {} angle {a:.3} in [{:.3}, {:.3}] tau {tau:.2}/{cap:.2};",
                        NAMES[l], body.segments[seg].name, h.lo, h.hi
                    );
                }
            }
        }
        let _ = writeln!(r);
    }
    r
}

/// Why p-stand falls on the shipped gains: each leg's state (F flexion, S search, T stance), filtered n̂
/// (BW) and flexor output f(V_F) every 10 ms to the fall, with the centre of mass's height and the trunk
/// halves' tilt.
fn fall_trace() -> String {
    let run = diagnostic_run();
    let dt = 1.0 / PHYSICS_HZ as f32;
    let a = dt / (LOAD_TAU_S + dt);
    let end = run.fell_at.unwrap_or(2.0) + 0.05;
    let mut r = format!(
        "# p-stand on the shipped gains, network at alpha_ff(0)\n\nfell {:?}. Per leg: state n̂ f(V_F).\n\n| t | LF | RF | LH | RH | com y | tilt rear/front deg |\n|---|---|---|---|---|---|---|\n",
        run.fell_at
    );
    let mut f = [0.0f32; 4];
    let mut changes = String::new();
    let mut last = [LegState::Search; 4];
    for (i, tr) in run.trace.iter().enumerate() {
        for l in 0..4 {
            f[l] += a * (tr.load[l] - f[l]);
        }
        if tr.t > end {
            break;
        }
        for l in 0..4 {
            if tr.state[l] != last[l] && tr.t < end.min(3.0) {
                let total: f32 = tr.load.iter().sum();
                let _ = writeln!(
                    changes,
                    "- {:.4} s {} {:?} -> {:?}, n̂ {:.3} (raw {:.3}), all four raw {total:.3} BW",
                    tr.t, NAMES[l], last[l], tr.state[l], f[l], tr.load[l]
                );
            }
            last[l] = tr.state[l];
        }
        if i % 10 != 0 {
            continue;
        }
        let legs: Vec<String> = (0..4)
            .map(|l| {
                let s = match tr.state[l] {
                    LegState::Flexion => "F",
                    LegState::Search => "S",
                    LegState::Stance => "T",
                };
                format!("{s} {:.3} {:.2}", f[l], tr.flexor[l])
            })
            .collect();
        let tilt = |u: Vec3| u.angle_between(Vec3::Y).to_degrees();
        let _ = writeln!(
            r,
            "| {:.3} | {} | {:.3} | {:.0}/{:.0} | alpha {:.3} |",
            tr.t,
            legs.join(" | "),
            tr.com.y,
            tilt(tr.up[0]),
            tilt(tr.up[1]),
            tr.alpha
        );
    }
    let _ = write!(r, "\n## State changes to 0.35 s\n\n{changes}");
    r
}

/// B1(a) alone, then p-stand spawned in contact against the drop (a diagnostic, reported only), at the
/// current weights and at the least w_L passing B1(a), with the fore paws' contact switches.
fn stage_b1() -> String {
    let mut r = format!(
        "# B1(a) on the physics body, and the drop against standing\n\nShipped gains held fixed, V 0, 11 s, onsets counted 1–11 s; seeds {SEEDS:?} (network noise seed plus a t = 0 trunk velocity kick, horizontal size uniform on [0, {KICK_MPS}] m/s in a uniform direction, vertical uniform on ±{KICK_MPS} m/s, approximating §2.8 A's spawn draws). Spawned {DROP_M} m up (the scenes' drop).\n\n"
    );
    let pass = b1a(&mut r);
    let winner = W_L.iter().zip(&pass).find(|(_, p)| **p).map(|(w, _)| *w);
    let mut weights = vec![(0.5, 0.05)];
    if let Some(w) = winner {
        weights.push((w, 0.0));
    }
    let drops = [DROP_M, 0.0];
    let cells: Vec<Cell> = weights
        .iter()
        .flat_map(|&(w_l, w_h)| {
            drops.iter().flat_map(move |&drop_m| {
                SEEDS.map(|seed| Cell {
                    w_l,
                    w_h,
                    alpha: ALPHA_STAND,
                    speed: 0.0,
                    seed,
                    seconds: 11.0,
                    drop_m,
                })
            })
        })
        .collect();
    let out = par_from(&cells, 1.0);
    let _ = writeln!(
        r,
        "\n## Drop against in contact (diagnostic), alpha {ALPHA_STAND}, per seed\n\nWinner of B1(a): {}. Fell: the time, s. Onsets: flexion onsets in 1–11 s. Fore chatter: LF + RF contact switches before 1 s / from 1 s on.\n\n| w_L | w_H | spawn | fell | onsets | fore chatter |\n|---|---|---|---|---|---|",
        winner.map_or("none".into(), |w| w.to_string())
    );
    for (n, c) in cells.iter().enumerate() {
        let o = &out[n];
        let _ = writeln!(
            r,
            "| {} | {} | {} m, seed {} | {} | {} | {} / {} |",
            c.w_l,
            c.w_h,
            c.drop_m,
            c.seed,
            o.fell.map_or("no".into(), |t| format!("{t:.3}")),
            o.onsets().count(),
            o.chatter[0],
            o.chatter[1]
        );
    }
    r
}

/// B1(a), the static hold over the w_L grid (w_H 0), into `r`; a pass per w_L.
fn b1a(r: &mut String) -> Vec<bool> {
    let cells: Vec<Cell> = W_L
        .iter()
        .flat_map(|&w_l| {
            B1_ALPHAS.iter().flat_map(move |&alpha| {
                SEEDS.map(|seed| Cell {
                    w_l,
                    w_h: 0.0,
                    alpha,
                    speed: 0.0,
                    seed,
                    seconds: 11.0,
                    drop_m: DROP_M,
                })
            })
        })
        .collect();
    let out = par_from(&cells, 1.0);
    let _ = writeln!(
        r,
        "## B1(a) static hold: flexion onsets in 1–11 s, V 0, 4 seeds summed (falls in brackets); pass: 0, no fall\n\n| w_L | {} | pass |\n|---|{}---|",
        B1_ALPHAS.map(|a| format!("alpha {a}")).join(" | "),
        "---|".repeat(B1_ALPHAS.len())
    );
    let mut b1a = Vec::new();
    for (i, w_l) in W_L.iter().enumerate() {
        let mut cells_txt = Vec::new();
        let mut pass = true;
        for j in 0..B1_ALPHAS.len() {
            let base = (i * B1_ALPHAS.len() + j) * SEEDS.len();
            let os = &out[base..base + SEEDS.len()];
            let n: usize = os.iter().map(|o| o.onsets().count()).sum();
            let falls = os.iter().filter(|o| o.fell.is_some()).count();
            let first = os
                .iter()
                .filter_map(|o| o.fell)
                .fold(f32::INFINITY, f32::min);
            pass &= n == 0 && falls == 0;
            cells_txt.push(if falls > 0 {
                format!("{n} ({falls} fell, first {first:.2} s)")
            } else {
                n.to_string()
            });
        }
        b1a.push(pass);
        let _ = writeln!(
            r,
            "| {w_l} | {} | {} |",
            cells_txt.join(" | "),
            if pass { "pass" } else { "fail" }
        );
    }
    b1a
}

/// B1–B4 over the grid.
fn stage_b() -> String {
    let alpha_w = alpha_walk();
    let behind = CatReference::get().value("gaits.walk.paw_liftoff_behind_hip_m") as f32;
    let mut r = String::new();
    let _ = writeln!(
        r,
        "# Calibration B1–B4 on the physics body (amendment §2.8 B)\n\nShipped gains held fixed; alpha_w = {alpha_w} (the isolated network's floor is slower than 1.37 Hz); {SECONDS} s runs, the first {DISCARD_S} s discarded; seeds {SEEDS:?}: network noise seed plus a t = 0 velocity kick to both trunk halves (horizontal direction uniform, horizontal size uniform on [0, {KICK_MPS}] m/s, vertical uniform on ±{KICK_MPS} m/s; an approximation of §2.8 A's heave/pitch/roll spawn draws, which this harness cannot make). A run that falls before {SECONDS} s fails its cell.\n"
    );

    let b1a = b1a(&mut r);

    // B2 (and B1(b), B3) at alpha_w over the w_L × w_H grid.
    let cells: Vec<Cell> = W_L
        .iter()
        .flat_map(|&w_l| {
            W_H.iter().flat_map(move |&w_h| {
                B2_SPEEDS.iter().flat_map(move |&speed| {
                    SEEDS.map(|seed| Cell {
                        w_l,
                        w_h,
                        alpha: alpha_w,
                        speed,
                        seed,
                        seconds: SECONDS,
                        drop_m: DROP_M,
                    })
                })
            })
        })
        .collect();
    let out = par(&cells);
    let per_cell = B2_SPEEDS.len() * SEEDS.len();
    let _ = writeln!(
        r,
        "\n## B2 belt following and B1(b) loaded onsets, alpha_w, per (w_L, w_H)\n\nT_st and swing (F + E1) means over legs and seeds per V, s; falls are counted per V. B2 pass: no fall at any V, T_st(0.3)/T_st(1.0) >= {STANCE_RATIO}, swing (max − min)/mean <= {SWING_SPREAD}. B1(b) pass: onsets with filtered n̂ >= {LOADED_BW} BW are <= {}% of all onsets. B3: mean paw distance behind the girdle at onset, V 0.3 (band {:.3}–{:.3} m). Fail reasons: `fall` (a run fell), `timing` (the network's stance/swing timing misses the criterion), `loaded` (B1(b)).\n\n| w_L | w_H | T_st by V | swing by V | falls by V | ratio | swing spread | loaded onsets | B2 | B1(b) | lift-off behind hip, V 0.3 | B3 | freq V 0.6 / 1.85 v^0.59 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        (LOADED_SHARE * 100.0) as u32,
        (1.0 - LIFTOFF_BAND) * behind,
        (1.0 + LIFTOFF_BAND) * behind
    );
    // (w_L index, w_H index) -> (B1b, B2, B3)
    let mut grid = vec![[false; 3]; W_L.len() * W_H.len()];
    for (i, w_l) in W_L.iter().enumerate() {
        for (j, w_h) in W_H.iter().enumerate() {
            let base = (i * W_H.len() + j) * per_cell;
            let os = &out[base..base + per_cell];
            let by_v = |k: usize| &os[k * SEEDS.len()..(k + 1) * SEEDS.len()];
            let stance: Vec<Option<f32>> = (0..B2_SPEEDS.len())
                .map(|k| mean(by_v(k).iter().filter_map(Outcome::mean_stance)))
                .collect();
            let swing: Vec<Option<f32>> = (0..B2_SPEEDS.len())
                .map(|k| mean(by_v(k).iter().filter_map(Outcome::mean_swing)))
                .collect();
            let falls: Vec<usize> = (0..B2_SPEEDS.len())
                .map(|k| by_v(k).iter().filter(|o| o.fell.is_some()).count())
                .collect();
            let ratio = match (stance[0], stance[B2_SPEEDS.len() - 1]) {
                (Some(a), Some(b)) if b > 0.0 => Some(a / b),
                _ => None,
            };
            let spread = if swing.iter().all(Option::is_some) {
                let v: Vec<f32> = swing.iter().map(|s| s.unwrap()).collect();
                let m = v.iter().sum::<f32>() / v.len() as f32;
                let (lo, hi) = v
                    .iter()
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| {
                        (a.min(*x), b.max(*x))
                    });
                Some((hi - lo) / m)
            } else {
                None
            };
            let all: Vec<&(f32, f32, f32)> = os.iter().flat_map(Outcome::onsets).collect();
            let loaded = all.iter().filter(|o| o.1 >= LOADED_BW).count();
            let share = loaded as f32 / all.len().max(1) as f32;
            let fell = falls.iter().any(|f| *f > 0);
            let timing = ratio.is_some_and(|x| x >= STANCE_RATIO)
                && spread.is_some_and(|x| x <= SWING_SPREAD);
            let b2 = !fell && timing;
            let b1b = !all.is_empty() && share <= LOADED_SHARE;
            let lift = mean(by_v(0).iter().flat_map(Outcome::onsets).map(|o| o.2));
            let b3 =
                falls[0] == 0 && lift.is_some_and(|x| (x / behind - 1.0).abs() <= LIFTOFF_BAND);
            grid[i * W_H.len() + j] = [b1b, b2, b3];
            let f06 = mean(by_v(2).iter().filter_map(Outcome::frequency));
            let why = if b2 {
                "pass".to_string()
            } else {
                [fell.then_some("fall"), (!timing).then_some("timing")]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>()
                    .join("+")
            };
            let _ = writeln!(
                r,
                "| {w_l} | {w_h} | {} | {} | {} | {} | {} | {loaded}/{} | {why} | {} | {} | {} | {} / {:.2} |",
                stance.iter().map(|x| opt(*x)).collect::<Vec<_>>().join(" "),
                swing.iter().map(|x| opt(*x)).collect::<Vec<_>>().join(" "),
                falls
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
                opt(ratio),
                opt(spread),
                all.len(),
                if b1b { "pass" } else { "fail" },
                opt(lift),
                if b3 { "pass" } else { "fail" },
                opt(f06),
                1.85 * 0.6f32.powf(0.59)
            );
        }
    }

    // B4.
    let _ = writeln!(r, "\n## B4 decision\n");
    let mut chosen = None;
    for (i, w_l) in W_L.iter().enumerate() {
        if !b1a[i] {
            continue;
        }
        let passing: Vec<usize> = (0..W_H.len())
            .filter(|j| {
                let g = grid[i * W_H.len() + j];
                g[0] && g[1]
            })
            .collect();
        if passing.is_empty() {
            continue;
        }
        let w_h = passing.iter().find(|j| grid[i * W_H.len() + **j][2]);
        chosen = Some((*w_l, w_h.map(|j| W_H[*j]), passing));
        break;
    }
    match chosen {
        Some((w_l, w_h, passing)) => {
            let _ = writeln!(
                r,
                "w_L = {w_l} (the least passing B1(a), B1(b) and B2; w_H cells passing B1/B2 there: {:?}); w_H from B3 = {}.",
                passing.iter().map(|j| W_H[*j]).collect::<Vec<_>>(),
                w_h.map_or("none passes B3".into(), |h| h.to_string())
            );
        }
        None => {
            let _ = writeln!(
                r,
                "**No w_L passes B1 and B2: the model's limit (§2.8 B4).** Nothing is relaxed. B1(a) by w_L: {:?}.",
                W_L.iter().zip(&b1a).collect::<Vec<_>>()
            );
        }
    }
    r
}

/// B5: the α cap at `w_l`, `w_h`, on reachable α–V pairs (no seed falls in the window).
fn stage_b5(w_l: f64, w_h: f64) -> String {
    let cells: Vec<Cell> = B5_ALPHAS
        .iter()
        .flat_map(|&alpha| {
            B5_SPEEDS.iter().flat_map(move |&speed| {
                SEEDS.map(|seed| Cell {
                    w_l,
                    w_h,
                    alpha,
                    speed,
                    seed,
                    seconds: SECONDS,
                    drop_m: DROP_M,
                })
            })
        })
        .collect();
    let out = par(&cells);
    let mut r = format!(
        "# B5, the alpha cap at w_L {w_l}, w_H {w_h}\n\nPer (alpha, V), 4 seeds: falls; airborne re-flexions (E1 -> F); the least leg duty. A pair is reachable when no seed falls in {SECONDS} s; unreachable pairs are left out of the cap. Clean: no re-flexion and every leg's duty >= {DUTY_MIN} on all 4 seeds.\n\n| alpha | {} |\n|---|{}\n",
        B5_SPEEDS.map(|v| format!("V {v}")).join(" | "),
        "---|".repeat(B5_SPEEDS.len())
    );
    let mut cap = None;
    let mut ok_so_far = true;
    for (i, alpha) in B5_ALPHAS.iter().enumerate() {
        let mut row = Vec::new();
        let mut reachable_any = false;
        let mut clean_all = true;
        for k in 0..B5_SPEEDS.len() {
            let base = (i * B5_SPEEDS.len() + k) * SEEDS.len();
            let os = &out[base..base + SEEDS.len()];
            let falls = os.iter().filter(|o| o.fell.is_some()).count();
            let rf: usize = os.iter().map(Outcome::reflexions).sum();
            let duty = os
                .iter()
                .map(Outcome::min_duty)
                .fold(f32::INFINITY, f32::min);
            if falls == 0 {
                reachable_any = true;
                clean_all &= rf == 0 && duty >= DUTY_MIN;
                row.push(format!("RF {rf}, duty {duty:.2}"));
            } else {
                row.push(format!("unreachable ({falls} fell)"));
            }
        }
        if reachable_any && clean_all && ok_so_far {
            cap = Some(*alpha);
        } else if reachable_any {
            ok_so_far = false;
        }
        let _ = writeln!(r, "| {alpha} | {} |", row.join(" | "));
    }
    let _ = writeln!(
        r,
        "\nCap: {} (the highest alpha, with every lower reachable alpha clean too).",
        cap.map_or("none".into(), |c| c.to_string())
    );
    r
}

/// C: predictions at the chosen weights, reported only (rule D).
fn stage_c(w_l: f64, w_h: f64, cap: f64) -> String {
    let alpha_w = alpha_walk();
    let mut alphas = vec![alpha_w];
    let mut a = 0.05;
    while a <= cap + 1e-9 {
        alphas.push(a);
        a += 0.05;
    }
    let mut r = format!(
        "# C predictions at w_L {w_l}, w_H {w_h}, alpha {alpha_w}..{cap} (reported, never tuned: rule D)\n\nTouchdown phases from LH's strides (touchdown to touchdown), circular means over strides, per seed then the 4 seeds' range. Trot label: hind L/R 0.5 ± 0.06 and diagonal sync (|RF − LH|, |LF − RH|) <= 0.06. G2 walk band: LF 0.15–0.27, RH 0.45–0.55. Rows that fell: n fell.\n\n| alpha | V | fell | freq Hz | hind duty | stride m | LF | RH | RF | diag sync | label (seeds) |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
    );
    let cells: Vec<Cell> = alphas
        .iter()
        .flat_map(|&alpha| {
            C_SPEEDS.iter().flat_map(move |&speed| {
                SEEDS.map(|seed| Cell {
                    w_l,
                    w_h,
                    alpha,
                    speed,
                    seed,
                    seconds: SECONDS,
                    drop_m: DROP_M,
                })
            })
        })
        .collect();
    let out = par(&cells);
    let range = |xs: Vec<f64>| -> String {
        if xs.is_empty() {
            return "–".into();
        }
        let (lo, hi) = xs
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
                (a.min(*x), b.max(*x))
            });
        if hi - lo < 0.005 {
            format!("{lo:.2}")
        } else {
            format!("{lo:.2}–{hi:.2}")
        }
    };
    for (i, alpha) in alphas.iter().enumerate() {
        for (k, speed) in C_SPEEDS.iter().enumerate() {
            let base = (i * C_SPEEDS.len() + k) * SEEDS.len();
            let os = &out[base..base + SEEDS.len()];
            let fell = os.iter().filter(|o| o.fell.is_some()).count();
            let ok: Vec<&Outcome> = os.iter().filter(|o| o.fell.is_none()).collect();
            let freq = mean(ok.iter().filter_map(|o| o.frequency()));
            let duty = mean(ok.iter().map(|o| (o.legs[2].duty + o.legs[3].duty) / 2.0));
            let stride = freq.map(|f| speed / f);
            let ph = |leg: usize| -> Vec<f64> {
                ok.iter().filter_map(|o| touchdown_phase(o, leg)).collect()
            };
            let (lf, rh, rf) = (ph(0), ph(3), ph(1));
            let mut labels = Vec::new();
            let mut sync = Vec::new();
            for o in &ok {
                let (Some(lf), Some(rf), Some(rh)) = (
                    touchdown_phase(o, 0),
                    touchdown_phase(o, 1),
                    touchdown_phase(o, 3),
                ) else {
                    labels.push("–");
                    continue;
                };
                let d = gap(rf, 0.0).max(gap(lf, rh));
                sync.push(d);
                labels.push(if (rh - 0.5).abs() <= 0.06 && d <= 0.06 {
                    "trot"
                } else if (0.15..=0.27).contains(&lf) && (0.45..=0.55).contains(&rh) {
                    "walk-band"
                } else {
                    "other"
                });
            }
            let _ = writeln!(
                r,
                "| {alpha:.2} | {speed} | {fell} | {} | {} | {} | {} | {} | {} | {} | {} |",
                opt(freq),
                opt(duty),
                opt(stride),
                range(lf),
                range(rh),
                range(rf),
                range(sync),
                labels.join(" ")
            );
        }
    }
    // C3: the neighbouring w_L at alpha_w, V 0.6.
    let i = W_L.iter().position(|w| *w == w_l).unwrap_or(0);
    let neighbours: Vec<f64> = W_L[i.saturating_sub(1)..(i + 2).min(W_L.len())].to_vec();
    let cells: Vec<Cell> = neighbours
        .iter()
        .flat_map(|&w_l| {
            SEEDS.map(|seed| Cell {
                w_l,
                w_h,
                alpha: alpha_w,
                speed: 0.6,
                seed,
                seconds: SECONDS,
                drop_m: DROP_M,
            })
        })
        .collect();
    let out = par(&cells);
    let iso = super::spinal::isolated_cycle(alpha_w);
    let _ = writeln!(
        r,
        "\n## C3 the cost of w_L: alpha_w, V 0.6, at the neighbouring w_L\n\nIsolated network at alpha_w (flexion-onset phases from LH): LF {:.2}, RH {:.2}, RF {:.2}.\n\n| w_L | fell | freq | LF | RH | RF |\n|---|---|---|---|---|---|",
        iso.homolateral, iso.lr_hind, iso.diagonal
    );
    for (n, w) in neighbours.iter().enumerate() {
        let os = &out[n * SEEDS.len()..(n + 1) * SEEDS.len()];
        let ok: Vec<&Outcome> = os.iter().filter(|o| o.fell.is_none()).collect();
        let ph = |leg: usize| -> Vec<f64> {
            ok.iter().filter_map(|o| touchdown_phase(o, leg)).collect()
        };
        let _ = writeln!(
            r,
            "| {w} | {} | {} | {} | {} | {} |",
            os.len() - ok.len(),
            opt(mean(ok.iter().filter_map(|o| o.frequency()))),
            range(ph(0)),
            range(ph(3)),
            range(ph(1))
        );
    }
    r
}
