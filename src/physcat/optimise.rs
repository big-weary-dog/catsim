//! `catsim --physcat-optimise <p0|p1> [--resume] [--budget-s <s>] [--generations <n>]` (coupling amendment
//! §6, `reports/catsim-physcat-coupling.md`): CMA-ES (`cma`) over the gains, each candidate scored by
//! `run(…, record: true)` on the objective's rollouts, at most `Slot`'s number at once. The best gains go to
//! `GAINS_PATH`, which nothing else writes.
//!
//! The search is in log space about the start: gain i is start_i · exp(x_i), so every gain stays positive
//! and one step size suits them all. An objective searches only the gains it exercises (measured-gait
//! design §7): before P3 (the gallop) the epaxial torques are held at their start, out of the search.
//!
//! **Chunks (§6.3).** The whole search, with the start gains it decodes against, is written every
//! generation (write, then rename) to `target/physcat/<objective>.cma.ron`. `--resume` carries on from it;
//! with `--budget-s` the run stops before a generation it expects to overrun, saves, prints `RESUME_NEEDED`
//! and exits 0. `scripts/physcat-optimise.sh` loops chunks in heavy until the generation cap.
//!
//! **Score (§6.2).** A candidate's score is (V, J): V the constraint violation in max form, J the effort,
//! ranked V first. Neither reads `Run::objective`. Terms whose signals do not exist yet are 0:
//! - V's walking slip per metre (no rolling allowance is measured in p-stand yet);
//! - the 1.25× margin: `platform_velocity` keeps its peak at any displacement, so at 1.25 × 5 cm its ramp
//!   is negative; the margin rollouts use the gated magnitude in the three directions;
//! - the second seed: the harness has no noise, so a second seed reruns the first.
//!
//! Standing V also holds the stand gates' clauses beyond §6.2, measured as they measure them, so no optimum
//! sits outside them (resting on the joint limits is free of work and activation): the hips' height
//! against `stance_hip_height` and the paw track's pin (G1), the stance hinges' limit margin (item 2's
//! `LIMIT_MARGIN_DEG`), the load split (item 8's `SPLIT_BAND`, about the body's statics), the mean fore
//! share against those statics (`SHARE_PIN`) and the standing posture's other stance_* bands in the
//! reference, by their checks' measure. A standing objective also scores
//! `run_still`, the 30 s stand from contact the quiet-stand gates measure (`score_still`), and takes the
//! hinge-rate gate's check as a precondition at the candidate's stance setting. It also holds items 3 (caps)
//! and 8 (the wrench realised) over the whole run, by the gates' own `cap_breaches` and `wrench_misses`. The log prints each new
//! best's V terms.
//!
//! **Margin (§6.2).** The rollouts turn the pushes and platform translations ±45°, not the tows: a turned
//! tow is a side load, and a feet-in-place stance isn't asked to hold one (cats step to it; the side tow is
//! `p-stand-tow-lateral`, reported).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use super::body::BODY;
use super::cma::{Cma, Score};
use super::control::{Gains, MAX_STIFFNESS_PER_RAD, STANDING_SHARES};
use super::rates::hinge_rates_are_quiet;
use super::{
    DRIFT_DEG, GAINS_PATH, LIMIT_MARGIN_DEG, LOAD_SUM_BW, Perturbation, Run, SPLIT_BAND, STILL_S,
    Scene, TRACK_PIN_M, Trace, fore_shares, gains, hip_height, muscle, paw_track, run, run_still,
    scene, stance_ranges, worst_load_sum,
};
use crate::analysis::metrics::{footfalls, slips, stance};
use crate::analysis::run::Slot;
use crate::reference::CatReference;
use crate::telemetry::record::{Record, RecordKind};

/// Population and the default generation cap (design §7).
const POPULATION: usize = 15;
const GENERATIONS: usize = 100;
/// Initial step, in log units: a factor of about 1.5 either way.
const STEP: f64 = 0.4;
const SEED: u64 = 1;
/// The start's height and pitch loops' slowest decay, 1/s [E]: `TRUNK_DECAY_MIN` with a quarter's margin.
const START_TRUNK_DECAY: f32 = 2.5;
/// How long after v* first asks for travel the start may take to release, s [E]: about one walk stride
/// period, the time a cat at rest takes to start walking on the cue.
const START_DEADLINE_S: f32 = 1.0;
/// The number of gains (measured-gait design §7): main's 22 less the oscillator's three (σ̂, ω_min, ω_D)
/// plus the gallop's two epaxial torques.
const DIMENSIONS: usize = 21;
/// The epaxial torques' places in `to_array`: exercised only by the gallop, so held before P3.
const EPAXIAL: [usize; 2] = [19, 20];

/// §6.2's bands: distance (0.9, 1.1)·∫v* after onset + 3 s; mean heading error 5°; back within 2 s of a
/// perturbation; footfalls half of 4 per reference stride.
const DISTANCE_BAND: (f32, f32) = (0.9, 1.1);
const DISTANCE_AFTER_ONSET_S: f32 = 3.0;
const HEADING_DEG: f32 = 5.0;
const RECOVER_S: f32 = 2.0;
const FOOTFALL_SHARE: f32 = 0.5;
/// Back: the pelvis within 1 cm of its standing height (design §7's harness measure); standing is its mean
/// over the second before the first perturbation.
const HEIGHT_BACK_M: f32 = 0.01;
/// The margin rollouts' directions: the gated one and ±45° (§6.2).
const MARGIN_YAWS_DEG: [f32; 3] = [0.0, 45.0, -45.0];
/// How far the quiet stand's mean fore share may sit from `STANDING_SHARES`: the shares gate's tolerance
/// (`gate::standing_shares_are_measured`).
const SHARE_PIN: f32 = 0.005;
/// Gains no cat could have (`Gains::feasible`), or a rollout that panicked: worse than any fall.
const UNSCORABLE: f64 = 1.0e3;

/// The objectives by name: their scenes.
fn objective(name: &str) -> Result<Vec<&'static str>, String> {
    match name {
        "p0" => Ok(vec!["p-stand"]),
        // §6.2: P1 is the stand, the start and the walk; P2 needs p-sweep (physcat-sweep).
        "p1" => Ok(vec!["p-stand", "p-start", "p-walk"]),
        other => Err(format!("no physcat objective `{other}` (have: p0, p1)")),
    }
}

/// The gains `objective` searches, by place in `to_array`: every one but the epaxial torques, which no
/// objective before P3 exercises (design §7).
fn searched(_objective: &str) -> Vec<usize> {
    (0..DIMENSIONS).filter(|i| !EPAXIAL.contains(i)).collect()
}

/// A scene's rollouts (§6.2 margin): with perturbations, one per direction in `MARGIN_YAWS_DEG`. The pushes
/// and platform translations turn; the tows don't, since a tow turned 45° has a 0.07 BW side part, the side
/// load the feet-in-place stance isn't asked to hold (cats step to it).
fn rollouts(base: &Scene) -> Vec<Scene> {
    if base.perturbations.is_empty() {
        return vec![base.clone()];
    }
    MARGIN_YAWS_DEG
        .iter()
        .map(|deg| {
            let turn = Quat::from_rotation_y(deg.to_radians());
            let mut s = base.clone();
            for (_, p) in &mut s.perturbations {
                *p = match *p {
                    Perturbation::Push(v) => Perturbation::Push(turn * v),
                    Perturbation::Platform(d) => Perturbation::Platform(turn * d),
                    // Unturned: a turned tow is a side load, which the feet-in-place stance isn't asked to
                    // hold (`p-stand-tow-lateral` is reported, not gated).
                    Perturbation::Tow(f) => Perturbation::Tow(f),
                };
            }
            s
        })
        .collect()
}

fn to_array(g: &Gains) -> [f32; DIMENSIONS] {
    [
        g.drive_p,
        g.drive_i,
        g.stance_stiffness,
        g.swing_stiffness,
        g.stance_damping_s,
        g.swing_damping_s,
        g.height_hz,
        g.height_zeta,
        g.pitch_hz,
        g.pitch_zeta,
        g.roll_hz,
        g.roll_zeta,
        g.lateral_hz,
        g.lateral_zeta,
        g.lateral_i,
        g.capture,
        g.heading,
        g.clearance_m,
        g.posture,
        g.tau_ext,
        g.tau_flex,
    ]
}

fn from_array(a: [f32; DIMENSIONS]) -> Gains {
    Gains {
        drive_p: a[0],
        drive_i: a[1],
        stance_stiffness: a[2],
        swing_stiffness: a[3],
        stance_damping_s: a[4],
        swing_damping_s: a[5],
        height_hz: a[6],
        height_zeta: a[7],
        pitch_hz: a[8],
        pitch_zeta: a[9],
        roll_hz: a[10],
        roll_zeta: a[11],
        lateral_hz: a[12],
        lateral_zeta: a[13],
        lateral_i: a[14],
        capture: a[15],
        heading: a[16],
        clearance_m: a[17],
        posture: a[18],
        tau_ext: a[19],
        tau_flex: a[20],
    }
}

/// The gains at search point `x` over the `searched` places; the rest stay at `start`.
fn decode(start: &Gains, searched: &[usize], x: &[f64]) -> Gains {
    let mut a = to_array(start);
    for (&i, x) in searched.iter().zip(x) {
        a[i] *= (*x as f32).exp();
    }
    from_array(a)
}

/// The reference stride length at `v`, m: v over the stride frequency 1.85·v^0.59 Hz (§7's report line)
/// [E].
fn stride_length(v: f32) -> f32 {
    v / (1.85 * v.powf(0.59))
}

fn yaw(rotation: Quat) -> f32 {
    let f = rotation * Vec3::NEG_Z;
    (-f.x).atan2(-f.z)
}

fn wrap(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// V's terms by name, summed over rollouts in the optimiser's log.
#[derive(Debug, Clone, Default, PartialEq)]
struct Terms(Vec<(&'static str, f32)>);

impl Terms {
    fn add(&mut self, name: &'static str, v: f32) {
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some((_, sum)) => *sum += v,
            None => self.0.push((name, v)),
        }
    }

    fn merge(&mut self, other: &Terms) {
        for &(name, v) in &other.0 {
            self.add(name, v);
        }
    }

    fn sum(&self) -> f32 {
        self.0.iter().map(|(_, v)| v).sum()
    }
}

impl std::fmt::Display for Terms {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        for (name, v) in self.0.iter().filter(|(_, v)| *v != 0.0) {
            write!(f, " {name} {v:.4}")?;
        }
        Ok(())
    }
}

/// V and J of one finished rollout (§6.2), and V's terms.
fn score(scene: &Scene, run: &Run) -> (Score, Terms) {
    let records: Vec<&Record> = run
        .telemetry
        .as_ref()
        .expect("recorded")
        .records
        .iter()
        .filter(|r| r.kind == RecordKind::Fixed)
        .collect();
    let big_t = scene.seconds;
    let dt = 1.0 / super::PHYSICS_HZ as f32;
    let target = |t: f32| scene.intent(t).speed;
    let onset = run.trace.iter().find(|s| target(s.t) > 0.0).map(|s| s.t);
    let pelvis = |r: &Record| r.bones["pelvis"].at.y;

    // The standing height: the pelvis over the second before the first perturbation (or the scene's
    // last second).
    let quiet_end = scene.perturbations.first().map_or(big_t, |p| p.0);
    let settled: Vec<f32> = records
        .iter()
        .filter(|r| (quiet_end - 1.0..quiet_end).contains(&r.t))
        .map(|r| pelvis(r))
        .collect();
    let standing = settled.iter().sum::<f32>() / settled.len().max(1) as f32;

    let mut v = Terms::default();
    // A scene that asks for travel and a start not released within `START_DEADLINE_S` of the ask: not
    // starting is a failure, scored as a fall at the onset (deviation from coupling §V, which scored it as only
    // short).
    let released = run.trace.iter().find(|s| s.released.is_some()).map(|s| s.t);
    let late = onset.filter(|t| released.is_none_or(|r| r > t + START_DEADLINE_S));
    let fall = if let Some(onset) = late {
        (big_t - onset).max(0.0) / big_t
    } else {
        run.fell_at.map_or(0.0, |t| (big_t - t).max(0.0) / big_t)
    };
    // Distance along the heading over [t₀, T], and its target ∫v*.
    let mut d = 0.0;
    let mut short = 0.0;
    if let Some(onset) = onset {
        let t0 = onset + DISTANCE_AFTER_ONSET_S;
        let heading = Vec3::new(-scene.yaw.sin(), 0.0, -scene.yaw.cos());
        let window: Vec<&super::Trace> = run.trace.iter().filter(|s| s.t >= t0).collect();
        let wanted: f32 = window.iter().map(|s| target(s.t) * dt).sum();
        if let (Some(a), Some(b)) = (window.first(), window.last()) {
            d = (b.com - a.com).dot(heading);
        }
        let (lo, hi) = (DISTANCE_BAND.0 * wanted, DISTANCE_BAND.1 * wanted);
        short = (1.0 - d / lo).max(0.0);
        v.add("distance", (d / hi - 1.0).max(0.0));
        // Footfalls after t₀, against half of 4 per reference stride over the distance covered.
        let after: Vec<&Record> = records.iter().copied().filter(|r| r.t >= t0).collect();
        let n_foot: usize = footfalls(&after).stances.iter().map(Vec::len).sum();
        let n_lo = FOOTFALL_SHARE * 4.0 * d.max(0.0) / stride_length(target(t0));
        if n_lo > 0.0 {
            v.add("footfalls", (1.0 - n_foot as f32 / n_lo).max(0.0));
        }
        // Stance slip per metre walked: stubbed (no rolling allowance from p-stand yet).
    } else {
        // Settling slip over the quiet window (G1's measure, against its band's top).
        let window: Vec<&Record> = records
            .iter()
            .copied()
            .filter(|r| r.t < quiet_end)
            .collect();
        let slip = slips(&window, &footfalls(&window))
            .into_iter()
            .fold(0.0, f64::max) as f32;
        let s_hi = CatReference::get().check("foot_slip_stance").max as f32;
        v.add("slip", (slip / s_hi - 1.0).max(0.0));
        // Standing height (G1): the hips over the settled second against `stance_hip_height`'s band.
        let hips: Vec<f32> = records
            .iter()
            .filter(|r| (quiet_end - 1.0..quiet_end).contains(&r.t))
            .map(|r| hip_height(r))
            .collect();
        let hip = hips.iter().sum::<f32>() / hips.len().max(1) as f32;
        let band = CatReference::get().check("stance_hip_height");
        v.add(
            "hip height",
            (band.min as f32 / hip.max(1e-3) - 1.0).max(0.0)
                + (hip / band.max as f32 - 1.0).max(0.0),
        );
        // Limit margin (item 2): the stance hinge nearest a joint limit over the quiet window after 1 s,
        // 0 at `LIMIT_MARGIN_DEG` or more, 1 on the limit.
        let rows: Vec<&Trace> = run
            .trace
            .iter()
            .filter(|t| (1.0..quiet_end).contains(&t.t))
            .collect();
        let nearest = stance_ranges(&rows)
            .iter()
            .map(|r| r.margin.to_degrees())
            .fold(f32::INFINITY, f32::min);
        v.add("limit margin", (1.0 - nearest / LIMIT_MARGIN_DEG).max(0.0));
        // Paw track (G1's pin) and load split (item 8's band), over the same window.
        let reference = CatReference::get();
        for (limb, legs) in [("fore", [0, 1]), ("hind", [2, 3])] {
            let want = reference.value(&format!("body.paw_track_width_stance_m.{limb}")) as f32;
            v.add(
                "track",
                ((paw_track(&rows, legs) - want).abs() / TRACK_PIN_M - 1.0).max(0.0),
            );
        }
        let loads = BODY.standing_loads();
        let standing = loads[0] + loads[1];
        let split = fore_shares(&rows)
            .iter()
            .map(|s| (s - standing).abs())
            .fold(0.0, f32::max);
        v.add("split", (split / SPLIT_BAND - 1.0).max(0.0));
        // The quiet stand's mean fore share against the body's statics (`control::STANDING_SHARES`), within
        // `SHARE_PIN` (the shares gate's tolerance).
        let shares = fore_shares(&rows);
        let mean = shares.iter().sum::<f32>() / shares.len().max(1) as f32;
        v.add(
            "share",
            ((mean - STANDING_SHARES[0]).abs() / SHARE_PIN - 1.0).max(0.0),
        );
        // Items 3 and 8 as the gates judge them, over the whole run (the stand, the translations and the
        // tow's window): each breach kind, and per 100 ms window whose realised wrench misses the QP's, a
        // tenth plus how far past the band (so the search sees a miss shrink before it goes).
        v.add("caps", cap_breaches(run, 0.0..big_t).len() as f32);
        v.add(
            "wrench",
            wrench_misses(run, scene, Some((1.0, quiet_end)), |_| true)
                .iter()
                .map(|(_, excess)| 0.1 + excess)
                .sum(),
        );
        // The standing posture against the reference's stance_* bands (DayJayne2007, Maas2010,
        // Poradowski2024), each measured as its check measures it over the settled second: how far outside
        // its band, in band widths. The hips' height is the term above.
        let settled: Vec<&Record> = records
            .iter()
            .copied()
            .filter(|r| (quiet_end - 1.0..quiet_end).contains(&r.t))
            .collect();
        for (id, value, _) in stance(&settled) {
            if id == "stance_hip_height" || !value.is_finite() {
                continue;
            }
            let band = reference.check(id);
            let width = (band.max - band.min).max(1e-9);
            v.add(
                "stance",
                (((band.min - value).max(0.0) + (value - band.max).max(0.0)) / width) as f32,
            );
        }
    }
    // Time lost added to the worse of the two (deviation from coupling §V's max alone): a run that falls
    // early is short by 1 whenever it falls, so without the sum a fall at 4 s scores as one at 9 s.
    v.add("fall", fall.max(short) + fall);

    // Mean heading error of the rear half, over [t₀, T] when travelling.
    let from = onset.map_or(0.0, |t| t + DISTANCE_AFTER_ONSET_S);
    let errors: Vec<f32> = records
        .iter()
        .filter(|r| r.t >= from)
        .filter_map(|r| r.body.as_ref())
        .map(|b| wrap(yaw(b.rotation) - scene.yaw))
        .collect();
    let mean_error = errors.iter().sum::<f32>() / errors.len().max(1) as f32;
    v.add(
        "heading",
        (mean_error.abs() / HEADING_DEG.to_radians() - 1.0).max(0.0),
    );

    // Recovery (G1): the last time after each platform translation, before the next perturbation, the
    // pelvis is off standing height; never back by then counts the whole window.
    let end = records.last().map_or(big_t, |r| r.t);
    for (at, _) in scene
        .perturbations
        .iter()
        .filter(|(_, p)| matches!(p, Perturbation::Platform(_)))
    {
        let next = scene.next_perturbation(*at);
        let last_off = records
            .iter()
            .rev()
            .skip_while(|r| r.t >= next)
            .take_while(|r| r.t > *at)
            .find(|r| (pelvis(r) - standing).abs() > HEIGHT_BACK_M)
            .map_or(*at, |r| r.t);
        let t_recover = if last_off < next.min(end) - 0.5 {
            last_off - at
        } else {
            next - at
        };
        v.add("recovery", (t_recover / RECOVER_S - 1.0).max(0.0));
    }

    // J: positive hinge work per weight and distance (standing: the standing hip height), plus the mean
    // of Σ a_j².
    let body = &*BODY;
    let (work, effort) = work_and_effort(&run.trace, dt);
    let length = if onset.is_some() { d } else { standing };
    let j = work / (body.total_mass * 9.81 * length.max(1e-3)) + effort / big_t;
    (
        Score {
            violation: f64::from(v.sum()),
            effort: f64::from(j),
        },
        v,
    )
}

/// V's terms on `run_still`: the clauses the quiet-stand gates hold there, measured as they measure them,
/// from 1 s on: a fall, the stance hinges' limit margin and drift (item 2's `LIMIT_MARGIN_DEG` and
/// `DRIFT_DEG`), the loads' sum (item 4's `LOAD_SUM_BW`) and the load split (item 7's `SPLIT_BAND`).
fn score_still(run: &Run) -> Terms {
    let mut v = Terms::default();
    v.add(
        "still fall",
        run.fell_at
            .map_or(0.0, |t| (STILL_S - t).max(0.0) / STILL_S),
    );
    let rows: Vec<&Trace> = run.trace.iter().filter(|t| t.t >= 1.0).collect();
    let ranges = stance_ranges(&rows);
    let nearest = ranges
        .iter()
        .map(|r| r.margin.to_degrees())
        .fold(f32::INFINITY, f32::min);
    v.add("still margin", (1.0 - nearest / LIMIT_MARGIN_DEG).max(0.0));
    let drift = ranges
        .iter()
        .map(|r| (r.hi - r.lo).to_degrees())
        .fold(0.0, f32::max);
    v.add("still drift", (drift / DRIFT_DEG - 1.0).max(0.0));
    let (_, sum) = worst_load_sum(&rows);
    v.add(
        "still load sum",
        ((sum - 1.0).abs() / LOAD_SUM_BW - 1.0).max(0.0),
    );
    let all: Vec<&Trace> = run.trace.iter().collect();
    let loads = BODY.standing_loads();
    let split = fore_shares(&all)
        .iter()
        .skip(1)
        .map(|s| (s - (loads[0] + loads[1])).abs())
        .fold(0.0, f32::max);
    v.add("still split", (split / SPLIT_BAND - 1.0).max(0.0));
    v
}

/// Design §9.1 item 3's breaches over `run`'s rows in `during` (`gate::stand_stays_within_caps`): a QP
/// hinge's Jᵀ F + g over its cap, a change-cap hit or a gravity-limited step.
pub(crate) fn cap_breaches(run: &Run, during: std::ops::Range<f32>) -> Vec<String> {
    let rows: Vec<&Trace> = run.trace.iter().filter(|t| during.contains(&t.t)).collect();
    let over = rows
        .iter()
        .flat_map(|t| t.held.iter().map(move |(tau, cap)| (t.t, tau.abs() - cap)))
        .filter(|(_, excess)| *excess > 1e-6)
        .collect::<Vec<_>>();
    let capped = rows.iter().filter(|t| t.qp.capped).count();
    let limited = rows.iter().filter(|t| t.gravity_limited).count();
    let mut failed = Vec::new();
    if let Some((t, excess)) = over.first() {
        failed.push(format!(
            "Jᵀ F + g over a cap: {} hinge-steps, first {excess:.4} N·m at {t:.3} s",
            over.len()
        ));
    }
    if capped > 0 {
        failed.push(format!("{capped} QP cap hits"));
    }
    if limited > 0 {
        failed.push(format!("{limited} gravity-limited steps"));
    }
    failed
}

/// Design §9.1 item 8's misses in `run` of `scene` (`gate::stance_wrench_is_realised`): over the `quiet`
/// window, if any, and through each perturbation `judged` picks. Each miss with its size past the band,
/// in units of the band (1 for a realised force the wrong way).
pub(crate) fn wrench_misses(
    run: &Run,
    scene: &Scene,
    quiet: Option<(f32, f32)>,
    judged: impl Fn(&Perturbation) -> bool,
) -> Vec<(String, f32)> {
    const MISS_BW: f32 = 0.05;
    const WINDOW_S: f32 = 0.1;
    let weight = BODY.total_mass * 9.81;
    let pairs: Vec<(&Trace, &Trace)> = run.trace.windows(2).map(|w| (&w[0], &w[1])).collect();
    let window = |from: f32| -> Vec<(&Trace, &Trace)> {
        pairs
            .iter()
            .copied()
            .filter(|(asked, _)| (from..from + WINDOW_S).contains(&asked.t))
            .collect()
    };
    let in_stance = |t: &Trace, leg: usize| t.stance[leg];
    let mut failed = Vec::new();
    // Returns the window's commanded and realised summed horizontal force, N.
    let check = |from: f32, failed: &mut Vec<(String, f32)>| -> (Vec3, Vec3) {
        let rows = window(from);
        let n = rows.len() as f32;
        for leg in 0..4 {
            if !rows.iter().all(|(asked, _)| in_stance(asked, leg)) {
                continue;
            }
            let asked = rows.iter().map(|(a, _)| a.qp.forces[leg].y).sum::<f32>() / n;
            let got = rows.iter().map(|(_, m)| m.grf[leg].y).sum::<f32>() / n;
            let excess = (got - asked).abs() / (MISS_BW * weight) - 1.0;
            if excess > 0.0 {
                failed.push((
                    format!("{from:.1} s, leg {leg}: vertical {got:.2} N for {asked:.2} N asked"),
                    excess,
                ));
            }
        }
        let flat = |v: Vec3| v.with_y(0.0);
        let asked = rows
            .iter()
            .map(|(a, _)| flat(a.qp.forces.iter().sum::<Vec3>()))
            .sum::<Vec3>()
            / n;
        let got = rows
            .iter()
            .map(|(_, m)| flat(m.grf.iter().sum::<Vec3>()))
            .sum::<Vec3>()
            / n;
        let excess = (got - asked).length() / (MISS_BW * weight) - 1.0;
        if excess > 0.0 {
            failed.push((
                format!("{from:.1} s: horizontal {got} N for {asked} N asked"),
                excess,
            ));
        }
        (asked, got)
    };
    if let Some((start, end)) = quiet {
        let mut from = start;
        while from + WINDOW_S <= end {
            check(from, &mut failed);
            from += WINDOW_S;
        }
    }
    for (at, p) in scene.perturbations.iter().filter(|(_, p)| judged(p)) {
        assert!(matches!(
            p,
            Perturbation::Platform(_) | Perturbation::Tow(_)
        ));
        let mut live = false;
        let mut from = *at;
        while from < at + p.seconds() {
            let (asked, got) = check(from, &mut failed);
            if asked.length() >= MISS_BW * weight {
                live = true;
                if got.dot(asked) <= 0.0 {
                    failed.push((
                        format!("{from:.1} s: horizontal {got} N against {asked} N asked"),
                        1.0,
                    ));
                }
            }
            from += WINDOW_S;
        }
        if !live && matches!(p, Perturbation::Tow(_)) {
            failed.push((
                format!("the perturbation at {at} s never commands |ΣF_h| ≥ {MISS_BW} BW"),
                1.0,
            ));
        }
    }
    failed
}

/// A hinge's activation a_j = |τ_j|/τmax_j + k_j/k_max,j (design §9.1 item 6), with `applied` its torque
/// after the cap and `k` its commanded stiffness; k_max,j = `MAX_STIFFNESS_PER_RAD` × its strength (the
/// controller's: the mean of its two directions' τmax).
fn activation(group: muscle::Group, applied: f32, k: f32) -> f32 {
    let strength = muscle::strength(group);
    let tau_max = if applied >= 0.0 {
        strength.plus.tau_max
    } else {
        strength.minus.tau_max
    };
    let k_max = MAX_STIFFNESS_PER_RAD * 0.5 * (strength.plus.tau_max + strength.minus.tau_max);
    applied.abs() / tau_max + k / k_max
}

/// Over `trace`: the positive hinge work, J, and ∫ Σ a_j² dt.
fn work_and_effort(trace: &[Trace], dt: f32) -> (f32, f32) {
    let mut work = 0.0;
    let mut effort = 0.0;
    for (s, next) in trace.iter().zip(trace.iter().skip(1)) {
        for (i, seg) in BODY.segments.iter().enumerate() {
            let Some(hinge) = seg.hinge else {
                continue;
            };
            let (tau, cap) = s.hinges[i];
            let applied = tau.signum() * tau.abs().min(cap);
            let rate = (next.angles[i] - s.angles[i]) / dt;
            work += (applied * rate).max(0.0) * dt;
            let a = activation(hinge.group, applied, s.stiffness[i]);
            effort += a * a * dt;
        }
    }
    (work, effort)
}

/// A candidate's score: V summed over every rollout, J summed over scenes of the mean over each scene's
/// rollouts, and V's terms. A standing objective adds `run_still`'s terms to V. Gains no cat could have, or
/// whose stance setting rings the hinge rates (`hinge_rates_are_quiet`, the gate's own check), are
/// unscorable.
fn evaluate(gains: Gains, scenes: &[&'static str]) -> (Score, Terms) {
    let unscorable = || {
        (
            Score {
                violation: UNSCORABLE,
                effort: UNSCORABLE,
            },
            Terms::default(),
        )
    };
    if !gains.feasible() || hinge_rates_are_quiet(&gains).is_err() {
        return unscorable();
    }
    let mut total = Score {
        violation: 0.0,
        effort: 0.0,
    };
    let mut terms = Terms::default();
    for name in scenes {
        let variants = rollouts(&scene(name));
        for s in &variants {
            let one = {
                let _slot = Slot::take();
                // A hinge too stiff for the substep panics in `motor_setting`: unscorable, not fatal.
                std::panic::catch_unwind(|| score(s, &run(s, gains, true)))
            };
            let (one, t) = one.unwrap_or_else(|_| unscorable());
            total.violation += one.violation;
            total.effort += one.effort / variants.len() as f64;
            terms.merge(&t);
        }
    }
    if scenes.contains(&"p-stand") {
        let still = {
            let _slot = Slot::take();
            std::panic::catch_unwind(|| score_still(&run_still(gains)))
        };
        let Ok(t) = still else {
            return unscorable();
        };
        total.violation += f64::from(t.sum());
        terms.merge(&t);
    }
    (total, terms)
}

/// What `--resume` reads: the search, and what it searches about.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Saved {
    objective: String,
    start: Gains,
    cma: Cma,
}

fn state_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/physcat")
        .join(format!("{name}.cma.ron"))
}

/// Writes `text` to `path` by write-then-rename, so a kill never leaves half a file.
fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let tmp = path.with_extension("ron.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

fn save(path: &Path, saved: &Saved) -> Result<(), String> {
    let text = ron::ser::to_string_pretty(saved, ron::ser::PrettyConfig::default())
        .map_err(|e| e.to_string())?;
    write_atomic(path, &(text + "\n"))
}

const USAGE: &str =
    "usage: catsim --physcat-optimise <p0|p1> [--resume] [--budget-s <s>] [--generations <n>]";

struct Args {
    name: String,
    resume: bool,
    budget: Option<Duration>,
    generations: usize,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let name = args.first().ok_or(USAGE)?.clone();
    let mut out = Args {
        name,
        resume: false,
        budget: None,
        generations: GENERATIONS,
    };
    let mut rest = args[1..].iter();
    while let Some(a) = rest.next() {
        let mut value = |what: &str| {
            rest.next()
                .and_then(|n| n.parse::<u64>().ok())
                .ok_or(format!("`{what}` needs a number"))
        };
        match a.as_str() {
            "--resume" => out.resume = true,
            "--budget-s" => out.budget = Some(Duration::from_secs(value(a)?)),
            "--generations" => out.generations = value(a)? as usize,
            other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
        }
    }
    Ok(out)
}

/// Runs the optimiser from the command line's arguments after `--physcat-optimise`.
pub fn main(args: &[String]) -> Result<(), String> {
    let args = parse(args)?;
    let scenes = objective(&args.name)?;
    let searched = searched(&args.name);
    let path = state_path(&args.name);
    let mut saved = match std::fs::read_to_string(&path) {
        Ok(text) if args.resume => {
            ron::from_str::<Saved>(&text).map_err(|e| format!("{}: {e}", path.display()))?
        }
        _ => Saved {
            objective: args.name.clone(),
            // The trunk-loop bounds (design §7) at a margin, so the search starts inside them.
            start: gains().with_trunk_decay(START_TRUNK_DECAY),
            cma: Cma::new(vec![0.0; searched.len()], STEP, POPULATION, SEED),
        },
    };
    let begun = Instant::now();
    let mut longest = Duration::ZERO;
    eprintln!(
        "{}: generation {} of {}, state {}",
        args.name,
        saved.cma.generation,
        args.generations,
        path.display()
    );
    // Quiet the panic hook: unscorable candidates are expected.
    std::panic::set_hook(Box::new(|_| {}));
    while saved.cma.generation < args.generations {
        if let Some(budget) = args.budget
            && begun.elapsed() + longest > budget
        {
            save(&path, &saved)?;
            let _ = std::panic::take_hook();
            println!(
                "RESUME_NEEDED: {} at generation {} of {}",
                args.name, saved.cma.generation, args.generations
            );
            return Ok(());
        }
        let started = Instant::now();
        let population = saved.cma.ask().to_vec();
        save(&path, &saved)?;
        let start = saved.start;
        let results: Vec<(Score, Terms)> = std::thread::scope(|s| {
            let jobs: Vec<_> = population
                .iter()
                .map(|x| {
                    let (scenes, searched) = (&scenes, &searched);
                    s.spawn(move || evaluate(decode(&start, searched, x), scenes))
                })
                .collect();
            jobs.into_iter()
                .map(|j| j.join().expect("a scoring thread"))
                .collect()
        });
        let scores: Vec<Score> = results.iter().map(|r| r.0).collect();
        let before = saved.cma.best.as_ref().map(|b| b.1);
        saved.cma.tell(&scores);
        save(&path, &saved)?;
        let (x, best) = saved.cma.best.clone().expect("a best after a generation");
        if before != Some(best) {
            write_gains(&decode(&saved.start, &searched, &x))?;
        }
        longest = longest.max(started.elapsed());
        println!(
            "generation {}: best V {:.4} J {:.4} (f {:.4}), σ {:.3}, {:.0} s",
            saved.cma.generation,
            best.violation,
            best.effort,
            best.logged(),
            saved.cma.sigma,
            started.elapsed().as_secs_f64()
        );
        if before != Some(best)
            && let Some((_, terms)) = results.iter().find(|r| r.0 == best)
        {
            println!("  new best's V terms:{terms}");
        }
    }
    let _ = std::panic::take_hook();
    let best = saved
        .cma
        .best
        .as_ref()
        .map(|b| (b.1, decode(&saved.start, &searched, &b.0)));
    println!(
        "DONE: {} at generation {}: {best:?}",
        args.name, saved.cma.generation
    );
    Ok(())
}

fn write_gains(g: &Gains) -> Result<(), String> {
    let text = ron::ser::to_string_pretty(g, ron::ser::PrettyConfig::default())
        .map_err(|e| e.to_string())?;
    write_atomic(Path::new(GAINS_PATH), &(text + "\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stiffness_counts_in_the_effort() {
        let group = muscle::Group::Knee;
        let st = muscle::strength(group);
        let k_max = MAX_STIFFNESS_PER_RAD * 0.5 * (st.plus.tau_max + st.minus.tau_max);
        assert!((activation(group, 0.0, k_max) - 1.0).abs() < 1e-6);
        let n = BODY.segments.len();
        let trace = |k: f32| -> Vec<Trace> {
            (0..3)
                .map(|step| Trace {
                    t: step as f32 / 240.0,
                    angles: vec![0.01 * step as f32; n],
                    hinges: vec![(0.2, 1.0); n],
                    stiffness: vec![k; n],
                    ..default()
                })
                .collect()
        };
        let (work_soft, soft) = work_and_effort(&trace(1.0), 1.0 / 240.0);
        let (work_stiff, stiff) = work_and_effort(&trace(4.0), 1.0 / 240.0);
        assert_eq!(work_soft, work_stiff);
        assert!(stiff > soft, "{stiff} vs {soft}");
    }

    #[test]
    fn gains_round_trip() {
        let g = Gains::default();
        assert_eq!(from_array(to_array(&g)), g);
        let all: Vec<usize> = (0..DIMENSIONS).collect();
        assert_eq!(decode(&g, &all, &[0.0; DIMENSIONS]), g);
    }

    /// Design §7: 21 gains, and before P3 the epaxial torques are out of the search, held at their start.
    #[test]
    fn epaxial_gains_are_held_before_the_gallop() {
        assert_eq!(DIMENSIONS, 21);
        let g = Gains::default();
        assert_eq!(to_array(&g)[EPAXIAL[0]], g.tau_ext);
        assert_eq!(to_array(&g)[EPAXIAL[1]], g.tau_flex);
        assert!(
            g.tau_ext > 0.0 && g.tau_flex > 0.0,
            "nonzero, so log space can move them"
        );
        for name in ["p0", "p1"] {
            let searched = searched(name);
            assert_eq!(searched.len(), DIMENSIONS - 2);
            let moved = decode(&g, &searched, &vec![1.0; searched.len()]);
            assert_eq!((moved.tau_ext, moved.tau_flex), (g.tau_ext, g.tau_flex));
            assert!(moved.drive_p > g.drive_p);
        }
    }

    #[test]
    fn arguments() {
        let a = parse(&["p0", "--resume", "--budget-s", "1500"].map(String::from)).unwrap();
        assert!(a.resume);
        assert_eq!(a.budget, Some(Duration::from_secs(1500)));
        assert_eq!(a.generations, GENERATIONS);
        assert!(parse(&["p0", "--budget-s"].map(String::from)).is_err());
    }

    #[test]
    fn margin_rollouts_turn_the_perturbations() {
        let stand = rollouts(&scene("p-stand"));
        assert_eq!(stand.len(), 3);
        assert_eq!(stand[0], scene("p-stand"));
        let Perturbation::Platform(d) = stand[1].perturbations[0].1 else {
            panic!("a platform");
        };
        assert!((d.length() - super::super::PLATFORM_M).abs() < 1e-6);
        assert_eq!(rollouts(&scene("p-walk")).len(), 1);
    }

    #[test]
    fn margin_rollouts_leave_the_tows_unturned() {
        let base = Scene {
            name: "margin",
            seconds: 4.0,
            perturbations: vec![
                (1.0, Perturbation::Push(Vec3::X)),
                (2.0, Perturbation::Platform(Vec3::NEG_X)),
                (3.0, Perturbation::Tow(Vec3::NEG_Z)),
            ],
            speed: Vec::new(),
            yaw: 0.0,
        };
        for turned in &rollouts(&base)[1..] {
            let p: Vec<Perturbation> = turned.perturbations.iter().map(|(_, p)| *p).collect();
            let (Perturbation::Push(push), Perturbation::Platform(platform)) = (p[0], p[1]) else {
                panic!("{p:?}");
            };
            assert!(push.z.abs() > 0.5 && platform.z.abs() > 0.5, "{p:?}");
            assert_eq!(p[2], Perturbation::Tow(Vec3::NEG_Z));
        }
    }

    #[test]
    fn saved_state_round_trips() {
        let mut saved = Saved {
            objective: "p0".into(),
            start: Gains::default(),
            cma: Cma::new(vec![0.0; DIMENSIONS], STEP, POPULATION, SEED),
        };
        saved.cma.ask();
        let text = ron::ser::to_string_pretty(&saved, ron::ser::PrettyConfig::default()).unwrap();
        assert_eq!(ron::from_str::<Saved>(&text).unwrap(), saved);
    }
}
