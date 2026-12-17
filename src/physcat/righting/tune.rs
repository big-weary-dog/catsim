//! The plan's search: CMA-ES (`physcat::cma`) over the key times and postures, each candidate dropped in
//! flight (no ground) and scored by `score`. Prints the best plan as the code of `Plan::tuned`:
//!
//!     HEAVY_NOBROWSER=1 heavy cargo test --release physcat::righting::tune -- --ignored --nocapture

use super::*;
use crate::physcat::cma::{Cma, Score};

/// Keys in a plan.
pub const KEYS: usize = 6;
/// The search's parameters: per key, its time step from the last (a share of `KEY_SPAN_S`) and its
/// posture.
const PARAMS: usize = KEYS * (1 + CHANNELS.len()) + 1;
const KEY_MIN_S: f64 = 0.015;
const KEY_SPAN_S: f64 = 0.08;
/// How long a candidate falls, s: past the latest it may right, to see it stay righted and settled.
const FLIGHT_S: f64 = 0.42;
/// Target time by which the plan finishes into reach, s: leaves time for `Landing`'s reach and
/// 60 ms preactivation before a 0.5 m drop touches down (~0.32 s).
const SETTLE_S: f64 = 0.25;
/// Target nose-down pitch at the end of righting, rad (~14.3°, matching `landing::scenes::PITCH_RAD`):
/// puts the fore paws 15–40 ms ahead of the hind paws at touchdown across 0.5–1.0 m drops (`landing.contact_order`).
const TARGET_PITCH_RAD: f64 = -0.25;

/// The `Plan::reach` offset from standing that puts every limb at `landing::Tuning::default().reach`
/// and every axial hinge at its standing angle (0), so handoff to `Landing` is seamless.
pub fn landing_reach() -> Posture {
    use crate::physcat::landing::Tuning;
    let tree = Tree::anatomy31();
    let standing = BODY.standing_angles();
    let pose = Tuning::default().reach;
    let mut reach = [0.0; CHANNELS.len()];
    for l in &tree.links {
        let Some(ch) = channel_of(&l.name) else {
            continue;
        };
        let target = match ch {
            Channel::Scapula => pose.scapula,
            Channel::Shoulder => pose.shoulder,
            Channel::Elbow => pose.elbow,
            Channel::Hip => pose.hip,
            Channel::Knee => pose.knee,
            Channel::Ankle => pose.ankle,
            _ => continue,
        };
        let start_q = BODY
            .segments
            .iter()
            .position(|s| s.name == l.name)
            .map_or(0.0, |idx| f64::from(standing[idx]));
        let c = CHANNELS.iter().position(|x| *x == ch).expect("a channel");
        reach[c] = (to_share(target, l.lo, l.hi) - to_share(start_q, l.lo, l.hi)).clamp(-1.0, 1.0);
    }
    reach
}

pub fn decode(x: &[f64]) -> Plan {
    let mut t = 0.0;
    let keys = (0..KEYS)
        .map(|k| {
            let row = &x[k * (1 + CHANNELS.len())..(k + 1) * (1 + CHANNELS.len())];
            t += KEY_MIN_S + KEY_SPAN_S * row[0].clamp(0.0, 1.0);
            (t, std::array::from_fn(|c| row[1 + c].clamp(-1.0, 1.0)))
        })
        .collect();
    let reach_s = KEY_MIN_S + KEY_SPAN_S * x[PARAMS - 1].clamp(0.0, 1.0);
    Plan {
        keys,
        reach_s,
        reach: landing_reach(),
    }
}

pub fn encode(plan: &Plan) -> Vec<f64> {
    let mut x = Vec::with_capacity(PARAMS);
    let mut last = 0.0;
    for (t, p) in &plan.keys {
        x.push((t - last - KEY_MIN_S) / KEY_SPAN_S);
        last = *t;
        x.extend_from_slice(p);
    }
    x.push((plan.reach_s - KEY_MIN_S) / KEY_SPAN_S);
    x
}

fn wrap_rad(r: f64) -> f64 {
    r - (r / std::f64::consts::TAU).round() * std::f64::consts::TAU
}

fn pitch_rad(rot: DQuat) -> f64 {
    (rot * DVec3::NEG_Z).y.clamp(-1.0, 1.0).asin()
}

/// A plan's score from its drop: infeasible by how far either half is from righted at `reached` and
/// after, and by how long past `SETTLE_S` it is still moving into its landing posture; then by how
/// squarely (zero roll, zero head roll, straight spine, nose-down pitch) it holds from `reached` to
/// `FLIGHT_S`, when it righted, and its front-to-rear lag.
pub fn score(plan: &Plan, trace: &Trace) -> Score {
    if trace.blew_up {
        return Score {
            violation: f64::INFINITY,
            effort: f64::INFINITY,
        };
    }
    let reached = plan.keys.last().map_or(0.0, |k| k.0) + plan.reach_s;
    let mut violation =
        10.0 * (reached - SETTLE_S).max(0.0) + 100.0 * (trace.overrun - 0.008).max(0.0);
    for s in trace.samples.iter().filter(|s| s.t >= reached) {
        violation +=
            (s.front_tilt - RIGHTED_TILT_RAD).max(0.0) + (s.rear_tilt - RIGHTED_TILT_RAD).max(0.0);
    }
    let righted = trace.righted_at().unwrap_or(1.0);
    let lag = match (trace.turned_at(|s| s.front), trace.turned_at(|s| s.rear)) {
        (Some(f), Some(r)) => r - f,
        _ => 0.0,
    };
    let fi = trace
        .names
        .iter()
        .position(|n| n == "thorax_2")
        .unwrap_or(0);
    let ri = trace.names.iter().position(|n| n == "pelvis").unwrap_or(0);
    let settled: Vec<&Sample> = trace.samples.iter().filter(|s| s.t >= reached).collect();
    let n = settled.len().max(1) as f64;
    let roll_err: f64 = settled
        .iter()
        .map(|s| wrap_rad(s.front).abs() + wrap_rad(s.rear).abs() + 0.5 * wrap_rad(s.head).abs())
        .sum::<f64>()
        / n;
    let pitch_err: f64 = settled
        .iter()
        .map(|s| {
            (pitch_rad(s.pose[fi].1) - TARGET_PITCH_RAD).abs()
                + (pitch_rad(s.pose[ri].1) - TARGET_PITCH_RAD).abs()
        })
        .sum::<f64>()
        / n;
    let spine_err: f64 = settled
        .iter()
        .map(|s| {
            let rel = s.pose[ri].1.inverse() * s.pose[fi].1;
            2.0 * rel.w.abs().clamp(0.0, 1.0).acos()
        })
        .sum::<f64>()
        / n;
    let effort = 8.0 * roll_err
        + 5.0 * spine_err
        + 3.0 * pitch_err
        + 0.25 * trace.settle_qd
        + 0.3 * righted
        + 0.3 * (lag - 0.083).abs();
    Score { violation, effort }
}

#[test]
#[ignore = "a search"]
fn tune() {
    let seed: u64 = std::env::var("RIGHTING_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let gens: usize = std::env::var("RIGHTING_GENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(150);
    let mut cma = Cma::new(encode(&Plan::tuned()), 0.12, 24, seed);
    let threads = 6;
    for g in 0..gens {
        let pop = cma.ask().to_vec();
        let scores: Vec<Score> = std::thread::scope(|s| {
            let chunks: Vec<_> = pop
                .chunks(pop.len().div_ceil(threads))
                .map(|chunk| {
                    s.spawn(move || {
                        chunk
                            .iter()
                            .map(|x| {
                                let plan = decode(x);
                                let run = Run::flight(FLIGHT_S);
                                score(&plan, &drop(&plan, run))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            chunks
                .into_iter()
                .flat_map(|h| h.join().expect("a run"))
                .collect()
        });
        cma.tell(&scores);
        if let Some((_, best)) = &cma.best
            && g % 10 == 0
        {
            println!(
                "gen {g}: violation {:.3} effort {:.4}",
                best.violation, best.effort
            );
        }
    }
    let (x, best) = cma.best.clone().expect("a best");
    let plan = decode(&x);
    let trace = drop(&plan, Run::flight(FLIGHT_S));
    println!(
        "best: {best:?}, righted at {:?}, front {:?} rear {:?}",
        trace.righted_at(),
        trace.turned_at(|s| s.front),
        trace.turned_at(|s| s.rear)
    );
    let code = plan.code();
    println!("{code}");
    if std::env::var("RIGHTING_WRITE").is_ok() {
        std::fs::write("src/physcat/righting/plan.rs", code).expect("plan.rs");
    }
}

#[test]
#[ignore = "a search"]
fn tune_fall() {
    use super::fall;
    use crate::physcat::landing::Tuning;
    let mut cma = Cma::new(encode(&Plan::tuned()), 0.06, 12, 3);
    let threads = 6;
    for g in 0..15 {
        let pop = cma.ask().to_vec();
        let results: Vec<(Score, bool)> = std::thread::scope(|s| {
            let chunks: Vec<_> = pop
                .chunks(pop.len().div_ceil(threads))
                .map(|chunk| {
                    s.spawn(move || {
                        chunk
                            .iter()
                            .map(|x| {
                                let plan = decode(x);
                                let fl = drop(&plan, Run::flight(0.35));
                                if fl.blew_up
                                    || fl.righted_at().is_none_or(|t| t > 0.25)
                                    || fl.overrun > 0.008
                                {
                                    return (
                                        Score {
                                            violation: 100.0,
                                            effort: 100.0,
                                        },
                                        false,
                                    );
                                }
                                let d10 = fall::drop_with(
                                    1.0,
                                    plan.clone(),
                                    Tuning::default(),
                                    fall::HANDOVER_TC_S,
                                );
                                let f10 = fall::failures(&d10);
                                let mut viol = 0.0;
                                if d10.sternum <= 0.0 {
                                    viol += -d10.sternum * 100.0 + 0.1;
                                }
                                if d10.stood.is_none_or(|t| t > 1.0) {
                                    viol += 1.0;
                                }
                                if d10.overrun.0 > fall::RANGE_SLACK_RAD {
                                    viol += (d10.overrun.0 - fall::RANGE_SLACK_RAD) * 100.0;
                                }
                                if !f10.is_empty() && viol == 0.0 {
                                    viol += 0.5;
                                }
                                let effort = d10.stood.unwrap_or(2.0) - d10.sternum * 10.0;
                                if f10.is_empty() {
                                    let d05 = fall::drop_with(
                                        0.5,
                                        plan.clone(),
                                        Tuning::default(),
                                        fall::HANDOVER_TC_S,
                                    );
                                    let d07 = fall::drop_with(
                                        0.7,
                                        plan.clone(),
                                        Tuning::default(),
                                        fall::HANDOVER_TC_S,
                                    );
                                    if fall::failures(&d05).is_empty()
                                        && fall::failures(&d07).is_empty()
                                    {
                                        return (
                                            Score {
                                                violation: 0.0,
                                                effort,
                                            },
                                            true,
                                        );
                                    }
                                    viol += 0.2;
                                }
                                (
                                    Score {
                                        violation: viol,
                                        effort,
                                    },
                                    false,
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            chunks
                .into_iter()
                .flat_map(|h| h.join().expect("a run"))
                .collect()
        });
        let scores: Vec<Score> = results.iter().map(|r| r.0).collect();
        cma.tell(&scores);
        if let Some((_, best)) = &cma.best {
            println!(
                "gen {g}: violation {:.4} effort {:.4}",
                best.violation, best.effort
            );
        }
        if let Some(idx) = results.iter().position(|r| r.1) {
            let plan = decode(&pop[idx]);
            println!("FOUND ALL-PASS PLAN at gen {g}!");
            println!("{}", plan.code());
            return;
        }
    }
    let (x, best) = cma.best.clone().expect("a best");
    println!("best (not all-pass): {best:?}");
    println!("{}", decode(&x).code());
}

#[test]
#[ignore = "a probe"]
fn blowups() {
    let mut cma = Cma::new(encode(&Plan::tuned()), 0.4, 60, 7);
    let pop = cma.ask().to_vec();
    let bad = pop
        .iter()
        .filter(|x| {
            let t = drop(&decode(x), Run::flight(FLIGHT_S));
            !t.samples.last().expect("a sample").front.is_finite()
        })
        .count();
    println!("blew up: {bad} of {}", pop.len());
}
