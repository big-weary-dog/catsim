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
/// How long a candidate falls, s: past the latest it may right, to see it stay righted.
const FLIGHT_S: f64 = 0.38;
/// The latest it may right, s: `righting.righting_complete_s`'s upper bound.
pub const DEADLINE_S: f64 = 0.30;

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
        reach: Plan::tuned().reach,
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

/// A plan's score from its drop: infeasible by how far either half is from righted at the deadline and
/// after, and by how long past the deadline it is still moving into its landing posture (a drop from the
/// lowest reference height lands about then); then by when it righted, and by how far the front-to-rear
/// lag is from the reference's.
pub fn score(plan: &Plan, trace: &Trace) -> Score {
    if trace.blew_up {
        return Score {
            violation: f64::INFINITY,
            effort: f64::INFINITY,
        };
    }
    let reached = plan.keys.last().map_or(0.0, |k| k.0) + plan.reach_s;
    let mut violation = 10.0 * (reached - DEADLINE_S).max(0.0);
    for s in trace.samples.iter().filter(|s| s.t >= DEADLINE_S) {
        violation +=
            (s.front_tilt - RIGHTED_TILT_RAD).max(0.0) + (s.rear_tilt - RIGHTED_TILT_RAD).max(0.0);
    }
    let righted = trace.righted_at().unwrap_or(1.0);
    let lag = match (trace.turned_at(|s| s.front), trace.turned_at(|s| s.rear)) {
        (Some(f), Some(r)) => r - f,
        _ => 0.0,
    };
    // The end of the flight: still, both halves' backs up.
    let last = trace.samples.last().expect("a sample");
    let effort = righted + 2.0 * (lag - 0.083).abs() + 0.05 * (last.front_tilt + last.rear_tilt);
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
    let keep_momentum = std::env::var("RIGHTING_KEEP_MOMENTUM").as_deref() != Ok("0");
    let mut cma = Cma::new(encode(&Plan::tuned()), 0.25, 24, seed);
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
                                let run = Run {
                                    keep_momentum,
                                    ..Run::flight(FLIGHT_S)
                                };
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
    let trace = drop(
        &plan,
        Run {
            keep_momentum,
            ..Run::flight(FLIGHT_S)
        },
    );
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
