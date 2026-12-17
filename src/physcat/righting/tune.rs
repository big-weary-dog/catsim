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
/// How long a candidate falls, s: past the latest it may right, to see it stay righted; the gate test's
/// flight, so a plan that tips back out of righted before the test's end scores as it is judged.
pub const FLIGHT_S: f64 = 0.40;
/// The latest it may right, s: `righting.righting_complete_s`'s upper bound.
pub const DEADLINE_S: f64 = 0.30;

/// `x` to `Plan::code`'s four decimals, so the plan scored is the plan written: righting is chaotic enough
/// that the 5e-5 a printed constant moves can turn a righted drop into one that doesn't right.
fn written(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

pub fn decode(x: &[f64]) -> Plan {
    let mut t = 0.0;
    let keys = (0..KEYS)
        .map(|k| {
            let row = &x[k * (1 + CHANNELS.len())..(k + 1) * (1 + CHANNELS.len())];
            t = written(t + KEY_MIN_S + KEY_SPAN_S * row[0].clamp(0.0, 1.0));
            (
                t,
                std::array::from_fn(|c| written(row[1 + c].clamp(-1.0, 1.0))),
            )
        })
        .collect();
    let reach_s = written(KEY_MIN_S + KEY_SPAN_S * x[PARAMS - 1].clamp(0.0, 1.0));
    Plan {
        keys,
        reach_s,
        reach: Plan::tuned().reach,
        landing: Plan::tuned().landing,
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
                                score(&plan, &drop(&plan, Run::flight(FLIGHT_S)))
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

/// The landing's search: the reach posture's limb, head and back channels (`LANDING_CHANNELS`, offsets from
/// standing) and the yielding landing's stiffness, damping and recovery, each candidate dropped from
/// `LANDING_DROPS` with the flight plan as it is. Infeasible unless every drop lands righted and ends
/// standing; then by how far each limb pair's peak 10 ms force is from Wang 2019's, in log ratio.
const LANDING_CHANNELS: [Channel; 8] = [
    Channel::HeadPitch,
    Channel::BendPitch,
    Channel::Scapula,
    Channel::Shoulder,
    Channel::Elbow,
    Channel::Hip,
    Channel::Knee,
    Channel::Ankle,
];
const LANDING_DROPS: [(f64, &str); 4] =
    [(0.3, "30cm"), (0.5, "50cm"), (0.7, "70cm"), (0.9, "90cm")];
/// How long a landing runs past touchdown, s.
const LANDED_S: f64 = 0.8;

fn decode_landing(base: &Plan, x: &[f64]) -> Plan {
    let mut plan = base.clone();
    plan.reach = [0.0; CHANNELS.len()];
    for (k, ch) in LANDING_CHANNELS.iter().enumerate() {
        let c = CHANNELS.iter().position(|x| x == ch).expect("a channel");
        plan.reach[c] = x[k].clamp(-1.0, 1.0);
    }
    let n = LANDING_CHANNELS.len();
    plan.landing = Landing::Yield {
        stiffness: x[n].clamp(0.03, 1.0),
        damping_s: x[n + 1].clamp(0.0, 0.1),
        recover_s: x[n + 2].clamp(0.02, 0.3),
    };
    plan
}

fn encode_landing(plan: &Plan) -> Vec<f64> {
    let mut x: Vec<f64> = LANDING_CHANNELS
        .iter()
        .map(|ch| plan.reach[CHANNELS.iter().position(|x| x == ch).expect("a channel")])
        .collect();
    match plan.landing {
        Landing::Yield {
            stiffness,
            damping_s,
            recover_s,
        } => x.extend([stiffness, damping_s, recover_s]),
        Landing::Held => x.extend([1.0, DAMPING_S, 0.1]),
    }
    x
}

fn score_landing(plan: &Plan, weight: f64, stand: f64) -> Score {
    let wang = &crate::reference::CatReference::get().landing["peak_vgrf_pct_bw_per_limb"];
    let (mut violation, mut effort) = (0.0, 0.0);
    for (h, key) in LANDING_DROPS {
        // A state that blows up inside a step can panic the contact search before `drop` sees it.
        let t = std::panic::catch_unwind(|| {
            drop(
                plan,
                Run::from_height(h, (2.0 * h / 9.81).sqrt() + LANDED_S),
            )
        });
        let Ok(t) = t else {
            return Score {
                violation: f64::INFINITY,
                effort: f64::INFINITY,
            };
        };
        if t.blew_up {
            return Score {
                violation: f64::INFINITY,
                effort: f64::INFINITY,
            };
        }
        let last = t.samples.last().expect("a sample");
        if !t.righted_at_contact() {
            violation += 1.0;
        }
        violation += (last.front_tilt - RIGHTED_TILT_RAD).max(0.0)
            + (last.rear_tilt - RIGHTED_TILT_RAD).max(0.0)
            + 10.0 * (STOOD_SHARE * stand - last.com.y).max(0.0);
        let (_, (fore, hind)) = t.paw_peaks(weight);
        let r = &wang[key];
        // A limb pair that never bears weight counts as 1 %BW.
        effort += (fore.max(1.0) / r["fore"].as_f64().expect("fore"))
            .ln()
            .abs()
            + (hind.max(1.0) / r["hind"].as_f64().expect("hind"))
                .ln()
                .abs();
    }
    Score { violation, effort }
}

#[test]
#[ignore = "a search"]
fn land() {
    let gens: usize = std::env::var("RIGHTING_GENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    let base = Plan::tuned();
    let weight = Tree::anatomy31().links.iter().map(|l| l.mass).sum::<f64>() * 9.81;
    let stand = standing_height();
    let mut cma = Cma::new(encode_landing(&base), 0.2, 16, 3);
    let threads = 6;
    for g in 0..gens {
        let pop = cma.ask().to_vec();
        let base = &base;
        let scores: Vec<Score> = std::thread::scope(|s| {
            let chunks: Vec<_> = pop
                .chunks(pop.len().div_ceil(threads))
                .map(|chunk| {
                    s.spawn(move || {
                        chunk
                            .iter()
                            .map(|x| score_landing(&decode_landing(base, x), weight, stand))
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
        if let Some((_, best)) = &cma.best {
            println!(
                "gen {g}: violation {:.3} effort {:.4}",
                best.violation, best.effort
            );
        }
    }
    let (x, best) = cma.best.clone().expect("a best");
    let plan = decode_landing(&base, &x);
    println!("best {best:?}");
    let code = plan.code();
    println!("{code}");
    if std::env::var("RIGHTING_WRITE").is_ok() {
        std::fs::write("src/physcat/righting/plan.rs", code).expect("plan.rs");
    }
}
