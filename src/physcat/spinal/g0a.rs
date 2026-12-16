//! G0a (coupling amendment §7, as amended in `scripts/danner-ref.sh`): the port, isolated, κ = 1, through
//! ModelDB's stepwise protocol (α up in 50 steps of 10 s from 0.02 to 1.05, then back down), against the
//! committed ModelDB fixture. RK4 at 1 ms, the step the controller uses.

use super::{Afferents, Network};

const FIXTURE: &str = include_str!("../../../tests/fixtures/danner2017_bif.csv");
const N_STEPS: usize = 50;
const DUR_MS: f64 = 10_000.0;
const A0: f64 = 0.02;
const A1: f64 = 1.05;
const CYCLES: usize = 5;
/// The amended G0a tolerances: phases (circular) and timings (relative).
const PHASE_TOL: f64 = 0.02;
const TIME_TOL: f64 = 0.02;
const PHASES: [&str; 4] = [
    "phase_lr_hind",
    "phase_lr_fore",
    "phase_homolateral",
    "phase_diagonal",
];
const TIMES: [&str; 5] = ["period_ms", "t_f_ms", "t_e_ms", "t_f_rh_ms", "t_e_rh_ms"];

/// The protocol's α at model time `t`, ms (the up run, then the mirror-image down run).
fn stepwise_alpha(t: f64) -> f64 {
    let m = (N_STEPS as f64 + 0.5) * DUR_MS;
    let tb = if t > m { 2.0 * m - t } else { t };
    A0 + (tb / DUR_MS).floor() * (A1 - A0) / N_STEPS as f64
}

/// Flexor onsets and offsets per fixture leg (0 LH, 1 RH, 2 LF, 3 RF), model ms, interpolated.
pub struct Edges {
    pub on: [Vec<f64>; 4],
    pub off: [Vec<f64>; 4],
}

/// `LEGS` index of each fixture leg (LH, RH, LF, RF).
const FIX_LEG: [usize; 4] = [2, 3, 0, 1];

pub fn run_protocol(noise_pa: f64, seed: u64, h: f64) -> Edges {
    let mut net = Network::with_noise(seed, noise_pa);
    let end = (N_STEPS * 2) as f64 * DUR_MS;
    let mut e = Edges {
        on: Default::default(),
        off: Default::default(),
    };
    let mut prev: [f64; 4] = std::array::from_fn(|l| net.flexor(FIX_LEG[l]));
    let aff = Afferents::default();
    while net.t < end - 1e-9 {
        let t0 = net.t;
        net.step(h, stepwise_alpha(t0 + 1e-9), &aff);
        for l in 0..4 {
            let f = net.flexor(FIX_LEG[l]);
            let (was, is) = (prev[l] >= super::ACTIVE, f >= super::ACTIVE);
            if was != is {
                let tc = t0 + (super::ACTIVE - prev[l]) / (f - prev[l]) * h;
                if is { &mut e.on[l] } else { &mut e.off[l] }.push(tc);
            }
            prev[l] = f;
        }
    }
    e
}

/// One CSV row: α, direction, then the named values (NaN where missing).
#[derive(Clone, Debug)]
pub struct Row {
    pub alpha: String,
    pub dir: String,
    pub v: std::collections::HashMap<String, f64>,
    pub breakup: bool,
}

fn circ(d: f64) -> f64 {
    let d = d.rem_euclid(1.0);
    d.min(1.0 - d)
}

/// bif.py: the last 5 LH cycles of each step's second half; phases as circular means.
pub fn rows(e: &Edges) -> Vec<Row> {
    let cycles = |leg: usize, t0: f64, t1: f64| -> Vec<(f64, f64)> {
        let o: Vec<f64> = e.on[leg]
            .iter()
            .copied()
            .filter(|t| (t0..t1).contains(t))
            .collect();
        let c: Vec<(f64, f64)> = o.windows(2).map(|w| (w[0], w[1])).collect();
        c[c.len().saturating_sub(CYCLES)..].to_vec()
    };
    let phase = |cyc: &[(f64, f64)], other: usize| -> (f64, f64) {
        let (mut re, mut im) = (0.0, 0.0);
        for &(a, b) in cyc {
            // The partner's onset nearest the reference onset: the same circular phase as bif.py's
            // "first onset in [a, b)", but defined when a synchronous pair's lead flips with the noise
            // (bif.py then finds no onset in some cycle).
            let Some(t) = e.on[other]
                .iter()
                .min_by(|x, y| (**x - a).abs().total_cmp(&(**y - a).abs()))
                .filter(|t| (**t - a).abs() < b - a)
            else {
                return (f64::NAN, 0.0);
            };
            let th = std::f64::consts::TAU * (t - a) / (b - a);
            re += th.cos();
            im += th.sin();
        }
        let n = cyc.len() as f64;
        (
            (im.atan2(re) / std::f64::consts::TAU).rem_euclid(1.0),
            (re * re + im * im).sqrt() / n,
        )
    };
    let flex = |cyc: &[(f64, f64)], leg: usize| -> f64 {
        cyc.iter()
            .map(|&(a, _)| e.off[leg].iter().find(|t| **t > a).expect("an offset") - a)
            .sum::<f64>()
            / cyc.len() as f64
    };
    let mut windows: Vec<(&str, usize, f64)> = (0..=N_STEPS)
        .map(|k| ("up", k, k as f64 * DUR_MS))
        .collect();
    windows.extend(
        (1..N_STEPS)
            .rev()
            .map(|k| ("down", k, (2 * N_STEPS + 1 - (k + 1)) as f64 * DUR_MS)),
    );
    let mut out: Vec<Row> = windows
        .into_iter()
        .map(|(dir, k, start)| {
            let alpha = A0 + k as f64 * (A1 - A0) / N_STEPS as f64;
            let (t0, t1) = (start + DUR_MS / 2.0, start + DUR_MS);
            let (hind, fore, rh) = (cycles(0, t0, t1), cycles(2, t0, t1), cycles(1, t0, t1));
            let mut v = std::collections::HashMap::new();
            if hind.len().min(fore.len()).min(rh.len()) >= 2 {
                let ph = [
                    phase(&hind, 1),
                    phase(&fore, 3),
                    phase(&hind, 2),
                    phase(&hind, 3),
                ];
                for (k, p) in PHASES.iter().zip(ph) {
                    v.insert(k.to_string(), p.0);
                }
                let p = hind.iter().map(|(a, b)| b - a).sum::<f64>() / hind.len() as f64;
                let f = flex(&hind, 0);
                let p_rh = rh.iter().map(|(a, b)| b - a).sum::<f64>() / rh.len() as f64;
                let f_rh = flex(&rh, 1);
                for (k, x) in TIMES.iter().zip([p, f, p - f, f_rh, p_rh - f_rh]) {
                    v.insert(k.to_string(), x);
                }
            }
            Row {
                alpha: format!("{alpha:.4}"),
                dir: dir.to_string(),
                v,
                breakup: false,
            }
        })
        .collect();
    let in_sync = |r: &Row| {
        r.v.get("phase_lr_hind")
            .is_some_and(|h| circ(*h) <= PHASE_TOL)
    };
    let down: Vec<usize> = (0..out.len()).filter(|i| out[*i].dir == "down").collect();
    if let Some(w) = down
        .windows(2)
        .find(|w| in_sync(&out[w[0]]) && !in_sync(&out[w[1]]))
    {
        out[w[1]].breakup = true;
    }
    out
}

pub fn fixture() -> Vec<Row> {
    let mut lines = FIXTURE.lines();
    let head: Vec<&str> = lines.next().expect("a header").split(',').collect();
    lines
        .map(|l| {
            let c: Vec<&str> = l.split(',').collect();
            let mut v = std::collections::HashMap::new();
            for (k, s) in head.iter().zip(&c).skip(2) {
                if let Ok(x) = s.parse::<f64>() {
                    v.insert(k.to_string(), x);
                }
            }
            Row {
                alpha: c[0].to_string(),
                dir: c[1].to_string(),
                breakup: c[14] == "1",
                v,
            }
        })
        .collect()
}

fn get(r: &Row, k: &str) -> f64 {
    r.v.get(k).copied().unwrap_or(f64::NAN)
}

/// The same row with left and right swapped (LH ↔ RH, LF ↔ RF).
fn mirror(q: &Row) -> Row {
    let [h, f, ho, di] = PHASES.map(|k| get(q, k));
    let mut m = q.clone();
    for (k, x) in PHASES.iter().zip([
        (1.0 - h).rem_euclid(1.0),
        (1.0 - f).rem_euclid(1.0),
        (di - h).rem_euclid(1.0),
        (ho - h).rem_euclid(1.0),
    ]) {
        m.v.insert(k.to_string(), x);
    }
    for (a, b) in [("t_f_ms", "t_f_rh_ms"), ("t_e_ms", "t_e_rh_ms")] {
        m.v.insert(a.to_string(), get(q, b));
        m.v.insert(b.to_string(), get(q, a));
    }
    m
}

fn misses(r: &Row, q: &Row) -> Vec<String> {
    let mut why = Vec::new();
    for k in PHASES {
        let d = circ(get(r, k) - get(q, k));
        if d.is_nan() || d > PHASE_TOL {
            why.push(format!("{k} {:.4} vs {:.4}", get(r, k), get(q, k)));
        }
    }
    for k in TIMES {
        let d = (get(q, k) / get(r, k) - 1.0).abs();
        if d.is_nan() || d > TIME_TOL {
            why.push(format!("{k} {:.3} vs {:.3}", get(r, k), get(q, k)));
        }
    }
    why
}

/// cmp.py: failures of the port (`off`: noise off, for the up rows; `pert`: seeded noise, for the down
/// rows) against the fixture, and a summary.
pub fn compare(fix: &[Row], off: &[Row], pert: &[Row]) -> (Vec<String>, String) {
    let mut bad = Vec::new();
    let breakup = |rows: &[Row]| rows.iter().position(|r| r.dir == "down" && r.breakup);
    let (i_ref, i_port) = (breakup(fix), breakup(pert));
    let gate = matches!((i_ref, i_port), (Some(a), Some(b)) if a.abs_diff(b) <= 1);
    if !gate {
        bad.push(format!(
            "synchrony breakup: fixture {i_ref:?}, port {i_port:?}"
        ));
    }
    let exempt = match (i_ref, i_port) {
        (Some(a), Some(b)) if gate && a != b => Some(a.min(b)),
        _ => None,
    };
    let (mut up_ok, mut down_ok, mut mirrored) = (0, 0, 0);
    for (i, r) in fix.iter().enumerate() {
        assert_eq!((&r.alpha, &r.dir), (&off[i].alpha, &off[i].dir));
        let why = if r.dir == "up" {
            let why = misses(r, &off[i]);
            up_ok += why.is_empty() as usize;
            why
        } else {
            if Some(i) == exempt {
                continue;
            }
            let mut why = misses(r, &pert[i]);
            if !why.is_empty() && misses(r, &mirror(&pert[i])).is_empty() {
                why.clear();
                mirrored += 1;
            }
            down_ok += why.is_empty() as usize;
            why
        };
        if !why.is_empty() {
            bad.push(format!("alpha {} {}: {}", r.alpha, r.dir, why.join("; ")));
        }
    }
    let summary = format!(
        "up {up_ok}/51; down {down_ok}/{} ({mirrored} as the mirror); breakup fixture {:?}, port {:?}",
        if exempt.is_some() { 48 } else { 49 },
        i_ref.map(|i| &fix[i].alpha),
        i_port.map(|i| &pert[i].alpha),
    );
    (bad, summary)
}

#[test]
fn g0a_matches_the_modeldb_fixture() {
    let fix = fixture();
    let (off, pert) = std::thread::scope(|s| {
        let a = s.spawn(|| rows(&run_protocol(0.0, 1, 1.0)));
        let b = s.spawn(|| rows(&run_protocol(1e-9, 1, 1.0)));
        (a.join().expect("noise off"), b.join().expect("noise"))
    });
    let (bad, summary) = compare(&fix, &off, &pert);
    println!("G0a: {summary}");
    assert!(bad.is_empty(), "G0a: {summary}\n{}", bad.join("\n"));
    // §7 spot checks, from the fixture's own up rows as the port reproduced them.
    let up = |a: &str| {
        off.iter()
            .find(|r| r.dir == "up" && r.alpha == a)
            .expect("a row")
    };
    let hz = 1000.0 / get(up("0.0200"), "period_ms");
    assert!((hz / 1.93 - 1.0).abs() <= 0.02, "{hz} Hz at alpha 0.02");
    let t_f: Vec<f64> = off
        .iter()
        .filter(|r| r.dir == "up" && r.alpha.parse::<f64>().unwrap() <= 0.3 + 1e-9)
        .map(|r| get(r, "t_f_ms"))
        .collect();
    let (lo, hi) = t_f
        .iter()
        .fold((f64::MAX, 0.0f64), |(a, b), x| (a.min(*x), b.max(*x)));
    assert!(hi / lo - 1.0 < 0.2, "T_F {lo}..{hi} over alpha 0.02-0.3");
}

#[test]
#[ignore = "a measurement, not a gate"]
fn g0a_step_size() {
    // How the integration step moves the port against the fixture.
    let fix = fixture();
    for h in [0.25, 0.5, 1.0, 1.0 / 1.4] {
        let (bad, summary) = compare(
            &fix,
            &rows(&run_protocol(0.0, 1, h)),
            &rows(&run_protocol(1e-9, 1, h)),
        );
        println!("h {h:.3} ms: {summary}; {} failures", bad.len());
        for b in bad.iter().take(5) {
            println!("  {b}");
        }
    }
}
