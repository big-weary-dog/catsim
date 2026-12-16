//! `physcat-spinal` step 1 (coupling amendment §2.8): the experiment that sets w_L, w_H and the α cap on the
//! trunk + spring-leg model (`slip`), on the heave-only trunk the coordinator chose after the specified
//! trunk (heave, pitch and roll free) could not stand. Every test here is a measurement (ignored);
//! `step1_report` writes the report to `.scratch/step1/report.md`.

use std::fmt::Write as _;

use super::slip::{Event, GEOMETRY, Outcome, Params, run};
use super::{Afferents, NOISE_PA, Network, isolated_cycle};

/// §2.3: κ = 0.154 s / T_F(α 0.02).
pub const KAPPA: f64 = 1.40;
pub const SIGMA_N: f64 = 0.02;
pub const SEEDS: [u64; 4] = [1, 2, 3, 4];
pub const W_L: [f64; 7] = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0];
pub const W_H: [f64; 7] = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0];
pub const B2_V: [f64; 5] = [0.3, 0.45, 0.6, 0.8, 1.0];
pub const B1A_ALPHA: [f64; 3] = [0.02, 0.05, 0.1];
pub const C_V: [f64; 6] = [0.3, 0.6, 1.0, 1.5, 2.0, 2.5];
pub const B5_V: [f64; 3] = [1.0, 1.5, 2.5];
/// The cat's stride frequency at 0.6 m/s (§2.8 B1), Hz, and Maas's lift-off distance, m.
pub const CAT_WALK_HZ: f64 = 1.37;
pub const MAAS_M: f64 = 0.151;
/// Discarded start, s.
pub const WARM_S: f64 = 8.0;

/// A run's steady-state numbers over t ≥ `WARM_S`.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    /// Mean stance and swing (lift-off to touchdown), s; NaN if none.
    pub stance: f64,
    pub swing: f64,
    pub freq: f64,
    pub duty: f64,
    /// Flexion onsets from stance, and those with n̂ ≥ 0.10 BW.
    pub onsets: usize,
    pub loaded_onsets: usize,
    pub reflexions: usize,
    /// Mean hind paw distance behind the hip at lift-off, m.
    pub hind_behind: f64,
    /// Per leg (an4 order LH, RH, LF, RF) touchdown and lift-off times.
    pub touchdowns: [Vec<f64>; 4],
    pub liftoffs: [Vec<f64>; 4],
    pub collapsed: bool,
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// `LEGS` (LF, RF, LH, RH) to an4's order (LH, RH, LF, RF).
const AN4: [usize; 4] = [2, 3, 0, 1];

pub fn summarise(o: &Outcome) -> Summary {
    let mut s = Summary {
        collapsed: o.collapsed_at.is_some(),
        ..Default::default()
    };
    let (mut stance, mut swing, mut periods, mut behind) = (vec![], vec![], vec![], vec![]);
    for e in &o.events {
        match *e {
            Event::Onset {
                t,
                load,
                from_stance,
                ..
            } if t >= WARM_S && from_stance => {
                s.onsets += 1;
                s.loaded_onsets += (load >= 0.10) as usize;
            }
            Event::Reflexion { t, .. } if t >= WARM_S => s.reflexions += 1,
            Event::Touchdown { leg, t } => s.touchdowns[AN4[leg]].push(t),
            Event::LiftOff { leg, t, behind: b } => {
                s.liftoffs[AN4[leg]].push(t);
                if t >= WARM_S && leg >= 2 {
                    behind.push(b);
                }
            }
            _ => {}
        }
    }
    for l in 0..4 {
        let (td, lo) = (&s.touchdowns[l], &s.liftoffs[l]);
        for (i, &a) in td.iter().enumerate() {
            if a < WARM_S {
                continue;
            }
            if let Some(&b) = lo.iter().find(|&&b| b > a)
                && td.get(i + 1).is_none_or(|&n| n > b)
            {
                stance.push(b - a);
            }
            if let Some(&n) = td.get(i + 1) {
                periods.push(n - a);
            }
        }
        for &b in lo.iter().filter(|&&b| b >= WARM_S) {
            if let Some(&n) = td.iter().find(|&&n| n > b) {
                swing.push(n - b);
            }
        }
    }
    s.stance = mean(&stance);
    s.swing = mean(&swing);
    let p = mean(&periods);
    s.freq = 1.0 / p;
    s.duty = s.stance / p;
    s.hind_behind = mean(&behind);
    s
}

/// `an4.py`'s gait label and measures (legs LH, RH, LF, RF; phases of touchdown from LH's).
#[derive(Clone, Debug)]
pub struct Gait {
    pub label: &'static str,
    pub freq: f64,
    pub duty: [f64; 4],
    pub phase: [f64; 4],
    pub diag_sync: f64,
}

fn circ(d: f64) -> f64 {
    let d = d.rem_euclid(1.0);
    d.min(1.0 - d)
}

pub fn an4(s: &Summary) -> Option<Gait> {
    let td: Vec<Vec<f64>> = s
        .touchdowns
        .iter()
        .map(|v| v.iter().copied().filter(|t| *t >= WARM_S).collect())
        .collect();
    if td.iter().any(|v| v.len() < 5) {
        return None;
    }
    let t0 = &td[0];
    let n = t0.len();
    let p = (t0[n - 1] - t0[n - 5]) / 4.0;
    let r = t0[n - 5];
    let phase: [f64; 4] = std::array::from_fn(|l| {
        let t = td[l].iter().find(|t| **t >= r).copied().unwrap_or(f64::NAN);
        ((t - r) / p).rem_euclid(1.0)
    });
    let duty: [f64; 4] = std::array::from_fn(|l| {
        let lo: Vec<f64> = s.liftoffs[l]
            .iter()
            .copied()
            .filter(|t| *t >= WARM_S)
            .collect();
        let st: Vec<f64> = td[l][..td[l].len() - 1]
            .iter()
            .filter_map(|a| lo.iter().find(|b| *b > a).map(|b| b - a))
            .collect();
        mean(&st) / p
    });
    let [_, lrh, hom, dia] = phase;
    let inr = |x: f64, a: f64, b: f64| (a..=b).contains(&x);
    let label = if inr(lrh, 0.25, 0.75)
        && (inr(hom, 0.1, 0.4) || inr(hom, 0.6, 0.9))
        && (inr(dia, 0.1, 0.4) || inr(dia, 0.6, 0.9))
    {
        "walk"
    } else if (lrh - 0.5).abs() <= 0.06 && circ(dia) <= 0.06 && circ(hom - lrh) <= 0.06 {
        "trot"
    } else if inr(lrh, 0.25, 0.75) && inr(hom, 0.25, 0.75) && (dia <= 0.1 || dia >= 0.9) {
        "trot-loose"
    } else if inr(lrh, 0.25, 0.75) && (hom <= 0.1 || hom >= 0.9) {
        "pace"
    } else if (lrh <= 0.025 || lrh >= 0.975) && inr(hom, 0.25, 0.75) {
        "bound"
    } else if (inr(lrh, 0.025, 0.25) || inr(lrh, 0.75, 0.975)) && inr(hom, 0.25, 0.75) {
        "gallop"
    } else {
        "other"
    };
    Some(Gait {
        label,
        freq: 1.0 / p,
        duty,
        phase,
        diag_sync: circ(dia).max(circ(hom - lrh)),
    })
}

/// A heave-only, staggered-start run of 20 s.
pub fn params(w_l: f64, w_h: f64, alpha: f64, belt: f64, seed: u64) -> Params {
    Params {
        kappa: KAPPA,
        w_l,
        w_h,
        alpha,
        belt,
        sigma_n: SIGMA_N,
        seed,
        planted: false,
        duration_s: 20.0,
        lock_roll: true,
        lock_pitch: true,
        stagger: true,
    }
}

/// Runs `jobs` on 4 threads, results in order.
pub fn par<T: Sync, R: Send>(jobs: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = jobs.len();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let r = f(&jobs[i]);
                    *out[i].lock().expect("a slot") = Some(r);
                }
            });
        }
    });
    out.into_iter()
        .map(|m| m.into_inner().expect("a slot").expect("a result"))
        .collect()
}

/// α_w (§2.8 B1): the α whose isolated κ-scaled period is the cat's at 0.6 m/s, at least 0.02.
pub fn alpha_w() -> f64 {
    let target_ms = 1000.0 / CAT_WALK_HZ / KAPPA;
    if isolated_cycle(0.02).period <= target_ms {
        return 0.02;
    }
    let (mut lo, mut hi) = (0.02, 0.3);
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if isolated_cycle(mid).period > target_ms {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Each leg's spring share of the weight standing (level trunk: k / Σk).
pub fn spring_loads() -> [f64; 4] {
    let g = &*GEOMETRY;
    let sum: f64 = g.stiffness.iter().sum();
    g.stiffness.map(|k| k / sum)
}

/// n*(α) for `leg` at `w_l`: the largest steady load at which the leg still starts a flexion in 10 s (after
/// a 1 s settle), the other legs at their spring standing loads, network noise on, no contact noise.
pub fn release_threshold(w_l: f64, alpha: f64, leg: usize) -> f64 {
    let flexes = |n: f64| {
        let mut load = spring_loads();
        load[leg] = n;
        let aff = Afferents::from_signals(w_l, 0.0, load, [0.0; 4]);
        let mut net = Network::with_noise(1, NOISE_PA);
        let mut was = net.flexing(leg);
        let h = 1.0 / KAPPA;
        for k in 0..11_000 {
            net.step(h, alpha, &aff);
            let f = net.flexing(leg);
            if k >= 1000 && f && !was {
                return true;
            }
            was = f;
        }
        false
    };
    let (mut lo, mut hi) = (0.0, 1.0);
    if !flexes(lo) {
        return 0.0;
    }
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if flexes(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn f2(x: f64) -> String {
    if x.is_nan() {
        "–".into()
    } else {
        format!("{x:.2}")
    }
}

fn f3(x: f64) -> String {
    if x.is_nan() {
        "–".into()
    } else {
        format!("{x:.3}")
    }
}

/// B2 numbers for one (w_L, w_H, start) cell over its speeds and seeds.
struct B2Cell {
    collapsed: usize,
    stance: Vec<f64>,
    swing: Vec<f64>,
    freq: Vec<f64>,
    duty: Vec<f64>,
    onsets: usize,
    loaded: usize,
}

impl B2Cell {
    fn ratio(&self) -> f64 {
        self.stance[0] / self.stance[B2_V.len() - 1]
    }
    fn swing_var(&self) -> f64 {
        let lo = self.swing.iter().copied().fold(f64::MAX, f64::min);
        let hi = self.swing.iter().copied().fold(0.0, f64::max);
        hi / lo - 1.0
    }
    fn pass(&self) -> bool {
        self.collapsed == 0 && self.ratio() >= 2.0 && self.swing_var() <= 0.2
    }
    fn b1b(&self) -> f64 {
        self.loaded as f64 / self.onsets.max(1) as f64
    }
}

fn b2_cell(rows: &[(f64, Summary)]) -> B2Cell {
    let mut c = B2Cell {
        collapsed: 0,
        stance: vec![],
        swing: vec![],
        freq: vec![],
        duty: vec![],
        onsets: 0,
        loaded: 0,
    };
    for v in B2_V {
        let runs: Vec<&Summary> = rows.iter().filter(|r| r.0 == v).map(|r| &r.1).collect();
        let bad = runs.iter().filter(|s| s.collapsed).count();
        c.collapsed += bad;
        let ok: Vec<&&Summary> = runs.iter().filter(|s| !s.collapsed).collect();
        let m = |f: fn(&Summary) -> f64| {
            if bad > 0 {
                f64::NAN
            } else {
                mean(&ok.iter().map(|s| f(s)).collect::<Vec<_>>())
            }
        };
        c.stance.push(m(|s| s.stance));
        c.swing.push(m(|s| s.swing));
        c.freq.push(m(|s| s.freq));
        c.duty.push(m(|s| s.duty));
        for s in &ok {
            c.onsets += s.onsets;
            c.loaded += s.loaded_onsets;
        }
    }
    c
}

const VARIANTS: [(&str, bool, bool); 3] = [
    ("(1) heave+pitch+roll free (specified)", false, false),
    ("(2) roll level, pitch free", true, false),
    ("(3) heave only", true, true),
];

#[test]
#[ignore = "a measurement, not a gate"]
fn step1_report() {
    let mut r = String::new();
    let g = &*GEOMETRY;
    let aw = alpha_w();
    let cyc_w = isolated_cycle(aw);
    let loads = spring_loads();
    let _ = writeln!(r, "# physcat-spinal step 1 (§2.8), measured\n");
    let _ = writeln!(
        r,
        "kappa {KAPPA}; sigma_n {SIGMA_N} BW; seeds {SEEDS:?}; 20 s runs, first {WARM_S} s discarded; belt ramp 0 -> V over {} s.",
        super::slip::RAMP_S
    );
    let _ = writeln!(
        r,
        "Geometry from BODY: m {:.3} kg, I_pitch {:.4}, I_roll {:.4} kg m^2, COM height {:.3} m, L0 fore {:.3} / hind {:.3} m, k fore {:.0} / hind {:.0} N/m.",
        g.mass,
        g.i_pitch,
        g.i_roll,
        g.com_height,
        g.rest[0],
        g.rest[2],
        g.stiffness[0],
        g.stiffness[2]
    );
    let _ = writeln!(
        r,
        "alpha_w {aw:.4} (isolated kappa-scaled period at 0.02: {:.3} s, {:.3} Hz; cat 1.37 Hz). Isolated walk phase at alpha_w (onset, from LH): RH {:.3}, LF {:.3}, RF {:.3}; kappa T_F {:.3} s, kappa T_E {:.3} s.",
        cyc_w.period * KAPPA / 1000.0,
        1000.0 / (cyc_w.period * KAPPA),
        cyc_w.lr_hind,
        cyc_w.homolateral,
        cyc_w.diagonal,
        cyc_w.t_f * KAPPA / 1000.0,
        cyc_w.t_e() * KAPPA / 1000.0
    );
    let _ = writeln!(
        r,
        "Heave-only standing loads from the springs: LF/RF {:.3}, LH/RH {:.3} BW; fore share {:.3} (target 0.58).\n",
        loads[0],
        loads[2],
        loads[0] + loads[1]
    );

    // Trunk variants, synchronous start, w_H 0.1, alpha_w.
    let _ = writeln!(
        r,
        "## Trunk variants (synchronous start, w_H 0.1, alpha_w, 4 seeds)\n"
    );
    let _ = writeln!(
        r,
        "| variant | w_L | collapsed / runs per V {B2_V:?} | collapse times, s (min / median / max) |\n|---|---|---|---|"
    );
    let mut vjobs = vec![];
    for (vi, (_, lr, lp)) in VARIANTS.iter().enumerate() {
        for w_l in W_L {
            for v in B2_V {
                for seed in SEEDS {
                    vjobs.push((vi, *lr, *lp, w_l, v, seed));
                }
            }
        }
    }
    let vres = par(&vjobs, |&(_, lr, lp, w_l, v, seed)| {
        let mut p = params(w_l, 0.1, aw, v, seed);
        p.lock_roll = lr;
        p.lock_pitch = lp;
        p.stagger = false;
        run(&p).collapsed_at
    });
    for (vi, (name, _, _)) in VARIANTS.iter().enumerate() {
        let mut total = (0, 0);
        for w_l in W_L {
            let mut per_v = vec![];
            let mut times = vec![];
            for v in B2_V {
                let c: Vec<Option<f64>> = vjobs
                    .iter()
                    .zip(&vres)
                    .filter(|(j, _)| j.0 == vi && j.3 == w_l && j.4 == v)
                    .map(|(_, c)| *c)
                    .collect();
                let n = c.iter().filter(|x| x.is_some()).count();
                per_v.push(format!("{n}/{}", c.len()));
                times.extend(c.iter().flatten());
                total.0 += n;
                total.1 += c.len();
            }
            times.sort_by(f64::total_cmp);
            let t = if times.is_empty() {
                "–".to_string()
            } else {
                format!(
                    "{:.2} / {:.2} / {:.2}",
                    times[0],
                    times[times.len() / 2],
                    times[times.len() - 1]
                )
            };
            let _ = writeln!(r, "| {name} | {w_l} | {} | {t} |", per_v.join(" "));
        }
        let _ = writeln!(r, "| {name} | all | {}/{} collapsed | |", total.0, total.1);
    }

    // B1a: planted, V 0.
    let mut jobs = vec![];
    for w_l in W_L {
        for w_h in W_H {
            for a in B1A_ALPHA {
                for seed in SEEDS {
                    jobs.push((w_l, w_h, a, seed));
                }
            }
        }
    }
    let b1a = par(&jobs, |&(w_l, w_h, a, seed)| {
        let mut p = params(w_l, w_h, a, 0.0, seed);
        p.planted = true;
        p.stagger = false;
        p.duration_s = 11.0;
        let o = run(&p);
        let n = o
            .events
            .iter()
            .filter(|e| matches!(e, Event::Onset { t, .. } if *t > 1.0))
            .count();
        (n, o.collapsed_at.is_some())
    });
    let b1a_onsets = |w_l: f64, w_h: f64, a: f64| -> usize {
        jobs.iter()
            .zip(&b1a)
            .filter(|(j, _)| j.0 == w_l && j.1 == w_h && j.2 == a)
            .map(|(_, (n, c))| n + 1000 * (*c as usize))
            .sum()
    };
    let _ = writeln!(
        r,
        "\n## B1a static hold (paws planted, V 0; onsets in 1–11 s summed over 4 seeds, max / min over w_H)\n"
    );
    let _ = writeln!(
        r,
        "| w_L | alpha 0.02 | alpha 0.05 | alpha 0.1 | w_H passing B1a |\n|---|---|---|---|---|"
    );
    let b1a_pass = |w_l: f64, w_h: f64| B1A_ALPHA.iter().all(|a| b1a_onsets(w_l, w_h, *a) == 0);
    for w_l in W_L {
        let cells: Vec<String> = B1A_ALPHA
            .iter()
            .map(|a| {
                let v: Vec<usize> = W_H.iter().map(|h| b1a_onsets(w_l, *h, *a)).collect();
                format!(
                    "{} / {}",
                    v.iter().max().expect("w_H"),
                    v.iter().min().expect("w_H")
                )
            })
            .collect();
        let pass: Vec<String> = W_H
            .iter()
            .filter(|h| b1a_pass(w_l, **h))
            .map(|h| h.to_string())
            .collect();
        let _ = writeln!(
            r,
            "| {w_l} | {} | {} |",
            cells.join(" | "),
            if pass.is_empty() {
                "none".into()
            } else {
                pass.join(", ")
            }
        );
    }

    // B2: staggered over the grid; synchronous for w_L >= 2.
    let mut jobs = vec![];
    for stagger in [true, false] {
        for w_l in W_L {
            if !stagger && w_l < 2.0 {
                continue;
            }
            for w_h in W_H {
                for v in B2_V {
                    for seed in SEEDS {
                        jobs.push((stagger, w_l, w_h, v, seed));
                    }
                }
            }
        }
    }
    let b2 = par(&jobs, |&(stagger, w_l, w_h, v, seed)| {
        let mut p = params(w_l, w_h, aw, v, seed);
        p.stagger = stagger;
        summarise(&run(&p))
    });
    let cell = |stagger: bool, w_l: f64, w_h: f64| -> B2Cell {
        let rows: Vec<(f64, Summary)> = jobs
            .iter()
            .zip(&b2)
            .filter(|(j, _)| j.0 == stagger && j.1 == w_l && j.2 == w_h)
            .map(|(j, s)| (j.3, s.clone()))
            .collect();
        b2_cell(&rows)
    };
    let mut passing: Vec<(f64, f64)> = vec![];
    for stagger in [true, false] {
        let _ = writeln!(
            r,
            "\n## B2 belt following and B1b, {} start (alpha_w, V {B2_V:?}, 4 seeds)\n",
            if stagger { "staggered" } else { "synchronous" }
        );
        let _ = writeln!(
            r,
            "| w_L | w_H | collapsed | T_st per V, s | swing per V, s | f per V, Hz | duty per V | T_st(0.3)/T_st(1.0) | swing var | B2 | B1b loaded onsets | B1a | B1+B2 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|"
        );
        for w_l in W_L {
            if !stagger && w_l < 2.0 {
                continue;
            }
            for w_h in W_H {
                let c = cell(stagger, w_l, w_h);
                let b1 = b1a_pass(w_l, w_h) && c.b1b() <= 0.05 && c.onsets > 0;
                let both = b1 && c.pass();
                if both && stagger {
                    passing.push((w_l, w_h));
                }
                let j = |v: &[f64], f: fn(f64) -> String| {
                    v.iter().map(|x| f(*x)).collect::<Vec<_>>().join(" ")
                };
                let _ = writeln!(
                    r,
                    "| {w_l} | {w_h} | {}/20 | {} | {} | {} | {} | {} | {} | {} | {}/{} ({:.1}%) | {} | {} |",
                    c.collapsed,
                    j(&c.stance, f3),
                    j(&c.swing, f3),
                    j(&c.freq, f2),
                    j(&c.duty, f2),
                    f2(c.ratio()),
                    f2(c.swing_var()),
                    if c.pass() { "pass" } else { "fail" },
                    c.loaded,
                    c.onsets,
                    100.0 * c.b1b(),
                    if b1a_pass(w_l, w_h) { "pass" } else { "fail" },
                    if both { "**pass**" } else { "fail" },
                );
            }
        }
    }
    let _ = writeln!(
        r,
        "\nCat reference: 1.85 v^0.59 Hz = {} at V {B2_V:?}; stance ratio ~2.9 (pass level 2).",
        B2_V.iter()
            .map(|v| format!("{:.2}", 1.85 * v.powf(0.59)))
            .collect::<Vec<_>>()
            .join(" ")
    );

    // B3/B4.
    let _ = writeln!(r, "\n## B3/B4 decision\n");
    let b3_behind = |w_l: f64, w_h: f64| -> f64 {
        let v: Vec<f64> = jobs
            .iter()
            .zip(&b2)
            .filter(|(j, s)| j.0 && j.1 == w_l && j.2 == w_h && j.3 == 0.3 && !s.collapsed)
            .map(|(_, s)| s.hind_behind)
            .collect();
        mean(&v)
    };
    let _ = writeln!(
        r,
        "Cells passing B1 and B2 (staggered start): {passing:?}\n\nB3: hind paw behind the hip at lift-off, V 0.3, alpha_w, staggered (m; criterion <= {:.3}):\n",
        1.1 * MAAS_M
    );
    let _ = writeln!(
        r,
        "| w_L | {} |\n|---|{}",
        W_H.map(|h| format!("w_H {h}")).join(" | "),
        "---|".repeat(W_H.len())
    );
    for w_l in W_L {
        let _ = writeln!(
            r,
            "| {w_l} | {} |",
            W_H.map(|h| f3(b3_behind(w_l, h))).join(" | ")
        );
    }
    let decision = W_L.iter().find_map(|&w_l| {
        W_H.iter()
            .find(|&&w_h| passing.contains(&(w_l, w_h)) && b3_behind(w_l, w_h) <= 1.1 * MAAS_M)
            .map(|&w_h| (w_l, w_h))
    });
    let Some((w_l, w_h)) = decision else {
        let _ = writeln!(
            r,
            "\n**No w_L passes B1 and B2 (with a B3 w_H) on the heave-only trunk: R11, the model's limit. Stopped at B4.**"
        );
        finish(&r);
        return;
    };
    let _ = writeln!(r, "\n**Decision: w_L = {w_l} nS/BW, w_H = {w_h} nS.**");
    predictions(&mut r, aw, w_l, w_h, &loads);
    finish(&r);
}

/// B5 and C at the chosen weights.
fn predictions(r: &mut String, aw: f64, w_l: f64, w_h: f64, loads: &[f64; 4]) {
    let alphas: Vec<f64> = (0..11).map(|i| 0.1 + 0.05 * i as f64).collect();
    let mut jobs5 = vec![];
    for &a in &alphas {
        for v in B5_V {
            for seed in SEEDS {
                jobs5.push((a, v, seed));
            }
        }
    }
    let b5 = par(&jobs5, |&(a, v, seed)| {
        summarise(&run(&params(w_l, w_h, a, v, seed)))
    });
    let _ = writeln!(
        r,
        "\n## B5 E1 cap (V {B5_V:?}, 4 seeds)\n\n| alpha | airborne re-flexions per V | min duty | collapsed | pass |\n|---|---|---|---|---|"
    );
    let mut cap = None;
    let mut ok_so_far = true;
    for &a in &alphas {
        let s: Vec<&Summary> = jobs5
            .iter()
            .zip(&b5)
            .filter(|(j, _)| j.0 == a)
            .map(|(_, s)| s)
            .collect();
        let rf: usize = s.iter().map(|s| s.reflexions).sum();
        let rf_v: Vec<String> = B5_V
            .iter()
            .map(|v| {
                jobs5
                    .iter()
                    .zip(&b5)
                    .filter(|(j, _)| j.0 == a && j.1 == *v)
                    .map(|(_, s)| s.reflexions)
                    .sum::<usize>()
                    .to_string()
            })
            .collect();
        let col = s.iter().filter(|s| s.collapsed).count();
        let dmin = s
            .iter()
            .map(|s| if s.duty.is_nan() { 0.0 } else { s.duty })
            .fold(f64::MAX, f64::min);
        let pass = rf == 0 && col == 0 && dmin >= 0.15;
        ok_so_far &= pass;
        if ok_so_far {
            cap = Some(a);
        }
        let _ = writeln!(
            r,
            "| {a:.2} | {} | {} | {col}/12 | {} |",
            rf_v.join(" "),
            f2(dmin),
            if pass { "pass" } else { "fail" }
        );
    }
    let cap_v = cap.unwrap_or(aw);
    let _ = writeln!(
        r,
        "\n**alpha cap: {}**",
        cap.map_or("none (fails at 0.1)".to_string(), |c| format!("{c:.2}"))
    );

    let mut c_alphas = vec![aw];
    for i in 1..=12 {
        let a = 0.05 * i as f64;
        if a > aw + 1e-9 && a <= cap_v + 1e-9 {
            c_alphas.push(a);
        }
    }
    let i = W_L.iter().position(|x| *x == w_l).expect("grid");
    let neighbours: Vec<f64> = [
        i.checked_sub(1),
        Some(i),
        (i + 1 < W_L.len()).then_some(i + 1),
    ]
    .into_iter()
    .flatten()
    .map(|k| W_L[k])
    .collect();
    let mut jobsc = vec![];
    for &wl in &neighbours {
        for &a in &c_alphas {
            for v in C_V {
                for seed in SEEDS {
                    jobsc.push((wl, a, v, seed));
                }
            }
        }
    }
    let cres = par(&jobsc, |&(wl, a, v, seed)| {
        let s = summarise(&run(&params(wl, w_h, a, v, seed)));
        (an4(&s), s.collapsed, s.reflexions)
    });
    for &wl in &neighbours {
        let _ = writeln!(
            r,
            "\n## C predictions, w_L {wl}{}, w_H {w_h} (per seed: label, f Hz, hind duty, LF, RH, diag sync)\n",
            if wl == w_l {
                " (chosen)"
            } else {
                " (neighbour)"
            }
        );
        let _ = writeln!(
            r,
            "| alpha | V | isolated LF / RH (onset) | seeds |\n|---|---|---|---|"
        );
        for &a in &c_alphas {
            let iso = isolated_cycle(a);
            for v in C_V {
                let cells: Vec<String> = jobsc
                    .iter()
                    .zip(&cres)
                    .filter(|(j, _)| j.0 == wl && j.1 == a && j.2 == v)
                    .map(|(_, (g, col, rf))| match g {
                        _ if *col => "collapsed".to_string(),
                        None => "stuck".to_string(),
                        Some(g) => format!(
                            "{} {:.2} {:.2} {:.2} {:.2} {:.2}{}",
                            g.label,
                            g.freq,
                            0.5 * (g.duty[0] + g.duty[1]),
                            g.phase[2],
                            g.phase[1],
                            g.diag_sync,
                            if *rf > 0 {
                                format!(" rf{rf}")
                            } else {
                                String::new()
                            }
                        ),
                    })
                    .collect();
                let _ = writeln!(
                    r,
                    "| {a:.2} | {v} | {:.2} / {:.2} | {} |",
                    iso.homolateral,
                    iso.lr_hind,
                    cells.join("; ")
                );
            }
        }
    }
    let chosen = |a: f64, v: f64| -> Vec<&(Option<Gait>, bool, usize)> {
        jobsc
            .iter()
            .zip(&cres)
            .filter(|(j, _)| j.0 == w_l && j.1 == a && j.2 == v)
            .map(|(_, c)| c)
            .collect()
    };
    let _ = writeln!(r, "\n## C summaries at the chosen weights\n");
    for &a in &c_alphas {
        let walk: Vec<String> = chosen(a, 0.6)
            .iter()
            .filter_map(|c| c.0.as_ref())
            .map(|g| {
                format!(
                    "{} LF {:.2} RH {:.2} f {:.2} hind duty {:.2} stride {:.2} m",
                    g.label,
                    g.phase[2],
                    g.phase[1],
                    g.freq,
                    0.5 * (g.duty[0] + g.duty[1]),
                    0.6 / g.freq
                )
            })
            .collect();
        let _ = writeln!(
            r,
            "- C1 walk, alpha {a:.2}, V 0.6 (bands LF 0.15–0.27, RH 0.45–0.55; 0.9–1.2 Hz-ish cat; stride 0.40–0.49 m): {}",
            walk.join("; ")
        );
    }
    for &a in &c_alphas {
        for v in [1.5, 2.0] {
            let t: Vec<String> = chosen(a, v)
                .iter()
                .filter_map(|c| c.0.as_ref())
                .map(|g| {
                    format!(
                        "{} sync {:.2} hindLR {:.2} f {:.2} duty {:.2}",
                        g.label,
                        g.diag_sync,
                        g.phase[1],
                        g.freq,
                        mean(&g.duty)
                    )
                })
                .collect();
            let _ = writeln!(
                r,
                "- C2 trot row, alpha {a:.2}, V {v} (sync <= 0.06, hind L/R 0.5 ± 0.06, 2.2–2.9 Hz, duty 0.38–0.55): {}",
                t.join("; ")
            );
        }
    }
    let gallop = c_alphas.iter().any(|&a| {
        C_V.iter().any(|&v| {
            let c = chosen(a, v);
            c.len() == 4
                && c.iter().all(|(g, col, rf)| {
                    !col && *rf == 0
                        && g.as_ref().is_some_and(|g| {
                            matches!(g.label, "gallop" | "bound")
                                && g.freq >= 2.5
                                && mean(&g.duty) < 0.5
                                && mean(&g.duty) >= 0.15
                        })
                })
        })
    });
    let _ = writeln!(
        r,
        "- C4 gallop re-admission: {}",
        if gallop {
            "a counting run labels gallop/half-bound at >= 2.5 Hz, duty < 0.5, on all 4 seeds: G3 asymmetric and G4 gallop rows gated"
        } else {
            "no counting run meets it: G3 asymmetric and G4 gallop rows reported only"
        }
    );
    let n_star: Vec<f64> = (0..4).map(|l| release_threshold(w_l, 0.02, l)).collect();
    let _ = writeln!(
        r,
        "- C5 standing margin at w_L {w_l}, alpha 0.02: n* (LF, RF, LH, RH) {} BW; n*/n_standing {}",
        n_star.iter().map(|x| f3(*x)).collect::<Vec<_>>().join(", "),
        (0..4)
            .map(|l| f2(n_star[l] / loads[l]))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

fn finish(r: &str) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".scratch/step1");
    std::fs::create_dir_all(&dir).expect("a scratch folder");
    std::fs::write(dir.join("report.md"), r).expect("the report");
    println!("{r}");
}
