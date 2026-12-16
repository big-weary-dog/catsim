//! G0b (coupling amendment §7, rev 4), the network-level parts that need no mechanics. The κ assert is a
//! gate; clauses (1)–(4) run at a w_L grid as a reported table (`g0b_report`, written to
//! `.scratch/spinal/g0b.md`), since w_L and w_H are set later on the physics body. The clause n*(0.02) ≥
//! 5σ_n is reported, not asserted: σ_n is measured in physcat-wire.

use std::fmt::Write as _;

use super::chacha::Stream;
use super::{CAT_F_S, KAPPA, Spinal, TIMINGS, Weights, isolated_cycle, timing};

const W_L: [f64; 7] = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0];
const SEEDS: [u64; 4] = [1, 2, 3, 4];
/// Standing loads, `LEGS` order (58/42), BW.
const STANDING: [f64; 4] = [0.29, 0.29, 0.21, 0.21];
/// The contact noise added to n̂ in clause (1), BW: 0.02 [E] until physcat-wire measures it.
const SIGMA_N: f64 = 0.02;
const NAMES: [&str; 4] = ["LF", "RF", "LH", "RH"];
/// Settle at standing loads before a clause's input changes, controller steps.
const SETTLE: usize = 1000;

/// G0b's assert: κ·T_F(0.02) = 0.154 s ± 1%. κ comes from that flexion, so this also checks the table
/// and §2.3's κ ≈ 1.40.
#[test]
fn kappa_scales_the_flexion_to_the_cats() {
    let (t_f, _) = timing(0.02);
    assert!((t_f / CAT_F_S - 1.0).abs() <= 0.01, "kappa T_F {t_f}");
    assert!((*KAPPA / 1.40 - 1.0).abs() <= 0.01, "kappa {}", *KAPPA);
    let t = &*TIMINGS;
    assert_eq!(t.len(), 64);
    // Paper check (#54's fixture): T_F falls 110 → 93 model ms over α 0.02–0.3.
    let t_f3 = isolated_cycle(0.3).t_f;
    assert!((91.0..=95.0).contains(&t_f3), "T_F(0.3) {t_f3}");
}

/// Runs `steps` controller steps with per-step loads and hips from `input(k)`; returns each leg's onset
/// times (s) after `from` steps.
fn onsets(
    sp: &mut Spinal,
    alpha: impl Fn(usize) -> f64,
    mut input: impl FnMut(usize) -> ([f64; 4], [f64; 4]),
    steps: usize,
    from: usize,
) -> [Vec<f64>; 4] {
    let mut out: [Vec<f64>; 4] = Default::default();
    let mut was: [bool; 4] = std::array::from_fn(|l| sp.net.flexing(l));
    for k in 0..steps {
        let (load, hip) = input(k);
        sp.step(alpha(k), load, hip);
        for (l, w) in was.iter_mut().enumerate() {
            let f = sp.net.flexing(l);
            if f && !*w && k >= from {
                out[l].push(sp.time());
            }
            *w = f;
        }
    }
    out
}

/// (1) Standing hold: flexions in 10 s after the settle, summed over seeds, with σ_n on n̂.
fn hold(w_l: f64, alpha: f64) -> usize {
    SEEDS
        .iter()
        .map(|&seed| {
            let mut sp = Spinal::new(Weights { w_l, w_h: 0.0 }, seed);
            let mut rng = Stream::new(seed, 1000);
            let o = onsets(
                &mut sp,
                |_| alpha,
                |_| {
                    (
                        STANDING.map(|n| (n + SIGMA_N * rng.gaussian()).max(0.0)),
                        [0.0; 4],
                    )
                },
                SETTLE + 10_000,
                SETTLE,
            );
            o.iter().map(Vec::len).sum::<usize>()
        })
        .sum()
}

/// The first flexing leg after the settle and its time from the switch, s.
fn first(o: &[Vec<f64>; 4]) -> Option<(usize, f64)> {
    (0..4)
        .filter_map(|l| o[l].first().map(|t| (l, *t - SETTLE as f64 * 1e-3)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// (2) Lead release at α 0.02, seed 1: `lead` at n̂ 0, the others at 1/3, after the settle.
fn lead_release(w_l: f64, lead: usize) -> Option<(usize, f64)> {
    let mut sp = Spinal::new(Weights { w_l, w_h: 0.0 }, 1);
    let o = onsets(
        &mut sp,
        |_| 0.02,
        |k| {
            if k < SETTLE {
                (STANDING, [0.0; 4])
            } else {
                (
                    std::array::from_fn(|l| if l == lead { 0.0 } else { 1.0 / 3.0 }),
                    [0.0; 4],
                )
            }
        },
        SETTLE + 5000,
        SETTLE,
    );
    first(&o)
}

/// (3) LH's load ramps from standing to 0 over 1 s after the settle (α 0.02, seed 1); its first onset from
/// the ramp start, s, with the hip signal at 0 or stepped to 1 at the ramp start.
fn hip_step(w_l: f64, w_h: f64, hip_on: bool) -> Option<f64> {
    const LEG: usize = 2;
    let mut sp = Spinal::new(Weights { w_l, w_h }, 1);
    let o = onsets(
        &mut sp,
        |_| 0.02,
        |k| {
            let mut load = STANDING;
            let mut hip = [0.0; 4];
            if k >= SETTLE {
                let u = ((k - SETTLE) as f64 / 1000.0).min(1.0);
                load[LEG] = STANDING[LEG] * (1.0 - u);
                hip[LEG] = if hip_on { 1.0 } else { 0.0 };
            }
            (load, hip)
        },
        SETTLE + 3000,
        SETTLE,
    );
    o[LEG].first().map(|t| t - SETTLE as f64 * 1e-3)
}

/// (4) Two-leg support: `pair` at 0.5 BW, the others at 0, seed 1; onsets per loaded leg in 5 s after a
/// 1 s settle at standing loads.
fn two_leg(w_l: f64, alpha: f64, pair: [usize; 2]) -> [usize; 2] {
    let mut sp = Spinal::new(Weights { w_l, w_h: 0.0 }, 1);
    let o = onsets(
        &mut sp,
        |_| alpha,
        |k| {
            if k < SETTLE {
                (STANDING, [0.0; 4])
            } else {
                (
                    std::array::from_fn(|l| if pair.contains(&l) { 0.5 } else { 0.0 }),
                    [0.0; 4],
                )
            }
        },
        SETTLE + 5000,
        SETTLE,
    );
    pair.map(|l| o[l].len())
}

/// n*(α) for `leg`: the largest steady load at which it still starts a flexion within 10 s after the
/// settle, the others at standing loads, the model's noise on, no contact noise, seed 1. Bisection on
/// [0, 1] BW to 1/4096.
fn release_threshold(w_l: f64, alpha: f64, leg: usize) -> f64 {
    let flexes = |n: f64| {
        let mut load = STANDING;
        load[leg] = n;
        let mut sp = Spinal::new(Weights { w_l, w_h: 0.0 }, 1);
        let o = onsets(
            &mut sp,
            |_| alpha,
            |k| (if k < SETTLE { STANDING } else { load }, [0.0; 4]),
            SETTLE + 10_000,
            SETTLE,
        );
        !o[leg].is_empty()
    };
    if !flexes(0.0) {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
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

/// Runs `f` over `jobs` on 4 threads, results in order.
fn par<T: Sync, R: Send>(jobs: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let chunk = jobs.len().div_ceil(4).max(1);
    std::thread::scope(|s| {
        let parts: Vec<_> = jobs
            .chunks(chunk)
            .map(|c| s.spawn(|| c.iter().map(&f).collect::<Vec<_>>()))
            .collect();
        parts
            .into_iter()
            .flat_map(|h| h.join().expect("a job thread"))
            .collect()
    })
}

fn leg_time(r: Option<(usize, f64)>) -> String {
    r.map_or("none".into(), |(l, t)| format!("{} {t:.3}", NAMES[l]))
}

fn opt_s(t: Option<f64>) -> String {
    t.map_or("none".into(), |t| format!("{t:.3}"))
}

#[test]
#[ignore = "a measurement, not a gate"]
fn g0b_report() {
    let mut r = String::new();
    let _ = writeln!(
        r,
        "# G0b, network level (rev 4 §7), at a w_L grid\n\nkappa {:.4}; kappa T_F(0.02) {:.4} s (assert 0.154 ± 1%: pass); controller step 1 ms, afferents 20 ms late; model noise on (seeded). Standing loads LF/RF 0.29, LH/RH 0.21 BW. Each clause settles 1 s at standing loads first. w_H 0 except in (3).\n",
        *KAPPA,
        timing(0.02).0
    );

    let _ = writeln!(
        r,
        "## (1) Standing hold: flexions in 10 s, 4 seeds summed, sigma_n {SIGMA_N} BW added to each n̂ (pass: 0)\n\n| w_L | alpha 0.02 | alpha 0.05 |\n|---|---|---|"
    );
    let jobs: Vec<(f64, f64)> = W_L
        .iter()
        .flat_map(|&w| [0.02, 0.05].map(|a| (w, a)))
        .collect();
    let res = par(&jobs, |&(w, a)| hold(w, a));
    for (i, w) in W_L.iter().enumerate() {
        let _ = writeln!(r, "| {w} | {} | {} |", res[2 * i], res[2 * i + 1]);
    }

    let _ = writeln!(
        r,
        "\n## (2) Lead release, alpha 0.02: the lead at n̂ 0, the others at 1/3; first flexing leg and its time, s (pass: the lead)\n\n| w_L | lead LF | lead RF | lead LH | lead RH | pass |\n|---|---|---|---|---|---|"
    );
    let jobs: Vec<(f64, usize)> = W_L
        .iter()
        .flat_map(|&w| (0..4).map(move |l| (w, l)))
        .collect();
    let res = par(&jobs, |&(w, l)| lead_release(w, l));
    for (i, w) in W_L.iter().enumerate() {
        let row = &res[4 * i..4 * i + 4];
        let pass = row
            .iter()
            .enumerate()
            .all(|(l, x)| x.is_some_and(|(f, _)| f == l));
        let _ = writeln!(
            r,
            "| {w} | {} | {} |",
            row.iter()
                .map(|x| leg_time(*x))
                .collect::<Vec<_>>()
                .join(" | "),
            if pass { "pass" } else { "fail" }
        );
    }

    let w_hs = [0.05, 0.1, 0.5];
    let _ = writeln!(
        r,
        "\n## (3) Hip step: LH's load ramps 0.21 -> 0 over 1 s, alpha 0.02; LH's first onset from the ramp start, s, without / with the hip signal stepped to 1 (pass: earlier with it)\n\n| w_L | {} |\n|---|{}",
        w_hs.map(|h| format!("w_H {h}")).join(" | "),
        "---|".repeat(w_hs.len())
    );
    let jobs: Vec<(f64, f64)> = W_L.iter().flat_map(|&w| w_hs.map(|h| (w, h))).collect();
    let res = par(&jobs, |&(w, h)| {
        (hip_step(w, h, false), hip_step(w, h, true))
    });
    for (i, w) in W_L.iter().enumerate() {
        let cells: Vec<String> = res[3 * i..3 * i + 3]
            .iter()
            .map(|(a, b)| {
                let pass = match (a, b) {
                    (Some(a), Some(b)) => b < a,
                    (None, Some(_)) => true,
                    _ => false,
                };
                format!(
                    "{} / {} {}",
                    opt_s(*a),
                    opt_s(*b),
                    if pass { "pass" } else { "fail" }
                )
            })
            .collect();
        let _ = writeln!(r, "| {w} | {} |", cells.join(" | "));
    }

    let alphas = [0.02, 0.1, 0.2, 0.3, 0.4];
    let pairs = [
        ("LF+RH", [0, 3]),
        ("RF+LH", [1, 2]),
        ("LF+LH", [0, 2]),
        ("RF+RH", [1, 3]),
    ];
    let _ = writeln!(
        r,
        "\n## (4a) Two-leg support (reported): the pair at 0.5 BW, the others at 0; onsets of each loaded leg in 5 s, seed 1\n\n| w_L | pair | {} |\n|---|---|{}",
        alphas.map(|a| format!("alpha {a}")).join(" | "),
        "---|".repeat(alphas.len())
    );
    let jobs: Vec<(f64, usize, f64)> = W_L
        .iter()
        .flat_map(|&w| (0..4).flat_map(move |p| alphas.map(|a| (w, p, a))))
        .collect();
    let res = par(&jobs, |&(w, p, a)| two_leg(w, a, pairs[p].1));
    for (i, w) in W_L.iter().enumerate() {
        for (p, (name, _)) in pairs.iter().enumerate() {
            let base = (i * 4 + p) * alphas.len();
            let cells: Vec<String> = res[base..base + alphas.len()]
                .iter()
                .map(|[a, b]| format!("{a} / {b}"))
                .collect();
            let _ = writeln!(r, "| {w} | {name} | {} |", cells.join(" | "));
        }
    }

    let n_alphas = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4];
    let _ = writeln!(
        r,
        "\n## (4b) n*(alpha), BW, the others at standing loads, seed 1 (fore = LF, hind = LH; RF/RH mirror them), and the standing margin n*(0.02)/n̂_standing; n*(0.02) >= 5 sigma_n = {:.2} reported, not asserted\n\n| w_L | leg | {} | margin | n* >= 5 sigma_n |\n|---|---|{}---|---|",
        5.0 * SIGMA_N,
        n_alphas.map(|a| format!("alpha {a}")).join(" | "),
        "---|".repeat(n_alphas.len())
    );
    let jobs: Vec<(f64, usize, f64)> = W_L
        .iter()
        .flat_map(|&w| {
            [0, 2]
                .into_iter()
                .flat_map(move |l| n_alphas.map(|a| (w, l, a)))
        })
        .collect();
    let res = par(&jobs, |&(w, l, a)| release_threshold(w, a, l));
    for (i, w) in W_L.iter().enumerate() {
        for (j, l) in [0, 2].into_iter().enumerate() {
            let base = (i * 2 + j) * n_alphas.len();
            let row = &res[base..base + n_alphas.len()];
            let _ = writeln!(
                r,
                "| {w} | {} | {} | {:.2} | {} |",
                NAMES[l],
                row.iter()
                    .map(|x| format!("{x:.3}"))
                    .collect::<Vec<_>>()
                    .join(" | "),
                row[0] / STANDING[l],
                if row[0] >= 5.0 * SIGMA_N { "yes" } else { "no" }
            );
        }
    }

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".scratch/spinal");
    std::fs::create_dir_all(&dir).expect("a scratch folder");
    std::fs::write(dir.join("g0b.md"), &r).expect("the report");
    println!("{r}");
}
