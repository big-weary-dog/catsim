//! The righting measurements (an ignored test): writes `$RIGHTING_OUT/righting.md` and the clips there.
//!
//!     RIGHTING_OUT=$PWD/out HEAVY_NOBROWSER=1 heavy cargo test --release physcat::righting::report -- --ignored --nocapture
//!
//! `RIGHTING_STEP=fine` runs at `FINE_STEP_S` (3840 Hz) instead of the engine's 240 Hz × 2.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use super::draw::{self, View};
use super::*;
use crate::reference::CatReference;

fn step() -> f64 {
    match std::env::var("RIGHTING_STEP").as_deref() {
        Ok("fine") => FINE_STEP_S,
        _ => ENGINE_STEP_S,
    }
}

/// Degrees turned towards feet-down from on its back, 0–180.
fn turned(roll: f64) -> f64 {
    let wrapped = roll - (roll / std::f64::consts::TAU).round() * std::f64::consts::TAU;
    180.0 - wrapped.abs().to_degrees()
}

/// A limb's reach: the distance from its top hinge (`top`) to the tip of its last link (`last`, its tip
/// taken as twice its centre of mass from its hinge [E]), left and right averaged, m.
fn reach(s: &Sample, tree: &Tree, top: &str, last: &str) -> f64 {
    let at = |name: &str| {
        tree.links
            .iter()
            .position(|l| l.name == name)
            .expect("a link")
    };
    ["_l", "_r"]
        .iter()
        .map(|side| {
            let (t, l) = (at(&format!("{top}{side}")), at(&format!("{last}{side}")));
            let link = &tree.links[l];
            let (o, r) = s.pose[l];
            let tip = o + r * (2.0 * (link.com - link.origin));
            (tip - s.pose[t].0).length()
        })
        .sum::<f64>()
        / 2.0
}

/// The righting sequence against Marey 1894's: which part moves first, how far the front half has turned
/// when the rear half starts, and the limbs' tuck while each half turns.
fn sequence(md: &mut String, flight: &Trace, tree: &Tree, marey: &serde_json::Value) {
    // Starts turning: 20° from on its back [E].
    let start = |half: &dyn Fn(&Sample) -> f64| {
        flight
            .samples
            .iter()
            .find(|s| turned(half(s)) >= 20.0)
            .map(|s| s.t)
    };
    let (head, front, rear) = (start(&|s| s.head), start(&|s| s.front), start(&|s| s.rear));
    let front_at_rear = rear.and_then(|r| {
        flight
            .samples
            .iter()
            .find(|s| s.t >= r)
            .map(|s| turned(s.front))
    });
    let first = flight.samples.first().expect("a sample");
    let (fore0, hind0) = (
        reach(first, tree, "humerus", "forearm"),
        reach(first, tree, "femur", "tarsus"),
    );
    // Each limb pair's mean reach, as a share of its reach at release, over `from..to`.
    let tuck = |from: Option<f64>, to: Option<f64>| -> (f64, f64) {
        let (Some(a), Some(b)) = (from, to) else {
            return (f64::NAN, f64::NAN);
        };
        let w: Vec<&Sample> = flight
            .samples
            .iter()
            .filter(|s| s.t >= a && s.t <= b)
            .collect();
        let n = w.len().max(1) as f64;
        (
            w.iter()
                .map(|s| reach(s, tree, "humerus", "forearm"))
                .sum::<f64>()
                / n
                / fore0,
            w.iter()
                .map(|s| reach(s, tree, "femur", "tarsus"))
                .sum::<f64>()
                / n
                / hind0,
        )
    };
    let front_done = flight.turned_at(|s| s.front);
    let rear_done = flight.turned_at(|s| s.rear);
    let (ff, fh) = tuck(front, front_done);
    let (rf, rh) = tuck(rear, rear_done);
    let ms = |t: Option<f64>| t.map_or("never".into(), |t| format!("{:.0} ms", t * 1e3));
    let _ = writeln!(
        md,
        "\n## Sequence against Marey 1894\n\nStarts turning: 20° from on its back. Limb reach: shoulder to forearm tip, hip to hind paw, as a share of its reach at release (below 1: tucked).\n\n| measure | ABA | Marey 1894 (conf {}) |\n|---|---|---|\n\
         | head / front half / rear half start turning | {} / {} / {} | \"{}\" |\n\
         | front half turned when the rear half starts | {:.0}° | {}° |\n\
         | fore / hind reach while the front half turns | {:.2} / {:.2} | forelegs tucked, hind legs extended |\n\
         | fore / hind reach while the rear half turns | {:.2} / {:.2} | the reverse |\n",
        marey["conf"].as_str().unwrap_or("?"),
        ms(head),
        ms(front),
        ms(rear),
        marey["initial_state"].as_str().unwrap_or(""),
        front_at_rear.unwrap_or(f64::NAN),
        marey["forepart_turn_before_rear_deg"],
        ff,
        fh,
        rf,
        rh,
    );
}

/// A reference range, `[lo, hi]`, as "lo–hi".
fn span(range: &serde_json::Value) -> String {
    format!("{}–{}", range[0], range[1])
}

fn deg(x: f64) -> f64 {
    x.to_degrees()
}

fn ms(t: Option<f64>) -> String {
    t.map_or("never".into(), |t| format!("{:.0} ms", t * 1e3))
}

/// The largest change of a hinge (by name) from touchdown on, degrees.
fn excursion(trace: &Trace, name: &str) -> f64 {
    let Some(td) = trace.touchdown else {
        return 0.0;
    };
    let i = trace.names.iter().position(|n| n == name).expect("a link");
    let after: Vec<&Sample> = trace.samples.iter().filter(|s| s.t >= td).collect();
    let q0 = after.first().map_or(0.0, |s| s.q[i]);
    after
        .iter()
        .map(|s| (s.q[i] - q0).abs())
        .fold(0.0, f64::max)
        .to_degrees()
}

#[test]
#[ignore = "a measurement"]
fn report() {
    let out = PathBuf::from(std::env::var("RIGHTING_OUT").expect("set RIGHTING_OUT"));
    std::fs::create_dir_all(&out).expect("out dir");
    let reference = CatReference::get();
    let plan = Plan::tuned();
    let step_s = step();
    let keep_momentum = std::env::var("RIGHTING_KEEP_MOMENTUM").as_deref() != Ok("0");
    let caps = super::super::aba::caps::Caps::current();
    let tree = Tree::anatomy31();
    let stand = standing_height();
    let weight = tree.links.iter().map(|l| l.mass).sum::<f64>() * Settings::default().gravity;
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Air righting on the ABA: measurements\n\nStep {:.3} ms ({}), one substep a step, caps `{caps:?}`, momentum keeping {}. Released on its back, at rest, zero angular momentum.\n",
        step_s * 1e3,
        if step_s == ENGINE_STEP_S {
            "the engine's 240 Hz × 2"
        } else {
            "fine, exploratory"
        },
        if keep_momentum { "on" } else { "off" }
    );

    // 1. Flight: rotation against time, the sequence, momentum.
    let flight = drop(
        &plan,
        Run {
            step_s,
            keep_momentum,
            ..Run::flight(0.45)
        },
    );
    let free = drop(
        &plan,
        Run {
            step_s,
            keep_momentum: false,
            ..Run::flight(0.45)
        },
    );
    let _ = writeln!(
        md,
        "## Rotation in flight (no ground)\n\n| t (ms) | head (°) | front half (°) | rear half (°) | front tilt (°) | rear tilt (°) | |L| (N·m·s) |\n|---|---|---|---|---|---|---|"
    );
    for s in flight
        .samples
        .iter()
        .filter(|s| ((s.t * 1e3).round() as i64) % 25 == 0)
    {
        let _ = writeln!(
            md,
            "| {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.1e} |",
            s.t * 1e3,
            turned(s.head),
            turned(s.front),
            turned(s.rear),
            deg(s.front_tilt),
            deg(s.rear_tilt),
            s.momentum
        );
    }
    let complete = &reference.righting["righting_complete_s"];
    let lag_ref = &reference.righting["front_before_rear_ms"];
    let (front, rear, head) = (
        flight.turned_at(|s| s.front),
        flight.turned_at(|s| s.rear),
        flight.turned_at(|s| s.head),
    );
    let lag = front.zip(rear).map(|(f, r)| (r - f) * 1e3);
    let l_max = |t: &Trace| t.samples.iter().map(|s| s.momentum).fold(0.0, f64::max);
    let _ = writeln!(
        md,
        "\nTurned = within {:.0}° of feet-down (its roll about its own long axis); righted = both halves' backs within {:.0}° of up, staying so.\n\n\
         | measure | ABA | reference |\n|---|---|---|\n\
         | righted at | {} | {} s ({} s) |\n\
         | head turned at | {} | first (sequence) |\n\
         | front half turned at | {} | |\n\
         | rear half turned at | {} | |\n\
         | front before rear | {} | {} ms ({} ms) |\n\
         | largest |L| about the centre of mass, momentum kept | {:.1e} N·m·s | 0 |\n\
         | largest |L|, solver's momentum keeping off | {:.1e} N·m·s | 0 |\n\
         | righted at, momentum keeping off | {} | |\n",
        deg(RIGHTED_TILT_RAD),
        deg(RIGHTED_TILT_RAD),
        ms(flight.righted_at()),
        complete["value"],
        span(&complete["range"]),
        ms(head),
        ms(front),
        ms(rear),
        lag.map_or("n/a".into(), |l| format!("{l:.0} ms")),
        lag_ref["value"],
        span(&lag_ref["range"]),
        l_max(&flight),
        l_max(&free),
        ms(free.righted_at()),
    );
    sequence(&mut md, &flight, &tree, &reference.righting["marey1894"]);

    // 2. Rates and torques against the muscles.
    let mut groups: BTreeMap<String, (f64, f64, f64, f64)> = BTreeMap::new();
    for (i, name) in flight.names.iter().enumerate() {
        let Some(g) = group_of(name) else { continue };
        let region = if g == muscle::Group::Lumbar {
            let base = name.split('.').next().unwrap_or(name);
            let axis = name.split('.').nth(1).unwrap_or("roll");
            let part = if base.starts_with("lumbar") {
                "lumbar"
            } else if base.starts_with("thorax") {
                "thorax"
            } else {
                "neck and head"
            };
            format!("spine: {part} {axis}")
        } else {
            format!("{g:?}")
        };
        let s = muscle::strength(g);
        let omega = f64::from(s.plus.omega_max().min(s.minus.omega_max()));
        let e = groups.entry(region).or_insert((0.0, 0.0, 0.0, omega));
        e.0 = e.0.max(flight.torque[i]);
        e.1 = e.1.max(flight.torque_over_cap[i]);
        e.2 = e.2.max(flight.rate[i]);
    }
    let _ = writeln!(
        md,
        "\n## Joint torques and rates in flight, against the muscles\n\nThe spine's and neck's hinges are capped by the lumbar group's strength [E]. Torque over cap is the largest ratio of the torque a drive gave to its cap at that state (1.00: at the cap).\n\n| hinges | peak torque (N·m) | peak torque / cap | peak rate (rad/s) | muscles' unloaded speed (rad/s) |\n|---|---|---|---|---|"
    );
    for (k, (tau, over, rate, omega)) in &groups {
        let _ = writeln!(
            md,
            "| {k} | {tau:.2} | {over:.2} | {rate:.1} | {omega:.1} |"
        );
    }
    let tail = flight
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| n.starts_with("tail"))
        .map(|(i, _)| flight.torque[i])
        .fold(0.0, f64::max);
    let _ = writeln!(
        md,
        "\nThe tail is held near straight, uncapped: its largest torque is {tail:.3} N·m."
    );

    // 3. The lowest drop that lands righted.
    let _ = writeln!(
        md,
        "\n## Lowest drop that lands righted\n\nDrop height: the centre of mass's fall from release to its standing height. Landed righted: both halves' backs within {:.0}° of up at the first ground contact (paws first or not).\n\n| drop (m) | first ground contact (ms) | paws first | front tilt (°) | rear tilt (°) | righted |\n|---|---|---|---|---|---|",
        deg(RIGHTED_TILT_RAD)
    );
    let mut lowest = None;
    let mut all_above = true;
    let heights: Vec<f64> = (0..=25).map(|k| 0.60 - 0.02 * f64::from(k)).collect();
    for &h in &heights {
        let t = drop(
            &plan,
            Run {
                step_s,
                keep_momentum,
                // Past the free fall: the reaching limbs are flexed, so the paws are higher than standing.
                ..Run::from_height(h, (2.0 * h / 9.81).sqrt() + 0.2)
            },
        );
        let at = t
            .touchdown
            .and_then(|td| t.samples.iter().find(|s| s.t >= td));
        // Righted: oriented; whether its paws or another part touched first is the landing's question.
        let ok =
            at.is_some_and(|s| s.front_tilt <= RIGHTED_TILT_RAD && s.rear_tilt <= RIGHTED_TILT_RAD);
        if ok && all_above {
            lowest = Some(h);
        } else {
            all_above = false;
        }
        let _ = writeln!(
            md,
            "| {h:.2} | {} | {} | {:.0} | {:.0} | {} |",
            ms(t.touchdown),
            if t.paws_first { "yes" } else { "no" },
            at.map_or(f64::NAN, |s| deg(s.front_tilt)),
            at.map_or(f64::NAN, |s| deg(s.rear_tilt)),
            if ok { "yes" } else { "no" }
        );
    }
    let min_ref = &reference.righting["min_height_m"];
    let _ = writeln!(
        md,
        "\nLowest drop from which every higher one in the sweep lands righted: {} (reference {} m, range {} m, conf {}: no primary measurement).",
        lowest.map_or("none".into(), |h| format!("{h:.2} m")),
        min_ref["value"],
        span(&min_ref["range"]),
        min_ref["conf"].as_str().unwrap_or("?")
    );

    // 4. Landings.
    let wang = &reference.landing["peak_vgrf_pct_bw_per_limb"];
    let _ = writeln!(
        md,
        "\n## Landing: peak vertical paw force by drop height\n\nPaws on the compliant pad. Released on its back, righting, reaching with its limbs flexed, then landing held (that posture at the flight's gains) or yielding ({}). % of body weight per limb, fore / hind; the 10 ms means are what a force plate sees.\n\n| drop (cm) | landing | peak (%BW) | peak of 10 ms means (%BW) | Wang 2019 | elbow / knee excursion (°) | landed righted, paws first | standing 1 s after contact |\n|---|---|---|---|---|---|---|---|",
        match plan.landing {
            Landing::Yield {
                stiffness,
                damping_s,
                recover_s,
            } => format!(
                "stiffness × {stiffness:.2}, damping {damping_s:.3} s × stiffness, standing up from {:.0} ms after contact",
                recover_s * 1e3
            ),
            Landing::Held => "held".into(),
        }
    );
    for cm in [30, 50, 70, 90, 100] {
        for (label, yielding) in [("held", false), ("yield", true)] {
            let h = f64::from(cm) / 100.0;
            let t = drop(
                &plan,
                Run {
                    step_s,
                    keep_momentum,
                    yielding,
                    ..Run::from_height(h, (2.0 * h / 9.81).sqrt() + 1.0)
                },
            );
            let ((fr, hr), (fm, hm)) = t.paw_peaks(weight);
            let righted = t.righted_at_contact();
            let stood = t.standing_at_end(stand);
            let w = &wang[format!("{cm}cm")];
            let _ = writeln!(
                md,
                "| {cm} | {label} | {fr:.0} / {hr:.0} | {fm:.0} / {hm:.0} | {} | {:.0} / {:.0} | {} | {} |",
                if w.is_null() {
                    "—".to_string()
                } else {
                    format!("{} / {}", w["fore"], w["hind"])
                },
                excursion(&t, "forearm_l"),
                excursion(&t, "tibia_l"),
                if righted { "yes" } else { "no" },
                if stood { "yes" } else { "no" },
            );
            if label == "yield" {
                for (v, name) in [(View::Side, "side"), (View::End, "end")] {
                    draw::gif(
                        &tree,
                        &t,
                        v,
                        &format!("{cm} cm drop, {name}"),
                        5,
                        2,
                        &out.join(format!("righting-{cm}cm-{name}.gif")),
                    )
                    .expect("gif");
                }
            }
        }
    }
    let exc = &reference.landing["joint_excursion_deg"]["1.0m"];
    let _ = writeln!(
        md,
        "\nWu 2019 joint excursion at 1 m: elbow {}°, knee {}°.",
        exc["elbow"], exc["knee"]
    );
    if let Some(h) = lowest {
        let t = drop(
            &plan,
            Run {
                step_s,
                keep_momentum,
                ..Run::from_height(h, (2.0 * h / 9.81).sqrt() + 0.4)
            },
        );
        for (v, name) in [(View::Side, "side"), (View::End, "end")] {
            draw::gif(
                &tree,
                &t,
                v,
                &format!("{h:.2} m drop, {name}"),
                5,
                2,
                &out.join(format!("righting-lowest-{name}.gif")),
            )
            .expect("gif");
        }
    }
    std::fs::write(out.join("righting.md"), &md).expect("write");
    println!("{md}");
}
