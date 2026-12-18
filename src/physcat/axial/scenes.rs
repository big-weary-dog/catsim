//! The axial controller's scenes on the 31-body cat (`Live::on31_scene`): `p-stand`'s quiet standing and
//! platform translations, gated, and their clips.

use bevy::math::{DQuat, DVec3};

use super::{Log, Sample};
use crate::physcat::control::Intent;
use crate::physcat::getup::draw::{self, Frame, View};
use crate::physcat::plant::Layout;
use crate::physcat::{DRIFT_DEG, Live, PHYSICS_HZ, Scene, gains, scene};

/// How far the pelvis may wander over the ground in quiet standing, 1–10 s, m [E]. The stance controller
/// creeps about 0.5 mm/s forward on the 31-body cat, under the old rest hold as under this controller.
const DRIFT_M: f64 = 0.006;
/// The head's pitch and roll in space under a platform translation, at most this share of the trunk's
/// [E: the gate's own threshold; no cited head/trunk ratio was found].
const HEAD_TRUNK_RATIO: f64 = 0.5;
/// Zubair et al. 2016 (Neuroscience 332:101): the walking cat's head pitches about 3° in space; named
/// measurement, not gated.
const ZUBAIR_HEAD_PITCH_DEG: f64 = 3.0;
/// A tail swing counts from this yaw, deg [E].
const TAIL_SWING_DEG: f64 = 2.0;
/// How long after each platform translation its response is measured, s.
const RESPONSE_S: f64 = 2.0;

/// The torque cat L7–S1 specimens bore below their limits, N·m (Ianuzzi, Pickar & Khalsa's facet-strain
/// study, after Ianuzzi et al. 2009, Spine J 9:77: "approximately 1–2 N·m at L7-S1").
const LUMBAR_TORQUE_LIMIT_NM: f64 = 2.0;

/// The trunk's passive stiffness, over half of each lumbar hinge's range, stays inside the torque cat lumbar
/// specimens bear: the table's [E] stiffness is bounded by the cited limit.
#[test]
fn lumbar_passive_torque_within_the_specimens_limit() {
    let table = crate::physcat::anatomy31::Table::get();
    for s in table.segments.iter().filter(|s| s.region == "lumbar") {
        for d in &s.dofs {
            let k = d.stiffness_nm_per_rad.expect("lumbar stiffness");
            let torque = k * ((d.hi_deg - d.lo_deg) / 2.0).to_radians();
            assert!(
                torque <= LUMBAR_TORQUE_LIMIT_NM,
                "{} {}: {torque:.2} N·m over half its range",
                s.id,
                d.name
            );
        }
    }
}

/// A run of `scene` on the 31-body cat, its axial log, and whether it fell.
fn run(scene: &Scene, intent: Intent) -> (Vec<Sample>, f64, Option<f32>) {
    let log = Log::default();
    let (mut live, _next, _getup) =
        Live::on31_scene(gains(), &Layout::default(), scene, Some(log.clone()));
    let steps = (f64::from(scene.seconds) * PHYSICS_HZ).round() as usize;
    for _ in 0..steps {
        live.step(intent);
    }
    let (samples, seconds) = log.0.take();
    let per_step = seconds / samples.len().max(1) as f64;
    (samples, per_step, live.fell_at())
}

/// The rotation from `base` to `now`, world, as (pitch about +X, roll about −Z), rad: the scenes face −Z.
fn tilt(base: DQuat, now: DQuat) -> (f64, f64) {
    let v = (now * base.inverse()).to_scaled_axis();
    (v.x, -v.z)
}

fn mean_rot(samples: &[Sample], f: impl Fn(&Sample) -> DQuat) -> DQuat {
    // Short windows of nearly equal rotations: the normalised sum is their mean.
    let sum = samples
        .iter()
        .fold(DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0), |a, s| {
            let q = f(s);
            if a.dot(q) < 0.0 { a - q } else { a + q }
        });
    sum.normalize()
}

/// The tail's answer to a platform translation, deg of summed yaw, + away from the platform's shift.
#[derive(Debug)]
struct Tail {
    /// Its first swing past `TAIL_SWING_DEG`.
    first: f64,
    /// Its largest swing away from the shift, and back.
    away: f64,
    back: f64,
}

/// What `p-stand` shows of the axial hinges.
#[derive(Debug)]
struct Stand {
    fell: Option<f32>,
    /// Over 1–10 s: the pelvis's largest horizontal wander (m) and each trunk pitch hinge's largest drift
    /// from its 1 s angle and from rest (deg).
    drift_m: f64,
    trunk_drift_deg: f64,
    trunk_from_rest_deg: f64,
    /// Per platform translation: peak (pitch, roll) in space of the trunk (thorax) and head, deg.
    pushes: Vec<([f64; 2], [f64; 2])>,
    tails: Vec<Tail>,
    ms_per_step: f64,
}

fn stand() -> Stand {
    let scene = scene("p-stand");
    let (s, per_step, fell) = run(&scene, Intent::default());
    let at = |t: f64| ((t * PHYSICS_HZ) as usize).min(s.len() - 1);
    let quiet = &s[at(1.0)..at(10.0)];
    let base = quiet[0].pelvis_at;
    let drift_m = quiet
        .iter()
        .map(|x| (x.pelvis_at - base).with_y(0.0).length())
        .fold(0.0, f64::max);
    let trunk_drift_deg = quiet
        .iter()
        .flat_map(|x| (0..5).map(move |j| (x.trunk_pitch[j] - quiet[0].trunk_pitch[j]).abs()))
        .fold(0.0, f64::max)
        .to_degrees();
    let trunk_from_rest_deg = quiet
        .iter()
        .flat_map(|x| x.trunk_pitch.iter().map(|v| v.abs()))
        .fold(0.0, f64::max)
        .to_degrees();
    let mut pushes = Vec::new();
    let mut tails = Vec::new();
    for (t, p) in &scene.perturbations {
        let crate::physcat::Perturbation::Platform(shift) = p else {
            continue;
        };
        let t = f64::from(*t);
        let before = &s[at(t - 0.5)..at(t)];
        let (head0, thorax0) = (mean_rot(before, |x| x.head), mean_rot(before, |x| x.thorax));
        let mut trunk = [0.0f64; 2];
        let mut head = [0.0f64; 2];
        for x in &s[at(t)..at(t + RESPONSE_S)] {
            let (tp, tr) = tilt(thorax0, x.thorax);
            let (hp, hr) = tilt(head0, x.head);
            trunk = [trunk[0].max(tp.abs()), trunk[1].max(tr.abs())];
            head = [head[0].max(hp.abs()), head[1].max(hr.abs())];
        }
        pushes.push((trunk.map(f64::to_degrees), head.map(f64::to_degrees)));
        // The tail's first swing past `TAIL_SWING_DEG`, as Walker et al. timed theirs from the shift, and its
        // largest swing each way.
        let yaws: Vec<f64> = s[at(t)..at(t + RESPONSE_S)]
            .iter()
            .map(|x| x.tail_yaw.to_degrees())
            .collect();
        let first = yaws
            .iter()
            .copied()
            .find(|v| v.abs() > TAIL_SWING_DEG)
            .unwrap_or(0.0);
        let away = -f64::from(shift.x).signum();
        let most = |way: f64| yaws.iter().map(|v| v * way).fold(0.0, f64::max);
        tails.push(Tail {
            first: first * away,
            away: most(away),
            back: most(-away),
        });
    }
    Stand {
        fell,
        drift_m,
        trunk_drift_deg,
        trunk_from_rest_deg,
        pushes,
        tails,
        ms_per_step: per_step * 1e3,
    }
}

/// p-stand on the 31-body cat: no fall; no drift in quiet standing; the trunk in its band; under each
/// platform translation the head's pitch and roll in space within `HEAD_TRUNK_RATIO` of the trunk's.
#[test]
fn axial_stand_and_push() {
    let r = stand();
    println!(
        "fell {:?}; drift {:.4} m; trunk drift {:.2}°, from rest {:.2}°; axial {:.4} ms/step",
        r.fell, r.drift_m, r.trunk_drift_deg, r.trunk_from_rest_deg, r.ms_per_step
    );
    for (trunk, head) in &r.pushes {
        println!(
            "translation: trunk pitch {:.2}° roll {:.2}°; head pitch {:.2}° roll {:.2}°",
            trunk[0], trunk[1], head[0], head[1]
        );
    }
    let mut failed = Vec::new();
    if let Some(t) = r.fell {
        failed.push(format!("fell at {t} s"));
    }
    if r.drift_m > DRIFT_M {
        failed.push(format!("pelvis wandered {:.4} m", r.drift_m));
    }
    if r.trunk_drift_deg > f64::from(DRIFT_DEG) || r.trunk_from_rest_deg > f64::from(DRIFT_DEG) {
        failed.push(format!(
            "trunk drift {:.2}°, from rest {:.2}° (band {DRIFT_DEG}°)",
            r.trunk_drift_deg, r.trunk_from_rest_deg
        ));
    }
    for (i, (trunk, head)) in r.pushes.iter().enumerate() {
        for (k, name) in ["pitch", "roll"].iter().enumerate() {
            // Head motion under a trunk motion of under 0.5° is noise, not stabilisation.
            if head[k] > HEAD_TRUNK_RATIO * trunk[k].max(0.5) {
                failed.push(format!(
                    "translation {i}: head {name} {:.2}° vs trunk {:.2}°",
                    head[k], trunk[k]
                ));
            }
        }
    }
    // Walker et al. 1998: the tail moves opposite to the support's shift. Its first, rapid swing and its
    // largest are away from the shift.
    for (i, tail) in r.tails.iter().enumerate() {
        println!(
            "translation {i}: tail first {:.1}°, away {:.1}°, back {:.1}°",
            tail.first, tail.away, tail.back
        );
        if tail.first <= 0.0 || tail.away < tail.back {
            failed.push(format!("translation {i}: tail {tail:?}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Named measurement against Zubair et al. 2016: the head's pitch in space walking at `p-walk`'s speed on
/// the 31-body cat, peak to peak over 4–8 s, halved.
#[test]
#[ignore = "measurement: cargo test -- --ignored axial_walk_head_pitch --nocapture"]
fn axial_walk_head_pitch() {
    let mut walk = scene("p-walk");
    walk.seconds = 8.0;
    let intent = walk.intent(0.0);
    let (s, per_step, fell) = run(&walk, intent);
    let at = |t: f64| ((t * PHYSICS_HZ) as usize).min(s.len() - 1);
    let window = &s[at(4.0)..at(8.0)];
    let base = mean_rot(window, |x| x.head);
    let pitches: Vec<f64> = window.iter().map(|x| tilt(base, x.head).0).collect();
    let amp = (pitches.iter().copied().fold(f64::MIN, f64::max)
        - pitches.iter().copied().fold(f64::MAX, f64::min))
        / 2.0;
    println!(
        "walk on 31 bodies: fell {fell:?}; head pitch ±{:.2}° (Zubair 2016: about {ZUBAIR_HEAD_PITCH_DEG}°); axial {:.3} ms/step",
        amp.to_degrees(),
        per_step * 1e3
    );
}

/// The clips: `p-stand`'s first platform translation (9.5–12 s) from the side and from behind, as GIFs in
/// `AXIAL_CLIPS` (a directory), named by `AXIAL_CLIPS_TAG`.
#[test]
#[ignore = "clips: AXIAL_CLIPS=<dir> cargo test -- --ignored axial_clips"]
fn axial_clips() {
    let dir = std::path::PathBuf::from(std::env::var("AXIAL_CLIPS").expect("AXIAL_CLIPS"));
    let tag = std::env::var("AXIAL_CLIPS_TAG").unwrap_or_else(|_| "axial".into());
    std::fs::create_dir_all(&dir).expect("clip dir");
    let mut sc = scene("p-stand");
    sc.seconds = 12.0;
    let (s, ..) = run(&sc, Intent::default());
    let tree = crate::physcat::aba::model::Tree::anatomy31();
    let every = (PHYSICS_HZ / 30.0) as usize;
    let frames: Vec<Frame> = s
        .iter()
        .enumerate()
        .skip((9.5 * PHYSICS_HZ) as usize)
        .step_by(every)
        .map(|(i, x)| {
            let mass: f64 = tree.links.iter().map(|l| l.mass).sum();
            let com = tree
                .links
                .iter()
                .zip(&x.pose)
                .map(|(l, (p, r))| (*p + *r * (l.com - l.origin)) * l.mass)
                .sum::<DVec3>()
                / mass;
            Frame {
                t: i as f64 / PHYSICS_HZ,
                com,
                pose: x.pose.clone(),
                phase: "platform",
            }
        })
        .collect();
    let ground = Layout::default().boxes;
    for view in [View::Side, View::End] {
        let out = dir.join(format!("{tag}-{}.gif", view.name()));
        draw::write_gif(&tree, &ground, &frames, view, &tag, 3, &out).expect("gif");
        println!("{}", out.display());
    }
}
