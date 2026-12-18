use bevy::prelude::*;

use super::controller::{CONTACT_BW, Settings, contact_point};
use super::measure::report;
use super::{Run, STAND_S, heading, run, scene};
use crate::physcat::body::{BODY, FRONT, REAR};
use crate::physcat::control::centre_of_mass;
use crate::physcat::plant::Engine;

/// Every `every` s of `r`: COM height, speed, trunk pitch and roll, paw loads and the clock's stance.
fn dump(r: &Run, every: f32) -> String {
    let mut out = String::new();
    let body = &*BODY;
    let fwd = heading(&r.scene);
    let right = fwd.cross(Vec3::Y);
    let mut next = 0.0;
    let mg = body.total_mass * 9.81;
    for row in &r.rows {
        if row.t < next {
            continue;
        }
        next = row.t + every;
        let s = &row.segments;
        let (c, v) = centre_of_mass(body, s);
        let up = (s[REAR].rot * Vec3::Y + s[FRONT].rot * Vec3::Y) * 0.5;
        let f = s[REAR].rot * Vec3::NEG_Z;
        // The fore share: the QP's ask, the ground's, and the static one for the COM between the girdles' paws.
        let fwd = Vec3::new(f.x, 0.0, f.z).normalize_or_zero();
        let mid =
            |a: usize, b: usize| (contact_point(body, s, a) + contact_point(body, s, b)) / 2.0;
        let (fore, hind) = (mid(0, 1), mid(2, 3));
        let fore_static = (c - hind).dot(fwd) / (fore - hind).dot(fwd).max(1e-3);
        let share = |x: [f32; 4]| (x[0] + x[1]) / (x.iter().sum::<f32>()).max(1e-3);
        let qp_y: [f32; 4] = std::array::from_fn(|l| row.decision.qp.forces[l].y);
        let st: String = row
            .decision
            .stance
            .iter()
            .map(|b| if *b { 'S' } else { '.' })
            .collect();
        out += &format!(
            "t {:5.2} h {:.3} v {:+.2} lat {:+.3} pitch {:+5.1} roll {:+5.1} load [{:.2} {:.2} {:.2} {:.2}] {st} paw mm [{:3.0} {:3.0} {:3.0} {:3.0}] c [{:.2} {:.2} {:.2} {:.2}] qpN [{:.2} {:.2} {:.2} {:.2}] askM [{:+.3} {:+.3}] pry [{:+.3} {:+.3} {:+.3}] missM [{:+.3} {:+.3}] fore qp {:.2} ground {:.2} static {:.2} askF fwd {:+.3} qpF fwd {:+.3} pawX mm [{:+4.0} {:+4.0} {:+4.0} {:+4.0}] {}\n",
            row.t,
            c.y,
            v.dot(fwd),
            c.dot(right),
            f.y.asin().to_degrees(),
            up.dot(right).atan2(up.y).to_degrees(),
            row.load[0],
            row.load[1],
            row.load[2],
            row.load[3],
            contact_point(body, s, 0).y * 1000.0,
            contact_point(body, s, 1).y * 1000.0,
            contact_point(body, s, 2).y * 1000.0,
            contact_point(body, s, 3).y * 1000.0,
            row.decision.support[0],
            row.decision.support[1],
            row.decision.support[2],
            row.decision.support[3],
            row.decision.qp.forces[0].y / mg,
            row.decision.qp.forces[1].y / mg,
            row.decision.qp.forces[2].y / mg,
            row.decision.qp.forces[3].y / mg,
            row.decision.asked[1].x / mg,
            row.decision.asked[1].z / mg,
            row.decision.moments[0] / mg,
            row.decision.moments[1] / mg,
            row.decision.moments[2] / mg,
            row.decision.qp.miss[1].x / mg,
            row.decision.qp.miss[1].z / mg,
            share(qp_y),
            share(row.load),
            fore_static,
            row.decision.asked[0].dot(fwd) / mg,
            row.decision.qp.forces.iter().sum::<Vec3>().dot(fwd) / mg,
            (contact_point(body, s, 0) - c).dot(fwd) * 1000.0,
            (contact_point(body, s, 1) - c).dot(fwd) * 1000.0,
            (contact_point(body, s, 2) - c).dot(fwd) * 1000.0,
            (contact_point(body, s, 3) - c).dot(fwd) * 1000.0,
            if row.decision.held {
                "HOLD"
            } else if row.decision.qp.capped {
                "CAP"
            } else {
                ""
            },
        );
    }
    out
}

/// Prints a scene's checks: `PHYSCAT_SCENE=h-walk cargo test hybrid_probe -- --ignored --nocapture`;
/// `PHYSCAT_DUMP=<s>` also prints the run every that many seconds, `PHYSCAT_V` overrides the speed.
#[test]
#[ignore = "a measurement"]
fn hybrid_probe() {
    let name = std::env::var("PHYSCAT_SCENE").unwrap_or_else(|_| "h-walk".into());
    let mut sc = scene(&name);
    if let Ok(v) = std::env::var("PHYSCAT_V") {
        let v: f32 = v.parse().expect("PHYSCAT_V");
        sc.speed = vec![(0.0, v)];
    }
    let t0 = std::time::Instant::now();
    // `PHYSCAT_SET=key=val,...;key=val,...`: each `;`-separated variant runs on its own thread.
    let list = std::env::var("PHYSCAT_SET").unwrap_or_default();
    let every: Option<f32> = std::env::var("PHYSCAT_DUMP")
        .ok()
        .map(|e| e.parse().expect("PHYSCAT_DUMP"));
    let variants: Vec<&str> = list.split(';').collect();
    let outs: Vec<String> = std::thread::scope(|scope| {
        let jobs: Vec<_> = variants
            .iter()
            .map(|variant| {
                let sc = sc.clone();
                scope.spawn(move || {
                    let set = settings(variant);
                    let r = run(&sc, set, Engine::current());
                    let mut out = format!("== {variant}\nheight ref {:.3}\n", r.height_ref);
                    if let Some(every) = every {
                        out += &dump(&r, every);
                    }
                    out + &report(&r).to_string()
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().expect("a variant"))
            .collect()
    });
    for out in outs {
        println!("{out}");
    }
    println!("wall {:.1} s", t0.elapsed().as_secs_f32());
}

/// Settings from `key=val,...` over the defaults.
fn settings(list: &str) -> Settings {
    let mut set = Settings::default();
    for kv in list.split(',').filter(|kv| !kv.is_empty()) {
        let (k, v) = kv.split_once('=').expect("key=value");
        let v: f32 = v.parse().expect("a number");
        match k {
            "stance" => set.stance_stiffness = v,
            "ik_hold" => set.ik_hold = v,
            "ik_plan" => set.ik_plan = v,
            "ik_shift" => set.ik_shift = v,
            "fz_min" => set.fz_min_bw = v,
            "rate" => set.rate_s = v,
            "lift_fz" => set.lift_fz_bw = v,
            "hold_max" => set.hold_max_s = v,
            "blend_early" => set.blend_early = v,
            "ramp_always" => set.ramp_always = v,
            "sway" => set.sway = v,
            "roll_zeta" => set.roll_zeta = v,
            "swing" => set.swing_stiffness = v,
            "damping" => set.damping_s = v,
            "height" => set.height_hz = v,
            "pitch" => set.pitch_hz = v,
            "pitch_zeta" => set.pitch_zeta = v,
            "roll" => set.roll_hz = v,
            "lateral" => set.lateral_hz = v,
            "lateral_zeta" => set.lateral_zeta = v,
            "yaw" => set.yaw_hz = v,
            "drive" => set.drive_p = v,
            "placement" => set.placement = v,
            "width_f" => set.step_width_m[0] = v,
            "width_h" => set.step_width_m[1] = v,
            other => panic!("no setting {other}"),
        }
    }
    set
}

/// Asked for no speed, the hybrid stands three seconds: no fall, the trunk at its reference height within
/// 10 %, every paw carrying at least a tenth of the weight.
#[test]
fn it_stands() {
    let mut sc = scene("h-walk");
    sc.seconds = 3.0;
    sc.speed = vec![(0.0, 0.0)];
    let r = run(&sc, Settings::default(), Engine::current());
    assert_eq!(r.fell_at, None);
    let last = r.rows.last().expect("rows");
    let (c, _) = centre_of_mass(&BODY, &last.segments);
    assert!(
        (c.y / r.height_ref - 1.0).abs() < 0.1,
        "COM {:.3} m, reference {:.3}",
        c.y,
        r.height_ref
    );
    assert!(last.load.iter().all(|l| *l > 0.1), "loads {:?}", last.load);
}

/// The walk as it stands (the PR's measurement): at 0.4 m/s it takes at least two strides (left hind
/// touchdowns after the stand) and does not fall before 4 s. It falls near 4.6 s: a held hind lift lets the
/// trunk run on, the held hind trails to ~290 mm behind the COM and the fores take ~0.8 of the weight.
#[test]
fn it_walks_two_strides() {
    let r = run(&scene("h-walk"), Settings::default(), Engine::current());
    let fell = r.fell_at.unwrap_or(f32::INFINITY);
    // A stride: the left hind off the ground for at least a tenth of a second, then down (contact chatters).
    let mut strides = 0;
    let mut off_since = None;
    for row in r.rows.iter().filter(|row| row.t > STAND_S && row.t < fell) {
        match (row.load[2] < CONTACT_BW, off_since) {
            (true, None) => off_since = Some(row.t),
            (false, Some(t0)) => {
                if row.t - t0 >= 0.1 {
                    strides += 1;
                }
                off_since = None;
            }
            _ => {}
        }
    }
    assert!(fell >= 4.0, "fell at {fell:.2} s");
    assert!(strides >= 2, "{strides} strides");
    eprintln!("hybrid walk: fell at {fell:.2} s after {strides} strides");
}

/// The clips: `PHYSCAT_CLIPS=<dir> cargo test hybrid_clips -- --ignored`. Standing 3 s, and the walk from
/// its start to half a second after its fall.
#[test]
#[ignore = "writes clips"]
fn hybrid_clips() {
    let dir =
        std::path::PathBuf::from(std::env::var("PHYSCAT_CLIPS").expect("PHYSCAT_CLIPS=<dir>"));
    std::fs::create_dir_all(&dir).expect("clips dir");
    let mut stand = scene("h-walk");
    stand.seconds = 3.0;
    stand.speed = vec![(0.0, 0.0)];
    let r = run(&stand, Settings::default(), Engine::current());
    super::draw::clip(&r, 0.0, 3.0, "h-stand", &dir).expect("stand clip");
    let r = run(&scene("h-walk"), Settings::default(), Engine::current());
    let end = r.fell_at.map_or(20.0, |f| f + 0.5);
    super::draw::clip(&r, 0.8, end, "h-walk", &dir).expect("walk clip");
}
