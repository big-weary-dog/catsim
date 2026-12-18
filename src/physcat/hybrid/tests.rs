use bevy::prelude::*;

use super::controller::{Settings, contact_point};
use super::measure::report;
use super::{Run, heading, run, scene};
use crate::physcat::body::{BODY, FRONT, REAR};
use crate::physcat::control::centre_of_mass;
use crate::physcat::plant::Engine;

/// Every `every` s of `r`: COM height, speed, trunk pitch and roll, paw loads and the clock's stance.
fn dump(r: &Run, every: f32) {
    let body = &*BODY;
    let fwd = heading(&r.scene);
    let right = fwd.cross(Vec3::Y);
    let mut next = 0.0;
    for row in &r.rows {
        if row.t < next {
            continue;
        }
        next = row.t + every;
        let s = &row.segments;
        let (c, v) = centre_of_mass(body, s);
        let up = (s[REAR].rot * Vec3::Y + s[FRONT].rot * Vec3::Y) * 0.5;
        let f = s[REAR].rot * Vec3::NEG_Z;
        let st: String = row
            .decision
            .stance
            .iter()
            .map(|b| if *b { 'S' } else { '.' })
            .collect();
        println!(
            "t {:5.2} h {:.3} v {:+.2} lat {:+.3} pitch {:+5.1} roll {:+5.1} load [{:.2} {:.2} {:.2} {:.2}] {st} paw mm [{:3.0} {:3.0} {:3.0} {:3.0}]",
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
        );
    }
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
    let mut set = Settings::default();
    if let Ok(list) = std::env::var("PHYSCAT_SET") {
        for kv in list.split(',') {
            let (k, v) = kv.split_once('=').expect("key=value");
            let v: f32 = v.parse().expect("a number");
            match k {
                "stance" => set.stance_stiffness = v,
                "swing" => set.swing_stiffness = v,
                "damping" => set.damping_s = v,
                "height" => set.height_hz = v,
                "pitch" => set.pitch_hz = v,
                "roll" => set.roll_hz = v,
                "lateral" => set.lateral_hz = v,
                "yaw" => set.yaw_hz = v,
                "drive" => set.drive_p = v,
                "placement" => set.placement = v,
                "width_f" => set.step_width_m[0] = v,
                "width_h" => set.step_width_m[1] = v,
                other => panic!("no setting {other}"),
            }
        }
    }
    let r = run(&sc, set, Engine::current());
    println!("height ref {:.3}", r.height_ref);
    if let Ok(every) = std::env::var("PHYSCAT_DUMP") {
        dump(&r, every.parse().expect("PHYSCAT_DUMP"));
    }
    println!("{}", report(&r));
    println!("wall {:.1} s", t0.elapsed().as_secs_f32());
}
