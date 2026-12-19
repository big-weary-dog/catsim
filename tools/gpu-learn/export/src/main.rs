//! catsim-gpu-export: what the GPU env (`tools/gpu-learn`) is built from, read from the shipped ABA cat
//! through `catsim::bench` only, so the MJCF stays in sync with the Rust model.
//!
//! - `model <out.json>`: the 18-body tree (links, masses, inertias, hinge axes and ranges, collision shapes
//!   with their friction against the ground), the standing angles and spawn, each hinge's group and stance
//!   hold stiffness, and each hinge's Hill caps (down, up) at full activation on a grid of angle and rate,
//!   the other hinges still (`CapModel::caps`).
//! - `trace <stand|torque|standtorque> <out.json>`: the ABA engine (`Settings::default()`) from the spawn, 2 s at 240 Hz,
//!   each physics step's state: `stand` holds the stance with the learned-walk env's zero action (PD at the
//!   standing angles, k = the hold's, c = 0.03 s × k); `torque` applies an open-loop torque per hinge
//!   (`open_loop_torque`, the same formula as `tools/gpu-learn/sim.py`), still capped by the Hill caps;
//!   `standtorque` is the stand with half that torque added (through the law's equilibrium), so the cat
//!   stays up while its paws load and unload.

use std::f64::consts::TAU;

use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use catsim::bench::{AbaCat, BODY, Command, DROP_M, PHYSICS_HZ, Plant, Settings, ground, strength};
use serde_json::{Value, json};

/// The learned-walk env's stance hold: stiffness per N·m of the group's mean strength, and damping time.
const HOLD_STIFFNESS: f64 = 7.9;
const HOLD_DAMPING_S: f64 = 0.03;
/// The cap tables' rate nodes: asinh(q̇ / scale) in steps (as the engine's own table, `caps.rs`).
const RATE_SCALE: f64 = 2.0;
const RATE_STEP: f64 = 0.125;
const RATE_NODES: i32 = 36;
/// The cap tables' angle step, rad, over each hinge's range and this margin past it.
const ANGLE_STEP: f64 = 1.0_f64.to_radians();
const ANGLE_MARGIN: f64 = 0.05;
/// A trace's length, s.
const TRACE_S: f64 = 2.0;

fn v3(v: DVec3) -> Value {
    json!([v.x, v.y, v.z])
}

fn quat(q: DQuat) -> Value {
    json!([q.x, q.y, q.z, q.w])
}

/// The learned-walk env's spawn: standing angles, the lowest paw 2 cm over the floor.
fn spawn() -> (AbaCat, Vec<f32>) {
    let body = &*BODY;
    let angles = body.standing_angles();
    let lowest = body
        .standing_paws()
        .iter()
        .zip(&body.legs)
        .map(|(c, segs)| c.y - body.segments[*segs.last().unwrap()].paw.unwrap().1)
        .fold(f32::INFINITY, f32::min);
    let pose = body.pose(&angles);
    let root = (pose[0].0 + Vec3::Y * (DROP_M - lowest), pose[0].1);
    (
        AbaCat::cat(Settings::default(), root, &angles, vec![ground()]),
        angles,
    )
}

fn hold_k(seg: usize) -> f64 {
    let h = BODY.segments[seg].hinge.expect("a hinge");
    let s = strength(h.group);
    HOLD_STIFFNESS * 0.5 * f64::from(s.plus.tau_max + s.minus.tau_max)
}

/// The open-loop torque on hinge number `j` (0..17) at time `t`, N·m: a sine at a quarter of the hinge
/// group's mean strength, each hinge at its own frequency and phase.
fn open_loop_torque(seg: usize, j: usize, t: f64) -> f64 {
    let h = BODY.segments[seg].hinge.expect("a hinge");
    let s = strength(h.group);
    let amp = 0.25 * 0.5 * f64::from(s.plus.tau_max + s.minus.tau_max);
    amp * (TAU * (1.5 + 0.1 * j as f64) * t + 0.7 * j as f64).sin()
}

fn model(out: &str) {
    let (mut cat, angles) = spawn();
    let floor = ground();
    let s = cat.aba.states();
    let stand_height = (s[0].0.y + s[1].0.y) * 0.5;
    let settings = cat.aba.settings;
    let mass: f64 = cat.aba.tree.links.iter().map(|l| l.mass).sum();
    let mut links = Vec::new();
    for (i, l) in cat.aba.tree.links.iter().enumerate() {
        let shapes: Vec<Value> = l
            .shapes
            .iter()
            .map(|sh| {
                let friction = f64::from(sh.friction.combine(floor.friction).dynamic_coefficient);
                let shape = sh.collider.shape();
                let mut v = if let Some(c) = shape.as_capsule() {
                    let (a, b) = (c.segment.a, c.segment.b);
                    json!({"kind": "capsule", "radius": c.radius,
                           "a": [a.x as f64 + sh.offset.x, a.y as f64 + sh.offset.y, a.z as f64 + sh.offset.z],
                           "b": [b.x as f64 + sh.offset.x, b.y as f64 + sh.offset.y, b.z as f64 + sh.offset.z]})
                } else if let Some(ball) = shape.as_ball() {
                    json!({"kind": "sphere", "radius": ball.radius, "centre": v3(sh.offset)})
                } else {
                    panic!("{}: a shape neither capsule nor sphere", l.name)
                };
                v["friction"] = json!(friction);
                v["paw"] = json!(sh.paw);
                v
            })
            .collect();
        let inertia = l.inertia.to_cols_array();
        let hinge = BODY.segments[i].hinge;
        let mut link = json!({
            "name": l.name, "parent": l.parent, "origin": v3(l.origin), "mass": l.mass,
            "com": v3(l.com), "inertia": inertia, "axis": v3(l.axis), "lo": l.lo, "hi": l.hi,
            "shapes": shapes, "stand": angles[i],
        });
        if let (Some(h), Some(group)) = (hinge, cat.groups[i]) {
            let n = ((l.hi - l.lo + 2.0 * ANGLE_MARGIN) / ANGLE_STEP).ceil() as usize + 1;
            let theta0 = l.lo - ANGLE_MARGIN;
            let step = (l.hi - l.lo + 2.0 * ANGLE_MARGIN) / (n - 1) as f64;
            let mut down = Vec::with_capacity(n);
            let mut up = Vec::with_capacity(n);
            for a in 0..n {
                let theta = theta0 + step * a as f64;
                let (mut d, mut u) = (Vec::new(), Vec::new());
                for r in -RATE_NODES..=RATE_NODES {
                    let rate = RATE_SCALE * (f64::from(r) * RATE_STEP).sinh();
                    let [cd, cu] = cat.aba.caps.caps(i, group, theta, rate, 1.0);
                    d.push(cd);
                    u.push(cu);
                }
                down.push(d);
                up.push(u);
            }
            link["group"] = json!(format!("{:?}", h.group));
            link["k"] = json!(hold_k(i));
            link["caps"] = json!({"theta0": theta0, "theta_step": step,
                "rate_scale": RATE_SCALE, "rate_step": RATE_STEP, "rate_nodes": RATE_NODES,
                "down": down, "up": up});
        }
        links.push(link);
    }
    let paws: Vec<Value> = BODY
        .legs
        .iter()
        .map(|segs| {
            let i = *segs.last().unwrap();
            let sg = &BODY.segments[i];
            json!({"link": i, "paw": v3((sg.paw.unwrap().0 - sg.origin).as_dvec3()),
                   "com": v3((sg.com - sg.origin).as_dvec3())})
        })
        .collect();
    let doc = json!({
        "physics_hz": PHYSICS_HZ, "substeps": settings.substeps, "gravity": settings.gravity,
        "mass": mass, "stand_height": stand_height,
        "hold_damping_s": HOLD_DAMPING_S,
        "root": {"at": v3(cat.aba.root_at), "rot": quat(cat.aba.root_rot)},
        "floor_friction": floor.friction.dynamic_coefficient,
        "links": links, "paws": paws,
    });
    std::fs::write(out, serde_json::to_string(&doc).unwrap()).expect("write");
    eprintln!("wrote {out}: {} links", cat.aba.tree.links.len());
}

fn trace(scenario: &str, out: &str) {
    let (mut cat, angles) = spawn();
    let substeps = cat.aba.settings.substeps;
    cat.aba.settings.substeps = 1;
    let h = 1.0 / PHYSICS_HZ / f64::from(substeps);
    let n = cat.aba.n();
    let hinges: Vec<usize> = (0..n)
        .filter(|&i| BODY.segments[i].hinge.is_some())
        .collect();
    let weight: f64 = cat.aba.tree.links.iter().map(|l| l.mass).sum::<f64>() * 9.81;
    let steps = (TRACE_S * PHYSICS_HZ).round() as usize;
    let mut rows = Vec::new();
    let record = |cat: &mut AbaCat, t: f64, rows: &mut Vec<Value>| {
        let s = cat.aba.states();
        let tree = &cat.aba.tree;
        let mut com = DVec3::ZERO;
        let mut m = 0.0;
        for (i, l) in tree.links.iter().enumerate() {
            com += (s[i].0 + s[i].1 * (l.com - l.origin)) * l.mass;
            m += l.mass;
        }
        let loads: Vec<f64> = cat
            .aba
            .paw_forces
            .iter()
            .map(|f| f.y.max(0.0) / weight)
            .collect();
        rows.push(json!({
            "t": t, "com": v3(com / m), "trunk": v3((s[0].0 + s[1].0) * 0.5),
            "rot0": quat(s[0].1), "rot1": quat(s[1].1),
            "at": s.iter().map(|x| v3(x.0)).collect::<Vec<_>>(),
            "loads": loads, "q": cat.aba.q.clone(), "qd": cat.aba.qd.clone(),
            "tau": cat.aba.drive_torque.clone(),
        }));
    };
    record(&mut cat, 0.0, &mut rows);
    for step in 0..steps {
        for sub in 0..substeps {
            let t = (step as f64 * f64::from(substeps) + f64::from(sub)) * h;
            let mut cmds: Vec<Option<Command>> = vec![None; n];
            for (j, &i) in hinges.iter().enumerate() {
                let k = hold_k(i);
                cmds[i] = Some(match scenario {
                    "stand" => Command {
                        k: k as f32,
                        c: (k * HOLD_DAMPING_S) as f32,
                        theta_eq: angles[i],
                        theta_dot_ref: 0.0,
                    },
                    // A torque as a law: a vanishing stiffness pulling towards an equilibrium τ/k away.
                    "torque" => {
                        let k = 1e-3;
                        Command {
                            k: k as f32,
                            c: 0.0,
                            theta_eq: (cat.aba.q[i] + open_loop_torque(i, j, t) / k) as f32,
                            theta_dot_ref: 0.0,
                        }
                    }
                    // The stance hold with half the open-loop torque on top: the cat stays up and its
                    // paws load and unload.
                    "standtorque" => Command {
                        k: k as f32,
                        c: (k * HOLD_DAMPING_S) as f32,
                        theta_eq: (f64::from(angles[i]) + 0.5 * open_loop_torque(i, j, t) / k)
                            as f32,
                        theta_dot_ref: 0.0,
                    },
                    _ => panic!("scenario stand, torque or standtorque"),
                });
            }
            cat.drive(&cmds);
            cat.aba.step(h);
        }
        record(&mut cat, (step + 1) as f64 / PHYSICS_HZ, &mut rows);
    }
    let doc = json!({"scenario": scenario, "physics_hz": PHYSICS_HZ, "rows": rows});
    std::fs::write(out, serde_json::to_string(&doc).unwrap()).expect("write");
    eprintln!("wrote {out}: {} rows", rows.len());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        std::env::var("PHYSCAT_CAPS").map_or(true, |c| c == "hill"),
        "the export reads the Hill caps: unset PHYSCAT_CAPS"
    );
    match args.get(1).map(String::as_str) {
        Some("model") => model(&args[2]),
        Some("trace") => trace(&args[2], &args[3]),
        _ => panic!(
            "usage: catsim-gpu-export model <out.json> | trace <stand|torque|standtorque> <out.json>"
        ),
    }
}
