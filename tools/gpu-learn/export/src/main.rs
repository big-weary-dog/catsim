//! catsim-gpu-export: what the GPU env (`tools/gpu-learn`) is built from, read from the shipped ABA cat
//! through `catsim::bench` only, so the MJCF stays in sync with the Rust model.
//!
//! The cat is the 18-body (`Tree::cat`) or, after `--body 31`, the 31-body (`Tree::anatomy31_tissue`: a
//! three-axis spine, neck, head and tail with their passive tissue, on the game's paw pads), built as the
//! learning env builds it (`Cat::new`).
//!
//! - `model <out.json>`: the tree (links, masses, inertias, joint axes, kinds and ranges, collision shapes
//!   with their friction against the ground), the standing angles and spawn, each driven joint's group and
//!   stance hold stiffness, and its Hill caps (down, up) at full activation on a grid of angle and rate, the
//!   other joints still (`CapModel::caps`); the trunk's rear and front links, the paws, each joint's mirror
//!   sign, and the paw pad.
//! - `trace <stand|torque|standtorque> <out.json>`: the ABA engine (the cat's settings) from the spawn, 2 s at 240 Hz,
//!   each physics step's state: `stand` holds the stance with the learned-walk env's zero action (PD at the
//!   standing angles, k = the hold's, c = 0.03 s × k); `torque` applies an open-loop torque per hinge
//!   (`open_loop_torque`, the same formula as `tools/gpu-learn/sim.py`), still capped by the Hill caps;
//!   `standtorque` is the stand with half that torque added (through the law's equilibrium), so the cat
//!   stays up while its paws load and unload.

use std::f64::consts::TAU;

use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use catsim::bench::{
    AbaCat, BODY, Command, DROP_M, PHYSICS_HZ, Pad, Plant, Settings, Stance, Tree, ground, link_cap,
};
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

/// The cat as learned-walk's env builds it (`Setup::new` in `src/physcat/learn/env.rs`).
struct Cat {
    aba: AbaCat,
    /// Each link's standing angle (0 for the root and the axial joints, which stand at rest).
    angles: Vec<f32>,
    /// Driven joints (with a muscle group), parents first, and each link's stance hold stiffness.
    hinges: Vec<usize>,
    k: Vec<f64>,
    /// The trunk's rear and front links (18-body: its halves; 31-body: pelvis and thorax_2).
    rear: usize,
    front: usize,
    /// Each leg's paw link, its paw centre and centre of mass from its origin (rest root space).
    paws: [(usize, DVec3, DVec3); 4],
}

impl Cat {
    /// Standing, the lowest paw 2 cm over the floor: `body31` the 31-body cat (its limbs at `BODY`'s
    /// quiet-stance angles by name, its axial joints at rest, on the game's paw pads), else the 18-body.
    fn new(body31: bool) -> Self {
        let body = &*BODY;
        // The 31-body stands at the quiet stance (Stapley et al. 2002), the 18-body at the tilt track it
        // was tuned on (`Stance`).
        let stance = if body31 { Stance::Quiet } else { Stance::Tilt };
        let angles18 = body.standing_angles_at(stance);
        let lowest = body
            .standing_paws_at(stance)
            .iter()
            .zip(&body.legs)
            .map(|(c, segs)| c.y - body.segments[*segs.last().unwrap()].paw.unwrap().1)
            .fold(f32::INFINITY, f32::min);
        let pose = body.pose(&angles18);
        let root = (pose[0].0 + Vec3::Y * (DROP_M - lowest), pose[0].1);
        let segment = |name: &str| body.segments.iter().position(|s| s.name == name);
        let (aba, angles) = if body31 {
            let tree = Tree::anatomy31_tissue();
            let angles: Vec<f32> = tree
                .links
                .iter()
                .map(|l| segment(&l.name).map_or(0.0, |i| angles18[i]))
                .collect();
            let groups = (0..tree.links.len())
                .map(|i| tree.muscle_group(i))
                .collect();
            let settings = Settings {
                pad: Some(Pad::cat()),
                ..Settings::default()
            };
            let cat = AbaCat::new(tree, settings, root, &angles, groups, vec![ground()]);
            (cat, angles)
        } else {
            let cat = AbaCat::cat(Settings::default(), root, &angles18, vec![ground()]);
            (cat, angles18)
        };
        let tree = &aba.aba.tree;
        let hinges: Vec<usize> = (0..tree.links.len())
            .filter(|&i| aba.groups[i].is_some())
            .collect();
        let k = (0..tree.links.len())
            .map(|i| aba.groups[i].map_or(0.0, |_| hold_k(tree, i)))
            .collect();
        let link = |name: &str| tree.index(name).unwrap_or_else(|| panic!("no link {name}"));
        let (rear, front) = if body31 {
            (link("pelvis"), link("thorax_2"))
        } else {
            (0, 1)
        };
        let paws = std::array::from_fn(|l| {
            let s = &body.segments[*body.legs[l].last().unwrap()];
            let i = link(s.name);
            let com = if body31 {
                tree.links[i].com - tree.links[i].origin
            } else {
                (s.com - s.origin).as_dvec3()
            };
            (i, (s.paw.unwrap().0 - s.origin).as_dvec3(), com)
        });
        Self {
            aba,
            angles,
            hinges,
            k,
            rear,
            front,
            paws,
        }
    }

    /// Joint `i`'s sign under the left-right mirror (learned-walk's): a midline joint turning about a yaw or
    /// roll axis turns the other way; a pitch joint and a sided limb joint don't.
    fn mirror(&self, i: usize) -> f64 {
        let l = &self.aba.aba.tree.links[i];
        let sided = l.name.ends_with("_l") || l.name.ends_with("_r");
        if sided || l.axis.x.abs() >= 0.5 {
            1.0
        } else {
            -1.0
        }
    }
}

/// The stance hold's stiffness for link `i`, N·m/rad: per N·m of its mean isometric cap (`link_cap`), as
/// the learning env's.
fn hold_k(tree: &Tree, i: usize) -> f64 {
    let [down, up] = link_cap(tree, i).expect("a driven joint has caps");
    HOLD_STIFFNESS * 0.5 * (down + up)
}

/// The open-loop torque on driven joint number `j` of stance stiffness `k` at time `t`, N·m: a sine at a
/// quarter of the group's mean strength (k / `HOLD_STIFFNESS`), each joint at its own frequency and phase.
fn open_loop_torque(k: f64, j: usize, t: f64) -> f64 {
    let amp = 0.25 * k / HOLD_STIFFNESS;
    amp * (TAU * (1.5 + 0.1 * j as f64) * t + 0.7 * j as f64).sin()
}

fn model(body31: bool, out: &str) {
    let mut me = Cat::new(body31);
    let mirror: Vec<f64> = (0..me.angles.len()).map(|i| me.mirror(i)).collect();
    let cat = &mut me.aba;
    let floor = ground();
    let s = cat.aba.states();
    let stand_height = (s[me.rear].0.y + s[me.front].0.y) * 0.5;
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
        let mut link = json!({
            "name": l.name, "parent": l.parent, "origin": v3(l.origin), "mass": l.mass,
            "com": v3(l.com), "inertia": inertia, "axis": v3(l.axis), "lo": l.lo, "hi": l.hi,
            "slide": l.slide, "shapes": shapes, "stand": me.angles[i],
        });
        if l.parent.is_some() {
            link["mirror"] = json!(mirror[i]);
            let p = l.passive;
            link["passive"] = json!({"k": p.k, "c": p.c, "armature": p.armature});
        }
        if let Some(group) = cat.groups[i] {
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
            link["group"] = json!(format!("{group:?}"));
            link["k"] = json!(me.k[i]);
            link["caps"] = json!({"theta0": theta0, "theta_step": step,
                "rate_scale": RATE_SCALE, "rate_step": RATE_STEP, "rate_nodes": RATE_NODES,
                "down": down, "up": up});
        }
        links.push(link);
    }
    let paws: Vec<Value> = me
        .paws
        .iter()
        .map(|(i, paw, com)| json!({"link": i, "paw": v3(*paw), "com": v3(*com)}))
        .collect();
    let pad = settings
        .pad
        .map(|p| json!({"k": p.k, "n": p.n, "alpha": p.alpha}));
    let doc = json!({
        "physics_hz": PHYSICS_HZ, "substeps": settings.substeps, "gravity": settings.gravity,
        "mass": mass, "stand_height": stand_height,
        "hold_damping_s": HOLD_DAMPING_S,
        "root": {"at": v3(cat.aba.root_at), "rot": quat(cat.aba.root_rot)},
        "floor_friction": floor.friction.dynamic_coefficient,
        "links": links, "paws": paws, "rear": me.rear, "front": me.front, "pad": pad,
    });
    std::fs::write(out, serde_json::to_string(&doc).unwrap()).expect("write");
    eprintln!("wrote {out}: {} links", cat.aba.tree.links.len());
}

fn trace(body31: bool, scenario: &str, out: &str) {
    let me = Cat::new(body31);
    let (rear, front) = (me.rear, me.front);
    let (mut cat, angles, hinges) = (me.aba, me.angles, me.hinges);
    let substeps = cat.aba.settings.substeps;
    cat.aba.settings.substeps = 1;
    let h = 1.0 / PHYSICS_HZ / f64::from(substeps);
    let n = cat.aba.n();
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
            "t": t, "com": v3(com / m), "trunk": v3((s[rear].0 + s[front].0) * 0.5),
            "rot0": quat(s[rear].1), "rot1": quat(s[front].1),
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
                let k = me.k[i];
                cmds[i] = Some(match scenario {
                    "stand" => Command {
                        k: k as f32,
                        c: (k * HOLD_DAMPING_S) as f32,
                        theta_eq: angles[i],
                        theta_dot_ref: 0.0,
                    },
                    // A torque as a law: a vanishing stiffness pulling towards an equilibrium τ/k away.
                    "torque" => {
                        let tau = open_loop_torque(k, j, t);
                        let k = 1e-3;
                        Command {
                            k: k as f32,
                            c: 0.0,
                            theta_eq: (cat.aba.q[i] + tau / k) as f32,
                            theta_dot_ref: 0.0,
                        }
                    }
                    // The stance hold with half the open-loop torque on top: the cat stays up and its
                    // paws load and unload.
                    "standtorque" => Command {
                        k: k as f32,
                        c: (k * HOLD_DAMPING_S) as f32,
                        theta_eq: (f64::from(angles[i]) + 0.5 * open_loop_torque(k, j, t) / k)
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
    let body31 = args.get(1).map(String::as_str) == Some("--body")
        && args.get(2).map(String::as_str) == Some("31");
    let a = &args[if body31 { 3 } else { 1 }..];
    match a.first().map(String::as_str) {
        Some("model") => model(body31, &a[1]),
        Some("trace") => trace(body31, &a[1], &a[2]),
        _ => panic!(
            "usage: catsim-gpu-export [--body 31] model <out.json> | trace <stand|torque|standtorque> <out.json>"
        ),
    }
}
