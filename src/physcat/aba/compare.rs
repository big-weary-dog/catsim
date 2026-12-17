//! Both engines on the same scenes, measured alike (measurements, not gates). Each test writes a markdown
//! table to `$PHYSCAT_ABA_OUT/<name>.md` (and clips there), and prints it:
//! `cargo test --release aba::compare -- --ignored --nocapture --test-threads 1`.

use std::path::PathBuf;
use std::time::Instant;

use avian3d::prelude::*;
use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;

use super::avian;
use super::harness::{self, Layout};
use super::model::{Tree, d3};
use super::solver::{Aba, Drive, Pad, Settings};
use super::spatial::{Force, Motion};
use super::world::{Obstacle, touches};
use crate::analysis::metrics::{footfalls, slips};
use crate::analysis::run::Slot;
use crate::physcat::body::BODY;
use crate::physcat::control::{SegmentState, hinge_angle};
use crate::physcat::{self, PHYSICS_HZ, Perturbation, SUBSTEPS, Scene, gains, muscle, scene};
use crate::reference::CatReference;
use crate::telemetry::joints::{LEGS, Limb, bone_of};
use crate::telemetry::record::{Record, Telemetry};

/// G1's harness measures (`gate.rs`, private there): joint gap, how far and how soon the pelvis is back.
const MAX_JOINT_GAP_M: f32 = 0.001;
const HEIGHT_BACK_M: f32 = 0.01;
const HEIGHT_BACK_S: f32 = 2.0;
const STANDING_S: f32 = 10.0;
/// Settled: the pelvis within this of its standing height from then on, m [E].
const SETTLED_M: f32 = 0.001;

fn out_dir() -> Option<PathBuf> {
    std::env::var_os("PHYSCAT_ABA_OUT").map(PathBuf::from)
}

fn write(name: &str, text: &str) {
    eprintln!("{text}");
    if let Some(dir) = out_dir() {
        std::fs::create_dir_all(&dir).expect("out dir");
        std::fs::write(dir.join(format!("{name}.md")), text).expect("write");
    }
}

/// `p-push-strong`'s timing at 0.15 m/s: the platform translation's peak speed, as pushes.
fn push_scene(mps: f32) -> Scene {
    let mut s = scene("p-push-strong");
    s.name = if mps < 0.3 {
        "p-push-0.15"
    } else {
        "p-push-strong"
    };
    s.perturbations = vec![
        (10.0, Perturbation::Push(Vec3::X * mps)),
        (14.0, Perturbation::Push(Vec3::NEG_Z * mps)),
    ];
    s
}

fn pelvis_y(r: &Record) -> f32 {
    r.bones["pelvis"].at.y
}

/// What a standing scene's record shows, measured as G1 measures it.
#[derive(Debug, Clone)]
struct Scored {
    fell_at: Option<f32>,
    standing: f32,
    settled_s: f32,
    slip: f64,
    back: Vec<Option<f32>>,
    /// Largest pelvis excursion from standing after each perturbation, m.
    excursion: Vec<f32>,
    gap: f32,
}

fn score(records: &[Record], scene: &Scene, fell_at: Option<f32>, gap: f32) -> Scored {
    let records: Vec<&Record> = records.iter().collect();
    let first = scene
        .perturbations
        .first()
        .map_or(scene.seconds, |p| p.0)
        .min(STANDING_S);
    let settled: Vec<f32> = records
        .iter()
        .filter(|r| (first - 1.0..first).contains(&r.t))
        .map(|r| pelvis_y(r))
        .collect();
    let standing = settled.iter().sum::<f32>() / settled.len().max(1) as f32;
    let settled_s = records
        .iter()
        .filter(|r| r.t < first)
        .rev()
        .find(|r| (pelvis_y(r) - standing).abs() > SETTLED_M)
        .map_or(0.0, |r| r.t);
    let window: Vec<&Record> = records.iter().copied().filter(|r| r.t < first).collect();
    let slip = slips(&window, &footfalls(&window))
        .into_iter()
        .fold(0.0, f64::max);
    let end = records.last().expect("records").t;
    let mut back = Vec::new();
    let mut excursion = Vec::new();
    for (i, (at, _)) in scene.perturbations.iter().enumerate() {
        let next = scene.perturbations.get(i + 1).map_or(end, |p| p.0);
        let after: Vec<&&Record> = records.iter().filter(|r| r.t > *at).collect();
        let last_off = after
            .iter()
            .rev()
            .find(|r| (pelvis_y(r) - standing).abs() > HEIGHT_BACK_M)
            .map_or(*at, |r| r.t);
        back.push((last_off < end - 0.5).then_some(last_off - at));
        excursion.push(
            after
                .iter()
                .filter(|r| r.t < next)
                .map(|r| (pelvis_y(r) - standing).abs())
                .fold(0.0, f32::max),
        );
    }
    Scored {
        fell_at,
        standing,
        settled_s,
        slip,
        back,
        excursion,
        gap,
    }
}

fn g1(s: &Scored) -> bool {
    let band = CatReference::get().check("foot_slip_stance");
    s.fell_at.is_none()
        && (band.min..=band.max).contains(&s.slip)
        && s.back.iter().all(|b| b.is_some_and(|b| b <= HEIGHT_BACK_S))
        && s.gap < MAX_JOINT_GAP_M
}

fn opt(v: Option<f32>) -> String {
    v.map_or("—".into(), |v| format!("{v:.2}"))
}

fn row(engine: &str, s: &Scored, ms_step: f64, extra: &str) -> String {
    format!(
        "| {engine} | {} | {:.1} | {:.2} | {:.2} | {} | {} | {:.4} | {:.3} | {} | {extra} |",
        opt(s.fell_at),
        s.standing * 1e3,
        s.settled_s,
        s.slip * 1e3,
        s.back
            .iter()
            .map(|b| opt(*b))
            .collect::<Vec<_>>()
            .join(" / "),
        s.excursion
            .iter()
            .map(|e| format!("{:.1}", e * 1e3))
            .collect::<Vec<_>>()
            .join(" / "),
        s.gap * 1e3,
        ms_step * 4e3,
        if g1(s) { "pass" } else { "fail" },
    )
}

/// Clips of `t0..t1` of a run, through physcat's clip drawer.
fn clips(telemetry: &Telemetry, name: &str, t0: f32, t1: f32) {
    let Some(dir) = out_dir() else { return };
    let cut = Telemetry {
        scene: name.into(),
        records: telemetry
            .records
            .iter()
            .filter(|r| (t0..t1).contains(&r.t))
            .cloned()
            .collect(),
        ..telemetry.clone()
    };
    let dir = dir.join("clips");
    std::fs::create_dir_all(&dir).expect("clips dir");
    let dirs = physcat::clips::write(&cut, &dir).expect("clips");
    for (d, delay) in dirs {
        println!("clip {} {delay}", d.display());
    }
}

/// p-stand, and the 0.15 and 0.5 m/s pushes, on both engines with physcat's controller and gains.
#[test]
#[ignore = "a measurement"]
fn scenes() {
    let mut text = String::from(
        "| scene | engine | fell at (s) | standing pelvis (mm) | settled by (s) | slip 0–10 s (mm) | back after (s) | \
         pelvis excursion (mm) | max joint gap (mm) | ms/frame (4 steps) | G1 rule | notes |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for scene in [scene("p-stand"), push_scene(0.15), push_scene(0.5)] {
        let run = {
            let _slot = Slot::take();
            physcat::run(&scene, gains(), true)
        };
        let telemetry = run.telemetry.expect("recorded");
        let a = score(&telemetry.records, &scene, run.fell_at, run.max_joint_gap);
        let over = run
            .trace
            .iter()
            .filter(|t| (1.0..STANDING_S).contains(&t.t))
            .map(|t| {
                t.hinges
                    .iter()
                    .filter(|(tau, cap)| *cap > 0.0 && tau.abs() > *cap)
                    .count() as f32
                    / 17.0
            })
            .sum::<f32>()
            / run
                .trace
                .iter()
                .filter(|t| (1.0..STANDING_S).contains(&t.t))
                .count()
                .max(1) as f32;
        text += &format!(
            "| {} {}\n",
            scene.name,
            row(
                "avian 32×3",
                &a,
                run.step_seconds,
                &format!("over cap {:.1}%", over * 100.0)
            )
        );
        let b_run = harness::run(&scene, gains(), Settings::default(), &Layout::default());
        let b = score(
            &b_run.telemetry.records,
            &scene,
            b_run.fell_at,
            b_run.max_joint_gap,
        );
        let quiet: Vec<f32> = b_run
            .over_cap
            .iter()
            .enumerate()
            .filter(|(i, _)| (1.0..STANDING_S).contains(&(*i as f32 / PHYSICS_HZ as f32)))
            .map(|(_, o)| *o)
            .collect();
        let over = quiet.iter().sum::<f32>() / quiet.len().max(1) as f32;
        text += &format!(
            "| {} {}\n",
            scene.name,
            row(
                "ABA 2 substeps",
                &b,
                b_run.step_seconds,
                &format!(
                    "over cap {:.1}%; solver {:.3} ms/frame; deepest paw {:.1} µm",
                    over * 100.0,
                    b_run.solver_seconds * 4e3,
                    b_run.max_penetration * 1e6
                )
            )
        );
        let (t0, t1) = match scene.perturbations.first() {
            Some((at, _)) => (at - 0.5, at + 3.5),
            None => (0.0, 4.0),
        };
        clips(&telemetry, &format!("{}-avian", scene.name), t0, t1);
        clips(&b_run.telemetry, &format!("{}-aba", scene.name), t0, t1);
        if scene.name == "p-stand" {
            clips(&telemetry, "p-stand-drop-avian", 0.0, 2.0);
            clips(&b_run.telemetry, "p-stand-drop-aba", 0.0, 2.0);
        }
    }
    write("scenes", &text);
}

/// The paw sphere centres and radii from a record's toe tips (each at its sphere's lowest point).
/// How deep a sphere at `c` of radius `rad` sits in the deepest of `obstacles`, m (0 when clear).
fn depth(obstacles: &[Obstacle], c: Vec3, rad: f32) -> f32 {
    let ball = Collider::sphere(rad);
    let (mut scratch, mut found) = (Vec::new(), Vec::new());
    let mut deepest = 0.0f64;
    for o in obstacles {
        touches(
            &ball,
            d3(c),
            DQuat::IDENTITY,
            o,
            0.0,
            &mut scratch,
            &mut found,
        );
        for t in &found {
            deepest = deepest.max(-t.gap);
        }
    }
    deepest as f32
}

fn paws_of(r: &Record) -> [(Vec3, f32); 4] {
    std::array::from_fn(|leg| {
        let (_, limb, side) = LEGS[leg];
        let (joint, radius) = match limb {
            Limb::Fore => ("fore_contact", physcat::body::FORE_PAW_RADIUS_M),
            Limb::Hind => ("hind_contact", physcat::body::HIND_PAW_RADIUS_M),
        };
        let bone = bone_of(joint, side).expect("contact bone").0;
        (r.bones[bone].at + Vec3::Y * radius, radius)
    })
}

/// The cat standing on a box ledge 10 cm up, its fore paws at the box's front edge: their sphere centres
/// `overhang` past it (negative: inside). At 3 s a 0.15 m/s push forward, towards the edge. Same layout on
/// both engines.
#[test]
#[ignore = "a measurement"]
fn ledge() {
    let top = 0.10f32;
    let mut text = String::from(
        "| fore paw centres past the edge (mm) | engine | fell at (s) | standing pelvis over the ledge (mm) | slip 0–3 s (mm) | \
         deepest paw in a box (mm) | fore paws past the edge at the end (mm) | ms/frame |\n|---|---|---|---|---|---|---|---|\n",
    );
    let fore_z = BODY.standing_paws()[0].z;
    for overhang in [-0.006f32, 0.003] {
        // The ledge's front face at the fore paws' centres, less the overhang (the cat faces −z).
        let edge = fore_z + overhang;
        let ledge = Obstacle::cuboid(
            DVec3::new(0.0, f64::from(top) / 2.0, f64::from(edge) + 1.0),
            DVec3::new(1.0, f64::from(top), 2.0),
            DQuat::IDENTITY,
        )
        .with_friction(Friction::new(physcat::FRICTION));
        let boxes = vec![harness::ground(), ledge];
        let scene = Scene {
            name: "p-ledge",
            seconds: 6.0,
            perturbations: vec![(3.0, Perturbation::Push(Vec3::NEG_Z * 0.15))],
            speed: Vec::new(),
            yaw: 0.0,
        };
        let measure = |records: &[Record]| {
            let deepest = records
                .iter()
                .flat_map(paws_of)
                .map(|(c, rad)| depth(&boxes, c, rad))
                .fold(0.0, f32::max);
            let last = records.last().expect("records");
            let past = paws_of(last)[..2]
                .iter()
                .map(|(c, _)| (edge - c.z) * 1e3)
                .fold(f32::NEG_INFINITY, f32::max);
            let standing: Vec<f32> = records
                .iter()
                .filter(|r| (2.0..3.0).contains(&r.t))
                .map(|r| pelvis_y(r) - top)
                .collect();
            let window: Vec<&Record> = records.iter().filter(|r| r.t < 3.0).collect();
            let slip = slips(&window, &footfalls(&window))
                .into_iter()
                .fold(0.0, f64::max);
            (
                standing.iter().sum::<f32>() / standing.len() as f32,
                slip,
                deepest,
                past,
            )
        };
        let a = {
            let _slot = Slot::take();
            avian::run(&scene, gains(), &boxes, top, Vec3::ZERO)
        };
        let (st, slip, deep, past) = measure(&a.telemetry.records);
        text += &format!(
            "| {:.0} | avian 32×3 | {} | {:.1} | {:.2} | {:.2} | {:.1} | {:.3} |\n",
            overhang * 1e3,
            opt(a.fell_at),
            st * 1e3,
            slip * 1e3,
            deep * 1e3,
            past,
            a.step_seconds * 4e3
        );
        let layout = Layout {
            boxes: boxes.clone(),
            offset: Vec3::ZERO,
            floor: top,
        };
        let mut b = harness::run(&scene, gains(), Settings::default(), &layout);
        // The ledge does not move: the harness moves the first box with the scene's platform, here none.
        b.telemetry.scene = format!("p-ledge-{:.0}mm-aba", overhang * 1e3);
        let (st, slip, deep, past) = measure(&b.telemetry.records);
        text += &format!(
            "| {:.0} | ABA 2 substeps | {} | {:.1} | {:.2} | {:.2} | {:.1} | {:.3} |\n",
            overhang * 1e3,
            opt(b.fell_at),
            st * 1e3,
            slip * 1e3,
            deep * 1e3,
            past,
            b.step_seconds * 4e3
        );
        let tag = format!("p-ledge-{:+.0}mm", overhang * 1e3);
        clips(&a.telemetry, &format!("{tag}-avian"), 2.5, 6.0);
        clips(&b.telemetry, &format!("{tag}-aba"), 2.5, 6.0);
    }
    write("ledge", &text);
}

/// Fits θ[n+1] = a·θ[n] + b·θ[n−1] over a free decay and maps its poles to continuous time: ω and the
/// damping rate c/I (`gate.rs`'s `fit`, private there).
fn fit(theta: &[f64], rate: f64) -> (f64, f64) {
    let (mut sxx, mut sxy, mut syy, mut sxz, mut syz) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for w in theta[2..].windows(3) {
        let (x, y, z) = (w[1], w[0], w[2]);
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        sxz += x * z;
        syz += y * z;
    }
    let det = sxx * syy - sxy * sxy;
    let a = (sxz * syy - syz * sxy) / det;
    let b = (sxx * syz - sxy * sxz) / det;
    let dt = 1.0 / rate;
    let sum_s = (-b).ln() / dt;
    let disc = a * a + 4.0 * b;
    let prod_s = if disc >= 0.0 {
        let z1 = (a + disc.sqrt()) / 2.0;
        let z2 = (a - disc.sqrt()) / 2.0;
        (z1.ln() / dt) * (z2.ln() / dt)
    } else {
        let r = (-b).sqrt();
        let arg = ((a / 2.0) / r).acos();
        let (re, im) = (r.ln() / dt, arg / dt);
        re * re + im * im
    };
    (prod_s.sqrt(), -sum_s)
}

/// The left shoulder pair (fore carrier and humerus) in zero gravity under a torque pair `torque` until
/// step `release`, its hinge law k, c to rest: the hinge angle each step. ABA at `hz` × `substeps`.
fn pair_aba(
    k: f64,
    c: f64,
    torque: f64,
    release: usize,
    hz: f64,
    substeps: u32,
    steps: usize,
) -> Vec<f64> {
    let (parent, child) = (BODY.index("fore_carrier_l"), BODY.index("humerus_l"));
    let full = Tree::cat();
    let mut root = full.links[parent].clone();
    root.parent = None;
    root.shapes.clear();
    let mut arm = full.links[child].clone();
    arm.parent = Some(0);
    let axis = arm.axis;
    let tree = Tree {
        links: vec![root, arm],
    };
    let settings = Settings {
        substeps,
        gravity: 0.0,
        limits: false,
        ..Settings::default()
    };
    let origin = tree.links[0].origin;
    let mut aba = Aba::new(tree, settings, origin, DQuat::IDENTITY, &[0.0, 0.0]);
    aba.drives[1] = Drive::Law {
        k,
        c,
        theta_eq: 0.0,
        group: None,
    };
    let mut out = Vec::with_capacity(steps);
    for n in 0..steps {
        if n < release {
            aba.applied[0] = Force {
                n: -axis * torque,
                f: DVec3::ZERO,
            };
            aba.applied[1] = Force {
                n: axis * torque,
                f: DVec3::ZERO,
            };
        }
        aba.step(1.0 / hz);
        out.push(aba.q[1]);
    }
    out
}

/// The same pair on avian with the harness's motor setting (`motor_setting`), at `hz` × `substeps`, as
/// `gate.rs`'s `shoulder_pair`.
fn pair_avian(
    k: f32,
    c: f32,
    torque: f32,
    release: usize,
    hz: f64,
    substeps: u32,
    steps: usize,
) -> Vec<f64> {
    let (parent, child) = (BODY.index("fore_carrier_l"), BODY.index("humerus_l"));
    let hinge = BODY.segments[child].hinge.expect("hinge");
    let mut app = avian::app(0.0, substeps, hz);
    let h = (1.0 / (hz * f64::from(substeps))) as f32;
    let axis = hinge.axis;
    let w_sum = [parent, child]
        .map(|i| BODY.segments[i].inertia.inverse().mul_vec3(axis).dot(axis))
        .iter()
        .sum::<f32>();
    let (frequency, damping_ratio) = muscle::motor_setting(k, c, w_sum, h);
    let world = app.world_mut();
    let spawn = |world: &mut World, i: usize, t: f32| {
        let seg = &BODY.segments[i];
        world
            .spawn((
                RigidBody::Dynamic,
                Position(seg.origin),
                Mass(seg.mass),
                AngularInertia::from_mat3_unchecked(seg.inertia),
                CenterOfMass(seg.com - seg.origin),
                NoAutoMass,
                NoAutoAngularInertia,
                NoAutoCenterOfMass,
                SleepingDisabled,
                ConstantTorque(axis * t),
                Transform::from_translation(seg.origin),
            ))
            .id()
    };
    let a = spawn(world, parent, -torque);
    let b = spawn(world, child, torque);
    world.spawn(
        RevoluteJoint::new(a, b)
            .with_local_anchor1(BODY.segments[child].origin - BODY.segments[parent].origin)
            .with_local_anchor2(Vec3::ZERO)
            .with_hinge_axis(axis)
            .with_position_iterations(physcat::JOINT_ITERATIONS)
            .with_motor(
                AngularMotor::new(MotorModel::SpringDamper {
                    frequency,
                    damping_ratio,
                })
                .with_target_position(0.0)
                .with_max_torque(1e6),
            ),
    );
    let mut out = Vec::with_capacity(steps);
    for n in 0..steps {
        if n == release {
            for e in [a, b] {
                app.world_mut()
                    .get_mut::<ConstantTorque>(e)
                    .expect("torque")
                    .0 = Vec3::ZERO;
            }
        }
        app.update();
        let w = app.world();
        let mut s: Vec<SegmentState> = BODY
            .segments
            .iter()
            .map(|seg| SegmentState {
                pos: seg.origin,
                ..default()
            })
            .collect();
        for (i, e) in [(parent, a), (child, b)] {
            s[i] = avian::states(w, &[e])[0];
        }
        out.push(f64::from(hinge_angle(&BODY, &s, child).0));
    }
    out
}

/// The slow decay rate of an overdamped release, 1/s: a log-linear fit over the samples (the fast pole,
/// I/c, is gone within the first sample at these rates).
fn slow_rate(theta: &[f64], rate: f64) -> f64 {
    let pts: Vec<(f64, f64)> = theta
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, t)| **t > 1e-6 * theta[0].abs())
        .map(|(n, t)| (n as f64 / rate, t.ln()))
        .collect();
    let m = pts.len() as f64;
    let (sx, sy) = pts.iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
    let (sxx, sxy) = pts
        .iter()
        .fold((0.0, 0.0), |(a, b), (x, y)| (a + x * x, b + x * y));
    -(m * sxy - sx * sy) / (m * sxx - sx * sx)
}

/// Motor stiffness and damping delivered against asked, on the isolated shoulder pair in zero gravity:
/// static stiffness from the angle a torque pair holds (T/θ); damping from the free decay after release,
/// by `gate.rs`'s two-pole fit where the pair rings (ζ < 1, sampled every avian substep) and, where it is
/// overdamped, from the slow pole λ (c = k/λ + I·λ, I the pair's inertia about the hinge) at the rate the
/// engine runs.
#[test]
#[ignore = "a measurement"]
fn motor() {
    let g = gains();
    let st = muscle::strength(muscle::Group::Shoulder);
    let k = f64::from(g.stance_stiffness * 0.5 * (st.plus.tau_max + st.minus.tau_max));
    let torque = 0.1 * k;
    let sub = 1.0 / (PHYSICS_HZ * f64::from(SUBSTEPS));
    let inertia = {
        let (p, c) = (BODY.index("fore_carrier_l"), BODY.index("humerus_l"));
        let axis = BODY.segments[c].hinge.expect("hinge").axis;
        let w: f32 = [p, c]
            .map(|i| BODY.segments[i].inertia.inverse().mul_vec3(axis).dot(axis))
            .iter()
            .sum();
        f64::from(1.0 / w)
    };
    let mut text = format!(
        "Shoulder pair, k = {k:.2} N·m/rad (the shipped stance stiffness), torque pair {torque:.2} N·m.\n\n\
         | c/k (s) | ζ | engine and setting | k delivered / asked | c delivered / asked | fit |\n|---|---|---|---|---|---|\n"
    );
    type Rig = Box<dyn Fn(usize, usize) -> Vec<f64>>;
    for tau in [
        2.0 * sub,
        4.0 * sub,
        0.003,
        0.01,
        f64::from(g.stance_damping_s),
        f64::from(g.swing_damping_s),
    ] {
        let c = k * tau;
        let zeta = c / (2.0 * (k * inertia).sqrt());
        let rings = zeta < 1.0;
        let rigs: Vec<(&str, f64, Rig)> = if rings {
            vec![
                (
                    "avian, 1 substep at the harness's substep (the gate's)",
                    1.0 / sub,
                    Box::new(move |rel, n| {
                        pair_avian(k as f32, c as f32, torque as f32, rel, 1.0 / sub, 1, n)
                    }),
                ),
                (
                    "ABA, the same step",
                    1.0 / sub,
                    Box::new(move |rel, n| pair_aba(k, c, torque, rel, 1.0 / sub, 1, n)),
                ),
            ]
        } else {
            vec![
                (
                    "avian, 240 Hz × 32 (the harness's)",
                    PHYSICS_HZ,
                    Box::new(move |rel, n| {
                        pair_avian(
                            k as f32,
                            c as f32,
                            torque as f32,
                            rel,
                            PHYSICS_HZ,
                            SUBSTEPS,
                            n,
                        )
                    }),
                ),
                (
                    "avian, 1 substep at the harness's substep (the gate's)",
                    1.0 / sub,
                    Box::new(move |rel, n| {
                        pair_avian(k as f32, c as f32, torque as f32, rel, 1.0 / sub, 1, n)
                    }),
                ),
                (
                    "ABA, 240 Hz × 2",
                    PHYSICS_HZ,
                    Box::new(move |rel, n| pair_aba(k, c, torque, rel, PHYSICS_HZ, 2, n)),
                ),
            ]
        };
        for (name, hz, rig) in rigs {
            let hold = ((10.0 * tau).max(0.05) * hz).ceil() as usize;
            let decay = ((3.0 * tau).max(0.02) * hz).ceil() as usize;
            let held = *rig(usize::MAX, hold.max(240)).last().expect("held");
            let theta = rig(hold, hold + decay.max(8));
            let (c_fit, how) = if rings {
                let (omega, c_over_i) = fit(&theta[hold..], hz);
                (c_over_i * k / (omega * omega), "two-pole")
            } else {
                let lambda = slow_rate(&theta[hold..], hz);
                (k / lambda + inertia * lambda, "slow pole")
            };
            text += &format!(
                "| {tau:.5} | {zeta:.1} | {name} | {:.3} | {:.3} | {how} |\n",
                (torque / held) / k,
                c_fit / c
            );
        }
    }
    write("motor", &text);
}

/// The static torque segment `j`'s hinge carries (Featherstone 2008 §5.3's backward pass, with no inertial
/// terms): minus the moment about its pivot, along its axis, of its subtree's weight and the ground's
/// force on the paws below it.
fn carried(s: &[SegmentState], grf: &[Vec3; 4], j: usize) -> f32 {
    let body = &*BODY;
    let seg = &body.segments[j];
    let (Some(h), Some(p)) = (seg.hinge, seg.parent) else {
        return 0.0;
    };
    let pivot = s[j].pos;
    let mut m = Vec3::ZERO;
    for (i, b) in body.segments.iter().enumerate() {
        if physcat::body::descends(body, i, j) {
            let com = s[i].pos + s[i].rot * (b.com - b.origin);
            m += (com - pivot).cross(Vec3::NEG_Y * b.mass * 9.81);
        }
    }
    for leg in 0..4 {
        if physcat::body::descends(body, *body.legs[leg].last().expect("leg"), j) {
            let (c, r) = crate::physcat::control::paw_centre(body, s, leg);
            m += (c - Vec3::Y * r - pivot).cross(grf[leg]);
        }
    }
    -(s[p].rot * h.axis).dot(m)
}

/// Torque delivered against asked in the standing cat, quiet standing (2–10 s of p-stand): per hinge group,
/// the mean torque the command's law asks (capped, at the step's end state) and the mean the hinge carries
/// (`carried`: what statics says it must deliver, from the poses and the measured paw forces). Both
/// engines on the same scene; avian on the rig (`rig_matches_harness`).
#[test]
#[ignore = "a measurement"]
fn in_situ() {
    let body = &*BODY;
    let mut s = scene("p-stand");
    s.seconds = STANDING_S;
    let a = {
        let _slot = Slot::take();
        avian::run(&s, gains(), &[harness::ground()], 0.0, Vec3::ZERO).log
    };
    let b = harness::run(&s, gains(), Settings::default(), &Layout::default()).log;
    let groups = [
        muscle::Group::Lumbar,
        muscle::Group::Scapula,
        muscle::Group::ForeAbduction,
        muscle::Group::Shoulder,
        muscle::Group::Elbow,
        muscle::Group::HindAbduction,
        muscle::Group::Hip,
        muscle::Group::Knee,
        muscle::Group::Ankle,
    ];
    let mut text = String::from(
        "Quiet standing, 2–10 s of p-stand, mean over the group's hinges and steps (N·m); the ratio is carried over asked.\n\n\
         | hinge group | avian asked | avian carried | avian ratio | avian past a limit | ABA asked | ABA carried | ABA ratio | ABA at a limit |\n|---|---|---|---|---|---|---|---|---|\n",
    );
    let mean = |log: &[harness::Step], group: muscle::Group| {
        let (mut asked, mut held, mut n, mut limited) = (0.0f32, 0.0f32, 0, 0);
        for (k, step) in log.iter().enumerate() {
            if !(2.0..STANDING_S).contains(&(k as f32 / PHYSICS_HZ as f32)) {
                continue;
            }
            for (j, seg) in body.segments.iter().enumerate() {
                let (Some(h), Some(cmd)) = (seg.hinge, step.commands[j]) else {
                    continue;
                };
                if h.group != group {
                    continue;
                }
                let (theta, rate) = hinge_angle(body, &step.segments, j);
                if theta <= h.lo + 1e-3 || theta >= h.hi - 1e-3 {
                    limited += 1;
                }
                let tau = muscle::torque(cmd, theta, rate);
                let cap = muscle::cap(h.group, tau, theta, rate);
                // Each side's ab/adduction is signed to abduct: mirror nothing, compare like with like.
                asked += tau.clamp(-cap, cap);
                held += carried(&step.segments, &step.grf, j);
                n += 1;
            }
        }
        (asked / n as f32, held / n as f32, limited as f32 / n as f32)
    };
    for g in groups {
        let (aa, ah, al) = mean(&a, g);
        let (ba, bh, bl) = mean(&b, g);
        text += &format!(
            "| {g:?} | {aa:+.3} | {ah:+.3} | {:.2} | {:.0}% | {ba:+.3} | {bh:+.3} | {:.2} | {:.0}% |\n",
            ah / aa,
            al * 100.0,
            bh / ba,
            bl * 100.0
        );
    }
    let support = |log: &[harness::Step]| {
        let quiet: Vec<&harness::Step> = log
            .iter()
            .enumerate()
            .filter(|(k, _)| (2.0..STANDING_S).contains(&(*k as f32 / PHYSICS_HZ as f32)))
            .map(|(_, s)| s)
            .collect();
        quiet
            .iter()
            .map(|s| s.grf.iter().map(|f| f.y).sum::<f32>())
            .sum::<f32>()
            / quiet.len() as f32
            / (body.total_mass * 9.81)
    };
    text += &format!(
        "\nMean vertical paw force over body weight (the check on the measured paw forces): avian {:.3}, ABA {:.3}.\n",
        support(&a),
        support(&b)
    );
    write("in_situ", &text);
}

/// Kinetic energy of avian bodies, J.
fn avian_energy(s: &[SegmentState]) -> f64 {
    BODY.segments
        .iter()
        .zip(s)
        .map(|(seg, st)| {
            let r = Mat3::from_quat(st.rot);
            let i = r * seg.inertia * r.transpose();
            f64::from(0.5 * seg.mass * st.vel.length_squared() + 0.5 * st.ang.dot(i * st.ang))
        })
        .sum()
}

/// Energy drift: the cat tumbling free (no gravity, contact, drive or limits) for 10 s from the same start,
/// its root spinning and every hinge turning.
#[test]
#[ignore = "a measurement"]
fn energy() {
    let n = BODY.segments.len();
    let settings = Settings {
        gravity: 0.0,
        limits: false,
        ..Settings::default()
    };
    let mut aba = Aba::new(
        Tree::cat(),
        settings,
        d3(BODY.segments[0].origin),
        DQuat::IDENTITY,
        &vec![0.0; n],
    );
    aba.root_vel = Motion {
        w: DVec3::new(1.0, 2.0, -0.5),
        v: DVec3::ZERO,
    };
    for (i, qd) in aba.qd.iter_mut().enumerate().skip(1) {
        *qd = if i % 2 == 0 { 1.5 } else { -1.0 };
    }
    let start_vel = {
        let states = aba.states();
        states
            .into_iter()
            .map(|(p, r, v, w)| SegmentState {
                pos: p.as_vec3(),
                rot: r.as_quat(),
                vel: v.as_vec3(),
                ang: w.as_vec3(),
            })
            .collect::<Vec<_>>()
    };
    let steps = (10.0 * PHYSICS_HZ) as usize;
    let mut text = String::from(
        "| engine | setting | energy after 1 s | after 10 s | largest |ΔE|/E₀ | largest |ΔL|/L₀ (ABA) or joint gap at 10 s, mm (avian) | ms/frame |\n|---|---|---|---|---|---|---|\n",
    );
    // The integrators tried: velocity-product passes (1 = the prototype's semi-implicit Euler) and whether
    // flight keeps the momentum about the centre of mass.
    let variants = [
        ("semi-implicit Euler (prototype)", 1, false),
        ("midpoint velocity, 2 passes", 2, false),
        ("midpoint velocity, 3 passes", 3, false),
        ("midpoint velocity, 2 passes, momentum kept", 2, true),
        ("midpoint velocity, 3 passes, momentum kept", 3, true),
        ("semi-implicit Euler, momentum kept", 1, true),
    ];
    for (bodies, tree) in [(18, Tree::cat()), (31, Tree::anatomy31())] {
        for (name, passes, keep) in variants {
            for substeps in [1u32, 2, 4, 8] {
                let links = tree.links.len();
                let mut aba = Aba::new(
                    tree.clone(),
                    Settings {
                        substeps,
                        midpoint_passes: passes,
                        keep_momentum: keep,
                        // The 31-body cat's three-hinge joints lock (gimbal) at 90° of yaw: its limits,
                        // ±10–60°, keep it from there.
                        limits: bodies == 31,
                        ..settings
                    },
                    tree.links[0].origin,
                    DQuat::IDENTITY,
                    &vec![0.0; links],
                );
                aba.root_vel = Motion {
                    w: DVec3::new(1.0, 2.0, -0.5),
                    v: DVec3::ZERO,
                };
                for (i, qd) in aba.qd.iter_mut().enumerate().skip(1) {
                    *qd = if i % 2 == 0 { 1.5 } else { -1.0 };
                }
                let e0 = aba.energy().0;
                let (l0, _) = aba.momenta();
                let (mut at1, mut worst, mut drift) = (0.0, 0.0f64, 0.0f64);
                let mut solver = 0.0;
                for s in 0..steps {
                    let t = Instant::now();
                    aba.step(1.0 / PHYSICS_HZ);
                    solver += t.elapsed().as_secs_f64();
                    let e = aba.energy().0 / e0;
                    if !e.is_finite() {
                        worst = f64::INFINITY;
                        break;
                    }
                    worst = worst.max((e - 1.0).abs());
                    drift = drift.max(aba.momenta().0.distance(l0) / l0.length());
                    if s + 1 == PHYSICS_HZ as usize {
                        at1 = e;
                    }
                }
                let ms = solver / steps as f64 * 4e3;
                text += &format!(
                    "| ABA {bodies} | {name}, 240 Hz × {substeps} | {at1:.4} | {:.4} | {worst:.4} | {drift:.1e} | {ms:.3} |\n",
                    aba.energy().0 / e0
                );
            }
        }
    }
    let mut app = avian::app(0.0, SUBSTEPS, PHYSICS_HZ);
    let pose: Vec<(Vec3, Quat)> = start_vel.iter().map(|s| (s.pos, s.rot)).collect();
    let cat = avian::spawn_cat(app.world_mut(), &pose, Some(&start_vel), false, false);
    let e0 = avian_energy(&avian::states(app.world(), &cat.bodies));
    let (mut at1, mut worst, mut gap) = (0.0, 0.0f64, 0.0f32);
    let t = Instant::now();
    for s in 0..steps {
        app.update();
        let st = avian::states(app.world(), &cat.bodies);
        let e = avian_energy(&st) / e0;
        worst = worst.max((e - 1.0).abs());
        if s + 1 == PHYSICS_HZ as usize {
            at1 = e;
        }
        if s + 1 == steps {
            for (i, seg) in BODY.segments.iter().enumerate() {
                if let Some(p) = seg.parent {
                    let from = st[p].pos + st[p].rot * (seg.origin - BODY.segments[p].origin);
                    gap = gap.max(from.distance(st[i].pos));
                }
            }
        }
    }
    let ms = t.elapsed().as_secs_f64() / steps as f64 * 4e3;
    let e = avian_energy(&avian::states(app.world(), &cat.bodies)) / e0;
    text += &format!(
        "| avian | 240 Hz × {SUBSTEPS} × {} passes | {at1:.4} | {e:.4} | {worst:.4} | {:.3} | {ms:.3} |\n",
        physcat::JOINT_ITERATIONS,
        gap * 1e3
    );
    write("energy", &text);
}

/// ABA cost at 18 and 31 bodies: the cat standing on the ground with every hinge held at its standing
/// angle by the stance law (no controller, as the scale bench), 4 s; solver time only.
#[test]
#[ignore = "a measurement"]
fn cost() {
    let g = gains();
    let mut text = String::from(
        "| bodies | substeps | PGS sweeps | ms/frame (median of 3) | stood | max paw depth (mm) |\n|---|---|---|---|---|---|\n",
    );
    for (bodies, tree) in [(18, Tree::cat()), (31, Tree::anatomy31())] {
        for substeps in [1u32, 2, 4] {
            let mut times = Vec::new();
            let mut stood = true;
            let mut depth = 0.0f64;
            for _ in 0..3 {
                let settings = Settings {
                    substeps,
                    ..Settings::default()
                };
                let mut aba = harness::stance(
                    tree.clone(),
                    settings,
                    &g,
                    vec![harness::ground()],
                    Vec3::ZERO,
                );
                let y0 = aba.root_at.y;
                let t = Instant::now();
                let steps = (4.0 * PHYSICS_HZ) as usize;
                for _ in 0..steps {
                    aba.step(1.0 / PHYSICS_HZ);
                    depth = depth.max(aba.max_penetration);
                }
                times.push(t.elapsed().as_secs_f64() / steps as f64 * 4e3);
                let up = aba.root_rot * DVec3::Y;
                stood &= up.y > 0.85 && aba.root_at.y > 0.7 * y0;
            }
            times.sort_by(f64::total_cmp);
            text += &format!(
                "| {bodies} | {substeps} | {} | {:.3} | {} | {:.2} |\n",
                Settings::default().iterations,
                times[1],
                if stood { "yes" } else { "no" },
                depth * 1e3
            );
        }
    }
    write("cost", &text);
}

/// The avian rig against `physcat::run` on 4 s of p-stand: the same cat on the same ground should stand
/// at the same height, so the ledge's avian numbers are the harness's.
#[test]
#[ignore = "a measurement"]
fn rig_matches_harness() {
    let mut s = scene("p-stand");
    s.seconds = 4.0;
    let a = avian::run(&s, gains(), &[harness::ground()], 0.0, Vec3::ZERO);
    let b = physcat::run(&s, gains(), true);
    let pelvis = |r: &[Record]| pelvis_y(r.last().expect("records"));
    let (pa, pb) = (
        pelvis(&a.telemetry.records),
        pelvis(&b.telemetry.expect("recorded").records),
    );
    write(
        "rig",
        &format!(
            "avian rig pelvis at 4 s {:.2} mm, physcat::run {:.2} mm",
            pa * 1e3,
            pb * 1e3
        ),
    );
    assert!((pa - pb).abs() < 1e-3, "{pa} vs {pb}");
}

/// Drop landings: the cat held by the stance law (no controller, no reflexes) falls 30–90 cm onto the
/// ground, its paws rigid or on the pad, at three step sizes. Each limb's peak vertical force in % of body
/// weight, beside Wang 2019's live cats (`landing.peak_vgrf_pct_bw_per_limb`). A rigid contact stops the
/// paw within one step, so its peak grows as the step shrinks; the pad's should not.
#[test]
#[ignore = "a measurement"]
fn landing() {
    let wang = &CatReference::get().landing["peak_vgrf_pct_bw_per_limb"];
    let mut text = String::from(
        "| bodies | drop (cm) | paws | step (ms) | fore / hind peak (%BW) | fore / hind peak of 10 ms means (%BW) | \
         Wang 2019 fore / hind | deepest pad (mm) | stood |\n|---|---|---|---|---|---|---|---|---|\n",
    );
    for (bodies, tree) in [(18, Tree::cat()), (31, Tree::anatomy31())] {
        for cm in [30, 50, 70, 90] {
            let reference = &wang[format!("{cm}cm")];
            for pad in [None, Some(Pad::cat())] {
                for per_frame in [2u32, 4, 8, 16, 32] {
                    let settings = Settings {
                        substeps: 1,
                        pad,
                        ..Settings::default()
                    };
                    let mut aba = harness::stance(
                        tree.clone(),
                        settings,
                        &gains(),
                        vec![harness::ground()],
                        Vec3::Y * cm as f32 / 100.0,
                    );
                    let weight = tree.links.iter().map(|l| l.mass).sum::<f64>() * settings.gravity;
                    let dt = 1.0 / PHYSICS_HZ / f64::from(per_frame);
                    let (mut fore, mut hind, mut deepest) = (0.0f64, 0.0f64, 0.0f64);
                    let mut forces = Vec::new();
                    for _ in 0..(1.5 / dt) as usize {
                        aba.step(dt);
                        let f = aba.paw_forces.map(|f| f.y / weight * 100.0);
                        fore = fore.max(f[0]).max(f[1]);
                        hind = hind.max(f[2]).max(f[3]);
                        deepest = deepest.max(aba.max_pad);
                        forces.push(f);
                    }
                    // A force plate's view: the peak of the 10 ms means [E: plates filtered near 100 Hz].
                    let window = (0.010 / dt).round() as usize;
                    let (mut fore10, mut hind10) = (0.0f64, 0.0f64);
                    for w in forces.windows(window) {
                        let mean =
                            |leg: usize| w.iter().map(|f| f[leg]).sum::<f64>() / window as f64;
                        fore10 = fore10.max(mean(0)).max(mean(1));
                        hind10 = hind10.max(mean(2)).max(mean(3));
                    }
                    let stood = (aba.root_rot * DVec3::Y).y > 0.85;
                    text += &format!(
                        "| {bodies} | {cm} | {} | {:.3} | {fore:.0} / {hind:.0} | {fore10:.0} / {hind10:.0} | {} / {} | {:.2} | {} |\n",
                        if pad.is_some() { "pad" } else { "rigid" },
                        dt * 1e3,
                        reference["fore"],
                        reference["hind"],
                        deepest * 1e3,
                        if stood { "yes" } else { "no" },
                    );
                }
            }
        }
    }
    write("landing", &text);
}

/// The limp drop: the cat held by the stance law at 0.3 m over a box edge (a 10 cm box turned 0.4 rad on
/// the ground), every hinge then only damped, so contacts and limits pile up on its light head, tail and
/// limb chains.
fn limp_drop(tree: Tree, settings: Settings) -> Aba {
    let obstacles = vec![
        harness::ground(),
        Obstacle::cuboid(
            DVec3::new(0.0, 0.05, -0.6),
            DVec3::new(1.0, 0.1, 1.0),
            DQuat::from_rotation_y(0.4),
        ),
    ];
    let mut aba = harness::stance(tree, settings, &gains(), obstacles, Vec3::Y * 0.3);
    for d in aba.drives.iter_mut().skip(1) {
        *d = Drive::Law {
            k: 0.0,
            c: 0.005,
            theta_eq: 0.0,
            group: None,
        };
    }
    aba
}

/// The solve's variants: stage 2's plain PGS, then limits warm-started, then the limits' block solve every
/// few sweeps.
fn solve_variants() -> Vec<(&'static str, Settings)> {
    let plain = Settings {
        warm_limits: false,
        limit_block_every: 0,
        ..Settings::default()
    };
    vec![
        ("PGS (stage 2)", plain),
        (
            "+ warm limits",
            Settings {
                warm_limits: true,
                ..plain
            },
        ),
        (
            "+ limit block every 5",
            Settings {
                limit_block_every: 5,
                ..Settings::default()
            },
        ),
        (
            "+ limit block every 3 (default)",
            Settings {
                limit_block_every: 3,
                ..Settings::default()
            },
        ),
        (
            "+ limit block every sweep",
            Settings {
                limit_block_every: 1,
                ..Settings::default()
            },
        ),
    ]
}

/// The median, 90th percentile and worst of `res`.
fn spread(res: &mut [f64]) -> (f64, f64, f64) {
    res.sort_by(f64::total_cmp);
    let n = res.len();
    (res[n / 2], res[n * 9 / 10], res[n - 1])
}

/// PGS sweeps against the constraint error left (`residual`, m/s or rad/s): standing (stance law, 1 s) and
/// the limp drop (the first 1.5 s, where contacts and limits pile up), at 18 and 31 bodies, for each of the
/// solve's variants. Each run follows its own trajectory. The median and worst residual of the substeps
/// with any rows, the mean sweeps and kept block solves per substep, and the cost.
#[test]
#[ignore = "a measurement"]
fn sweeps() {
    let mut text = String::from(
        "| bodies | scene | solve | sweeps at most | median residual | worst residual | mean sweeps | mean block solves | most rows | ms/frame |\n|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for (bodies, tree) in [(18, Tree::cat()), (31, Tree::anatomy31())] {
        for limp in [false, true] {
            for (name, variant) in solve_variants() {
                for iterations in [10, 20, 30, 60, 120] {
                    let settings = Settings {
                        iterations,
                        ..variant
                    };
                    let mut aba = if limp {
                        limp_drop(tree.clone(), settings)
                    } else {
                        harness::stance(
                            tree.clone(),
                            settings,
                            &gains(),
                            vec![harness::ground()],
                            Vec3::ZERO,
                        )
                    };
                    let (mut res, mut rows, mut sweeps, mut solves) =
                        (Vec::new(), 0, 0usize, 0usize);
                    let t = Instant::now();
                    let steps = (1.5 * PHYSICS_HZ) as usize;
                    for _ in 0..steps {
                        aba.step(1.0 / PHYSICS_HZ);
                        if aba.rows > 0 {
                            res.push(aba.residual);
                            rows = rows.max(aba.rows);
                            sweeps += aba.sweeps;
                            solves += aba.solves;
                        }
                    }
                    let ms = t.elapsed().as_secs_f64() / steps as f64 * 4e3;
                    let k = res.len().max(1) as f64;
                    let (median, _, worst) = spread(&mut res);
                    text += &format!(
                        "| {bodies} | {} | {name} | {iterations} | {median:.4} | {worst:.3} | {:.1} | {:.2} | {rows} | {ms:.3} |\n",
                        if limp { "limp drop" } else { "standing" },
                        sweeps as f64 / k,
                        solves as f64 / k,
                    );
                }
            }
        }
    }
    write("sweeps", &text);
}

/// The solve's variants on the same problems: the limp drop stepped by the default solve for 1.5 s, and at
/// each step every variant steps a copy of the cat once, at 30 sweeps at most. A run that follows its own
/// trajectory meets different pile-ups, so this is the fair comparison of residuals.
#[test]
#[ignore = "a measurement"]
fn same_problems() {
    let mut text = String::from(
        "| bodies | solve | median residual | 90th percentile | worst residual | mean sweeps | ms/frame |\n|---|---|---|---|---|---|---|\n",
    );
    for (bodies, tree) in [(18, Tree::cat()), (31, Tree::anatomy31())] {
        let variants = solve_variants();
        let mut aba = limp_drop(tree, Settings::default());
        let mut res = vec![Vec::new(); variants.len()];
        let mut sweeps = vec![0usize; variants.len()];
        let mut times = vec![0.0; variants.len()];
        let steps = (1.5 * PHYSICS_HZ) as usize;
        for _ in 0..steps {
            for (k, (_, settings)) in variants.iter().enumerate() {
                let mut copy = aba.clone();
                copy.settings = *settings;
                let t = Instant::now();
                copy.step(1.0 / PHYSICS_HZ);
                times[k] += t.elapsed().as_secs_f64();
                if copy.rows > 0 {
                    res[k].push(copy.residual);
                    sweeps[k] += copy.sweeps;
                }
            }
            aba.step(1.0 / PHYSICS_HZ);
        }
        for (k, (name, _)) in variants.iter().enumerate() {
            let n = res[k].len().max(1) as f64;
            let (median, p90, worst) = spread(&mut res[k]);
            text += &format!(
                "| {bodies} | {name} | {median:.4} | {p90:.4} | {worst:.3} | {:.1} | {:.3} |\n",
                sweeps[k] as f64 / n,
                times[k] / steps as f64 * 4e3
            );
        }
    }
    write("same-problems", &text);
}

#[test]
#[ignore = "debug"]
fn debug_sink() {
    for (bodies, tree) in [(18, Tree::cat()), (31, Tree::anatomy31())] {
        for (name, s) in solve_variants() {
            let mut aba = limp_drop(tree.clone(), s);
            let (mut deepest, mut at, mut moving) = (0.0f64, 0, 0.0f64);
            for k in 0..(6.0 * PHYSICS_HZ) as usize {
                aba.step(1.0 / PHYSICS_HZ);
                if aba.max_penetration > deepest {
                    deepest = aba.max_penetration;
                    at = k;
                }
                if k >= (5.0 * PHYSICS_HZ) as usize {
                    moving = moving.max(aba.energy().0);
                }
            }
            eprintln!(
                "{bodies} {name}: deepest {:.2} mm at step {at}, moving {:.2} mJ",
                deepest * 1e3,
                moving * 1e3
            );
        }
    }
}

#[test]
#[ignore = "debug"]
fn debug_sink2() {
    for (name, s) in [solve_variants()[0], solve_variants()[3]] {
        let mut aba = limp_drop(Tree::anatomy31(), s);
        for k in 0..75usize {
            aba.step(1.0 / PHYSICS_HZ);
            if k >= 70 {
                eprintln!(
                    "{name} step {k}: pen {:.2} mm residual {:.4} sweeps {} solves {} rows {} re {}",
                    aba.max_penetration * 1e3,
                    aba.residual,
                    aba.sweeps,
                    aba.solves,
                    aba.rows,
                    aba.researched
                );
            }
        }
    }
}
