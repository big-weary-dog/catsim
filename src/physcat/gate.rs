//! G1, stand and recover (design §8), and the hinge motor's physics.

use std::sync::OnceLock;
use std::time::Duration;

use avian3d::prelude::*;
use bevy::app::PluginsState;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;

use super::body::BODY;
use super::control::{SegmentState, hinge_angle};
use super::{Run, gains, muscle, run, scene};
use crate::analysis::metrics::{footfalls, slips};
use crate::analysis::run::Slot;
use crate::reference::CatReference;
use crate::telemetry::record::{Record, RecordKind};

/// Harness-only measures (design §8).
const MAX_JOINT_GAP_M: f32 = 0.001;
const HEIGHT_BACK_M: f32 = 0.01;
const HEIGHT_BACK_S: f32 = 2.0;
/// The standing window: the 10 s before the first push.
const STANDING_S: f32 = 10.0;

fn stand() -> &'static Run {
    static RUN: OnceLock<Run> = OnceLock::new();
    RUN.get_or_init(|| {
        let _slot = Slot::take();
        run(&scene("p-stand"), gains(), true)
    })
}

fn fixed(run: &Run) -> Vec<&Record> {
    run.telemetry
        .as_ref()
        .expect("recorded")
        .records
        .iter()
        .filter(|r| r.kind == RecordKind::Fixed)
        .collect()
}

fn pelvis_y(r: &Record) -> f32 {
    r.bones["pelvis"].at.y
}

#[test]
fn g1_stands_and_recovers() {
    let run = stand();
    let records = fixed(run);
    let pushes = scene("p-stand").pushes;
    // The standing height: the pelvis over the last second before the first push.
    let settled: Vec<f32> = records
        .iter()
        .filter(|r| (STANDING_S - 1.0..STANDING_S).contains(&r.t))
        .map(|r| pelvis_y(r))
        .collect();
    let standing = settled.iter().sum::<f32>() / settled.len() as f32;
    let window: Vec<&Record> = records
        .iter()
        .copied()
        .filter(|r| r.t < STANDING_S)
        .collect();
    let slip = slips(&window, &footfalls(&window))
        .into_iter()
        .fold(0.0, f64::max);
    let band = CatReference::get().check("foot_slip_stance");
    let back: Vec<Option<f32>> = pushes
        .iter()
        .map(|(at, _)| {
            // The last time after the push the pelvis is off standing height, within the scene.
            let after: Vec<&&Record> = records.iter().filter(|r| r.t > *at).collect();
            let last_off = after
                .iter()
                .rev()
                .find(|r| (pelvis_y(r) - standing).abs() > HEIGHT_BACK_M)
                .map_or(*at, |r| r.t);
            (last_off < records.last().expect("records").t - 0.5).then_some(last_off - at)
        })
        .collect();
    eprintln!(
        "p-stand: fell {:?}, slip {slip:.4} m (band {}–{}), standing pelvis {standing:.3} m, back after pushes {back:?} s, \
         joint gap {:.2} mm, {:.3} ms per step",
        run.fell_at,
        band.min,
        band.max,
        run.max_joint_gap * 1e3,
        run.step_seconds * 1e3
    );
    assert_eq!(run.fell_at, None, "fell");
    assert!(
        !super::fell(&run.telemetry.as_ref().unwrap().records),
        "a trunk half tipped"
    );
    assert!(
        (band.min..=band.max).contains(&slip),
        "foot_slip_stance {slip} outside {}–{}",
        band.min,
        band.max
    );
    for (b, (at, _)) in back.iter().zip(&pushes) {
        let b = b.unwrap_or_else(|| panic!("pelvis height not back after the push at {at} s"));
        assert!(
            b <= HEIGHT_BACK_S,
            "pelvis height back {b} s after the push at {at} s"
        );
    }
    assert!(
        run.max_joint_gap < MAX_JOINT_GAP_M,
        "joint gap {} m",
        run.max_joint_gap
    );
    assert!(gains().stand_condition_holds());
}

#[test]
fn g1_rerun_is_byte_identical() {
    let first = serde_json::to_string(stand().telemetry.as_ref().unwrap()).unwrap();
    let again = {
        let _slot = Slot::take();
        run(&scene("p-stand"), gains(), true)
    };
    let second = serde_json::to_string(again.telemetry.as_ref().unwrap()).unwrap();
    assert!(first == second, "p-stand differs between runs");
}

/// Two bodies on one hinge in zero gravity: the left shoulder (fore carrier and humerus), its motor set
/// as the harness sets it. Returns the hinge angle at each sample.
#[allow(clippy::too_many_arguments)]
fn shoulder_pair(
    k: f32,
    c: f32,
    target: f32,
    torque: f32,
    spin: f32,
    hz: f64,
    substeps: u32,
    steps: usize,
    setting: fn(f32, f32, f32, f32) -> (f32, f32),
) -> Vec<f32> {
    let parent = BODY.index("fore_carrier_l");
    let child = BODY.index("humerus_l");
    let hinge = BODY.segments[child].hinge.unwrap();
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin::default(),
        bevy::mesh::MeshPlugin,
        PhysicsPlugins::default(),
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / hz,
    )))
    .insert_resource(Time::<Fixed>::from_hz(hz))
    .insert_resource(SubstepCount(substeps))
    .insert_resource(Gravity(Vec3::ZERO));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let h = (1.0 / (hz * f64::from(substeps))) as f32;
    let axis = hinge.axis;
    let spawn = |world: &mut World, i: usize, t: f32, w: f32| {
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
                AngularVelocity(axis * w),
                Transform::from_translation(seg.origin),
            ))
            .id()
    };
    let w_sum = BODY.segments[parent]
        .inertia
        .inverse()
        .mul_vec3(axis)
        .dot(axis)
        + BODY.segments[child]
            .inertia
            .inverse()
            .mul_vec3(axis)
            .dot(axis);
    let (frequency, damping_ratio) = setting(k, c, w_sum, h);
    let world = app.world_mut();
    let a = spawn(world, parent, -torque, 0.0);
    let b = spawn(world, child, torque, spin);
    world.spawn(
        RevoluteJoint::new(a, b)
            .with_local_anchor1(BODY.segments[child].origin - BODY.segments[parent].origin)
            .with_local_anchor2(Vec3::ZERO)
            .with_hinge_axis(axis)
            .with_motor(
                AngularMotor::new(MotorModel::SpringDamper {
                    frequency,
                    damping_ratio,
                })
                .with_target_position(target)
                .with_max_torque(1e6),
            ),
    );
    let mut out = Vec::new();
    for _ in 0..steps {
        app.update();
        let mut s: Vec<SegmentState> = BODY
            .segments
            .iter()
            .map(|seg| SegmentState {
                pos: seg.origin,
                ..default()
            })
            .collect();
        for (i, e) in [(parent, a), (child, b)] {
            let w = app.world();
            s[i] = SegmentState {
                pos: w.get::<Position>(e).unwrap().0,
                rot: w.get::<Rotation>(e).unwrap().0,
                vel: w.get::<LinearVelocity>(e).unwrap().0,
                ang: w.get::<AngularVelocity>(e).unwrap().0,
            };
        }
        out.push(hinge_angle(&BODY, &s, child).0);
    }
    out
}

/// Design §5: the compensated motor is a spring of stiffness k (statically, within 5%) and a damper whose
/// ratio matches c (within 10%), at the gains' stiffest hinge setting on the substep the harness uses.
#[test]
fn motor_stiffness_is_physical() {
    let g = gains();
    let st = muscle::strength(muscle::Group::Shoulder);
    let stiff = g.stance_stiffness.max(g.swing_stiffness);
    let k = stiff * 0.5 * (st.plus.tau_max + st.minus.tau_max);
    let c = k * g.stance_damping_s.max(g.swing_damping_s);
    let hz = super::PHYSICS_HZ;

    // Static: a torque pair T holds the hinge at T/k; a target alone moves it there, the same sign.
    let torque = 0.1 * k;
    let held = *shoulder_pair(
        k,
        c,
        0.0,
        torque,
        0.0,
        hz,
        super::SUBSTEPS,
        480,
        muscle::motor_setting,
    )
    .last()
    .unwrap();
    assert!(
        (held - torque / k).abs() < 0.05 * torque / k,
        "held at {held}, want {}",
        torque / k
    );
    let moved = *shoulder_pair(
        k,
        c,
        0.1,
        0.0,
        0.0,
        hz,
        super::SUBSTEPS,
        480,
        muscle::motor_setting,
    )
    .last()
    .unwrap();
    assert!((moved - 0.1).abs() < 0.005, "target 0.1 reached {moved}");

    // Dynamic: free decay from a spin, one substep per step at the same substep. A linear second-order
    // fit gives ω² = k/I and c/I, so the damping is c_fit = (c/I)·k/ω².
    let rate = hz * f64::from(super::SUBSTEPS);
    let theta = shoulder_pair(k, c, 0.0, 0.0, 2.0, rate, 1, 300, muscle::motor_setting);
    let (omega, c_over_i) = fit(&theta, rate);
    let c_fit = c_over_i * f64::from(k) / (omega * omega);
    eprintln!("motor: k {k:.3}, c {c:.5}, ω {omega:.1} rad/s, c fitted {c_fit:.5}, held {held:.4}");
    assert!(
        (c_fit / f64::from(c) - 1.0).abs() < 0.1,
        "damping {c_fit}, want {c}"
    );
}

/// Fits θ[n+1] = a·θ[n] + b·θ[n−1] (exact for a sampled linear second-order system) and maps its poles
/// to continuous time: returns ω and the damping rate c/I (= −(s₁ + s₂)).
fn fit(theta: &[f32], rate: f64) -> (f64, f64) {
    let theta: Vec<f64> = theta.iter().map(|t| f64::from(*t)).collect();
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
        let re = r.ln() / dt;
        let im = arg / dt;
        re * re + im * im
    };
    (prod_s.sqrt(), -sum_s)
}
