//! A hinge motor holding a segment against gravity: each leg segment on its own, pinned to a fixed parent
//! with its centre of mass held level, its motor set as the harness sets it. Unlike the gate's shoulder pair
//! (a pure couple, no gravity), the joint's point constraint carries the weight here, as in the standing cat.

use std::time::Duration;

use avian3d::dynamics::solver::xpbd::joints::RevoluteJointSolverData;
use avian3d::prelude::*;
use bevy::app::PluginsState;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;

use super::body::BODY;
use super::{PHYSICS_HZ, SUBSTEPS, gains, muscle, substep};

/// What the held segment settled to, means over the last second.
struct Held {
    /// The motor's spring stiffness asked, and the stiffness delivered: its torque over the angle error, N·m/rad.
    asked: f32,
    delivered: f32,
    /// The motor's torque over what statics says the hinge must carry.
    carried: f32,
    /// RMS of the segment's angular velocity about the hinge, rad/s.
    rate: f32,
    /// Released `offset` from where it settles: how far it overshoots, as a share of the offset, and when it
    /// first comes within 2% of the offset to stay, s.
    overshoot: f32,
    settle_s: f32,
}

/// Segment `name` pinned at its hinge to a fixed parent, turned about the hinge until its centre of mass is
/// level with the pivot, its motor holding it there at the gains' stance stiffness and damping. It starts
/// `offset` rad further round, at rest.
fn hold(i: usize, carried: bool, offset: f32) -> Held {
    let seg = &BODY.segments[i];
    let hinge = seg.hinge.expect("a hinged segment");
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin::default(),
        bevy::mesh::MeshPlugin,
        PhysicsPlugins::default(),
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / PHYSICS_HZ,
    )))
    .insert_resource(Time::<Fixed>::from_hz(PHYSICS_HZ))
    .insert_resource(SubstepCount(SUBSTEPS));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    // The hinge is along x; turn the segment about it so its centre of mass lies along z, level.
    assert!(
        hinge.axis.abs_diff_eq(Vec3::X, 1e-6),
        "{}: a pitch hinge",
        seg.name
    );
    let d = seg.com - seg.origin;
    let target = d.z.atan2(d.y) - std::f32::consts::FRAC_PI_2;
    let rot = Quat::from_rotation_x(-target + offset);
    let g = gains();
    let st = muscle::strength(hinge.group);
    let k = g.stance_stiffness * 0.5 * (st.plus.tau_max + st.minus.tau_max);
    let c = k * g.stance_damping_s;
    let w = seg.inertia.inverse().mul_vec3(Vec3::X).dot(Vec3::X);
    let (frequency, damping_ratio) = muscle::motor_setting(k, c, w, substep());

    let world = app.world_mut();
    let parent = world.spawn((RigidBody::Static, Position(Vec3::ZERO))).id();
    let child = world
        .spawn((
            RigidBody::Dynamic,
            Position(Vec3::ZERO),
            Rotation(rot),
            Mass(seg.mass),
            AngularInertia::from_mat3_unchecked(seg.inertia),
            CenterOfMass(d),
            NoAutoMass,
            NoAutoAngularInertia,
            NoAutoCenterOfMass,
            SleepingDisabled,
            Transform::from_rotation(rot),
        ))
        .id();
    let joint = world
        .spawn(
            RevoluteJoint::new(parent, child)
                .with_hinge_axis(Vec3::X)
                .with_position_iterations(super::JOINT_ITERATIONS)
                .with_motor_carried(carried)
                .with_motor(
                    AngularMotor::new(MotorModel::SpringDamper {
                        frequency,
                        damping_ratio,
                    })
                    .with_target_position(-target)
                    .with_max_torque(1e6),
                ),
        )
        .id();

    let dt = 1.0 / PHYSICS_HZ as f32;
    let steps = 3 * PHYSICS_HZ as usize;
    let (mut error, mut torque, mut needed, mut rate_sq, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut path = Vec::with_capacity(steps);
    for step in 0..steps {
        app.update();
        let world = app.world();
        let r = world.get::<Rotation>(child).expect("child").0;
        let (axis, angle) = r.to_axis_angle();
        let theta = axis.x.signum() * angle;
        path.push(theta);
        if step < steps - PHYSICS_HZ as usize {
            continue;
        }
        let data = world
            .get::<RevoluteJointSolverData>(joint)
            .expect("solver data");
        error += -target - theta;
        torque += data.motor_lagrange().x * SUBSTEPS as f32 / (dt * dt);
        // The hinge must carry minus gravity's moment about the pivot.
        needed -= (r * d).cross(Vec3::NEG_Y * seg.mass * 9.81).x;
        rate_sq += world
            .get::<AngularVelocity>(child)
            .expect("child")
            .0
            .x
            .powi(2);
        n += 1.0;
    }
    let settled = path[path.len() - 1];
    let from = |theta: f32| (theta - settled) / offset;
    let overshoot = path.iter().map(|t| -from(*t)).fold(0.0, f32::max);
    let settle_s = path
        .iter()
        .rposition(|t| from(*t).abs() > 0.02)
        .map_or(0.0, |k| (k + 1) as f32 * dt);
    Held {
        overshoot,
        settle_s,
        asked: k,
        delivered: torque / error,
        carried: torque / needed,
        rate: (rate_sq / n).sqrt(),
    }
}

/// Every pitch hinge on the legs' left side, both girdles.
fn pitch_segments() -> impl Iterator<Item = usize> {
    BODY.legs.iter().flatten().copied().filter(|i| {
        let seg = &BODY.segments[*i];
        seg.name.ends_with("_l") && seg.hinge.is_some_and(|h| h.axis.abs_diff_eq(Vec3::X, 1e-6))
    })
}

/// Released from 0.1 rad, the offset the release measures from.
const OFFSET: f32 = 0.1;

/// The stiffness each segment's motor delivers held level under gravity, and its release from `OFFSET`:
/// upstream's motor against the carried one.
#[test]
#[ignore = "a measurement"]
fn held_stiffness() {
    println!(
        "| segment | k asked (N·m/rad) | motor | delivered / asked stiffness | motor torque / statics | rms rate (rad/s) | overshoot | settles in (s) |\n|---|---|---|---|---|---|---|---|"
    );
    for i in pitch_segments() {
        for carried in [false, true] {
            let h = hold(i, carried, OFFSET);
            println!(
                "| {} | {:.2} | {} | {:.3} | {:.3} | {:.4} | {:.3} | {:.3} |",
                BODY.segments[i].name,
                h.asked,
                if carried { "carried" } else { "upstream" },
                h.delivered / h.asked,
                h.carried,
                h.rate,
                h.overshoot,
                h.settle_s
            );
        }
    }
}

/// A carried motor holds a leg segment against gravity at its asked stiffness, and settles from a release
/// as upstream's does (no more overshoot, no slower). The gate's shoulder pair, a couple with no gravity,
/// cannot see the difference.
#[test]
fn carried_motor_holds_its_stiffness() {
    for i in pitch_segments() {
        let name = BODY.segments[i].name;
        let (up, carried) = (hold(i, false, OFFSET), hold(i, true, OFFSET));
        let ratio = carried.delivered / carried.asked;
        assert!((ratio - 1.0).abs() < 0.02, "{name}: delivers {ratio} of k");
        assert!(
            (carried.carried - 1.0).abs() < 0.01,
            "{name}: carries {}",
            carried.carried
        );
        assert!(
            carried.rate < 1e-3,
            "{name}: still turning at {} rad/s",
            carried.rate
        );
        assert!(
            carried.overshoot <= up.overshoot + 0.02,
            "{name}: overshoots {} against upstream's {}",
            carried.overshoot,
            up.overshoot
        );
        assert!(
            carried.settle_s <= up.settle_s + 0.05,
            "{name}: settles in {} s against upstream's {} s",
            carried.settle_s,
            up.settle_s
        );
    }
}
