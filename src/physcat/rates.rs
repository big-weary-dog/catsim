//! Hinge rates at rest (design §9.1): the left shoulder chain on its own, at the stance motor setting, so the
//! gate and the optimiser's precondition measure it the same way.

use std::time::Duration;

use avian3d::prelude::*;
use bevy::app::PluginsState;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;

use super::body::BODY;
use super::control::{Gains, SegmentState, hinge_angle};
use super::{JOINT_ITERATIONS, PHYSICS_HZ, SUBSTEPS, muscle};

/// The rms hinge rate at rest that counts as quiet, rad/s.
pub const QUIET_RAD_S: f32 = 0.01;

/// Whether, at `g`'s stance setting, the shipped passes keep each hinge's reported rate and its angle's
/// finite difference under `QUIET_RAD_S`, at `SUBSTEPS` and one more.
pub fn hinge_rates_are_quiet(g: &Gains) -> Result<(), String> {
    for substeps in [SUBSTEPS, SUBSTEPS + 1] {
        let shipped = shoulder_chain(substeps, JOINT_ITERATIONS, g);
        if shipped
            .iter()
            .any(|&(r, fd)| r >= QUIET_RAD_S || fd >= QUIET_RAD_S)
        {
            return Err(format!(
                "{substeps} substeps, (reported, finite-difference) rms rad/s for carrier, humerus, \
                 forearm: {shipped:?}"
            ));
        }
    }
    Ok(())
}

/// The left shoulder chain hanging from a static scapula: the fore carrier (ab/adduction) and the humerus
/// (flexion) both hinged at the shoulder, the forearm at the elbow, each motor at the stance setting holding
/// rest under gravity, its hinge solved in `iterations` passes per substep. Returns, per hinge (carrier,
/// humerus, forearm), the rms over the third second of the hinge rate avian reports and of the angle's
/// finite difference over each step, rad/s.
pub fn shoulder_chain(substeps: u32, iterations: usize, g: &Gains) -> [(f32, f32); 3] {
    let hz = PHYSICS_HZ;
    let idx = ["scapula_l", "fore_carrier_l", "humerus_l", "forearm_l"].map(|n| BODY.index(n));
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
    .insert_resource(SubstepCount(substeps));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let h = (1.0 / (hz * f64::from(substeps))) as f32;
    let world = app.world_mut();
    let ents: Vec<Entity> = idx
        .iter()
        .enumerate()
        .map(|(n, &i)| {
            let seg = &BODY.segments[i];
            let body = if n == 0 {
                RigidBody::Static
            } else {
                RigidBody::Dynamic
            };
            world
                .spawn((
                    body,
                    Position(seg.origin),
                    Mass(seg.mass),
                    AngularInertia::from_mat3_unchecked(seg.inertia),
                    CenterOfMass(seg.com - seg.origin),
                    NoAutoMass,
                    NoAutoAngularInertia,
                    NoAutoCenterOfMass,
                    SleepingDisabled,
                    Transform::from_translation(seg.origin),
                ))
                .id()
        })
        .collect();
    let inv = |i: usize, axis: Vec3| BODY.segments[i].inertia.inverse().mul_vec3(axis).dot(axis);
    for n in 1..idx.len() {
        let (p, c) = (idx[n - 1], idx[n]);
        let hinge = BODY.segments[c].hinge.expect("leg hinge");
        let st = muscle::strength(hinge.group);
        let k = g.stance_stiffness * 0.5 * (st.plus.tau_max + st.minus.tau_max);
        let w_sum = if n == 1 { 0.0 } else { inv(p, hinge.axis) } + inv(c, hinge.axis);
        let (frequency, damping_ratio) = muscle::motor_setting(k, k * g.stance_damping_s, w_sum, h);
        world.spawn(
            RevoluteJoint::new(ents[n - 1], ents[n])
                .with_local_anchor1(BODY.segments[c].origin - BODY.segments[p].origin)
                .with_local_anchor2(Vec3::ZERO)
                .with_hinge_axis(hinge.axis)
                .with_angle_limits(hinge.lo, hinge.hi)
                .with_position_iterations(iterations)
                .with_motor(
                    AngularMotor::new(MotorModel::SpringDamper {
                        frequency,
                        damping_ratio,
                    })
                    .with_max_torque(st.plus.tau_max.max(st.minus.tau_max)),
                ),
        );
    }
    let steps = 3 * hz as usize;
    let from = steps - hz as usize;
    let mut sums = [(0.0f32, 0.0f32); 3];
    let mut last = [0.0f32; 3];
    for step in 0..steps {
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
        for (&i, &e) in idx.iter().zip(&ents) {
            s[i] = SegmentState {
                pos: w.get::<Position>(e).expect("position").0,
                rot: w.get::<Rotation>(e).expect("rotation").0,
                vel: w.get::<LinearVelocity>(e).expect("velocity").0,
                ang: w.get::<AngularVelocity>(e).expect("angular velocity").0,
            };
        }
        for (j, &i) in idx[1..].iter().enumerate() {
            let (angle, rate) = hinge_angle(&BODY, &s, i);
            if step >= from {
                let fd = (angle - last[j]) * hz as f32;
                sums[j].0 += rate * rate;
                sums[j].1 += fd * fd;
            }
            last[j] = angle;
        }
    }
    let n = (steps - from) as f32;
    sums.map(|(a, b)| ((a / n).sqrt(), (b / n).sqrt()))
}
