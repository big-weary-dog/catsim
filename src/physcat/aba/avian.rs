//! avian as physcat uses it, on layouts the harness cannot make: `physcat::run`'s app and `spawn` (private
//! in `mod.rs`), with any boxes for ground, stepped from here. The standard scenes run on `physcat::run`
//! itself; this rig is for the ledge, and its free-tumbling and shoulder-pair cases.

use std::time::{Duration, Instant};

use avian3d::prelude::*;
use bevy::app::PluginsState;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;

use super::harness::{BoxGround, Step, bones};
use super::solver::Aabb;
use crate::analysis::metrics::UPRIGHT_DEG;
use crate::physcat::body::{BODY, FRONT, REAR};
use crate::physcat::control::{self, Controller, Gains, SegmentState, Sensed};
use crate::physcat::muscle;
use crate::physcat::{
    DROP_M, FRICTION, JOINT_ITERATIONS, Layer, PHYSICS_HZ, SUBSTEPS, Scene, inverse_inertia,
    substep,
};
use crate::telemetry::record::{
    BodyRecord, LastPaws, Record, RecordKind, SCHEMA_VERSION, Telemetry,
};

/// The harness's soft angle-limit compliance (`LIMIT_COMPLIANCE`, private in `mod.rs`).
const LIMIT_COMPLIANCE: f32 = 1e-3;

/// A headless avian app at physcat's rate and substeps.
pub fn app(gravity: f32, substeps: u32, hz: f64) -> App {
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
    .insert_resource(Gravity(Vec3::NEG_Y * gravity));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    app
}

/// The cat as the harness spawns it, at the poses `pose` (by segment) and velocities `vel`, with or
/// without paw colliders and angle limits. Returns the segment, hinge and paw entities.
pub struct Cat {
    pub bodies: Vec<Entity>,
    pub joints: Vec<Option<Entity>>,
    pub paws: [Entity; 4],
}

pub fn spawn_cat(
    world: &mut World,
    pose: &[(Vec3, Quat)],
    vel: Option<&[SegmentState]>,
    colliders: bool,
    limits: bool,
) -> Cat {
    let body = &*BODY;
    let cat = CollisionLayers::new(Layer::Cat, Layer::Ground);
    let mut bodies = Vec::new();
    let mut paws = [Entity::PLACEHOLDER; 4];
    let mut joints = vec![None; body.segments.len()];
    for (i, (seg, (at, rot))) in body.segments.iter().zip(pose).enumerate() {
        let mut e = world.spawn((
            RigidBody::Dynamic,
            Position(*at),
            Rotation(*rot),
            Mass(seg.mass),
            AngularInertia::from_mat3_unchecked(seg.inertia),
            CenterOfMass(seg.com - seg.origin),
            NoAutoMass,
            NoAutoAngularInertia,
            NoAutoCenterOfMass,
            SleepingDisabled,
            Transform::from_translation(*at).with_rotation(*rot),
        ));
        if let Some(v) = vel {
            e.insert((LinearVelocity(v[i].vel), AngularVelocity(v[i].ang)));
        }
        bodies.push(e.id());
    }
    for (i, seg) in body.segments.iter().enumerate() {
        let e = bodies[i];
        if colliders {
            if let Some((c, r)) = seg.paw {
                paws[seg.leg.expect("a paw is on a leg")] = world
                    .spawn((
                        Collider::sphere(r),
                        ColliderDensity(0.0),
                        Friction::new(FRICTION),
                        cat,
                        Transform::from_translation(c - seg.origin),
                        ChildOf(e),
                    ))
                    .id();
            }
            if i == REAR || i == FRONT {
                let link = &super::model::Tree::cat().links[i];
                let (a, b, r) = link.capsule.expect("trunk capsule");
                world.spawn((
                    Collider::capsule_endpoints(
                        r as f32,
                        (a - link.origin).as_vec3(),
                        (b - link.origin).as_vec3(),
                    ),
                    ColliderDensity(0.0),
                    cat,
                    Transform::IDENTITY,
                    ChildOf(e),
                ));
            }
        }
        if let (Some(h), Some(p)) = (seg.hinge, seg.parent) {
            let mut joint = RevoluteJoint::new(bodies[p], e)
                .with_local_anchor1(seg.origin - body.segments[p].origin)
                .with_local_anchor2(Vec3::ZERO)
                .with_hinge_axis(h.axis)
                .with_position_iterations(JOINT_ITERATIONS)
                .with_motor(AngularMotor::new(MotorModel::DEFAULT).with_max_torque(0.0));
            if limits {
                joint = joint
                    .with_angle_limits(h.lo, h.hi)
                    .with_limit_compliance(LIMIT_COMPLIANCE);
            }
            joints[i] = Some(world.spawn(joint).id());
        }
    }
    Cat {
        bodies,
        joints,
        paws,
    }
}

pub fn spawn_box(world: &mut World, b: &Aabb) -> Entity {
    let size = (b.max - b.min).as_vec3();
    world
        .spawn((
            RigidBody::Kinematic,
            Collider::cuboid(size.x, size.y, size.z),
            Position(((b.min + b.max) / 2.0).as_vec3()),
            Friction::new(FRICTION),
            CollisionLayers::new(Layer::Ground, Layer::Cat),
        ))
        .id()
}

pub fn states(world: &World, bodies: &[Entity]) -> Vec<SegmentState> {
    bodies
        .iter()
        .map(|e| SegmentState {
            pos: world.get::<Position>(*e).expect("body").0,
            rot: world.get::<Rotation>(*e).expect("body").0,
            vel: world.get::<LinearVelocity>(*e).expect("body").0,
            ang: world.get::<AngularVelocity>(*e).expect("body").0,
        })
        .collect()
}

/// The standing pose facing `yaw`, lowest paw `DROP_M` over `floor`, moved by `offset` (the harness's
/// `spawn`).
pub fn standing_pose(yaw: f32, floor: f32, offset: Vec3) -> Vec<(Vec3, Quat)> {
    let body = &*BODY;
    let turn = Quat::from_rotation_y(yaw);
    let lowest = body
        .standing_paws()
        .iter()
        .zip(&body.legs)
        .map(|(c, segs)| {
            c.y - body.segments[*segs.last().expect("a leg")]
                .paw
                .expect("paw")
                .1
        })
        .fold(f32::INFINITY, f32::min);
    let lift = Vec3::Y * (floor + DROP_M - lowest) + offset;
    body.pose(&body.standing_angles())
        .into_iter()
        .map(|(at, rot)| (turn * at + lift, turn * rot))
        .collect()
}

/// A run on this rig.
pub struct AvianRun {
    pub telemetry: Telemetry,
    pub fell_at: Option<f32>,
    pub step_seconds: f64,
    pub log: Vec<Step>,
}

/// `scene` (pushes only) on `boxes`, as `physcat::run` does it.
pub fn run(scene: &Scene, gains: Gains, boxes: &[Aabb], floor: f32, offset: Vec3) -> AvianRun {
    let body = &*BODY;
    let mut app = app(9.81, SUBSTEPS, PHYSICS_HZ);
    let world = app.world_mut();
    let grounds: Vec<Entity> = boxes.iter().map(|b| spawn_box(world, b)).collect();
    let cat = spawn_cat(
        world,
        &standing_pose(scene.yaw, floor, offset),
        None,
        true,
        true,
    );
    let standing_height = {
        let lowest: Vec<f32> = body
            .standing_paws()
            .iter()
            .zip(&body.legs)
            .map(|(c, segs)| {
                c.y - body.segments[*segs.last().expect("a leg")]
                    .paw
                    .expect("paw")
                    .1
            })
            .collect();
        body.com().y - lowest.iter().sum::<f32>() / 4.0
    };
    let mut controller = Controller::new(gains, standing_height);
    let dt = 1.0 / PHYSICS_HZ as f32;
    let steps = (f64::from(scene.seconds) * PHYSICS_HZ).round() as usize;
    let weight = body.total_mass * 9.81;
    let mut load = [0.0f32; 4];
    let mut telemetry = Telemetry {
        version: SCHEMA_VERSION,
        scene: format!("{}-avian", scene.name),
        course: "physcat".into(),
        render_hz: PHYSICS_HZ as f32,
        fixed_hz: PHYSICS_HZ as f32,
        records: Vec::new(),
    };
    let mut last: LastPaws = None;
    let mut fell_at = None;
    let mut log = Vec::with_capacity(steps);
    let start = Instant::now();
    for step in 0..steps {
        let t = step as f32 / PHYSICS_HZ as f32;
        let world = app.world_mut();
        for (at, p) in &scene.perturbations {
            if let crate::physcat::Perturbation::Push(dv) = p
                && t <= *at
                && *at < t + dt
            {
                for half in [REAR, FRONT] {
                    world
                        .get_mut::<LinearVelocity>(cat.bodies[half])
                        .expect("body")
                        .0 += *dv;
                }
            }
        }
        let s = states(world, &cat.bodies);
        let commands = controller.step(
            &Sensed {
                segments: s.clone(),
                load,
            },
            scene.intent(t),
        );
        for (i, cmd) in commands.iter().enumerate() {
            let (Some(cmd), Some(hinge), Some(parent), Some(e)) = (
                cmd,
                body.segments[i].hinge,
                body.segments[i].parent,
                cat.joints[i],
            ) else {
                continue;
            };
            let (theta, rate) = control::hinge_angle(body, &s, i);
            let axis = s[parent].rot * hinge.axis;
            let w_sum = inverse_inertia(parent, &s, axis) + inverse_inertia(i, &s, axis);
            let (frequency, damping_ratio) = muscle::motor_setting(cmd.k, cmd.c, w_sum, substep());
            let tau = muscle::torque(*cmd, theta, rate);
            let cap = muscle::cap(hinge.group, tau, theta, rate);
            world.get_mut::<RevoluteJoint>(e).expect("joint").motor =
                AngularMotor::new(MotorModel::SpringDamper {
                    frequency,
                    damping_ratio,
                })
                .with_target_position(cmd.theta_eq)
                .with_max_torque(cap.max(1e-6));
        }
        app.update();
        let world = app.world_mut();
        let graph = world.resource::<ContactGraph>();
        let mut grf = [Vec3::ZERO; 4];
        for leg in 0..4 {
            // The harness's `measure`: normal and tangent impulses of the last substep, on the paw.
            for g in &grounds {
                let Some((_, pair)) = graph.get(cat.paws[leg], *g) else {
                    continue;
                };
                if !pair.is_touching() {
                    continue;
                }
                let on_second: Vec3 = pair
                    .manifolds
                    .iter()
                    .flat_map(|m| {
                        m.points
                            .iter()
                            .map(|p| m.normal * p.warm_start_normal_impulse + p.tangent_impulse)
                    })
                    .sum();
                let sign = if pair.collider2 == cat.paws[leg] {
                    1.0
                } else {
                    -1.0
                };
                grf[leg] += on_second * sign / substep();
            }
            load[leg] = grounds
                .iter()
                .filter_map(|g| graph.get(cat.paws[leg], *g).map(|(_, pair)| pair))
                .filter(|pair| pair.is_touching())
                .map(|pair| {
                    pair.manifolds
                        .iter()
                        .flat_map(|m| &m.points)
                        .map(|p| p.warm_start_normal_impulse)
                        .sum::<f32>()
                })
                .sum::<f32>()
                / substep()
                / weight;
        }
        let t = (step + 1) as f32 / PHYSICS_HZ as f32;
        let s = states(world, &cat.bodies);
        let tipped = [REAR, FRONT]
            .iter()
            .any(|i| (s[*i].rot * Vec3::Y).y < UPRIGHT_DEG.to_radians().cos());
        if (tipped || s[REAR].pos.y < floor - 0.5) && fell_at.is_none() {
            fell_at = Some(t);
        }
        let (bones, root) = bones(&s);
        let mut record = Record::from_bones(
            RecordKind::Fixed,
            t,
            &bones,
            root,
            Some(BodyRecord {
                position: s[REAR].pos,
                rotation: s[REAR].rot,
                velocity: s[REAR].vel,
            }),
            &BoxGround(boxes),
            &mut last,
        );
        record.state = "Physcat".into();
        telemetry.records.push(record);
        log.push(Step {
            segments: s,
            commands,
            grf,
        });
    }
    AvianRun {
        telemetry,
        fell_at,
        step_seconds: start.elapsed().as_secs_f64() / steps as f64,
        log,
    }
}
