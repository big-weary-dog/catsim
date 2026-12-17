//! avian3d 0.8 (catsim's patched copy, `vendor/avian3d/PATCH.md`) as physcat uses it: maximal coordinates,
//! one dynamic body per segment, XPBD revolute joints with soft angle limits and spring-damper motors,
//! repeated `position_iterations` times per substep, in a headless app stepped one physics step per
//! update (physcat `run`).

use std::time::Duration;

use avian3d::prelude::*;
use bevy::app::PluginsState;
use bevy::math::{Quat, Vec3};
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;

use crate::model::{self, Seg};
use crate::{CONTROL_HZ, FRICTION, Sim};

/// physcat's angle limit compliance, rad/(N·m) (`LIMIT_COMPLIANCE`, [E]).
const LIMIT_COMPLIANCE: f32 = 1e-3;

#[derive(PhysicsLayer, Clone, Copy, Debug, Default)]
enum Layer {
    #[default]
    Ground,
    Cat,
}

/// The same app with nothing in it but the ground: the cost of stepping avian's schedule, ms per frame
/// (the quietest of `repeats` runs of `frames` frames).
pub fn empty_ms_per_frame(substeps: u32, frames: usize, repeats: usize) -> f64 {
    (0..repeats)
        .map(|_| {
            let mut sim = Avian::new(&[], substeps, 1);
            let clock = std::time::Instant::now();
            for _ in 0..frames * crate::STEPS_PER_FRAME {
                sim.app.update();
            }
            clock.elapsed().as_secs_f64() * 1e3 / frames as f64
        })
        .fold(f64::INFINITY, f64::min)
}

pub struct Avian {
    app: App,
    segs: Vec<Seg>,
    bodies: Vec<Entity>,
    joints: Vec<Option<Entity>>,
    /// Per hinge: the avian `SpringDamper` (frequency, damping ratio) for its k and c.
    settings: Vec<(f32, f32)>,
}

impl Avian {
    pub fn new(segs: &[Seg], substeps: u32, iterations: usize) -> Self {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            AssetPlugin::default(),
            bevy::mesh::MeshPlugin,
            PhysicsPlugins::default(),
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / CONTROL_HZ,
        )))
        .insert_resource(Time::<Fixed>::from_hz(CONTROL_HZ))
        .insert_resource(SubstepCount(substeps));
        while app.plugins_state() == PluginsState::Adding {
            bevy::tasks::tick_global_task_pools_on_main_thread();
        }
        app.finish();
        app.cleanup();

        let world = app.world_mut();
        world.spawn((
            RigidBody::Static,
            Collider::cuboid(100.0, 1.0, 100.0),
            Position(Vec3::new(0.0, -0.5, 0.0)),
            Friction::new(FRICTION),
            CollisionLayers::new(Layer::Ground, Layer::Cat),
        ));
        let cat = CollisionLayers::new(Layer::Cat, Layer::Ground);
        let start = model::start(segs);
        let mut bodies = Vec::new();
        for (s, (at, rot)) in segs.iter().zip(&start) {
            let e = world
                .spawn((
                    RigidBody::Dynamic,
                    Position(*at),
                    Rotation(*rot),
                    Mass(s.mass),
                    AngularInertia::from_mat3_unchecked(s.inertia),
                    CenterOfMass(s.com_local()),
                    NoAutoMass,
                    NoAutoAngularInertia,
                    NoAutoCenterOfMass,
                    SleepingDisabled,
                    Transform::from_translation(*at).with_rotation(*rot),
                ))
                .id();
            if let Some((c, r)) = s.paw {
                world.spawn((
                    Collider::sphere(r),
                    ColliderDensity(0.0),
                    Friction::new(FRICTION),
                    cat,
                    Transform::from_translation(c - s.origin),
                    ChildOf(e),
                ));
            }
            bodies.push(e);
        }
        let h = (1.0 / (CONTROL_HZ * f64::from(substeps))) as f32;
        let mut joints = vec![None; segs.len()];
        let mut settings = vec![(0.0, 0.0); segs.len()];
        for (i, s) in segs.iter().enumerate() {
            let Some(p) = s.parent else { continue };
            // physcat `muscle::motor_setting`, on the rest inertias (the rest frames are the root's).
            let w_sum = s.axis.dot(s.inertia.inverse() * s.axis)
                + s.axis.dot(segs[p].inertia.inverse() * s.axis);
            let extra = s.c - s.k * h;
            assert!(extra >= 0.0, "{}: damping under the solver's own", s.name);
            let omega = (s.k * w_sum).sqrt();
            settings[i] = (
                omega / std::f32::consts::TAU,
                extra * (w_sum / s.k).sqrt() / 2.0,
            );
            let joint = RevoluteJoint::new(bodies[p], bodies[i])
                .with_local_anchor1(s.origin - segs[p].origin)
                .with_local_anchor2(Vec3::ZERO)
                .with_hinge_axis(s.axis)
                .with_angle_limits(s.lo, s.hi)
                .with_limit_compliance(LIMIT_COMPLIANCE)
                .with_position_iterations(iterations);
            joints[i] = Some(world.spawn(joint).id());
        }
        let mut sim = Self {
            app,
            segs: segs.to_vec(),
            bodies,
            joints,
            settings,
        };
        if !segs.is_empty() {
            sim.set_motors(0.0);
        }
        sim
    }

    fn set_motors(&mut self, t: f32) {
        for (i, e) in self.joints.iter().enumerate() {
            let Some(e) = e else { continue };
            let (frequency, damping_ratio) = self.settings[i];
            let target = model::target(&self.segs, i, t);
            let mut joint = self
                .app
                .world_mut()
                .get_mut::<RevoluteJoint>(*e)
                .expect("joint");
            joint.motor = AngularMotor::new(MotorModel::SpringDamper {
                frequency,
                damping_ratio,
            })
            .with_target_position(target)
            .with_max_torque(1.0e3);
        }
    }
}

impl Sim for Avian {
    fn step(&mut self, t: f32) {
        self.set_motors(t);
        self.app.update();
    }

    fn poses(&self) -> Vec<(Vec3, Quat)> {
        let world = self.app.world();
        self.bodies
            .iter()
            .map(|e| {
                let p = world.get::<Position>(*e).expect("position").0;
                let r = world.get::<Rotation>(*e).expect("rotation").0;
                (p, r)
            })
            .collect()
    }

    fn push(&mut self, dv: Vec3) {
        for e in self.bodies.clone() {
            self.app
                .world_mut()
                .get_mut::<LinearVelocity>(e)
                .expect("velocity")
                .0 += dv;
        }
    }

    fn velocities(&self) -> Vec<Vec3> {
        let world = self.app.world();
        self.bodies
            .iter()
            .map(|e| world.get::<LinearVelocity>(*e).expect("velocity").0)
            .collect()
    }
}
