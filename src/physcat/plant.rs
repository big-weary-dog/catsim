//! The plant seam: what physcat's harness needs of a physics engine, and its two engines. `Plant` takes the
//! controller's hinge commands and the scene's perturbations in and gives the bodies' states, the paws'
//! loads and the ground under a point back; `physcat::run`, the gate, the optimiser, the game's physcat
//! body (`Live`) and the scale bench step a `Plant` and nothing else.
//!
//! - `AvianCat`: avian as physcat has always run it, one rigid body per segment on revolute joints with
//!   spring-damper motors (`muscle::motor_setting`), in its own headless app, stepped one physics step
//!   (`PHYSICS_HZ`, `SUBSTEPS`) per `step`.
//! - `AbaCat` (`aba::harness`): the reduced-coordinate solver (`aba/REPORT.md`).
//!
//! `Engine` picks one: `--physcat-engine avian|aba` on the command line, or `PHYSCAT_ENGINE` in the
//! environment (how the gate's tests take it), the ABA by default (physcat-aba-retune refitted the gains on
//! it).

use std::sync::OnceLock;
use std::time::Duration;

use avian3d::dynamics::solver::constraint_graph::ConstraintGraph;
use avian3d::dynamics::solver::schedule::{SubstepSchedule, SubstepSolverSystems};
use avian3d::prelude::*;
use bevy::app::PluginsState;
use bevy::ecs::system::SystemState;
use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;

use super::aba::model::d3;
use super::aba::world::Obstacle;
use super::body::{Body, FRONT, REAR};
use super::control::{self, SegmentState};
use super::muscle::{self, Command};
use super::{
    FRICTION, GROUND_WIDTH_M, GROUND_X, JOINT_ITERATIONS, Layer, PHYSICS_HZ, SUBSTEPS,
    TRUNK_RADIUS_M, trunk_span,
};
use crate::telemetry::record::{Bones, GroundProbe, RayGround};

/// Which engine steps the cat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Engine {
    Avian,
    #[default]
    Aba,
}

/// The command-line flag that picks the engine, and the environment variable that does when it is absent.
pub const ENGINE_FLAG: &str = "--physcat-engine";
pub const ENGINE_ENV: &str = "PHYSCAT_ENGINE";

impl Engine {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "avian" => Ok(Engine::Avian),
            "aba" => Ok(Engine::Aba),
            other => Err(format!("`{ENGINE_FLAG}` takes avian or aba, not `{other}`")),
        }
    }

    /// The engine `args` (after the program name) ask for with `ENGINE_FLAG`, else `ENGINE_ENV`'s, else
    /// the ABA.
    pub fn from_args(args: &[String]) -> Result<Self, String> {
        match args.iter().position(|a| a == ENGINE_FLAG) {
            Some(i) => Self::parse(
                args.get(i + 1)
                    .ok_or_else(|| format!("`{ENGINE_FLAG}` needs a value"))?,
            ),
            None => match std::env::var(ENGINE_ENV) {
                Ok(name) => Self::parse(&name),
                Err(_) => Ok(Engine::default()),
            },
        }
    }

    /// This process's engine (`from_args` on its arguments), read once. `main` checks the flag first, so
    /// a bad value is an error there; here it panics.
    pub fn current() -> Self {
        static CURRENT: OnceLock<Engine> = OnceLock::new();
        *CURRENT.get_or_init(|| {
            let args: Vec<String> = std::env::args().skip(1).collect();
            Self::from_args(&args).unwrap_or_else(|e| panic!("{e}"))
        })
    }
}

/// `args` without `ENGINE_FLAG` and its value.
pub fn without_engine_flag(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut skip = false;
    for a in args {
        if std::mem::take(&mut skip) {
            continue;
        }
        if a == ENGINE_FLAG {
            skip = true;
            continue;
        }
        out.push(a.clone());
    }
    out
}

/// What the harness needs of a physics engine. Bodies are indexed as the engine's cat orders them
/// (`BODY`'s segments for physcat's cat); every call between two `step`s acts on the next one.
pub trait Plant {
    /// Every body's state: its origin, rotation, centre-of-mass velocity and angular velocity.
    fn states(&mut self) -> Vec<SegmentState>;
    /// The hinge laws for the next step, by body (`None`: the hinge is free).
    fn drive(&mut self, commands: &[Option<Command>]);
    /// A velocity change of each of `bodies`' centres of mass.
    fn push(&mut self, bodies: &[usize], dv: Vec3);
    /// A pure torque impulse (N·m·s, world) applied across `bodies` over the next step, through the plant's
    /// external-force path.
    fn torque_impulse(&mut self, _bodies: &[usize], _impulse: Vec3) {}
    /// The asked speed (m/s) and heading (rad, 0 faces -Z, turning towards -X) for the next steps. Plants that
    /// have a controller of their own take it from the harness; this is for the ones that don't.
    fn set_intent(&mut self, _speed: f32, _heading: f32) {}
    /// A steady force through `body`'s centre of mass, until set again, N.
    fn set_force(&mut self, body: usize, force: Vec3);
    /// The skeleton's bone transforms in body world space when the plant has more links than `BODY`
    /// (e.g. the 31-body cat). `None` means the caller derives bones from `states()` via `BODY`.
    fn bones(&mut self) -> Option<Bones> {
        None
    }
    /// The velocity of the first box of the layout (the platform), until set again.
    fn set_platform_velocity(&mut self, v: Vec3);
    /// One physics step of `1 / PHYSICS_HZ`.
    fn step(&mut self);
    /// Over the last step, each paw's normal load per body weight and the ground's mean force on it, N.
    fn paws(&self) -> ([f32; 4], [Vec3; 4]);
    /// Calls `f` with the ground under a point, as the engine finds it.
    fn ground(&mut self, f: &mut dyn FnMut(&dyn GroundProbe));
    /// The deepest any shape has sunk into the world over the last step, m, where the engine measures it.
    fn max_penetration(&self) -> Option<f32>;
}

/// A `GroundProbe` behind a reference, for `Record::from_bones`.
pub struct Probe<'a>(pub &'a dyn GroundProbe);

impl GroundProbe for Probe<'_> {
    fn height_above(&self, at: Vec3) -> Option<f32> {
        self.0.height_above(at)
    }
}

/// The ground's thickness, m.
const GROUND_DEPTH_M: f32 = 1.0;

/// The harness's ground (design §6): a box from `GROUND_X`, `GROUND_WIDTH_M` wide, its top at y = 0, with
/// physcat's friction.
pub fn ground() -> Obstacle {
    let (a, b) = (f64::from(GROUND_X.0), f64::from(GROUND_X.1));
    Obstacle::cuboid(
        DVec3::new((a + b) / 2.0, -f64::from(GROUND_DEPTH_M) / 2.0, 0.0),
        DVec3::new(b - a, f64::from(GROUND_DEPTH_M), f64::from(GROUND_WIDTH_M)),
        DQuat::IDENTITY,
    )
    .with_friction(Friction::new(FRICTION))
}

/// Where a run stands: the boxes (the first is the platform the scene's translations move), the cat's
/// spawn offset, and the height its paws start over.
#[derive(Debug, Clone)]
pub struct Layout {
    pub boxes: Vec<Obstacle>,
    pub offset: Vec3,
    pub floor: f32,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            boxes: vec![ground()],
            offset: Vec3::ZERO,
            floor: 0.0,
        }
    }
}

/// The ground under a point among boxes: the highest top below it (within 0.5 m above).
pub struct BoxGround<'a>(pub &'a [Obstacle]);

impl GroundProbe for BoxGround<'_> {
    fn height_above(&self, at: Vec3) -> Option<f32> {
        let p = d3(at);
        self.0
            .iter()
            .filter_map(|o| o.top_below(p, 0.5))
            .filter(|top| *top <= p.y + 0.5)
            .reduce(f64::max)
            .map(|top| (p.y - top) as f32)
    }
}

/// Soft ROM stops: compliance of avian's angle limits, rad/(N·m) [E].
pub const LIMIT_COMPLIANCE: f32 = 1e-3;

/// How avian is set up: physcat's settings (`Rig::default`), or a rig's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rig {
    pub substeps: u32,
    /// Passes of each hinge's constraints per substep.
    pub joint_passes: usize,
    /// Gravity, m/s², when not avian's default.
    pub gravity: Option<f32>,
    /// Paw spheres, and the trunk halves' capsules (`BODY`'s first two segments).
    pub paws: bool,
    pub trunk: bool,
    /// Angle limits, and motors capped at the hinge group's strength (`muscle::cap`).
    pub limits: bool,
    pub caps: bool,
}

impl Default for Rig {
    fn default() -> Self {
        Self {
            substeps: SUBSTEPS,
            joint_passes: JOINT_ITERATIONS,
            gravity: None,
            paws: true,
            trunk: true,
            limits: true,
            caps: true,
        }
    }
}

impl Rig {
    /// The substep, s: what the hinge compensation takes off.
    pub fn substep(&self) -> f32 {
        (1.0 / (PHYSICS_HZ * f64::from(self.substeps))) as f32
    }
}

/// The paws' contacts over a step, a resource of avian's app.
#[derive(Resource)]
struct Contacts {
    paws: Option<[Entity; 4]>,
    grounds: Vec<Entity>,
    /// This step's per-paw sums over its substeps: normal impulse (N·s) and the impulse on the paw.
    impulses: [(f32, Vec3); 4],
    load: [f32; 4],
    grf: [Vec3; 4],
    weight: f32,
    /// Physics steps run.
    steps: usize,
}

/// A headless avian app stepped by hand: one physics step of `1 / hz` (in `substeps`) per update, with
/// `tune` run on it before its plugins finish.
pub fn avian_app(hz: f64, substeps: u32, tune: impl FnOnce(&mut App)) -> App {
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
    tune(&mut app);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    app
}

/// physcat's cat on avian. The bodies are `body`'s segments.
pub struct AvianCat {
    app: App,
    body: &'static Body,
    rig: Rig,
    pub bodies: Vec<Entity>,
    pub joints: Vec<Option<Entity>>,
    pub grounds: Vec<Entity>,
    spatial: SystemState<SpatialQuery<'static, 'static>>,
}

impl AvianCat {
    /// `body` at `pose` (by segment) and, if given, velocities `vel`, on kinematic `boxes`.
    pub fn new(
        body: &'static Body,
        pose: &[(Vec3, Quat)],
        vel: Option<&[SegmentState]>,
        boxes: &[Obstacle],
        rig: Rig,
    ) -> Self {
        let app = avian_app(PHYSICS_HZ, rig.substeps, |app| {
            app.add_systems(FixedPostUpdate, tally.after(PhysicsSystems::Last))
                .add_systems(
                    SubstepSchedule,
                    sum_contacts.after(SubstepSolverSystems::Relax),
                );
            if let Some(g) = rig.gravity {
                app.insert_resource(Gravity(Vec3::NEG_Y * g));
            }
        });
        let mut app = app;
        let world = app.world_mut();
        let grounds: Vec<Entity> = boxes
            .iter()
            .map(|b| {
                world
                    .spawn((
                        // Kinematic: a platform the scene can translate.
                        RigidBody::Kinematic,
                        b.collider.clone(),
                        Position(b.at.as_vec3()),
                        Rotation(b.rot.as_quat()),
                        b.friction,
                        b.restitution,
                        CollisionLayers::new(Layer::Ground, Layer::Cat),
                    ))
                    .id()
            })
            .collect();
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
                ConstantForce::default(),
                Transform::from_translation(*at).with_rotation(*rot),
            ));
            if let Some(v) = vel {
                e.insert((LinearVelocity(v[i].vel), AngularVelocity(v[i].ang)));
            }
            bodies.push(e.id());
        }
        for (i, seg) in body.segments.iter().enumerate() {
            let e = bodies[i];
            // Colliders: paw spheres, and the trunk halves (only met in a fall).
            if let (Some((c, r)), true) = (seg.paw, rig.paws) {
                let paw = world
                    .spawn((
                        Collider::sphere(r),
                        ColliderDensity(0.0),
                        Friction::new(FRICTION),
                        cat,
                        Transform::from_translation(c - seg.origin),
                        ChildOf(e),
                    ))
                    .id();
                paws[seg.leg.expect("a paw is on a leg")] = paw;
            }
            if rig.trunk && (i == REAR || i == FRONT) {
                let (a, b) = trunk_span(i);
                world.spawn((
                    Collider::capsule_endpoints(TRUNK_RADIUS_M, a - seg.origin, b - seg.origin),
                    ColliderDensity(0.0),
                    cat,
                    Transform::IDENTITY,
                    ChildOf(e),
                ));
            }
            if let (Some(h), Some(p)) = (seg.hinge, seg.parent) {
                let mut joint = RevoluteJoint::new(bodies[p], e)
                    .with_local_anchor1(seg.origin - body.segments[p].origin)
                    .with_local_anchor2(Vec3::ZERO)
                    .with_hinge_axis(h.axis);
                if rig.limits {
                    joint = joint
                        .with_angle_limits(h.lo, h.hi)
                        .with_limit_compliance(LIMIT_COMPLIANCE);
                }
                let joint = joint
                    .with_position_iterations(rig.joint_passes)
                    .with_motor(AngularMotor::new(MotorModel::DEFAULT).with_max_torque(0.0));
                joints[i] = Some(world.spawn(joint).id());
            }
        }
        world.insert_resource(Contacts {
            paws: rig.paws.then_some(paws),
            grounds: grounds.clone(),
            impulses: [(0.0, Vec3::ZERO); 4],
            load: [0.0; 4],
            grf: [Vec3::ZERO; 4],
            weight: body.total_mass * 9.81,
            steps: 0,
        });
        let spatial = SystemState::new(world);
        Self {
            app,
            body,
            rig,
            bodies,
            joints,
            grounds,
            spatial,
        }
    }

    pub fn world(&self) -> &World {
        self.app.world()
    }
}

/// n·I⁻¹·n for segment `i` of `body` in its current pose.
pub fn inverse_inertia(body: &Body, i: usize, s: &[SegmentState], n: Vec3) -> f32 {
    let r = Mat3::from_quat(s[i].rot);
    let world = r * body.segments[i].inertia * r.transpose();
    n.dot(world.inverse() * n)
}

impl Plant for AvianCat {
    fn states(&mut self) -> Vec<SegmentState> {
        let world = self.app.world();
        self.bodies
            .iter()
            .map(|e| SegmentState {
                pos: world.get::<Position>(*e).expect("segment body").0,
                rot: world.get::<Rotation>(*e).expect("segment body").0,
                vel: world.get::<LinearVelocity>(*e).expect("segment body").0,
                ang: world.get::<AngularVelocity>(*e).expect("segment body").0,
            })
            .collect()
    }

    /// Each hinge motor set from its command: the spring-damper that makes the law's k and c on the
    /// hinge's two bodies as they are posed now, capped at the hinge's strength.
    fn drive(&mut self, commands: &[Option<Command>]) {
        let s = self.states();
        let body = self.body;
        let h = self.rig.substep();
        for (i, cmd) in commands.iter().enumerate() {
            let seg = &body.segments[i];
            let (Some(cmd), Some(hinge), Some(parent), Some(e)) =
                (cmd, seg.hinge, seg.parent, self.joints[i])
            else {
                continue;
            };
            let (theta, rate) = control::hinge_angle(body, &s, i);
            let axis = s[parent].rot * hinge.axis;
            let w_sum =
                inverse_inertia(body, parent, &s, axis) + inverse_inertia(body, i, &s, axis);
            let (frequency, damping_ratio) = muscle::motor_setting(cmd.k, cmd.c, w_sum, h);
            let cap = if self.rig.caps {
                let tau = muscle::torque(*cmd, theta, rate);
                muscle::cap(hinge.group, tau, theta, rate).max(1e-6)
            } else {
                f32::MAX
            };
            let mut joint = self
                .app
                .world_mut()
                .get_mut::<RevoluteJoint>(e)
                .expect("joint");
            joint.motor = AngularMotor::new(MotorModel::SpringDamper {
                frequency,
                damping_ratio,
            })
            // The solver's implicit spring adds k·h of damping on the hinge's own rate (`motor_setting`); the
            // target moved on by θ̇_ref·h puts it on θ̇ − θ̇_ref, like the rest of the damper.
            .with_target_position(cmd.theta_eq + cmd.theta_dot_ref * h)
            .with_target_velocity(cmd.theta_dot_ref)
            .with_max_torque(cap);
        }
    }

    fn push(&mut self, bodies: &[usize], dv: Vec3) {
        for i in bodies {
            if let Some(mut v) = self
                .app
                .world_mut()
                .get_mut::<LinearVelocity>(self.bodies[*i])
            {
                v.0 += dv;
            }
        }
    }

    fn set_force(&mut self, body: usize, force: Vec3) {
        if let Some(mut f) = self
            .app
            .world_mut()
            .get_mut::<ConstantForce>(self.bodies[body])
        {
            f.0 = force;
        }
    }

    fn set_platform_velocity(&mut self, v: Vec3) {
        if let Some(platform) = self.grounds.first().copied()
            && let Some(mut lv) = self.app.world_mut().get_mut::<LinearVelocity>(platform)
        {
            lv.0 = v;
        }
    }

    fn step(&mut self) {
        let steps = |app: &App| app.world().resource::<Contacts>().steps;
        let before = steps(&self.app);
        let mut updates = 0;
        while steps(&self.app) == before {
            self.app.update();
            updates += 1;
            assert!(updates <= 4, "avian did not step");
        }
    }

    fn paws(&self) -> ([f32; 4], [Vec3; 4]) {
        let c = self.app.world().resource::<Contacts>();
        (c.load, c.grf)
    }

    fn ground(&mut self, f: &mut dyn FnMut(&dyn GroundProbe)) {
        let spatial = self
            .spatial
            .get(self.app.world())
            .expect("the spatial query's resources");
        f(&RayGround {
            spatial: &spatial,
            filter: SpatialQueryFilter::from_mask(Layer::Ground),
        });
    }

    fn max_penetration(&self) -> Option<f32> {
        None
    }
}

/// After each substep's relax pass: each paw's contact impulse that substep, added to the step's sums.
/// A contact's accumulated impulse after the relax pass is what the substep applied; avian's own per-step
/// total adds it after the solve pass too (reading twice the weight on a resting body).
fn sum_contacts(
    mut contacts: ResMut<Contacts>,
    graph: Res<ConstraintGraph>,
    pairs: Res<ContactGraph>,
) {
    let c = &mut *contacts;
    let Some(paws) = c.paws else {
        return;
    };
    for leg in 0..4 {
        for ground in &c.grounds {
            let Some(edge) = pairs.get_edge(paws[leg], *ground) else {
                continue;
            };
            let sign = if edge.collider2 == paws[leg] {
                1.0
            } else {
                -1.0
            };
            for k in graph
                .colors
                .iter()
                .flat_map(|color| &color.contact_constraints)
                .filter(|k| k.contact_id == edge.id)
            {
                let [t1, t2] = k.tangent_directions();
                for p in &k.points {
                    let tangent = p
                        .tangent_part
                        .as_ref()
                        .map_or(Vec3::ZERO, |t| t1 * t.impulse.x + t2 * t.impulse.y);
                    c.impulses[leg].0 += p.normal_part.impulse;
                    c.impulses[leg].1 += (k.normal * p.normal_part.impulse + tangent) * sign;
                }
            }
        }
    }
}

/// After physics: the step's mean contact force on each paw, its substeps' impulses over the step.
fn tally(mut contacts: ResMut<Contacts>) {
    let c = &mut *contacts;
    let dt = 1.0 / PHYSICS_HZ as f32;
    for leg in 0..4 {
        let (normal, on_paw) = std::mem::take(&mut c.impulses[leg]);
        c.load[leg] = normal / dt / c.weight;
        c.grf[leg] = on_paw / dt;
    }
    c.steps += 1;
}
