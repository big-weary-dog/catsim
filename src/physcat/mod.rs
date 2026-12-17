//! physcat: the physical cat prototype (`docs/design/physcat-prototype.md`, the one owner of its
//! decisions). A reduced articulated cat (`body`) on muscle-like hinges (`muscle`), driven by load-fed
//! oscillators, virtual forces and foot placement (`control`), in its own headless app on its own ground.
//!
//! `run(scene, gains, record)` builds the harness app (design §6): `MinimalPlugins`, transforms, assets,
//! meshes and avian, stepped by hand one physics step (`PHYSICS_HZ`, `SUBSTEPS`) per update. There is no
//! `Cat`, Tnua, pose solve, camera or renderer. Each step the controller reads the bodies and last step's
//! paw contacts, sets every hinge motor (`muscle::motor_setting`), and the scene script perturbs; after
//! avian's step the harness measures (fall, slip, work, head motion) and, with `record`, writes a
//! `telemetry::Record` from the segments' bones (`Record::from_bones`), so `analysis::metrics` scores it.
//! `Live` is the same app stepped by its caller, the game's physcat view (`physview`).
//!
//! `optimise` is `catsim --physcat-optimise <p0|p1>`: CMA-ES over the gains, writing `GAINS_PATH`. `clips` is
//! `catsim --physcat-clips <p-scene> --out <dir>`: a run's clips and their page, drawn from its record.

pub mod aba;
pub mod anatomy31;
pub mod body;
pub mod clips;
pub mod cma;
pub mod control;
pub mod gait;
#[cfg(test)]
mod gate;
pub mod hill;
#[cfg(test)]
mod motor_hold;
pub mod muscle;
pub mod optimise;
pub mod qp;
pub mod rates;
pub mod righting;
pub mod spinal;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use avian3d::dynamics::solver::constraint_graph::ConstraintGraph;
use avian3d::dynamics::solver::schedule::{SubstepSchedule, SubstepSolverSystems};
use avian3d::prelude::*;
use bevy::app::PluginsState;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;

use body::{BODY, FRONT, REAR};
use control::{Balance, Controller, Gains, Intent, SegmentState, Sensed};
use muscle::Command;

use crate::analysis::metrics::UPRIGHT_DEG;
use crate::cat::skeleton::{BONES, rest_root_space};
use crate::telemetry::joints::LEGS;
use crate::telemetry::record::{
    BodyRecord, Bones, LastPaws, RayGround, Record, RecordKind, SCHEMA_VERSION, Telemetry,
};

/// The physics rate, Hz (design §1: the one owner).
pub const PHYSICS_HZ: f64 = 240.0;
/// Substeps per physics step.
pub const SUBSTEPS: u32 = 32;
/// The substep, s: what the hinge compensation takes off.
pub fn substep() -> f32 {
    (1.0 / (PHYSICS_HZ * f64::from(SUBSTEPS))) as f32
}
/// Passes of each hinge's axis, limit and pivot constraints per substep. With one, the pivot's correction
/// leaves the axis out of line until the next substep and the hinge rates ring at the substep rate
/// (`hinge_rates_follow_the_angle`); three is the fewest that holds the standing slip band.
pub const JOINT_ITERATIONS: usize = 3;
/// The cat starts with its lowest paw this far above the ground, m (design §6).
pub const DROP_M: f32 = 0.02;
/// The ground: a flat cuboid, x from -20 to 480 m, 20 m wide (design §6).
pub const GROUND_X: (f32, f32) = (-20.0, 480.0);
pub const GROUND_WIDTH_M: f32 = 20.0;
const GROUND_DEPTH_M: f32 = 1.0;
/// Paw and ground friction (design §2).
pub const FRICTION: f32 = 1.0;
/// Soft ROM stops: compliance of the angle limits, rad/(N·m) [E].
const LIMIT_COMPLIANCE: f32 = 1e-3;
/// A paw counts as loaded (for slip) above this share of body weight [E].
const LOADED: f32 = 0.02;
/// Where the gains live; only the optimiser writes it.
pub const GAINS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/tuning/physcat_gains.ron"
);

/// The objective's weights (design §7: no reference metric in any), fixed before the first run.
pub mod weights {
    /// Per (m/s)² of mean speed error.
    pub const SPEED: f32 = 10.0;
    /// Per rad² of mean heading error.
    pub const HEADING: f32 = 1.0;
    /// Per (rad/s)² of mean head angular speed.
    pub const HEAD: f32 = 0.01;
    /// Per m of loaded paw slip.
    pub const SLIP: f32 = 20.0;
    /// Per m/s of positive hinge work per body weight (W / (m·g)).
    pub const WORK: f32 = 1.0;
    /// A fall: this, plus the seconds of the scene left.
    pub const FALL: f32 = 100.0;
    /// Gains no cat could have (`Gains::feasible`), or a hinge damped under the solver's own.
    pub const INFEASIBLE: f32 = 1.0e4;
}

#[derive(PhysicsLayer, Clone, Copy, Debug, Default)]
pub enum Layer {
    #[default]
    Ground,
    Cat,
}

/// A scripted perturbation (design §6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Perturbation {
    /// A velocity change given to both trunk halves at once.
    Push(Vec3),
    /// The ground translated by this displacement in `platform_velocity`'s ramp and hold.
    Platform(Vec3),
    /// A steady horizontal force on the trunk's centre of mass for `TOW_S`, in body weights along it.
    Tow(Vec3),
}

impl Perturbation {
    /// How long it acts, s (a push is one step).
    pub fn seconds(&self) -> f32 {
        match self {
            Perturbation::Push(_) => 1.0 / PHYSICS_HZ as f32,
            Perturbation::Platform(_) => PLATFORM_S,
            Perturbation::Tow(_) => TOW_S,
        }
    }
}

/// A calibrated tow [E]: a test device, not cat data. Its steady force needs the stance to push back on
/// the ground by as much, so the wrench gate can measure force realisation against a known load.
pub const TOW_BW: f32 = 0.1;
pub const TOW_S: f32 = 1.0;

/// A platform translation (Torres-Oviedo, Macpherson & Ting 2006, Methods): "ramp-and-hold displacements
/// of 5-cm amplitude, 370-ms duration, and 15-cm/s mean peak velocity in 12 or 16 directions evenly spaced
/// in the horizontal plane". Cats keep their paws in place under it.
pub const PLATFORM_M: f32 = 0.05;
pub const PLATFORM_S: f32 = 0.370;
pub const PLATFORM_PEAK_MPS: f32 = 0.15;
/// `p-walk`'s speed, m/s: where the reference's walk bands are measured (`walk_*_at_0.6`).
pub const WALK_MPS: f32 = 0.6;

/// The ground's long axis, +X, as a yaw (0 faces −Z, as the game's): a scene that travels heads this way,
/// its ψ* = 0 (design §6), and the cat starts facing it.
pub const COURSE_YAW: f32 = -std::f32::consts::FRAC_PI_2;

/// A harness scene (design §6).
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub name: &'static str,
    pub seconds: f32,
    /// What happens to the cat, and when (s).
    pub perturbations: Vec<(f32, Perturbation)>,
    /// The target speed v*(t): (t, m/s) points, linear between them and held past the last; none is
    /// standing.
    pub speed: Vec<(f32, f32)>,
    /// The target heading ψ* and the cat's starting yaw, rad.
    pub yaw: f32,
}

impl Scene {
    /// When the perturbation at `at` hands over: the next perturbation, or the scene's end. Recovery from
    /// it is judged before then, so a later perturbation's response is not counted against it.
    pub fn next_perturbation(&self, at: f32) -> f32 {
        self.perturbations
            .iter()
            .map(|(t, _)| *t)
            .filter(|t| *t > at)
            .fold(self.seconds, f32::min)
    }

    /// Target speed along the heading, and the heading, at `t`.
    pub fn intent(&self, t: f32) -> Intent {
        let speed = match self.speed.iter().position(|(at, _)| *at > t) {
            None => self.speed.last().map_or(0.0, |p| p.1),
            Some(0) => self.speed[0].1,
            Some(i) => {
                let ((t0, v0), (t1, v1)) = (self.speed[i - 1], self.speed[i]);
                v0 + (v1 - v0) * (t - t0) / (t1 - t0)
            }
        };
        Intent {
            speed,
            heading: self.yaw,
        }
    }
}

/// The scenes by name.
pub fn scene(name: &str) -> Scene {
    match name {
        // 10 s standing, then the platform translations cats stand through: to the left at 10 s (the cat
        // is carried left, its body lags to the right), and back and to the left at 14 s (the paper's
        // 16 directions include the diagonals). Then the tow, forward at 18 s.
        "p-stand" => Scene {
            name: "p-stand",
            seconds: 20.0,
            perturbations: vec![
                (10.0, Perturbation::Platform(Vec3::NEG_X * PLATFORM_M)),
                (
                    14.0,
                    Perturbation::Platform(Vec3::new(-1.0, 0.0, 1.0).normalize() * PLATFORM_M),
                ),
                (18.0, Perturbation::Tow(Vec3::NEG_Z * TOW_BW)),
            ],
            speed: Vec::new(),
            yaw: 0.0,
        },
        // A measurement, not a gate: 10 s standing, then the tow to the right at 10 s. Cats answer a steady
        // side load by stepping (Macpherson's stepping strategy), which a feet-in-place stance doesn't have.
        "p-stand-tow-lateral" => Scene {
            name: "p-stand-tow-lateral",
            seconds: 14.0,
            perturbations: vec![(10.0, Perturbation::Tow(Vec3::X * TOW_BW))],
            speed: Vec::new(),
            yaw: 0.0,
        },
        // A measurement, not a gate: 0.5 m/s pushes on the trunk halves, to the right at 10 s and from
        // behind at 14 s. About 2.3× the platform's speed, so the cat must step; no cat data covers it.
        "p-push-strong" => Scene {
            name: "p-push-strong",
            seconds: 18.0,
            perturbations: vec![
                (10.0, Perturbation::Push(Vec3::X * 0.5)),
                (14.0, Perturbation::Push(Vec3::NEG_Z * 0.5)),
            ],
            speed: Vec::new(),
            yaw: 0.0,
        },
        // A steady walk: 0.6 m/s along the course for 40 s, from the drop.
        "p-walk" => Scene {
            name: "p-walk",
            seconds: 40.0,
            perturbations: Vec::new(),
            speed: vec![(0.0, WALK_MPS)],
            yaw: COURSE_YAW,
        },
        other => panic!("no physcat scene `{other}`"),
    }
}

/// Quiet standing from contact (design §9.1 items 2, 4 and 7): `p-stand` without its perturbations, for
/// `STILL_S`, every paw spawned on the ground.
pub const STILL_S: f32 = 30.0;

pub fn still_scene() -> Scene {
    Scene {
        name: "p-stand-still",
        seconds: STILL_S,
        perturbations: Vec::new(),
        speed: Vec::new(),
        yaw: scene("p-stand").yaw,
    }
}

/// `still_scene`, recorded.
pub fn run_still(gains: Gains) -> Run {
    run_from(&still_scene(), gains, 0.0, true)
}

/// How far a stance hinge may drift in quiet standing from 1 s on (item 2) [E].
pub const DRIFT_DEG: f32 = 5.0;
/// How far the substep-mean loads' sum may sit from body weight (item 4), BW.
pub const LOAD_SUM_BW: f32 = 0.01;

/// The row of `rows` whose loads sum furthest from body weight: (t, sum in BW).
pub fn worst_load_sum(rows: &[&Trace]) -> (f32, f32) {
    rows.iter()
        .map(|t| (t.t, t.load.iter().sum::<f32>()))
        .max_by(|a, b| (a.1 - 1.0).abs().total_cmp(&(b.1 - 1.0).abs()))
        .unwrap_or((0.0, 1.0))
}

/// The shipped gains: `GAINS_PATH`, or the optimiser's starting point before its first run.
pub fn gains() -> Gains {
    match std::fs::read_to_string(GAINS_PATH) {
        Ok(text) => ron::from_str(&text).unwrap_or_else(|e| panic!("{GAINS_PATH}: {e}")),
        Err(_) => Gains::default(),
    }
}

/// What the objective sums, accumulated over a run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cost {
    pub speed_sq: f32,
    pub heading_sq: f32,
    pub head_rate_sq: f32,
    pub slip_m: f32,
    pub work_per_weight: f32,
    pub steps: usize,
}

impl Cost {
    /// The objective (design §7), with `fell_at` the time of a fall and `seconds` the scene's length.
    pub fn total(&self, fell_at: Option<f32>, seconds: f32) -> f32 {
        let n = self.steps.max(1) as f32;
        let mut j = weights::SPEED * self.speed_sq / n
            + weights::HEADING * self.heading_sq / n
            + weights::HEAD * self.head_rate_sq / n
            + weights::SLIP * self.slip_m
            + weights::WORK * self.work_per_weight / seconds;
        if let Some(t) = fell_at {
            j += weights::FALL + (seconds - t).max(0.0);
        }
        j
    }
}

/// A finished run. The optimiser reads only the objective; the gate reads the rest.
#[derive(Debug, Clone)]
#[cfg_attr(not(test), expect(dead_code, reason = "read by the gate"))]
pub struct Run {
    pub telemetry: Option<Telemetry>,
    /// When a trunk half first tipped past `UPRIGHT_DEG`, s.
    pub fell_at: Option<f32>,
    /// The objective.
    pub objective: f32,
    /// Largest hinge gap seen, m.
    pub max_joint_gap: f32,
    /// Wall time per physics step, s.
    pub step_seconds: f64,
    /// With `record`, the controller's side of every step.
    pub trace: Vec<Trace>,
    /// Which paws spawned on the ground.
    pub spawned_in_contact: [bool; 4],
}

/// The controller's side of one step, for measurement: what it sensed, its phases and balance state, and
/// each hinge's commanded torque against its strength cap (by segment; zero for the rear half).
#[derive(Debug, Clone, Default)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "read by the gate's measurements")
)]
pub struct Trace {
    pub t: f32,
    pub load: [f32; 4],
    pub phase: [f32; 4],
    pub balance: Balance,
    /// The trunk halves' (rear, front) dorsal axes, and the centre of mass.
    pub up: [Vec3; 2],
    pub com: Vec3,
    /// Each paw's lowest point.
    pub paws: [Vec3; 4],
    /// Each leg's ab/adduction hinge (shoulder or hip).
    pub girdles: [Vec3; 4],
    /// Each hinge's angle from rest, rad.
    pub angles: Vec<f32>,
    /// (τ commanded, cap), N·m.
    pub hinges: Vec<(f32, f32)>,
    /// Each hinge's commanded stiffness k, N·m/rad (zero for the rear half).
    pub stiffness: Vec<f32>,
    /// The ground's force on each paw, the mean over the substeps of the step before, world, N.
    pub grf: [Vec3; 4],
    /// The effort QP's solution this step.
    pub qp: qp::Solution,
    /// Each paw's debounced contact state (contact Stance), this step.
    pub contact: [bool; 4],
    /// The drive's speed-error integral, m.
    pub drive_integral: f32,
    /// A QP hinge's limb needed more than its cap this step.
    pub gravity_limited: bool,
    /// Per segment: (Jᵀ F + g, the cap that way) for the QP's hinges, N·m.
    pub held: Vec<(f32, f32)>,
}

/// The harness's state, a resource of its app.
#[derive(Resource)]
struct Harness {
    scene: Scene,
    controller: Controller,
    /// Segment entities, and the hinge joining each to its parent, by segment index.
    bodies: Vec<Entity>,
    joints: Vec<Option<Entity>>,
    paws: [Entity; 4],
    ground: Entity,
    step: usize,
    load: [f32; 4],
    /// The ground's mean force on each paw over the last step's substeps, world, N.
    grf: [Vec3; 4],
    /// This step's per-paw sums over its substeps: normal impulse (N·s) and the impulse on the paw.
    impulses: [(f32, Vec3); 4],
    commands: Vec<Option<Command>>,
    record: Option<(Telemetry, LastPaws)>,
    trace: Option<Vec<Trace>>,
    fell_at: Option<f32>,
    cost: Cost,
    max_joint_gap: f32,
}

/// Runs `scene` with `gains`; with `record`, keeps a record of every physics step.
pub fn run(scene: &Scene, gains: Gains, record: bool) -> Run {
    run_from(scene, gains, DROP_M, record)
}

/// The harness app for `scene`, with the cat spawned its lowest paw `drop_m` above the ground and nothing
/// stepped yet; and which paws start on the ground.
fn harness_app(scene: &Scene, gains: Gains, drop_m: f32, record: bool) -> (App, [bool; 4]) {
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
    .insert_resource(SubstepCount(SUBSTEPS))
    .add_systems(FixedUpdate, (perturb, control).chain())
    .add_systems(FixedPostUpdate, measure.after(PhysicsSystems::Last));
    app.add_systems(
        SubstepSchedule,
        sum_contacts.after(SubstepSolverSystems::Relax),
    );
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    let standing = spawn(app.world_mut(), scene.yaw, drop_m);
    let (bodies, joints, paws, ground, in_contact) = standing.1;
    let telemetry = record.then(|| {
        (
            Telemetry {
                version: SCHEMA_VERSION,
                scene: scene.name.into(),
                course: "physcat".into(),
                render_hz: PHYSICS_HZ as f32,
                fixed_hz: PHYSICS_HZ as f32,
                records: Vec::new(),
            },
            None,
        )
    });
    app.insert_resource(Harness {
        scene: scene.clone(),
        controller: Controller::new(gains, standing.0).spawned(in_contact),
        bodies,
        joints,
        paws,
        ground,
        step: 0,
        load: [0.0; 4],
        grf: [Vec3::ZERO; 4],
        impulses: [(0.0, Vec3::ZERO); 4],
        commands: Vec::new(),
        record: telemetry,
        trace: record.then(Vec::new),
        fell_at: None,
        cost: Cost::default(),
        max_joint_gap: 0.0,
    });
    (app, in_contact)
}

/// `run`, the lowest paw spawned `drop_m` above the ground (0: in contact).
pub fn run_from(scene: &Scene, gains: Gains, drop_m: f32, record: bool) -> Run {
    let (mut app, in_contact) = harness_app(scene, gains, drop_m, record);
    let steps = (f64::from(scene.seconds) * PHYSICS_HZ).round() as usize;
    let start = Instant::now();
    let mut updates = 0;
    while app.world().resource::<Harness>().step < steps {
        app.update();
        updates += 1;
        assert!(updates <= steps + 4, "the harness did not step");
    }
    let step_seconds = start.elapsed().as_secs_f64() / steps as f64;
    let h = app
        .world_mut()
        .remove_resource::<Harness>()
        .expect("harness");
    let infeasible = !gains.feasible();
    Run {
        objective: h.cost.total(h.fell_at, scene.seconds)
            + if infeasible { weights::INFEASIBLE } else { 0.0 },
        telemetry: h.record.map(|(t, _)| t),
        trace: h.trace.unwrap_or_default(),
        fell_at: h.fell_at,
        max_joint_gap: h.max_joint_gap,
        step_seconds,
        spawned_in_contact: in_contact,
    }
}

/// The harness stepped by its caller, one physics step per `step`, for the game's physcat view: `run`'s app
/// on its own ground, standing at yaw 0, with the intent and pushes given from outside and no record.
pub struct Live(App);

impl Live {
    pub fn new(gains: Gains) -> Self {
        let scene = Scene {
            name: "live",
            seconds: f32::INFINITY,
            perturbations: Vec::new(),
            speed: Vec::new(),
            yaw: 0.0,
        };
        Self(harness_app(&scene, gains, DROP_M, false).0)
    }

    /// One physics step towards `intent`.
    pub fn step(&mut self, intent: Intent) {
        let mut h = self.0.world_mut().resource_mut::<Harness>();
        h.scene.speed = vec![(0.0, intent.speed)];
        h.scene.yaw = intent.heading;
        self.0.update();
    }

    /// A velocity change given to both trunk halves at once, as `Perturbation::Push`.
    pub fn push(&mut self, dv: Vec3) {
        let world = self.0.world_mut();
        let halves = [REAR, FRONT].map(|i| world.resource::<Harness>().bodies[i]);
        for e in halves {
            if let Some(mut v) = world.get_mut::<LinearVelocity>(e) {
                v.0 += dv;
            }
        }
    }

    /// Every segment's state, by segment index.
    pub fn segments(&mut self) -> Vec<SegmentState> {
        let world = self.0.world_mut();
        let mut states = world.query::<BodyState>();
        let h = world.resource::<Harness>();
        h.bodies
            .iter()
            .map(|e| {
                let (p, r, v, w) = states.get(world, *e).expect("segment body");
                SegmentState {
                    pos: p.0,
                    rot: r.0,
                    vel: v.0,
                    ang: w.0,
                }
            })
            .collect()
    }

    /// When a trunk half first tipped past `UPRIGHT_DEG`, s.
    pub fn fell_at(&self) -> Option<f32> {
        self.0.world().resource::<Harness>().fell_at
    }
}

/// Spawns the ground and the cat facing `yaw`, its lowest paw `drop_m` above the ground. Returns the
/// standing height of the centre of mass over the paws, and the segment, hinge, paw-collider and ground
/// entities, and which paws start on the ground.
#[allow(clippy::type_complexity)]
fn spawn(
    world: &mut World,
    yaw: f32,
    drop_m: f32,
) -> (
    f32,
    (
        Vec<Entity>,
        Vec<Option<Entity>>,
        [Entity; 4],
        Entity,
        [bool; 4],
    ),
) {
    let body = &*BODY;
    let (length, centre) = (GROUND_X.1 - GROUND_X.0, (GROUND_X.0 + GROUND_X.1) / 2.0);
    let ground = world
        .spawn((
            // Kinematic: a platform the scene can translate.
            RigidBody::Kinematic,
            Collider::cuboid(length, GROUND_DEPTH_M, GROUND_WIDTH_M),
            Position(Vec3::new(centre, -GROUND_DEPTH_M / 2.0, 0.0)),
            Friction::new(FRICTION),
            CollisionLayers::new(Layer::Ground, Layer::Cat),
        ))
        .id();
    // The cat in its standing posture, its paws' lowest points on the ground, then lifted.
    let turn = Quat::from_rotation_y(yaw);
    let pose: Vec<(Vec3, Quat)> = body
        .pose(&body.standing_angles())
        .into_iter()
        .map(|(at, rot)| (turn * at, turn * rot))
        .collect();
    let bottoms: Vec<f32> = body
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
    let lowest = bottoms.iter().copied().fold(f32::INFINITY, f32::min);
    let mean_lowest = bottoms.iter().sum::<f32>() / bottoms.len() as f32;
    let lift = Vec3::Y * (drop_m - lowest);
    // A paw whose lowest point spawns within this of the ground starts on it, m.
    const ON_GROUND_M: f32 = 1e-4;
    let in_contact = std::array::from_fn(|leg| bottoms[leg] - lowest + drop_m <= ON_GROUND_M);
    let standing_height = body.com().y - mean_lowest;

    let cat = CollisionLayers::new(Layer::Cat, Layer::Ground);
    let mut bodies = Vec::new();
    let mut paws = [Entity::PLACEHOLDER; 4];
    let mut joints = vec![None; body.segments.len()];
    for (seg, (at, rot)) in body.segments.iter().zip(&pose) {
        let inertia = AngularInertia::from_mat3_unchecked(seg.inertia);
        let e = world
            .spawn((
                RigidBody::Dynamic,
                Position(*at + lift),
                Rotation(*rot),
                Mass(seg.mass),
                inertia,
                CenterOfMass(seg.com - seg.origin),
                NoAutoMass,
                NoAutoAngularInertia,
                NoAutoCenterOfMass,
                SleepingDisabled,
                ConstantForce::default(),
                Transform::from_translation(*at + lift).with_rotation(*rot),
            ))
            .id();
        bodies.push(e);
    }
    for (i, seg) in body.segments.iter().enumerate() {
        let e = bodies[i];
        // Colliders: paw spheres, and the trunk halves (only met in a fall).
        if let Some((c, r)) = seg.paw {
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
        if i == REAR || i == FRONT {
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
            let joint = RevoluteJoint::new(bodies[p], e)
                .with_local_anchor1(seg.origin - body.segments[p].origin)
                .with_local_anchor2(Vec3::ZERO)
                .with_hinge_axis(h.axis)
                .with_angle_limits(h.lo, h.hi)
                .with_limit_compliance(LIMIT_COMPLIANCE)
                .with_position_iterations(JOINT_ITERATIONS)
                .with_motor(AngularMotor::new(MotorModel::DEFAULT).with_max_torque(0.0));
            joints[i] = Some(world.spawn(joint).id());
        }
    }
    (standing_height, (bodies, joints, paws, ground, in_contact))
}

/// Radius of the trunk halves' capsules, m [E]: inside the trunk's skin.
const TRUNK_RADIUS_M: f32 = 0.035;

/// The span of a trunk half's capsule, rest root space: pelvis to thoracolumbar, thoracolumbar to chest.
fn trunk_span(seg: usize) -> (Vec3, Vec3) {
    let rest = rest_root_space();
    let at = |b: &str| rest[b].translation - Vec3::Y * TRUNK_RADIUS_M;
    if seg == REAR {
        (at("pelvis"), at("thoracolumbar"))
    } else {
        (at("thoracolumbar"), at("chest"))
    }
}

type BodyState = (
    &'static Position,
    &'static Rotation,
    &'static LinearVelocity,
    &'static AngularVelocity,
);

fn sensed(h: &Harness, states: &Query<BodyState>) -> Vec<SegmentState> {
    h.bodies
        .iter()
        .map(|e| {
            let (p, r, v, w) = states.get(*e).expect("segment body");
            SegmentState {
                pos: p.0,
                rot: r.0,
                vel: v.0,
                ang: w.0,
            }
        })
        .collect()
}

/// The ground's velocity at `t`: each platform translation's trapezoid, peaking at `PLATFORM_PEAK_MPS`
/// and covering its displacement in `PLATFORM_S` (the ramps take the rest of the time).
pub fn platform_velocity(scene: &Scene, t: f32) -> Vec3 {
    let mut v = Vec3::ZERO;
    for (at, p) in &scene.perturbations {
        let Perturbation::Platform(d) = p else {
            continue;
        };
        let u = t - at;
        if !(0.0..PLATFORM_S).contains(&u) {
            continue;
        }
        let ramp = PLATFORM_S - d.length() / PLATFORM_PEAK_MPS;
        let share = (u / ramp).min((PLATFORM_S - u) / ramp).min(1.0);
        v += d.normalize_or_zero() * PLATFORM_PEAK_MPS * share;
    }
    v
}

/// Before physics: the scene's perturbations: pushes as velocity changes to both trunk halves, and the
/// ground's velocity.
fn perturb(
    harness: Res<Harness>,
    mut velocities: Query<&mut LinearVelocity>,
    mut forces: Query<&mut ConstantForce>,
) {
    let t = harness.step as f32 / PHYSICS_HZ as f32;
    let dt = 1.0 / PHYSICS_HZ as f32;
    if let Ok(mut v) = velocities.get_mut(harness.ground) {
        v.0 = platform_velocity(&harness.scene, t);
    }
    // Tows, shared between the trunk halves by mass, so the force acts at the trunk's centre of mass.
    let body = &*BODY;
    let tow: Vec3 = harness
        .scene
        .perturbations
        .iter()
        .filter_map(|(at, p)| match p {
            Perturbation::Tow(f) if (0.0..p.seconds()).contains(&(t - at)) => Some(*f),
            _ => None,
        })
        .sum::<Vec3>()
        * body.total_mass
        * 9.81;
    let trunk = body.segments[REAR].mass + body.segments[FRONT].mass;
    for half in [REAR, FRONT] {
        if let Ok(mut f) = forces.get_mut(harness.bodies[half]) {
            f.0 = tow * body.segments[half].mass / trunk;
        }
    }
    for (at, p) in &harness.scene.perturbations {
        let Perturbation::Push(dv) = p else {
            continue;
        };
        if t <= *at && *at < t + dt {
            for half in [REAR, FRONT] {
                if let Ok(mut v) = velocities.get_mut(harness.bodies[half]) {
                    v.0 += *dv;
                }
            }
        }
    }
}

/// Before physics: the controller, and every hinge motor set from its command.
fn control(
    mut harness: ResMut<Harness>,
    states: Query<BodyState>,
    mut joints: Query<&mut RevoluteJoint>,
) {
    let h = &mut *harness;
    let t = h.step as f32 / PHYSICS_HZ as f32;
    let segments = sensed(h, &states);
    let intent = h.scene.intent(t);
    h.commands = h.controller.step(
        &Sensed {
            segments: segments.clone(),
            load: h.load,
        },
        intent,
    );
    let body = &*BODY;
    let mut hinges = vec![(0.0, 0.0); body.segments.len()];
    for (i, cmd) in h.commands.iter().enumerate() {
        let (Some(cmd), Some(hinge), Some(parent)) =
            (cmd, body.segments[i].hinge, body.segments[i].parent)
        else {
            continue;
        };
        let Some(Ok(mut joint)) = h.joints[i].map(|e| joints.get_mut(e)) else {
            continue;
        };
        let (theta, rate) = control::hinge_angle(body, &segments, i);
        let axis = segments[parent].rot * hinge.axis;
        let w_sum = inverse_inertia(parent, &segments, axis) + inverse_inertia(i, &segments, axis);
        let (frequency, damping_ratio) = muscle::motor_setting(cmd.k, cmd.c, w_sum, substep());
        let tau = muscle::torque(*cmd, theta, rate);
        let cap = muscle::cap(hinge.group, tau, theta, rate);
        hinges[i] = (tau, cap);
        joint.motor = AngularMotor::new(MotorModel::SpringDamper {
            frequency,
            damping_ratio,
        })
        // The solver's implicit spring adds k·h of damping on the hinge's own rate (`motor_setting`); the
        // target moved on by θ̇_ref·h puts it on θ̇ − θ̇_ref, like the rest of the damper.
        .with_target_position(cmd.theta_eq + cmd.theta_dot_ref * substep())
        .with_target_velocity(cmd.theta_dot_ref)
        .with_max_torque(cap.max(1e-6));
    }
    if let Some(trace) = h.trace.as_mut() {
        trace.push(Trace {
            t,
            load: h.load,
            phase: h.controller.phase,
            balance: h.controller.balance,
            up: [REAR, FRONT].map(|i| segments[i].rot * Vec3::Y),
            com: control::centre_of_mass(body, &segments).0,
            paws: std::array::from_fn(|leg| {
                let (c, r) = control::paw_centre(body, &segments, leg);
                c - Vec3::Y * r
            }),
            girdles: std::array::from_fn(|leg| {
                let carrier = body.legs[leg]
                    .iter()
                    .copied()
                    .find(|i| {
                        matches!(
                            body.segments[*i].hinge.map(|h| h.group),
                            Some(muscle::Group::ForeAbduction | muscle::Group::HindAbduction)
                        )
                    })
                    .expect("an ab/adduction hinge");
                segments[carrier].pos
            }),
            angles: (0..body.segments.len())
                .map(|i| control::hinge_angle(body, &segments, i).0)
                .collect(),
            hinges,
            stiffness: h.commands.iter().map(|c| c.map_or(0.0, |c| c.k)).collect(),
            grf: h.grf,
            qp: h.controller.forces,
            contact: h.controller.contact,
            drive_integral: h.controller.drive_integral,
            gravity_limited: h.controller.gravity_limited,
            held: h.controller.held.clone(),
        });
    }
}

/// After each substep's relax pass: each paw's contact impulse that substep, added to the step's sums.
/// A contact's accumulated impulse after the relax pass is what the substep applied; avian's own per-step
/// total adds it after the solve pass too (reading twice the weight on a resting body).
fn sum_contacts(
    mut harness: ResMut<Harness>,
    graph: Res<ConstraintGraph>,
    contacts: Res<ContactGraph>,
) {
    let h = &mut *harness;
    for leg in 0..4 {
        let Some(edge) = contacts.get_edge(h.paws[leg], h.ground) else {
            continue;
        };
        let sign = if edge.collider2 == h.paws[leg] {
            1.0
        } else {
            -1.0
        };
        for c in graph
            .colors
            .iter()
            .flat_map(|color| &color.contact_constraints)
            .filter(|c| c.contact_id == edge.id)
        {
            let [t1, t2] = c.tangent_directions();
            for p in &c.points {
                let tangent = p
                    .tangent_part
                    .as_ref()
                    .map_or(Vec3::ZERO, |t| t1 * t.impulse.x + t2 * t.impulse.y);
                h.impulses[leg].0 += p.normal_part.impulse;
                h.impulses[leg].1 += (c.normal * p.normal_part.impulse + tangent) * sign;
            }
        }
    }
}

/// n·I⁻¹·n for segment `i` in its current pose.
pub fn inverse_inertia(i: usize, s: &[SegmentState], n: Vec3) -> f32 {
    let r = Mat3::from_quat(s[i].rot);
    let world = r * BODY.segments[i].inertia * r.transpose();
    n.dot(world.inverse() * n)
}

/// After physics: paw loads for the next step, the run's measures, and the record.
fn measure(mut harness: ResMut<Harness>, states: Query<BodyState>, spatial: SpatialQuery) {
    let h = &mut *harness;
    let body = &*BODY;
    let dt = 1.0 / PHYSICS_HZ as f32;
    let weight = body.total_mass * 9.81;
    let s = sensed(h, &states);
    // The step's mean contact force: its substeps' impulses over the step.
    for leg in 0..4 {
        let (normal, on_paw) = std::mem::take(&mut h.impulses[leg]);
        h.load[leg] = normal / dt / weight;
        h.grf[leg] = on_paw / dt;
    }
    h.step += 1;
    let t = h.step as f32 / PHYSICS_HZ as f32;

    // Fall: a trunk half tipped past `UPRIGHT_DEG`, or off the ground.
    let tipped = [REAR, FRONT]
        .iter()
        .any(|i| (s[*i].rot * Vec3::Y).y < UPRIGHT_DEG.to_radians().cos());
    let off = s[REAR].pos.z.abs() > GROUND_WIDTH_M / 2.0
        || !(GROUND_X.0..GROUND_X.1).contains(&s[REAR].pos.x);
    if (tipped || off) && h.fell_at.is_none() {
        h.fell_at = Some(t);
    }

    // The objective's terms.
    let intent = h.scene.intent(t);
    let (_, com_vel) = control::centre_of_mass(body, &s);
    let heading = Vec3::new(-intent.heading.sin(), 0.0, -intent.heading.cos());
    h.cost.speed_sq += (com_vel.with_y(0.0) - heading * intent.speed).length_squared();
    let f = s[REAR].rot * Vec3::NEG_Z;
    let yaw = (-f.x).atan2(-f.z);
    h.cost.heading_sq += (yaw - intent.heading).powi(2);
    h.cost.head_rate_sq += s[FRONT].ang.length_squared();
    for leg in 0..4 {
        if h.load[leg] > LOADED {
            let i = *body.legs[leg].last().expect("leg");
            let (c, r) = control::paw_centre(body, &s, leg);
            // The contact point's speed: the body's velocity there.
            let com = s[i].pos + s[i].rot * (body.segments[i].com - body.segments[i].origin);
            let contact = c - Vec3::Y * r;
            let v = s[i].vel + s[i].ang.cross(contact - com) - platform_velocity(&h.scene, t);
            h.cost.slip_m += v.with_y(0.0).length() * dt;
        }
    }
    let mut power = 0.0;
    for (i, cmd) in h.commands.iter().enumerate() {
        let (Some(cmd), Some(hinge)) = (cmd, body.segments[i].hinge) else {
            continue;
        };
        let (theta, rate) = control::hinge_angle(body, &s, i);
        let tau = muscle::torque(*cmd, theta, rate);
        let tau = tau.clamp(-1.0, 1.0) * muscle::cap(hinge.group, tau, theta, rate).min(tau.abs());
        power += (tau * rate).max(0.0);
    }
    h.cost.work_per_weight += power * dt / weight;
    h.cost.steps += 1;

    // Hinge gaps.
    for (i, seg) in body.segments.iter().enumerate() {
        if let Some(p) = seg.parent {
            let from_parent = s[p].pos + s[p].rot * (seg.origin - body.segments[p].origin);
            h.max_joint_gap = h.max_joint_gap.max(from_parent.distance(s[i].pos));
        }
    }

    if let Some((telemetry, last)) = h.record.as_mut() {
        let ground = RayGround {
            spatial: &spatial,
            filter: SpatialQueryFilter::from_mask(Layer::Ground),
        };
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
            &ground,
            last,
        );
        record.state = "Physcat".into();
        for (leg, (name, ..)) in LEGS.iter().enumerate() {
            if let Some(paw) = record.paws.get_mut(*name) {
                paw.in_contact = Some(h.load[leg] > LOADED);
            }
        }
        telemetry.records.push(record);
    }
}

/// The skeleton's bones on the segments (each at its rest offset in its segment's frame, the toe tips at
/// their paw sphere's lowest point), and the root: the ground point under the rear half, with its yaw.
fn bones(s: &[SegmentState]) -> (Bones, Transform) {
    let body = &*BODY;
    let rest = rest_root_space();
    let f = s[REAR].rot * Vec3::NEG_Z;
    let root = Transform::from_translation(s[REAR].pos.with_y(0.0))
        .with_rotation(Quat::from_rotation_y((-f.x).atan2(-f.z)));
    let mut world: BTreeMap<String, Transform> = BTreeMap::new();
    let mut local = Vec::new();
    let tips: Vec<(&str, usize)> = LEGS
        .iter()
        .enumerate()
        .map(|(leg, (_, limb, side))| {
            let name = crate::telemetry::joints::bone_of(
                match limb {
                    crate::telemetry::joints::Limb::Fore => "fore_contact",
                    crate::telemetry::joints::Limb::Hind => "hind_contact",
                },
                *side,
            )
            .expect("contact bone")
            .0;
            (name, leg)
        })
        .collect();
    for def in BONES.iter() {
        let i = body.bone_segment[def.name];
        let r = rest[def.name];
        let mut t = Transform::from_translation(
            s[i].pos + s[i].rot * (r.translation - body.segments[i].origin),
        )
        .with_rotation(s[i].rot * r.rotation);
        if let Some((_, leg)) = tips.iter().find(|(n, _)| *n == def.name) {
            let (c, radius) = control::paw_centre(body, s, *leg);
            t.translation = c - Vec3::Y * radius;
        }
        let parent = def.parent.map_or(root, |p| world[p]);
        local.push((def.name, parent.rotation.inverse() * t.rotation));
        world.insert(def.name.to_string(), t);
    }
    (Bones { world, local }, root)
}

/// Design §9.1 item 2: no stance hinge nearer a joint limit than this, deg [E].
pub const LIMIT_MARGIN_DEG: f32 = 5.0;

/// One leg hinge's angles over its leg's stance rows, rad.
pub struct StanceRange {
    #[cfg_attr(not(test), expect(dead_code, reason = "item 2's gate reads the range"))]
    pub seg: usize,
    pub lo: f32,
    pub hi: f32,
    /// To the nearer joint limit (infinite with no stance row).
    pub margin: f32,
}

/// Each leg hinge's angle range over the rows where its leg's phase is in stance.
pub fn stance_ranges(rows: &[&Trace]) -> Vec<StanceRange> {
    let body = &*body::BODY;
    let mut out = Vec::new();
    for (leg, segs) in body.legs.iter().enumerate() {
        let stance: Vec<&&Trace> = rows
            .iter()
            .filter(|t| t.phase[leg] >= std::f32::consts::PI)
            .collect();
        for &seg in segs {
            let h = body.segments[seg].hinge.expect("leg hinge");
            let (lo, hi) = stance
                .iter()
                .map(|t| t.angles[seg])
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| {
                    (a.min(x), b.max(x))
                });
            out.push(StanceRange {
                seg,
                lo,
                hi,
                margin: (lo - h.lo).min(h.hi - hi),
            });
        }
    }
    out
}

/// How far the standing paw track may sit from the reference stance track, m: the pin (coupling amendment
/// §5.2 step 5).
pub const TRACK_PIN_M: f32 = 0.005;

/// The mean distance across between a girdle's two paws (`legs`, left and right) over `rows`, m.
pub fn paw_track(rows: &[&Trace], legs: [usize; 2]) -> f32 {
    rows.iter()
        .map(|t| (t.paws[legs[0]].x - t.paws[legs[1]].x).abs())
        .sum::<f32>()
        / rows.len().max(1) as f32
}

/// How far the fore pair's share of the ground's vertical force may sit from the standing share (design
/// §9.1 item 8).
pub const SPLIT_BAND: f32 = 0.05;

/// The fore pair's share of the ground's vertical force in each whole second of `rows`.
pub fn fore_shares(rows: &[&Trace]) -> Vec<f32> {
    rows.as_chunks::<{ PHYSICS_HZ as usize }>()
        .0
        .iter()
        .map(|second| {
            let (fore, all) = second.iter().fold((0.0, 0.0), |(f, a), tr| {
                (
                    f + tr.grf[0].y + tr.grf[1].y,
                    a + tr.grf.iter().map(|g| g.y).sum::<f32>(),
                )
            });
            fore / all
        })
        .collect()
}

/// The hip joints' mean height, m: the femurs' heads, the reference's `stance_hip_height` measure.
pub fn hip_height(r: &Record) -> f32 {
    (r.bones["femur_l"].at.y + r.bones["femur_r"].at.y) / 2.0
}

/// The fall rule on a recording: a trunk half's dorsal axis more than `UPRIGHT_DEG` from vertical.
#[cfg(test)]
pub fn fell(records: &[Record]) -> bool {
    use crate::analysis::metrics::upright;
    use crate::telemetry::joints::Skeleton;
    records.iter().any(|r| {
        let map: BTreeMap<String, Transform> = r
            .bones
            .iter()
            .map(|(k, p)| {
                (
                    k.clone(),
                    Transform::from_translation(p.at).with_rotation(p.rotation),
                )
            })
            .collect();
        let sk = Skeleton(&map);
        [true, false]
            .iter()
            .any(|front| upright(&sk, *front) != Some(true))
    })
}
