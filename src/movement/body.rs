//! The cat's physical body: a dynamic rigid body with a capsule along the spine, kept upright and
//! floated over the ground by the Tnua character controller (`bevy-tnua` with its avian3d backend).
//! The float gap under the capsule is what lets the cat walk up small steps without a jump.
//!
//! One body model: the `Cat` entity's origin is the ground point under the cat, for physics, skeleton
//! and skin alike (`cat::skeleton`). The capsule and the ground sensor are offset up inside the
//! collider, so the controller floats the origin onto the ground. `CatBody` has the body's sizes, all
//! from the skeleton's rest pose; everything that needs a height over the ground reads it there.
//!
//! In `MoveSet::Sense` this writes the cat's ground contact and velocity into `Movement`.

use avian3d::prelude::*;
use bevy::prelude::*;
use bevy_tnua::builtins::{TnuaBuiltinWalk, TnuaBuiltinWalkConfig};
use bevy_tnua::prelude::*;
use bevy_tnua_avian3d::prelude::*;

use super::MoveSet;
use super::run::RunTuning;
use super::state::Movement;
use crate::cat::Cat;
use crate::cat::skeleton::{SkeletonGizmos, rest_root_space};

/// Half the height of the ground sensor: a flat slab at the capsule's centre, so step edges read as
/// flat ground rather than a slope.
const SENSOR_HALF_HEIGHT_M: f32 = 0.005;

/// The cat's body sizes, in the root's space (origin on the ground under the cat), derived from the
/// skeleton's rest pose (`cat::skeleton::BONES`) and the step height the body floats over.
#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct CatBody {
    /// Height of the capsule's centre over the ground at the float: the hip joints', m.
    pub float_m: f32,
    /// Capsule radius: its bottom clears steps up to `RunTuning::step_height_m`, m.
    pub radius_m: f32,
    /// Capsule length along the body, from the tail's root to the nose tip, m.
    pub length_m: f32,
    /// Standing height of the back over the ground: the withers (top of the shoulder blades), m.
    pub standing_m: f32,
}

impl CatBody {
    /// The body for a float over steps up to `step_height_m`.
    pub fn new(step_height_m: f32) -> Self {
        let rest = rest_root_space();
        let at = |name: &str| rest[name].translation;
        let float_m = (at("femur_l").y + at("femur_r").y) / 2.0;
        Self {
            float_m,
            radius_m: float_m - step_height_m,
            length_m: at("tail_1").z - at("nose").z,
            standing_m: (at("scapula_l").y + at("scapula_r").y) / 2.0,
        }
    }

    /// Where the capsule's centre is, in the root's space.
    pub fn centre(&self) -> Vec3 {
        Vec3::Y * self.float_m
    }
}

impl Default for CatBody {
    fn default() -> Self {
        Self::new(RunTuning::default().step_height_m)
    }
}

/// The cat's Tnua control scheme: the walk basis plus, later, the jump and climb actions.
#[derive(TnuaScheme)]
#[scheme(basis = TnuaBuiltinWalk)]
pub enum CatControl {}

/// The scheme's configuration asset, shared by every cat.
#[derive(Resource)]
struct CatControlHandle(Handle<CatControlConfig>);

pub(super) struct BodyPlugin;

impl Plugin for BodyPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            TnuaControllerPlugin::<CatControl>::new(FixedUpdate),
            TnuaAvian3dPlugin::new(FixedUpdate),
        ))
        .configure_sets(
            FixedUpdate,
            (
                MoveSet::Sense.after(TnuaPipelineSystems::Sensors),
                MoveSet::Act.in_set(TnuaUserControlsSystems),
            ),
        )
        .add_systems(
            FixedUpdate,
            (
                (update_body, update_control_config)
                    .chain()
                    .run_if(resource_changed::<RunTuning>),
                sense_ground.in_set(MoveSet::Sense),
            ),
        )
        .add_systems(
            PostUpdate,
            draw_body
                .after(TransformSystems::Propagate)
                .run_if(resource_exists::<GizmoConfigStore>),
        )
        .add_observer(add_body);
    }

    fn finish(&self, app: &mut App) {
        let tuning = app.world().resource::<RunTuning>().clone();
        let body = CatBody::new(tuning.step_height_m);
        app.insert_resource(body);
        let config = walk_config(&body, &tuning);
        let handle = app
            .world_mut()
            .resource_mut::<Assets<CatControlConfig>>()
            .add(config);
        app.insert_resource(CatControlHandle(handle));
    }
}

/// The capsule lies along the body's local Z (the cat faces -Z), its centre `float_m` over the origin.
fn body_collider(body: &CatBody) -> Collider {
    let half_segment = body.length_m / 2.0 - body.radius_m;
    Collider::capsule_endpoints(
        body.radius_m,
        body.centre() - Vec3::Z * half_segment,
        body.centre() + Vec3::Z * half_segment,
    )
}

/// The ground sensor: a slab at the capsule's centre, a little smaller than the body's footprint so
/// pressing against a wall does not read as ground.
fn sensor_shape(body: &CatBody) -> TnuaAvian3dSensorShape {
    let slab = Collider::cuboid(
        body.radius_m * 1.6,
        2.0 * SENSOR_HALF_HEIGHT_M,
        body.length_m * 0.9,
    );
    TnuaAvian3dSensorShape(Collider::compound(vec![(
        body.centre(),
        Quat::IDENTITY,
        slab,
    )]))
}

fn walk_config(body: &CatBody, tuning: &RunTuning) -> CatControlConfig {
    CatControlConfig {
        basis: TnuaBuiltinWalkConfig {
            // `TnuaBuiltinWalk::desired_motion` is a velocity in m/s; `run` does the speed ramps.
            speed: 1.0,
            // From the origin to the ground, less the sensor's half height under the capsule's centre:
            // the controller floats the origin onto the ground, and steps lower than the capsule's bottom
            // (`step_height_m`) pass under it.
            float_height: body.float_m - SENSOR_HALF_HEIGHT_M,
            cling_distance: 0.1,
            // High enough to track `run`'s velocity within a step or two, its own ramp stays out of the way.
            acceleration: 80.0,
            // Speed carries into the air unchanged; air control belongs to the jump.
            air_acceleration: 0.0,
            free_fall_extra_gravity: 0.0,
            // Rotation is locked except about Y, so Tnua needs no tilt correction.
            tilt_offset_angvel: 0.0,
            tilt_offset_angacl: 0.0,
            // `run` limits the turn rate; Tnua only follows the heading it is given.
            turning_angvel: 40.0,
            max_slope: tuning.max_slope_deg.to_radians(),
            ..default()
        },
    }
}

/// Re-derives the body for a new step height, and gives the cats its capsule and sensor.
fn update_body(
    tuning: Res<RunTuning>,
    mut body: ResMut<CatBody>,
    cats: Query<Entity, With<Cat>>,
    mut commands: Commands,
) {
    body.set_if_neq(CatBody::new(tuning.step_height_m));
    for cat in &cats {
        commands
            .entity(cat)
            .insert((body_collider(&body), sensor_shape(&body)));
    }
}

fn update_control_config(
    body: Res<CatBody>,
    tuning: Res<RunTuning>,
    handle: Res<CatControlHandle>,
    mut configs: ResMut<Assets<CatControlConfig>>,
) {
    if let Some(mut config) = configs.get_mut(&handle.0) {
        *config = walk_config(&body, &tuning);
    }
}

fn add_body(
    add: On<Add<Cat>>,
    mut commands: Commands,
    body: Res<CatBody>,
    handle: Res<CatControlHandle>,
) {
    commands.entity(add.entity).insert((
        RigidBody::Dynamic,
        body_collider(&body),
        LockedAxes::new().lock_rotation_x().lock_rotation_z(),
        Friction::ZERO.with_combine_rule(CoefficientCombine::Min),
        // The body steps at the fixed rate; its transform eases between steps at the render rate.
        TransformInterpolation,
        TnuaController::<CatControl>::default(),
        TnuaConfig::<CatControl>(handle.0.clone()),
        sensor_shape(&body),
    ));
}

/// Outlines the body capsule and its heading, in the skeleton view (F3).
fn draw_body(
    mut gizmos: Gizmos<SkeletonGizmos>,
    body: Res<CatBody>,
    cats: Query<&GlobalTransform, With<Cat>>,
) {
    let capsule = Capsule3d::new(body.radius_m, body.length_m - 2.0 * body.radius_m);
    for transform in &cats {
        let (_, rotation, translation) = transform.to_scale_rotation_translation();
        let centre = translation + rotation * body.centre();
        let along_body = rotation * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        gizmos.primitive_3d(
            &capsule,
            Isometry3d::new(centre, along_body),
            Color::srgb(0.9, 0.4, 0.1),
        );
        gizmos.arrow(
            centre,
            centre + rotation * Vec3::NEG_Z * 0.35,
            Color::srgb(0.9, 0.4, 0.1),
        );
    }
}

fn sense_ground(
    mut cats: Query<(&mut Movement, &LinearVelocity, &TnuaController<CatControl>), With<Cat>>,
) {
    for (mut movement, velocity, controller) in &mut cats {
        movement.grounded = matches!(controller.is_airborne(), Ok(false));
        movement.velocity = velocity.0;
        movement.ground_speed = Vec2::new(velocity.x, velocity.z).length();
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;
    use std::time::Duration;

    use bevy::time::TimeUpdateStrategy;

    use super::*;
    use crate::input::CatInput;
    use crate::movement::run::RunPlugin;
    use crate::movement::state::{MoveState, StatePlugin};

    fn app() -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            AssetPlugin::default(),
            bevy::mesh::MeshPlugin,
            PhysicsPlugins::default(),
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .insert_resource(Time::<Fixed>::from_hz(60.0))
        .init_resource::<CatInput>();
        app.configure_sets(
            FixedUpdate,
            (MoveSet::Sense, MoveSet::Decide, MoveSet::Act).chain(),
        )
        .add_plugins((StatePlugin, BodyPlugin, RunPlugin));
        app.world_mut()
            .spawn((RigidBody::Static, Collider::half_space(Vec3::Y)));
        app
    }

    fn run_for(app: &mut App, secs: f32) {
        for _ in 0..(secs * 60.0).round() as usize {
            app.update();
        }
    }

    fn spawn_cat(app: &mut App) -> Entity {
        app.finish();
        app.cleanup();
        let cat = app
            .world_mut()
            .spawn((Cat, Transform::from_xyz(0.0, 0.4, 0.0)))
            .id();
        run_for(app, 1.0);
        cat
    }

    /// A step `height` high across the cat's path, from z = -1.5 onwards.
    fn spawn_step(app: &mut App, height: f32) {
        app.world_mut().spawn((
            RigidBody::Static,
            Collider::cuboid(4.0, height, 10.0),
            Transform::from_xyz(0.0, height / 2.0, -6.5),
        ));
    }

    fn state(app: &App, cat: Entity) -> (Movement, Vec3, f32) {
        let world = app.world();
        let transform = world.get::<Transform>(cat).unwrap();
        let heading = world.get::<super::super::run::Heading>(cat).unwrap().0;
        let yaw = transform.rotation.to_euler(EulerRot::YXZ).0;
        // The body follows the heading a physics step or two behind.
        assert!(
            (yaw - heading).abs() < 0.5,
            "body {yaw} lags heading {heading}"
        );
        (
            world.get::<Movement>(cat).unwrap().clone(),
            transform.translation,
            yaw,
        )
    }

    #[test]
    fn floats_on_ground_trots_and_steps_up_a_ledge() {
        let mut app = app();
        spawn_step(&mut app, 0.05);
        let cat = spawn_cat(&mut app);
        let (movement, position, _) = state(&app, cat);
        assert!(movement.grounded, "{movement:?}");
        assert_eq!(movement.state, MoveState::Idle);
        // The origin is the ground point under the cat.
        assert!(position.y.abs() < 0.01, "rests at {position}");

        app.world_mut().resource_mut::<CatInput>().move_dir = Vec2::Y;
        run_for(&mut app, 2.0);
        let (movement, position, _) = state(&app, cat);
        assert_eq!(movement.state, MoveState::Trot);
        assert!(movement.grounded);
        assert!((movement.ground_speed - 2.5).abs() < 0.05, "{movement:?}");
        assert!(position.z < -4.0, "stuck at {position}");
        assert!(
            (position.y - 0.05).abs() < 0.01,
            "on the step at {position}"
        );
        assert!(position.x.abs() < 0.01, "drifted to {position}");
    }

    #[test]
    fn body_comes_from_the_skeleton() {
        let body = CatBody::new(0.08);
        let rest = rest_root_space();
        // The capsule rides at the hips and spans the trunk, tail root to nose; its bottom clears the step.
        assert_eq!(body.float_m, rest["femur_l"].translation.y);
        assert!((body.float_m - body.radius_m - 0.08).abs() < 1e-6);
        assert!(body.length_m > 2.0 * body.radius_m);
        let trunk = rest["tail_1"].translation.z - rest["nose"].translation.z;
        assert!((body.length_m - trunk).abs() < 1e-6);
        assert_eq!(body.standing_m, rest["scapula_l"].translation.y);
    }

    #[test]
    fn step_above_the_body_blocks() {
        // Lower steps that `step_height_m` leaves out are still bumped over by the round nose of the
        // capsule; only a step above the body's centre stops the cat.
        let mut app = app();
        spawn_step(&mut app, 0.25);
        let cat = spawn_cat(&mut app);
        app.world_mut().resource_mut::<CatInput>().move_dir = Vec2::Y;
        run_for(&mut app, 2.0);
        let (_, position, _) = state(&app, cat);
        assert!(position.z > -1.5, "climbed to {position}");
        assert!(position.y < 0.01, "climbed to {position}");
    }

    #[test]
    fn prowls_low_and_slow_and_turns_gradually() {
        let mut app = app();
        let cat = spawn_cat(&mut app);
        let mut input = app.world_mut().resource_mut::<CatInput>();
        input.move_dir = Vec2::Y;
        input.prowl = true;
        run_for(&mut app, 1.0);
        let (movement, _, _) = state(&app, cat);
        assert_eq!(movement.state, MoveState::Prowl);
        assert!((movement.ground_speed - 0.6).abs() < 0.01, "{movement:?}");
        assert_eq!(movement.crouch, 1.0);

        // Turn right (to -90° of yaw) at trot: not in one step, but within a quarter second.
        let mut input = app.world_mut().resource_mut::<CatInput>();
        input.move_dir = Vec2::X;
        input.prowl = false;
        run_for(&mut app, 3.0 / 60.0);
        let (movement, _, yaw) = state(&app, cat);
        assert!(yaw < -0.1 && yaw > -1.0, "yaw {yaw}");
        assert!(movement.crouch < 1.0 && movement.crouch > 0.0);
        run_for(&mut app, 0.25);
        let (movement, position, yaw) = state(&app, cat);
        assert!((yaw + FRAC_PI_2).abs() < 0.01, "yaw {yaw}");
        assert!(movement.velocity.x > 1.0, "{movement:?} at {position}");
    }
}
