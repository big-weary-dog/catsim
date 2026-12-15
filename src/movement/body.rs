//! The cat's physical body: a dynamic rigid body with a capsule along the spine, kept upright and
//! floated over the ground by the Tnua character controller (`bevy-tnua` with its avian3d backend).
//! The float gap under the capsule is what lets the cat walk up small steps without a jump.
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

/// Radius of the body capsule, m.
pub const BODY_RADIUS_M: f32 = 0.12;
/// Half the height of the ground sensor: a flat slab under the body's centre, so step edges read as
/// flat ground rather than a slope.
const SENSOR_HALF_HEIGHT_M: f32 = 0.005;
/// Length of the body capsule from nose end to rump end, m.
pub const BODY_LENGTH_M: f32 = 0.45;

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
                update_control_config.run_if(resource_changed::<RunTuning>),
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
        let config = walk_config(app.world().resource::<RunTuning>());
        let handle = app
            .world_mut()
            .resource_mut::<Assets<CatControlConfig>>()
            .add(config);
        app.insert_resource(CatControlHandle(handle));
    }
}

/// The capsule lies along the body's local Z (the cat faces -Z).
fn body_collider(radius: f32) -> Collider {
    let half_segment = BODY_LENGTH_M / 2.0 - BODY_RADIUS_M;
    Collider::capsule_endpoints(
        radius,
        Vec3::new(0.0, 0.0, -half_segment),
        Vec3::new(0.0, 0.0, half_segment),
    )
}

fn walk_config(tuning: &RunTuning) -> CatControlConfig {
    CatControlConfig {
        basis: TnuaBuiltinWalkConfig {
            // `TnuaBuiltinWalk::desired_motion` is a velocity in m/s; `run` does the speed ramps.
            speed: 1.0,
            // Measured from the bottom of the sensor shape. The capsule floats `step_height_m` above the
            // ground, so steps lower than that pass under it.
            float_height: tuning.step_height_m + BODY_RADIUS_M - SENSOR_HALF_HEIGHT_M,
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

fn update_control_config(
    tuning: Res<RunTuning>,
    handle: Res<CatControlHandle>,
    mut configs: ResMut<Assets<CatControlConfig>>,
) {
    if let Some(mut config) = configs.get_mut(&handle.0) {
        *config = walk_config(&tuning);
    }
}

fn add_body(add: On<Add<Cat>>, mut commands: Commands, handle: Res<CatControlHandle>) {
    commands.entity(add.entity).insert((
        RigidBody::Dynamic,
        body_collider(BODY_RADIUS_M),
        LockedAxes::new().lock_rotation_x().lock_rotation_z(),
        Friction::ZERO.with_combine_rule(CoefficientCombine::Min),
        TnuaController::<CatControl>::default(),
        TnuaConfig::<CatControl>(handle.0.clone()),
        // A little smaller than the body's footprint, so pressing against a wall does not read as ground.
        TnuaAvian3dSensorShape(Collider::cuboid(
            BODY_RADIUS_M * 1.6,
            2.0 * SENSOR_HALF_HEIGHT_M,
            BODY_LENGTH_M * 0.9,
        )),
    ));
}

/// Outlines the body capsule, a placeholder until the cat has a mesh.
fn draw_body(mut gizmos: Gizmos, cats: Query<&GlobalTransform, With<Cat>>) {
    let capsule = Capsule3d::new(BODY_RADIUS_M, BODY_LENGTH_M - 2.0 * BODY_RADIUS_M);
    for transform in &cats {
        let (_, rotation, translation) = transform.to_scale_rotation_translation();
        let along_body = rotation * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        gizmos.primitive_3d(
            &capsule,
            Isometry3d::new(translation, along_body),
            Color::srgb(0.9, 0.4, 0.1),
        );
        gizmos.arrow(
            translation,
            translation + rotation * Vec3::NEG_Z * 0.35,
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
        assert!((position.y - 0.2).abs() < 0.01, "rests at {position}");

        app.world_mut().resource_mut::<CatInput>().move_dir = Vec2::Y;
        run_for(&mut app, 2.0);
        let (movement, position, _) = state(&app, cat);
        assert_eq!(movement.state, MoveState::Trot);
        assert!(movement.grounded);
        assert!((movement.ground_speed - 2.5).abs() < 0.05, "{movement:?}");
        assert!(position.z < -4.0, "stuck at {position}");
        assert!(
            (position.y - 0.25).abs() < 0.01,
            "on the step at {position}"
        );
        assert!(position.x.abs() < 0.01, "drifted to {position}");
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
        assert!(position.y < 0.21, "climbed to {position}");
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
