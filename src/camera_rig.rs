//! The camera rig: a third-person orbit camera behind the cat, one rule set.
//!
//! - **Orbit.** The eye sits `distance` behind a pivot above the cat, turned by `ViewYaw` and a pitch.
//!   Only `CatInput::look` (mouse counts, right stick) turns it; nothing the camera does changes `ViewYaw`,
//!   so movement's "forward" never depends on the camera's own motion.
//! - **Follow.** The pivot eases after the cat's interpolated transform with one time constant
//!   (`follow_s`); everything the camera looks at besides the cat (the lead in the direction of travel,
//!   the ledge and long-fall framing) is one offset eased with a second (`aim_s`), as is the field of view.
//! - **Field of view** widens with horizontal speed.
//! - **Framing.** The aim rises while the cat hangs on or climbs a ledge (the ledge top shows) and tips
//!   down only on a fall of more than `drop_min_height_m` (the landing shows); hops leave it be.
//! - **Collision.** A sphere is cast from the pivot to the eye; the distance eases in and out towards what
//!   is clear, at most `collision_speed_mps`, and never below `distance_min_m`, so a box edge glides the
//!   camera in rather than snapping it.
//! - **Pitch floor.** The pitch never drops the eye lower than `eye_min_height_m` above the cat's ground.
//! - **Cuts.** The rig jumps only on a `CameraCut` (sent when the cat is placed) and when it starts.
//!
//! No rig crate fits: `bevy_third_person_camera` targets Bevy 0.18 and `bevy_panorbit_camera` (0.20) has
//! neither collision nor look-ahead nor state-driven framing, so it would be driven around anyway.
//! Knobs are in `CameraTuning`, `assets/tuning/camera.ron`.

use avian3d::prelude::*;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::prelude::*;
use bevy::render::view::Msaa;
use bevy::transform::TransformSystems;
use serde::{Deserialize, Serialize};

use crate::cat::{CAT_SPAWN, Cat};
use crate::input::{CatInput, InputSystems, ViewYaw};
use crate::movement::{MoveState, Movement};
use crate::pose::math::{ease, smoothstep, yaw_of};
use crate::tuning::register_tuning;

/// Camera rig tuning, `assets/tuning/camera.ron`.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct CameraTuning {
    /// Turn per mouse count, radians.
    pub look_sensitivity_rad: f32,
    /// Highest pitch, degrees; positive looks down on the cat. The lowest is the pitch floor.
    pub pitch_max_deg: f32,
    /// Pitch at the start and after a cut, degrees.
    pub pitch_start_deg: f32,
    /// The pitch floor: the eye stays at least this high above the cat's ground point, m.
    pub eye_min_height_m: f32,
    /// Distance from the pivot to the eye with nothing in the way, m.
    pub distance_m: f32,
    /// The closest collision pulls the eye in to, m.
    pub distance_min_m: f32,
    /// How far above the cat's ground point the pivot sits (the orbit's centre and the cast's start), m.
    pub pivot_height_m: f32,
    /// How far above the cat's ground point the camera looks, m.
    pub focus_height_m: f32,
    /// Time constant of the pivot's follow and of the collision distance, s. 0 follows rigidly.
    pub follow_s: f32,
    /// Time constant of the aim offset (lead and framing) and of the field of view, s.
    pub aim_s: f32,
    /// How far ahead of the cat the aim leads at full speed, m (the cap).
    pub look_ahead_m: f32,
    /// Horizontal speed at which the lead is full, m/s.
    pub look_ahead_full_mps: f32,
    /// Field of view at rest and at `fov_full_speed_mps` of horizontal speed, degrees.
    pub fov_base_deg: f32,
    pub fov_max_deg: f32,
    pub fov_full_speed_mps: f32,
    /// How far the aim rises while hanging on or climbing a ledge, m.
    pub ledge_raise_m: f32,
    /// How far the aim drops at `drop_full_height_m` of fall, m (the view tips down to show the ground).
    pub drop_lower_m: f32,
    /// Fall height (from the highest point since leaving the ground) below which the aim does not drop, m.
    pub drop_min_height_m: f32,
    /// Fall height at which the drop is full, m.
    pub drop_full_height_m: f32,
    /// Radius of the collision sphere, m.
    pub collision_radius_m: f32,
    /// The camera stops this far short of what it would hit, m.
    pub collision_skin_m: f32,
    /// Fastest the collision moves the eye in or out, m/s.
    pub collision_speed_mps: f32,
}

impl Default for CameraTuning {
    fn default() -> Self {
        Self {
            look_sensitivity_rad: 0.0025,
            pitch_max_deg: 70.0,
            pitch_start_deg: 12.0,
            eye_min_height_m: 0.3,
            distance_m: 3.4,
            distance_min_m: 0.8,
            pivot_height_m: 0.7,
            focus_height_m: 0.4,
            follow_s: 0.12,
            aim_s: 0.35,
            look_ahead_m: 0.9,
            look_ahead_full_mps: 6.0,
            fov_base_deg: 62.0,
            fov_max_deg: 82.0,
            fov_full_speed_mps: 10.0,
            ledge_raise_m: 0.7,
            drop_lower_m: 1.2,
            drop_min_height_m: 1.5,
            drop_full_height_m: 4.0,
            collision_radius_m: 0.2,
            collision_skin_m: 0.05,
            collision_speed_mps: 1.2,
        }
    }
}

/// Marks the camera whose pose something else sets (a scripted scene's own camera): the rig leaves it be.
#[derive(Component)]
pub struct FixedCamera;

/// The cat was put somewhere new (spawned, respawned, a scene started): the rig jumps behind it instead of
/// following, the one time it moves without easing.
#[derive(Message, Debug, Clone, Copy, Default)]
pub struct CameraCut;

/// The rig's state, on the camera.
#[derive(Component, Debug, Default)]
struct CameraRig {
    started: bool,
    /// Angle looking down, radians.
    pitch: f32,
    /// The eased pivot, world.
    pivot: Vec3,
    /// The eased aim offset from the pivot, world.
    aim: Vec3,
    /// The eased distance from the pivot to the eye, m.
    distance: f32,
    /// The highest the cat's ground point has been since it last stood on the ground, m.
    fall_top: f32,
}

impl CameraRig {
    /// Jumps to the cat at `ground` facing `yaw`, as if it had always been there.
    fn cut(&mut self, tuning: &CameraTuning, ground: Vec3) {
        self.started = true;
        self.pitch = tuning.pitch_start_deg.to_radians();
        self.pivot = ground + Vec3::Y * tuning.pivot_height_m;
        self.aim = Vec3::Y * (tuning.focus_height_m - tuning.pivot_height_m);
        self.distance = tuning.distance_m;
        self.fall_top = ground.y;
    }

    /// Turns the pitch by look input `look_y` (counts, +up), between the floor and `pitch_max_deg`.
    fn look(&mut self, tuning: &CameraTuning, look_y: f32) {
        self.pitch = (self.pitch - look_y * tuning.look_sensitivity_rad)
            .clamp(pitch_floor(tuning), tuning.pitch_max_deg.to_radians());
    }

    /// The eye for the orbit's `yaw`.
    fn eye(&self, yaw: f32) -> Vec3 {
        self.pivot - orientation(yaw, self.pitch) * Vec3::NEG_Z * self.distance
    }
}

pub struct CameraRigPlugin;

impl Plugin for CameraRigPlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<CameraTuning>(app, "camera");
        app.add_message::<CameraCut>()
            .add_systems(Startup, spawn_camera)
            .add_systems(
                PreUpdate,
                view_from_fixed_camera.in_set(InputSystems::Edges),
            )
            .add_systems(PostUpdate, follow_cat.before(TransformSystems::Propagate));
        add_scenes(app);
    }
}

/// A scene's fixed camera is what its stick is aimed by: `ViewYaw` follows where it looks.
fn view_from_fixed_camera(
    mut view: ResMut<ViewYaw>,
    cameras: Query<&Transform, (With<FixedCamera>, With<Camera3d>)>,
) {
    if let Some(camera) = cameras.iter().next() {
        let forward = camera.forward().as_vec3();
        if Vec2::new(forward.x, forward.z).length_squared() > 1e-12 {
            view.0 = yaw_of(forward);
        }
    }
}

fn spawn_camera(mut commands: Commands, tuning: Res<CameraTuning>) {
    commands.spawn((
        Name::new("Camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: tuning.fov_base_deg.to_radians(),
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        Msaa::Sample4,
        CameraRig::default(),
        Transform::from_translation(CAT_SPAWN + Vec3::new(0.0, 2.5, 5.0))
            .looking_at(CAT_SPAWN, Vec3::Y),
    ));
}

/// The lowest pitch, radians: at full distance the eye is `eye_min_height_m` above the cat's ground point,
/// and pulled in it is higher still.
fn pitch_floor(tuning: &CameraTuning) -> f32 {
    let drop = tuning.pivot_height_m - tuning.eye_min_height_m;
    -(drop / tuning.distance_m.max(1e-3)).clamp(-1.0, 1.0).asin()
}

/// The aim's vertical framing shift for a state and the fall so far, m: up on a ledge, down on a long fall.
fn wanted_shift(tuning: &CameraTuning, state: MoveState, fall_m: f32) -> f32 {
    match state {
        MoveState::LedgeHang | MoveState::ClimbUp | MoveState::WallScramble => tuning.ledge_raise_m,
        _ => {
            -tuning.drop_lower_m
                * smoothstep(tuning.drop_min_height_m, tuning.drop_full_height_m, fall_m)
        }
    }
}

/// The horizontal lead for a velocity: the heading scaled by speed, capped at `look_ahead_m`.
fn wanted_ahead(tuning: &CameraTuning, velocity: Vec3) -> Vec3 {
    let flat = Vec3::new(velocity.x, 0.0, velocity.z);
    let share = (flat.length() / tuning.look_ahead_full_mps.max(1e-3)).min(1.0);
    flat.normalize_or_zero() * tuning.look_ahead_m * share
}

/// The field of view for a velocity, degrees: wider with horizontal speed only.
fn wanted_fov(tuning: &CameraTuning, velocity: Vec3) -> f32 {
    let wide = smoothstep(0.0, tuning.fov_full_speed_mps, velocity.xz().length());
    tuning.fov_base_deg + (tuning.fov_max_deg - tuning.fov_base_deg) * wide
}

/// The pivot-to-eye distance one frame on: eased towards what is `open`, but by at most
/// `collision_speed_mps` × `dt` either way.
fn approach_distance(tuning: &CameraTuning, distance: f32, open: f32, dt: f32) -> f32 {
    let step = tuning.collision_speed_mps * dt;
    distance + ((open - distance) * ease(dt, tuning.follow_s)).clamp(-step, step)
}

/// The camera's rotation for a yaw and a downward pitch.
fn orientation(yaw: f32, pitch: f32) -> Quat {
    Quat::from_euler(EulerRot::YXZ, yaw, -pitch, 0.0)
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn follow_cat(
    time: Res<Time>,
    tuning: Res<CameraTuning>,
    input: Res<CatInput>,
    mut view: ResMut<ViewYaw>,
    mut cuts: MessageReader<CameraCut>,
    spatial: SpatialQuery,
    cats: Query<(Entity, &Transform, Option<&Movement>), (With<Cat>, Without<CameraRig>)>,
    children: Query<&Children>,
    mut cameras: Query<
        (&mut Transform, &mut Projection, &mut CameraRig),
        (Without<FixedCamera>, Without<Cat>),
    >,
) {
    let cut = cuts.read().count() > 0;
    let Ok((cat, cat_transform, movement)) = cats.single() else {
        return;
    };
    let dt = time.delta_secs();
    let velocity = movement.map_or(Vec3::ZERO, |m| m.velocity);
    let state = movement.map_or(MoveState::Idle, |m| m.state);
    let grounded = movement.is_none_or(|m| m.grounded);
    let ground = cat_transform.translation;

    let mut ignore = vec![cat];
    ignore.extend(children.iter_descendants(cat));
    let filter = SpatialQueryFilter::from_excluded_entities(ignore);

    for (mut transform, mut projection, mut rig) in &mut cameras {
        let cut = cut || !rig.started;
        if cut {
            // Behind the cat, looking where it faces.
            view.0 = yaw_of(cat_transform.forward().as_vec3());
            rig.cut(&tuning, ground);
        }
        view.0 -= input.look.x * tuning.look_sensitivity_rad;
        rig.look(&tuning, input.look.y);

        rig.fall_top = if grounded {
            ground.y
        } else {
            rig.fall_top.max(ground.y)
        };
        let pivot = ground + Vec3::Y * tuning.pivot_height_m;
        rig.pivot = rig.pivot.lerp(pivot, ease(dt, tuning.follow_s));
        let aim = Vec3::Y * (tuning.focus_height_m - tuning.pivot_height_m)
            + wanted_ahead(&tuning, velocity)
            + Vec3::Y * wanted_shift(&tuning, state, rig.fall_top - ground.y);
        rig.aim = rig.aim.lerp(aim, ease(dt, tuning.aim_s));

        let back = orientation(view.0, rig.pitch) * Vec3::Z;
        let open = spatial
            .cast_shape(
                &Collider::sphere(tuning.collision_radius_m),
                rig.pivot,
                Quat::IDENTITY,
                Dir3::new(back).unwrap_or(Dir3::Z),
                &ShapeCastConfig::from_max_distance(tuning.distance_m),
                &filter,
            )
            .map_or(tuning.distance_m, |hit| {
                hit.distance - tuning.collision_skin_m
            })
            .clamp(tuning.distance_min_m, tuning.distance_m);
        rig.distance = approach_distance(&tuning, rig.distance, open, dt);

        let eye = rig.eye(view.0);
        let look_at = rig.pivot + rig.aim;
        let aim = (look_at - eye).try_normalize().unwrap_or(-back);
        *transform = Transform::from_translation(eye).looking_to(aim, Vec3::Y);

        if let Projection::Perspective(perspective) = &mut *projection {
            let fov = wanted_fov(&tuning, velocity);
            let now = perspective.fov.to_degrees();
            let share = if cut { 1.0 } else { ease(dt, tuning.aim_s) };
            perspective.fov = (now + (fov - now) * share).to_radians();
        }
    }
}

/// Scenes through the game camera: `camera-run` (a gallop, lead and wider view), `camera-ledge` (a jump to a
/// hang and pull-up, the view rising) and `camera-drop` (off a 4 m tower, the view tipping down).
fn add_scenes(app: &mut App) {
    use crate::capture::{AddCaptureScene, CaptureScene, ScriptedInput};
    use std::f32::consts::PI;

    app.add_capture_scene(
        CaptureScene::new("camera-run", vec![0.3, 0.9, 1.5, 2.1, 2.7, 3.3])
            .following()
            .with_inputs(vec![ScriptedInput::at(0.0).moving(Vec2::Y).sprinting()]),
    )
    // Row B box 5 (1.2 m): the charged jump, hang and pull-up of the climb scenes.
    .add_capture_scene(
        CaptureScene::new("camera-ledge", vec![0.3, 0.7, 0.95, 1.4, 1.9, 2.4, 2.9])
            .following()
            .starting_at(Vec3::new(-1.8, 0.3, 15.6), PI)
            .with_inputs(vec![
                ScriptedInput::at(0.1).moving(Vec2::Y).jumping(),
                ScriptedInput::at(0.7),
                ScriptedInput::at(2.0).moving(Vec2::Y),
                ScriptedInput::at(2.3),
            ]),
    )
    // Row F tower 2 (4 m, front edge at z = 42): walk off the front.
    .add_capture_scene(
        CaptureScene::new("camera-drop", vec![0.3, 0.8, 1.0, 1.2, 1.4, 1.7, 2.1, 2.6])
            .following()
            .starting_at(Vec3::new(3.0, 4.3, 43.2), 0.0)
            .with_inputs(vec![ScriptedInput::at(0.0).moving(Vec2::Y)]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_tuning_matches_the_file() {
        let text = std::fs::read_to_string(crate::tuning::tuning_dir().join("camera.ron")).unwrap();
        let file: CameraTuning = ron::from_str(&text).unwrap();
        assert_eq!(file, CameraTuning::default());
    }

    #[test]
    fn ledges_raise_and_only_long_falls_lower_the_framing() {
        let t = CameraTuning::default();
        assert_eq!(wanted_shift(&t, MoveState::LedgeHang, 0.0), t.ledge_raise_m);
        assert_eq!(wanted_shift(&t, MoveState::ClimbUp, 0.0), t.ledge_raise_m);
        assert_eq!(wanted_shift(&t, MoveState::Airborne, 0.0), 0.0);
        // A hop's fall, however fast, leaves the framing be.
        assert_eq!(
            wanted_shift(&t, MoveState::Airborne, t.drop_min_height_m),
            0.0
        );
        assert_eq!(
            wanted_shift(&t, MoveState::Airborne, t.drop_full_height_m),
            -t.drop_lower_m
        );
        assert_eq!(wanted_shift(&t, MoveState::Gallop, 0.0), 0.0);
    }

    #[test]
    fn lead_follows_the_heading_and_caps() {
        let t = CameraTuning::default();
        assert_eq!(wanted_ahead(&t, Vec3::ZERO), Vec3::ZERO);
        let slow = wanted_ahead(&t, Vec3::new(0.0, 5.0, -t.look_ahead_full_mps / 2.0));
        assert!((slow.length() - t.look_ahead_m / 2.0).abs() < 1e-5 && slow.y == 0.0);
        let fast = wanted_ahead(&t, Vec3::new(30.0, 0.0, 0.0));
        assert!((fast - Vec3::X * t.look_ahead_m).length() < 1e-5);
    }

    #[test]
    fn fov_follows_horizontal_speed_only() {
        let t = CameraTuning::default();
        assert_eq!(wanted_fov(&t, Vec3::new(0.0, -12.0, 0.0)), t.fov_base_deg);
        assert_eq!(
            wanted_fov(&t, Vec3::new(t.fov_full_speed_mps, -12.0, 0.0)),
            t.fov_max_deg
        );
    }

    #[test]
    fn collision_pull_in_is_bounded_per_frame() {
        let t = CameraTuning::default();
        for dt in [1.0 / 144.0, 1.0 / 60.0, 1.0 / 20.0] {
            let bound = t.collision_speed_mps * dt + 1e-6;
            // A wall right behind the pivot, then gone again.
            let mut distance = t.distance_m;
            for _ in 0..(10.0 / dt) as usize {
                let next = approach_distance(&t, distance, t.distance_min_m, dt);
                assert!(next < distance + 1e-6 && distance - next <= bound, "{dt}");
                distance = next;
            }
            assert!((distance - t.distance_min_m).abs() < 1e-3);
            for _ in 0..(10.0 / dt) as usize {
                let next = approach_distance(&t, distance, t.distance_m, dt);
                assert!(next > distance - 1e-6 && next - distance <= bound, "{dt}");
                distance = next;
            }
            assert!((distance - t.distance_m).abs() < 1e-3);
        }
    }

    #[test]
    fn the_pitch_floor_keeps_the_eye_above_the_ground() {
        let t = CameraTuning::default();
        let ground = Vec3::new(2.0, 1.5, -3.0);
        let mut rig = CameraRig::default();
        rig.cut(&t, ground);
        // Looking all the way up: the pitch stops at the floor.
        rig.look(&t, 1e6);
        assert_eq!(rig.pitch, pitch_floor(&t));
        assert!(rig.pitch < 0.0);
        for distance in [t.distance_min_m, 1.7, t.distance_m] {
            rig.distance = distance;
            for yaw in [0.0, 1.0, -2.5] {
                let eye = rig.eye(yaw);
                assert!(eye.y >= ground.y + t.eye_min_height_m - 1e-5, "{eye}");
            }
        }
        rig.distance = t.distance_m;
        assert!((rig.eye(0.0).y - ground.y - t.eye_min_height_m).abs() < 1e-5);
        // And all the way down, at the top limit.
        rig.look(&t, -1e6);
        assert_eq!(rig.pitch, t.pitch_max_deg.to_radians());
    }

    #[test]
    fn strafing_with_the_lead_keeps_the_heading() {
        use crate::input::stick_world;
        let t = CameraTuning::default();
        let view = ViewYaw(0.3);
        let input = CatInput {
            move_dir: Vec2::X,
            ..default()
        };
        let heading = stick_world(&input, view).normalize();
        // Strafing sideways: the lead builds up to the side, so the camera aims off the view yaw.
        let side = orientation(view.0, 0.0) * Vec3::X;
        let mut rig = CameraRig::default();
        rig.cut(&t, Vec3::ZERO);
        rig.distance = t.distance_min_m;
        let mut drift = 0.0f32;
        for _ in 0..200 {
            rig.aim = rig
                .aim
                .lerp(wanted_ahead(&t, side * 6.0), ease(1.0 / 60.0, t.aim_s));
            let aim = rig.pivot + rig.aim - rig.eye(view.0);
            drift = drift.max((yaw_of(aim) - view.0).abs());
            // The heading is read from `ViewYaw` alone, whatever the eye does.
            assert!((stick_world(&input, view).normalize() - heading).length() < 1e-6);
        }
        assert!(drift > 0.01, "{drift}");
        assert!((heading - Vec2::new(view.0.cos(), -view.0.sin())).length() < 1e-6);
    }

    #[test]
    fn yaw_zero_looks_along_minus_z() {
        let forward = orientation(0.0, 0.0) * Vec3::NEG_Z;
        assert!(forward.abs_diff_eq(Vec3::NEG_Z, 1e-6));
        let down = orientation(0.0, 0.5) * Vec3::NEG_Z;
        assert!(down.y < 0.0);
        assert!((yaw_of(orientation(0.7, 0.3) * Vec3::NEG_Z) - 0.7).abs() < 1e-5);
    }
}
