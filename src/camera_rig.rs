//! The camera rig: a third-person orbit camera behind the cat.
//!
//! - **Look.** `CatInput::look` (mouse counts, right stick) turns the orbit: yaw round the cat, pitch up and
//!   down within limits. Yaw lives in `ViewYaw`, which movement reads for "forward"; the look-ahead and
//!   collision move the eye but never `ViewYaw`, so strafing does not curve the cat.
//! - **Follow.** The point it looks at eases after the cat with a slight lag, and leads in the direction of
//!   travel (look-ahead, scaled by speed and smoothed).
//! - **Field of view** widens with speed, so a gallop or a long fall feels fast.
//! - **Framing.** The look-at point shifts up while the cat hangs on or climbs a ledge (the ledge top shows)
//!   and down while it falls (the landing shows), easing in and out.
//! - **Collision.** A sphere is cast from the cat's head to the wanted camera spot; the camera stops short of
//!   anything in between, snaps in at once and eases back out.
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
use crate::tuning::register_tuning;

/// Camera rig tuning, `assets/tuning/camera.ron`.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct CameraTuning {
    /// Turn per mouse count, radians.
    pub look_sensitivity_rad: f32,
    /// Pitch limits, degrees; positive looks down on the cat.
    pub pitch_min_deg: f32,
    pub pitch_max_deg: f32,
    /// Pitch at the start and after a cut, degrees.
    pub pitch_start_deg: f32,
    /// Distance from the look-at point to the camera, m.
    pub distance_m: f32,
    /// How far above the cat's root the look-at point sits, m.
    pub focus_height_m: f32,
    /// Time constant of the follow lag, s. 0 follows rigidly.
    pub follow_lag_s: f32,
    /// How far ahead of the cat the look-at point leads at full speed, m.
    pub look_ahead_m: f32,
    /// Horizontal speed at which the lead is full, m/s.
    pub look_ahead_full_mps: f32,
    /// Time constant of the lead, s.
    pub look_ahead_smooth_s: f32,
    /// Field of view at rest and at `fov_full_speed_mps`, degrees.
    pub fov_base_deg: f32,
    pub fov_max_deg: f32,
    /// Speed at which the field of view is widest, m/s.
    pub fov_full_speed_mps: f32,
    /// Time constant of the field-of-view change, s.
    pub fov_smooth_s: f32,
    /// How far the look-at point rises while hanging on or climbing a ledge, m.
    pub ledge_raise_m: f32,
    /// How far it drops at `drop_full_fall_mps` of fall speed, m (the view tips down to show the ground).
    pub drop_lower_m: f32,
    /// Fall speed below which the framing does not drop, m/s.
    pub drop_min_fall_mps: f32,
    /// Fall speed at which the drop is full, m/s.
    pub drop_full_fall_mps: f32,
    /// Time constant of the framing shift, s.
    pub shift_smooth_s: f32,
    /// Radius of the collision sphere, m.
    pub collision_radius_m: f32,
    /// The camera stops this far short of what it would hit, m.
    pub collision_skin_m: f32,
    /// Time constant of the camera easing back out after a collision, s.
    pub collision_ease_out_s: f32,
    /// A cat further than this from the look-at point in one frame is a teleport: the rig cuts, m.
    pub cut_distance_m: f32,
}

impl Default for CameraTuning {
    fn default() -> Self {
        Self {
            look_sensitivity_rad: 0.0025,
            pitch_min_deg: -25.0,
            pitch_max_deg: 70.0,
            pitch_start_deg: 16.0,
            distance_m: 3.4,
            focus_height_m: 0.4,
            follow_lag_s: 0.12,
            look_ahead_m: 0.9,
            look_ahead_full_mps: 6.0,
            look_ahead_smooth_s: 0.35,
            fov_base_deg: 62.0,
            fov_max_deg: 82.0,
            fov_full_speed_mps: 10.0,
            fov_smooth_s: 0.3,
            ledge_raise_m: 0.7,
            drop_lower_m: 1.2,
            drop_min_fall_mps: 3.0,
            drop_full_fall_mps: 12.0,
            shift_smooth_s: 0.35,
            collision_radius_m: 0.2,
            collision_skin_m: 0.05,
            collision_ease_out_s: 0.45,
            cut_distance_m: 4.0,
        }
    }
}

/// Marks the camera whose pose something else sets (a scripted scene's own camera): the rig leaves it be.
#[derive(Component)]
pub struct FixedCamera;

/// The rig's state, on the camera.
#[derive(Component, Debug, Default)]
struct CameraRig {
    started: bool,
    /// Angle looking down, radians.
    pitch: f32,
    /// The lagged look-at point, before lead and shift.
    focus: Vec3,
    /// The smoothed lead, world offset.
    ahead: Vec3,
    /// The smoothed framing shift, m (up positive).
    shift: f32,
    /// The smoothed share (0..1) of the way to the wanted spot the camera may go.
    clear: f32,
}

pub struct CameraRigPlugin;

impl Plugin for CameraRigPlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<CameraTuning>(app, "camera");
        app.add_systems(Startup, spawn_camera)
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
        if let Some(flat) = Vec2::new(forward.x, forward.z).try_normalize() {
            view.0 = (-flat.x).atan2(-flat.y);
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

/// Exponential smoothing: the share of the gap closed in `dt` with time constant `tau`.
fn ease(dt: f32, tau: f32) -> f32 {
    if tau <= 1e-4 {
        1.0
    } else {
        1.0 - (-dt / tau).exp()
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The look-at point's vertical framing shift wanted for this state and vertical velocity, m.
fn wanted_shift(tuning: &CameraTuning, state: MoveState, vertical_mps: f32) -> f32 {
    match state {
        MoveState::LedgeHang | MoveState::ClimbUp | MoveState::WallScramble => tuning.ledge_raise_m,
        // Falling, including the touch-down's first moments, which the ease carries on a little.
        _ => {
            let fall = -vertical_mps;
            -tuning.drop_lower_m
                * smoothstep(tuning.drop_min_fall_mps, tuning.drop_full_fall_mps, fall)
        }
    }
}

/// The horizontal lead for a velocity: the heading scaled by speed up to `look_ahead_m`.
fn wanted_ahead(tuning: &CameraTuning, velocity: Vec3) -> Vec3 {
    let flat = Vec3::new(velocity.x, 0.0, velocity.z);
    let share = (flat.length() / tuning.look_ahead_full_mps.max(1e-3)).min(1.0);
    flat.normalize_or_zero() * tuning.look_ahead_m * share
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
    spatial: SpatialQuery,
    cats: Query<(Entity, &Transform, Option<&Movement>), (With<Cat>, Without<CameraRig>)>,
    children: Query<&Children>,
    mut cameras: Query<
        (&mut Transform, &mut Projection, &mut CameraRig),
        (Without<FixedCamera>, Without<Cat>),
    >,
) {
    let Ok((cat, cat_transform, movement)) = cats.single() else {
        return;
    };
    let dt = time.delta_secs();
    let velocity = movement.map_or(Vec3::ZERO, |m| m.velocity);
    let state = movement.map_or(MoveState::Idle, |m| m.state);
    let head = cat_transform.translation + Vec3::Y * tuning.focus_height_m;

    let mut ignore = vec![cat];
    ignore.extend(children.iter_descendants(cat));
    let filter = SpatialQueryFilter::from_excluded_entities(ignore);

    for (mut transform, mut projection, mut rig) in &mut cameras {
        let cut = !rig.started || rig.focus.distance(head) > tuning.cut_distance_m;
        if cut {
            // Start behind the cat, looking where it faces.
            let facing = cat_transform.forward().as_vec3();
            view.0 = (-facing.x).atan2(-facing.z);
            rig.pitch = tuning.pitch_start_deg.to_radians();
            rig.focus = head;
            rig.ahead = Vec3::ZERO;
            rig.shift = 0.0;
            rig.clear = 1.0;
            rig.started = true;
        }

        view.0 -= input.look.x * tuning.look_sensitivity_rad;
        rig.pitch = (rig.pitch + input.look.y * -tuning.look_sensitivity_rad).clamp(
            tuning.pitch_min_deg.to_radians(),
            tuning.pitch_max_deg.to_radians(),
        );

        let follow = ease(dt, tuning.follow_lag_s);
        rig.focus = rig.focus.lerp(head, follow);
        let ahead = wanted_ahead(&tuning, velocity);
        rig.ahead = rig.ahead.lerp(ahead, ease(dt, tuning.look_ahead_smooth_s));
        let shift = wanted_shift(&tuning, state, velocity.y);
        rig.shift += (shift - rig.shift) * ease(dt, tuning.shift_smooth_s);

        let look_at = rig.focus + rig.ahead + Vec3::Y * rig.shift;
        let rotation = orientation(view.0, rig.pitch);
        let wanted = look_at - rotation * Vec3::NEG_Z * tuning.distance_m;

        // Cast from the cat's head, not the lagged point, so the camera is never behind a wall the cat is
        // in front of.
        let to_camera = wanted - head;
        let reach = to_camera.length();
        let mut eye = wanted;
        if let Ok(direction) = Dir3::new(to_camera) {
            let hit = spatial.cast_shape(
                &Collider::sphere(tuning.collision_radius_m),
                head,
                Quat::IDENTITY,
                direction,
                &ShapeCastConfig::from_max_distance(reach),
                &filter,
            );
            let open = hit.map_or(1.0, |hit| {
                ((hit.distance - tuning.collision_skin_m) / reach).clamp(0.0, 1.0)
            });
            // Pull in at once, ease back out.
            rig.clear = if open < rig.clear {
                open
            } else {
                rig.clear + (open - rig.clear) * ease(dt, tuning.collision_ease_out_s)
            };
            eye = head + to_camera * rig.clear;
        }

        // Aim from the eye at the look-at point, so a pulled-in camera still looks where the cat is.
        let aim = (look_at - eye)
            .try_normalize()
            .unwrap_or(rotation * Vec3::NEG_Z);
        *transform = Transform::from_translation(eye).looking_to(aim, Vec3::Y);

        if let Projection::Perspective(perspective) = &mut *projection {
            let wide = smoothstep(0.0, tuning.fov_full_speed_mps, velocity.length());
            let wanted_fov =
                tuning.fov_base_deg + (tuning.fov_max_deg - tuning.fov_base_deg) * wide;
            let fov = perspective.fov.to_degrees();
            let fov = if cut {
                wanted_fov
            } else {
                fov + (wanted_fov - fov) * ease(dt, tuning.fov_smooth_s)
            };
            perspective.fov = fov.to_radians();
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
    fn ledge_states_raise_and_falls_lower_the_framing() {
        let t = CameraTuning::default();
        assert_eq!(wanted_shift(&t, MoveState::LedgeHang, 0.0), t.ledge_raise_m);
        assert_eq!(wanted_shift(&t, MoveState::ClimbUp, 0.0), t.ledge_raise_m);
        assert_eq!(wanted_shift(&t, MoveState::Airborne, 0.0), 0.0);
        assert_eq!(
            wanted_shift(&t, MoveState::Airborne, -t.drop_min_fall_mps),
            0.0
        );
        assert_eq!(
            wanted_shift(&t, MoveState::Airborne, -t.drop_full_fall_mps),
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
    fn strafing_with_the_look_ahead_offset_keeps_the_heading() {
        use crate::input::stick_world;
        let t = CameraTuning::default();
        let view = ViewYaw(0.3);
        let input = CatInput {
            move_dir: Vec2::X,
            ..default()
        };
        let heading = stick_world(&input, view).normalize();
        // Strafing sideways: the lead builds up to the side, so a pulled-in camera aims off the view yaw.
        let side = orientation(view.0, 0.0) * Vec3::X;
        let mut ahead = Vec3::ZERO;
        let mut drift = 0.0f32;
        for _ in 0..200 {
            ahead = ahead.lerp(
                wanted_ahead(&t, side * 6.0),
                ease(1.0 / 60.0, t.look_ahead_smooth_s),
            );
            let look_at = ahead;
            // The camera pulled in by a wall, as `follow_cat` does from the head at the origin.
            let wanted = look_at - orientation(view.0, 0.0) * Vec3::NEG_Z * t.distance_m;
            let eye = wanted * 0.4;
            let aim = (look_at - eye).normalize();
            let aimed_yaw = (-aim.x).atan2(-aim.z);
            drift = drift.max((aimed_yaw - view.0).abs());
            // The heading is read from `ViewYaw` alone, whatever the eye does.
            assert!((stick_world(&input, view).normalize() - heading).length() < 1e-6);
        }
        assert!(ahead.length() > 0.5 * t.look_ahead_m);
        // The eye's aim did turn off the view yaw, and the heading stayed the stick's right of it.
        assert!(drift > 0.01, "{drift}");
        assert!((heading - Vec2::new(view.0.cos(), -view.0.sin())).length() < 1e-6);
    }

    #[test]
    fn ease_is_a_share_of_the_gap() {
        assert_eq!(ease(0.016, 0.0), 1.0);
        let e = ease(0.1, 0.1);
        assert!((e - (1.0 - (-1.0f32).exp())).abs() < 1e-6);
    }

    #[test]
    fn yaw_zero_looks_along_minus_z() {
        let forward = orientation(0.0, 0.0) * Vec3::NEG_Z;
        assert!(forward.abs_diff_eq(Vec3::NEG_Z, 1e-6));
        let down = orientation(0.0, 0.5) * Vec3::NEG_Z;
        assert!(down.y < 0.0);
    }
}
