//! The physics cat in the game: P (or `--physcat` on the command line) swaps the animated cat for the
//! physcat body (`physcat::Live`), standing where the animated cat stood and facing its way. The body
//! runs in its own physics app on its own flat ground at `PHYSICS_HZ`, stepped here with game time, and a
//! second skinned cat mesh follows its segments. O shoves it sideways (from the camera's right).
//!
//! While it is on, the animated cat stays where it was, hidden, and the camera keeps following it; the
//! player's move input goes to the body as a commanded speed and heading instead (the standing controller
//! holds still until walking lands). The physics wall time per frame is logged every `REPORT_S`.
//!
//! Capture scenes `physcat-stand` and `physcat-shove` switch it on at their start, and the next scene
//! switches it off.

use std::collections::HashMap;
use std::time::Instant;

use bevy::mesh::skinning::SkinnedMeshInverseBindposes;
use bevy::prelude::*;

use crate::capture::{AddCaptureScene, CaptureScene, SceneEnded, SceneStarted};
use crate::cat::skeleton::{BONES, rest_root_space, spawn_skeleton};
use crate::cat::{Cat, CatBones, mesh};
use crate::input::{CatInput, InputSystems, ViewYaw, stick_world};
use crate::physcat::body::BODY;
use crate::physcat::control::{Intent, SegmentState};
use crate::physcat::{Live, PHYSICS_HZ, WALK_MPS, gains};

const TOGGLE_KEY: KeyCode = KeyCode::KeyP;
const SHOVE_KEY: KeyCode = KeyCode::KeyO;
/// The shove: a velocity change to both trunk halves, m/s, as `p-push-strong`'s pushes.
const SHOVE_MPS: f32 = 0.5;
/// The most physics steps one frame may take, so a stalled frame slows the body instead of stalling the
/// next frames too (a quarter second at 30 fps).
const MAX_STEPS_PER_FRAME: u32 = 16;
/// How often the physics time is logged, s of game time.
const REPORT_S: f32 = 5.0;
/// When `physcat-shove` shoves, s into the scene: the body has stood a second.
const SCENE_SHOVE_S: f32 = 1.0;
/// Clip frames per second in the capture scenes.
const CLIP_FPS: f32 = 20.0;

pub struct PhysViewPlugin;

impl Plugin for PhysViewPlugin {
    fn build(&self, app: &mut App) {
        let wanted = std::env::args().skip(1).any(|a| a == "--physcat");
        let clip = |seconds: f32| -> Vec<f32> {
            (0..(seconds * CLIP_FPS) as usize)
                .map(|i| i as f32 / CLIP_FPS)
                .collect()
        };
        app.insert_resource(PhysView {
            wanted,
            ..default()
        })
        .init_non_send::<LiveCat>()
        .add_systems(
            PreUpdate,
            (read_keys, take_input).chain().after(InputSystems::Edges),
        )
        .add_systems(Update, (scene_switch, switch, step, pose_mesh).chain())
        // The body standing, from its drop, and taking a sideways shove after standing a second, framed
        // close from behind and to its right on the open floor at the home start.
        .add_capture_scene(close(CaptureScene::new("physcat-stand", clip(3.0))))
        .add_capture_scene(close(CaptureScene::new("physcat-shove", clip(4.0))));
    }
}

/// A scene with the cat at the home start facing -Z, and the camera close behind and to its right.
fn close(scene: CaptureScene) -> CaptureScene {
    scene
        .starting_at(Vec3::new(0.0, 0.3, 0.0), 0.0)
        .with_camera(Vec3::new(0.65, 0.45, 0.85), Vec3::new(0.0, 0.13, -0.1))
}

/// The view's state; the body itself is the non-send `LiveCat`.
#[derive(Resource, Default)]
struct PhysView {
    /// Whether the physics cat should be showing.
    wanted: bool,
    /// The physics cat's mesh root, while it shows.
    root: Option<Entity>,
    /// The game transform of the body's own world: the animated cat's ground point and yaw at the switch.
    placement: Transform,
    /// Physics steps owed to game time, in steps.
    owed: f32,
    intent: Intent,
    /// A shove waiting for the next step, game world, m/s.
    shove: Vec3,
    /// Seconds into the running capture scene, for its shove.
    scene: Option<(String, f32)>,
    /// Bone rest transforms in the root's space.
    rest: HashMap<&'static str, Transform>,
    timing: Timing,
}

/// Physics wall time since the last report.
#[derive(Default)]
struct Timing {
    frames: u32,
    steps: u32,
    total_ms: f64,
    max_ms: f64,
    game_s: f32,
}

/// The stepped body, while it shows. `Live` holds an `App`, which is not `Send`.
#[derive(Default)]
struct LiveCat(Option<Live>);

fn read_keys(
    keys: Option<Res<ButtonInput<KeyCode>>>,
    view_yaw: Res<ViewYaw>,
    mut view: ResMut<PhysView>,
) {
    let Some(keys) = keys else {
        return;
    };
    if keys.just_pressed(TOGGLE_KEY) {
        view.wanted = !view.wanted;
    }
    if keys.just_pressed(SHOVE_KEY) && view.root.is_some() {
        view.shove += shove(*view_yaw);
    }
}

/// The shove from the camera's right, game world.
fn shove(view_yaw: ViewYaw) -> Vec3 {
    Quat::from_rotation_y(view_yaw.0) * Vec3::X * SHOVE_MPS
}

/// While the body shows, the player's move input becomes its intent, and the animated cat gets none.
fn take_input(mut input: ResMut<CatInput>, view_yaw: Res<ViewYaw>, mut view: ResMut<PhysView>) {
    if view.root.is_none() {
        return;
    }
    let stick = stick_world(&input, *view_yaw);
    view.intent.speed = stick.length() * WALK_MPS;
    if stick != Vec2::ZERO {
        // Yaw 0 faces -Z, as the game's and the body's; the body's world is turned by the placement.
        let (yaw, _, _) = view.placement.rotation.to_euler(EulerRot::YXZ);
        view.intent.heading = (-stick.x).atan2(-stick.y) - yaw;
    }
    let look = input.look;
    *input = CatInput { look, ..default() };
}

/// Capture scenes named `physcat-*` show the body from their start, and `physcat-shove` shoves it. It
/// stays until the next scene starts, as its last frames are read back after the scene ends.
fn scene_switch(
    time: Res<Time>,
    view_yaw: Res<ViewYaw>,
    mut started: MessageReader<SceneStarted>,
    mut ended: MessageReader<SceneEnded>,
    mut view: ResMut<PhysView>,
    mut live: NonSendMut<LiveCat>,
) {
    for s in started.read() {
        let physcat = s.name.starts_with("physcat-");
        if physcat && let Some(body) = live.0.take() {
            // A fresh body, dropped where the scene put the animated cat.
            view.timing.report(body.fell_at());
        }
        view.wanted = physcat;
        view.scene = physcat.then(|| (s.name.clone(), -time.delta_secs()));
    }
    for e in ended.read() {
        if view.scene.as_ref().is_some_and(|(n, _)| *n == e.name) {
            let fell_at = live.0.as_ref().and_then(Live::fell_at);
            view.timing.report(fell_at);
        }
    }
    let dt = time.delta_secs();
    let Some((name, t)) = view.scene.as_mut() else {
        return;
    };
    let before = *t;
    *t += dt;
    if name == "physcat-shove" && before < SCENE_SHOVE_S && SCENE_SHOVE_S <= *t {
        view.shove += shove(*view_yaw);
    }
}

/// Shows or hides the body to match `wanted`.
#[allow(clippy::too_many_arguments)]
fn switch(
    mut commands: Commands,
    mut view: ResMut<PhysView>,
    mut live: NonSendMut<LiveCat>,
    mut cats: Query<(&Transform, &mut Visibility), With<Cat>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut bindposes: ResMut<Assets<SkinnedMeshInverseBindposes>>,
) {
    let Ok((cat, mut shown)) = cats.single_mut() else {
        return;
    };
    let showing = view.root.is_some() && live.0.is_some();
    if view.wanted == showing {
        return;
    }
    if let Some(root) = view.root.take() {
        commands.entity(root).despawn();
    }
    if let Some(body) = live.0.take() {
        view.timing.report(body.fell_at());
    }
    if !view.wanted {
        *shown = Visibility::Inherited;
        return;
    }
    *shown = Visibility::Hidden;
    let (yaw, _, _) = cat.rotation.to_euler(EulerRot::YXZ);
    view.placement =
        Transform::from_translation(cat.translation).with_rotation(Quat::from_rotation_y(yaw));
    if view.rest.is_empty() {
        view.rest = rest_root_space();
    }
    let built = Instant::now();
    live.0 = Some(Live::new(gains()));
    info!(
        "physcat: on, body built in {:.1} ms",
        built.elapsed().as_secs_f64() * 1e3
    );
    let root = commands
        .spawn((Name::new("Physcat"), view.placement, Visibility::default()))
        .id();
    let bones = spawn_skeleton(&mut commands, root);
    mesh::spawn_mesh(
        &mut commands,
        root,
        &bones,
        &mut meshes,
        &mut materials,
        &mut bindposes,
    );
    view.root = Some(root);
    view.owed = 0.0;
    view.intent = Intent::default();
    view.timing = Timing::default();
}

/// Steps the body with game time, and logs the physics wall time per frame every `REPORT_S`.
fn step(time: Res<Time>, mut view: ResMut<PhysView>, mut live: NonSendMut<LiveCat>) {
    let Some(live) = live.0.as_mut() else {
        return;
    };
    let view = &mut *view;
    view.owed += time.delta_secs() * PHYSICS_HZ as f32;
    let steps = (view.owed.floor() as u32).min(MAX_STEPS_PER_FRAME);
    view.owed = (view.owed - steps as f32).min(1.0);
    let start = Instant::now();
    if view.shove != Vec3::ZERO {
        live.push(view.placement.rotation.inverse() * view.shove);
        view.shove = Vec3::ZERO;
    }
    for _ in 0..steps {
        live.step(view.intent);
    }
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let t = &mut view.timing;
    t.frames += 1;
    t.steps += steps;
    t.total_ms += ms;
    t.max_ms = t.max_ms.max(ms);
    t.game_s += time.delta_secs();
    if t.game_s >= REPORT_S {
        t.report(live.fell_at());
    }
}

impl Timing {
    /// Logs the physics wall time per frame since the last report, and starts again.
    fn report(&mut self, fell_at: Option<f32>) {
        if self.frames == 0 {
            return;
        }
        info!(
            "physcat: physics {:.2} ms/frame mean, {:.2} max, {:.1} steps/frame over {} frames{}",
            self.total_ms / f64::from(self.frames),
            self.max_ms,
            f64::from(self.steps) / f64::from(self.frames),
            self.frames,
            fell_at.map_or(String::new(), |s| format!("; fell at {s:.2} s")),
        );
        *self = Self::default();
    }
}

/// Puts the mesh's bones on the body's segments.
fn pose_mesh(
    view: Res<PhysView>,
    mut live: NonSendMut<LiveCat>,
    roots: Query<&CatBones>,
    mut bones: Query<&mut Transform>,
) {
    let (Some(root), Some(live)) = (view.root, live.0.as_mut()) else {
        return;
    };
    let Ok(cat_bones) = roots.get(root) else {
        return;
    };
    for (name, local) in bone_locals(&live.segments(), &view.rest) {
        if let Some(Ok(mut t)) = cat_bones.get(name).map(|e| bones.get_mut(e)) {
            *t = local;
        }
    }
}

/// Each bone's transform in its parent's frame (the root's for the top bone), with every bone at its rest
/// offset in its segment's frame.
fn bone_locals(
    s: &[SegmentState],
    rest: &HashMap<&'static str, Transform>,
) -> Vec<(&'static str, Transform)> {
    let body = &*BODY;
    let mut world: HashMap<&'static str, Transform> = HashMap::new();
    let mut out = Vec::with_capacity(BONES.len());
    for def in BONES.iter() {
        let i = body.bone_segment[def.name];
        let r = rest[def.name];
        let at = Transform::from_translation(
            s[i].pos + s[i].rot * (r.translation - body.segments[i].origin),
        )
        .with_rotation(s[i].rot * r.rotation);
        let parent = def.parent.map_or(Transform::IDENTITY, |p| world[p]);
        let inv = parent.rotation.inverse();
        out.push((
            def.name,
            Transform::from_translation(inv * (at.translation - parent.translation))
                .with_rotation(inv * at.rotation),
        ));
        world.insert(def.name, at);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cat::skeleton::bone_def;

    /// The body in its rest pose gives every bone its rest transform.
    #[test]
    fn rest_segments_give_rest_bones() {
        let body = &*BODY;
        let s: Vec<SegmentState> = body
            .segments
            .iter()
            .map(|seg| SegmentState {
                pos: seg.origin,
                rot: Quat::IDENTITY,
                vel: Vec3::ZERO,
                ang: Vec3::ZERO,
            })
            .collect();
        for (name, local) in bone_locals(&s, &rest_root_space()) {
            let want = bone_def(name).expect("bone").rest_transform();
            assert!(
                local.translation.distance(want.translation) < 1e-5
                    && local.rotation.dot(want.rotation).abs() > 1.0 - 1e-6,
                "{name}: {local:?} vs {want:?}"
            );
        }
    }
}
