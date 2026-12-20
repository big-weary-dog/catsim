//! The physics cat in the game: P (or `--physcat` on the command line) swaps the animated cat for the
//! 31-body physcat body (`physcat::Live::on31`, `Tree::anatomy31`), standing where the animated cat stood
//! and facing its way. The body steps on the reduced-coordinate solver (`physcat::aba`) at `PHYSICS_HZ` in
//! `FixedUpdate`, against the level's own static colliders (`layout`); `--physcat-engine avian` puts it back
//! on avian, on its own flat ground. A second skinned cat mesh follows its segments. O shoves it sideways
//! (from the camera's right); I tips it onto its left side and U tips it onto its back (pure torque impulses
//! through the plant's external-force path). When `physcat::getup`'s down detector fires, get-up takes over
//! until it hands back to stance.
//!
//! Only the level's static colliders touch the cat: nothing dynamic or kinematic pushes it, and it does not
//! yet push dynamic bodies (the hidden animated cat's among them). The body takes the level as it is
//! when it is built, and is built again when a collider comes or goes.
//!
//! While it is on, the animated cat stays where it was, hidden, and the camera keeps following it; the
//! player's move input goes to the body as a commanded speed and heading instead (the standing controller
//! holds still until walking lands). The physics wall time per frame is logged every `REPORT_S`.
//!
//! Capture scenes `physcat-stand`, `physcat-shove`, `physcat-shove-getup`, `physcat-tip-left`,
//! `physcat-tip-back`, `physcat-ledge` and `physcat-slope` switch it on at their start, and the next scene
//! switches it off. `physcat-slope` puts a tilted slab on the floor for its length (the courses have no
//! slopes).

use std::collections::HashMap;
use std::time::Instant;

use avian3d::prelude::{Collider, Friction, LinearVelocity, RigidBody, SimpleCollider};
use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;

use crate::capture::{AddCaptureScene, CaptureScene, SceneEnded, SceneStarted, ScriptedInput};
use crate::cat::skeleton::{BONES, rest_root_space, spawn_skeleton};
use crate::cat::{Cat, CatBones, mesh};
use crate::input::{CatInput, InputSystems, ViewYaw, stick_world};
use crate::physcat::aba::world::Obstacle;
use crate::physcat::body::{BODY, FORE_PAW_RADIUS_M, REAR};
use crate::physcat::clips::{GetupHandle, NextLevel};
use crate::physcat::control::{Intent, SegmentState, paw_centre};
use crate::physcat::learn::walk::Policy;
use crate::physcat::plant::{BoxGround, ENGINE_ENV, ENGINE_FLAG, Engine, Layout};
use crate::physcat::{DROP_M, Live, PHYSICS_HZ, WALK_MPS, gains, standing};
use crate::telemetry::record::GroundProbe;

const TOGGLE_KEY: KeyCode = KeyCode::KeyP;
const SHOVE_KEY: KeyCode = KeyCode::KeyO;
const TIP_SIDE_KEY: KeyCode = KeyCode::KeyI;
const TIP_BACK_KEY: KeyCode = KeyCode::KeyU;
/// The shove: a velocity change to both trunk halves, m/s, as `p-push-strong`'s pushes.
const SHOVE_MPS: f32 = 0.5;
/// Torque impulses (N·m·s, about the trunk's +Z axis -> left side down) to tip the cat onto its left side
/// or onto its back.
const TIP_SIDE_NMS: f32 = 0.50;
const TIP_BACK_NMS: f32 = 0.62;
/// How often the physics time is logged, s of game time.
const REPORT_S: f32 = 5.0;
/// When `physcat-shove` shoves, s into the scene: the body has stood a second.
const SCENE_SHOVE_S: f32 = 1.0;
/// Clip frames per second in the capture scenes.
const CLIP_FPS: f32 = 20.0;
/// `physcat-ledge`'s ledge: home's `ledge-1`, its top's height and the z of its -Z edge, and the x the cat
/// stands at.
const LEDGE_TOP_M: f32 = 1.0;
const LEDGE_EDGE_Z: f32 = -4.75;
const LEDGE_X: f32 = 8.0;
/// How far the fore paws' fronts reach past the ledge's edge, m: `p-ledge-+3mm`'s overhang.
const LEDGE_OVERHANG_M: f32 = 0.003;
/// `physcat-slope`'s slab: its tilt (rising towards -Z, the way the cat faces) [E: a gentle ramp], its
/// size, and its centre, on open floor south of home's start.
const SLOPE_DEG: f32 = 10.0;
const SLOPE_SIZE: Vec3 = Vec3::new(1.5, 0.1, 2.0);
const SLOPE_AT: Vec3 = Vec3::new(0.0, 0.15, 8.0);
/// The culling of the level (`Cull`), m. The farthest any of the cat's shapes reaches from its rear half's
/// origin [E: nose to tail tip is about 0.75 m in the standing pose, `cat_reach_is_inside_the_bound`].
const REACH_M: f32 = 1.0;
/// How far the rear half may move from where the list was built before it is built again.
const MOVE_M: f32 = 0.5;
/// The most the rear half moves in one physics step, checked each step: 0.25 m at 240 Hz is 60 m/s, past
/// any fall in the courses (8 m: 12.5 m/s).
const TRAVEL_M: f32 = 0.25;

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
        .add_systems(Update, (scene_switch, switch, pose_mesh, carry_cat).chain())
        .add_systems(FixedUpdate, step)
        // The body standing, from its drop, and taking a sideways shove after standing a second, framed
        // close from behind and to its right on the open floor at the home start.
        .add_capture_scene(close(CaptureScene::new("physcat-stand", clip(3.0))))
        .add_capture_scene(close(CaptureScene::new("physcat-shove", clip(4.0))))
        // Shove, fall, and get-up back to standing, plus left-side and back tips via torque impulses.
        .add_capture_scene(close(CaptureScene::new("physcat-shove-getup", clip(6.0))))
        .add_capture_scene(close(CaptureScene::new("physcat-tip-left", clip(6.0))))
        .add_capture_scene(close(CaptureScene::new("physcat-tip-back", clip(6.0))))
        // The learned walk (run with `--physcat-policy`): forward, a turn left, forward, under the game camera.
        .add_capture_scene(
            CaptureScene::new("physcat-walk", clip(10.0))
                .starting_at(Vec3::new(0.0, 0.3, 0.0), 0.0)
                .following()
                .with_inputs(vec![
                    ScriptedInput {
                        move_dir: Vec2::Y,
                        ..ScriptedInput::at(1.0)
                    },
                    ScriptedInput {
                        move_dir: Vec2::new(-1.0, 1.0).normalize(),
                        ..ScriptedInput::at(5.0)
                    },
                    ScriptedInput {
                        move_dir: Vec2::new(-1.0, 0.0),
                        ..ScriptedInput::at(7.0)
                    },
                ]),
        )
        // Standing on `ledge-1`'s edge, its fore paws just over it, framed from the side.
        .add_capture_scene(
            CaptureScene::new("physcat-ledge", clip(3.0))
                .starting_at(Vec3::new(LEDGE_X, LEDGE_TOP_M + 0.3, ledge_start_z()), 0.0)
                .with_camera(
                    Vec3::new(LEDGE_X + 0.9, LEDGE_TOP_M + 0.25, LEDGE_EDGE_Z - 0.2),
                    Vec3::new(LEDGE_X, LEDGE_TOP_M + 0.1, LEDGE_EDGE_Z + 0.15),
                ),
        )
        // Standing facing up the slab, framed from the side.
        .add_capture_scene(
            CaptureScene::new("physcat-slope", clip(3.0))
                .starting_at(SLOPE_AT + Vec3::Y * 0.35, 0.0)
                .with_camera(
                    SLOPE_AT + Vec3::new(1.0, 0.3, -0.1),
                    SLOPE_AT + Vec3::new(0.0, 0.15, 0.0),
                ),
        );
    }
}

/// The z `physcat-ledge` starts the cat at, so its fore paws' fronts reach `LEDGE_OVERHANG_M` past the edge.
fn ledge_start_z() -> f32 {
    let front = BODY
        .standing_paws()
        .iter()
        .map(|c| c.z - FORE_PAW_RADIUS_M)
        .fold(f32::INFINITY, f32::min);
    LEDGE_EDGE_Z - LEDGE_OVERHANG_M - front
}

/// The tilted slab `physcat-slope` stands on, while it runs.
#[derive(Component)]
struct Slope;

/// The flag that gives the learned walk's policy file (`tools/learn/export_walk.py`), and the environment
/// variable that does when it is absent. With one the body is the learned cat: it walks by itself, the move
/// input is its asked speed and heading.
pub const POLICY_FLAG: &str = "--physcat-policy";
const POLICY_ENV: &str = "CATSIM_WALK_POLICY";

fn policy_path() -> Option<std::path::PathBuf> {
    let args: Vec<String> = std::env::args().collect();
    match args.iter().position(|a| a == POLICY_FLAG) {
        Some(i) => args.get(i + 1).map(Into::into),
        None => std::env::var_os(POLICY_ENV).map(Into::into),
    }
}

/// The engine the game's body steps on: the reduced-coordinate solver on the level, unless the command
/// line or the environment names one (`Engine::current`); avian steps on its own flat ground.
fn engine() -> Engine {
    let named =
        std::env::args().any(|a| a == ENGINE_FLAG) || std::env::var_os(ENGINE_ENV).is_some();
    if named {
        Engine::current()
    } else {
        Engine::Aba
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
    /// Physics steps owed to fixed time, in steps.
    owed: f32,
    /// The level was changed (a collider came or went) since the body was built.
    stale: bool,
    intent: Intent,
    /// A shove waiting for the next step, game world, m/s.
    shove: Vec3,
    /// A roll torque impulse waiting for the next step, about the cat's trunk +Z axis, N·m·s.
    tip_roll: f32,
    /// Seconds into the running capture scene, for its shove or tip.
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
    /// The physics time of the frame under way, over its fixed ticks.
    frame_ms: f64,
    total_ms: f64,
    max_ms: f64,
    game_s: f32,
}

/// The stepped body, while it shows, and its culled level on the ABA. `Live` holds an `App`, which is not
/// `Send`.
#[derive(Default)]
struct LiveCat(Option<Body>);

struct Body {
    /// Walks by itself (the learned policy): the animated cat is carried along under it, for the camera.
    learned: bool,
    live: Live,
    cull: Option<Cull>,
    getup: Option<GetupHandle>,
}

/// The level culled to the colliders near the cat. Each obstacle keeps its slot in the solver's list while
/// it stays near, so the solver's warm starts (keyed by slot) carry on; a slot that leaves is reused by the
/// next obstacle to come near, and slot 0 (the plant's platform) always holds the level's first collider.
/// Every collider whose bounds meet the cube of half-size `REACH_M + MOVE_M + TRAVEL_M` about `centre` is
/// in, so none the cat can touch before the next rebuild is left out.
struct Cull {
    level: Vec<Obstacle>,
    /// Each obstacle's bounds, body frame.
    bounds: Vec<(Vec3, Vec3)>,
    /// The level index in each slot.
    slots: Vec<usize>,
    centre: Vec3,
    next: NextLevel,
}

impl Cull {
    fn new(level: Vec<Obstacle>, centre: Vec3) -> Self {
        let bounds = level
            .iter()
            .map(|o| {
                let b = o.collider.aabb(o.at.as_vec3(), o.rot.as_quat(), 0.0);
                (b.min, b.max)
            })
            .collect();
        let mut cull = Self {
            level,
            bounds,
            slots: Vec::new(),
            centre,
            next: NextLevel::default(),
        };
        cull.slots = cull.near(centre);
        cull
    }

    /// The level's first collider, then every one whose bounds meet the cube about `centre`, in level order.
    fn near(&self, centre: Vec3) -> Vec<usize> {
        let half = Vec3::splat(REACH_M + MOVE_M + TRAVEL_M);
        let (lo, hi) = (centre - half, centre + half);
        (0..self.level.len())
            .filter(|&i| {
                let (a, b) = self.bounds[i];
                i == 0 || (a.cmple(hi).all() && lo.cmple(b).all())
            })
            .collect()
    }

    /// The solver's list.
    fn obstacles(&self) -> Vec<Obstacle> {
        self.slots.iter().map(|&i| self.level[i].clone()).collect()
    }

    /// Builds the list again about `rear` once it is `MOVE_M` from the last centre.
    fn follow(&mut self, rear: Vec3) {
        if rear.distance(self.centre) <= MOVE_M {
            return;
        }
        self.centre = rear;
        let near = self.near(rear);
        let mut fresh = near.iter().filter(|i| !self.slots.contains(i));
        let mut slots = self.slots.clone();
        for slot in slots.iter_mut().skip(1) {
            if !near.contains(slot)
                && let Some(&i) = fresh.next()
            {
                *slot = i;
            }
        }
        slots.extend(fresh);
        if slots != self.slots {
            self.slots = slots;
            self.next.set(self.obstacles());
        }
    }
}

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
    if keys.just_pressed(TIP_SIDE_KEY) && view.root.is_some() {
        view.tip_roll += TIP_SIDE_NMS;
    }
    if keys.just_pressed(TIP_BACK_KEY) && view.root.is_some() {
        view.tip_roll += TIP_BACK_NMS;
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
#[expect(clippy::too_many_arguments, reason = "a Bevy system")]
fn scene_switch(
    mut commands: Commands,
    time: Res<Time>,
    view_yaw: Res<ViewYaw>,
    mut started: MessageReader<SceneStarted>,
    mut ended: MessageReader<SceneEnded>,
    mut view: ResMut<PhysView>,
    mut live: NonSendMut<LiveCat>,
    slopes: Query<Entity, With<Slope>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for s in started.read() {
        for slope in &slopes {
            commands.entity(slope).despawn();
        }
        if s.name == "physcat-slope" {
            commands.spawn((
                Name::new("Slope"),
                Slope,
                Mesh3d(meshes.add(Cuboid::from_size(SLOPE_SIZE))),
                MeshMaterial3d(materials.add(Color::srgb(0.70, 0.72, 0.78))),
                Transform::from_translation(SLOPE_AT)
                    .with_rotation(Quat::from_rotation_x(SLOPE_DEG.to_radians())),
                RigidBody::Static,
                Collider::cuboid(SLOPE_SIZE.x, SLOPE_SIZE.y, SLOPE_SIZE.z),
            ));
        }
        let physcat = s.name.starts_with("physcat-");
        if physcat && let Some(body) = live.0.take() {
            // A fresh body, dropped where the scene put the animated cat.
            view.timing.report(body.live.fell_at());
        }
        view.wanted = physcat;
        view.scene = physcat.then(|| (s.name.clone(), -time.delta_secs()));
    }
    for e in ended.read() {
        if view.scene.as_ref().is_some_and(|(n, _)| *n == e.name)
            && let Some(body) = live.0.as_mut()
        {
            view.timing.report(body.live.fell_at());
            log_pose(&mut body.live, view.placement, body.getup.as_ref());
        }
    }
    let dt = time.delta_secs();
    let Some((name, t)) = view.scene.as_mut() else {
        return;
    };
    let before = *t;
    *t += dt;
    if before < SCENE_SHOVE_S && SCENE_SHOVE_S <= *t {
        match name.as_str() {
            "physcat-shove" | "physcat-shove-getup" => view.shove += shove(*view_yaw),
            "physcat-tip-left" => view.tip_roll += TIP_SIDE_NMS,
            "physcat-tip-back" => view.tip_roll += TIP_BACK_NMS,
            _ => {}
        }
    }
}

/// What the level offers the body: each collider, its pose (a `Transform`, since a block spawned this
/// frame has no `GlobalTransform` yet), body and friction.
type LevelItem<'a> = (
    &'a Collider,
    &'a Transform,
    &'a RigidBody,
    Option<&'a Friction>,
);

/// Shows or hides the body to match `wanted`, and builds it again on a changed level.
#[expect(clippy::too_many_arguments, reason = "a Bevy system")]
fn switch(
    mut commands: Commands,
    mut view: ResMut<PhysView>,
    mut live: NonSendMut<LiveCat>,
    mut cats: Query<(&Transform, &mut Visibility), With<Cat>>,
    level: Query<LevelItem, Without<Cat>>,
    added: Query<(), (Added<Collider>, Without<Cat>)>,
    mut removed: RemovedComponents<Collider>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let Ok((cat, mut shown)) = cats.single_mut() else {
        return;
    };
    view.stale |= !added.is_empty() | (removed.read().count() > 0);
    let showing = view.root.is_some() && live.0.is_some();
    if view.wanted == showing && !(showing && view.stale) {
        return;
    }
    if let Some(root) = view.root.take() {
        commands.entity(root).despawn();
    }
    if let Some(body) = live.0.take() {
        view.timing.report(body.live.fell_at());
    }
    if !view.wanted {
        *shown = Visibility::Inherited;
        return;
    }
    *shown = Visibility::Hidden;
    let (yaw, _, _) = cat.rotation.to_euler(EulerRot::YXZ);
    // The learned walk cannot stand still, so in the game it starts facing away from the home start's
    // stairs (-Z), onto open floor.
    let yaw = if policy_path().is_some() && view.scene.is_none() {
        yaw + std::f32::consts::PI
    } else {
        yaw
    };
    view.placement =
        Transform::from_translation(cat.translation).with_rotation(Quat::from_rotation_y(yaw));
    if view.rest.is_empty() {
        view.rest = rest_root_space();
    }
    let built = Instant::now();
    let (body, ground) = match engine() {
        // avian keeps its own flat ground, as before the level was taken in.
        Engine::Avian => (
            Body {
                learned: false,
                live: Live::new(gains()),
                cull: None,
                getup: None,
            },
            "avian, its own ground".to_string(),
        ),
        Engine::Aba => {
            let (placement, mut layout) = place(view.placement, policy_path().is_some(), |p| {
                layout(p, &level)
            });
            view.placement = placement;
            let n = layout.boxes.len();
            let rear = standing(0.0, DROP_M, layout.floor, Vec3::ZERO).pose[REAR].0;
            let mut cull = Cull::new(std::mem::take(&mut layout.boxes), rear);
            layout.boxes = cull.obstacles();
            let near = layout.boxes.len();
            let (live, next, getup, label) = match policy_path() {
                Some(path) => {
                    let policy = Policy::load(&path).unwrap_or_else(|e| panic!("{e}"));
                    let (live, next) =
                        Live::learned(policy, &layout).unwrap_or_else(|e| panic!("{e}"));
                    (
                        live,
                        next,
                        None,
                        format!("learned walk from {}", path.display()),
                    )
                }
                None => {
                    let (live, next, getup) = Live::on31(gains(), &layout);
                    (live, next, Some(getup), "aba 31-body".to_string())
                }
            };
            cull.next = next;
            (
                Body {
                    learned: getup.is_none(),
                    live,
                    cull: Some(cull),
                    getup,
                },
                format!("{label}, {near} of {n} level colliders near"),
            )
        }
    };
    live.0 = Some(body);
    info!(
        "physcat: on ({ground}), body built in {:.1} ms",
        built.elapsed().as_secs_f64() * 1e3
    );
    let root = commands
        .spawn((Name::new("Physcat"), view.placement, Visibility::default()))
        .id();
    let bones = spawn_skeleton(&mut commands, root);
    mesh::spawn_mesh(&mut commands, root, &bones, &mut meshes, &mut materials);
    view.root = Some(root);
    view.owed = 0.0;
    view.stale = false;
    view.intent = Intent::default();
    view.timing = Timing::default();
}

/// The level in the body's frame (the game's, moved by `placement`'s inverse): each static collider as an
/// obstacle. Kinematic and dynamic bodies are left out: the plant moves only its first obstacle, as the
/// harness's platform. The floor
/// is the highest ground under the standing paws, so none spawns inside a slope or a step.
fn layout(placement: Transform, level: &Query<LevelItem, Without<Cat>>) -> Layout {
    layout_of(placement, level.iter())
}

/// The body's frame and its level: `placement`, and for the learned walk `placement` lowered onto the
/// ground under the cat. The policy observes its trunk's height from y = 0 (`walk::observe`), as on the
/// floor it trained on, so its floor must be y = 0 at the start; the animated cat's root is ~0.3 m up.
fn place(
    placement: Transform,
    learned: bool,
    layout: impl Fn(Transform) -> Layout,
) -> (Transform, Layout) {
    let first = layout(placement);
    if !learned || first.floor == 0.0 {
        return (placement, first);
    }
    let grounded = placement.with_translation(placement.translation + Vec3::Y * first.floor);
    (grounded, layout(grounded))
}

/// `layout` from the level's items, however they are held.
fn layout_of<'a>(placement: Transform, level: impl Iterator<Item = LevelItem<'a>>) -> Layout {
    let to_body = placement.compute_affine().inverse();
    let turn = placement.rotation.inverse();
    let boxes: Vec<Obstacle> = level
        .filter(|(_, _, body, _)| **body == RigidBody::Static)
        .map(|(collider, at, _, friction)| Obstacle {
            collider: collider.clone(),
            at: to_body.transform_point3(at.translation).as_dvec3(),
            rot: (turn * at.rotation).as_dquat(),
            vel: DVec3::ZERO,
            friction: friction.copied().unwrap_or_default(),
            ..Obstacle::cuboid(DVec3::ZERO, DVec3::ONE, DQuat::IDENTITY)
        })
        .collect();
    let ground = BoxGround(&boxes);
    let floor = BODY
        .standing_paws()
        .iter()
        .filter_map(|p| ground.height_above(Vec3::new(p.x, 0.0, p.z)))
        .map(|h| -h)
        .reduce(f32::max)
        .unwrap_or(0.0);
    Layout {
        boxes,
        offset: Vec3::ZERO,
        floor,
    }
}

/// Steps the body with fixed time.
fn step(time: Res<Time<Fixed>>, mut view: ResMut<PhysView>, mut live: NonSendMut<LiveCat>) {
    let Some(Body { live, cull, .. }) = live.0.as_mut() else {
        return;
    };
    let view = &mut *view;
    view.owed += time.delta_secs() * PHYSICS_HZ as f32;
    let steps = view.owed.floor() as u32;
    view.owed -= steps as f32;
    let start = Instant::now();
    if view.shove != Vec3::ZERO {
        live.push(view.placement.rotation.inverse() * view.shove);
        view.shove = Vec3::ZERO;
    }
    if view.tip_roll != 0.0 {
        let axis = live.segments()[REAR].rot * Vec3::Z;
        live.torque_impulse(axis * view.tip_roll);
        view.tip_roll = 0.0;
    }
    for _ in 0..steps {
        if let Some(cull) = cull.as_mut() {
            cull.follow(live.segments()[REAR].pos);
        }
        live.step(view.intent);
    }
    let t = &mut view.timing;
    t.steps += steps;
    t.frame_ms += start.elapsed().as_secs_f64() * 1e3;
}

impl Timing {
    /// Closes a frame of `dt` s, and logs every `REPORT_S`.
    fn frame(&mut self, dt: f32, fell_at: Option<f32>) {
        let ms = std::mem::take(&mut self.frame_ms);
        self.frames += 1;
        self.total_ms += ms;
        self.max_ms = self.max_ms.max(ms);
        self.game_s += dt;
        if self.game_s >= REPORT_S {
            self.report(fell_at);
        }
    }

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

/// Puts the mesh's bones on the body's segments, and closes the frame's physics time.
fn pose_mesh(
    time: Res<Time>,
    mut view: ResMut<PhysView>,
    mut live: NonSendMut<LiveCat>,
    roots: Query<&CatBones>,
    mut bones: Query<&mut Transform>,
) {
    let (Some(root), Some(Body { live, .. })) = (view.root, live.0.as_mut()) else {
        return;
    };
    view.timing.frame(time.delta_secs(), live.fell_at());
    let Ok(cat_bones) = roots.get(root) else {
        return;
    };
    if let Some(world) = live.bones() {
        for def in BONES.iter() {
            let at = world.world[def.name];
            let parent = def.parent.map_or(Transform::IDENTITY, |p| world.world[p]);
            let inv = parent.rotation.inverse();
            let local = Transform::from_translation(inv * (at.translation - parent.translation))
                .with_rotation(inv * at.rotation);
            if let Some(Ok(mut t)) = cat_bones.get(def.name).map(|e| bones.get_mut(e)) {
                *t = local;
            }
        }
        return;
    }
    for (name, local) in bone_locals(&live.segments(), &view.rest) {
        if let Some(Ok(mut t)) = cat_bones.get(name).map(|e| bones.get_mut(e)) {
            *t = local;
        }
    }
}

/// With the learned walk the cat goes places: the hidden animated cat is put under it each frame, so the
/// camera rig (which follows that cat) follows the body.
fn carry_cat(
    view: Res<PhysView>,
    mut live: NonSendMut<LiveCat>,
    mut cats: Query<(&mut Transform, Option<&mut LinearVelocity>), With<Cat>>,
) {
    let (
        Some(_),
        Some(Body {
            live,
            learned: true,
            ..
        }),
    ) = (view.root, live.0.as_mut())
    else {
        return;
    };
    let Ok((mut cat, velocity)) = cats.single_mut() else {
        return;
    };
    let s = live.segments();
    let low = (0..4)
        .map(|leg| {
            let (c, r) = paw_centre(&BODY, &s, leg);
            view.placement.transform_point(c).y - r
        })
        .fold(f32::INFINITY, f32::min);
    let rear = view.placement.transform_point(s[REAR].pos);
    let f = view.placement.rotation * s[REAR].rot * Vec3::NEG_Z;
    cat.translation = Vec3::new(rear.x, low, rear.z);
    cat.rotation = Quat::from_rotation_y((-f.x).atan2(-f.z));
    if let Some(mut v) = velocity {
        v.0 = Vec3::ZERO;
    }
}

/// Logs where the body ended: its rear half's origin and heading, each paw's lowest point (game world),
/// and get-up's named measurement when active on the 31-body cat.
fn log_pose(live: &mut Live, placement: Transform, getup: Option<&GetupHandle>) {
    let s = live.segments();
    let rear = placement.transform_point(s[REAR].pos);
    let f = placement.rotation * s[REAR].rot * Vec3::NEG_Z;
    let paws: Vec<String> = (0..4)
        .map(|leg| {
            let (c, r) = paw_centre(&BODY, &s, leg);
            format!("{:.4}", placement.transform_point(c).y - r)
        })
        .collect();
    let getup_str = getup.map_or_else(String::new, |h| {
        let r = h.get();
        let down = r.down.map_or_else(String::new, |d| {
            format!(
                " roll={:.1}° up_y=({:.2},{:.2}) com={:.3}m paws={}",
                d.roll_rad.to_degrees(),
                d.pelvis_up_y,
                d.thorax_up_y,
                d.com_above_paws_m,
                d.paws_loaded,
            )
        });
        format!(
            "; getup engaged={} handoff={} phase={:?} standing={}{down}",
            r.engaged_count, r.handed_off_count, r.phase, r.standing,
        )
    });
    info!(
        "physcat: ended with its rear at ({:.4}, {:.4}, {:.4}), heading {:.2}°, paws' lowest y [{}] m{getup_str}",
        rear.x,
        rear.y,
        rear.z,
        (-f.x).atan2(-f.z).to_degrees(),
        paws.join(", "),
    );
}

/// Each bone's transform in its parent's frame (the root's for the top bone), with every bone at its rest
/// offset in its segment's frame.
pub(crate) fn bone_locals(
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
    /// A held key becomes the body's intent through `take_input`, the same system the game runs, and the
    /// intent turns the learned plant's asked heading (`Plant::set_intent`).
    #[test]
    fn held_keys_become_the_asked_heading() {
        use crate::physcat::plant::Plant;
        let mut app = App::new();
        app.init_resource::<CatInput>()
            .init_resource::<ViewYaw>()
            .insert_resource(PhysView {
                root: Some(Entity::PLACEHOLDER),
                ..default()
            })
            .add_systems(Update, take_input);
        // D (right) with the view facing -Z asks the heading a right turn from -Z.
        app.world_mut().resource_mut::<CatInput>().move_dir = Vec2::X;
        app.update();
        let intent = app.world().resource::<PhysView>().intent;
        assert!(intent.speed > 0.0);
        assert!(
            (intent.heading + std::f32::consts::FRAC_PI_2).abs() < 1e-5,
            "{}",
            intent.heading
        );
        // Released keys keep the heading and ask no speed.
        app.world_mut().resource_mut::<CatInput>().move_dir = Vec2::ZERO;
        app.update();
        assert_eq!(app.world().resource::<PhysView>().intent.speed, 0.0);
        let policy = Policy::load(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/walk/policy.bin"),
        )
        .unwrap();
        let floor = crate::physcat::learn::walk::Setup::at_stance(true, policy.stance)
            .proto
            .aba
            .obstacles
            .clone();
        let mut cat =
            crate::physcat::learn::walk::LearnedCat::new(policy, 0.0, floor, NextLevel::default())
                .unwrap();
        for _ in 0..240 {
            cat.set_intent(0.4, -std::f32::consts::FRAC_PI_2);
            cat.step();
        }
        let s = cat.states();
        let f = s[REAR].rot * Vec3::NEG_Z;
        assert!(f.x > 0.2, "the trunk turned towards +X: {f}");
    }

    use super::*;
    use crate::cat::skeleton::bone_def;

    /// The shipped walk policy on the home course's colliders, built as `switch` builds the game's body
    /// (`layout`, `Cull`, `Live::learned`) at `physcat-walk`'s start, and asked what that scene asks: nothing
    /// for 1 s, then forward, a half turn left at 5 s and a full one at 7 s. It walks the 10 s standing.
    #[test]
    fn shipped_policy_walks_on_the_home_course() {
        let policy = Policy::load(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/walk/policy.bin"),
        )
        .unwrap();
        let file = crate::world::load_or_home(crate::world::HOME_COURSE).expect("the home course");
        let ground = Vec3::new(
            crate::world::GROUND_HALF * 2.0,
            crate::world::GROUND_THICKNESS,
            crate::world::GROUND_HALF * 2.0,
        );
        let mut items: Vec<(Collider, Transform)> = vec![(
            Collider::cuboid(ground.x, ground.y, ground.z),
            Transform::from_xyz(0.0, -ground.y / 2.0, 0.0),
        )];
        for def in &file.blocks {
            let b = def.block();
            items.push((
                Collider::cuboid(b.size.x, b.size.y, b.size.z),
                Transform::from_translation(b.center),
            ));
        }
        let (_, mut layout) = place(Transform::from_xyz(0.0, 0.3, 0.0), true, |p| {
            layout_of(
                p,
                items
                    .iter()
                    .map(|(c, t)| (c, t, &RigidBody::Static, None::<&Friction>)),
            )
        });
        assert!(
            layout.floor.abs() < 1e-6,
            "the floor is at {}",
            layout.floor
        );
        let rear = standing(0.0, DROP_M, layout.floor, Vec3::ZERO).pose[REAR].0;
        let mut cull = Cull::new(std::mem::take(&mut layout.boxes), rear);
        layout.boxes = cull.obstacles();
        let (mut live, next) = Live::learned(policy, &layout).unwrap();
        cull.next = next;
        let seconds = 10.0;
        for step in 0..(seconds * PHYSICS_HZ) as usize {
            let t = step as f32 / PHYSICS_HZ as f32;
            let intent = match t {
                t if t < 1.0 => Intent::default(),
                t if t < 5.0 => Intent {
                    speed: WALK_MPS,
                    heading: 0.0,
                },
                t if t < 7.0 => Intent {
                    speed: WALK_MPS,
                    heading: std::f32::consts::FRAC_PI_4,
                },
                _ => Intent {
                    speed: WALK_MPS,
                    heading: std::f32::consts::FRAC_PI_2,
                },
            };
            cull.follow(live.segments()[REAR].pos);
            live.step(intent);
        }
        assert!(live.fell_at().is_none(), "fell at {:?} s", live.fell_at());
    }

    /// Every bone of the rest pose lies within `REACH_M` of the rear half's origin, with 0.1 m to spare for
    /// the skin and shapes around it.
    #[test]
    fn cat_reach_is_inside_the_bound() {
        let origin = BODY.segments[REAR].origin;
        let far = rest_root_space()
            .values()
            .map(|t| t.translation.distance(origin))
            .fold(0.0, f32::max);
        assert!(far + 0.1 < REACH_M, "reach {far} m");
    }

    /// A level: the ground, a ledge under the cat's fore half, and boxes in a ring 3–20 m out.
    fn level() -> Vec<Obstacle> {
        let mut v = vec![
            Obstacle::cuboid(
                DVec3::new(0.0, -0.5, 0.0),
                DVec3::new(120.0, 1.0, 120.0),
                DQuat::IDENTITY,
            ),
            Obstacle::cuboid(
                DVec3::new(0.0, -0.4, -0.2),
                DVec3::new(1.0, 0.8, 1.0),
                DQuat::IDENTITY,
            ),
        ];
        for k in 0..40 {
            let a = k as f64 * 0.7;
            let r = 3.0 + k as f64 * 0.4;
            v.push(Obstacle::cuboid(
                DVec3::new(r * a.cos(), 0.25, r * a.sin()),
                DVec3::splat(0.5),
                DQuat::IDENTITY,
            ));
        }
        v
    }

    /// The culled level gives the same body as the whole level: the same states after a stand, a shove and
    /// a fall.
    #[test]
    fn culling_changes_nothing() {
        let run = |cull: bool| {
            let layout = Layout {
                boxes: level(),
                offset: Vec3::ZERO,
                floor: 0.0,
            };
            let rear = standing(0.0, DROP_M, 0.0, Vec3::ZERO).pose[REAR].0;
            let mut c = Cull::new(layout.boxes.clone(), rear);
            let culled = Layout {
                boxes: if cull {
                    c.obstacles()
                } else {
                    layout.boxes.clone()
                },
                ..layout
            };
            let (mut live, next) = Live::on(gains(), &culled);
            c.next = next;
            for step in 0..(2.0 * PHYSICS_HZ) as usize {
                if step == PHYSICS_HZ as usize / 2 {
                    live.push(Vec3::X * 2.0);
                }
                if cull {
                    c.follow(live.segments()[REAR].pos);
                }
                live.step(Intent::default());
            }
            (live.segments(), c.slots.len(), c.centre)
        };
        let ((whole, ..), (culled, slots, centre)) = (run(false), run(true));
        assert!(slots < level().len() / 2, "{slots} slots");
        let rear = standing(0.0, DROP_M, 0.0, Vec3::ZERO).pose[REAR].0;
        assert_ne!(centre, rear, "the list was never rebuilt");
        for (a, b) in whole.iter().zip(&culled) {
            assert!(
                a.pos.distance(b.pos) < 1e-6 && a.rot.dot(b.rot).abs() > 1.0 - 1e-6,
                "{a:?} vs {b:?}"
            );
        }
    }

    /// Moving the centre keeps each obstacle that stays near in its slot, keeps slot 0, and takes in every
    /// obstacle that comes near.
    #[test]
    fn follow_keeps_slots() {
        let mut c = Cull::new(level(), Vec3::ZERO);
        let before = c.slots.clone();
        let to = Vec3::new(3.0, 0.0, 0.0);
        c.follow(to);
        assert_eq!(c.slots[0], 0);
        let near = c.near(to);
        for (k, i) in before.iter().enumerate() {
            if near.contains(i) {
                assert_eq!(c.slots[k], *i);
            }
        }
        assert!(near.iter().all(|i| c.slots.contains(i)));
    }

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
