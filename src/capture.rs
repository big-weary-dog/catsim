//! Scripted scenes: `cargo run -- --scene <name|all> --out <dir>` puts the cat at a scene's start,
//! feeds its scripted inputs, saves the frames the scene asks for as `<dir>/<scene>-<NN>.png` (snaps) and
//! `<dir>/<scene>-<view>.png` (views) plus a contact sheet `<dir>/<scene>-sheet.png` (frames tiled left to
//! right), then exits (status 0, or 2 for bad arguments or an unknown scene). `all` runs every registered
//! scene in turn. Any command-line arguments but `--physcat` make the run headless (`default_plugins`).
//!
//! Plugins register scenes from their own files: `app.add_capture_scene(CaptureScene::new("run-turn", ..))`.
//! A scene away from the game camera's view frames itself with `CaptureScene::with_camera`, and moves the
//! camera during the scene with `CaptureScene::with_views`; the others keep the camera where it was, unless
//! they ask for the camera rig with `CaptureScene::following`.
//! Each scene runs on one course: home, or the one it names with `CaptureScene::on_course`, which is made
//! the `ActiveCourse` before the scene starts. The cat starts at the course's start unless the scene says.
//! A scene's inputs write `CatInput` while `InputSource::Scripted` keeps `movement::input` from reading
//! devices, so the cat sees exactly what a player would send.
//!
//! Runs are repeatable: game time advances `1 / CAPTURE_HZ` per frame with one fixed (physics) step per
//! frame, and the first scene starts only once render pipelines are compiled. `--fixed-hz <n>` runs physics
//! at `n` steps per second instead, while frames stay at `CAPTURE_HZ`, as in real play where the two differ.
//! `--telemetry` records each scene and writes `<dir>/<scene>-telemetry.json` (see `telemetry`).
//!
//! `SceneStage` puts a scene on stage and plays its inputs; `analysis::run` uses it too, to run scenes
//! in-process for the checks with no window and no GPU (`gpu_free_plugins`).
//!
//! Each scene's span is announced: `SceneStarted` the frame the cat is placed at its start, `SceneEnded`
//! the frame after its last snap or view is taken (before the frames are saved).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use bevy::app::{PluginGroupBuilder, ScheduleRunnerPlugin};
use bevy::camera::{ImageRenderTarget, RenderTarget};
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, PipelineCache, TextureDimension, TextureFormat};
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
use bevy::render::{ExtractSchedule, MainWorld, RenderApp};
use bevy::time::TimeUpdateStrategy;
use bevy::window::ExitCondition;
use bevy::winit::WinitPlugin;

use crate::camera_rig::FixedCamera;
use crate::input::{CatInput, InputSource, InputSystems};
use crate::movement::place_cat;
use crate::world::{ActiveCourse, HOME_COURSE, LoadedCourse, sync_course};

/// Frames (and fixed steps) per second of game time in capture mode.
pub const CAPTURE_HZ: u32 = 60;
/// Picture size in capture mode, so every run saves the same size of picture.
const CAPTURE_RESOLUTION: (u32, u32) = (1280, 720);
/// Consecutive frames with every pipeline compiled before the first scene starts.
const READY_FRAMES: u32 = 10;
/// Give up waiting for pipelines after this many frames and start anyway.
const MAX_WARMUP_FRAMES: u32 = 3000;
/// Fail if frames are still unsaved this many frames after a scene's last snap.
const MAX_DRAIN_FRAMES: u32 = 600;
/// Widest a contact sheet may get, in pixels; tiles shrink to fit.
const SHEET_MAX_WIDTH: u32 = 4096;
/// Tile width limits on a contact sheet, in pixels.
const TILE_WIDTH_RANGE: (u32, u32) = (160, 480);

/// The held inputs from `at` seconds into a scene until the next entry replaces them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScriptedInput {
    pub at: f32,
    /// Camera-relative move direction, +y forward (`CatInput::move_dir`).
    pub move_dir: Vec2,
    pub prowl: bool,
    pub sprint: bool,
    pub jump: bool,
}

impl ScriptedInput {
    /// Everything released, from `at` seconds.
    pub fn at(at: f32) -> Self {
        Self {
            at,
            move_dir: Vec2::ZERO,
            prowl: false,
            sprint: false,
            jump: false,
        }
    }

    pub fn moving(mut self, dir: Vec2) -> Self {
        self.move_dir = dir;
        self
    }

    pub fn prowling(mut self) -> Self {
        self.prowl = true;
        self
    }

    pub fn sprinting(mut self) -> Self {
        self.sprint = true;
        self
    }

    pub fn jumping(mut self) -> Self {
        self.jump = true;
        self
    }
}

/// A camera move during a scene: from `at` seconds the camera sits at `eye` looking at `target`, and that
/// frame is saved as `<scene>-<name>.png`.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureView {
    pub at: f32,
    pub eye: Vec3,
    pub target: Vec3,
    pub name: String,
}

impl CaptureView {
    /// Where the camera is during this view.
    fn camera(&self) -> Transform {
        Transform::from_translation(self.eye).looking_at(self.target, Vec3::Y)
    }
}

/// One scripted scene.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureScene {
    /// File stem of the output and the name given to `--scene`.
    pub name: String,
    /// The course the scene runs on: a file stem in `assets/courses`.
    pub course: String,
    /// Where the cat starts (world space) and how it is turned (identity faces -Z, upright); `None` is the
    /// course's start.
    pub start: Option<(Vec3, Quat)>,
    /// Input changes over time; before the first entry nothing is held.
    pub inputs: Vec<ScriptedInput>,
    /// Seconds into the scene at which to save a frame, each used once.
    pub snaps: Vec<f32>,
    /// Camera moves, each saving the frame it happens on.
    pub views: Vec<CaptureView>,
    /// Where the camera sits and what it looks at, as (eye, target); `None` keeps the game's camera.
    pub camera: Option<(Vec3, Vec3)>,
    /// Whether the camera rig follows the cat (`camera_rig`); otherwise the camera stays where it was put.
    pub follow: bool,
}

impl CaptureScene {
    pub fn new(name: impl Into<String>, snaps: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            course: HOME_COURSE.into(),
            start: None,
            inputs: Vec::new(),
            snaps,
            views: Vec::new(),
            camera: None,
            follow: false,
        }
    }

    /// Starts the cat at `start` facing `heading` radians about +Y; 0 faces -Z, positive turns left.
    pub fn starting_at(self, start: Vec3, heading: f32) -> Self {
        self.starting_rotated(start, Quat::from_rotation_y(heading))
    }

    /// Starts the cat at `start` turned by `rotation`, which need not be upright.
    pub fn starting_rotated(mut self, start: Vec3, rotation: Quat) -> Self {
        self.start = Some((start, rotation));
        self
    }

    /// Runs the scene on course `stem` (a file in `assets/courses`) instead of home.
    pub fn on_course(mut self, stem: impl Into<String>) -> Self {
        self.course = stem.into();
        self
    }

    pub fn with_inputs(mut self, inputs: Vec<ScriptedInput>) -> Self {
        self.inputs = inputs;
        self
    }

    /// Lets the camera rig follow the cat, for scenes that show the game camera itself.
    pub fn following(mut self) -> Self {
        self.follow = true;
        self
    }

    /// Frames the scene from `eye` looking at `target`, for scenes away from the game camera's view.
    pub fn with_camera(mut self, eye: Vec3, target: Vec3) -> Self {
        self.camera = Some((eye, target));
        self
    }

    /// Moves the camera during the scene: each `(at, eye, target, name)` puts the camera at `eye` looking
    /// at `target` from `at` seconds and saves that frame as `<scene>-<name>.png`, also on the sheet.
    pub fn with_views(mut self, views: Vec<(f32, Vec3, Vec3, &str)>) -> Self {
        self.views = views
            .into_iter()
            .map(|(at, eye, target, name)| CaptureView {
                at,
                eye,
                target,
                name: name.into(),
            })
            .collect();
        self
    }

    /// Where the camera goes for this scene: its own view, or `home` (the game camera's).
    fn camera_transform(&self, home: Transform) -> Transform {
        self.camera.map_or(home, |(eye, target)| {
            Transform::from_translation(eye).looking_at(target, Vec3::Y)
        })
    }

    /// Checks the name and view names are plain file stems, times are finite and not negative, inputs are
    /// in time order and there is at least one snap or view, each at its own frame.
    pub fn validate(&self) -> Result<(), String> {
        if !plain_stem(&self.name) || self.name == "all" {
            return Err(format!(
                "name `{}` must be letters, digits, `-` or `_`, and not `all`",
                self.name
            ));
        }
        if self.snaps.is_empty() && self.views.is_empty() {
            return Err("needs at least one snap or view".into());
        }
        let look_ok =
            |eye: Vec3, target: Vec3| eye.is_finite() && target.is_finite() && eye != target;
        let cameras_ok = self.camera.is_none_or(|(eye, target)| look_ok(eye, target))
            && self.views.iter().all(|v| look_ok(v.eye, v.target));
        let start_ok = self
            .start
            .is_none_or(|(at, rotation)| at.is_finite() && rotation.is_finite());
        if !plain_stem(&self.course) {
            return Err(format!("course `{}` is not a file stem", self.course));
        }
        if !start_ok || !cameras_ok {
            return Err("start, rotation or a camera is not finite".into());
        }
        let mut names: Vec<&str> = Vec::new();
        for view in &self.views {
            // A number would clash with a snap's `<NN>`, and `sheet` with the contact sheet.
            let numeric = view.name.chars().all(|c| c.is_ascii_digit());
            if !plain_stem(&view.name) || numeric || view.name == "sheet" {
                return Err(format!(
                    "view name `{}` must be letters, digits, `-` or `_`, not a number or `sheet`",
                    view.name
                ));
            }
            if names.contains(&view.name.as_str()) {
                return Err(format!("view `{}` appears twice", view.name));
            }
            names.push(&view.name);
        }
        let times = self
            .snaps
            .iter()
            .chain(self.inputs.iter().map(|i| &i.at))
            .chain(self.views.iter().map(|v| &v.at));
        if let Some(t) = times.into_iter().find(|t| !t.is_finite() || **t < 0.0) {
            return Err(format!("bad time {t}"));
        }
        if self.inputs.windows(2).any(|w| w[0].at > w[1].at) {
            return Err("inputs are not in time order".into());
        }
        let mut frames: Vec<u32> = self
            .snaps
            .iter()
            .chain(self.views.iter().map(|v| &v.at))
            .map(|t| frame_of(*t))
            .collect();
        frames.sort_unstable();
        if frames.windows(2).any(|w| w[0] == w[1]) {
            return Err("two snaps or views land on the same frame".into());
        }
        Ok(())
    }

    /// Every frame the scene saves, in time order: snaps numbered `<NN>` in time order, views by name.
    fn shots(&self) -> Vec<Shot> {
        let mut snaps: Vec<u32> = self.snaps.iter().map(|t| frame_of(*t)).collect();
        snaps.sort_unstable();
        let mut shots: Vec<Shot> = snaps
            .into_iter()
            .enumerate()
            .map(|(i, frame)| Shot {
                frame,
                stem: format!("{}-{i:02}", self.name),
                image: None,
            })
            .collect();
        shots.extend(self.views.iter().map(|v| Shot {
            frame: frame_of(v.at),
            stem: format!("{}-{}", self.name, v.name),
            image: None,
        }));
        shots.sort_by_key(|s| s.frame);
        shots
    }
}

/// Whether `name` is a plain file stem: letters, digits, `-` or `_`.
fn plain_stem(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// The frame a time falls on.
fn frame_of(secs: f32) -> u32 {
    frame_at(secs, CAPTURE_HZ as f32)
}

/// The frame a time falls on at `hz` frames per second.
fn frame_at(secs: f32, hz: f32) -> u32 {
    (secs * hz).round() as u32
}

/// Every registered scene by name. Add to it from a plugin's `build`, or with `AddCaptureScene`.
#[derive(Resource, Default)]
pub struct CaptureScenes(BTreeMap<String, CaptureScene>);

impl CaptureScenes {
    /// Panics if the scene is invalid or its name is taken, so mistakes show up on any run.
    pub fn add(&mut self, scene: CaptureScene) {
        if let Err(err) = scene.validate() {
            panic!("capture scene `{}`: {err}", scene.name);
        }
        let name = scene.name.clone();
        if self.0.insert(name.clone(), scene).is_some() {
            panic!("capture scene `{name}` is registered twice");
        }
    }
}

/// `app.add_capture_scene(..)` from any plugin, whatever order the plugins build in.
pub trait AddCaptureScene {
    fn add_capture_scene(&mut self, scene: CaptureScene) -> &mut Self;
}

impl AddCaptureScene for App {
    fn add_capture_scene(&mut self, scene: CaptureScene) -> &mut Self {
        self.world_mut()
            .get_resource_or_init::<CaptureScenes>()
            .add(scene);
        self
    }
}

/// How to run capture, shown on bad arguments.
const USAGE: &str = "usage: catsim [--scene <name|all> --out <dir> [--telemetry] [--fixed-hz <n>]]";

/// The command line of a capture run; a resource during one.
#[derive(Resource, Debug, Clone, PartialEq)]
pub struct CaptureArgs {
    /// A scene name, or `all`.
    pub scene: String,
    pub out: PathBuf,
    /// Record each scene and write `<out>/<scene>-telemetry.json`.
    pub telemetry: bool,
    /// Fixed (physics) steps per second; `None` steps once per frame.
    pub fixed_hz: Option<f64>,
}

/// Reads `--scene <name|all> --out <dir> [--telemetry] [--fixed-hz <n>]` from the arguments after the
/// program name, skipping `--physcat` and `--physcat-engine <avian|aba>`. No other arguments means this is
/// not a capture run (`Ok(None)`).
pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Option<CaptureArgs>, String> {
    let mut scene = None;
    let mut out = None;
    let mut fixed_hz = None;
    let mut telemetry = false;
    let mut any = false;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        // A game flag (`physview`), not a capture argument: the game stays windowed with it.
        if arg == "--physcat" {
            continue;
        }
        // The learned walk's policy file (`physview`).
        if arg == crate::physview::POLICY_FLAG {
            args.next();
            continue;
        }
        // physcat's engine (`physcat::plant::Engine`), checked by `run` before this.
        if arg == crate::physcat::plant::ENGINE_FLAG {
            args.next();
            continue;
        }
        any = true;
        let slot = match arg.as_str() {
            "--scene" => &mut scene,
            "--out" => &mut out,
            "--fixed-hz" => &mut fixed_hz,
            "--telemetry" if telemetry => return Err("`--telemetry` given twice".into()),
            "--telemetry" => {
                telemetry = true;
                continue;
            }
            _ => return Err(format!("unknown argument `{arg}`")),
        };
        let value = args
            .next()
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| format!("`{arg}` needs a value"))?;
        if slot.replace(value).is_some() {
            return Err(format!("`{arg}` given twice"));
        }
    }
    let fixed_hz = match fixed_hz {
        None => None,
        Some(text) => match text.parse::<f64>() {
            Ok(hz) if hz.is_finite() && hz > 0.0 => Some(hz),
            _ => {
                return Err(format!(
                    "`--fixed-hz` needs a positive number, not `{text}`"
                ));
            }
        },
    };
    match (scene, out) {
        (None, None) if !any => Ok(None),
        (None, None) => Err("`--telemetry` and `--fixed-hz` need `--scene` and `--out`".into()),
        (Some(scene), Some(out)) => Ok(Some(CaptureArgs {
            scene,
            out: out.into(),
            telemetry,
            fixed_hz,
        })),
        (Some(_), None) => Err("`--scene` needs `--out <dir>`".into()),
        (None, Some(_)) => Err("`--out` needs `--scene <name|all>`".into()),
    }
}

/// Whether this run is the scene `name` alone, for scenes that need something switched on from the start
/// (a debug view, an open panel). An `all` run does not count, so it shows the game as it is.
pub fn running(name: &str) -> bool {
    matches!(parse_args(std::env::args().skip(1)), Ok(Some(args)) if args.scene == name)
}

/// `DefaultPlugins`, made headless for scripted runs. With any command-line arguments but `--physcat` (a
/// `--scene` run, or bad arguments) there is no window and no winit: Bevy's schedule runner drives the
/// frames and the camera renders to an image (see `render_off_screen`), so nothing ever shows on screen. A
/// hidden window is not enough: Wayland ignores `Window::visible`.
pub fn default_plugins() -> PluginGroupBuilder {
    if matches!(parse_args(std::env::args().skip(1)), Ok(None)) {
        return DefaultPlugins.build();
    }
    DefaultPlugins
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .disable::<WinitPlugin>()
        .add(ScheduleRunnerPlugin::run_loop(Duration::ZERO))
}

/// `DefaultPlugins` for in-process runs (`analysis::run`): no window, no winit and no GPU, so there is no
/// render world and meshes stay readable in the main world. The caller steps the app with `App::update`.
/// No logger either: a test binary builds many apps, and only one may install it.
#[cfg(test)]
pub fn gpu_free_plugins() -> PluginGroupBuilder {
    DefaultPlugins
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .set(bevy::render::RenderPlugin {
            render_creation: bevy::render::settings::WgpuSettings {
                backends: None,
                ..default()
            }
            .into(),
            ..default()
        })
        .disable::<WinitPlugin>()
        .disable::<bevy::log::LogPlugin>()
}

/// A capture scene has started: the cat has been placed at its start this frame.
#[derive(Message, Debug, Clone, PartialEq)]
pub struct SceneStarted {
    pub name: String,
    pub course: String,
}

/// A capture scene's last frame has run; this frame is the last of it.
#[derive(Message, Debug, Clone, PartialEq)]
pub struct SceneEnded {
    pub name: String,
}

/// A decoded picture: tightly packed RGBA8.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Rgba {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

/// Tiles frames left to right in one row, each shrunk (box filter) to a common tile width that keeps
/// the sheet within `SHEET_MAX_WIDTH`. Frames must share a size.
fn contact_sheet(frames: &[Rgba]) -> Rgba {
    let first = &frames[0];
    let count = frames.len() as u32;
    let tile_w = (SHEET_MAX_WIDTH / count)
        .clamp(TILE_WIDTH_RANGE.0, TILE_WIDTH_RANGE.1)
        .min(first.width)
        .max(1);
    let tile_h = (first.height * tile_w / first.width).max(1);
    let width = tile_w * count;
    let mut data = vec![0u8; (width * tile_h * 4) as usize];
    for (i, frame) in frames.iter().enumerate() {
        for ty in 0..tile_h {
            let sy = (ty * frame.height / tile_h)..((ty + 1) * frame.height / tile_h).max(ty + 1);
            for tx in 0..tile_w {
                let sx = (tx * frame.width / tile_w)..((tx + 1) * frame.width / tile_w).max(tx + 1);
                let mut sum = [0u32; 4];
                let mut n = 0;
                for y in sy.clone().filter(|y| *y < frame.height) {
                    for x in sx.clone().filter(|x| *x < frame.width) {
                        let at = ((y * frame.width + x) * 4) as usize;
                        for c in 0..4 {
                            sum[c] += u32::from(frame.data[at + c]);
                        }
                        n += 1;
                    }
                }
                let out = ((ty * width + i as u32 * tile_w + tx) * 4) as usize;
                for c in 0..4 {
                    data[out + c] = (sum[c] / n.max(1)) as u8;
                }
            }
        }
    }
    Rgba {
        width,
        height: tile_h,
        data,
    }
}

fn save_png(path: &std::path::Path, image: Image) -> Result<(), String> {
    image
        .try_into_dynamic()
        .map_err(|e| e.to_string())?
        .save(path)
        .map_err(|e| e.to_string())
}

fn decode(image: &Image) -> Option<Rgba> {
    let rgba = image.clone().try_into_dynamic().ok()?.to_rgba8();
    Some(Rgba {
        width: rgba.width(),
        height: rgba.height(),
        data: rgba.into_raw(),
    })
}

pub struct CapturePlugin;

impl Plugin for CapturePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CaptureScenes>()
            .add_message::<SceneStarted>()
            .add_message::<SceneEnded>()
            .add_capture_scene(CaptureScene::new("idle", vec![0.0, 0.5, 1.0, 1.5]))
            // The game as a player first sees it, through the camera rig.
            .add_capture_scene(CaptureScene::new("overview", vec![0.5]).following());

        let args = match parse_args(std::env::args().skip(1)) {
            Ok(Some(args)) => args,
            Ok(None) => return,
            Err(err) => {
                eprintln!("{err}\n{USAGE}");
                std::process::exit(2);
            }
        };

        let frame = Duration::from_secs_f64(1.0 / f64::from(CAPTURE_HZ));
        let fixed = args
            .fixed_hz
            .map_or(Time::<Fixed>::from_duration(frame), Time::<Fixed>::from_hz);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(frame))
            .insert_resource(fixed)
            .insert_resource(InputSource::Scripted)
            .insert_resource(args.clone())
            .insert_resource(CaptureRun {
                args,
                queue: Vec::new(),
                phase: Phase::Warmup {
                    frames: 0,
                    ready: 0,
                },
                current: None,
                home_camera: None,
            })
            .init_resource::<PipelinesReady>()
            .add_systems(PostStartup, render_off_screen)
            .add_systems(
                PreUpdate,
                run_capture.in_set(InputSystems::Read).after(sync_course),
            );
        app.sub_app_mut(RenderApp)
            .add_systems(ExtractSchedule, update_pipelines_ready);
    }

    fn finish(&self, app: &mut App) {
        let Some(run) = app.world().get_resource::<CaptureRun>() else {
            return;
        };
        let scenes = &app.world().resource::<CaptureScenes>().0;
        let queue: Vec<CaptureScene> = if run.args.scene == "all" {
            scenes.values().cloned().collect()
        } else if let Some(scene) = scenes.get(&run.args.scene) {
            vec![scene.clone()]
        } else {
            let known: Vec<_> = scenes.keys().map(String::as_str).collect();
            eprintln!(
                "unknown scene `{}`; known scenes: all, {}",
                run.args.scene,
                known.join(", ")
            );
            std::process::exit(2);
        };
        if let Err(err) = std::fs::create_dir_all(&run.args.out) {
            eprintln!("cannot create {}: {err}", run.args.out.display());
            std::process::exit(2);
        }
        let mut queue = queue;
        queue.reverse();
        app.world_mut().resource_mut::<CaptureRun>().queue = queue;
        // Game time stands still until the first scene starts.
        app.world_mut().resource_mut::<Time<Virtual>>().pause();
    }
}

#[derive(Resource)]
struct CaptureRun {
    args: CaptureArgs,
    /// Scenes still to run, the next one last.
    queue: Vec<CaptureScene>,
    phase: Phase,
    current: Option<Active>,
    /// The game camera's place before the first scene, restored for scenes without their own camera.
    home_camera: Option<Transform>,
}

enum Phase {
    Warmup {
        frames: u32,
        ready: u32,
    },
    Running,
    /// The current scene has asked for all its frames; waiting for them to arrive.
    Draining {
        frames: u32,
    },
}

/// The scene being run.
struct Active {
    scene: CaptureScene,
    /// Frames since the scene started.
    frame: u32,
    /// The frames to save, in order, each with the picture once saved.
    shots: Vec<Shot>,
}

/// One frame a scene saves.
#[derive(Debug)]
struct Shot {
    /// Frames since the scene started.
    frame: u32,
    /// The file stem it is saved under.
    stem: String,
    image: Option<Rgba>,
}

/// Whether the render world has compiled every pipeline it has been asked for.
#[derive(Resource, Default)]
struct PipelinesReady(bool);

fn update_pipelines_ready(mut main_world: ResMut<MainWorld>, pipelines: Res<PipelineCache>) {
    if let Some(mut ready) = main_world.get_resource_mut::<PipelinesReady>() {
        ready.0 = pipelines.waiting_pipelines().count() == 0;
    }
}

/// The image every capture renders to, in place of a window.
#[derive(Resource)]
struct CaptureTarget(Handle<Image>);

fn render_off_screen(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    cameras: Query<Entity, With<Camera3d>>,
) {
    let image = Image::new_target_texture(
        CAPTURE_RESOLUTION.0,
        CAPTURE_RESOLUTION.1,
        TextureFormat::Rgba8UnormSrgb,
        None,
    );
    let handle = images.add(image);
    for camera in &cameras {
        commands
            .entity(camera)
            .insert(RenderTarget::Image(ImageRenderTarget::from(handle.clone())));
    }
    commands.insert_resource(CaptureTarget(handle));
}

/// The input state a scene holds at `frame` of a run at `hz` frames per second.
fn input_at(scene: &CaptureScene, frame: u32, hz: f32) -> ScriptedInput {
    scene
        .inputs
        .iter()
        .rev()
        .find(|i| frame_at(i.at, hz) <= frame)
        .copied()
        .unwrap_or(ScriptedInput::at(0.0))
}

/// What puts a scene on stage and plays it: the course, the cat's start, the camera and the scripted
/// inputs. Capture and `analysis::run` both run scenes through it, in `InputSystems::Read` after
/// `sync_course`.
#[derive(SystemParam)]
pub struct SceneStage<'w, 's> {
    pub commands: Commands<'w, 's>,
    input: ResMut<'w, CatInput>,
    active_course: ResMut<'w, ActiveCourse>,
    loaded: Res<'w, LoadedCourse>,
    cameras: Query<'w, 's, (Entity, &'static mut Transform), With<Camera3d>>,
    started: MessageWriter<'w, SceneStarted>,
}

impl SceneStage<'_, '_> {
    /// Starts `scene`: places the cat at its start, puts the camera where the scene wants it (`home` is
    /// the game camera's place before the first scene, saved on the first call) and sends `SceneStarted`.
    /// Returns false, starting nothing, while its course is not yet loaded; `sync_course` swaps it in
    /// before this runs next frame.
    pub fn start(&mut self, scene: &CaptureScene, home: &mut Option<Transform>) -> bool {
        if self.loaded.stem != scene.course {
            self.active_course
                .set_if_neq(ActiveCourse(scene.course.clone()));
            return false;
        }
        info!("capture scene `{}` starting", scene.name);
        let (at, rotation) = scene.start.unwrap_or((
            self.loaded.file.start.at,
            Quat::from_rotation_y(self.loaded.file.start.heading),
        ));
        self.commands
            .queue(move |world: &mut World| place_cat(world, at, rotation));
        self.started.write(SceneStarted {
            name: scene.name.clone(),
            course: scene.course.clone(),
        });
        for (entity, mut camera) in &mut self.cameras {
            let home = *home.get_or_insert(*camera);
            *camera = scene.camera_transform(home);
            // Only a scene that asks for it gets the camera rig; the others keep their fixed camera.
            if !scene.follow {
                self.commands.entity(entity).insert(FixedCamera);
            } else {
                self.commands.entity(entity).remove::<FixedCamera>();
            }
        }
        true
    }

    /// Plays `frame` (counted from the start, at `hz` frames per second) of `scene`: holds its inputs
    /// and moves the camera for a view that falls on this frame.
    pub fn play(&mut self, scene: &CaptureScene, frame: u32, hz: f32) {
        let held = input_at(scene, frame, hz);
        self.input.move_dir = held.move_dir.clamp_length_max(1.0);
        self.input.prowl = held.prowl;
        self.input.sprint = held.sprint;
        self.input.jump = held.jump;
        self.input.look = Vec2::ZERO;
        if let Some(view) = scene.views.iter().find(|v| frame_at(v.at, hz) == frame) {
            for (_, mut camera) in &mut self.cameras {
                *camera = view.camera();
            }
        }
    }
}

fn run_capture(
    mut stage: SceneStage,
    mut run: ResMut<CaptureRun>,
    mut time: ResMut<Time<Virtual>>,
    pipelines_ready: Res<PipelinesReady>,
    target: Res<CaptureTarget>,
    mut ended: MessageWriter<SceneEnded>,
    mut exit: MessageWriter<AppExit>,
) {
    let run = &mut *run;
    match &mut run.phase {
        Phase::Warmup { frames, ready } => {
            *frames += 1;
            *ready = if pipelines_ready.0 { *ready + 1 } else { 0 };
            if *ready < READY_FRAMES && *frames < MAX_WARMUP_FRAMES {
                return;
            }
            if *ready < READY_FRAMES {
                warn!("pipelines still compiling after {frames} frames; starting anyway");
            }
            time.unpause();
            run.phase = Phase::Running;
        }
        Phase::Draining { frames } => {
            *frames += 1;
            let active = run.current.as_ref().expect("draining a scene");
            if active.shots.iter().all(|shot| shot.image.is_some()) {
                finish_scene(run, &mut exit);
            } else if *frames > MAX_DRAIN_FRAMES {
                error!("scene `{}`: frames never arrived", active.scene.name);
                exit.write(AppExit::error());
            }
            return;
        }
        Phase::Running => {}
    }

    if run.current.is_none() {
        let Some(next) = run.queue.last() else {
            exit.write(AppExit::Success);
            return;
        };
        if !stage.start(next, &mut run.home_camera) {
            return;
        }
        let scene = run.queue.pop().expect("scene is queued");
        run.current = Some(Active {
            shots: scene.shots(),
            scene,
            frame: 0,
        });
    }

    let out = run.args.out.clone();
    let active = run.current.as_mut().expect("scene is active");
    stage.play(&active.scene, active.frame, CAPTURE_HZ as f32);

    if let Some(index) = active.shots.iter().position(|s| s.frame == active.frame) {
        let shot = &active.shots[index];
        let path = out.join(format!("{}.png", shot.stem));
        info!("capturing {}", path.display());
        stage
            .commands
            .spawn(Screenshot::image(target.0.clone()))
            .observe(
                move |captured: On<ScreenshotCaptured>,
                      mut run: ResMut<CaptureRun>,
                      mut exit: MessageWriter<AppExit>| {
                    let decoded = decode(&captured.image);
                    let saved = save_png(&path, captured.image.clone());
                    match (saved, decoded) {
                        (Ok(()), Some(frame)) => {
                            if let Some(active) = run.current.as_mut() {
                                active.shots[index].image = Some(frame);
                            }
                        }
                        (saved, _) => {
                            let why = saved.err().unwrap_or_else(|| "cannot decode".into());
                            error!("frame {}: {why}", path.display());
                            exit.write(AppExit::error());
                        }
                    }
                },
            );
    }
    active.frame += 1;
    if active.shots.last().is_some_and(|s| s.frame < active.frame) {
        ended.write(SceneEnded {
            name: active.scene.name.clone(),
        });
        run.phase = Phase::Draining { frames: 0 };
    }
}

/// Saves the finished scene's contact sheet and moves on to the next scene.
fn finish_scene(run: &mut CaptureRun, exit: &mut MessageWriter<AppExit>) {
    let active = run.current.take().expect("finishing a scene");
    let frames: Vec<Rgba> = active.shots.into_iter().filter_map(|s| s.image).collect();
    let sheet = contact_sheet(&frames);
    let path = run
        .args
        .out
        .join(format!("{}-sheet.png", active.scene.name));
    let image = Image::new(
        Extent3d {
            width: sheet.width,
            height: sheet.height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        sheet.data,
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    match save_png(&path, image) {
        Ok(()) => info!("saved {}", path.display()),
        Err(err) => {
            error!("cannot save {}: {err}", path.display());
            exit.write(AppExit::error());
        }
    }
    run.phase = Phase::Running;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Result<Option<CaptureArgs>, String> {
        parse_args(list.iter().map(|s| s.to_string()))
    }

    #[test]
    fn args_parse() {
        assert_eq!(args(&[]), Ok(None));
        assert_eq!(args(&["--physcat"]), Ok(None));
        assert_eq!(args(&["--physcat", "--physcat-engine", "aba"]), Ok(None));
        let all = CaptureArgs {
            scene: "all".into(),
            out: "d".into(),
            telemetry: false,
            fixed_hz: None,
        };
        assert_eq!(
            args(&["--out", "d", "--scene", "all"]),
            Ok(Some(all.clone()))
        );
        assert_eq!(
            args(&[
                "--telemetry",
                "--scene",
                "all",
                "--out",
                "d",
                "--fixed-hz",
                "64"
            ]),
            Ok(Some(CaptureArgs {
                telemetry: true,
                fixed_hz: Some(64.0),
                ..all
            }))
        );
        assert!(args(&["--scene", "a", "--out", "d", "--telemetry", "--telemetry"]).is_err());
        for bad in ["0", "-5", "fast", "inf", "NaN"] {
            assert!(args(&["--scene", "a", "--out", "d", "--fixed-hz", bad]).is_err());
        }
        assert!(args(&["--scene", "a", "--out", "d", "--fixed-hz"]).is_err());
        assert!(args(&["--telemetry"]).is_err());
        assert!(args(&["--fixed-hz", "64"]).is_err());
        assert!(args(&["--scene", "idle"]).is_err());
        assert!(args(&["--out", "d"]).is_err());
        assert!(args(&["--scene", "--out", "d"]).is_err());
        assert!(args(&["--scene", "a", "--scene", "b", "--out", "d"]).is_err());
        assert!(args(&["--scene"]).is_err());
        assert!(args(&["--shot", "overview"]).is_err());
        assert!(args(&["--frobnicate"]).is_err());
    }

    #[test]
    fn validation_rejects_bad_scenes() {
        assert!(CaptureScene::new("ok_1", vec![0.0, 1.0]).validate().is_ok());
        assert!(CaptureScene::new("", vec![0.0]).validate().is_err());
        assert!(CaptureScene::new("all", vec![0.0]).validate().is_err());
        assert!(CaptureScene::new("../x", vec![0.0]).validate().is_err());
        assert!(CaptureScene::new("a", vec![]).validate().is_err());
        assert!(CaptureScene::new("a", vec![-1.0]).validate().is_err());
        assert!(CaptureScene::new("a", vec![f32::NAN]).validate().is_err());
        assert!(CaptureScene::new("a", vec![1.0, 1.0]).validate().is_err());
        let unordered = CaptureScene::new("a", vec![1.0])
            .with_inputs(vec![ScriptedInput::at(1.0), ScriptedInput::at(0.5)]);
        assert!(unordered.validate().is_err());
        let flipped = CaptureScene::new("a", vec![0.0]).starting_rotated(Vec3::Y, Quat::NAN);
        assert!(flipped.validate().is_err());
    }

    #[test]
    fn views_move_the_camera_and_save_by_name() {
        let (eye, target) = (Vec3::new(0.0, 1.0, 5.0), Vec3::ZERO);
        let scene = CaptureScene::new("a", vec![1.0, 0.0])
            .with_views(vec![(0.5, eye, target, "high"), (2.0, eye, target, "low")]);
        assert!(scene.validate().is_ok());
        let shots = scene.shots();
        let stems: Vec<_> = shots.iter().map(|s| (s.frame, s.stem.as_str())).collect();
        assert_eq!(
            stems,
            [(0, "a-00"), (30, "a-high"), (60, "a-01"), (120, "a-low")]
        );
        let camera = scene.views[0].camera();
        assert_eq!(camera.translation, eye);
        assert!(
            camera
                .forward()
                .as_vec3()
                .abs_diff_eq(-eye.normalize(), 1e-6)
        );

        let only_views = CaptureScene::new("a", vec![]).with_views(vec![(0.0, eye, target, "v")]);
        assert!(only_views.validate().is_ok());
        let view =
            |at, name| CaptureScene::new("a", vec![1.0]).with_views(vec![(at, eye, target, name)]);
        assert!(view(1.0, "v").validate().is_err(), "same frame as a snap");
        assert!(
            view(0.0, "07").validate().is_err(),
            "clashes with snap names"
        );
        assert!(view(0.0, "sheet").validate().is_err());
        assert!(view(0.0, "../x").validate().is_err());
        let twice = CaptureScene::new("a", vec![])
            .with_views(vec![(0.0, eye, target, "v"), (1.0, eye, target, "v")]);
        assert!(twice.validate().is_err());
        let blind = CaptureScene::new("a", vec![]).with_views(vec![(0.0, eye, eye, "v")]);
        assert!(blind.validate().is_err());
    }

    #[test]
    fn scene_camera_or_home() {
        let home = Transform::from_xyz(0.0, 3.0, 5.0);
        assert_eq!(
            CaptureScene::new("a", vec![0.0]).camera_transform(home),
            home
        );
        let framed = CaptureScene::new("a", vec![0.0]).with_camera(Vec3::Z, Vec3::ZERO);
        assert!(framed.validate().is_ok());
        let camera = framed.camera_transform(home);
        assert_eq!(camera.translation, Vec3::Z);
        assert!(camera.forward().as_vec3().abs_diff_eq(Vec3::NEG_Z, 1e-6));
        let bad = CaptureScene::new("a", vec![0.0]).with_camera(Vec3::Z, Vec3::Z);
        assert!(bad.validate().is_err());
    }

    #[test]
    fn registering_twice_panics() {
        let mut app = App::new();
        app.add_capture_scene(CaptureScene::new("x", vec![0.0]));
        let again = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            app.add_capture_scene(CaptureScene::new("x", vec![0.0]));
        }));
        assert!(again.is_err());
    }

    #[test]
    fn inputs_hold_until_replaced() {
        let scene = CaptureScene::new("a", vec![1.0]).with_inputs(vec![
            ScriptedInput::at(0.5).moving(Vec2::Y).sprinting(),
            ScriptedInput::at(1.0).jumping(),
        ]);
        assert_eq!(input_at(&scene, 0, 60.0), ScriptedInput::at(0.0));
        let held = input_at(&scene, 30, 60.0);
        assert!(held.sprint && held.move_dir == Vec2::Y && !held.jump);
        let held = input_at(&scene, 60, 60.0);
        assert!(held.jump && !held.sprint);
    }

    #[test]
    fn contact_sheet_tiles_left_to_right() {
        let solid = |v: u8| Rgba {
            width: 320,
            height: 180,
            data: vec![v; 320 * 180 * 4],
        };
        let sheet = contact_sheet(&[solid(10), solid(200)]);
        assert_eq!((sheet.width, sheet.height), (320 * 2, 180));
        let px = |x: u32| sheet.data[(x * 4) as usize];
        assert_eq!((px(0), px(319), px(320), px(639)), (10, 10, 200, 200));
    }
}
