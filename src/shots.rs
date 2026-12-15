//! Scripted scenes that save screenshots: `cargo run -- --shot <scene> --out <dir>` runs the named scene's
//! steps, saves each capture as `<dir>/<name>.png` and exits (status 0, or 2 for bad arguments or an
//! unknown scene). Each module registers its own scenes with `app.add_shot_scene(name, steps)`.
//!
//! Shot mode is repeatable: game time advances exactly `1 / SHOT_HZ` per frame with one fixed (physics)
//! step per frame, device input is ignored, and the scene starts only once render pipelines are compiled. It opens no window:
//! the camera renders to an image that the captures read.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use bevy::app::{PluginGroupBuilder, ScheduleRunnerPlugin};
use bevy::camera::RenderTarget;
use bevy::prelude::*;
use bevy::render::render_resource::PipelineCache;
use bevy::render::render_resource::TextureFormat;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk};
use bevy::render::{ExtractSchedule, MainWorld, RenderApp};
use bevy::time::TimeUpdateStrategy;
use bevy::transform::TransformSystems;
use bevy::window::ExitCondition;
use bevy::winit::WinitPlugin;

use crate::input::{CatInput, InputSource, InputSystems};

/// Frames (and fixed steps) per second of game time in shot mode.
pub const SHOT_HZ: u32 = 60;
/// Picture size in shot mode, so every run saves the same size of picture.
const SHOT_RESOLUTION: (u32, u32) = (1280, 720);
/// Consecutive frames with every pipeline compiled before the scene starts.
const READY_FRAMES: u32 = 10;
/// Give up waiting for pipelines after this many frames and start anyway.
const MAX_WARMUP_FRAMES: u32 = 3000;
/// Fail if captures are still unsaved this many frames after the last step.
const MAX_DRAIN_FRAMES: u32 = 600;

/// A held `CatInput` field that a step can hold or release.
#[allow(dead_code, reason = "used by scenes that later tasks register")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputField {
    Prowl,
    Jump,
}

/// One step of a scene. Steps run in order; `Wait` and `Capture` end the frame's steps.
#[allow(dead_code, reason = "used by scenes that later tasks register")]
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// Let game time run for this many seconds (rounded to whole frames).
    Wait(f32),
    /// Set `CatInput::move_dir` (camera-relative, +y forward) until changed.
    Move(Vec2),
    /// Hold a `CatInput` field until released.
    Hold(InputField),
    /// Release a held `CatInput` field.
    Release(InputField),
    /// Place the camera at `eye` looking at `target`; it stays there for the rest of the scene.
    Camera { eye: Vec3, target: Vec3 },
    /// Save this frame as `<out>/<name>.png`.
    Capture(String),
}

impl Step {
    pub fn wait(secs: f32) -> Self {
        Step::Wait(secs)
    }

    pub fn capture(name: impl Into<String>) -> Self {
        Step::Capture(name.into())
    }

    #[allow(dead_code, reason = "used by scenes that later tasks register")]
    pub fn camera(eye: Vec3, target: Vec3) -> Self {
        Step::Camera { eye, target }
    }
}

/// Registers scripted scenes from any module: `app.add_shot_scene("jump", vec![...])`.
pub trait AddShotScene {
    /// Panics if the name is taken or a step is invalid, so mistakes show up on any run.
    fn add_shot_scene(&mut self, name: impl Into<String>, steps: Vec<Step>) -> &mut Self;
}

impl AddShotScene for App {
    fn add_shot_scene(&mut self, name: impl Into<String>, steps: Vec<Step>) -> &mut Self {
        let name = name.into();
        if let Err(err) = validate_scene(&steps) {
            panic!("shot scene `{name}`: {err}");
        }
        let mut scenes = self.world_mut().get_resource_or_init::<ShotScenes>();
        if scenes.0.insert(name.clone(), steps).is_some() {
            panic!("shot scene `{name}` is registered twice");
        }
        self
    }
}

#[derive(Resource, Default)]
struct ShotScenes(BTreeMap<String, Vec<Step>>);

/// The command line of a shot run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShotArgs {
    pub scene: String,
    pub out: PathBuf,
}

/// Reads `--shot <scene> --out <dir>` from the arguments after the program name.
/// No arguments means a normal game run (`Ok(None)`).
pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Option<ShotArgs>, String> {
    let mut scene = None;
    let mut out = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "--shot" => &mut scene,
            "--out" => &mut out,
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
    match (scene, out) {
        (None, None) => Ok(None),
        (Some(scene), Some(out)) => Ok(Some(ShotArgs {
            scene,
            out: out.into(),
        })),
        (Some(_), None) => Err("`--shot` needs `--out <dir>`".into()),
        (None, Some(_)) => Err("`--out` needs `--shot <scene>`".into()),
    }
}

/// Checks a scene's steps: waits are finite and not negative, capture names are plain file stems
/// used once each.
pub fn validate_scene(steps: &[Step]) -> Result<(), String> {
    let mut names = Vec::new();
    for step in steps {
        match step {
            Step::Wait(secs) if !secs.is_finite() || *secs < 0.0 => {
                return Err(format!("bad wait of {secs} seconds"));
            }
            Step::Capture(name) => {
                let plain = !name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
                if !plain {
                    return Err(format!(
                        "capture name `{name}` must be letters, digits, `-` or `_`"
                    ));
                }
                if names.contains(name) {
                    return Err(format!("capture `{name}` appears twice"));
                }
                names.push(name.clone());
            }
            _ => {}
        }
    }
    Ok(())
}

/// Walks a scene frame by frame. Pure, so the timing rules are unit-tested.
#[derive(Debug, Clone)]
pub struct ShotRunner {
    steps: Vec<Step>,
    next: usize,
    wait_frames: u32,
}

impl ShotRunner {
    pub fn new(steps: Vec<Step>) -> Self {
        Self {
            steps,
            next: 0,
            wait_frames: 0,
        }
    }

    /// The steps to apply this frame. A `Wait` pauses the scene for its frames; a `Capture` is the
    /// frame's last step, so the picture shows everything set before it.
    pub fn advance(&mut self) -> Vec<Step> {
        let mut out = Vec::new();
        if self.wait_frames > 0 {
            self.wait_frames -= 1;
            if self.wait_frames > 0 {
                return out;
            }
        }
        while let Some(step) = self.steps.get(self.next).cloned() {
            self.next += 1;
            match step {
                Step::Wait(secs) => {
                    self.wait_frames = (secs * SHOT_HZ as f32).round() as u32;
                    if self.wait_frames > 0 {
                        break;
                    }
                }
                Step::Capture(_) => {
                    out.push(step);
                    break;
                }
                _ => out.push(step),
            }
        }
        out
    }

    pub fn finished(&self) -> bool {
        self.next >= self.steps.len() && self.wait_frames == 0
    }
}

/// `DefaultPlugins`, made headless for scripted runs. With any command-line arguments (a `--shot` or
/// `--scene` run, or bad arguments) there is no window and no winit: Bevy's schedule runner drives the
/// frames and the camera renders to an image (see `target_image`), so nothing ever shows on screen. A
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

pub struct ShotsPlugin;

impl Plugin for ShotsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ShotScenes>()
            .add_shot_scene("overview", vec![Step::wait(0.5), Step::capture("overview")]);

        let args = match parse_args(std::env::args().skip(1)) {
            Ok(Some(args)) => args,
            Ok(None) => return,
            Err(err) => {
                eprintln!("{err}\nusage: catsim [--shot <scene> --out <dir>]");
                std::process::exit(2);
            }
        };

        let frame = Duration::from_secs_f64(1.0 / f64::from(SHOT_HZ));
        app.insert_resource(TimeUpdateStrategy::ManualDuration(frame))
            .insert_resource(Time::<Fixed>::from_duration(frame))
            .insert_resource(InputSource::Scripted)
            .insert_resource(ShotRun {
                args,
                phase: Phase::Warmup {
                    frames: 0,
                    ready: 0,
                },
                runner: ShotRunner::new(Vec::new()),
                pending: 0,
                target: Handle::default(),
            })
            .init_resource::<PipelinesReady>()
            .init_resource::<ShotCamera>()
            .add_systems(PostStartup, target_image)
            .add_systems(PreUpdate, run_scene.in_set(InputSystems::Read))
            .add_systems(PostUpdate, pose_camera.before(TransformSystems::Propagate));
        app.sub_app_mut(RenderApp)
            .add_systems(ExtractSchedule, update_pipelines_ready);
    }

    fn finish(&self, app: &mut App) {
        let Some(run) = app.world().get_resource::<ShotRun>() else {
            return;
        };
        let scenes = app.world().resource::<ShotScenes>();
        let Some(steps) = scenes.0.get(&run.args.scene).cloned() else {
            let known: Vec<_> = scenes.0.keys().map(String::as_str).collect();
            eprintln!(
                "unknown shot scene `{}`; known scenes: {}",
                run.args.scene,
                known.join(", ")
            );
            std::process::exit(2);
        };
        if let Err(err) = std::fs::create_dir_all(&run.args.out) {
            eprintln!("cannot create {}: {err}", run.args.out.display());
            std::process::exit(2);
        }
        app.world_mut().resource_mut::<ShotRun>().runner = ShotRunner::new(steps);
        // Game time stands still until the scene starts.
        app.world_mut().resource_mut::<Time<Virtual>>().pause();
    }
}

#[derive(Resource)]
struct ShotRun {
    args: ShotArgs,
    phase: Phase,
    runner: ShotRunner,
    /// Captures requested but not yet saved.
    pending: usize,
    /// The image the camera renders to and captures read, in place of a window.
    target: Handle<Image>,
}

enum Phase {
    Warmup { frames: u32, ready: u32 },
    Running,
    Draining { frames: u32 },
}

/// The camera pose set by the scene; applied after `Update` so a camera rig can't override it.
#[derive(Resource, Default)]
pub struct ShotCamera(Option<Transform>);

impl ShotCamera {
    /// Whether a scene has put the camera somewhere, so the camera rig stays off it.
    pub fn is_set(&self) -> bool {
        self.0.is_some()
    }
}

/// Whether the render world has compiled every pipeline it has been asked for.
#[derive(Resource, Default)]
struct PipelinesReady(bool);

fn update_pipelines_ready(mut main_world: ResMut<MainWorld>, pipelines: Res<PipelineCache>) {
    if let Some(mut ready) = main_world.get_resource_mut::<PipelinesReady>() {
        ready.0 = pipelines.waiting_pipelines().count() == 0;
    }
}

fn run_scene(
    mut commands: Commands,
    mut run: ResMut<ShotRun>,
    mut input: ResMut<CatInput>,
    mut camera: ResMut<ShotCamera>,
    mut time: ResMut<Time<Virtual>>,
    pipelines_ready: Res<PipelinesReady>,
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
                warn!("pipelines still compiling after {frames} frames; starting the scene anyway");
            }
            info!("shot scene `{}` starting", run.args.scene);
            time.unpause();
            run.phase = Phase::Running;
        }
        Phase::Running => {}
        Phase::Draining { frames } => {
            *frames += 1;
            if run.pending == 0 {
                exit.write(AppExit::Success);
            } else if *frames > MAX_DRAIN_FRAMES {
                error!("{} capture(s) never saved", run.pending);
                exit.write(AppExit::error());
            }
            return;
        }
    }

    for step in run.runner.advance() {
        match step {
            Step::Wait(_) => {}
            Step::Move(dir) => input.move_dir = dir.clamp_length_max(1.0),
            Step::Hold(field) | Step::Release(field) => {
                let held = matches!(step, Step::Hold(_));
                match field {
                    InputField::Prowl => input.prowl = held,
                    InputField::Jump => input.jump = held,
                }
            }
            Step::Camera { eye, target } => {
                camera.0 = Some(Transform::from_translation(eye).looking_at(target, Vec3::Y));
            }
            Step::Capture(name) => {
                let path = run.args.out.join(format!("{name}.png"));
                info!("capturing {}", path.display());
                run.pending += 1;
                commands
                    .spawn(Screenshot::image(run.target.clone()))
                    .observe(save_to_disk(path))
                    .observe(|_: On<ScreenshotCaptured>, mut run: ResMut<ShotRun>| {
                        run.pending -= 1;
                    });
            }
        }
    }
    if run.runner.finished() {
        run.phase = Phase::Draining { frames: 0 };
    }
}

/// Points every 3D camera (spawned at `Startup`) at a `SHOT_RESOLUTION` image that captures read from.
fn target_image(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut run: ResMut<ShotRun>,
    cameras: Query<Entity, With<Camera3d>>,
) {
    let image = images.add(Image::new_target_texture(
        SHOT_RESOLUTION.0,
        SHOT_RESOLUTION.1,
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    for camera in &cameras {
        commands
            .entity(camera)
            .insert(RenderTarget::Image(image.clone().into()));
    }
    run.target = image;
}

fn pose_camera(shot_camera: Res<ShotCamera>, mut cameras: Query<&mut Transform, With<Camera3d>>) {
    if let Some(pose) = shot_camera.0 {
        for mut transform in &mut cameras {
            *transform = pose;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Result<Option<ShotArgs>, String> {
        parse_args(list.iter().map(|s| s.to_string()))
    }

    #[test]
    fn no_args_is_a_normal_run() {
        assert_eq!(args(&[]), Ok(None));
    }

    #[test]
    fn shot_and_out_in_either_order() {
        let want = Some(ShotArgs {
            scene: "overview".into(),
            out: "shots/me".into(),
        });
        assert_eq!(
            args(&["--shot", "overview", "--out", "shots/me"]),
            Ok(want.clone())
        );
        assert_eq!(args(&["--out", "shots/me", "--shot", "overview"]), Ok(want));
    }

    #[test]
    fn bad_args_are_errors() {
        assert!(args(&["--shot", "overview"]).is_err());
        assert!(args(&["--out", "dir"]).is_err());
        assert!(args(&["--shot"]).is_err());
        assert!(args(&["--shot", "--out", "dir"]).is_err());
        assert!(args(&["--shot", "a", "--shot", "b", "--out", "d"]).is_err());
        assert!(args(&["--frobnicate"]).is_err());
    }

    #[test]
    fn validation_rejects_bad_steps() {
        assert!(validate_scene(&[Step::wait(1.0), Step::capture("ok-name_1")]).is_ok());
        assert!(validate_scene(&[Step::wait(-1.0)]).is_err());
        assert!(validate_scene(&[Step::wait(f32::NAN)]).is_err());
        assert!(validate_scene(&[Step::capture("")]).is_err());
        assert!(validate_scene(&[Step::capture("../escape")]).is_err());
        assert!(validate_scene(&[Step::capture("a"), Step::capture("a")]).is_err());
    }

    #[test]
    fn runner_waits_whole_frames_and_captures_end_a_frame() {
        let hold = Step::Hold(InputField::Jump);
        let mut runner = ShotRunner::new(vec![
            hold.clone(),
            Step::wait(3.0 / SHOT_HZ as f32),
            Step::capture("a"),
            Step::Release(InputField::Jump),
            Step::wait(0.0),
            Step::capture("b"),
        ]);
        assert_eq!(runner.advance(), vec![hold]);
        assert_eq!(runner.advance(), vec![]);
        assert_eq!(runner.advance(), vec![]);
        assert_eq!(runner.advance(), vec![Step::capture("a")]);
        assert!(!runner.finished());
        assert_eq!(
            runner.advance(),
            vec![Step::Release(InputField::Jump), Step::capture("b")]
        );
        assert!(runner.finished());
        assert_eq!(runner.advance(), vec![]);
    }

    #[test]
    fn registering_a_scene_twice_panics() {
        let mut app = App::new();
        app.add_shot_scene("x", vec![]);
        let again = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            app.add_shot_scene("x", vec![]);
        }));
        assert!(again.is_err());
    }
}
