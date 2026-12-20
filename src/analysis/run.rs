//! Runs a measuring scene (`telemetry::scenes::lab_scenes`) in-process and returns its telemetry, for the
//! checks: no window and no GPU (`capture::gpu_free_plugins`), game time stepped by hand, the scene put on
//! stage and played by capture's `SceneStage`, and recorded with `telemetry::Recorder`.
//!
//! `run_scene` plays the scene for `RunOpts::seconds` of game time from the frame the cat is placed;
//! `cached` runs each (scene, options) once per process, so many checks share one run. Both are for tests;
//! `Slot`, which caps how many runs go at once, stays test-only.

#[cfg(test)]
use std::sync::{Condvar, Mutex};
#[cfg(test)]
use std::{collections::HashMap, sync::OnceLock, time::Duration};

#[cfg(test)]
use avian3d::prelude::*;
#[cfg(test)]
use bevy::app::PluginsState;
#[cfg(test)]
use bevy::prelude::*;
#[cfg(test)]
use bevy::time::TimeUpdateStrategy;

#[cfg(test)]
use crate::capture::{self, CaptureScene, SceneStage};
#[cfg(test)]
use crate::input::{InputSource, InputSystems};
#[cfg(test)]
use crate::telemetry::record::Telemetry;
#[cfg(test)]
use crate::telemetry::{Recorder, scenes::lab_scenes};
#[cfg(test)]
use crate::world::sync_course;
#[cfg(test)]
use crate::{camera_rig, cat, input, movement, pose, telemetry, tuning, world};

/// Updates allowed before the scene starts (its course loading), beyond which the run fails.
#[cfg(test)]
const MAX_START_FRAMES: u32 = 10;
/// Most scenes run at once: tests run in parallel, and each app holds a few hundred MB.
#[cfg(test)]
const MAX_PARALLEL_RUNS: usize = 4;

/// How a scene is run.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunOpts {
    /// Rendered frames per second of game time.
    pub render_hz: f32,
    /// Fixed (physics) steps per second of game time.
    pub fixed_hz: f32,
    /// Game time recorded from the cat's placing, s.
    pub seconds: f32,
}

#[cfg(test)]
impl RunOpts {
    /// One fixed step per frame at `capture::CAPTURE_HZ`, as capture runs scenes.
    pub fn capture(seconds: f32) -> Self {
        let hz = capture::CAPTURE_HZ as f32;
        Self {
            render_hz: hz,
            fixed_hz: hz,
            seconds,
        }
    }
}

/// The scene being run.
#[cfg(test)]
#[derive(Resource)]
struct Playing {
    scene: CaptureScene,
    opts: RunOpts,
    /// Frames to play.
    frames: u32,
    /// The next frame to play, once the scene has started.
    frame: Option<u32>,
    home_camera: Option<Transform>,
}

/// Runs the lab scene `name` with `opts` and returns what was recorded.
#[cfg(test)]
pub fn run_scene(name: &str, opts: RunOpts) -> Telemetry {
    let scene = lab_scenes()
        .into_iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("no lab scene `{name}`"));
    let frames = (opts.seconds * opts.render_hz).round() as u32;
    let _slot = Slot::take();
    let mut app = App::new();
    app.add_plugins((capture::gpu_free_plugins(), PhysicsPlugins::default()))
        .add_plugins((
            world::WorldPlugin,
            cat::CatPlugin,
            input::InputPlugin,
            movement::MovementPlugin,
            pose::PosePlugin,
            tuning::TuningPlugin,
            camera_rig::CameraRigPlugin,
            telemetry::TelemetryPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / f64::from(opts.render_hz),
        )))
        .insert_resource(Time::<Fixed>::from_hz(f64::from(opts.fixed_hz)))
        .insert_resource(InputSource::Scripted)
        .insert_resource(Playing {
            scene,
            opts,
            frames,
            frame: None,
            home_camera: None,
        })
        .add_systems(
            PreUpdate,
            play.in_set(InputSystems::Read).after(sync_course),
        );
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    let mut updates = 0;
    while app.world().resource::<Playing>().frame != Some(frames) {
        app.update();
        updates += 1;
        assert!(
            updates <= frames + MAX_START_FRAMES,
            "scene `{name}` did not start"
        );
    }
    app.world_mut()
        .resource_mut::<Recorder>()
        .stop()
        .expect("the scene was recorded")
}

/// `run_scene`, run once per process for each scene and options.
#[cfg(test)]
pub fn cached(name: &str, opts: RunOpts) -> &'static Telemetry {
    type Runs = HashMap<String, &'static OnceLock<Telemetry>>;
    static RUNS: OnceLock<Mutex<Runs>> = OnceLock::new();
    let key = format!("{name} {opts:?}");
    let cell: &'static OnceLock<Telemetry> = RUNS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(key)
        .or_insert_with(|| Box::leak(Box::default()));
    cell.get_or_init(|| run_scene(name, opts))
}

/// One of `MAX_PARALLEL_RUNS` places to run a scene (or a physcat rollout), held until dropped.
#[cfg(test)]
pub(crate) struct Slot;

#[cfg(test)]
static SLOTS: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

#[cfg(test)]
impl Slot {
    pub(crate) fn take() -> Self {
        let (busy, freed) = &SLOTS;
        let mut busy = freed
            .wait_while(busy.lock().unwrap_or_else(|e| e.into_inner()), |n| {
                *n >= MAX_PARALLEL_RUNS
            })
            .unwrap_or_else(|e| e.into_inner());
        *busy += 1;
        Slot
    }
}

#[cfg(test)]
impl Drop for Slot {
    fn drop(&mut self) {
        let (busy, freed) = &SLOTS;
        *busy.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        freed.notify_one();
    }
}

/// Starts the scene once its course is loaded, then plays a frame per update and starts recording.
#[cfg(test)]
fn play(
    mut stage: SceneStage,
    mut run: ResMut<Playing>,
    mut recorder: ResMut<Recorder>,
    time: Res<Time<Virtual>>,
) {
    let run = &mut *run;
    let frame = match run.frame {
        Some(frame) => frame,
        None => {
            if !stage.start(&run.scene, &mut run.home_camera) {
                return;
            }
            recorder.start(
                &run.scene.name,
                &run.scene.course,
                run.opts.render_hz,
                run.opts.fixed_hz,
                time.elapsed_secs_f64(),
            );
            0
        }
    };
    if frame < run.frames {
        stage.play(&run.scene, frame, run.opts.render_hz);
        run.frame = Some(frame + 1);
    }
}
