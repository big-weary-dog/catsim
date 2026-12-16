//! Telemetry: a numeric record of a scene run, for sheets and checks to measure the cat against
//! `assets/reference/cat-reference.json`.
//!
//! `cargo run -- --scene <name|all> --out <dir> --telemetry` records each scene from capture's
//! `SceneStarted` (the cat placed at its start) to `SceneEnded`, one record per rendered frame (after
//! transforms propagate) and one per fixed step (after physics), and writes `<dir>/<scene>-telemetry.json`
//! in `TelemetrySet::Write` (`Last`). What a record holds is in `record.rs`; which bone is which
//! reference joint, and the angle conventions, are in `joints.rs`. Outside capture, drive `Recorder`
//! and `record::record_step` directly, or build records from bones with `Record::from_bones`.
//!
//! The measuring scenes (`a-*`, on the `lab` course) are in `scenes.rs`.

pub mod joints;
pub mod record;
pub mod scenes;

use bevy::prelude::*;
use bevy::transform::TransformSystems;

use crate::capture::{AddCaptureScene, CAPTURE_HZ, CaptureArgs, SceneEnded, SceneStarted};
use crate::input::InputSystems;
pub use record::{RecordKind, Recorder};

/// Where telemetry files are written, in `Last`; run after it to read `Recorder::finished`.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TelemetrySet {
    Write,
}

pub struct TelemetryPlugin;

impl Plugin for TelemetryPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Recorder>()
            .add_message::<SceneStarted>()
            .add_message::<SceneEnded>()
            .configure_sets(Last, TelemetrySet::Write)
            .add_systems(
                PreUpdate,
                start_recording
                    .after(InputSystems::Read)
                    .run_if(telemetry_requested),
            )
            .add_systems(
                FixedLast,
                (|world: &mut World| record::record_step(world, RecordKind::Fixed))
                    .run_if(recording),
            )
            .add_systems(
                PostUpdate,
                (|world: &mut World| record::record_step(world, RecordKind::Frame))
                    .after(TransformSystems::Propagate)
                    .run_if(recording),
            )
            .add_systems(
                Last,
                write_telemetry
                    .in_set(TelemetrySet::Write)
                    .run_if(telemetry_requested),
            );
        for scene in scenes::lab_scenes() {
            app.add_capture_scene(scene);
        }
    }
}

fn telemetry_requested(args: Option<Res<CaptureArgs>>) -> bool {
    args.is_some_and(|args| args.telemetry)
}

fn recording(recorder: Res<Recorder>) -> bool {
    recorder.is_recording()
}

fn start_recording(
    mut started: MessageReader<SceneStarted>,
    mut recorder: ResMut<Recorder>,
    time: Res<Time<Virtual>>,
    fixed: Res<Time<Fixed>>,
) {
    for scene in started.read() {
        let fixed_hz = 1.0 / fixed.timestep().as_secs_f32();
        recorder.start(
            &scene.name,
            &scene.course,
            CAPTURE_HZ as f32,
            fixed_hz,
            time.elapsed_secs_f64(),
        );
    }
}

fn write_telemetry(
    mut ended: MessageReader<SceneEnded>,
    mut recorder: ResMut<Recorder>,
    args: Res<CaptureArgs>,
    mut exit: MessageWriter<AppExit>,
) {
    for scene in ended.read() {
        let Some(telemetry) = recorder.stop() else {
            continue;
        };
        let path = args.out.join(format!("{}-telemetry.json", scene.name));
        match telemetry.write(&path) {
            Ok(()) => info!(
                "saved {} ({} records)",
                path.display(),
                telemetry.records.len()
            ),
            Err(err) => {
                error!("cannot save telemetry: {err}");
                exit.write(AppExit::error());
            }
        }
    }
}
