//! catsim: registers each area's plugin. New features go in their own module's plugin, not here.

mod analysis;
mod camera_rig;
mod capture;
mod cat;
mod input;
mod movement;
mod physcat;
mod pose;
#[allow(dead_code, reason = "reference data is consumed by later tasks")]
mod reference;
mod telemetry;
mod tuning;
mod world;

use avian3d::prelude::*;
use bevy::prelude::*;

fn main() -> AppExit {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--physcat-optimise") {
        return match physcat::optimise::main(&args[1..]) {
            Ok(()) => AppExit::Success,
            Err(e) => {
                eprintln!("{e}");
                AppExit::error()
            }
        };
    }
    App::new()
        .add_plugins((capture::default_plugins(), PhysicsPlugins::default()))
        .add_plugins((
            world::WorldPlugin,
            cat::CatPlugin,
            input::InputPlugin,
            movement::MovementPlugin,
            pose::PosePlugin,
            tuning::TuningPlugin,
            camera_rig::CameraRigPlugin,
            capture::CapturePlugin,
            telemetry::TelemetryPlugin,
            analysis::AnalysisPlugin,
        ))
        .run()
}
