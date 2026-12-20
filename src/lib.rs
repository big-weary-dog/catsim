//! catsim: every module of the game, as a library so that the binary (`main.rs`) and the scale bench
//! (`benches/physcat_scale`, its own crate) link the same code. `run` is the program; `bench` is what the
//! bench steps. Registers each area's plugin; new features go in their own module's plugin, not here.

mod analysis;
mod camera_rig;
mod capture;
mod cat;
mod input;
mod movement;
mod physcat;
mod physview;
mod pose;
#[allow(dead_code, reason = "reference data is consumed by later tasks")]
mod reference;
mod tapeview;
mod telemetry;
mod tuning;
mod world;

use avian3d::prelude::*;
use bevy::prelude::*;

/// The program: a physcat tool (`--physcat-optimise`, `--physcat-clips`), or the game (windowed, or a
/// headless capture run). `--physcat-engine avian|aba` picks physcat's engine for any of them.
pub fn run() -> AppExit {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = physcat::plant::Engine::from_args(&args) {
        eprintln!("{e}");
        return AppExit::error();
    }
    let args = physcat::plant::without_engine_flag(&args);
    let tool = match args.first().map(String::as_str) {
        Some("--physcat-optimise") => Some(physcat::optimise::main as fn(&[String]) -> _),
        Some("--physcat-clips") => Some(physcat::clips::main as fn(&[String]) -> _),
        _ => None,
    };
    if let Some(tool) = tool {
        return match tool(&args[1..]) {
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
            physview::PhysViewPlugin,
            tapeview::TapeViewPlugin,
        ))
        .run()
}

/// What the scale bench steps: physcat's plant seam, its two engines and the cats they take.
pub mod bench {
    pub use crate::physcat::aba::caps::link_cap;
    pub use crate::physcat::aba::harness::AbaCat;
    pub use crate::physcat::aba::model::{Link, Passive, Shape, Tree};
    pub use crate::physcat::aba::solver::{Pad, Settings};
    pub use crate::physcat::body::{BODY, Body, Hinge, Segment, Stance};
    pub use crate::physcat::control::SegmentState;
    pub use crate::physcat::learn::walk;
    pub use crate::physcat::muscle::{Command, Group, strength};
    pub use crate::physcat::plant::{AvianCat, Layout, Plant, Rig, avian_app, ground};
    pub use crate::physcat::{DROP_M, FRICTION, PHYSICS_HZ};
}
