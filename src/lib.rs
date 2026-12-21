//! catsim: every module of the game, as a library so that the binary (`main.rs`) and the physcat tools
//! link the same code. `run` is the program; `bench` is what they step. Registers each area's plugin; new features go in their own module's plugin, not here.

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

/// The program: the game (windowed, or a headless capture run).
pub fn run() -> AppExit {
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

/// What the physcat tools step: physcat's plant seam, its two engines and the cats they take.
pub mod bench {
    pub use crate::physcat::aba::caps::link_cap;
    pub use crate::physcat::aba::harness::AbaCat;
    pub use crate::physcat::aba::model::{Link, Passive, Shape, Tree};
    pub use crate::physcat::aba::solver::{Pad, Settings};
    pub use crate::physcat::aba::world::Obstacle;
    pub use crate::physcat::body::SegmentState;
    pub use crate::physcat::body::{BODY, Body, Hinge, Segment, Stance};
    pub use crate::physcat::learn::walk;
    pub use crate::physcat::mj;
    pub use crate::physcat::muscle::{Command, Group, strength};
    pub use crate::physcat::plant::{Layout, NextLevel, Plant, ground};
    pub use crate::physcat::{DROP_M, FRICTION, PHYSICS_HZ};
}
