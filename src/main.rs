//! catsim: registers each area's plugin. New features go in their own module's plugin, not here.

mod camera_rig;
mod capture;
mod cat;
mod input;
mod movement;
mod playground;
mod pose;
mod shots;
mod tuning;
mod world;

use avian3d::prelude::*;
use bevy::prelude::*;

fn main() -> AppExit {
    App::new()
        .add_plugins((shots::default_plugins(), PhysicsPlugins::default()))
        .add_plugins((
            world::WorldPlugin,
            playground::PlaygroundPlugin,
            cat::CatPlugin,
            input::InputPlugin,
            movement::MovementPlugin,
            pose::PosePlugin,
            tuning::TuningPlugin,
            camera_rig::CameraRigPlugin,
            capture::CapturePlugin,
            shots::ShotsPlugin,
        ))
        .run()
}
