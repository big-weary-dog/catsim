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
    let mut app = App::new();
    app.add_plugins((shots::default_plugins(), PhysicsPlugins::default()))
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
        ));
    // `--scene` runs (capture) and `--shot` runs both script the game, so only one may take over.
    if !capture::requested() {
        app.add_plugins(shots::ShotsPlugin);
    }
    app.run()
}
