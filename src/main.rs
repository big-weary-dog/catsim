//! catsim: registers each area's plugin. New features go in their own module's plugin, not here.

mod camera;
mod cat;
mod input;
mod player;
mod shots;
mod world;

use avian3d::prelude::*;
use bevy::prelude::*;

fn main() -> AppExit {
    App::new()
        .add_plugins((DefaultPlugins, PhysicsPlugins::default()))
        .add_plugins((
            world::WorldPlugin,
            cat::CatPlugin,
            player::PlayerPlugin,
            camera::CameraPlugin,
            input::InputPlugin,
            shots::ShotsPlugin,
        ))
        .run()
}
