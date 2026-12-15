//! A placeholder camera looking at the cat's spawn from behind and above.

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::prelude::*;
use bevy::render::view::Msaa;

use crate::cat::CAT_SPAWN;

/// Where the placeholder camera sits, relative to `CAT_SPAWN` (the cat faces -Z).
const CAMERA_OFFSET: Vec3 = Vec3::new(0.0, 2.5, 5.0);

pub struct CameraPlugin;

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_camera);
    }
}

fn spawn_camera(mut commands: Commands) {
    commands.spawn((
        Name::new("Camera"),
        Camera3d::default(),
        Tonemapping::TonyMcMapface,
        Msaa::Sample4,
        Transform::from_translation(CAT_SPAWN + CAMERA_OFFSET).looking_at(CAT_SPAWN, Vec3::Y),
    ));
}
