//! The camera rig. For now a fixed placeholder camera looking at the cat's spawn from behind and above;
//! the camera task replaces it with a follow rig driven by `CatInput::look`.

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::prelude::*;
use bevy::render::view::Msaa;

use crate::cat::CAT_SPAWN;

/// Where the placeholder camera sits, relative to `CAT_SPAWN` (the cat faces -Z).
const CAMERA_OFFSET: Vec3 = Vec3::new(0.0, 2.5, 5.0);

pub struct CameraRigPlugin;

impl Plugin for CameraRigPlugin {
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
