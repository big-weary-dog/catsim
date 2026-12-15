//! The cat: one root entity that later tasks hang the skeleton, mesh and physics on.

pub mod skeleton;

pub use skeleton::{CatBones, bone_def};

use bevy::prelude::*;

/// Where the cat starts, in world space.
pub const CAT_SPAWN: Vec3 = Vec3::new(0.0, 0.5, 0.0);

/// Marks the cat's root entity.
#[derive(Component)]
pub struct Cat;

pub struct CatPlugin;

impl Plugin for CatPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(skeleton::SkeletonPlugin)
            .add_systems(Startup, spawn_cat);
    }
}

fn spawn_cat(mut commands: Commands) {
    let cat = commands
        .spawn((
            Name::new("Cat"),
            Cat,
            Transform::from_translation(CAT_SPAWN),
            Visibility::default(),
        ))
        .id();
    skeleton::spawn_skeleton(&mut commands, cat);
}
