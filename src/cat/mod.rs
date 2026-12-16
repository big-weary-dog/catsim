//! The cat: one root entity with the skeleton and its skinned mesh, that later tasks hang physics on.

pub mod gallery;
pub mod mesh;
pub mod skeleton;

pub use skeleton::{CatBones, bone_def};

use bevy::mesh::skinning::SkinnedMeshInverseBindposes;
use bevy::prelude::*;

use crate::movement::CatBody;

/// Where the cat's body centre starts, in world space; its origin (the ground point under it) starts
/// `CatBody::centre` lower.
pub const CAT_SPAWN: Vec3 = Vec3::new(0.0, 0.5, 0.0);

/// Marks the cat's root entity.
#[derive(Component)]
pub struct Cat;

pub struct CatPlugin;

impl Plugin for CatPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            skeleton::SkeletonPlugin,
            mesh::MeshPlugin,
            gallery::GalleryPlugin,
        ))
        .add_systems(Startup, spawn_cat);
    }
}

fn spawn_cat(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut bindposes: ResMut<Assets<SkinnedMeshInverseBindposes>>,
    body: Res<CatBody>,
) {
    let cat = commands
        .spawn((
            Name::new("Cat"),
            Cat,
            Transform::from_translation(CAT_SPAWN - body.centre()),
            Visibility::default(),
        ))
        .id();
    let bones = skeleton::spawn_skeleton(&mut commands, cat);
    mesh::spawn_mesh(
        &mut commands,
        cat,
        &bones,
        &mut meshes,
        &mut materials,
        &mut bindposes,
    );
}
