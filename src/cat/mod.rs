//! The cat: one root entity with the skeleton and its skinned mesh, that later tasks hang physics on.

pub mod mesh;
pub mod skeleton;

pub use skeleton::{CatBones, bone_def};

use bevy::mesh::skinning::SkinnedMeshInverseBindposes;
use bevy::prelude::*;

/// Where the cat starts, in world space.
pub const CAT_SPAWN: Vec3 = Vec3::new(0.0, 0.5, 0.0);

/// Marks the cat's root entity.
#[derive(Component)]
pub struct Cat;

pub struct CatPlugin;

impl Plugin for CatPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((skeleton::SkeletonPlugin, mesh::MeshPlugin))
            .add_systems(Startup, spawn_cat);
    }
}

/// Whether this run is the `--shot` scene `name`, for scenes that need a debug view switched on.
fn running_shot(name: &str) -> bool {
    matches!(crate::shots::parse_args(std::env::args().skip(1)), Ok(Some(args)) if args.scene == name)
}

fn spawn_cat(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut bindposes: ResMut<Assets<SkinnedMeshInverseBindposes>>,
) {
    let cat = commands
        .spawn((
            Name::new("Cat"),
            Cat,
            Transform::from_translation(CAT_SPAWN),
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
