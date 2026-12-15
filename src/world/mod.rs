//! The level: a white ground slab and a course of boxes, lit by a sun with soft ambient light.

mod course;

use avian3d::prelude::*;
use bevy::light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap};
use bevy::pbr::DistanceFog;
use bevy::prelude::*;

use crate::shots::{AddShotScene, Step};
use course::{COURSE, GROUND_HALF, GROUND_THICKNESS, Tone};

const SKY: Color = Color::srgb(0.80, 0.88, 0.96);

pub struct WorldPlugin;

impl Plugin for WorldPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ClearColor(SKY))
            .insert_resource(GlobalAmbientLight {
                color: Color::srgb(0.9, 0.93, 1.0),
                brightness: 250.0,
                ..default()
            })
            .insert_resource(DirectionalLightShadowMap { size: 4096 })
            .add_systems(Startup, spawn_world)
            .add_systems(Update, add_camera_fog)
            .add_shot_scene(
                "course-wide",
                vec![
                    Step::camera(Vec3::new(2.0, 30.0, 22.0), Vec3::new(0.0, 0.0, -11.0)),
                    Step::wait(0.5),
                    Step::capture("course-wide"),
                ],
            )
            .add_shot_scene(
                "course-eye",
                vec![
                    Step::camera(Vec3::new(1.5, 0.6, 3.5), Vec3::new(0.0, 0.8, -8.0)),
                    Step::wait(0.5),
                    Step::capture("course-eye"),
                ],
            );
    }
}

fn spawn_world(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let material = |rgb: [f32; 3]| StandardMaterial {
        base_color: Color::srgb(rgb[0], rgb[1], rgb[2]),
        perceptual_roughness: 0.95,
        reflectance: 0.2,
        ..default()
    };
    let main = materials.add(material([0.96, 0.96, 0.95]));
    let accent = materials.add(material([0.88, 0.89, 0.92]));
    let ground_mat = materials.add(material([0.80, 0.81, 0.82]));

    let mut spawn_box = |name: &str, center: Vec3, size: Vec3, mat: Handle<StandardMaterial>| {
        commands.spawn((
            Name::new(name.to_string()),
            Mesh3d(meshes.add(Cuboid::from_size(size))),
            MeshMaterial3d(mat),
            Transform::from_translation(center),
            RigidBody::Static,
            Collider::cuboid(size.x, size.y, size.z),
        ));
    };

    spawn_box(
        "Ground",
        Vec3::new(0.0, -GROUND_THICKNESS / 2.0, 0.0),
        Vec3::new(GROUND_HALF * 2.0, GROUND_THICKNESS, GROUND_HALF * 2.0),
        ground_mat,
    );
    for (i, block) in COURSE.iter().enumerate() {
        let mat = match block.tone {
            Tone::Main => main.clone(),
            Tone::Accent => accent.clone(),
        };
        spawn_box(&format!("Block {i}"), block.center, block.size, mat);
    }

    commands.spawn((
        Name::new("Sun"),
        DirectionalLight {
            illuminance: 12_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-20.0, 30.0, 15.0).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 4,
            minimum_distance: 0.1,
            maximum_distance: 80.0,
            first_cascade_far_bound: 6.0,
            ..default()
        }
        .build(),
    ));
}

/// Gives every new camera pale distance fog so far boxes fade into the sky.
fn add_camera_fog(mut commands: Commands, cameras: Query<Entity, Added<Camera3d>>) {
    for camera in &cameras {
        commands.entity(camera).insert(DistanceFog {
            color: SKY,
            falloff: FogFalloff::Linear {
                start: 40.0,
                end: 140.0,
            },
            ..default()
        });
    }
}
