//! The level: a white ground slab lit by a sun with soft ambient light, and one course of boxes and floor
//! marks on it, loaded from `assets/courses/<ActiveCourse>.ron` (see `course`). Changing `ActiveCourse`
//! swaps the course and puts the cat at its start.

mod course;
pub(crate) mod picker;
mod reach;
mod tour;

use avian3d::prelude::*;
use bevy::light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap};
use bevy::pbr::DistanceFog;
use bevy::prelude::*;

use crate::capture::{AddCaptureScene, CaptureScene};
use crate::movement::place_cat;
use course::Tone;
pub(crate) use course::list_courses;
pub(crate) use course::{CourseFile, courses_dir, load_course};
pub(crate) use course::{GROUND_HALF, GROUND_THICKNESS};

/// The course every run starts on, and the one a course that fails to load falls back to.
pub(crate) const HOME_COURSE: &str = "home";

const SKY: Color = Color::srgb(0.80, 0.88, 0.96);

/// The game flag that starts on the open floor: the ground and nothing else.
pub const OPEN_FLOOR_FLAG: &str = "--open-floor";
/// The course `OPEN_FLOOR_FLAG` loads.
pub(crate) const OPEN_FLOOR_COURSE: &str = "open-floor";

/// The stem of the course to show, in `assets/courses`. Change it to swap courses.
#[derive(Resource, Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveCourse(pub String);

impl Default for ActiveCourse {
    fn default() -> Self {
        if std::env::args().any(|a| a == OPEN_FLOOR_FLAG) {
            return Self(OPEN_FLOOR_COURSE.into());
        }
        Self(HOME_COURSE.into())
    }
}

/// Marks every entity that belongs to the shown course; they are despawned when it changes.
#[derive(Component)]
pub(crate) struct CourseEntity;

/// The course that is spawned: the `ActiveCourse` it was loaded for, and its file (home's, if that one
/// failed to load).
#[derive(Resource, Debug, Clone)]
pub(crate) struct LoadedCourse {
    pub stem: String,
    pub file: CourseFile,
}

/// The materials courses are drawn with.
#[derive(Resource)]
pub(crate) struct CourseMaterials {
    main: Handle<StandardMaterial>,
    accent: Handle<StandardMaterial>,
}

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
            .init_resource::<ActiveCourse>()
            .add_plugins((reach::ReachPlugin, tour::TourPlugin, picker::PickerPlugin))
            .add_systems(Startup, (spawn_world, sync_course).chain())
            .add_systems(PreUpdate, sync_course)
            .add_systems(Update, add_camera_fog)
            .add_capture_scene(
                CaptureScene::new("course-wide", vec![0.5])
                    .with_camera(Vec3::new(2.0, 30.0, 22.0), Vec3::new(0.0, 0.0, -11.0)),
            )
            .add_capture_scene(
                CaptureScene::new("course-eye", vec![0.5])
                    .with_camera(Vec3::new(1.5, 0.6, 3.5), Vec3::new(0.0, 0.8, -8.0)),
            )
            .add_capture_scene(playground_overview());
    }
}

/// Home's playground, south (+Z) of the start, from four sides.
fn playground_overview() -> CaptureScene {
    CaptureScene::new("playground-overview", vec![]).with_views(vec![
        (
            0.5,
            Vec3::new(0.0, 45.0, 75.0),
            Vec3::new(0.0, 0.0, 28.0),
            "high",
        ),
        (
            1.0,
            Vec3::new(-32.0, 12.0, 12.0),
            Vec3::new(2.0, 1.0, 30.0),
            "west",
        ),
        (
            1.5,
            Vec3::new(30.0, 14.0, 55.0),
            Vec3::new(-4.0, 1.0, 30.0),
            "southeast",
        ),
        (
            2.0,
            Vec3::new(-14.0, 7.0, 62.0),
            Vec3::new(-2.0, 3.0, 40.0),
            "drops",
        ),
    ])
}

/// Loads course `stem` from `assets/courses`, falling back to home (with an error logged) if it fails.
pub(crate) fn load_or_home(stem: &str) -> Option<CourseFile> {
    let path = |stem: &str| courses_dir().join(stem).with_extension("ron");
    match load_course(&path(stem)) {
        Ok(file) => return Some(file),
        Err(err) => error!("course `{stem}`: {err}; falling back to `{HOME_COURSE}`"),
    }
    if stem == HOME_COURSE {
        return None;
    }
    load_course(&path(HOME_COURSE))
        .inspect_err(|err| error!("course `{HOME_COURSE}`: {err}"))
        .ok()
}

/// Spawns the active course if it is not the one spawned: despawns every `CourseEntity`, spawns the new
/// course's boxes and marks, and puts the cat at its start (except at startup, where the cat spawns there).
pub(crate) fn sync_course(
    mut commands: Commands,
    active: Res<ActiveCourse>,
    loaded: Option<Res<LoadedCourse>>,
    old: Query<Entity, With<CourseEntity>>,
    looks: Res<CourseMaterials>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if loaded.as_ref().is_some_and(|l| l.stem == active.0) {
        return;
    }
    for entity in &old {
        commands.entity(entity).despawn();
    }
    let file = load_or_home(&active.0).unwrap_or_else(|| CourseFile {
        name: "Empty".into(),
        start: course::Start {
            at: crate::cat::CAT_SPAWN,
            heading: 0.0,
        },
        blocks: Vec::new(),
        marks: Vec::new(),
        route: Vec::new(),
    });

    for (i, def) in file.blocks.iter().enumerate() {
        let block = def.block();
        let material = match block.tone {
            Tone::Main => looks.main.clone(),
            Tone::Accent => looks.accent.clone(),
        };
        let name = def.id.clone().unwrap_or_else(|| format!("Block {i}"));
        commands.spawn((
            Name::new(name),
            CourseEntity,
            Mesh3d(meshes.add(Cuboid::from_size(block.size))),
            MeshMaterial3d(material),
            Transform::from_translation(block.center),
            RigidBody::Static,
            Collider::cuboid(block.size.x, block.size.y, block.size.z),
        ));
    }
    let mut tints = Vec::<((f32, f32, f32), Handle<StandardMaterial>)>::new();
    for mark in &file.marks {
        let material = match tints.iter().find(|(tint, _)| *tint == mark.tint) {
            Some((_, handle)) => handle.clone(),
            None => {
                let (r, g, b) = mark.tint;
                let handle = materials.add(matte(Color::srgb(r, g, b)));
                tints.push((mark.tint, handle.clone()));
                handle
            }
        };
        commands.spawn((
            Name::new("Mark"),
            CourseEntity,
            Mesh3d(meshes.add(Cuboid::new(mark.size.x, 0.01, mark.size.y))),
            MeshMaterial3d(material),
            Transform::from_xyz(mark.at.x, 0.005, mark.at.y),
        ));
    }

    if loaded.is_some() {
        let start = file.start;
        commands.queue(move |world: &mut World| {
            place_cat(world, start.at, Quat::from_rotation_y(start.heading));
        });
    }
    commands.insert_resource(LoadedCourse {
        stem: active.0.clone(),
        file,
    });
}

/// The matte look every surface in the world shares.
fn matte(color: Color) -> StandardMaterial {
    StandardMaterial {
        base_color: color,
        perceptual_roughness: 0.95,
        reflectance: 0.2,
        ..default()
    }
}

fn spawn_world(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(CourseMaterials {
        main: materials.add(matte(Color::srgb(0.96, 0.96, 0.95))),
        accent: materials.add(matte(Color::srgb(0.88, 0.89, 0.92))),
    });

    let ground = Vec3::new(GROUND_HALF * 2.0, GROUND_THICKNESS, GROUND_HALF * 2.0);
    commands.spawn((
        Name::new("Ground"),
        Mesh3d(meshes.add(Cuboid::from_size(ground))),
        MeshMaterial3d(materials.add(matte(Color::srgb(0.80, 0.81, 0.82)))),
        Transform::from_xyz(0.0, -GROUND_THICKNESS / 2.0, 0.0),
        RigidBody::Static,
        Collider::cuboid(ground.x, ground.y, ground.z),
    ));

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cat::Cat;
    use crate::movement::CatBody;

    fn count(app: &mut App) -> usize {
        app.world_mut()
            .query_filtered::<(), With<CourseEntity>>()
            .iter(app.world())
            .count()
    }

    #[test]
    fn changing_course_respawns_and_places_the_cat() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<ActiveCourse>()
            .add_systems(Startup, (spawn_world, sync_course).chain())
            .add_systems(PreUpdate, sync_course);
        let cat = app
            .world_mut()
            .spawn((Cat, Transform::from_xyz(5.0, 5.0, 5.0)))
            .id();
        app.update();
        let home = count(&mut app);
        assert!(home > 0);
        assert_eq!(app.world().resource::<LoadedCourse>().stem, HOME_COURSE);

        // A missing course logs an error and shows home, with the cat at home's start.
        app.world_mut().resource_mut::<ActiveCourse>().0 = "no-such-course".into();
        app.update();
        assert_eq!(count(&mut app), home);
        let loaded = app.world().resource::<LoadedCourse>();
        assert_eq!(loaded.stem, "no-such-course");
        let start = loaded.file.start.at;
        // The start is where the body's centre goes; the origin is the ground point under it.
        let centre =
            app.world().get::<Transform>(cat).unwrap().translation + CatBody::default().centre();
        assert!(centre.abs_diff_eq(start, 1e-5), "{centre} vs {start}");
    }
}
