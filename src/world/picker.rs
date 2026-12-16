//! Course picker: the 'Course' section of the F1 tuning panel (every course file, the current one marked,
//! and a Restart button), and Backspace to restart. Changing `ActiveCourse` makes `sync_course` swap the
//! course and place the cat at its start.

use bevy::prelude::*;
use bevy_inspector_egui::bevy_egui::{EguiContext, PrimaryEguiContext, egui};

use super::{ActiveCourse, LoadedCourse, courses_dir, list_courses, load_course};
use crate::capture::{AddCaptureScene, CaptureScene};
use crate::movement::place_cat;

/// The capture scene that switches course with the panel open.
pub(crate) const SWITCH_SCENE: &str = "course-switch";
/// The course the switch scene runs on.
const SWITCH_TO: &str = "yard";

/// One course file as the panel lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CourseChoice {
    pub stem: String,
    pub name: String,
}

/// What a press in the Course section asks for.
pub(crate) enum CourseAction {
    Switch(String),
    Restart,
}

pub(crate) struct PickerPlugin;

impl Plugin for PickerPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, restart_key).add_capture_scene(
            CaptureScene::new(SWITCH_SCENE, vec![0.5])
                .on_course(SWITCH_TO)
                .following(),
        );
    }
}

/// Every course file in the courses folder, sorted by stem; a file that fails to load is listed by stem.
pub(crate) fn list_choices() -> Vec<CourseChoice> {
    let dir = courses_dir();
    list_courses(&dir)
        .into_iter()
        .map(|stem| {
            let name = load_course(&dir.join(&stem).with_extension("ron"))
                .map_or_else(|_| stem.clone(), |file| file.name);
            CourseChoice { stem, name }
        })
        .collect()
}

/// Draws the Course section: a button per course with the current one marked, and Restart.
pub(crate) fn course_section(
    ui: &mut egui::Ui,
    current: &str,
    choices: &[CourseChoice],
) -> Option<CourseAction> {
    let mut action = None;
    for choice in choices {
        let here = choice.stem == current;
        let label = if here {
            format!("> {} (current)", choice.name)
        } else {
            choice.name.clone()
        };
        if ui.selectable_label(here, label).clicked() {
            action = Some(CourseAction::Switch(choice.stem.clone()));
        }
    }
    if ui.button("Restart (Backspace)").clicked() {
        action = Some(CourseAction::Restart);
    }
    action
}

pub(crate) fn apply(world: &mut World, action: CourseAction) {
    match action {
        CourseAction::Switch(stem) => world.resource_mut::<ActiveCourse>().0 = stem,
        CourseAction::Restart => restart(world),
    }
}

/// Puts the cat at the start of the course that is shown.
pub(crate) fn restart(world: &mut World) {
    let Some(start) = world.get_resource::<LoadedCourse>().map(|l| l.file.start) else {
        return;
    };
    place_cat(world, start.at, Quat::from_rotation_y(start.heading));
}

/// Backspace restarts, unless a text field in the panel is taking the keys.
fn restart_key(world: &mut World) {
    if !world
        .resource::<ButtonInput<KeyCode>>()
        .just_pressed(KeyCode::Backspace)
    {
        return;
    }
    let typing = world
        .query_filtered::<&mut EguiContext, With<PrimaryEguiContext>>()
        .single_mut(world)
        .is_ok_and(|mut ctx| ctx.get_mut().egui_wants_keyboard_input());
    if !typing {
        restart(world);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CourseEntity, HOME_COURSE, spawn_world, sync_course};
    use super::*;
    use crate::cat::Cat;
    use crate::movement::CatBody;

    fn entities(app: &mut App) -> Vec<Entity> {
        app.world_mut()
            .query_filtered::<Entity, With<CourseEntity>>()
            .iter(app.world())
            .collect()
    }

    fn app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<ActiveCourse>()
            .add_systems(Startup, (spawn_world, sync_course).chain())
            .add_systems(PreUpdate, sync_course);
        app
    }

    #[test]
    fn switching_course_replaces_its_entities() {
        let mut app = app();
        app.update();
        let old = entities(&mut app);
        assert!(!old.is_empty());

        app.world_mut().resource_mut::<ActiveCourse>().0 = SWITCH_TO.into();
        app.update();
        let loaded = app.world().resource::<LoadedCourse>().clone();
        assert_eq!(loaded.stem, SWITCH_TO);
        let new = entities(&mut app);
        assert_eq!(
            new.len(),
            loaded.file.blocks.len() + loaded.file.marks.len()
        );
        assert!(old.iter().all(|e| !new.contains(e)));
        assert!(old.iter().all(|e| app.world().get_entity(*e).is_err()));
    }

    #[test]
    fn restart_puts_the_cat_at_the_current_start() {
        let mut app = app();
        app.world_mut().resource_mut::<ActiveCourse>().0 = SWITCH_TO.into();
        let cat = app
            .world_mut()
            .spawn((Cat, Transform::from_xyz(9.0, 9.0, 9.0)))
            .id();
        app.update();
        app.world_mut()
            .get_mut::<Transform>(cat)
            .unwrap()
            .translation = Vec3::splat(9.0);
        restart(app.world_mut());
        let start = app.world().resource::<LoadedCourse>().file.start.at;
        // The start is where the body's centre goes; the origin is the ground point under it.
        let centre =
            app.world().get::<Transform>(cat).unwrap().translation + CatBody::default().centre();
        assert!(centre.abs_diff_eq(start, 1e-5), "{centre} vs {start}");
    }

    #[test]
    fn lists_every_course_file_by_name() {
        let choices = list_choices();
        let name_of = |stem: &str| {
            choices
                .iter()
                .find(|c| c.stem == stem)
                .map(|c| c.name.as_str())
        };
        assert_eq!(name_of(HOME_COURSE), Some("Home"));
        assert_eq!(name_of(SWITCH_TO), Some("Yard"));
    }
}
