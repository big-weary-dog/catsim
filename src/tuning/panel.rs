//! The in-game tuning panel. F1 shows or hides it: every tuning resource registered through
//! `register_tuning` gets a section to edit, save to `assets/tuning/<name>.ron` and reset, plus a move
//! readout and named presets (the whole set of files under `assets/tuning/presets/<name>/`).
//! A Course section picks the course and restarts it (Backspace too). F2 cycles slow motion (1x, 0.5x, 0.25x) on Bevy's virtual time.

use std::path::{Path, PathBuf};

use bevy::prelude::*;
use bevy_inspector_egui::DefaultInspectorConfigPlugin;
use bevy_inspector_egui::bevy_egui::{
    EguiContext, EguiPlugin, EguiPrimaryContextPass, PrimaryEguiContext, egui,
};
use bevy_inspector_egui::bevy_inspector::by_type_id;

use super::{TuningEntry, TuningRegistry, tuning_dir};
use crate::capture::{self, AddCaptureScene, CaptureScene};
use crate::cat::Cat;
use crate::movement::state::Movement;
use crate::world::ActiveCourse;
use crate::world::picker::{self, CourseAction, CourseChoice};

/// Game-time speeds F2 cycles through.
const SLOW_MO_SPEEDS: [f32; 3] = [1.0, 0.5, 0.25];
/// The capture scene that shows the panel open.
const SCENE: &str = "tuning-panel";

#[derive(Resource, Default)]
struct PanelState {
    open: bool,
    /// Index into `SLOW_MO_SPEEDS`.
    speed: usize,
    preset_name: String,
    /// The course files, listed each time the panel opens.
    courses: Vec<CourseChoice>,
    /// Result of the last save, load or reset, shown at the bottom.
    status: String,
}

pub struct TuningPanelPlugin;

impl Plugin for TuningPanelPlugin {
    fn build(&self, app: &mut App) {
        // The scene needs the panel open, and a capture run has no keyboard to press F1 on.
        let open = capture::running(SCENE) || capture::running(picker::SWITCH_SCENE);
        app.add_plugins((EguiPlugin::default(), DefaultInspectorConfigPlugin))
            .init_resource::<TuningRegistry>()
            .insert_resource(PanelState {
                open,
                courses: if open {
                    picker::list_choices()
                } else {
                    Vec::new()
                },
                ..default()
            })
            .add_systems(Update, toggle_keys)
            .add_systems(EguiPrimaryContextPass, panel_ui)
            .add_capture_scene(CaptureScene::new(SCENE, vec![0.5]));
    }
}

fn toggle_keys(
    keys: Res<ButtonInput<KeyCode>>,
    mut state: ResMut<PanelState>,
    mut time: ResMut<Time<Virtual>>,
) {
    if keys.just_pressed(KeyCode::F1) {
        state.open = !state.open;
        if state.open {
            state.courses = picker::list_choices();
        }
    }
    if keys.just_pressed(KeyCode::F2) {
        state.speed = (state.speed + 1) % SLOW_MO_SPEEDS.len();
        time.set_relative_speed(SLOW_MO_SPEEDS[state.speed]);
    }
}

/// What a button press in the panel asks for; applied once the UI is done with the world.
enum Action {
    Save(TuningEntry),
    Reset(TuningEntry),
    SavePreset,
    LoadPreset(String),
    Course(CourseAction),
}

fn panel_ui(world: &mut World) {
    if !world.resource::<PanelState>().open {
        return;
    }
    let Ok(ctx) = world
        .query_filtered::<&mut EguiContext, With<PrimaryEguiContext>>()
        .single(world)
    else {
        return;
    };
    let mut ctx = ctx.clone();
    let entries = world.resource::<TuningRegistry>().entries.clone();
    let readout = move_readout(world);
    let presets = list_presets(&preset_root());
    let registry = world.resource::<AppTypeRegistry>().0.clone();
    let mut preset_name = std::mem::take(&mut world.resource_mut::<PanelState>().preset_name);
    let speed = SLOW_MO_SPEEDS[world.resource::<PanelState>().speed];
    let status = world.resource::<PanelState>().status.clone();
    let courses = world.resource::<PanelState>().courses.clone();
    let current = world.resource::<ActiveCourse>().0.clone();
    let mut action = None;

    egui::Window::new("Tuning (F1)")
        .default_width(340.0)
        .default_height(560.0)
        .show(ctx.get_mut(), |ui| {
            ui.label(readout);
            ui.label(format!("Time {speed}x (F2 cycles 1x, 0.5x, 0.25x)"));
            ui.separator();
            egui::CollapsingHeader::new("Course")
                .default_open(true)
                .show(ui, |ui| {
                    if let Some(chosen) = picker::course_section(ui, &current, &courses) {
                        action = Some(Action::Course(chosen));
                    }
                });
            ui.collapsing("Presets", |ui| {
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(&mut preset_name);
                    if ui.button("Save preset").clicked() {
                        action = Some(Action::SavePreset);
                    }
                });
                for preset in &presets {
                    ui.horizontal(|ui| {
                        ui.label(preset);
                        if ui.button("Load").clicked() {
                            action = Some(Action::LoadPreset(preset.clone()));
                        }
                        if ui.button("Name").clicked() {
                            preset_name.clone_from(preset);
                        }
                    });
                }
            });
            egui::ScrollArea::vertical().show(ui, |ui| {
                for entry in &entries {
                    egui::CollapsingHeader::new(entry.name)
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                if ui.button("Save").clicked() {
                                    action = Some(Action::Save(*entry));
                                }
                                if ui.button("Reset to defaults").clicked() {
                                    action = Some(Action::Reset(*entry));
                                }
                            });
                            by_type_id::ui_for_resource(
                                world,
                                entry.type_id,
                                ui,
                                entry.name,
                                &registry.read(),
                            );
                        });
                }
            });
            if !status.is_empty() {
                ui.separator();
                ui.label(status);
            }
        });

    let mut state = world.resource_mut::<PanelState>();
    state.preset_name = preset_name.clone();
    let status = match action {
        None => None,
        Some(Action::Save(entry)) => Some(match (entry.save)(world) {
            Ok(path) => format!("Saved {}", path.display()),
            Err(err) => format!("Can't save {}: {err}", entry.name),
        }),
        Some(Action::Reset(entry)) => {
            (entry.reset)(world);
            Some(format!("{} reset to defaults (not saved)", entry.name))
        }
        Some(Action::SavePreset) => Some(save_preset(world, &preset_name)),
        Some(Action::LoadPreset(name)) => Some(load_preset(world, &name)),
        Some(Action::Course(chosen)) => {
            let message = match &chosen {
                CourseAction::Switch(stem) => format!("Course {stem}"),
                CourseAction::Restart => "Restarted".into(),
            };
            picker::apply(world, chosen);
            Some(message)
        }
    };
    if let Some(status) = status {
        world.resource_mut::<PanelState>().status = status;
    }
}

/// "Idle, 0.0 m/s, grounded" for the cat.
fn move_readout(world: &mut World) -> String {
    let mut cats = world.query_filtered::<&Movement, With<Cat>>();
    match cats.iter(world).next() {
        Some(m) => format!(
            "{:?}, {:.1} m/s, {}",
            m.state,
            m.ground_speed,
            if m.grounded { "grounded" } else { "in the air" }
        ),
        None => "no cat".into(),
    }
}

fn preset_root() -> PathBuf {
    tuning_dir().join("presets")
}

/// A preset name is a plain folder name.
fn valid_preset_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Names of the preset folders under `root`, sorted.
fn list_presets(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

fn save_preset(world: &mut World, name: &str) -> String {
    if !valid_preset_name(name) {
        return "Preset names are letters, digits, - and _".into();
    }
    let dir = preset_root().join(name);
    let entries = world.resource::<TuningRegistry>().entries.clone();
    for entry in &entries {
        if let Err(err) = (entry.save_to)(world, &dir) {
            return format!("Can't save preset {name}: {err}");
        }
    }
    format!("Saved preset {name} ({} files)", entries.len())
}

fn load_preset(world: &mut World, name: &str) -> String {
    let dir = preset_root().join(name);
    if !dir.is_dir() {
        return format!("No preset {name}");
    }
    let entries = world.resource::<TuningRegistry>().entries.clone();
    for entry in &entries {
        (entry.load_from)(world, &dir);
    }
    format!("Loaded preset {name} (not saved to assets/tuning)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_names_are_plain() {
        assert!(valid_preset_name("floaty-2"));
        assert!(!valid_preset_name(""));
        assert!(!valid_preset_name("../x"));
    }

    #[test]
    fn missing_preset_folder_lists_nothing() {
        assert!(list_presets(Path::new("/nonexistent/presets")).is_empty());
    }
}
