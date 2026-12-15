//! What the player asks the cat to do, gathered into `CatInput` each frame. Game code reads `CatInput`,
//! never raw keys or gamepads, so scripted scenes (see `shots`) can drive the cat the same way.

use bevy::prelude::*;

/// The player's intent this frame.
#[derive(Resource, Default, Debug, Clone, PartialEq)]
pub struct CatInput {
    /// Wanted movement relative to the camera: +x right, +y forward. Length is at most 1.
    pub move_dir: Vec2,
    /// Held: move slowly and low.
    pub prowl: bool,
    /// Held: jump (charging, or holding for a higher jump).
    pub jump: bool,
    /// `jump` went from released to held this frame.
    pub jump_pressed: bool,
    /// `jump` went from held to released this frame.
    pub jump_released: bool,
}

/// Where `CatInput`'s held fields come from. Shot mode sets `Scripted` so devices are ignored.
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputSource {
    #[default]
    Devices,
    Scripted,
}

/// Runs in `PreUpdate`: `Read` fills the held fields, then `Edges` derives `jump_pressed`/`jump_released`.
/// Game systems in `Update` and the fixed schedules see a finished `CatInput`.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum InputSystems {
    Read,
    Edges,
}

pub struct InputPlugin;

impl Plugin for InputPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CatInput>()
            .init_resource::<InputSource>()
            .configure_sets(
                PreUpdate,
                (InputSystems::Read, InputSystems::Edges)
                    .chain()
                    .after(bevy::input::InputSystems),
            )
            .add_systems(
                PreUpdate,
                (
                    read_devices
                        .in_set(InputSystems::Read)
                        .run_if(resource_equals(InputSource::Devices)),
                    update_jump_edges.in_set(InputSystems::Edges),
                ),
            );
    }
}

const STICK_DEADZONE: f32 = 0.15;

fn read_devices(
    keys: Res<ButtonInput<KeyCode>>,
    gamepads: Query<&Gamepad>,
    mut input: ResMut<CatInput>,
) {
    let any = |codes: &[KeyCode]| keys.any_pressed(codes.iter().copied());
    let axis = |neg: &[KeyCode], pos: &[KeyCode]| any(pos) as i8 as f32 - any(neg) as i8 as f32;

    let mut move_dir = Vec2::new(
        axis(
            &[KeyCode::KeyA, KeyCode::ArrowLeft],
            &[KeyCode::KeyD, KeyCode::ArrowRight],
        ),
        axis(
            &[KeyCode::KeyS, KeyCode::ArrowDown],
            &[KeyCode::KeyW, KeyCode::ArrowUp],
        ),
    );
    let mut prowl = any(&[
        KeyCode::ShiftLeft,
        KeyCode::ShiftRight,
        KeyCode::ControlLeft,
        KeyCode::ControlRight,
    ]);
    let mut jump = keys.pressed(KeyCode::Space);

    for gamepad in &gamepads {
        let stick = gamepad.left_stick();
        if stick.length() > STICK_DEADZONE {
            move_dir += stick;
        }
        prowl |= gamepad.pressed(GamepadButton::LeftTrigger2)
            || gamepad.pressed(GamepadButton::LeftTrigger);
        jump |= gamepad.pressed(GamepadButton::South);
    }

    input.move_dir = move_dir.clamp_length_max(1.0);
    input.prowl = prowl;
    input.jump = jump;
}

fn update_jump_edges(mut input: ResMut<CatInput>, mut was_held: Local<bool>) {
    input.jump_pressed = input.jump && !*was_held;
    input.jump_released = !input.jump && *was_held;
    *was_held = input.jump;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jump_edges_last_one_frame() {
        let mut app = App::new();
        app.add_plugins(InputPlugin)
            .insert_resource(InputSource::Scripted)
            .init_resource::<ButtonInput<KeyCode>>();
        let mut frame = |held: bool| {
            app.world_mut().resource_mut::<CatInput>().jump = held;
            app.update();
            let input = app.world().resource::<CatInput>();
            (input.jump_pressed, input.jump_released)
        };
        assert_eq!(frame(false), (false, false));
        assert_eq!(frame(true), (true, false));
        assert_eq!(frame(true), (false, false));
        assert_eq!(frame(false), (false, true));
        assert_eq!(frame(false), (false, false));
    }
}
