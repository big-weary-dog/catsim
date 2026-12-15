//! Device bindings: one action layer for keyboard+mouse and gamepad, copied into `CatInput` each frame.
//! Uses leafwing-input-manager so bindings are data (an `InputMap`) that a settings screen or `input.ron`
//! can later rebind. Scripted scenes set `InputSource::Scripted`, and then this layer is skipped.

use bevy::prelude::*;
use leafwing_input_manager::plugin::InputManagerSystem;
use leafwing_input_manager::prelude::*;

use crate::input::{CatInput, InputSource, InputSystems};

/// Radial dead zone of the move stick.
const STICK_DEADZONE: f32 = 0.15;
/// `CatInput::look` per mouse count.
const MOUSE_LOOK_SCALE: f32 = 1.0;
/// `CatInput::look` per second at full right-stick deflection.
const STICK_LOOK_SCALE: f32 = 600.0;

/// What the player can ask the cat to do.
#[derive(Actionlike, Debug, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CatAction {
    #[actionlike(DualAxis)]
    Move,
    /// Mouse motion (counts).
    #[actionlike(DualAxis)]
    MouseLook,
    /// Right stick (deflection), scaled by frame time.
    #[actionlike(DualAxis)]
    StickLook,
    Jump,
    Prowl,
    Sprint,
}

impl CatAction {
    /// The default bindings, following the control scheme in `docs/design/parkour-controls.md`.
    pub fn default_input_map() -> InputMap<Self> {
        let stick = GamepadStick::LEFT.with_circle_deadzone(STICK_DEADZONE);
        InputMap::default()
            .with_dual_axis(Self::Move, VirtualDPad::wasd())
            .with_dual_axis(Self::Move, VirtualDPad::arrow_keys())
            .with_dual_axis(Self::Move, stick)
            .with_dual_axis(Self::MouseLook, MouseMove::default())
            .with_dual_axis(
                Self::StickLook,
                GamepadStick::RIGHT.with_circle_deadzone(STICK_DEADZONE),
            )
            .with(Self::Jump, KeyCode::Space)
            .with(Self::Jump, GamepadButton::South)
            .with(Self::Prowl, KeyCode::ControlLeft)
            .with(Self::Prowl, KeyCode::ControlRight)
            .with(Self::Prowl, KeyCode::KeyC)
            .with(Self::Prowl, GamepadButton::East)
            .with(Self::Prowl, GamepadButton::LeftTrigger2)
            .with(Self::Sprint, KeyCode::ShiftLeft)
            .with(Self::Sprint, GamepadButton::RightTrigger)
    }
}

pub(super) struct MovementInputPlugin;

impl Plugin for MovementInputPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(InputManagerPlugin::<CatAction>::default())
            .configure_sets(
                PreUpdate,
                InputSystems::Read.after(InputManagerSystem::ManualControl),
            )
            .add_systems(Startup, spawn_player_input)
            .add_systems(
                PreUpdate,
                read_actions
                    .in_set(InputSystems::Read)
                    .run_if(resource_equals(InputSource::Devices)),
            );
    }
}

fn spawn_player_input(mut commands: Commands) {
    commands.spawn((
        Name::new("Player input"),
        CatAction::default_input_map(),
        ActionState::<CatAction>::default(),
    ));
}

fn read_actions(
    time: Res<Time>,
    actions: Single<&ActionState<CatAction>>,
    mut input: ResMut<CatInput>,
) {
    let actions = *actions;
    input.move_dir = actions.axis_pair(&CatAction::Move).clamp_length_max(1.0);
    // Mouse +y is down; look +y is up.
    let mouse = actions.axis_pair(&CatAction::MouseLook) * Vec2::new(1.0, -1.0);
    input.look = mouse * MOUSE_LOOK_SCALE
        + actions.axis_pair(&CatAction::StickLook) * STICK_LOOK_SCALE * time.delta_secs();
    input.prowl = actions.pressed(&CatAction::Prowl);
    input.sprint = actions.pressed(&CatAction::Sprint);
    input.jump = actions.pressed(&CatAction::Jump);
}

#[cfg(test)]
mod tests {
    use bevy::input::InputPlugin as BevyInputPlugin;

    use super::*;

    fn app() -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            BevyInputPlugin,
            crate::input::InputPlugin,
            MovementInputPlugin,
        ));
        app.update();
        app
    }

    #[test]
    fn keys_reach_cat_input() {
        let mut app = app();
        KeyCode::KeyW.press(app.world_mut());
        KeyCode::Space.press(app.world_mut());
        KeyCode::ShiftLeft.press(app.world_mut());
        app.update();
        let input = app.world().resource::<CatInput>();
        assert_eq!(input.move_dir, Vec2::Y);
        assert!(input.jump && input.jump_pressed && input.sprint && !input.prowl);
    }

    #[test]
    fn scripted_source_ignores_devices() {
        let mut app = app();
        app.insert_resource(InputSource::Scripted);
        KeyCode::Space.press(app.world_mut());
        app.update();
        assert!(!app.world().resource::<CatInput>().jump);
    }
}
