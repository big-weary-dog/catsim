//! What the player asks the cat to do, gathered into `CatInput` each frame. Game code reads `CatInput`,
//! never raw keys or gamepads, so scripted scenes (see `shots`) can drive the cat the same way. The device
//! bindings that fill it live in `movement::input`.

use bevy::prelude::*;

/// The player's intent this frame.
#[derive(Resource, Default, Debug, Clone, PartialEq)]
pub struct CatInput {
    /// Wanted movement relative to the camera: +x right, +y forward. Length is at most 1.
    pub move_dir: Vec2,
    /// Camera look this frame, in mouse counts: +x right, +y up. The right stick adds counts at a fixed rate.
    pub look: Vec2,
    /// Held: move slowly and low (crouch).
    pub prowl: bool,
    /// Held: speed up to a gallop.
    pub sprint: bool,
    /// Held: jump (charging, or holding for a higher jump).
    pub jump: bool,
    /// `jump` went from released to held this frame.
    pub jump_pressed: bool,
    /// `jump` went from held to released this frame.
    pub jump_released: bool,
}

/// Which way the player is looking round the cat, radians; 0 looks along -Z, positive turns left. Only look
/// input (and a cut, or a scene's fixed camera) changes it, never the camera's look-ahead or collision, so
/// movement reads "forward" from it without the camera's own motion feeding back into the steering.
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq)]
pub struct ViewYaw(pub f32);

/// The stick below this deflection is no stick.
const STICK_DEADZONE: f32 = 0.05;

/// The stick as a horizontal world direction (x, z) scaled by its deflection, with forward being `view_yaw`.
pub fn stick_world(input: &CatInput, view_yaw: ViewYaw) -> Vec2 {
    let forward = Vec2::new(-view_yaw.0.sin(), -view_yaw.0.cos());
    // Right of a ground direction (x, z) is (-z, x).
    let right = Vec2::new(-forward.y, forward.x);
    if input.move_dir.length() <= STICK_DEADZONE {
        Vec2::ZERO
    } else {
        right * input.move_dir.x + forward * input.move_dir.y
    }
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
            .init_resource::<ViewYaw>()
            .configure_sets(
                PreUpdate,
                (InputSystems::Read, InputSystems::Edges)
                    .chain()
                    .after(bevy::input::InputSystems),
            )
            .add_systems(PreUpdate, update_jump_edges.in_set(InputSystems::Edges));
    }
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
    fn stick_follows_the_view() {
        let mut input = CatInput::default();
        assert_eq!(stick_world(&input, ViewYaw(0.0)), Vec2::ZERO);
        input.move_dir = Vec2::Y;
        assert!((stick_world(&input, ViewYaw(0.0)) - Vec2::NEG_Y).length() < 1e-6);
        input.move_dir = Vec2::X;
        assert!((stick_world(&input, ViewYaw(0.0)) - Vec2::X).length() < 1e-6);
        // A quarter turn left: forward is -X, right is -Z.
        let quarter = ViewYaw(std::f32::consts::FRAC_PI_2);
        input.move_dir = Vec2::Y;
        assert!((stick_world(&input, quarter) - Vec2::NEG_X).length() < 1e-6);
        input.move_dir = Vec2::X;
        assert!((stick_world(&input, quarter) - Vec2::NEG_Y).length() < 1e-6);
    }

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
