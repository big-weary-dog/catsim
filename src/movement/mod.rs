//! The cat controller: turns `CatInput` into motion. Each move lives in its own file and plugin, all
//! registered here, so the tasks that fill them never touch each other's code.
//!
//! Movement runs in `FixedUpdate`, before physics steps, in the ordered sets of `MoveSet`.

mod body;
mod climb;
mod input;
mod jump;
mod landing;
mod run;
pub mod state;

use avian3d::prelude::{AngularVelocity, LinearVelocity, Position, Rotation};
use bevy::prelude::*;
use bevy_tnua::TnuaToggle;
use bevy_tnua::prelude::TnuaController;

use crate::camera_rig::CameraCut;
use crate::cat::Cat;
pub use body::CatBody;
pub(crate) use climb::{Climb, ClimbShape, ClimbTuning, Keyed, ROOM, WALL_GAP_M};
pub(crate) use jump::{JumpKind, JumpTuning};
pub use landing::Landing;
pub(crate) use landing::LandingTuning;
pub(crate) use run::RunTuning;
#[allow(unused_imports, reason = "used by the move tasks")]
pub use state::{MoveState, Movement};

/// Ordered stages of the controller in `FixedUpdate`.
#[allow(dead_code, reason = "used by the move tasks")]
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoveSet {
    /// Read the world: ground contact, ledges, walls. `Movement::time_in_state` advances here.
    Sense,
    /// Pick the next `MoveState` from the sensed world and `CatInput`.
    Decide,
    /// Act on the state: set velocities and forces for the physics step.
    Act,
}

pub struct MovementPlugin;

impl Plugin for MovementPlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            FixedUpdate,
            (MoveSet::Sense, MoveSet::Decide, MoveSet::Act).chain(),
        )
        .add_plugins((
            state::StatePlugin,
            body::BodyPlugin,
            input::MovementInputPlugin,
            run::RunPlugin,
            jump::JumpPlugin,
            climb::ClimbPlugin,
            landing::LandingPlugin,
        ));
    }
}

/// Puts every cat's body centre at `at`, turned by `rotation` about it, as if it had just spawned there: the
/// origin (the ground point under the cat) goes `CatBody::centre` under `at` in the cat's frame, velocities
/// are zeroed and the controller's state (move, heading, jump, climb, landing, Tnua) reset, so nothing
/// carries over from before. The camera rig is told with a `CameraCut`, so it jumps rather than eases (a
/// world without the rig logs that nothing takes it).
pub(crate) fn place_cat(world: &mut World, at: Vec3, rotation: Quat) {
    let cats: Vec<Entity> = world
        .query_filtered::<Entity, With<Cat>>()
        .iter(world)
        .collect();
    // Yaw about +Y, 0 facing -Z, as `run` measures the heading.
    let (yaw, _, _) = rotation.to_euler(EulerRot::YXZ);
    // Worlds without the body (the course tests) place a cat of the default build.
    let body = world.get_resource::<CatBody>().copied().unwrap_or_default();
    let origin = at - rotation * body.centre();
    for cat in cats {
        world.entity_mut(cat).insert((
            Transform::from_translation(origin).with_rotation(rotation),
            Position(origin),
            Rotation(rotation),
            LinearVelocity::ZERO,
            AngularVelocity::ZERO,
            Movement::default(),
            run::Heading(yaw),
            run::RunTurn::default(),
            jump::Jump::default(),
            climb::Climb::default(),
            TnuaToggle::Enabled,
            Landing::default(),
            TnuaController::<body::CatControl>::default(),
        ));
    }
    world.write_message(CameraCut);
}
