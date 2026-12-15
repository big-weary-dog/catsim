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

use bevy::prelude::*;

pub use landing::Landing;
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
