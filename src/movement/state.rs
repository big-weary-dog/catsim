//! The controller's state machine: which move the cat is in, for how long, its ground contact and
//! velocity, and how low it crouches. Every cat gets a `Movement` when it spawns.

use bevy::prelude::*;

use super::MoveSet;
use crate::cat::Cat;

/// What the cat is doing. One state at a time; the move tasks own the transitions into their states.
#[allow(dead_code, reason = "states are entered by the move tasks")]
#[derive(Reflect, Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MoveState {
    /// Standing or sitting still on the ground.
    #[default]
    Idle,
    /// Slow, low stalk (prowl held).
    Prowl,
    Walk,
    Trot,
    Gallop,
    /// Low and still, coiled (prowl held without moving, or charging a jump).
    Crouch,
    /// Off the ground: jumping or falling.
    Airborne,
    /// Front paws hooked over a ledge.
    LedgeHang,
    /// Pulling up from `LedgeHang` onto the ledge top.
    ClimbUp,
    /// Hopping over a low obstacle without stopping.
    Vault,
    /// Running a few steps up a wall towards a ledge.
    WallScramble,
    /// Touch-down absorb.
    Land,
    /// Rolling out of a hard landing.
    Roll,
}

impl MoveState {
    /// States where the cat stands on its feet on the ground.
    #[allow(dead_code, reason = "used by the move tasks")]
    pub fn is_grounded_gait(self) -> bool {
        matches!(
            self,
            Self::Idle | Self::Prowl | Self::Walk | Self::Trot | Self::Gallop | Self::Crouch
        )
    }
}

/// The cat's controller state.
#[derive(Component, Reflect, Debug, Clone, Default, PartialEq)]
#[reflect(Component)]
pub struct Movement {
    pub state: MoveState,
    /// Seconds since `state` last changed.
    pub time_in_state: f32,
    /// Whether the feet touch walkable ground this step.
    pub grounded: bool,
    /// World-space velocity, m/s.
    pub velocity: Vec3,
    /// Horizontal speed, m/s.
    pub ground_speed: f32,
    /// How low the body is held: 0 standing, 1 fully low (prowl). Eases in and out over time.
    pub crouch: f32,
}

impl Movement {
    /// Switches to `state`, restarting `time_in_state` if it is a different state.
    #[allow(dead_code, reason = "used by the move tasks")]
    pub fn set_state(&mut self, state: MoveState) {
        if state != self.state {
            self.state = state;
            self.time_in_state = 0.0;
        }
    }
}

pub(super) struct StatePlugin;

impl Plugin for StatePlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<Movement>()
            .add_observer(add_movement)
            .add_systems(FixedUpdate, tick_time_in_state.in_set(MoveSet::Sense));
    }
}

fn add_movement(add: On<Add<Cat>>, mut commands: Commands) {
    commands.entity(add.entity).insert(Movement::default());
}

fn tick_time_in_state(time: Res<Time>, mut movers: Query<&mut Movement>) {
    for mut movement in &mut movers {
        movement.time_in_state += time.delta_secs();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_state_restarts_time_only_on_change() {
        let mut movement = Movement {
            time_in_state: 1.0,
            ..default()
        };
        movement.set_state(MoveState::Idle);
        assert_eq!(movement.time_in_state, 1.0);
        movement.set_state(MoveState::Trot);
        assert_eq!(
            (movement.state, movement.time_in_state),
            (MoveState::Trot, 0.0)
        );
    }
}
