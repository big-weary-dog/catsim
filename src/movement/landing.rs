//! Touch-down: absorb, flow into a run, or roll.
//!
//! When the paws meet the ground after `Airborne`, the speed of the fall just before contact (`Landing`'s
//! impact) and the stick pick one of four outcomes, see `LandingTuning::choose`:
//!
//! - **Soft** (impact below `land_min_impact_mps`): nothing, the gait carries on.
//! - **Land**: the cat absorbs the fall for `land_time_s`, losing speed in proportion to the impact
//!   (up to `land_slow` of it at `stumble_impact_mps`).
//! - **Roll**: with the stick within `roll_angle_deg` of the way the cat is moving and an impact of at
//!   least `roll_min_impact_mps`, the cat rolls out for `roll_time_s`, keeping `roll_speed_keep` of its
//!   speed, and goes back to running.
//! - **Stumble**: an impact of `stumble_impact_mps` or more without a roll is a land that lasts
//!   `stumble_time_s` and keeps only `stumble_speed_keep` of the speed.
//!
//! While in `Land` or `Roll` the stick is ignored. `Landing` carries the impact for the pose layer. Knobs
//! are in `LandingTuning` (`assets/tuning/landing.ron`, numbers from `docs/design/cat-motion.md` § 6).
//! The impact speeds are those of the shaped fall in `jump.rs`: a 1 m drop lands at about 7 m/s, 4 m at
//! 14 m/s, and 8 m at the 18 m/s fall cap.

use bevy::prelude::*;
use bevy_tnua::TnuaUserControlsSystems;
use bevy_tnua::prelude::*;
use serde::{Deserialize, Serialize};

use super::MoveSet;
use super::body::CatControl;
use super::state::{MoveState, Movement};
use crate::capture::{AddCaptureScene, CaptureScene, ScriptedInput};
use crate::cat::Cat;
use crate::input::CatInput;
use crate::tuning::register_tuning;

/// Stick deflection below this counts as no input.
const DEADZONE: f32 = 0.05;

/// Landing tuning, `assets/tuning/landing.ron`.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct LandingTuning {
    /// Impact speed below which a touch-down is not noticed.
    pub land_min_impact_mps: f32,
    /// Impact speed from which a roll is possible.
    pub roll_min_impact_mps: f32,
    /// Impact speed from which a landing without a roll is a stumble; also where the impact is full.
    pub stumble_impact_mps: f32,
    /// A roll needs the stick within this angle of the horizontal velocity.
    pub roll_angle_deg: f32,
    /// A roll needs at least this horizontal speed, so there is a way to roll.
    pub roll_min_speed_mps: f32,
    /// Length of a land.
    pub land_time_s: f32,
    /// Share of the speed a full-impact land takes off; less in proportion.
    pub land_slow: f32,
    /// Length of a roll.
    pub roll_time_s: f32,
    /// Share of the horizontal speed a roll keeps.
    pub roll_speed_keep: f32,
    /// Length of a stumble.
    pub stumble_time_s: f32,
    /// Share of the horizontal speed a stumble keeps.
    pub stumble_speed_keep: f32,
}

impl Default for LandingTuning {
    fn default() -> Self {
        Self {
            land_min_impact_mps: 4.0,
            roll_min_impact_mps: 9.0,
            stumble_impact_mps: 15.0,
            roll_angle_deg: 60.0,
            roll_min_speed_mps: 0.5,
            land_time_s: 0.2,
            land_slow: 0.6,
            roll_time_s: 0.45,
            roll_speed_keep: 0.85,
            stumble_time_s: 0.6,
            stumble_speed_keep: 0.15,
        }
    }
}

/// How a touch-down goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Touchdown {
    /// Too gentle to matter: the gait carries on.
    Soft,
    /// Absorb the fall.
    Land,
    /// Roll out and run on.
    Roll,
    /// A hard landing with no roll: a long, slow land.
    Stumble,
}

impl LandingTuning {
    /// How hard a fall of `impact_mps` hits, 0 at `land_min_impact_mps` to 1 at `stumble_impact_mps`.
    pub fn strength(&self, impact_mps: f32) -> f32 {
        let span = (self.stumble_impact_mps - self.land_min_impact_mps).max(1e-3);
        ((impact_mps - self.land_min_impact_mps) / span).clamp(0.0, 1.0)
    }

    /// The outcome of touching down at `impact_mps` while moving at `velocity` (horizontal, x/z) with the
    /// stick at `stick` (a world direction, x/z, zero when let go).
    pub fn choose(&self, impact_mps: f32, velocity: Vec2, stick: Vec2) -> Touchdown {
        if impact_mps < self.land_min_impact_mps {
            return Touchdown::Soft;
        }
        let along = velocity.length() >= self.roll_min_speed_mps
            && stick.length() > DEADZONE
            && velocity.angle_to(stick).abs() <= self.roll_angle_deg.to_radians();
        if along && impact_mps >= self.roll_min_impact_mps {
            Touchdown::Roll
        } else if impact_mps >= self.stumble_impact_mps {
            Touchdown::Stumble
        } else {
            Touchdown::Land
        }
    }

    /// How long a touch-down lasts, s, and the share of horizontal speed it keeps at `impact_mps`.
    pub fn outcome(&self, touchdown: Touchdown, impact_mps: f32) -> (f32, f32) {
        match touchdown {
            Touchdown::Soft => (0.0, 1.0),
            Touchdown::Land => (
                self.land_time_s,
                1.0 - self.land_slow * self.strength(impact_mps),
            ),
            Touchdown::Roll => (self.roll_time_s, self.roll_speed_keep),
            Touchdown::Stumble => (self.stumble_time_s, self.stumble_speed_keep),
        }
    }
}

/// A cat's last touch-down, for the pose layer. Valid while the cat is in `MoveState::Land` or
/// `MoveState::Roll`; `Movement::time_in_state` against `duration_s` is how far through it is.
#[derive(Component, Reflect, Debug, Clone, Default, PartialEq)]
#[reflect(Component)]
pub struct Landing {
    /// Fall speed at the moment of impact, m/s.
    pub impact_mps: f32,
    /// How hard it hit, 0 (barely) to 1 (full impact), see `LandingTuning::strength`.
    pub strength: f32,
    /// Whether the touch-down is a stumble (a `Land` with no control and almost no speed kept).
    pub stumble: bool,
    /// How long the touch-down lasts, s.
    pub duration_s: f32,
    /// Horizontal velocity held for the touch-down (x/z), m/s.
    hold: Vec2,
    /// Downward speed in the last airborne step, m/s.
    fall: f32,
    /// The state before `MoveSet::Decide`.
    before: MoveState,
}

pub struct LandingPlugin;

impl Plugin for LandingPlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<LandingTuning>(app, "landing");
        app.register_type::<Landing>()
            .add_observer(add_landing)
            .add_systems(
                FixedUpdate,
                (
                    track.after(MoveSet::Sense).before(MoveSet::Decide),
                    touch_down.after(MoveSet::Decide).before(MoveSet::Act),
                    hold_speed
                        .in_set(TnuaUserControlsSystems)
                        .after(MoveSet::Act),
                ),
            );
        // The playground's drop towers (row F, 4 m square) stand at x = -9 + 6 i, z = 44; the cat walks
        // off the front (-Z) edge and the camera looks along -X from the side.
        for (name, tower, height, release, snaps) in [
            (
                "drop-1m",
                0,
                1.0,
                None,
                vec![0.3, 0.55, 0.75, 0.9, 1.05, 1.25, 1.6],
            ),
            (
                "drop-4m-roll",
                2,
                4.0,
                None,
                vec![0.3, 0.7, 0.95, 1.05, 1.15, 1.3, 1.45, 1.6, 1.9],
            ),
            (
                "drop-8m",
                3,
                8.0,
                Some(0.85),
                vec![0.3, 0.7, 1.0, 1.25, 1.35, 1.45, 1.6, 1.9, 2.4],
            ),
        ] {
            let x = -9.0 + 6.0 * tower as f32;
            let mut inputs = vec![ScriptedInput::at(0.0).moving(Vec2::X)];
            inputs.extend(release.map(ScriptedInput::at));
            app.add_capture_scene(
                CaptureScene::new(name, snaps)
                    .starting_at(Vec3::new(x, height + 0.3, 43.2), 0.0)
                    .with_camera(
                        Vec3::new(x + 3.5 + 0.8 * height, height * 0.5 + 0.5, 40.5),
                        Vec3::new(x, height * 0.5, 40.5),
                    )
                    .with_inputs(inputs),
            );
        }
    }
}

fn add_landing(add: On<Add<Cat>>, mut commands: Commands) {
    commands.entity(add.entity).insert(Landing::default());
}

/// Before the gaits decide: note the state, follow the fall speed, and end a finished touch-down.
fn track(mut cats: Query<(&mut Landing, &mut Movement), With<Cat>>) {
    for (mut landing, mut movement) in &mut cats {
        landing.before = movement.state;
        match movement.state {
            MoveState::Airborne if !movement.grounded => {
                landing.fall = (-movement.velocity.y).max(0.0);
            }
            MoveState::Land | MoveState::Roll => {
                if !movement.grounded {
                    landing.fall = 0.0;
                    movement.set_state(MoveState::Airborne);
                } else if movement.time_in_state >= landing.duration_s {
                    // The gait picks up from here, this step.
                    movement.set_state(MoveState::Idle);
                }
            }
            _ => {}
        }
    }
}

/// The stick as a horizontal world direction, from the camera's facing.
fn stick_world(input: &CatInput, camera: Option<&GlobalTransform>) -> Vec2 {
    let forward = camera
        .map(|camera| camera.forward().as_vec3().xz())
        .and_then(Vec2::try_normalize)
        .unwrap_or(Vec2::NEG_Y);
    // Right of a ground direction (x, z) is (-z, x).
    let right = Vec2::new(-forward.y, forward.x);
    if input.move_dir.length() <= DEADZONE {
        Vec2::ZERO
    } else {
        right * input.move_dir.x + forward * input.move_dir.y
    }
}

/// After the gaits decide: a cat that was in the air and now stands takes the touch-down.
fn touch_down(
    input: Res<CatInput>,
    tuning: Res<LandingTuning>,
    camera: Query<&GlobalTransform, With<Camera3d>>,
    mut cats: Query<(&mut Landing, &mut Movement), With<Cat>>,
) {
    let stick = stick_world(&input, camera.iter().next());
    for (mut landing, mut movement) in &mut cats {
        if landing.before != MoveState::Airborne
            || !movement.grounded
            || !movement.state.is_grounded_gait()
        {
            continue;
        }
        let impact = std::mem::take(&mut landing.fall);
        // The walk basis has eased the speed off by now, so hold what the cat came down with.
        let velocity = movement.velocity.xz();
        let touchdown = tuning.choose(impact, velocity, stick);
        if touchdown == Touchdown::Soft {
            continue;
        }
        let (duration_s, keep) = tuning.outcome(touchdown, impact);
        landing.impact_mps = impact;
        landing.strength = tuning.strength(impact);
        landing.stumble = touchdown == Touchdown::Stumble;
        landing.duration_s = duration_s;
        landing.hold = velocity * keep;
        movement.set_state(if touchdown == Touchdown::Roll {
            MoveState::Roll
        } else {
            MoveState::Land
        });
    }
}

/// After `run` (which keeps the speed in non-gait states): carry the touch-down's speed.
fn hold_speed(mut cats: Query<(&Landing, &Movement, &mut TnuaController<CatControl>), With<Cat>>) {
    for (landing, movement, mut controller) in &mut cats {
        if matches!(movement.state, MoveState::Land | MoveState::Roll) {
            controller.basis.desired_motion = Vec3::new(landing.hold.x, 0.0, landing.hold.y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORWARD: Vec2 = Vec2::new(0.0, -1.0);

    fn choose(impact: f32, velocity: Vec2, stick: Vec2) -> Touchdown {
        LandingTuning::default().choose(impact, velocity, stick)
    }

    #[test]
    fn gentle_touch_downs_are_soft() {
        assert_eq!(choose(3.0, FORWARD * 2.5, FORWARD), Touchdown::Soft);
        assert_eq!(choose(0.0, Vec2::ZERO, Vec2::ZERO), Touchdown::Soft);
    }

    #[test]
    fn medium_falls_land() {
        assert_eq!(choose(7.0, FORWARD * 2.5, FORWARD), Touchdown::Land);
        assert_eq!(choose(7.0, Vec2::ZERO, Vec2::ZERO), Touchdown::Land);
    }

    #[test]
    fn hard_falls_roll_when_the_stick_follows_the_motion() {
        assert_eq!(choose(13.0, FORWARD * 2.5, FORWARD), Touchdown::Roll);
        // Within the angle (45°), not past it (90°).
        assert_eq!(
            choose(13.0, FORWARD * 2.5, Vec2::new(1.0, -1.0)),
            Touchdown::Roll
        );
        assert_eq!(choose(13.0, FORWARD * 2.5, Vec2::X), Touchdown::Land);
        // Against the motion, or let go, there is no roll.
        assert_eq!(choose(13.0, FORWARD * 2.5, -FORWARD), Touchdown::Land);
        assert_eq!(choose(13.0, FORWARD * 2.5, Vec2::ZERO), Touchdown::Land);
        // Nothing to roll along when standing still.
        assert_eq!(choose(13.0, Vec2::ZERO, FORWARD), Touchdown::Land);
    }

    #[test]
    fn rolling_needs_a_hard_enough_fall() {
        assert_eq!(choose(7.0, FORWARD * 2.5, FORWARD), Touchdown::Land);
        assert_eq!(choose(9.0, FORWARD * 2.5, FORWARD), Touchdown::Roll);
        assert_eq!(choose(18.0, FORWARD * 2.5, FORWARD), Touchdown::Roll);
    }

    #[test]
    fn very_hard_falls_without_a_roll_stumble() {
        assert_eq!(choose(18.0, FORWARD * 2.5, Vec2::ZERO), Touchdown::Stumble);
        assert_eq!(choose(15.0, FORWARD * 2.5, Vec2::X), Touchdown::Stumble);
        assert_eq!(choose(14.9, FORWARD * 2.5, Vec2::X), Touchdown::Land);
    }

    #[test]
    fn land_slows_in_proportion_to_impact_and_roll_keeps_speed() {
        let tuning = LandingTuning::default();
        let keep = |impact| tuning.outcome(Touchdown::Land, impact).1;
        assert_eq!(keep(tuning.land_min_impact_mps), 1.0);
        assert!(keep(7.0) < 1.0 && keep(7.0) > keep(12.0));
        assert!((keep(20.0) - (1.0 - tuning.land_slow)).abs() < 1e-6);
        let (roll_time, roll_keep) = tuning.outcome(Touchdown::Roll, 14.0);
        assert!(roll_keep > 0.8 && roll_keep > keep(20.0));
        let (stumble_time, stumble_keep) = tuning.outcome(Touchdown::Stumble, 18.0);
        assert!(stumble_time > tuning.land_time_s && stumble_time > roll_time);
        assert!(stumble_keep < keep(20.0));
    }

    #[test]
    fn strength_runs_from_zero_to_one() {
        let tuning = LandingTuning::default();
        assert_eq!(tuning.strength(2.0), 0.0);
        assert!((tuning.strength(9.5) - 0.5).abs() < 1e-6);
        assert_eq!(tuning.strength(30.0), 1.0);
    }

    #[test]
    fn stick_follows_the_camera() {
        let mut input = CatInput::default();
        assert_eq!(stick_world(&input, None), Vec2::ZERO);
        input.move_dir = Vec2::Y;
        // No camera: forward is -Z.
        assert_eq!(stick_world(&input, None), FORWARD);
        input.move_dir = Vec2::X;
        assert!((stick_world(&input, None) - Vec2::X).length() < 1e-6);
    }

    #[test]
    fn tuning_file_holds_the_defaults() {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/tuning/landing.ron"),
        )
        .unwrap();
        assert_eq!(
            ron::from_str::<LandingTuning>(&text).unwrap(),
            LandingTuning::default()
        );
    }
}
