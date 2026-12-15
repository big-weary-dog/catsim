//! Ledge grab, hang, climb-up, vault and wall scramble: the moves the one jump button makes by context.
//!
//! Sensing is two avian3d shape casts: a sphere cast forward finds a wall, then a sphere cast down from
//! above it finds the wall's top, which must be level and have room on it for the cat (`find_ledge`).
//!
//! - **Ledge grab.** In the air, a ledge whose top is between `grab_low_m` below and `grab_high_m` above
//!   the body, with its wall at most `magnet_forward_m` ahead of the nose, catches the cat once it rises
//!   slower than `grab_max_rise_mps`: it snaps over `magnet_time_s` into `LedgeHang`, front paws over the
//!   edge. The facing must be within `magnet_max_turn_deg` of the wall, and the stick (if held) within
//!   `intent_cone_deg`.
//! - **Hang.** Forward or a press of jump pulls up (`ClimbUp`, a scrabble and pull over
//!   `pull_up_time_s`, leaving at `pull_up_exit_speed_mps` with forward held). Prowl or the stick pulled
//!   back drops the cat; after `hang_grace_s` its claws slip and it drops anyway.
//! - **Mantle.** A press on the ground at a ledge up to `ledge_reach_up_m` above the body, within
//!   `ledge_reach_forward_m` of the nose, pulls straight up onto it (`ClimbUp` from where the cat stands).
//! - **Vault.** Running at `vault_min_speed_mps` or faster at an obstacle no higher than
//!   `vault_max_height_m` bounds over it (or onto it, if it is deeper than `vault_max_depth_m`) in an arc
//!   that clears it by `vault_clearance_m`, keeping `vault_speed_keep` of the speed. It needs no press.
//! - **Wall scramble.** A press while running at `scramble_min_speed_mps` or faster at a wall too tall to
//!   mantle runs up it at `scramble_speed_mps` for up to `scramble_time_s` (or `scramble_max_height_m`),
//!   grabs a ledge that comes in reach, and otherwise (or on another press) kicks off the wall at
//!   `wall_kick_speed_mps` and `wall_kick_up_mps`. Once per touch of the ground.
//!
//! These states move the body along keyed paths: the Tnua motor is switched to `SenseOnly` and the
//! body's velocity steers it onto the path each step. The decision runs in `MoveSet::Act`, after the
//! jump has decided, and takes the press over from it (clearing its charge and flight).
//!
//! The pose for these states is keyed here too, after `PoseSet::Air`: the pelvis, spine, neck and legs,
//! eased in and out over whatever the layers below wrote. Knobs are in `ClimbTuning`
//! (`assets/tuning/climb.ron`, see `docs/design/parkour-controls.md` § 5–7).

use std::f32::consts::{FRAC_PI_2, PI};

use avian3d::prelude::*;
use bevy::prelude::*;
use bevy::transform::TransformSystems;
use bevy_tnua::TnuaToggle;
use serde::{Deserialize, Serialize};

use super::MoveSet;
use super::body::{BODY_LENGTH_M, BODY_RADIUS_M};
use super::jump::{Jump, JumpTuning};
use super::run::{Heading, RunTuning};
use super::state::{MoveState, Movement};
use crate::capture::{AddCaptureScene, CaptureScene, ScriptedInput};
use crate::cat::{Cat, CatBones, bone_def};
use crate::input::CatInput;
use crate::pose::PoseSet;
use crate::tuning::register_tuning;

/// Stick deflection below this counts as no input.
const DEADZONE: f32 = 0.05;
/// Up-component of a hit normal below which (either way) the surface counts as a wall.
const WALL_NORMAL_Y: f32 = 0.3;
/// The down cast lands this far in from the wall's face, past the probe's radius, m.
const TOP_INSET_M: f32 = 0.03;
/// Room on a top for the crouched cat: width, height and depth, m.
pub(crate) const ROOM: Vec3 = Vec3::new(0.2, 0.18, 0.4);
/// Gap kept between the body's nose and a wall it hangs or scrambles on, m.
const WALL_GAP_M: f32 = 0.02;
/// Obstacles are only vaulted if they stand this much above a step the controller walks up, m.
const VAULT_ABOVE_STEP_M: f32 = 0.03;
/// Step along a vaulted top when looking for its far side, m.
const DEPTH_STEP_M: f32 = 0.05;
/// A top this much lower than the vaulted one is its far side, m.
const FAR_SIDE_DROP_M: f32 = 0.08;
/// Fastest the body is steered onto a keyed path, m/s.
const MAX_TRACK_MPS: f32 = 10.0;
/// A wall-kick may be pressed this long into a scramble at the earliest, s.
const KICK_PRESS_AFTER_S: f32 = 0.1;
/// The stick counts as pulled back from a wall past this (cosine to the wall's normal).
const STICK_BACK_COS: f32 = 0.5;
/// The stick counts as pushed towards a wall past this (cosine against the wall's normal).
const STICK_FORWARD_COS: f32 = 0.5;

/// One whole-body shape, as changes from standing. Angles in degrees, each about the bone's own +X, so
/// positive lifts the nose of the body or swings a hanging leg forward.
#[derive(Reflect, Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq)]
#[serde(default)]
pub struct ClimbShape {
    /// Whole body; positive lifts the nose.
    pub body_pitch_deg: f32,
    /// Bend of each spine segment; positive sags the back, negative arches it.
    pub spine_deg: f32,
    /// Bend of the neck; positive lifts the head.
    pub neck_deg: f32,
    pub humerus_deg: f32,
    /// Elbow; negative straightens it.
    pub radius_deg: f32,
    pub front_paw_deg: f32,
    pub femur_deg: f32,
    /// Knee; positive opens it.
    pub tibia_deg: f32,
    /// Hock; negative opens it.
    pub tarsus_deg: f32,
}

impl ClimbShape {
    fn lerp(&self, other: &ClimbShape, t: f32) -> Self {
        let l = |a: f32, b: f32| a.lerp(b, t);
        Self {
            body_pitch_deg: l(self.body_pitch_deg, other.body_pitch_deg),
            spine_deg: l(self.spine_deg, other.spine_deg),
            neck_deg: l(self.neck_deg, other.neck_deg),
            humerus_deg: l(self.humerus_deg, other.humerus_deg),
            radius_deg: l(self.radius_deg, other.radius_deg),
            front_paw_deg: l(self.front_paw_deg, other.front_paw_deg),
            femur_deg: l(self.femur_deg, other.femur_deg),
            tibia_deg: l(self.tibia_deg, other.tibia_deg),
            tarsus_deg: l(self.tarsus_deg, other.tarsus_deg),
        }
    }
}

/// Climb, vault and scramble tuning, `assets/tuning/climb.ron`.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct ClimbTuning {
    /// Radius of the ledge probe sphere, m.
    pub probe_radius_m: f32,
    /// How far ahead of the nose a press on the ground looks for a ledge, m.
    pub ledge_reach_forward_m: f32,
    /// Highest ledge top above the body a press on the ground pulls up onto, m.
    pub ledge_reach_up_m: f32,
    /// Steepest ledge top accepted.
    pub ledge_max_slope_deg: f32,
    /// The stick, when held, must point within this of a ledge or wall.
    pub intent_cone_deg: f32,
    /// Air grab: the ledge top at most this far below the body's centre, m.
    pub grab_low_m: f32,
    /// Air grab: the ledge top at most this far above the body's centre (fore legs stretched up), m.
    pub grab_high_m: f32,
    /// Air grab: the wall at most this far ahead of the nose, m.
    pub magnet_forward_m: f32,
    /// Air grab: only once rising slower than this, m/s (faster, the cat may clear the top itself).
    pub grab_max_rise_mps: f32,
    /// Snap into the hang, s.
    pub magnet_time_s: f32,
    /// Most the facing may turn to face the wall when grabbing.
    pub magnet_max_turn_deg: f32,
    /// How far the body's centre hangs below the ledge top, m.
    pub hang_below_m: f32,
    /// How long the cat hangs before its claws slip and it drops, s.
    pub hang_grace_s: f32,
    /// After a drop or a wall-kick, no grab for this long, s.
    pub regrab_delay_s: f32,
    /// Speed away from the wall on a drop, m/s.
    pub drop_push_mps: f32,
    /// Hang (or stand) to standing on the top, s.
    pub pull_up_time_s: f32,
    /// Speed on the top after a pull-up with forward held, m/s.
    pub pull_up_exit_speed_mps: f32,
    /// Highest obstacle above the ground taken in stride, m.
    pub vault_max_height_m: f32,
    /// Slowest run that vaults, m/s.
    pub vault_min_speed_mps: f32,
    /// A vault starts when the obstacle is this close ahead of the nose, m.
    pub vault_trigger_m: f32,
    /// Fraction of speed kept through a vault.
    pub vault_speed_keep: f32,
    /// Gap between the body and the obstacle at the top of the vault, m.
    pub vault_clearance_m: f32,
    /// Obstacles deeper than this are vaulted onto, not over, m.
    pub vault_max_depth_m: f32,
    /// A vault lands this far past the far side (or in from the edge, onto a top), m.
    pub vault_land_m: f32,
    /// Slowest run that starts a wall scramble, m/s.
    pub scramble_min_speed_mps: f32,
    /// A scramble starts with the wall at most this far ahead of the nose, m.
    pub scramble_reach_m: f32,
    /// Speed up the wall, m/s.
    pub scramble_speed_mps: f32,
    /// Longest scramble, s.
    pub scramble_time_s: f32,
    /// Most height a scramble gains, m.
    pub scramble_max_height_m: f32,
    /// Horizontal speed of the kick off the wall, m/s.
    pub wall_kick_speed_mps: f32,
    /// Vertical speed of the kick off the wall, m/s.
    pub wall_kick_up_mps: f32,
    /// Time for the climb pose to cover the layers below, s.
    pub pose_in_s: f32,
    /// Time for it to hand back, s.
    pub pose_out_s: f32,
    /// Hanging: body up the wall, fore legs over the edge, hind legs hanging.
    pub hang: ClimbShape,
    /// Pulling up: fore legs pressing down on the top, hind legs driving.
    pub pull: ClimbShape,
    /// Rising over a vault: fore legs tucked, nose up.
    pub vault_rise: ClimbShape,
    /// Coming down from a vault: fore legs reaching for the ground.
    pub vault_fall: ClimbShape,
    /// Scrambling: body up the wall, legs running.
    pub scramble: ClimbShape,
    /// Strokes per second of the paws scrabbling at a wall.
    pub scrabble_hz: f32,
    /// Swing of a scrabbling leg either way, degrees.
    pub scrabble_deg: f32,
}

impl Default for ClimbTuning {
    fn default() -> Self {
        Self {
            probe_radius_m: 0.06,
            ledge_reach_forward_m: 0.35,
            ledge_reach_up_m: 0.55,
            ledge_max_slope_deg: 20.0,
            intent_cone_deg: 50.0,
            grab_low_m: 0.1,
            grab_high_m: 0.3,
            magnet_forward_m: 0.2,
            grab_max_rise_mps: 0.5,
            magnet_time_s: 0.08,
            magnet_max_turn_deg: 25.0,
            hang_below_m: 0.12,
            hang_grace_s: 1.0,
            regrab_delay_s: 0.4,
            drop_push_mps: 0.6,
            pull_up_time_s: 0.35,
            pull_up_exit_speed_mps: 2.0,
            vault_max_height_m: 0.45,
            vault_min_speed_mps: 1.5,
            vault_trigger_m: 0.3,
            vault_speed_keep: 0.9,
            vault_clearance_m: 0.05,
            vault_max_depth_m: 0.8,
            vault_land_m: 0.35,
            scramble_min_speed_mps: 2.0,
            scramble_reach_m: 0.4,
            scramble_speed_mps: 3.5,
            scramble_time_s: 0.45,
            scramble_max_height_m: 1.6,
            wall_kick_speed_mps: 3.5,
            wall_kick_up_mps: 3.0,
            pose_in_s: 0.06,
            pose_out_s: 0.12,
            hang: ClimbShape {
                body_pitch_deg: 55.0,
                spine_deg: 2.0,
                neck_deg: -8.0,
                humerus_deg: 70.0,
                radius_deg: -60.0,
                front_paw_deg: 50.0,
                femur_deg: -15.0,
                tibia_deg: 20.0,
                tarsus_deg: -15.0,
            },
            pull: ClimbShape {
                body_pitch_deg: 25.0,
                spine_deg: -4.0,
                neck_deg: -2.0,
                humerus_deg: -20.0,
                radius_deg: 40.0,
                front_paw_deg: 30.0,
                femur_deg: 40.0,
                tibia_deg: -70.0,
                tarsus_deg: 45.0,
            },
            vault_rise: ClimbShape {
                body_pitch_deg: 12.0,
                spine_deg: -2.0,
                neck_deg: 0.0,
                humerus_deg: -30.0,
                radius_deg: 80.0,
                front_paw_deg: 30.0,
                femur_deg: -40.0,
                tibia_deg: 40.0,
                tarsus_deg: -40.0,
            },
            vault_fall: ClimbShape {
                body_pitch_deg: -12.0,
                spine_deg: -2.0,
                neck_deg: 4.0,
                humerus_deg: 50.0,
                radius_deg: -30.0,
                front_paw_deg: 10.0,
                femur_deg: 35.0,
                tibia_deg: -70.0,
                tarsus_deg: 50.0,
            },
            scramble: ClimbShape {
                body_pitch_deg: 60.0,
                spine_deg: 1.0,
                neck_deg: -8.0,
                humerus_deg: 40.0,
                radius_deg: -10.0,
                front_paw_deg: 20.0,
                femur_deg: 10.0,
                tibia_deg: -20.0,
                tarsus_deg: 10.0,
            },
            scrabble_hz: 8.0,
            scrabble_deg: 30.0,
        }
    }
}

/// A ledge: the edge of a wall's level top.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ledge {
    /// A point on the edge: on the wall's face, at the top's height.
    pub edge: Vec3,
    /// The wall's outward normal, flattened (towards the side the cat came from).
    pub normal: Vec3,
}

impl Ledge {
    /// Where the body's centre sits with its nose `gap` off the wall and `below` under the top.
    fn against(&self, below: f32) -> Vec3 {
        self.edge + self.normal * (BODY_LENGTH_M / 2.0 + WALL_GAP_M) - Vec3::Y * below
    }
}

/// A vault's path: a straight line from `from` to `to` with an arc of `bump` m on top, over `duration`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaultArc {
    pub from: Vec3,
    pub to: Vec3,
    pub bump: f32,
    pub duration: f32,
}

impl VaultArc {
    /// The arc from `from` to `to` that keeps the body's centre at least `over` m high for the stretch
    /// between `near` and `far` m along the way (horizontal), taken at `speed`.
    pub fn new(from: Vec3, to: Vec3, near: f32, far: f32, over: f32, speed: f32) -> Self {
        let length = (to - from).xz().length().max(1e-3);
        let mut bump: f32 = 0.0;
        for along in [near, far] {
            // The arc never lifts off right at the ends; take the obstacle as at least a tenth in.
            let s = (along / length).clamp(0.1, 0.9);
            let line = from.y.lerp(to.y, s);
            bump = bump.max((over - line) / (4.0 * s * (1.0 - s)));
        }
        Self {
            from,
            to,
            bump,
            duration: length / speed.max(0.1),
        }
    }

    pub fn at(&self, time: f32) -> Vec3 {
        let s = (time / self.duration).clamp(0.0, 1.0);
        self.from.lerp(self.to, s) + Vec3::Y * 4.0 * self.bump * s * (1.0 - s)
    }
}

/// The pull-up's path: up first, then forward over the edge, from `from` to `to`, at progress `s` (0 to 1).
pub fn pull_up_path(from: Vec3, to: Vec3, s: f32) -> Vec3 {
    let up = smoothstep(0.0, 0.55, s);
    let over = smoothstep(0.5, 1.0, s);
    let xz = from.xz().lerp(to.xz(), over);
    Vec3::new(xz.x, from.y.lerp(to.y, up), xz.y)
}

/// The keyed move a cat is in, with what it needs to follow its path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Keyed {
    /// Hanging from `ledge`, snapped in from `from`.
    Hang { ledge: Ledge, from: Vec3 },
    /// Pulling up onto `ledge` from `from` to `to`.
    Pull { ledge: Ledge, from: Vec3, to: Vec3 },
    /// Vaulting along `arc` in direction `dir` (horizontal), leaving at `exit_speed`.
    Vault {
        arc: VaultArc,
        dir: Vec3,
        exit_speed: f32,
    },
    /// Running up a wall facing along -`normal`, from height `from_y`, with the body held at `wall_xz`.
    Scramble {
        normal: Vec3,
        wall_xz: Vec2,
        from_y: f32,
    },
}

impl Keyed {
    fn state(&self) -> MoveState {
        match self {
            Keyed::Hang { .. } => MoveState::LedgeHang,
            Keyed::Pull { .. } => MoveState::ClimbUp,
            Keyed::Vault { .. } => MoveState::Vault,
            Keyed::Scramble { .. } => MoveState::WallScramble,
        }
    }
}

/// A cat's climbing: the keyed move it is in and the press and grab timers.
#[derive(Component, Debug, Clone, Default)]
pub struct Climb {
    pub keyed: Option<Keyed>,
    /// Seconds into `keyed`.
    pub time: f32,
    /// Yaw when `keyed` began, turned from towards the move's facing.
    start_yaw: f32,
    /// Seconds since an unused press of jump.
    since_press: Option<f32>,
    held: bool,
    /// Seconds left before the cat may grab again.
    regrab_in: f32,
    /// Scrambled since last on the ground.
    scrambled: bool,
    /// Height of the ground the paws were last on, m.
    ground_y: f32,
}

impl Climb {
    fn start(&mut self, keyed: Keyed, yaw: f32) {
        self.keyed = Some(keyed);
        self.time = 0.0;
        self.start_yaw = yaw;
        self.since_press = None;
    }
}

pub struct ClimbPlugin;

impl Plugin for ClimbPlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<ClimbTuning>(app, "climb");
        app.add_observer(add_climb)
            .add_systems(
                FixedUpdate,
                // After the jump decides (before `MoveSet::Act`), so a move here takes its press over.
                climb.in_set(MoveSet::Act),
            )
            .add_systems(
                PostUpdate,
                pose_climb
                    .after(PoseSet::Air)
                    .before(TransformSystems::Propagate),
            );
        add_scenes(app);
    }
}

/// The scenes: from in front and to the left, so the cat runs (along +Z) away and to screen right. With
/// the camera looking 45° right of +Z, the stick half forward and half right runs along +Z.
fn add_scenes(app: &mut App) {
    let run = Vec2::splat(std::f32::consts::FRAC_1_SQRT_2);
    let side_on =
        |x: f32, z: f32, y: f32| (Vec3::new(x - 2.2, y + 0.5, z - 2.2), Vec3::new(x, y, z));
    // Row B, box 5 (1.2 m, front face at z = 16.25): a charged jump grabs the edge, hangs, then drops.
    let (eye, target) = side_on(-1.8, 16.0, 0.8);
    app.add_capture_scene(
        CaptureScene::new(
            "ledge-grab",
            vec![0.3, 0.7, 0.85, 0.95, 1.1, 1.4, 1.75, 1.9, 2.2],
        )
        .starting_at(Vec3::new(-1.8, 0.3, 15.6), PI)
        .with_camera(eye, target)
        .with_inputs(vec![
            ScriptedInput::at(0.1).moving(run).jumping(),
            ScriptedInput::at(0.7),
            ScriptedInput::at(1.7).prowling(),
            ScriptedInput::at(1.8),
        ]),
    )
    // The same grab, then forward: the scrabble and pull onto the top.
    .add_capture_scene(
        CaptureScene::new(
            "climb-up",
            vec![0.75, 0.9, 1.25, 1.32, 1.4, 1.48, 1.56, 1.65, 1.9],
        )
        .starting_at(Vec3::new(-1.8, 0.3, 15.6), PI)
        .with_camera(eye, target)
        .with_inputs(vec![
            ScriptedInput::at(0.1).moving(run).jumping(),
            ScriptedInput::at(0.7),
            ScriptedInput::at(1.2).moving(run),
            ScriptedInput::at(1.5),
        ]),
    );
    // Row D, box 2 (0.45 m, 0.4 m deep at z = 29): trot at it and bound over without a press.
    let (eye, target) = side_on(-3.5, 29.0, 0.4);
    app.add_capture_scene(
        CaptureScene::new(
            "vault",
            vec![0.75, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4],
        )
        .starting_at(Vec3::new(-3.5, 0.3, 26.2), PI)
        .with_camera(eye, target)
        .with_inputs(vec![ScriptedInput::at(0.0).moving(run)]),
    );
    // Row B, box 6 (1.5 m, front face at z = 16.25): sprint at it, press jump, scramble up, grab, pull up.
    let (eye, target) = side_on(0.0, 15.8, 1.0);
    app.add_capture_scene(
        CaptureScene::new(
            "wall-scramble",
            vec![0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.45, 1.7, 2.0],
        )
        .starting_at(Vec3::new(0.0, 0.3, 13.2), PI)
        .with_camera(eye, target)
        .with_inputs(vec![
            ScriptedInput::at(0.0).moving(run).sprinting(),
            ScriptedInput::at(0.82).moving(run).sprinting().jumping(),
            ScriptedInput::at(0.9).moving(run),
        ]),
    );
}

fn add_climb(add: On<Add<Cat>>, mut commands: Commands) {
    commands.entity(add.entity).insert((
        Climb::default(),
        ClimbPose::default(),
        TnuaToggle::Enabled,
    ));
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Yaw of a horizontal direction, with yaw 0 facing -Z (the cat's forward).
fn yaw_of(dir: Vec3) -> f32 {
    (-dir.x).atan2(-dir.z)
}

/// `to - from`, wrapped into [-π, π].
fn angle_diff(from: f32, to: f32) -> f32 {
    (to - from + PI).rem_euclid(std::f32::consts::TAU) - PI
}

/// The stick as a horizontal world direction scaled by its deflection, from the camera's facing.
fn stick_world(input: &CatInput, camera: Option<&GlobalTransform>) -> Vec3 {
    let forward = camera
        .map(|camera| camera.forward().as_vec3())
        .and_then(|f| Vec3::new(f.x, 0.0, f.z).try_normalize())
        .unwrap_or(Vec3::NEG_Z);
    let right = forward.cross(Vec3::Y);
    let wanted = right * input.move_dir.x + forward * input.move_dir.y;
    if wanted.length() <= DEADZONE {
        Vec3::ZERO
    } else {
        wanted
    }
}

/// Whether the stick is let go or points within `cone_deg` of `dir`.
fn stick_allows(stick: Vec3, dir: Vec3, cone_deg: f32) -> bool {
    stick == Vec3::ZERO || stick.normalize().dot(dir) >= cone_deg.to_radians().cos()
}

/// Finds a ledge ahead of `from` along `forward` (a horizontal unit vector): a wall within `range` of
/// `from` whose top lies between the heights `min_top` and `max_top`, with a level top and room on it.
#[allow(clippy::too_many_arguments)]
fn find_ledge(
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    tuning: &ClimbTuning,
    from: Vec3,
    forward: Vec3,
    range: f32,
    min_top: f32,
    max_top: f32,
) -> Option<Ledge> {
    let r = tuning.probe_radius_m;
    let probe = Collider::sphere(r);
    // Low enough that any wall reaching `min_top` is hit on its face, high enough to clear the floor
    // under a vault.
    let origin = Vec3::new(from.x, min_top - r / 2.0, from.z);
    let hit = spatial.cast_shape(
        &probe,
        origin,
        Quat::IDENTITY,
        Dir3::new(forward).ok()?,
        &ShapeCastConfig::from_max_distance(range),
        filter,
    )?;
    let normal = Vec3::new(hit.normal1.x, 0.0, hit.normal1.z);
    if hit.normal1.y.abs() > WALL_NORMAL_Y || normal.dot(forward) > -0.1 {
        return None;
    }
    let normal = normal.normalize();
    let face = hit.point1;
    let inside = face - normal * (r + TOP_INSET_M);
    let above = max_top + r + 0.01;
    let down = spatial.cast_shape(
        &probe,
        Vec3::new(inside.x, above, inside.z),
        Quat::IDENTITY,
        Dir3::NEG_Y,
        &ShapeCastConfig::from_max_distance(above - origin.y),
        filter,
    )?;
    // Starting inside something: the wall rises past `max_top`.
    if down.distance <= 1e-4 {
        return None;
    }
    let top = down.point1.y;
    let level = down.normal1.y >= tuning.ledge_max_slope_deg.to_radians().cos();
    if !(min_top..=max_top).contains(&top) || !level {
        return None;
    }
    let edge = Vec3::new(face.x, top, face.z);
    let room_at = edge - normal * (ROOM.z / 2.0 + 0.02) + Vec3::Y * (ROOM.y / 2.0 + 0.02);
    let facing = Transform::IDENTITY.looking_to(-normal, Vec3::Y).rotation;
    let room = Collider::cuboid(ROOM.x, ROOM.y, ROOM.z);
    if !spatial
        .shape_intersections(&room, room_at, facing, filter)
        .is_empty()
    {
        return None;
    }
    Some(Ledge { edge, normal })
}

/// How far a vaulted top runs on from its edge before dropping away, m; `None` if it runs on past `max`.
fn top_depth(
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    ledge: &Ledge,
    max: f32,
) -> Option<f32> {
    let steps = (max / DEPTH_STEP_M).ceil() as usize;
    (1..=steps).map(|i| i as f32 * DEPTH_STEP_M).find(|&d| {
        let at = ledge.edge - ledge.normal * d + Vec3::Y * 0.05;
        spatial
            .cast_ray(at, Dir3::NEG_Y, FAR_SIDE_DROP_M, true, filter)
            .is_none()
    })
}

/// Height of the ground under `at`, looking down from it up to `range`.
fn ground_under(
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    at: Vec3,
    range: f32,
) -> Option<f32> {
    spatial
        .cast_ray(at, Dir3::NEG_Y, range, true, filter)
        .map(|hit| at.y - hit.distance)
}

/// What `climb` reads and drives on each cat.
type ClimbingCat = (
    Entity,
    &'static mut Climb,
    &'static mut Movement,
    &'static mut Jump,
    &'static mut Heading,
    &'static mut TnuaToggle,
    &'static Position,
    // Turned through the transform, which avian copies in before the step: `SpatialQuery` reads `Rotation`.
    &'static mut Transform,
    &'static mut LinearVelocity,
    &'static mut AngularVelocity,
);

/// Everything a step of `climb` needs besides the cat.
struct Context<'a> {
    dt: f32,
    gravity: Vec3,
    stand: f32,
    step: f32,
    stick: Vec3,
    input: &'a CatInput,
    pressed: bool,
    tuning: &'a ClimbTuning,
}

#[allow(clippy::too_many_arguments)]
fn climb(
    time: Res<Time>,
    input: Res<CatInput>,
    tuning: Res<ClimbTuning>,
    jump_tuning: Res<JumpTuning>,
    run: Res<RunTuning>,
    gravity: Res<Gravity>,
    spatial: SpatialQuery,
    camera: Query<&GlobalTransform, With<Camera3d>>,
    mut cats: Query<ClimbingCat, With<Cat>>,
) {
    let dt = time.delta_secs();
    for cat in &mut cats {
        let (entity, mut climb, mut movement, mut jump, mut heading, mut toggle, ..) = cat;
        let (position, mut transform, mut velocity, mut spin) = (cat.6, cat.7, cat.8, cat.9);
        let climb = &mut *climb;
        let pressed = input.jump && !climb.held;
        climb.held = input.jump;
        climb.since_press = if pressed {
            Some(0.0)
        } else {
            climb.since_press.map(|t| t + dt)
        };
        let buffered = climb
            .since_press
            .is_some_and(|t| t <= jump_tuning.buffer_time_s);
        climb.regrab_in = (climb.regrab_in - dt).max(0.0);
        if movement.grounded && movement.state.is_grounded_gait() {
            climb.scrambled = false;
            climb.ground_y = position.y - BODY_RADIUS_M - run.step_height_m;
        }

        let cx = Context {
            dt,
            gravity: gravity.0,
            stand: BODY_RADIUS_M + run.step_height_m,
            step: run.step_height_m,
            stick: stick_world(&input, camera.iter().next()),
            input: &input,
            pressed,
            tuning: &tuning,
        };
        let filter = SpatialQueryFilter::from_excluded_entities([entity]);
        let at = position.0;
        let yaw = transform.rotation.to_euler(EulerRot::YXZ).0;
        let facing = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());

        if climb.keyed.is_none() {
            // A press the jump has been charging since an earlier step is the jump's.
            let buffered = buffered && jump.charging.is_none_or(|held| held <= 0.0);
            // A press at a run takes off at once; it may still be a scramble or a mantle.
            let launched = buffered
                && jump
                    .flight
                    .is_some_and(|flight| flight <= jump_tuning.buffer_time_s);
            let start = begin(
                &cx, &spatial, &filter, climb, &movement, buffered, launched, at, facing,
            );
            if let Some(keyed) = start {
                climb.start(keyed, yaw);
                // The move takes the press, and the jump's charge or take-off, over.
                jump.charging = None;
                jump.flight = None;
            }
        } else {
            climb.time += dt;
        }

        let Some(keyed) = climb.keyed else {
            toggle.set_if_neq(TnuaToggle::Enabled);
            continue;
        };
        jump.charging = None;
        jump.flight = None;
        match follow(&cx, &spatial, &filter, climb, keyed, at, &mut velocity.0) {
            Step::Go(next) => {
                if std::mem::discriminant(&next) != std::mem::discriminant(&keyed) {
                    climb.start(next, yaw);
                } else {
                    climb.keyed = Some(next);
                }
            }
            Step::Leave { facing } => {
                climb.keyed = None;
                let state = if movement.grounded {
                    MoveState::Idle
                } else {
                    MoveState::Airborne
                };
                movement.set_state(state);
                heading.0 = facing.map_or(yaw, yaw_of);
                toggle.set_if_neq(TnuaToggle::Enabled);
                continue;
            }
        }
        let keyed = climb.keyed.expect("set above");
        movement.set_state(keyed.state());
        toggle.set_if_neq(TnuaToggle::SenseOnly);

        // Face the move: the wall, or the way the vault goes, turning in over the snap.
        let wanted = match keyed {
            Keyed::Hang { ledge, .. } | Keyed::Pull { ledge, .. } => yaw_of(-ledge.normal),
            Keyed::Scramble { normal, .. } => yaw_of(-normal),
            Keyed::Vault { dir, .. } => yaw_of(dir),
        };
        let turn = smoothstep(0.0, tuning.magnet_time_s, climb.time);
        let yaw = climb.start_yaw + angle_diff(climb.start_yaw, wanted) * turn;
        transform.rotation = Quat::from_rotation_y(yaw);
        spin.0 = Vec3::ZERO;
        heading.0 = yaw;
    }
}

/// Picks a keyed move to start, if one fits: on the ground (or `launched` off it by the jump just now) a
/// mantle or a scramble on a press, or a vault; a grab in the air.
#[allow(clippy::too_many_arguments)]
fn begin(
    cx: &Context,
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    climb: &mut Climb,
    movement: &Movement,
    buffered: bool,
    launched: bool,
    at: Vec3,
    facing: Vec3,
) -> Option<Keyed> {
    let t = cx.tuning;
    let nose = BODY_LENGTH_M / 2.0;
    let state = movement.state;
    let speed = movement.ground_speed;
    let moving = movement.velocity.with_y(0.0).normalize_or_zero();
    if cx.input.prowl {
        return None;
    }
    let on_ground = movement.grounded && state.is_grounded_gait();
    if !on_ground && !launched {
        return grab(cx, spatial, filter, climb, movement, at, facing);
    }
    let ground = climb.ground_y;
    let towards = |ledge: &Ledge| {
        let ahead = if speed > 0.3 { moving } else { facing };
        ahead.dot(-ledge.normal) >= t.intent_cone_deg.to_radians().cos()
            && stick_allows(cx.stick, -ledge.normal, t.intent_cone_deg)
    };

    // Vault: low, ahead, running.
    if on_ground && speed >= t.vault_min_speed_mps && cx.stick != Vec3::ZERO {
        let reach = if buffered {
            t.vault_trigger_m.max(t.ledge_reach_forward_m)
        } else {
            t.vault_trigger_m
        };
        let low = find_ledge(
            spatial,
            filter,
            t,
            at,
            moving,
            nose + reach,
            ground + cx.step + VAULT_ABOVE_STEP_M,
            ground + t.vault_max_height_m,
        );
        if let Some(ledge) = low.filter(towards) {
            return Some(vault(cx, spatial, filter, &ledge, at, moving, speed));
        }
    }
    if !buffered {
        return None;
    }

    // Mantle: a ledge in reach above.
    let mantle = find_ledge(
        spatial,
        filter,
        t,
        at,
        facing,
        nose + t.ledge_reach_forward_m,
        ground + cx.step + VAULT_ABOVE_STEP_M,
        ground + cx.stand + t.ledge_reach_up_m,
    );
    if let Some(ledge) = mantle.filter(towards) {
        climb.since_press = None;
        let to = ledge.edge - ledge.normal * (nose + 0.05) + Vec3::Y * (cx.stand - 0.01);
        return Some(Keyed::Pull {
            ledge,
            from: at,
            to,
        });
    }

    // Scramble: a wall too tall to mantle, ahead, at speed.
    if climb.scrambled || speed < t.scramble_min_speed_mps {
        return None;
    }
    let wall = spatial.cast_shape(
        &Collider::sphere(t.probe_radius_m),
        at,
        Quat::IDENTITY,
        Dir3::new(facing).ok()?,
        &ShapeCastConfig::from_max_distance(nose + t.scramble_reach_m),
        filter,
    )?;
    let normal = wall.normal1.with_y(0.0).normalize_or_zero();
    let square = moving.dot(-normal) >= t.intent_cone_deg.to_radians().cos();
    if wall.normal1.y.abs() > WALL_NORMAL_Y || !square {
        return None;
    }
    if !stick_allows(cx.stick, -normal, t.intent_cone_deg) {
        return None;
    }
    climb.since_press = None;
    climb.scrambled = true;
    let wall_xz = (wall.point1 + normal * (nose + WALL_GAP_M)).xz();
    Some(Keyed::Scramble {
        normal,
        wall_xz,
        from_y: at.y,
    })
}

/// A grab of a ledge in reach in the air.
fn grab(
    cx: &Context,
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    climb: &Climb,
    movement: &Movement,
    at: Vec3,
    facing: Vec3,
) -> Option<Keyed> {
    let t = cx.tuning;
    let rising = movement.velocity.y > t.grab_max_rise_mps;
    if movement.state != MoveState::Airborne || climb.regrab_in > 0.0 || rising {
        return None;
    }
    let ledge = find_ledge(
        spatial,
        filter,
        t,
        at,
        facing,
        BODY_LENGTH_M / 2.0 + t.magnet_forward_m,
        at.y - t.grab_low_m,
        at.y + t.grab_high_m,
    )?;
    let square = facing.dot(-ledge.normal) >= t.magnet_max_turn_deg.to_radians().cos();
    (square && stick_allows(cx.stick, -ledge.normal, t.intent_cone_deg))
        .then_some(Keyed::Hang { ledge, from: at })
}

/// The vault over (or onto) `ledge` from `at`, running along `dir` at `speed`.
fn vault(
    cx: &Context,
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    ledge: &Ledge,
    at: Vec3,
    dir: Vec3,
    speed: f32,
) -> Keyed {
    let t = cx.tuning;
    let nose = BODY_LENGTH_M / 2.0;
    // Straight across the obstacle, then along the run to the landing.
    let across = -ledge.normal;
    let to_edge = (ledge.edge - at).with_y(0.0).dot(across);
    let depth = top_depth(spatial, filter, ledge, t.vault_max_depth_m);
    let (land, far) = match depth {
        Some(depth) => (to_edge + depth + t.vault_land_m, to_edge + depth),
        None => (to_edge + t.vault_land_m, to_edge + t.vault_land_m),
    };
    let land_xz = at + dir * land / dir.dot(across).max(0.5);
    let land_y = ground_under(
        spatial,
        filter,
        land_xz.with_y(ledge.edge.y + 0.1),
        ledge.edge.y + 2.0,
    )
    .unwrap_or(at.y - cx.stand);
    let to = land_xz.with_y(land_y + cx.stand);
    let over = ledge.edge.y + BODY_RADIUS_M + t.vault_clearance_m;
    // The nose reaches the obstacle half a body before the centre does, and the tail leaves it after.
    let arc = VaultArc::new(
        at,
        to,
        to_edge - nose,
        far + nose,
        over,
        speed * t.vault_speed_keep,
    );
    Keyed::Vault {
        arc,
        dir,
        exit_speed: speed * t.vault_speed_keep,
    }
}

/// What a step of a keyed move leads to.
enum Step {
    /// Go on with this move (the same one or the next).
    Go(Keyed),
    /// Hand the cat back, its velocity set, facing along `facing` if given (else as it is).
    Leave { facing: Option<Vec3> },
}

/// One step of the keyed move: steers the body's velocity onto its path, or sets the velocity it
/// leaves with.
fn follow(
    cx: &Context,
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    climb: &mut Climb,
    keyed: Keyed,
    at: Vec3,
    velocity: &mut Vec3,
) -> Step {
    let t = cx.tuning;
    let time = climb.time;
    let track = |target: Vec3| {
        // Gravity acts over the step too; take out about the share it adds on the way.
        ((target - at) / cx.dt - cx.gravity * cx.dt * 0.5).clamp_length_max(MAX_TRACK_MPS)
    };
    let towards =
        |dir: Vec3, cos: f32| cx.stick != Vec3::ZERO && cx.stick.normalize().dot(dir) > cos;
    let pull_to = |ledge: &Ledge| {
        ledge.edge - ledge.normal * (BODY_LENGTH_M / 2.0 + 0.05) + Vec3::Y * (cx.stand - 0.01)
    };
    match keyed {
        Keyed::Hang { ledge, from } => {
            let back = towards(ledge.normal, STICK_BACK_COS);
            if cx.input.prowl || back || time > t.hang_grace_s {
                climb.regrab_in = t.regrab_delay_s;
                *velocity = ledge.normal * t.drop_push_mps;
                return Step::Leave { facing: None };
            }
            let snapped = time >= t.magnet_time_s;
            if snapped && (towards(-ledge.normal, STICK_FORWARD_COS) || cx.pressed) {
                climb.since_press = None;
                let to = pull_to(&ledge);
                return Step::Go(Keyed::Pull {
                    ledge,
                    from: at,
                    to,
                });
            }
            let hang = ledge.against(t.hang_below_m);
            let s = smoothstep(0.0, t.magnet_time_s, time + cx.dt);
            *velocity = track(from.lerp(hang, s));
            Step::Go(keyed)
        }
        Keyed::Pull { ledge, from, to } => {
            if time >= t.pull_up_time_s {
                *velocity = if towards(-ledge.normal, STICK_FORWARD_COS) {
                    -ledge.normal * t.pull_up_exit_speed_mps
                } else {
                    Vec3::ZERO
                };
                return Step::Leave { facing: None };
            }
            let s = (time + cx.dt) / t.pull_up_time_s.max(1e-3);
            *velocity = track(pull_up_path(from, to, s));
            Step::Go(keyed)
        }
        Keyed::Vault {
            arc,
            dir,
            exit_speed,
        } => {
            if time >= arc.duration {
                *velocity = dir * exit_speed;
                return Step::Leave { facing: Some(dir) };
            }
            *velocity = track(arc.at(time + cx.dt));
            Step::Go(keyed)
        }
        Keyed::Scramble {
            normal,
            wall_xz,
            from_y,
        } => {
            // A ledge coming in reach is grabbed.
            let ledge = find_ledge(
                spatial,
                filter,
                t,
                at,
                -normal,
                BODY_LENGTH_M / 2.0 + t.magnet_forward_m,
                at.y - t.grab_low_m,
                at.y + t.grab_high_m,
            );
            if let Some(ledge) = ledge {
                return Step::Go(Keyed::Hang { ledge, from: at });
            }
            let risen = at.y - from_y;
            let kick = cx.pressed && time >= KICK_PRESS_AFTER_S;
            if kick || time >= t.scramble_time_s || risen >= t.scramble_max_height_m {
                climb.regrab_in = t.regrab_delay_s;
                *velocity = normal * t.wall_kick_speed_mps + Vec3::Y * t.wall_kick_up_mps;
                return Step::Leave {
                    facing: Some(normal),
                };
            }
            // In to the wall no faster than the run came at it.
            let xz =
                at.xz() + (wall_xz - at.xz()).clamp_length_max(t.scramble_min_speed_mps * cx.dt);
            let target = Vec3::new(xz.x, at.y + t.scramble_speed_mps * cx.dt, xz.y);
            *velocity = track(target);
            Step::Go(keyed)
        }
    }
}

/// The bones the climb pose writes.
const POSED_BONES: [&str; 21] = [
    "pelvis",
    "spine_1",
    "spine_2",
    "spine_3",
    "spine_4",
    "spine_5",
    "chest",
    "neck_1",
    "neck_2",
    "humerus_l",
    "humerus_r",
    "radius_l",
    "radius_r",
    "front_paw_l",
    "front_paw_r",
    "femur_l",
    "femur_r",
    "tibia_l",
    "tibia_r",
    "tarsus_l",
    "tarsus_r",
];
/// The bones the body bends through, pelvis to shoulders.
const SPINE_BONES: [&str; 6] = [
    "spine_1", "spine_2", "spine_3", "spine_4", "spine_5", "chest",
];
/// Where the body pitches about, from the pelvis joint: about the middle of the trunk.
const BODY_PIVOT: Vec3 = Vec3::new(0.0, 0.0, -0.18);
/// Where the shoulders sit from the point the fore paws hold (the edge, or the wall in front of the
/// nose), in the root's space: a little below and back, m.
const SHOULDER_FROM_HOLD: Vec3 = Vec3::new(0.0, -0.06, 0.05);
/// What the fore paws hold while scrambling, in the root's space: the wall just above the nose, m.
const SCRAMBLE_HOLD: Vec3 = Vec3::new(0.0, 0.14, -(BODY_LENGTH_M / 2.0 + WALL_GAP_M));

/// The pose a keyed move asks for, as the layer would cover it fully.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ClimbFrame {
    shape: ClimbShape,
    /// Where the shoulders go, in the root's space, and how far that overrides the pitched body.
    shoulders: Option<(Vec3, f32)>,
    /// Swing of the scrabbling fore and hind legs, 0 to 1 of `scrabble_deg`.
    scrabble_fore: f32,
    scrabble_hind: f32,
    /// Seconds into the move, for the scrabble's phase.
    time: f32,
}

/// The layer's state, on the cat root.
#[derive(Component, Debug, Clone, Default)]
struct ClimbPose {
    /// How far the layer covers the ones below, 0 to 1 (before easing).
    cover: f32,
    /// The last frame of a keyed move, held while handing back.
    frame: ClimbFrame,
    bones: Vec<PosedBone>,
}

#[derive(Debug, Clone)]
struct PosedBone {
    entity: Entity,
    name: &'static str,
    rest: Transform,
    /// The pose below this layer, as last seen.
    base: Transform,
    /// What this layer last wrote, while it covers the bone.
    written: Option<Transform>,
}

/// The frame keyed move `keyed` asks for `time` s in, for a cat whose root is at `root`.
fn climb_frame(keyed: &Keyed, time: f32, root: &Transform, t: &ClimbTuning) -> ClimbFrame {
    let local = |p: Vec3| root.rotation.inverse() * (p - root.translation);
    let frame = ClimbFrame { time, ..default() };
    match keyed {
        Keyed::Hang { ledge, .. } => ClimbFrame {
            shape: t.hang,
            shoulders: Some((local(ledge.edge) + SHOULDER_FROM_HOLD, 1.0)),
            scrabble_hind: 0.2,
            ..frame
        },
        Keyed::Pull { ledge, .. } => {
            let s = time / t.pull_up_time_s.max(1e-3);
            let shape = t
                .hang
                .lerp(&t.pull, smoothstep(0.0, 0.35, s))
                .lerp(&ClimbShape::default(), smoothstep(0.65, 1.0, s));
            ClimbFrame {
                shape,
                shoulders: Some((
                    local(ledge.edge) + SHOULDER_FROM_HOLD,
                    // The paws hold the edge while the body rises to it, then it carries them over.
                    1.0 - smoothstep(0.1, 0.5, s),
                )),
                scrabble_hind: (PI * s.min(1.0)).sin(),
                ..frame
            }
        }
        Keyed::Vault { arc, .. } => {
            let s = time / arc.duration.max(1e-3);
            ClimbFrame {
                shape: t.vault_rise.lerp(&t.vault_fall, smoothstep(0.3, 0.7, s)),
                ..frame
            }
        }
        Keyed::Scramble { .. } => ClimbFrame {
            shape: t.scramble,
            shoulders: Some((SCRAMBLE_HOLD + SHOULDER_FROM_HOLD, 1.0)),
            scrabble_fore: 1.0,
            scrabble_hind: 1.0,
            ..frame
        },
    }
}

fn pitch(deg: f32) -> Quat {
    Quat::from_rotation_x(deg.to_radians())
}

/// Where the chest joint sits from the pelvis joint, in the pelvis's space, with each spine bone bent
/// by `spine_deg`.
fn chest_from_pelvis(spine_deg: f32) -> Vec3 {
    let mut at = Vec3::ZERO;
    let mut turn = Quat::IDENTITY;
    for name in SPINE_BONES {
        let rest = bone_def(name).map_or(Transform::IDENTITY, |def| def.rest_transform());
        at += turn * rest.translation;
        turn = turn * rest.rotation * pitch(spine_deg);
    }
    at
}

/// Bone `name`'s transform in `frame`, over `base` (the pose below) for the pelvis and from its rest
/// transform for the others.
fn keyed_bone(
    name: &str,
    rest: Transform,
    base: Transform,
    frame: &ClimbFrame,
    t: &ClimbTuning,
) -> Transform {
    let shape = &frame.shape;
    let side = if name.ends_with("_r") { PI } else { 0.0 };
    let stroke = (std::f32::consts::TAU * t.scrabble_hz * frame.time + side).sin() * t.scrabble_deg;
    let deg = match name.trim_end_matches("_l").trim_end_matches("_r") {
        "pelvis" => {
            let turn = pitch(shape.body_pitch_deg);
            let pivot = base.translation + base.rotation * BODY_PIVOT;
            let pitched = Transform {
                translation: pivot + turn * (base.translation - pivot),
                rotation: turn * base.rotation,
                scale: base.scale,
            };
            let Some((shoulders, w)) = frame.shoulders else {
                return pitched;
            };
            let rotation = turn * rest.rotation;
            let held = Transform {
                translation: shoulders - rotation * chest_from_pelvis(shape.spine_deg),
                rotation,
                scale: rest.scale,
            };
            return blend(pitched, held, w);
        }
        "humerus" => shape.humerus_deg + stroke * frame.scrabble_fore,
        "radius" => shape.radius_deg - stroke * frame.scrabble_fore * 0.6,
        "front_paw" => shape.front_paw_deg,
        // The hind legs stroke a quarter turn behind the fore legs.
        "femur" => {
            let hind =
                (std::f32::consts::TAU * t.scrabble_hz * frame.time + side + FRAC_PI_2).sin();
            shape.femur_deg + hind * t.scrabble_deg * frame.scrabble_hind
        }
        "tibia" => {
            let hind =
                (std::f32::consts::TAU * t.scrabble_hz * frame.time + side + FRAC_PI_2).sin();
            shape.tibia_deg - hind * t.scrabble_deg * frame.scrabble_hind
        }
        "tarsus" => shape.tarsus_deg,
        "neck_1" | "neck_2" => shape.neck_deg,
        _ if SPINE_BONES.contains(&name) => shape.spine_deg,
        _ => 0.0,
    };
    rest.with_rotation(rest.rotation * pitch(deg))
}

fn blend(base: Transform, target: Transform, w: f32) -> Transform {
    Transform {
        translation: base.translation.lerp(target.translation, w),
        rotation: base.rotation.slerp(target.rotation, w),
        scale: base.scale,
    }
}

fn pose_climb(
    time: Res<Time>,
    tuning: Res<ClimbTuning>,
    mut cats: Query<(&Climb, &Transform, &CatBones, &mut ClimbPose), With<Cat>>,
    mut bones: Query<&mut Transform, Without<Cat>>,
) {
    let dt = time.delta_secs();
    for (climb, root, cat_bones, mut pose) in &mut cats {
        let pose = &mut *pose;
        if pose.bones.is_empty() {
            pose.bones = find_bones(cat_bones, &bones);
        }
        let (target, secs) = match &climb.keyed {
            Some(keyed) => {
                pose.frame = climb_frame(keyed, climb.time, root, &tuning);
                (1.0, tuning.pose_in_s)
            }
            None => (0.0, tuning.pose_out_s),
        };
        let step = dt / secs.max(1e-3);
        pose.cover = if target > pose.cover {
            (pose.cover + step).min(target)
        } else {
            (pose.cover - step).max(target)
        };
        let cover = smoothstep(0.0, 1.0, pose.cover);
        let frame = pose.frame;
        for bone in &mut pose.bones {
            let Ok(mut transform) = bones.get_mut(bone.entity) else {
                continue;
            };
            // A layer below that rewrites the bone each frame gives the base; if none did, the base
            // is what this layer saw before it first wrote.
            if bone.written != Some(*transform) {
                bone.base = *transform;
            }
            if cover <= 0.0 {
                if bone.written.take().is_some() {
                    *transform = bone.base;
                }
                continue;
            }
            let keyed = keyed_bone(bone.name, bone.rest, bone.base, &frame, &tuning);
            let out = blend(bone.base, keyed, cover);
            transform.set_if_neq(out);
            bone.written = Some(out);
        }
    }
}

fn find_bones(
    cat_bones: &CatBones,
    transforms: &Query<&mut Transform, Without<Cat>>,
) -> Vec<PosedBone> {
    POSED_BONES
        .iter()
        .filter_map(|name| {
            let entity = cat_bones.get(name)?;
            let rest = bone_def(name)?.rest_transform();
            let base = transforms.get(entity).map_or(rest, |t| *t);
            Some(PosedBone {
                entity,
                name,
                rest,
                base,
                written: None,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vault_arc_clears_the_obstacle() {
        // From the floor over a 0.45 m box from 0.5 m to 0.9 m along the way, landing 1.6 m on.
        let from = Vec3::new(0.0, 0.2, 0.0);
        let to = Vec3::new(1.6, 0.2, 0.0);
        let arc = VaultArc::new(from, to, 0.5 - 0.225, 0.9 + 0.225, 0.45 + 0.17, 2.0);
        assert!((arc.duration - 0.8).abs() < 1e-5);
        for i in 0..=100 {
            let p = arc.at(arc.duration * i as f32 / 100.0);
            if (0.275..=1.125).contains(&p.x) {
                assert!(p.y >= 0.62 - 1e-4, "{p}");
            }
        }
        assert_eq!(arc.at(0.0), from);
        assert_eq!(arc.at(arc.duration), to);
        // Nothing to clear: a straight line.
        assert_eq!(VaultArc::new(from, to, 0.5, 0.9, 0.0, 2.0).bump, 0.0);
    }

    #[test]
    fn pull_up_rises_before_it_goes_over() {
        let from = Vec3::new(0.0, 1.08, 0.0);
        let to = Vec3::new(0.0, 1.42, -0.5);
        assert_eq!(pull_up_path(from, to, 0.0), from);
        assert_eq!(pull_up_path(from, to, 1.0), to);
        // Up nearly all the way before moving over the edge.
        let half = pull_up_path(from, to, 0.5);
        assert_eq!(half.z, 0.0);
        assert!(half.y > 1.4, "{half}");
    }

    #[test]
    fn hold_puts_the_shoulders_on_the_wall() {
        // The anchored pelvis puts the chest joint where it is asked to go.
        let shape = ClimbTuning::default().hang;
        let frame = ClimbFrame {
            shape,
            shoulders: Some((Vec3::new(0.0, 0.05, -0.2), 1.0)),
            ..default()
        };
        let rest = bone_def("pelvis").unwrap().rest_transform();
        let pelvis = keyed_bone("pelvis", rest, rest, &frame, &ClimbTuning::default());
        let chest = pelvis.translation + pelvis.rotation * chest_from_pelvis(shape.spine_deg);
        assert!(chest.distance(Vec3::new(0.0, 0.05, -0.2)) < 1e-5, "{chest}");
        // The nose is up.
        assert!((pelvis.rotation * Vec3::NEG_Z).y > 0.5);
    }

    #[test]
    fn tuning_file_holds_the_defaults() {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/tuning/climb.ron"),
        )
        .unwrap();
        assert_eq!(
            ron::from_str::<ClimbTuning>(&text).unwrap(),
            ClimbTuning::default()
        );
    }

    mod physics {
        use std::time::Duration;

        use bevy::time::TimeUpdateStrategy;

        use super::*;
        use crate::movement::body::BodyPlugin;
        use crate::movement::jump::JumpPlugin;
        use crate::movement::run::RunPlugin;
        use crate::movement::state::StatePlugin;

        const DT: f32 = 1.0 / 60.0;

        /// The floor and `boxes` as (centre, size).
        fn app(boxes: &[(Vec3, Vec3)]) -> App {
            let mut app = App::new();
            app.add_plugins((
                MinimalPlugins,
                TransformPlugin,
                AssetPlugin::default(),
                bevy::mesh::MeshPlugin,
                PhysicsPlugins::default(),
            ))
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
                DT as f64,
            )))
            .insert_resource(Time::<Fixed>::from_hz(60.0))
            .init_resource::<CatInput>()
            .configure_sets(
                FixedUpdate,
                (MoveSet::Sense, MoveSet::Decide, MoveSet::Act).chain(),
            )
            .add_plugins((
                StatePlugin,
                BodyPlugin,
                RunPlugin,
                JumpPlugin,
                ClimbPlugin,
            ));
            app.world_mut()
                .spawn((RigidBody::Static, Collider::half_space(Vec3::Y)));
            for &(centre, size) in boxes {
                app.world_mut().spawn((
                    RigidBody::Static,
                    Collider::cuboid(size.x, size.y, size.z),
                    Transform::from_translation(centre),
                ));
            }
            app.finish();
            app.cleanup();
            app
        }

        /// A box `h` high whose near face (towards -X) is at `x`, `depth` deep, wide along Z.
        fn block(x: f32, h: f32, depth: f32) -> (Vec3, Vec3) {
            (
                Vec3::new(x + depth / 2.0, h / 2.0, 0.0),
                Vec3::new(depth, h, 6.0),
            )
        }

        /// Spawns the cat at `at` facing +X and lets it settle.
        fn spawn_cat(app: &mut App, at: Vec3) -> Entity {
            let cat = app
                .world_mut()
                .spawn((
                    Cat,
                    Transform::from_translation(at)
                        .with_rotation(Quat::from_rotation_y(-FRAC_PI_2)),
                ))
                .id();
            step(app, 0.5, |_| {}, |_| {});
            cat
        }

        /// Steps `secs` from setting the input, calling `each` with the cat's movement every step.
        fn step(
            app: &mut App,
            secs: f32,
            set: impl Fn(&mut CatInput),
            mut each: impl FnMut(&Movement),
        ) {
            set(&mut app.world_mut().resource_mut::<CatInput>());
            for _ in 0..(secs / DT).round() as usize {
                app.update();
                let mut movers = app.world_mut().query::<&Movement>();
                for movement in movers.iter(app.world()) {
                    each(movement);
                }
            }
        }

        fn at(app: &App, cat: Entity) -> (Movement, Vec3) {
            let world = app.world();
            (
                world.get::<Movement>(cat).unwrap().clone(),
                world.get::<Transform>(cat).unwrap().translation,
            )
        }

        fn forward(input: &mut CatInput) {
            *input = CatInput {
                move_dir: Vec2::X,
                ..default()
            };
        }

        #[test]
        fn trot_vaults_a_low_box_and_keeps_its_speed() {
            // 0.4 m high, 0.4 m deep, its near face 2 m ahead.
            let mut app = app(&[block(2.0, 0.4, 0.4)]);
            let cat = spawn_cat(&mut app, Vec3::new(0.0, 0.3, 0.0));
            let mut vaulted = false;
            step(&mut app, 2.0, forward, |m| {
                vaulted |= m.state == MoveState::Vault
            });
            let (movement, position) = at(&app, cat);
            assert!(vaulted);
            assert!(position.x > 4.0, "stuck at {position}");
            assert!(
                movement.grounded && movement.state.is_grounded_gait(),
                "{movement:?}"
            );
            assert!(movement.ground_speed > 2.0, "{movement:?}");
        }

        /// Charges a jump at a 1.2 m box 0.6 m ahead with the stick forward, lets go of everything on
        /// take-off; returns once hanging.
        fn grab(app: &mut App) -> Entity {
            let cat = spawn_cat(app, Vec3::new(0.0, 0.3, 0.0));
            step(
                app,
                0.6,
                |input| {
                    forward(input);
                    input.jump = true;
                },
                |_| {},
            );
            let mut hung = false;
            step(
                app,
                0.8,
                |input| *input = CatInput::default(),
                |m| hung |= m.state == MoveState::LedgeHang,
            );
            assert!(hung);
            let (movement, position) = at(app, cat);
            assert_eq!(movement.state, MoveState::LedgeHang, "at {position}");
            assert!(
                (position.y - (1.2 - 0.12)).abs() < 0.03,
                "hangs at {position}"
            );
            assert!(
                (position.x - (0.6 - 0.245)).abs() < 0.03,
                "hangs at {position}"
            );
            cat
        }

        #[test]
        fn grabs_a_high_ledge_hangs_and_climbs_up_on_forward() {
            let mut app = app(&[block(0.6, 1.2, 2.0)]);
            let cat = grab(&mut app);
            let mut climbed = false;
            step(&mut app, 0.8, forward, |m| {
                climbed |= m.state == MoveState::ClimbUp
            });
            let (movement, position) = at(&app, cat);
            assert!(climbed);
            assert!(position.y > 1.35 && position.x > 0.8, "at {position}");
            assert!(
                movement.grounded && movement.state.is_grounded_gait(),
                "{movement:?}"
            );
        }

        #[test]
        fn prowl_drops_from_the_hang_and_it_lets_go_by_itself() {
            let mut app = app(&[block(0.6, 1.2, 2.0)]);
            let cat = grab(&mut app);
            step(&mut app, 1.0, |input| input.prowl = true, |_| {});
            let (movement, position) = at(&app, cat);
            assert!(position.y < 0.3 && position.x < 0.5, "at {position}");
            assert!(movement.grounded, "{movement:?}");

            // Hanging with nothing held, the claws slip after the grace window.
            let mut app = self::app(&[block(0.6, 1.2, 2.0)]);
            let cat = grab(&mut app);
            step(&mut app, 2.0, |input| *input = CatInput::default(), |_| {});
            let (_, position) = at(&app, cat);
            assert!(position.y < 0.3, "at {position}");
        }

        #[test]
        fn press_at_a_waist_high_box_mantles_onto_it() {
            let mut app = app(&[block(0.5, 0.6, 2.0)]);
            let cat = spawn_cat(&mut app, Vec3::new(0.0, 0.3, 0.0));
            let mut mantled = false;
            step(
                &mut app,
                2.0 * DT,
                |input| input.jump = true,
                |m| mantled |= m.state == MoveState::ClimbUp,
            );
            step(
                &mut app,
                1.0,
                |input| input.jump = false,
                |m| mantled |= m.state == MoveState::ClimbUp,
            );
            let (movement, position) = at(&app, cat);
            assert!(mantled);
            assert!(position.y > 0.75 && position.x > 0.5, "at {position}");
            assert!(movement.grounded, "{movement:?}");
        }

        fn sprint_and_press(app: &mut App, press_at_x: f32) -> (Entity, bool) {
            let cat = spawn_cat(app, Vec3::new(-3.0, 0.3, 0.0));
            let sprint = |input: &mut CatInput| {
                forward(input);
                input.sprint = true;
            };
            step(app, 0.0, sprint, |_| {});
            let mut frames = 0;
            while app.world().get::<Transform>(cat).unwrap().translation.x < press_at_x {
                app.update();
                frames += 1;
                assert!(frames < 240, "never got there");
            }
            let mut scrambled = false;
            step(
                app,
                0.1,
                |input| {
                    sprint(input);
                    input.jump = true;
                },
                |m| scrambled |= m.state == MoveState::WallScramble,
            );
            (cat, scrambled)
        }

        #[test]
        fn scramble_up_a_wall_grabs_its_top() {
            let mut app = app(&[block(0.6, 1.5, 2.0)]);
            let (cat, mut scrambled) = sprint_and_press(&mut app, 0.1);
            let mut hung = false;
            step(&mut app, 1.5, forward, |m| {
                scrambled |= m.state == MoveState::WallScramble;
                hung |= m.state == MoveState::LedgeHang;
            });
            let (_, position) = at(&app, cat);
            assert!(scrambled && hung);
            assert!(position.y > 1.65 && position.x > 0.8, "at {position}");
        }

        #[test]
        fn scramble_up_a_tall_wall_kicks_off() {
            let mut app = app(&[block(0.6, 4.0, 1.0)]);
            let (cat, mut scrambled) = sprint_and_press(&mut app, 0.1);
            let mut kicked = false;
            step(&mut app, 0.6, forward, |m| {
                scrambled |= m.state == MoveState::WallScramble;
                kicked |= scrambled && m.state == MoveState::Airborne && m.velocity.x < -2.0;
            });
            step(&mut app, 1.0, |input| *input = CatInput::default(), |_| {});
            let (movement, position) = at(&app, cat);
            assert!(scrambled && kicked, "{movement:?}");
            assert!(position.x < 0.0 && movement.grounded, "at {position}");
        }
    }
}
