//! In-air pose, in `PoseSet::Air`: the coil while a jump charges, the stretch at take-off, the tuck over
//! the top of the arc and the reach for the ground on the way down.
//!
//! Each of those is a `BodyShape`: angles from the rest pose for the hips, spine, neck and legs. The
//! layer mixes the shapes by how far the jump has charged, the vertical speed and the time in the air,
//! then blends the mix over whatever the gait layer wrote, with a weight that eases in and out so the
//! cat flows from its gait into the air pose and back. Knobs are in `AirPoseTuning`
//! (`assets/tuning/air_pose.ron`, see `docs/design/cat-motion.md` § 4 and § 5).
//!
//! Signs: every angle turns a bone about its own +X, so a positive angle swings a hanging leg forward
//! and lifts the nose of the spine. The cat faces -Z.

use std::f32::consts::FRAC_PI_2;

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::capture::{AddCaptureScene, CaptureScene, ScriptedInput};
use crate::cat::{Cat, CatBones, bone_def};
use crate::input::CatInput;
use crate::movement::{MoveState, Movement};
use crate::tuning::register_tuning;

use super::PoseSet;

/// The bones this layer poses. The tail and toes are left to the other layers.
const POSED_BONES: [&str; 20] = [
    "pelvis",
    "spine_1",
    "spine_2",
    "spine_3",
    "spine_4",
    "spine_5",
    "chest",
    "neck_1",
    "neck_2",
    "head",
    "scapula_l",
    "scapula_r",
    "humerus_l",
    "humerus_r",
    "radius_l",
    "radius_r",
    "femur_l",
    "femur_r",
    "tibia_l",
    "tibia_r",
];
/// Posed too, after `POSED_BONES`: the paw joints.
const PAW_BONES: [&str; 6] = [
    "front_paw_l",
    "front_paw_r",
    "tarsus_l",
    "tarsus_r",
    "hind_paw_l",
    "hind_paw_r",
];
/// The bones the body pitches through.
const SPINE_BONES: [&str; 6] = [
    "spine_1", "spine_2", "spine_3", "spine_4", "spine_5", "chest",
];
const NECK_BONES: [&str; 2] = ["neck_1", "neck_2"];
/// Where the body pitches about, from the pelvis joint: about the middle of the trunk.
const BODY_PIVOT: Vec3 = Vec3::new(0.0, 0.0, -0.18);

/// One whole-body shape, as changes from the rest pose. Angles in degrees.
#[derive(Reflect, Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq)]
#[serde(default)]
pub struct BodyShape {
    /// Whole body about the middle of the trunk; positive lifts the nose.
    pub body_pitch_deg: f32,
    /// How far the hips sink, m.
    pub hips_drop_m: f32,
    /// How far the hips (and the body with them) move back, m.
    pub hips_back_m: f32,
    /// Bend of each spine segment; positive sags the back, negative arches it.
    pub spine_deg: f32,
    /// Bend of each neck segment; positive lifts the head.
    pub neck_deg: f32,
    pub scapula_deg: f32,
    pub humerus_deg: f32,
    /// Elbow; negative straightens it.
    pub radius_deg: f32,
    pub front_paw_deg: f32,
    pub femur_deg: f32,
    /// Knee; positive opens it.
    pub tibia_deg: f32,
    /// Hock; negative opens it.
    pub tarsus_deg: f32,
    pub hind_paw_deg: f32,
}

impl BodyShape {
    /// `self + other * w`, field by field.
    fn add_scaled(mut self, other: &BodyShape, w: f32) -> Self {
        self.body_pitch_deg += other.body_pitch_deg * w;
        self.hips_drop_m += other.hips_drop_m * w;
        self.hips_back_m += other.hips_back_m * w;
        self.spine_deg += other.spine_deg * w;
        self.neck_deg += other.neck_deg * w;
        self.scapula_deg += other.scapula_deg * w;
        self.humerus_deg += other.humerus_deg * w;
        self.radius_deg += other.radius_deg * w;
        self.front_paw_deg += other.front_paw_deg * w;
        self.femur_deg += other.femur_deg * w;
        self.tibia_deg += other.tibia_deg * w;
        self.tarsus_deg += other.tarsus_deg * w;
        self.hind_paw_deg += other.hind_paw_deg * w;
        self
    }

    /// The angle this shape gives bone `name`, degrees (`head` is levelled separately).
    fn bone_deg(&self, name: &str) -> f32 {
        let side = name.trim_end_matches("_l").trim_end_matches("_r");
        match side {
            "scapula" => self.scapula_deg,
            "humerus" => self.humerus_deg,
            "radius" => self.radius_deg,
            "front_paw" => self.front_paw_deg,
            "femur" => self.femur_deg,
            "tibia" => self.tibia_deg,
            "tarsus" => self.tarsus_deg,
            "hind_paw" => self.hind_paw_deg,
            _ if SPINE_BONES.contains(&name) => self.spine_deg,
            _ if NECK_BONES.contains(&name) => self.neck_deg,
            _ => 0.0,
        }
    }

    /// How far the head turns to stay level, degrees: against the pitch of everything above it.
    fn head_deg(&self, level: f32) -> f32 {
        -level
            * (self.body_pitch_deg
                + self.spine_deg * SPINE_BONES.len() as f32
                + self.neck_deg * NECK_BONES.len() as f32)
    }
}

/// In-air pose knobs.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct AirPoseTuning {
    /// Charging a jump: hind legs folded under, hips low and back, nose up towards the target.
    pub crouch: BodyShape,
    /// Take-off: hind legs driving straight out behind, fore legs reaching up and forward.
    pub stretch: BodyShape,
    /// Over the top of the arc: all four legs gathered under the body.
    pub tuck: BodyShape,
    /// Coming down: fore legs reaching forward and down for the landing, hind legs under the body.
    pub reach: BodyShape,
    /// Time to coil fully while the jump is held, s.
    pub charge_in_s: f32,
    /// Time to uncoil once the jump is let go or the paws leave the ground, s.
    pub charge_out_s: f32,
    /// Time to blend from the gait into the air pose after leaving the ground, s.
    pub air_in_s: f32,
    /// Time to blend back to the gait after touching down, s.
    pub air_out_s: f32,
    /// Rising speed at which the take-off stretch is full, m/s.
    pub stretch_full_mps: f32,
    /// How long after leaving the ground the stretch holds, s.
    pub stretch_hold_s: f32,
    /// How long the stretch then takes to relax into the tuck, s.
    pub stretch_release_s: f32,
    /// Falling speed at which the reach for the ground is full, m/s.
    pub reach_full_mps: f32,
    /// Extra forward reach of the fore legs per m/s of ground speed (a far landing spot), degrees.
    pub reach_per_speed_deg: f32,
    /// Most extra forward reach from ground speed, degrees.
    pub reach_speed_max_deg: f32,
    /// How much of the body's pitch the head takes out to keep looking ahead: 0 none, 1 all.
    pub head_level: f32,
}

impl Default for AirPoseTuning {
    fn default() -> Self {
        Self {
            crouch: BodyShape {
                body_pitch_deg: 10.0,
                hips_drop_m: 0.04,
                hips_back_m: 0.02,
                spine_deg: -1.0,
                neck_deg: 0.0,
                scapula_deg: 18.0,
                humerus_deg: -38.0,
                radius_deg: 16.0,
                front_paw_deg: 0.0,
                femur_deg: 25.0,
                tibia_deg: -56.0,
                tarsus_deg: 18.0,
                hind_paw_deg: 0.0,
            },
            stretch: BodyShape {
                body_pitch_deg: 20.0,
                hips_drop_m: 0.0,
                hips_back_m: 0.0,
                spine_deg: 2.0,
                neck_deg: -4.0,
                scapula_deg: 20.0,
                humerus_deg: 60.0,
                radius_deg: -30.0,
                front_paw_deg: 10.0,
                femur_deg: -100.0,
                tibia_deg: 83.0,
                tarsus_deg: -77.0,
                hind_paw_deg: -20.0,
            },
            tuck: BodyShape {
                body_pitch_deg: 0.0,
                hips_drop_m: 0.0,
                hips_back_m: 0.0,
                spine_deg: -3.0,
                neck_deg: 0.0,
                scapula_deg: 10.0,
                humerus_deg: -30.0,
                radius_deg: 90.0,
                front_paw_deg: 30.0,
                femur_deg: 35.0,
                tibia_deg: -82.0,
                tarsus_deg: 58.0,
                hind_paw_deg: 0.0,
            },
            reach: BodyShape {
                body_pitch_deg: -12.0,
                hips_drop_m: 0.0,
                hips_back_m: 0.0,
                spine_deg: -2.0,
                neck_deg: 0.0,
                scapula_deg: 35.0,
                humerus_deg: 50.0,
                radius_deg: -35.0,
                front_paw_deg: 10.0,
                femur_deg: 15.0,
                tibia_deg: 25.0,
                tarsus_deg: -25.0,
                hind_paw_deg: 0.0,
            },
            charge_in_s: 0.3,
            charge_out_s: 0.08,
            air_in_s: 0.06,
            air_out_s: 0.15,
            stretch_full_mps: 1.5,
            stretch_hold_s: 0.1,
            stretch_release_s: 0.25,
            reach_full_mps: 2.0,
            reach_per_speed_deg: 4.0,
            reach_speed_max_deg: 15.0,
            head_level: 0.8,
        }
    }
}

/// How much of each shape is in the pose; the sum is how much the layer covers the gait (0 to 1).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ShapeWeights {
    crouch: f32,
    stretch: f32,
    tuck: f32,
    reach: f32,
}

impl ShapeWeights {
    fn total(&self) -> f32 {
        self.crouch + self.stretch + self.tuck + self.reach
    }
}

/// What drives the air shapes: vertical speed, m/s, and time since leaving the ground, s.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Flight {
    vertical_mps: f32,
    time_s: f32,
}

/// The layer's state, on the cat root.
#[derive(Component, Debug, Clone, Default)]
struct AirPoseState {
    /// How far the jump has coiled, 0 to 1 (before easing).
    charge: f32,
    /// How far the air pose covers the gait, 0 to 1 (before easing).
    air: f32,
    /// The last flight seen in the air, held while blending back out after touch-down.
    flight: Flight,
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

pub struct AirPosePlugin;

impl Plugin for AirPosePlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<AirPoseTuning>(app, "air_pose");
        app.add_observer(add_air_state)
            .add_systems(PostUpdate, pose_air.in_set(PoseSet::Air))
            // Side on: the placeholder camera looks along -Z and the cat faces +X (screen right).
            // Stand, hold jump to coil, let go (until the jump task launches it, the cat uncoils).
            .add_capture_scene(
                CaptureScene::new("air-crouch", vec![0.35, 0.45, 0.55, 0.7, 0.95, 1.25, 1.45])
                    .starting_at(Vec3::new(0.0, 0.3, 0.0), -FRAC_PI_2)
                    .with_inputs(vec![
                        ScriptedInput::at(0.4).jumping(),
                        ScriptedInput::at(1.2),
                    ]),
            )
            // Trot off a drop of about a metre and land: tuck at the top, reach on the way down,
            // then back into the gait.
            .add_capture_scene(
                CaptureScene::new("air-arc", vec![0.02, 0.1, 0.2, 0.3, 0.38, 0.45, 0.55, 0.75])
                    .starting_at(Vec3::new(-0.4, 1.3, 0.0), -FRAC_PI_2)
                    .with_inputs(vec![ScriptedInput::at(0.0).moving(Vec2::X)]),
            );
    }
}

fn add_air_state(add: On<Add<Cat>>, mut commands: Commands) {
    commands.entity(add.entity).insert(AirPoseState::default());
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Moves `value` towards `target` at a rate that covers 0 to 1 in `secs`.
fn approach(value: f32, target: f32, secs: f32, dt: f32) -> f32 {
    let step = dt / secs.max(1e-3);
    if target > value {
        (value + step).min(target)
    } else {
        (value - step).max(target)
    }
}

/// Whether the cat may be coiling for a jump: on its feet, below a gallop (a gallop leaps without one).
fn can_charge(state: MoveState) -> bool {
    matches!(
        state,
        MoveState::Idle | MoveState::Prowl | MoveState::Walk | MoveState::Trot | MoveState::Crouch
    )
}

/// Splits the layer between the shapes. `charge` and `air` are the eased coverages, 0 to 1.
fn shape_weights(charge: f32, air: f32, flight: Flight, tuning: &AirPoseTuning) -> ShapeWeights {
    let rising = smoothstep(0.0, tuning.stretch_full_mps, flight.vertical_mps);
    let fresh = 1.0
        - smoothstep(
            tuning.stretch_hold_s,
            tuning.stretch_hold_s + tuning.stretch_release_s,
            flight.time_s,
        );
    let stretch = rising * fresh;
    let reach = smoothstep(0.0, tuning.reach_full_mps, -flight.vertical_mps);
    let tuck = (1.0 - stretch - reach).max(0.0);
    let mut weights = ShapeWeights {
        crouch: charge,
        stretch: stretch * air,
        tuck: tuck * air,
        reach: reach * air,
    };
    // Coil and flight overlap for a moment at take-off; never cover more than the whole gait.
    let total = weights.total();
    if total > 1.0 {
        weights.crouch /= total;
        weights.stretch /= total;
        weights.tuck /= total;
        weights.reach /= total;
    }
    weights
}

/// The mixed shape of the weights (as if the layer covered all of the gait), with the extra forward
/// reach for a far landing spot.
fn mixed_shape(weights: ShapeWeights, ground_speed: f32, tuning: &AirPoseTuning) -> BodyShape {
    let total = weights.total();
    if total <= 0.0 {
        return BodyShape::default();
    }
    let mut shape = BodyShape::default()
        .add_scaled(&tuning.crouch, weights.crouch / total)
        .add_scaled(&tuning.stretch, weights.stretch / total)
        .add_scaled(&tuning.tuck, weights.tuck / total)
        .add_scaled(&tuning.reach, weights.reach / total);
    let far = (ground_speed * tuning.reach_per_speed_deg).min(tuning.reach_speed_max_deg);
    shape.scapula_deg += far * weights.reach / total;
    shape
}

/// Bone `name`'s transform in `shape`, from its rest transform.
fn shaped(name: &str, rest: Transform, shape: &BodyShape, head_level: f32) -> Transform {
    let pitch = |deg: f32| Quat::from_rotation_x(deg.to_radians());
    match name {
        "pelvis" => {
            let turn = pitch(shape.body_pitch_deg);
            let pivot = rest.translation + BODY_PIVOT;
            let translation = pivot
                + turn * (rest.translation - pivot)
                + Vec3::new(0.0, -shape.hips_drop_m, shape.hips_back_m);
            Transform {
                translation,
                rotation: turn * rest.rotation,
                scale: rest.scale,
            }
        }
        "head" => rest.with_rotation(rest.rotation * pitch(shape.head_deg(head_level))),
        _ => rest.with_rotation(rest.rotation * pitch(shape.bone_deg(name))),
    }
}

fn blend(base: Transform, target: Transform, w: f32) -> Transform {
    Transform {
        translation: base.translation.lerp(target.translation, w),
        rotation: base.rotation.slerp(target.rotation, w),
        scale: base.scale,
    }
}

fn pose_air(
    time: Res<Time>,
    input: Res<CatInput>,
    tuning: Res<AirPoseTuning>,
    mut cats: Query<(&Movement, &CatBones, &mut AirPoseState), With<Cat>>,
    mut bones: Query<&mut Transform, Without<Cat>>,
) {
    let dt = time.delta_secs();
    for (movement, cat_bones, mut state) in &mut cats {
        let state = &mut *state;
        if state.bones.is_empty() {
            state.bones = find_bones(cat_bones, &bones);
        }

        let charging = input.jump && movement.grounded && can_charge(movement.state);
        let airborne = movement.state == MoveState::Airborne;
        state.charge = if charging {
            approach(state.charge, 1.0, tuning.charge_in_s, dt)
        } else {
            approach(state.charge, 0.0, tuning.charge_out_s, dt)
        };
        state.air = if airborne {
            approach(state.air, 1.0, tuning.air_in_s, dt)
        } else {
            approach(state.air, 0.0, tuning.air_out_s, dt)
        };
        if airborne {
            state.flight = Flight {
                vertical_mps: movement.velocity.y,
                time_s: movement.time_in_state,
            };
        }

        let weights = shape_weights(
            smoothstep(0.0, 1.0, state.charge),
            smoothstep(0.0, 1.0, state.air),
            state.flight,
            &tuning,
        );
        let cover = weights.total().min(1.0);
        let shape = mixed_shape(weights, movement.ground_speed, &tuning);
        for bone in &mut state.bones {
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
            let target = shaped(bone.name, bone.rest, &shape, tuning.head_level);
            let out = blend(bone.base, target, cover);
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
        .chain(&PAW_BONES)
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

    /// Root-space position of bone `name` with every posed bone in `shape` (others at rest).
    fn position(name: &str, shape: &BodyShape) -> Vec3 {
        let mut at = Transform::IDENTITY;
        let mut chain = vec![];
        let mut next = Some(name);
        while let Some(n) = next {
            chain.push(n);
            next = bone_def(n).unwrap().parent;
        }
        for n in chain.into_iter().rev() {
            let rest = bone_def(n).unwrap().rest_transform();
            let local = if POSED_BONES.contains(&n) || PAW_BONES.contains(&n) {
                shaped(n, rest, shape, 0.8)
            } else {
                rest
            };
            at = at.mul_transform(local);
        }
        at.translation
    }

    fn rest() -> BodyShape {
        BodyShape::default()
    }

    #[test]
    fn crouch_keeps_paws_down_and_sinks_the_hips() {
        let crouch = AirPoseTuning::default().crouch;
        for toes in ["front_toes_l", "hind_toes_r"] {
            let y = position(toes, &crouch).y;
            assert!(y.abs() < 0.03, "{toes} at {y}");
        }
        let hips = position("pelvis", &crouch).y;
        assert!(
            hips < position("pelvis", &rest()).y - 0.05,
            "hips at {hips}"
        );
        // Nose up towards the target: the shoulders sit higher than the hips.
        assert!(position("chest", &crouch).y > hips);
        // The hind paws gather under the hips.
        let gather = position("hind_toes_l", &crouch).z - position("pelvis", &crouch).z;
        assert!(gather.abs() < 0.06, "hind paws {gather} from the hips");
    }

    #[test]
    fn stretch_drives_hind_legs_back_and_reaches_fore_legs_forward() {
        let stretch = AirPoseTuning::default().stretch;
        let hips = position("pelvis", &stretch);
        let hind = position("hind_toes_l", &stretch);
        assert!(
            hind.z > hips.z + 0.12,
            "hind toes {hind} behind hips {hips}"
        );
        let length = hind.distance(position("femur_l", &stretch));
        assert!(length > 0.22, "hind leg only {length} long");
        let fore = position("front_toes_l", &stretch);
        assert!(fore.z < position("front_toes_l", &rest()).z - 0.1, "{fore}");
        assert!(position("head", &stretch).y > position("head", &rest()).y);
    }

    #[test]
    fn reach_puts_fore_paws_forward_and_lowest() {
        let reach = AirPoseTuning::default().reach;
        let fore = position("front_toes_l", &reach);
        let hind = position("hind_toes_l", &reach);
        assert!(
            fore.z < position("front_toes_l", &rest()).z - 0.08,
            "{fore}"
        );
        assert!(fore.y < hind.y, "fore {fore} hind {hind}");
    }

    #[test]
    fn tuck_gathers_the_legs() {
        let tuck = AirPoseTuning::default().tuck;
        for toes in ["front_toes_l", "hind_toes_l"] {
            let y = position(toes, &tuck).y;
            assert!(y > 0.05, "{toes} at {y}");
        }
    }

    #[test]
    fn shapes_follow_charge_and_flight() {
        let tuning = AirPoseTuning::default();
        let flight = |vertical_mps, time_s| Flight {
            vertical_mps,
            time_s,
        };
        assert_eq!(
            shape_weights(0.0, 0.0, flight(3.0, 0.0), &tuning).total(),
            0.0
        );
        let coiled = shape_weights(1.0, 0.0, Flight::default(), &tuning);
        assert_eq!(coiled.crouch, 1.0);
        let launch = shape_weights(0.0, 1.0, flight(3.0, 0.02), &tuning);
        assert!(launch.stretch > 0.99, "{launch:?}");
        let later = shape_weights(0.0, 1.0, flight(2.0, 0.4), &tuning);
        assert!(later.tuck > 0.99, "{later:?}");
        let falling = shape_weights(0.0, 1.0, flight(-3.0, 0.6), &tuning);
        assert!(falling.reach > 0.99, "{falling:?}");
        // Coil and flight overlapping at take-off still cover the gait once.
        let overlap = shape_weights(0.8, 0.5, flight(3.0, 0.0), &tuning);
        assert!((overlap.total() - 1.0).abs() < 1e-5, "{overlap:?}");
    }

    #[test]
    fn shapes_change_smoothly_over_the_arc() {
        let tuning = AirPoseTuning::default();
        let mut last = None;
        for i in 0..=200 {
            // A 4 m/s jump: rising, apex, falling, one step a frame.
            let t = i as f32 / 120.0;
            let flight = Flight {
                vertical_mps: 4.0 - 9.81 * t,
                time_s: t,
            };
            let shape = mixed_shape(shape_weights(0.0, 1.0, flight, &tuning), 0.0, &tuning);
            if let Some(prev) = last {
                let step = shape.add_scaled(&prev, -1.0);
                assert!(
                    step.femur_deg.abs() < 8.0 && step.humerus_deg.abs() < 8.0,
                    "jumps at {t}: {step:?}"
                );
            }
            last = Some(shape);
        }
    }

    #[test]
    fn faster_runs_reach_further() {
        let tuning = AirPoseTuning::default();
        let falling = shape_weights(
            0.0,
            1.0,
            Flight {
                vertical_mps: -3.0,
                time_s: 0.5,
            },
            &tuning,
        );
        let still = mixed_shape(falling, 0.0, &tuning);
        let fast = mixed_shape(falling, 5.0, &tuning);
        assert!(fast.scapula_deg > still.scapula_deg + 10.0);
    }

    #[test]
    fn blend_runs_from_base_to_target() {
        let base = Transform::from_xyz(1.0, 0.0, 0.0);
        let target = Transform::from_xyz(0.0, 1.0, 0.0).with_rotation(Quat::from_rotation_x(1.0));
        assert_eq!(blend(base, target, 0.0), base);
        let full = blend(base, target, 1.0);
        assert!(full.translation.abs_diff_eq(target.translation, 1e-6));
        assert!(full.rotation.abs_diff_eq(target.rotation, 1e-6));
    }

    #[test]
    fn approach_is_rate_limited() {
        assert_eq!(approach(0.0, 1.0, 0.5, 0.1), 0.2);
        assert_eq!(approach(0.9, 1.0, 0.5, 0.1), 1.0);
        assert_eq!(approach(0.1, 0.0, 0.5, 0.1), 0.0);
    }

    #[test]
    fn tuning_file_matches_default() {
        let text = include_str!("../../assets/tuning/air_pose.ron");
        let parsed: AirPoseTuning = ron::from_str(text).unwrap();
        assert_eq!(parsed, AirPoseTuning::default());
    }
}
