//! Leg and spine pose for the ground gaits, in `PoseSet::Gait`.
//!
//! A stride clock runs at the stride frequency of `docs/design/cat-motion.md` § 1 (`λ = 2.3·h·Fr^0.3`,
//! frequency `v / λ`), with the swing time held nearly fixed so the stance shrinks as speed rises. Each leg
//! touches down at its own fraction of the stride: a lateral-sequence walk (also the prowl), diagonal
//! pairs in the trot, and in the gallop a half-bound that turns into a rotary gallop as speed rises. Gait
//! weights ease from one gait to the next, so the footfall pattern, paw lift, spine flex and bob blend.
//!
//! A paw in stance stays on its world point on the ground. A paw in swing arcs to where its hip or shoulder
//! will be at touch-down, half a stance ahead. Two-bone IK (thigh and shin, or upper arm and forearm) puts
//! the hock or wrist above the paw, and the last segment turns to reach it. The IK is written here: no IK
//! crate supports Bevy 0.20 yet (`bevy_mod_inverse_kinematics` and `bevy_skeleton_modifiers` are on 0.19,
//! `bevy_fabrik` on 0.15), and a cat leg needs only the closed-form two-bone solve.
//!
//! The body drops into the prowl crouch with `Movement::crouch`, flexes and extends its spine once per
//! gallop stride, leans into turns by `atan(v·ω/g)` and bends sideways with the turn rate. The head stays
//! level and looks into the turn. Knobs are in `GaitTuning` (`assets/tuning/gait.ron`).
//!
//! The capture scenes `gait-walk`, `gait-trot`, `gait-gallop` and `gait-prowl` run in an empty lane at
//! z = -40. While the cat is in that lane during a `--scene` run, the camera follows it side-on.

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use avian3d::prelude::*;
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use super::PoseSet;
use crate::capture::{self, AddCaptureScene, CAPTURE_HZ, CaptureScene, ScriptedInput};
use crate::cat::Cat;
use crate::cat::skeleton::{Bone, CatBones, bone_def, rest_root_space};
use crate::movement::{MoveState, Movement};
use crate::tuning::register_tuning;

const GRAVITY: f32 = 9.81;
/// Ground probes start this far above the body root, m.
const PROBE_ABOVE_M: f32 = 0.3;
/// Ground hits further than this from the ground under the body are ignored (a ledge edge, a drop), m.
const PROBE_RANGE_M: f32 = 0.3;

/// Gait pose tuning, `assets/tuning/gait.ron`. Defaults from `docs/design/cat-motion.md`.
#[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[reflect(Resource)]
#[serde(default)]
pub struct GaitTuning {
    /// Leg length `h` in the stride formula (hip and shoulder height), m.
    pub leg_height_m: f32,
    /// `c` in the stride length `λ = c·h·Fr^0.3`.
    pub stride_coeff: f32,
    /// Stride length multiplier in the prowl: fewer, longer, careful steps.
    pub prowl_stride_scale: f32,
    /// Time each paw is off the ground. The stance shrinks as the stride frequency rises.
    pub swing_time_s: f32,
    /// Duty factor limits: the fraction of the stride each paw is on the ground.
    pub duty_min: f32,
    pub duty_max: f32,
    /// Lowest duty factor in the prowl (three paws down most of the time).
    pub prowl_duty: f32,
    /// Gallop speed up to which the footfalls are a half-bound, m/s.
    pub half_bound_until_mps: f32,
    /// Gallop speed from which the footfalls are a rotary gallop, m/s.
    pub rotary_from_mps: f32,
    /// Time to blend from one gait to the next.
    pub gait_blend_s: f32,
    /// Below this ground speed the legs settle to standing, m/s.
    pub stand_speed_mps: f32,
    /// Time to settle to standing, or to pick the stride back up.
    pub settle_s: f32,
    /// Paw lift at mid-swing per gait, m.
    pub walk_lift_m: f32,
    pub trot_lift_m: f32,
    pub gallop_lift_m: f32,
    pub prowl_lift_m: f32,
    /// How far the paw curls under at mid-swing.
    pub paw_curl_deg: f32,
    /// Tilt of the hock and wrist segments at the ends of the stance, which lets the leg reach.
    pub stance_tilt_deg: f32,
    /// Shoulder blade swing at full fore-leg reach, either way; more in the prowl.
    pub scapula_swing_deg: f32,
    pub prowl_scapula_swing_deg: f32,
    /// Spine pitch either side of straight, pelvis to shoulders, per gait.
    pub walk_flex_deg: f32,
    pub trot_flex_deg: f32,
    pub gallop_flex_deg: f32,
    /// Fraction of the stride at which the spine is fully extended (the gallop's extended float).
    pub extend_phase: f32,
    /// Body bob, m: twice per stride at a walk or trot, once at a gallop.
    pub walk_bob_m: f32,
    pub trot_bob_m: f32,
    pub gallop_bob_m: f32,
    /// How much lower the body runs in each gait than standing, m. The legs need it to reach.
    pub walk_drop_m: f32,
    pub trot_drop_m: f32,
    pub gallop_drop_m: f32,
    /// Largest lean into a turn.
    pub lean_max_deg: f32,
    /// Smoothing of the turn rate that drives lean and bend.
    pub turn_smooth_s: f32,
    /// Sideways spine bend per rad/s of turn rate, hips to shoulders.
    pub bend_deg_per_radps: f32,
    pub bend_max_deg: f32,
    /// Body height in the prowl, as a fraction of standing.
    pub prowl_height_ratio: f32,
    /// Neck pitch in the prowl (negative: head low and forward).
    pub prowl_neck_deg: f32,
    /// How far the shoulder blades rise above the back in the prowl, m.
    pub prowl_scapula_rise_m: f32,
    /// Height of the body root over the ground when standing (the controller's float), m.
    pub ride_height_m: f32,
    /// Smoothing of the ground height under the body.
    pub ground_smooth_s: f32,
    /// Furthest a planted paw may stay from under its hip or shoulder before it slides, m.
    pub max_plant_reach_m: f32,
}

impl Default for GaitTuning {
    fn default() -> Self {
        Self {
            leg_height_m: 0.25,
            stride_coeff: 2.3,
            prowl_stride_scale: 1.3,
            swing_time_s: 0.18,
            duty_min: 0.25,
            duty_max: 0.85,
            prowl_duty: 0.8,
            half_bound_until_mps: 3.0,
            rotary_from_mps: 4.0,
            gait_blend_s: 0.25,
            stand_speed_mps: 0.08,
            settle_s: 0.15,
            walk_lift_m: 0.03,
            trot_lift_m: 0.045,
            gallop_lift_m: 0.07,
            prowl_lift_m: 0.025,
            paw_curl_deg: 50.0,
            stance_tilt_deg: 40.0,
            scapula_swing_deg: 25.0,
            prowl_scapula_swing_deg: 45.0,
            walk_flex_deg: 5.0,
            trot_flex_deg: 5.0,
            gallop_flex_deg: 25.0,
            extend_phase: 0.44,
            walk_bob_m: 0.006,
            trot_bob_m: 0.012,
            gallop_bob_m: 0.02,
            walk_drop_m: 0.04,
            trot_drop_m: 0.045,
            gallop_drop_m: 0.05,
            lean_max_deg: 40.0,
            turn_smooth_s: 0.1,
            bend_deg_per_radps: 10.0,
            bend_max_deg: 40.0,
            prowl_height_ratio: 0.56,
            prowl_neck_deg: -25.0,
            prowl_scapula_rise_m: 0.02,
            ride_height_m: 0.2,
            ground_smooth_s: 0.05,
            max_plant_reach_m: 0.25,
        }
    }
}

const WALK: usize = 0;
const TROT: usize = 1;
const GALLOP: usize = 2;
const PROWL: usize = 3;

/// Touch-down of each leg as a fraction of the stride, legs in `LEGS` order (LH, LF, RH, RF).
/// Lateral sequence: LH → LF → RH → RF.
const WALK_FEET: [f32; 4] = [0.0, 0.25, 0.5, 0.75];
/// Diagonal pairs: LH + RF, then RH + LF. RF is at 1.0 rather than 0.0 so the walk blends into it.
const TROT_FEET: [f32; 4] = [0.0, 0.5, 0.5, 1.0];
/// Both hind feet nearly together, then LF, then RF.
const HALF_BOUND_FEET: [f32; 4] = [0.0, 0.5, 0.04, 0.62];
/// Rotary gallop: LH → RH → RF → LF.
const ROTARY_FEET: [f32; 4] = [0.0, 0.58, 0.08, 0.5];

/// One leg's bones: two solved by IK, the segment turned to reach the paw, and the paw (the ground
/// contact point is the paw bone's joint).
struct Leg {
    upper: &'static str,
    lower: &'static str,
    ankle: &'static str,
    paw: &'static str,
    scapula: Option<&'static str>,
}

const LEGS: [Leg; 4] = [
    Leg {
        upper: "femur_l",
        lower: "tibia_l",
        ankle: "tarsus_l",
        paw: "hind_paw_l",
        scapula: None,
    },
    Leg {
        upper: "humerus_l",
        lower: "radius_l",
        ankle: "front_paw_l",
        paw: "front_toes_l",
        scapula: Some("scapula_l"),
    },
    Leg {
        upper: "femur_r",
        lower: "tibia_r",
        ankle: "tarsus_r",
        paw: "hind_paw_r",
        scapula: None,
    },
    Leg {
        upper: "humerus_r",
        lower: "radius_r",
        ankle: "front_paw_r",
        paw: "front_toes_r",
        scapula: Some("scapula_r"),
    },
];

/// The bones between the pelvis and the shoulders that flex and bend.
const SPINE: [&str; 6] = [
    "spine_1", "spine_2", "spine_3", "spine_4", "spine_5", "chest",
];

impl GaitTuning {
    /// Stride length at `speed`, m; `prowl` (0–1) blends in the prowl's longer stride.
    pub fn stride_length(&self, speed: f32, prowl: f32) -> f32 {
        let h = self.leg_height_m;
        let froude = speed * speed / (GRAVITY * h);
        let scale = 1.0.lerp(self.prowl_stride_scale, prowl);
        scale * self.stride_coeff * h * froude.powf(0.3)
    }

    /// Strides per second at `speed`.
    pub fn stride_frequency(&self, speed: f32, prowl: f32) -> f32 {
        let stride = self.stride_length(speed, prowl);
        if stride > 1e-4 { speed / stride } else { 0.0 }
    }

    /// Fraction of the stride a paw is down: the swing time is fixed, so the stance takes the rest.
    pub fn duty(&self, frequency: f32, prowl: f32) -> f32 {
        let duty = (1.0 - self.swing_time_s * frequency).clamp(self.duty_min, self.duty_max);
        duty.lerp(duty.max(self.prowl_duty), prowl)
            .min(self.duty_max)
    }

    /// Each leg's touch-down in the stride for gait weights `weights` at `speed`.
    fn footfalls(&self, weights: &[f32; 4], speed: f32) -> [f32; 4] {
        let span = (self.rotary_from_mps - self.half_bound_until_mps).max(1e-3);
        let rotary = smoothstep((speed - self.half_bound_until_mps) / span);
        std::array::from_fn(|i| {
            let gallop = HALF_BOUND_FEET[i].lerp(ROTARY_FEET[i], rotary);
            weights[WALK] * WALK_FEET[i]
                + weights[TROT] * TROT_FEET[i]
                + weights[GALLOP] * gallop
                + weights[PROWL] * WALK_FEET[i]
        })
    }

    fn per_gait(&self, weights: &[f32; 4], values: [f32; 4]) -> f32 {
        weights.iter().zip(values).map(|(w, v)| w * v).sum()
    }
}

/// The gait whose footfalls a move state uses; `None` keeps the last one.
fn gait_of(state: MoveState) -> Option<usize> {
    match state {
        MoveState::Walk => Some(WALK),
        MoveState::Trot => Some(TROT),
        MoveState::Gallop => Some(GALLOP),
        MoveState::Prowl | MoveState::Crouch => Some(PROWL),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Foot {
    /// World point of the paw while it is down.
    planted: Option<Vec3>,
    /// Where the current swing started.
    liftoff: Vec3,
    /// Where the stride put the paw last frame, world space.
    at: Vec3,
}

/// One cat's gait: stride clock, gait blend and paws.
#[derive(Component, Debug, Clone)]
pub struct GaitState {
    /// Fraction of the current stride, 0–1.
    phase: f32,
    /// Blend of walk, trot, gallop and prowl; sums to 1.
    weights: [f32; 4],
    /// 0 standing, 1 striding.
    moving: f32,
    feet: [Foot; 4],
    yaw: Option<f32>,
    /// Smoothed yaw rate, rad/s, positive turning left.
    turn_rate: f32,
    /// Smoothed ground height under the body, world y.
    ground_y: Option<f32>,
    /// Rest transforms in the root's space.
    rest: HashMap<&'static str, Transform>,
}

impl Default for GaitState {
    fn default() -> Self {
        Self {
            phase: 0.0,
            weights: [1.0, 0.0, 0.0, 0.0],
            moving: 0.0,
            feet: [Foot::default(); 4],
            yaw: None,
            turn_rate: 0.0,
            ground_y: None,
            rest: rest_root_space(),
        }
    }
}

/// What the gait reads from the body this frame.
struct Frame {
    dt: f32,
    /// The `Cat` root's world transform (yaw only).
    root: Transform,
    velocity: Vec3,
    state: MoveState,
    crouch: f32,
}

impl GaitState {
    /// Advances the stride by one frame and returns the local transforms of the bones it poses.
    /// `ground` gives the ground height under a world (x, z), if any.
    fn advance(
        &mut self,
        t: &GaitTuning,
        frame: &Frame,
        ground: impl Fn(Vec2) -> Option<f32>,
    ) -> HashMap<&'static str, Transform> {
        let dt = frame.dt.max(0.0);
        let root = frame.root;
        let velocity = frame.velocity.with_y(0.0);
        let speed = velocity.length();
        let grounded = frame.state.is_grounded_gait();

        let yaw = root.rotation.to_euler(EulerRot::YXZ).0;
        let raw_turn = match self.yaw {
            Some(prev) if dt > 0.0 => angle_diff(prev, yaw) / dt,
            _ => 0.0,
        };
        self.yaw = Some(yaw);
        self.turn_rate += (raw_turn - self.turn_rate) * ease(dt, t.turn_smooth_s);
        let turn = if grounded { self.turn_rate } else { 0.0 };

        if let Some(gait) = gait_of(frame.state) {
            let step = dt / t.gait_blend_s.max(1e-3);
            for (i, w) in self.weights.iter_mut().enumerate() {
                *w = step_toward(*w, if i == gait { 1.0 } else { 0.0 }, step);
            }
            let sum: f32 = self.weights.iter().sum();
            self.weights.iter_mut().for_each(|w| *w /= sum.max(1e-6));
        }
        let w = self.weights;
        let still = !grounded || speed <= t.stand_speed_mps;
        self.moving = step_toward(
            self.moving,
            if still { 0.0 } else { 1.0 },
            dt / t.settle_s.max(1e-3),
        );
        let moving = self.moving;

        let stride = t.stride_length(speed, w[PROWL]);
        let frequency = t.stride_frequency(speed, w[PROWL]);
        self.phase = (self.phase + frequency * dt).rem_euclid(1.0);
        let phase = self.phase;
        let duty = t.duty(frequency, w[PROWL]);
        let footfalls = t.footfalls(&w, speed);
        let lift = t.per_gait(
            &w,
            [
                t.walk_lift_m,
                t.trot_lift_m,
                t.gallop_lift_m,
                t.prowl_lift_m,
            ],
        );

        // Ground under the body; in the air the legs hang at standing length.
        let floating = root.translation.y - t.ride_height_m;
        let under = ground(root.translation.xz())
            .filter(|y| grounded && root.translation.y - y < t.ride_height_m + PROBE_RANGE_M)
            .unwrap_or(floating);
        let ground_y = match self.ground_y {
            Some(y) => y + (under - y) * ease(dt, t.ground_smooth_s),
            None => under,
        };
        self.ground_y = Some(ground_y);
        let near_ground =
            |xz: Vec2| ground(xz).filter(|y| grounded && (y - ground_y).abs() < PROBE_RANGE_M);

        // Body: height, bob, spine flex, lean and bend.
        let crouch = frame.crouch.clamp(0.0, 1.0);
        let wave = |cycles: f32, at: f32| (TAU * cycles * (phase - at)).cos();
        let bob = moving
            * ((w[WALK] * t.walk_bob_m + w[TROT] * t.trot_bob_m) * wave(2.0, duty / 2.0)
                + w[GALLOP] * t.gallop_bob_m * wave(1.0, t.extend_phase));
        let drop = moving
            * (w[WALK] * t.walk_drop_m + w[TROT] * t.trot_drop_m + w[GALLOP] * t.gallop_drop_m);
        let flex_amp = moving
            * t.per_gait(
                &w,
                [t.walk_flex_deg, t.trot_flex_deg, t.gallop_flex_deg, 0.0],
            )
            .to_radians();
        // Positive flex curls the back up (legs gathered), negative extends it (legs stretched).
        let flex = -flex_amp * wave(1.0, t.extend_phase);
        let lean_max = t.lean_max_deg.to_radians();
        let lean = (speed * turn / GRAVITY).atan().clamp(-lean_max, lean_max);
        let bend_max = t.bend_max_deg.to_radians();
        let bend = (turn * t.bend_deg_per_radps.to_radians()).clamp(-bend_max, bend_max);

        let mut locals: HashMap<&'static str, Transform> = HashMap::new();
        let pelvis_rest = rest_local("pelvis");
        let height =
            pelvis_rest.translation.y * 1.0.lerp(t.prowl_height_ratio, crouch) + bob - drop;
        // Lean about the ground point, so the body shifts into the turn over the planted paws.
        let lean_q = Quat::from_rotation_z(lean);
        let pelvis = Transform {
            translation: Vec3::new(0.0, ground_y - root.translation.y, 0.0)
                + lean_q * Vec3::new(0.0, height, pelvis_rest.translation.z),
            rotation: lean_q * Quat::from_rotation_x(flex / 2.0) * pelvis_rest.rotation,
            ..pelvis_rest
        };
        locals.insert("pelvis", pelvis);
        let per_joint = SPINE.len() as f32;
        for name in SPINE {
            let rest = rest_local(name);
            let bent =
                Quat::from_rotation_y(bend / per_joint) * Quat::from_rotation_x(-flex / per_joint);
            locals.insert(name, rest.with_rotation(rest.rotation * bent));
        }
        // The head stays level and looks into the turn; in the prowl the neck reaches low and forward.
        let chest = root_of(&locals, "chest");
        let neck_rest = rest_local("neck_1");
        let neck = Quat::from_rotation_y(bend * 0.5)
            * Quat::from_rotation_x(t.prowl_neck_deg.to_radians() * crouch)
            * self.rest["neck_1"].rotation;
        locals.insert(
            "neck_1",
            neck_rest.with_rotation(chest.rotation.inverse() * neck),
        );
        let neck_2 = root_of(&locals, "neck_2");
        let head = Quat::from_rotation_y(bend) * self.rest["head"].rotation;
        locals.insert(
            "head",
            rest_local("head").with_rotation(neck_2.rotation.inverse() * head),
        );

        // Paws.
        let heading = velocity
            .try_normalize()
            .unwrap_or_else(|| root.forward().as_vec3());
        let half_stance = duty * stride / 2.0;
        let mut paws = [(Vec3::ZERO, 0.0); 4];
        for (i, leg) in LEGS.iter().enumerate() {
            let rest = self.rest[leg.paw].translation;
            let under_hip = root.transform_point(rest.with_y(0.0));
            let neutral =
                under_hip.with_y(near_ground(under_hip.xz()).unwrap_or(ground_y) + rest.y);
            let foot = &mut self.feet[i];
            let p = (phase - footfalls[i]).rem_euclid(1.0);
            let mut curl = 0.0;
            if moving == 0.0 {
                foot.planted = (grounded && p < duty).then_some(neutral);
                foot.liftoff = neutral;
                foot.at = neutral;
            } else if p < duty {
                let at = foot.at;
                let planted = foot.planted.get_or_insert_with(|| {
                    at.with_y(near_ground(at.xz()).unwrap_or(ground_y) + rest.y)
                });
                let off = (*planted - neutral).with_y(0.0);
                if off.length() > t.max_plant_reach_m {
                    let slid = neutral + off.normalize() * t.max_plant_reach_m;
                    *planted = slid.with_y(planted.y);
                }
                foot.at = *planted;
            } else {
                if let Some(planted) = foot.planted.take() {
                    foot.liftoff = planted;
                }
                let s = (p - duty) / (1.0 - duty).max(1e-3);
                let to_touchdown = if frequency > 0.0 {
                    (1.0 - p) / frequency
                } else {
                    0.0
                };
                let land = neutral + velocity * to_touchdown + heading * half_stance;
                let land = land.with_y(near_ground(land.xz()).map_or(neutral.y, |y| y + rest.y));
                let arc = (PI * s).sin();
                foot.at = foot.liftoff.lerp(land, smoothstep(s)) + Vec3::Y * lift * arc;
                curl = t.paw_curl_deg.to_radians() * arc;
            }
            paws[i] = (neutral.lerp(foot.at, moving), curl * moving);
        }

        // Legs: shoulder blade swing, two-bone IK to the hock or wrist, then the last segment to the paw.
        let to_root = |world: Vec3| root.rotation.inverse() * (world - root.translation);
        let reach = half_stance.max(0.05);
        for (leg, (paw_world, curl)) in LEGS.iter().zip(paws) {
            let paw = to_root(paw_world);
            let rest_paw = self.rest[leg.paw];
            // How far behind (positive) or ahead of its hip or shoulder the paw is, -1 to 1.
            let behind = ((paw.z - rest_paw.translation.z) / reach).clamp(-1.0, 1.0);
            if let Some(scapula) = leg.scapula {
                let mut blade = rest_local(scapula);
                blade.translation.y += t.prowl_scapula_rise_m * crouch;
                let swing = -behind
                    * t.scapula_swing_deg
                        .lerp(t.prowl_scapula_swing_deg, w[PROWL])
                        .to_radians();
                blade.rotation *= Quat::from_rotation_x(swing);
                locals.insert(scapula, blade);
            }
            let tilt = Quat::from_rotation_x(-(curl + behind * t.stance_tilt_deg.to_radians()));
            let ankle_target =
                paw + tilt * (self.rest[leg.ankle].translation - rest_paw.translation);

            let parent = root_of(&locals, bone_def(leg.upper).and_then(|b| b.parent).unwrap());
            let upper = rest_local(leg.upper);
            let lower = rest_local(leg.lower);
            let ankle = rest_local(leg.ankle);
            let hip = parent.transform_point(upper.translation);
            let (r_upper, r_lower) = two_bone(
                hip,
                parent.rotation * upper.rotation,
                lower.translation,
                lower.rotation,
                ankle.translation,
                ankle_target,
            );
            locals.insert(
                leg.upper,
                upper.with_rotation(parent.rotation.inverse() * r_upper),
            );
            locals.insert(leg.lower, lower.with_rotation(r_upper.inverse() * r_lower));
            let ankle_at = hip + r_upper * lower.translation + r_lower * ankle.translation;
            let r_ankle_rest = r_lower * ankle.rotation;
            let paw_local = rest_local(leg.paw);
            let r_ankle = arc(r_ankle_rest * paw_local.translation, paw - ankle_at) * r_ankle_rest;
            locals.insert(leg.ankle, ankle.with_rotation(r_lower.inverse() * r_ankle));
            // The paw stays flat, curling under in the swing.
            let r_paw = Quat::from_rotation_x(-curl) * rest_paw.rotation;
            locals.insert(leg.paw, paw_local.with_rotation(r_ankle.inverse() * r_paw));
        }
        locals
    }
}

/// Root-space rotations of a two-bone chain (upper bone at `hip`, root-space rotation `r_upper`;
/// lower bone at `lower_offset` in it with local rotation `lower_rotation`; end at `end_offset` in the
/// lower bone) that put the end on `target`, or as near as the bones reach. The middle joint bends
/// the way it does in the rest pose.
fn two_bone(
    hip: Vec3,
    r_upper: Quat,
    lower_offset: Vec3,
    lower_rotation: Quat,
    end_offset: Vec3,
    target: Vec3,
) -> (Quat, Quat) {
    let (l1, l2) = (lower_offset.length(), end_offset.length());
    let knee0 = hip + r_upper * lower_offset;
    let end0 = knee0 + r_upper * lower_rotation * end_offset;
    let to = target - hip;
    let dir = to
        .try_normalize()
        .or((end0 - hip).try_normalize())
        .unwrap_or(Vec3::NEG_Y);
    let d = to.length().clamp((l1 - l2).abs() + 1e-4, l1 + l2 - 1e-4);
    let bend = knee0 - hip;
    // The way the knee sticks out from the hip-to-end line as posed, kept square to the new line.
    let line = (end0 - hip).try_normalize().unwrap_or(dir);
    let pole = bend - line * line.dot(bend);
    let pole = (pole - dir * dir.dot(pole))
        .try_normalize()
        .unwrap_or_else(|| dir.any_orthonormal_vector());
    let cos = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let knee = hip + l1 * (cos * dir + (1.0 - cos * cos).sqrt() * pole);
    let r_upper = arc(bend, knee - hip) * r_upper;
    let r_lower = r_upper * lower_rotation;
    let r_lower = arc(r_lower * end_offset, hip + dir * d - knee) * r_lower;
    (r_upper, r_lower)
}

/// The shortest rotation taking direction `from` to `to`.
fn arc(from: Vec3, to: Vec3) -> Quat {
    match (from.try_normalize(), to.try_normalize()) {
        (Some(from), Some(to)) => Quat::from_rotation_arc(from, to),
        _ => Quat::IDENTITY,
    }
}

fn rest_local(name: &str) -> Transform {
    bone_def(name)
        .unwrap_or_else(|| panic!("no bone {name}"))
        .rest_transform()
}

/// Bone `name` in the root's space, from `locals` where given and the rest pose elsewhere.
fn root_of(locals: &HashMap<&'static str, Transform>, name: &str) -> Transform {
    let def = bone_def(name).unwrap_or_else(|| panic!("no bone {name}"));
    let local = locals
        .get(name)
        .copied()
        .unwrap_or_else(|| def.rest_transform());
    match def.parent {
        Some(parent) => root_of(locals, parent).mul_transform(local),
        None => local,
    }
}

fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn step_toward(from: f32, to: f32, step: f32) -> f32 {
    from + (to - from).clamp(-step, step)
}

/// Fraction of the way to close in `dt` for exponential smoothing with time constant `tau`.
fn ease(dt: f32, tau: f32) -> f32 {
    if tau <= 0.0 {
        1.0
    } else {
        1.0 - (-dt / tau).exp()
    }
}

/// `to - from`, wrapped into [-π, π].
fn angle_diff(from: f32, to: f32) -> f32 {
    (to - from + PI).rem_euclid(TAU) - PI
}

/// Where the gait scenes run: an empty strip of ground along +X at this z.
const LANE_Z: f32 = -40.0;
const LANE_START_X: f32 = -45.0;
/// The side-on camera, relative to the point on the lane level with the cat.
const LANE_CAMERA: Vec3 = Vec3::new(0.0, 0.12, 1.2);
const LANE_FOCUS_Y: f32 = 0.13;

/// A gait scene: the input, the speed the cat settles at under the default `RunTuning`, and when it
/// has settled.
struct GaitScene {
    name: &'static str,
    input: ScriptedInput,
    speed_mps: f32,
    settle_s: f32,
}

fn gait_scenes() -> [GaitScene; 4] {
    let ahead = ScriptedInput::at(0.0).moving(Vec2::X);
    [
        GaitScene {
            name: "gait-walk",
            // A third of the stick: 0.9 m/s × 0.33 / 0.5.
            input: ScriptedInput::at(0.0).moving(Vec2::X * 0.33),
            speed_mps: 0.594,
            settle_s: 1.0,
        },
        GaitScene {
            name: "gait-trot",
            input: ahead,
            speed_mps: 2.5,
            settle_s: 1.0,
        },
        GaitScene {
            name: "gait-gallop",
            input: ahead.sprinting(),
            speed_mps: 5.0,
            settle_s: 1.5,
        },
        GaitScene {
            name: "gait-prowl",
            input: ahead.prowling(),
            speed_mps: 0.6,
            settle_s: 1.5,
        },
    ]
}

/// Nine snaps across one stride once the gait has settled (the last repeats the first's pose).
fn stride_snaps(tuning: &GaitTuning, scene: &GaitScene) -> Vec<f32> {
    let prowl = if scene.input.prowl { 1.0 } else { 0.0 };
    let period = 1.0 / tuning.stride_frequency(scene.speed_mps, prowl);
    let hz = CAPTURE_HZ as f32;
    let mut frames: Vec<u32> = (0..=8)
        .map(|k| ((scene.settle_s + period * k as f32 / 8.0) * hz).round() as u32)
        .collect();
    frames.dedup();
    frames.into_iter().map(|f| f as f32 / hz).collect()
}

pub struct GaitPosePlugin;

impl Plugin for GaitPosePlugin {
    fn build(&self, app: &mut App) {
        register_tuning::<GaitTuning>(app, "gait");
        app.add_observer(add_gait_state)
            .add_systems(PostUpdate, pose_gait.in_set(PoseSet::Gait));
        if capture::requested() {
            app.add_systems(PostUpdate, follow_in_lane.in_set(PoseSet::Gait));
        }
        let tuning = app.world().resource::<GaitTuning>().clone();
        for scene in gait_scenes() {
            // Facing +X, so the side-on camera (looking -Z) sees the cat run left to right.
            app.add_capture_scene(
                CaptureScene::new(scene.name, stride_snaps(&tuning, &scene))
                    .starting_at(Vec3::new(LANE_START_X, 0.3, LANE_Z), -FRAC_PI_2)
                    .with_inputs(vec![scene.input]),
            );
        }
    }
}

fn add_gait_state(add: On<Add<CatBones>>, mut commands: Commands) {
    commands.entity(add.entity).insert(GaitState::default());
}

fn pose_gait(
    time: Res<Time>,
    tuning: Res<GaitTuning>,
    spatial: SpatialQuery,
    mut cats: Query<(Entity, &Transform, &Movement, &CatBones, &mut GaitState), With<Cat>>,
    mut bones: Query<&mut Transform, (With<Bone>, Without<Cat>)>,
) {
    for (cat, root, movement, cat_bones, mut gait) in &mut cats {
        let filter = SpatialQueryFilter::from_excluded_entities([cat]);
        let top = root.translation.y + PROBE_ABOVE_M;
        let reach = PROBE_ABOVE_M + tuning.ride_height_m + PROBE_RANGE_M;
        let ground = |xz: Vec2| {
            spatial
                .cast_ray(
                    Vec3::new(xz.x, top, xz.y),
                    Dir3::NEG_Y,
                    reach,
                    true,
                    &filter,
                )
                .map(|hit| top - hit.distance)
        };
        let frame = Frame {
            dt: time.delta_secs(),
            root: *root,
            velocity: movement.velocity,
            state: movement.state,
            crouch: movement.crouch,
        };
        for (name, local) in gait.advance(&tuning, &frame, ground) {
            if let Some(mut bone) = cat_bones.get(name).and_then(|e| bones.get_mut(e).ok()) {
                *bone = local;
            }
        }
    }
}

/// In `--scene` runs, holds the camera side-on to the cat while it is in the gait lane, and puts it
/// back when the cat leaves.
fn follow_in_lane(
    mut saved: Local<Option<Transform>>,
    cats: Query<&Transform, With<Cat>>,
    mut cameras: Query<&mut Transform, (With<Camera3d>, Without<Cat>)>,
) {
    let in_lane = cats
        .iter()
        .map(|t| t.translation)
        .find(|p| (p.z - LANE_Z).abs() < 2.0);
    let Some(mut camera) = cameras.iter_mut().next() else {
        return;
    };
    match in_lane {
        Some(cat) => {
            saved.get_or_insert(*camera);
            let focus = Vec3::new(cat.x, LANE_FOCUS_Y, LANE_Z);
            *camera = Transform::from_translation(focus + LANE_CAMERA).looking_at(focus, Vec3::Y);
        }
        None => {
            if let Some(back) = saved.take() {
                *camera = back;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    /// Legs in touch-down order for a footfall pattern (ties keep `LEGS` order).
    fn order(feet: [f32; 4]) -> Vec<&'static str> {
        let names = ["LH", "LF", "RH", "RF"];
        let mut legs: Vec<usize> = (0..4).collect();
        legs.sort_by(|a, b| {
            feet[*a]
                .rem_euclid(1.0)
                .total_cmp(&feet[*b].rem_euclid(1.0))
        });
        legs.into_iter().map(|i| names[i]).collect()
    }

    #[test]
    fn footfall_order_per_gait() {
        let t = GaitTuning::default();
        let walk = t.footfalls(&[1.0, 0.0, 0.0, 0.0], 0.6);
        assert_eq!(order(walk), ["LH", "LF", "RH", "RF"]);
        let prowl = t.footfalls(&[0.0, 0.0, 0.0, 1.0], 0.3);
        assert_eq!(order(prowl), ["LH", "LF", "RH", "RF"]);

        let trot = t.footfalls(&[0.0, 1.0, 0.0, 0.0], 1.5);
        let same = |a: f32, b: f32| (a - b).rem_euclid(1.0).min((b - a).rem_euclid(1.0)) < 1e-5;
        assert!(same(trot[0], trot[3]) && same(trot[1], trot[2]), "{trot:?}");
        assert!(same(trot[0] + 0.5, trot[1]), "{trot:?}");

        let bound = t.footfalls(&[0.0, 0.0, 1.0, 0.0], t.half_bound_until_mps);
        assert!(
            (bound[0] - bound[2]).abs() < 0.05,
            "hind feet together {bound:?}"
        );
        assert_eq!(order(bound), ["LH", "RH", "LF", "RF"]);
        let rotary = t.footfalls(&[0.0, 0.0, 1.0, 0.0], t.rotary_from_mps);
        assert_eq!(order(rotary), ["LH", "RH", "RF", "LF"]);
    }

    #[test]
    fn stride_matches_the_motion_study() {
        let t = GaitTuning::default();
        // § 1: 0.32 m at 0.6 m/s, 0.56 m at 1.5, 0.93 m at 3.5.
        for (speed, stride, hz) in [(0.6, 0.32, 1.9), (1.5, 0.56, 2.7), (3.5, 0.93, 3.8)] {
            assert!(
                (t.stride_length(speed, 0.0) - stride).abs() < 0.015,
                "{speed}"
            );
            assert!((t.stride_frequency(speed, 0.0) - hz).abs() < 0.1, "{speed}");
        }
        // Duty factors: walk ≈ 0.65, trot ≈ 0.5, gallop ≈ 0.35, prowl 0.8.
        let duty = |speed: f32, prowl: f32| t.duty(t.stride_frequency(speed, prowl), prowl);
        assert!((duty(0.6, 0.0) - 0.65).abs() < 0.03);
        assert!((duty(1.5, 0.0) - 0.5).abs() < 0.03);
        assert!((duty(3.5, 0.0) - 0.33).abs() < 0.03);
        assert!(duty(0.25, 1.0) >= 0.8);
        assert_eq!(t.stride_frequency(0.0, 0.0), 0.0);
    }

    #[test]
    fn two_bone_reaches_and_keeps_the_knee_forward() {
        let rest = rest_root_space();
        let hip = rest["femur_l"].translation;
        let lower = rest_local("tibia_l");
        let ankle = rest_local("tarsus_l");
        for target in [
            hip + Vec3::new(0.0, -0.12, 0.0),
            hip + Vec3::new(0.0, -0.1, -0.08),
            hip + Vec3::new(0.0, -0.1, 0.08),
        ] {
            let (ru, rl) = two_bone(
                hip,
                Quat::IDENTITY,
                lower.translation,
                lower.rotation,
                ankle.translation,
                target,
            );
            let knee = hip + ru * lower.translation;
            let end = knee + rl * ankle.translation;
            assert!(end.distance(target) < 1e-4, "{end} for {target}");
            // The knee bends forward (-Z) of the hip-to-hock line.
            let mid = (hip + end) / 2.0;
            assert!(knee.z < mid.z, "knee {knee} behind {mid}");
        }
        // Out of reach: the leg points straight at the target.
        let far = hip + Vec3::new(0.0, -1.0, 0.0);
        let (ru, rl) = two_bone(
            hip,
            Quat::IDENTITY,
            lower.translation,
            lower.rotation,
            ankle.translation,
            far,
        );
        let end = hip + ru * lower.translation + rl * ankle.translation;
        assert!((end - hip).normalize().dot(Vec3::NEG_Y) > 0.999);
    }

    /// Runs a cat across flat ground along -Z at `speed` for `secs`, calling `check` with the stride
    /// state and the paws' world positions every frame.
    fn stride(
        state: MoveState,
        speed: f32,
        crouch: f32,
        secs: f32,
        check: impl FnMut(&GaitState, [Vec3; 4], &HashMap<&'static str, Transform>, Transform),
    ) {
        stride_with(&GaitTuning::default(), state, speed, crouch, secs, check);
    }

    fn stride_with(
        t: &GaitTuning,
        state: MoveState,
        speed: f32,
        crouch: f32,
        secs: f32,
        mut check: impl FnMut(&GaitState, [Vec3; 4], &HashMap<&'static str, Transform>, Transform),
    ) {
        let mut gait = GaitState::default();
        let frames = (secs / DT) as usize;
        for n in 0..frames {
            let root = Transform::from_xyz(0.0, t.ride_height_m, -speed * DT * n as f32);
            let frame = Frame {
                dt: DT,
                root,
                velocity: Vec3::NEG_Z * speed,
                state,
                crouch,
            };
            let locals = gait.advance(t, &frame, |_| Some(0.0));
            let paws = std::array::from_fn(|i| {
                root.mul_transform(root_of(&locals, LEGS[i].paw))
                    .translation
            });
            check(&gait, paws, &locals, root);
        }
    }

    /// Worst per-frame slide of a planted paw, and worst distance from its planted point, once the
    /// stride has settled.
    fn slip(t: &GaitTuning, state: MoveState, speed: f32, crouch: f32) -> (f32, f32) {
        let mut last: [Option<Vec3>; 4] = [None; 4];
        let (mut slide, mut high): (f32, f32) = (0.0, 0.0);
        let mut n = 0;
        stride_with(t, state, speed, crouch, 2.0, |gait, paws, _, _| {
            n += 1;
            for i in 0..4 {
                let down = n > 30 && gait.feet[i].planted.is_some();
                if down {
                    if let Some(prev) = last[i] {
                        slide = slide.max(prev.distance(paws[i]));
                    }
                    high = high.max(paws[i].distance(gait.feet[i].at));
                }
                last[i] = down.then_some(paws[i]);
            }
        });
        (slide, high)
    }

    #[test]
    fn planted_paws_do_not_slide() {
        let t = GaitTuning::default();
        for (state, speed, crouch) in [
            (MoveState::Walk, 0.6, 0.0),
            (MoveState::Walk, 0.9, 0.0),
            (MoveState::Trot, 1.5, 0.0),
            (MoveState::Trot, 2.5, 0.0),
            (MoveState::Gallop, 3.5, 0.0),
            (MoveState::Gallop, 5.0, 0.0),
            (MoveState::Prowl, 0.6, 1.0),
        ] {
            let (slide, off) = slip(&t, state, speed, crouch);
            assert!(
                slide < 0.002,
                "{state:?} at {speed}: a paw slid {slide} m in a frame"
            );
            assert!(
                off < 0.002,
                "{state:?} at {speed}: a paw missed the ground by {off} m"
            );
        }
    }

    #[test]
    fn paws_lift_in_the_swing() {
        let mut highest: f32 = 0.0;
        stride(MoveState::Trot, 1.5, 0.0, 1.0, |_, paws, _, _| {
            highest = paws.iter().fold(highest, |h, p| h.max(p.y));
        });
        assert!(highest > 0.03, "{highest}");
    }

    #[test]
    fn prowl_crouches_low() {
        let t = GaitTuning::default();
        let mut pelvis_y = 0.0;
        stride(MoveState::Prowl, 0.25, 1.0, 1.0, |_, _, locals, root| {
            pelvis_y = root.mul_transform(locals["pelvis"]).translation.y;
        });
        let standing = rest_root_space()["pelvis"].translation.y;
        let ratio = pelvis_y / standing;
        assert!((ratio - t.prowl_height_ratio).abs() < 0.03, "{ratio}");
    }

    #[test]
    fn gallop_flexes_the_spine() {
        let mut pitch = (f32::MAX, f32::MIN);
        stride(MoveState::Gallop, 3.5, 0.0, 1.0, |_, _, locals, _| {
            let chest = root_of(locals, "chest").rotation;
            let pelvis = locals["pelvis"].rotation;
            let between = (pelvis.inverse() * chest)
                .to_euler(EulerRot::XYZ)
                .0
                .to_degrees();
            pitch = (pitch.0.min(between), pitch.1.max(between));
        });
        let range = pitch.1 - pitch.0;
        assert!((40.0..=55.0).contains(&range), "spine pitch range {range}°");
    }

    #[test]
    fn leans_into_a_turn() {
        let t = GaitTuning::default();
        let mut gait = GaitState::default();
        let mut pelvis = Transform::IDENTITY;
        // Trot at 2 m/s turning left at 2 rad/s.
        for n in 0..60 {
            let yaw = 2.0 * DT * n as f32;
            let frame = Frame {
                dt: DT,
                root: Transform::from_xyz(0.0, 0.2, 0.0).with_rotation(Quat::from_rotation_y(yaw)),
                velocity: Quat::from_rotation_y(yaw) * Vec3::NEG_Z * 2.0,
                state: MoveState::Trot,
                crouch: 0.0,
            };
            pelvis = gait.advance(&t, &frame, |_| Some(0.0))["pelvis"];
        }
        // Left is -X: the body shifts and rolls that way, by about atan(v·ω/g) = 22°.
        assert!(pelvis.translation.x < -0.05, "{}", pelvis.translation);
        let roll = pelvis.rotation.to_euler(EulerRot::ZXY).0.to_degrees();
        assert!((roll - 22.2).abs() < 2.0, "lean {roll}°");
    }

    #[test]
    fn gaits_blend_over_time() {
        let t = GaitTuning::default();
        let mut gait = GaitState::default();
        let frame = |state| Frame {
            dt: DT,
            root: Transform::from_xyz(0.0, 0.2, 0.0),
            velocity: Vec3::NEG_Z * 1.0,
            state,
            crouch: 0.0,
        };
        for _ in 0..30 {
            gait.advance(&t, &frame(MoveState::Walk), |_| Some(0.0));
        }
        gait.advance(&t, &frame(MoveState::Trot), |_| Some(0.0));
        assert!(
            gait.weights[TROT] > 0.0 && gait.weights[TROT] < 0.2,
            "{:?}",
            gait.weights
        );
        for _ in 0..30 {
            gait.advance(&t, &frame(MoveState::Trot), |_| Some(0.0));
        }
        assert_eq!(gait.weights[TROT], 1.0);
    }

    #[test]
    fn tuning_file_matches_defaults() {
        let text = include_str!("../../assets/tuning/gait.ron");
        let file: GaitTuning = ron::from_str(text).unwrap();
        assert_eq!(file, GaitTuning::default());
    }

    #[test]
    fn scenes_snap_one_stride() {
        let t = GaitTuning::default();
        for scene in gait_scenes() {
            let snaps = stride_snaps(&t, &scene);
            assert!(snaps.len() >= 8, "{}: {snaps:?}", scene.name);
            let period = 1.0
                / t.stride_frequency(scene.speed_mps, if scene.input.prowl { 1.0 } else { 0.0 });
            let span = snaps.last().unwrap() - snaps[0];
            assert!(
                (span - period).abs() < 1.0 / CAPTURE_HZ as f32,
                "{}",
                scene.name
            );
        }
    }
}
