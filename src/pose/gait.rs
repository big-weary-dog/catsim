//! Leg and spine pose for the ground gaits: the solve's locomotion base (`solve.rs`).
//!
//! A stride clock runs at the stride frequency of `docs/design/cat-motion.md` § 1 (`λ = c·h·Fr^0.3`,
//! frequency `v / λ`; `c` is tuned to the study's strides at this cat's withers height), with the swing time held nearly fixed so the stance shrinks as speed rises. Each leg
//! touches down at its own fraction of the stride: a lateral-sequence walk (also the prowl), diagonal
//! pairs in the trot, and in the gallop a half-bound that turns into a rotary gallop as speed rises. Gait
//! weights ease from one gait to the next, so the footfall pattern, paw lift, spine flex and bob blend.
//!
//! A paw in stance stays on its world point on the ground. A paw in swing arcs to where its hip or shoulder
//! will be at touch-down, half a stance ahead. The solve puts the legs on the paws with two-bone IK.
//!
//! The body drops into the prowl crouch with `Movement::crouch`, flexes and extends its spine once per
//! gallop stride, leans into turns by `atan(v·ω/g)` and bends sideways with the turn rate. The head stays
//! level and looks into the turn. Knobs are in `GaitTuning` (`assets/tuning/gait.ron`).
//!
//! The capture scenes `gait-walk`, `gait-trot`, `gait-gallop` and `gait-prowl` run in an empty lane at
//! z = -40.

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use avian3d::prelude::*;
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use super::math::{angle_diff, ease, smoothstep, step_toward};
use super::solve::{Body, LEGS, Locomotion, Paw, SourcePose, pelvis, rest_local, root_of};
use super::spine;
use crate::capture::{AddCaptureScene, CAPTURE_HZ, CaptureScene, ScriptedInput};
use crate::cat::skeleton::{CatBones, SPINE, rest_root_space, scapula_slid};
use crate::movement::{CatBody, MoveState, Movement};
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
    /// How far the shoulder blades slide up the ribs, above the back, in the prowl, m.
    pub prowl_scapula_rise_m: f32,
    /// Smoothing of the ground height under the body.
    pub ground_smooth_s: f32,
    /// Furthest a planted paw may stay from under its hip or shoulder before it slides, m.
    pub max_plant_reach_m: f32,
}

impl Default for GaitTuning {
    fn default() -> Self {
        Self {
            stride_coeff: 2.2,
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
            walk_lift_m: 0.035,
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
            walk_drop_m: 0.03,
            trot_drop_m: 0.045,
            gallop_drop_m: 0.055,
            lean_max_deg: 40.0,
            turn_smooth_s: 0.1,
            bend_deg_per_radps: 10.0,
            bend_max_deg: 40.0,
            prowl_height_ratio: 0.56,
            prowl_neck_deg: -25.0,
            prowl_scapula_rise_m: 0.02,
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

impl GaitTuning {
    /// Stride length at `speed`, m; `prowl` (0–1) blends in the prowl's longer stride. The leg height `h`
    /// in the formula is the body's standing height.
    pub fn stride_length(&self, body: &CatBody, speed: f32, prowl: f32) -> f32 {
        let h = body.standing_m;
        let froude = speed * speed / (GRAVITY * h);
        let scale = 1.0.lerp(self.prowl_stride_scale, prowl);
        scale * self.stride_coeff * h * froude.powf(0.3)
    }

    /// Strides per second at `speed`.
    pub fn stride_frequency(&self, body: &CatBody, speed: f32, prowl: f32) -> f32 {
        let stride = self.stride_length(body, speed, prowl);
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
        let rotary = smoothstep(0.0, 1.0, (speed - self.half_bound_until_mps) / span);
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
pub(super) struct Frame {
    dt: f32,
    /// The `Cat` root's world transform (yaw only): the ground point under the cat.
    root: Transform,
    body: CatBody,
    velocity: Vec3,
    state: MoveState,
    crouch: f32,
}

impl Frame {
    pub(super) fn new(time: &Time, root: &Transform, body: &CatBody, movement: &Movement) -> Self {
        Self {
            dt: time.delta_secs(),
            root: *root,
            body: *body,
            velocity: movement.velocity,
            state: movement.state,
            crouch: movement.crouch,
        }
    }
}

/// The ground height under a world (x, z), cast down from above `root`, ignoring the cat itself.
pub(super) fn ground_probe(
    spatial: &SpatialQuery,
    cat: Entity,
    root: &Transform,
) -> impl Fn(Vec2) -> Option<f32> {
    let filter = SpatialQueryFilter::from_excluded_entities([cat]);
    let top = root.translation.y + PROBE_ABOVE_M;
    let reach = PROBE_ABOVE_M + PROBE_RANGE_M;
    move |xz: Vec2| {
        spatial
            .cast_ray(
                Vec3::new(xz.x, top, xz.y),
                Dir3::NEG_Y,
                reach,
                true,
                &filter,
            )
            .map(|hit| top - hit.distance)
    }
}

impl GaitState {
    /// Advances the stride by one frame and returns the locomotion pose for the solve. `ground` gives the
    /// ground height under a world (x, z), if any.
    pub(super) fn advance(
        &mut self,
        t: &GaitTuning,
        frame: &Frame,
        ground: impl Fn(Vec2) -> Option<f32>,
    ) -> Locomotion {
        let dt = frame.dt.max(0.0);
        let root = frame.root;
        let velocity = frame.velocity.with_y(0.0);
        let speed = velocity.length();
        // A touch-down is on its feet: the paws stay on the ground while the body sinks over them.
        let grounded = frame.state.is_grounded_gait() || frame.state == MoveState::Land;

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

        let stride = t.stride_length(&frame.body, speed, w[PROWL]);
        let frequency = t.stride_frequency(&frame.body, speed, w[PROWL]);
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

        // Ground under the body (the root, on the ground when standing); in the air the legs hang at
        // standing length.
        let floating = root.translation.y;
        let under = ground(root.translation.xz())
            .filter(|y| grounded && root.translation.y - y < PROBE_RANGE_M)
            .unwrap_or(floating);
        // Smoothed over steps on the ground. In the air it follows the body, or a fall leaves it behind,
        // and it jumps with a body moved further than a step.
        let ground_y = match self.ground_y {
            Some(y) if grounded && (under - y).abs() < PROBE_RANGE_M => {
                y + (under - y) * ease(dt, t.ground_smooth_s)
            }
            _ => under,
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

        let body = Body {
            ground: ground_y - root.translation.y,
            height: rest_local("pelvis").translation.y * 1.0.lerp(t.prowl_height_ratio, crouch)
                + bob
                - drop,
            lean,
            pitch: flex / 2.0,
        };
        // The pelvis is the solve's; it is here to keep the head level over it.
        let mut locals: HashMap<&'static str, Transform> = HashMap::new();
        locals.insert("pelvis", pelvis(&body));
        let yaws = spine::distribute_yaw(&SPINE, bend);
        let pitches = spine::distribute_pitch(&SPINE, -flex);
        let trunk_tilt = Quat::from_rotation_z(body.lean) * Quat::from_rotation_x(body.pitch);
        for ((name, yaw), (_, pitch)) in yaws.into_iter().zip(pitches) {
            let rest = rest_local(name);
            // Bend laterally about the root's vertical axis (transformed into each leaned bone's
            // rest frame) so banked turns stay level rather than pitching the chest downward.
            let local_up = (trunk_tilt * self.rest[name].rotation).inverse() * Vec3::Y;
            let bent = Quat::from_axis_angle(local_up, yaw) * Quat::from_rotation_x(pitch);
            locals.insert(name, rest.with_rotation(rest.rotation * bent));
        }
        // In the prowl, lower the neck across the cervicothoracic junction and cervical spine
        // (`thoracic_4`, `chest`, `neck_1`, `neck_2`, spanning T5-C1; Graf et al. 1995 [M] notes
        // head raise/lower happens mainly at the cervicothoracic and atlanto-occipital junctions,
        // and Macpherson & Ye 1998 [M] places peak sagittal ROM at C7-T3).
        let prowl_pitch = t.prowl_neck_deg.to_radians() * crouch;
        if prowl_pitch.abs() > 1e-6 {
            for (name, pitch) in spine::distribute_pitch(&spine::PROWL_NECK, prowl_pitch) {
                let current = locals
                    .get(name)
                    .copied()
                    .unwrap_or_else(|| rest_local(name));
                locals.insert(
                    name,
                    current.with_rotation(current.rotation * Quat::from_rotation_x(pitch)),
                );
            }
        }
        let chest = root_of(&locals, "chest");
        // Counter-roll and counter-pitch chest motion (excluding prowl neck reach) smoothly across
        // neck_1, neck_2 (C1-C2 atlanto-axial takes the largest roll share) and head.
        let mut uncomp_head = chest.rotation;
        for name in spine::NECK_HEAD {
            let rot = locals
                .get(name)
                .map_or_else(|| rest_local(name).rotation, |t| t.rotation);
            uncomp_head *= rot;
        }
        let target_head = Quat::from_rotation_y(bend) * self.rest["head"].rotation;
        let delta_root = target_head * uncomp_head.inverse();
        // When prowling, keep the neck lowered and level the head at the atlanto-occipital joint
        // (`head`, ±48.5° [M, Graf1995]); otherwise distribute roll, pitch and yaw across neck+head.
        if prowl_pitch.abs() > 1e-6 {
            let (dyaw, _dpitch, droll) = delta_root.to_euler(EulerRot::YXZ);
            let level_no_pitch = Quat::from_euler(EulerRot::YXZ, dyaw, 0.0, droll);
            spine::distribute_root_rotation(
                &mut locals,
                chest.rotation,
                &spine::NECK_HEAD,
                level_no_pitch,
            );
            let neck_2 = root_of(&locals, "neck_2");
            locals.insert(
                "head",
                rest_local("head")
                    .with_rotation((neck_2.rotation.inverse() * target_head).normalize()),
            );
        } else {
            spine::distribute_root_rotation(
                &mut locals,
                chest.rotation,
                &spine::NECK_HEAD,
                delta_root,
            );
        }

        // Paws.
        let heading = velocity
            .try_normalize()
            .unwrap_or_else(|| root.forward().as_vec3());
        let half_stance = duty * stride / 2.0;
        let mut paws = [(Vec3::ZERO, 0.0, false); 4];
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
                foot.at = foot.liftoff.lerp(land, smoothstep(0.0, 1.0, s)) + Vec3::Y * lift * arc;
                curl = t.paw_curl_deg.to_radians() * arc;
            }
            paws[i] = (
                neutral.lerp(foot.at, moving),
                curl * moving,
                foot.planted.is_some(),
            );
        }

        // Legs: shoulder blade swing, and how far the hock or wrist tilts to reach the paw.
        let to_root = |world: Vec3| root.rotation.inverse() * (world - root.translation);
        let reach = half_stance.max(0.05);
        let mut targets = [Paw::default(); 4];
        for ((leg, (paw_world, curl, planted)), target) in LEGS.iter().zip(paws).zip(&mut targets) {
            let at = to_root(paw_world);
            // How far behind (positive) or ahead of its hip or shoulder the paw is, -1 to 1.
            let behind = ((at.z - self.rest[leg.paw].translation.z) / reach).clamp(-1.0, 1.0);
            if let Some(scapula) = leg.scapula {
                let mut blade = rest_local(scapula);
                blade.translation = scapula_slid(scapula, t.prowl_scapula_rise_m * crouch);
                let swing = -behind
                    * t.scapula_swing_deg
                        .lerp(t.prowl_scapula_swing_deg, w[PROWL])
                        .to_radians();
                blade.rotation *= Quat::from_rotation_x(swing);
                locals.insert(scapula, blade);
            }
            let floor = ground(paw_world.xz())
                .map(|y| to_root(paw_world.with_y(y + self.rest[leg.paw].translation.y)).y);
            *target = Paw {
                at,
                tilt: curl + behind * t.stance_tilt_deg.to_radians(),
                curl,
                planted,
                floor,
            };
        }
        locals.remove("pelvis");
        let base = SourcePose {
            rotations: locals.iter().map(|(n, l)| (*n, l.rotation)).collect(),
            translations: locals.iter().map(|(n, l)| (*n, l.translation)).collect(),
            weight: 1.0,
            ..default()
        };
        Locomotion {
            base,
            body,
            paws: targets,
        }
    }
}

/// Where the gait scenes run: an empty strip of ground along +X at this z.
const LANE_Z: f32 = -40.0;
const LANE_START_X: f32 = -45.0;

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
    let period = 1.0 / tuning.stride_frequency(&CatBody::default(), scene.speed_mps, prowl);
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
        app.add_observer(add_gait_state);
        let tuning = app.world().resource::<GaitTuning>().clone();
        for scene in gait_scenes() {
            // Facing +X, along the lane.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::solve::solve;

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
        let b = CatBody::default();
        // § 1: 0.32 m at 0.6 m/s, 0.56 m at 1.5, 0.93 m at 3.5.
        for (speed, stride, hz) in [(0.6, 0.32, 1.9), (1.5, 0.56, 2.7), (3.5, 0.93, 3.8)] {
            assert!(
                (t.stride_length(&b, speed, 0.0) - stride).abs() < 0.015,
                "{speed}"
            );
            assert!(
                (t.stride_frequency(&b, speed, 0.0) - hz).abs() < 0.1,
                "{speed}"
            );
        }
        // Duty factors: walk ≈ 0.65, trot ≈ 0.5, gallop ≈ 0.35, prowl 0.8.
        let duty = |speed: f32, prowl: f32| t.duty(t.stride_frequency(&b, speed, prowl), prowl);
        assert!((duty(0.6, 0.0) - 0.65).abs() < 0.03);
        assert!((duty(1.5, 0.0) - 0.5).abs() < 0.03);
        assert!((duty(3.5, 0.0) - 0.33).abs() < 0.03);
        assert!(duty(0.25, 1.0) >= 0.8);
        assert_eq!(t.stride_frequency(&b, 0.0, 0.0), 0.0);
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
            let root = Transform::from_xyz(0.0, 0.0, -speed * DT * n as f32);
            let frame = Frame {
                dt: DT,
                root,
                body: CatBody::default(),
                velocity: Vec3::NEG_Z * speed,
                state,
                crouch,
            };
            let locals = solve(&gait.advance(t, &frame, |_| Some(0.0)), &[]);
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
                root: Transform::from_rotation(Quat::from_rotation_y(yaw)),
                body: CatBody::default(),
                velocity: Quat::from_rotation_y(yaw) * Vec3::NEG_Z * 2.0,
                state: MoveState::Trot,
                crouch: 0.0,
            };
            pelvis = solve(&gait.advance(&t, &frame, |_| Some(0.0)), &[])["pelvis"];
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
            root: Transform::IDENTITY,
            body: CatBody::default(),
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
            let prowl = if scene.input.prowl { 1.0 } else { 0.0 };
            let period = 1.0 / t.stride_frequency(&CatBody::default(), scene.speed_mps, prowl);
            let span = snaps.last().unwrap() - snaps[0];
            assert!(
                (span - period).abs() < 1.0 / CAPTURE_HZ as f32,
                "{}",
                scene.name
            );
        }
    }
}
