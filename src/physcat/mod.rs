//! physcat: the physical cat prototype (`docs/design/physcat-prototype.md`). A reduced articulated cat
//! (`body`) on muscle-like hinges (`muscle`), stepped by the reduced-coordinate solver (`aba`), and the
//! learned walk that drives its 31-body version (`learn`).
//!
//! `Live` is a `plant::Plant` stepped by its caller, the game's physcat view (`physview`): there is no
//! `Cat`, Tnua, pose solve, camera or renderer in it.

pub mod aba;
pub mod anatomy31;
pub mod body;
pub mod hill;
pub mod learn;
pub mod muscle;
pub mod plant;

use bevy::prelude::*;

use body::{BODY, FRONT, REAR, SegmentState};
use plant::{Layout, NextLevel, Plant};

use crate::analysis::metrics::UPRIGHT_DEG;
use crate::cat::skeleton::rest_root_space;
use crate::telemetry::record::Bones;

/// The physics rate, Hz (design §1: the one owner).
pub const PHYSICS_HZ: f64 = 240.0;
/// The cat starts with its lowest paw this far above the ground, m (design §6).
pub const DROP_M: f32 = 0.02;
/// The ground: a flat cuboid, x from -20 to 480 m, 20 m wide (design §6).
pub const GROUND_X: (f32, f32) = (-20.0, 480.0);
pub const GROUND_WIDTH_M: f32 = 20.0;
/// Paw and ground friction (design §2).
pub const FRICTION: f32 = 1.0;
/// The walking speed the move input asks at full stick, m/s.
pub const WALK_MPS: f32 = 0.6;

/// The asked speed along the heading, and the heading (rad, 0 faces -Z).
#[derive(Debug, Clone, Copy, Default)]
pub struct Intent {
    pub speed: f32,
    pub heading: f32,
}

/// A `Plant` stepped by its caller, one physics step per `step`, for the game's physcat view: the player's
/// intent is the plant's asked speed and heading, and nothing is recorded.
pub struct Live {
    plant: Box<dyn Plant>,
    step: usize,
    fell_at: Option<f32>,
}

impl Live {
    /// The learned walk on the level (`learn::walk::LearnedCat`): the policy drives the 31-body cat, and
    /// `stand`, if given, stops and stands it whenever no speed is asked (`LearnedCat::with_stand`). The
    /// returned `NextLevel` swaps the solver's obstacles for another list before its next step, so the game
    /// can give it only the colliders near the cat.
    pub fn learned(
        policy: learn::walk::Policy,
        stand: Option<learn::walk::Policy>,
        layout: &Layout,
    ) -> Result<(Self, NextLevel), String> {
        let next = NextLevel::default();
        let mut plant =
            learn::walk::LearnedCat::new(policy, layout.floor, layout.boxes.clone(), next.clone())?;
        if let Some(stand) = stand {
            plant = plant.with_stand(stand)?;
        }
        let live = Self {
            plant: Box::new(plant),
            step: 0,
            fell_at: None,
        };
        Ok((live, next))
    }

    /// One physics step towards `intent`.
    pub fn step(&mut self, intent: Intent) {
        self.plant.set_intent(intent.speed, intent.heading);
        self.plant.step();
        self.step += 1;
        if self.fell_at.is_none() {
            let s = self.plant.states();
            let t = self.step as f32 / PHYSICS_HZ as f32;
            if trunk_tilted(&s) || s[REAR].pos.y < -0.5 {
                self.fell_at = Some(t);
            }
        }
    }

    /// A velocity change given to both trunk halves at once.
    pub fn push(&mut self, dv: Vec3) {
        self.plant.push(&[REAR, FRONT], dv);
    }

    /// Every segment's state, by segment index.
    pub fn segments(&mut self) -> Vec<SegmentState> {
        self.plant.states()
    }

    /// When the whole trunk first tipped past `UPRIGHT_DEG`, s.
    pub fn fell_at(&self) -> Option<f32> {
        self.fell_at
    }

    /// The skeleton's bone transforms in body world space when the plant has more links than `BODY`.
    pub fn bones(&mut self) -> Option<Bones> {
        self.plant.bones()
    }
}

/// physcat's cat standing, as the learned walk's game spawns it.
pub struct Standing {
    /// Each segment's origin and rotation.
    pub pose: Vec<(Vec3, Quat)>,
}

/// The cat in its standing posture facing `yaw`, its paws' lowest points on y = `floor`, then lifted so the
/// lowest is `drop_m` above it, and moved by `offset`.
pub fn standing(yaw: f32, drop_m: f32, floor: f32, offset: Vec3) -> Standing {
    let body = &*BODY;
    let turn = Quat::from_rotation_y(yaw);
    let angles = body.standing_angles();
    let bottoms: Vec<f32> = body
        .standing_paws()
        .iter()
        .zip(&body.legs)
        .map(|(c, segs)| {
            c.y - body.segments[*segs.last().expect("a leg")]
                .paw
                .expect("paw")
                .1
        })
        .collect();
    let lowest = bottoms.iter().copied().fold(f32::INFINITY, f32::min);
    let lift = Vec3::Y * (floor + drop_m - lowest) + offset;
    Standing {
        pose: body
            .pose(&angles)
            .into_iter()
            .map(|(at, rot)| (turn * at + lift, turn * rot))
            .collect(),
    }
}

/// Radius of the trunk halves' capsules, m [E]: inside the trunk's skin.
pub const TRUNK_RADIUS_M: f32 = 0.035;

/// The span of a trunk half's capsule, rest root space: pelvis to thoracolumbar, thoracolumbar to chest.
pub fn trunk_span(seg: usize) -> (Vec3, Vec3) {
    let rest = rest_root_space();
    let at = |b: &str| rest[b].translation - Vec3::Y * TRUNK_RADIUS_M;
    if seg == REAR {
        (at("pelvis"), at("thoracolumbar"))
    } else {
        (at("thoracolumbar"), at("chest"))
    }
}

/// The harness's fall rule (design §8, Fall): the mass-weighted mean of the trunk halves' dorsal axes more
/// than `UPRIGHT_DEG` from vertical.
pub fn trunk_tilted(s: &[SegmentState]) -> bool {
    let body = &*BODY;
    let up = [REAR, FRONT]
        .iter()
        .map(|&i| s[i].rot * Vec3::Y * body.segments[i].mass)
        .sum::<Vec3>()
        .normalize_or_zero();
    up.y < UPRIGHT_DEG.to_radians().cos()
}
