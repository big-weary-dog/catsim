//! The plant seam: what a physcat body needs of a physics engine. `Plant` gives the bodies' states, the
//! paws' loads and the ground under a point; the game's physcat body (`Live`), the learned walk and the
//! trainer's exam step a `Plant` and nothing else. The one engine is `AbaCat` (`aba::harness`): the
//! reduced-coordinate solver (`aba/REPORT.md`).

use std::cell::RefCell;
use std::rc::Rc;

use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;
use avian3d::prelude::Friction;

use super::aba::model::d3;
use super::aba::world::Obstacle;
use super::body::SegmentState;
use super::muscle::Command;
use super::{FRICTION, GROUND_WIDTH_M, GROUND_X};
use crate::telemetry::record::{Bones, GroundProbe};


/// What the harness needs of a physics engine. Bodies are indexed as the engine's cat orders them
/// (`BODY`'s segments for physcat's cat); every call between two `step`s acts on the next one.
pub trait Plant {
    /// Every body's state: its origin, rotation, centre-of-mass velocity and angular velocity.
    fn states(&mut self) -> Vec<SegmentState>;
    /// The hinge laws for the next step, by body (`None`: the hinge is free).
    fn drive(&mut self, commands: &[Option<Command>]);
    /// A velocity change of each of `bodies`' centres of mass.
    fn push(&mut self, bodies: &[usize], dv: Vec3);
    /// A pure torque impulse (N·m·s, world) applied across `bodies` over the next step, through the plant's
    /// external-force path.
    fn torque_impulse(&mut self, _bodies: &[usize], _impulse: Vec3) {}
    /// The asked speed (m/s) and heading (rad, 0 faces -Z, turning towards -X) for the next steps. Plants that
    /// have a controller of their own take it from the harness; this is for the ones that don't.
    fn set_intent(&mut self, _speed: f32, _heading: f32) {}
    /// A steady force through `body`'s centre of mass, until set again, N.
    fn set_force(&mut self, body: usize, force: Vec3);
    /// The skeleton's bone transforms in body world space when the plant has more links than `BODY`
    /// (e.g. the 31-body cat). `None` means the caller derives bones from `states()` via `BODY`.
    fn bones(&mut self) -> Option<Bones> {
        None
    }
    /// The velocity of the first box of the layout (the platform), until set again.
    fn set_platform_velocity(&mut self, v: Vec3);
    /// One physics step of `1 / PHYSICS_HZ`.
    fn step(&mut self);
    /// Over the last step, each paw's normal load per body weight and the ground's mean force on it, N.
    fn paws(&self) -> ([f32; 4], [Vec3; 4]);
    /// Calls `f` with the ground under a point, as the engine finds it.
    fn ground(&mut self, f: &mut dyn FnMut(&dyn GroundProbe));
    /// The deepest any shape has sunk into the world over the last step, m, where the engine measures it.
    fn max_penetration(&self) -> Option<f32>;
}

/// A `GroundProbe` behind a reference, for `Record::from_bones`.
pub struct Probe<'a>(pub &'a dyn GroundProbe);

impl GroundProbe for Probe<'_> {
    fn height_above(&self, at: Vec3) -> Option<f32> {
        self.0.height_above(at)
    }
}

/// The ground's thickness, m.
const GROUND_DEPTH_M: f32 = 1.0;

/// The harness's ground (design §6): a box from `GROUND_X`, `GROUND_WIDTH_M` wide, its top at y = 0, with
/// physcat's friction.
pub fn ground() -> Obstacle {
    let (a, b) = (f64::from(GROUND_X.0), f64::from(GROUND_X.1));
    Obstacle::cuboid(
        DVec3::new((a + b) / 2.0, -f64::from(GROUND_DEPTH_M) / 2.0, 0.0),
        DVec3::new(b - a, f64::from(GROUND_DEPTH_M), f64::from(GROUND_WIDTH_M)),
        DQuat::IDENTITY,
    )
    .with_friction(Friction::new(FRICTION))
}

/// Where a run stands: the boxes (the first is the platform the scene's translations move), the cat's
/// spawn offset, and the height its paws start over.
#[derive(Debug, Clone)]
pub struct Layout {
    pub boxes: Vec<Obstacle>,
    pub offset: Vec3,
    pub floor: f32,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            boxes: vec![ground()],
            offset: Vec3::ZERO,
            floor: 0.0,
        }
    }
}

/// The ground under a point among boxes: the highest top below it (within 0.5 m above).
pub struct BoxGround<'a>(pub &'a [Obstacle]);

impl GroundProbe for BoxGround<'_> {
    fn height_above(&self, at: Vec3) -> Option<f32> {
        let p = d3(at);
        self.0
            .iter()
            .filter_map(|o| o.top_below(p, 0.5))
            .filter(|top| *top <= p.y + 0.5)
            .reduce(f64::max)
            .map(|top| (p.y - top) as f32)
    }
}

/// An obstacle list waiting to replace a `Live` body's, before its next step.
#[derive(Clone, Default)]
pub struct NextLevel(Rc<RefCell<Option<Vec<Obstacle>>>>);

impl NextLevel {
    pub fn take(&self) -> Option<Vec<Obstacle>> {
        self.0.borrow_mut().take()
    }

    pub fn set(&self, obstacles: Vec<Obstacle>) {
        *self.0.borrow_mut() = Some(obstacles);
    }
}
