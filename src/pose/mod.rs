//! Procedural pose: after physics has moved the cat, one solve (`solve.rs`, in `PoseSet::Gait`) builds
//! the whole pose from the gait and tail sources and writes every bone. The `Air` (coil, stretch, tuck,
//! reach) and `Landing` (righting and absorb) layers still refine it after, in that order. Each source
//! and layer is its own file and plugin, all registered here; `math.rs` has the helpers they share.
//!
//! The sets run in `PostUpdate`: after the frame's physics steps (avian runs in `FixedPostUpdate`, which
//! comes earlier in the frame) and Bevy's animation clips, and before transform propagation, so the bones
//! written here are what renders this frame.

mod air;
mod gait;
mod landing;
mod math;
mod solve;
mod tail;

use bevy::app::AnimationSystems;
use bevy::prelude::*;
use bevy::transform::TransformSystems;

/// Ordered pose sets: `Gait` holds the solve, `Tail` is empty, `Air` and `Landing` write bone `Transform`s
/// over it. Other plugins order their pose writes against these.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoseSet {
    Gait,
    Tail,
    Air,
    Landing,
}

pub struct PosePlugin;

impl Plugin for PosePlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            PostUpdate,
            (PoseSet::Gait, PoseSet::Tail, PoseSet::Air, PoseSet::Landing)
                .chain()
                .after(AnimationSystems)
                .before(TransformSystems::Propagate),
        )
        .add_systems(PostUpdate, solve::solve_pose.in_set(PoseSet::Gait))
        .add_plugins((
            gait::GaitPosePlugin,
            tail::TailPosePlugin,
            air::AirPosePlugin,
            landing::LandingPosePlugin,
        ));
    }
}
