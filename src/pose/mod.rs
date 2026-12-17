//! Procedural pose: after physics has moved the cat, one solve (`solve.rs`, in `PoseSet`) builds the
//! whole pose and writes every bone once. The gait gives the locomotion base; the tail, the air shapes,
//! righting and touch-down, and the climb are weighted sources over it; the pelvis, the paws' IK and the
//! range-of-motion clamp come after them. Each source is its own file, with a plugin for its state,
//! tuning and scenes, all registered here; `math.rs` has the helpers they share.
//!
//! The set runs in `PostUpdate`: after the frame's physics steps (avian runs in `FixedPostUpdate`, which
//! comes earlier in the frame) and Bevy's animation clips, and before transform propagation, so the bones
//! written here are what renders this frame.

mod air;
mod climb;
mod gait;
mod landing;
pub(crate) mod math;
mod solve;
mod spine;
mod tail;

use bevy::app::AnimationSystems;
use bevy::prelude::*;
use bevy::transform::TransformSystems;

/// The pose solve's set. Other plugins order their bone writes against it.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoseSet;

pub struct PosePlugin;

impl Plugin for PosePlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            PostUpdate,
            PoseSet
                .after(AnimationSystems)
                .before(TransformSystems::Propagate),
        )
        .add_systems(PostUpdate, solve::solve_pose.in_set(PoseSet))
        .add_plugins((
            gait::GaitPosePlugin,
            tail::TailPosePlugin,
            air::AirPosePlugin,
            landing::LandingPosePlugin,
            climb::ClimbPosePlugin,
        ));
    }
}
