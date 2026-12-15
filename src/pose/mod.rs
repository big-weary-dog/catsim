//! Procedural pose: after physics has moved the cat, write the skeleton's bone transforms in a fixed
//! order, each layer refining the last: `Gait` (legs and spine), `Tail`, `Air` (righting and tuck),
//! `Landing` (absorb). Each layer is its own file and plugin, all registered here.
//!
//! The sets run in `PostUpdate`: after the frame's physics steps (avian runs in `FixedPostUpdate`, which
//! comes earlier in the frame) and Bevy's animation clips, and before transform propagation, so the bones
//! written here are what renders this frame.

mod air;
mod gait;
mod landing;
mod tail;

use bevy::app::AnimationSystems;
use bevy::prelude::*;
use bevy::transform::TransformSystems;

/// Ordered pose layers; each writes bone `Transform`s of the cat skeleton.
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
        .add_plugins((
            gait::GaitPosePlugin,
            tail::TailPosePlugin,
            air::AirPosePlugin,
            landing::LandingPosePlugin,
        ));
    }
}
