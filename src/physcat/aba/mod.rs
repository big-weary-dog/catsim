//! physcat's reduced-coordinate engine (REPORT.md: the prototype's measurements and the migration plan).
//! `solver` is Featherstone's O(n) articulated-body algorithm (Featherstone 2008, *Rigid Body Dynamics
//! Algorithms*) with a velocity-level contact and limit solve; `model` is the cat it steps (physcat's
//! 18-body `BODY` or the 31-body `anatomy31`); `world` is the obstacles it meets, through avian's
//! narrowphase. Nothing outside tests steps it yet: the plant seam comes separately.
//!
//! Test-only: `harness` drives physcat's own standing controller on it, `avian` is a copy of physcat's
//! avian rig, and `compare` runs both engines on the same scenes and writes the report
//! (`cargo test --release aba::compare -- --ignored`, with `PHYSCAT_ABA_OUT` set).
#![cfg_attr(
    not(test),
    allow(dead_code, reason = "the plant seam will step the solver")
)]

#[cfg(test)]
pub mod avian;
#[cfg(test)]
pub mod compare;
#[cfg(test)]
pub mod harness;
pub mod model;
#[cfg(test)]
mod scenes;
pub mod solver;
pub mod spatial;
pub mod world;
