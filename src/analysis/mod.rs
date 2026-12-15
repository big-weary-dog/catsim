//! Analysis: turns a telemetry run (`crate::telemetry`) into numbers scored against
//! `assets/reference/cat-reference.json` (`crate::reference`).
//!
//! - `metrics`: `score(scene, telemetry)`, every reference check, audit invariant and walk joint-curve
//!   error measurable from that scene, each with its band and pass/fail.
//! - `sheet`: the per-move sheets drawn from those numbers.
//! - `checks`: the invariants as `cargo test` checks over telemetry runs.
//! - `run`: scoring a capture run's telemetry files.

#[cfg(test)]
mod checks;
#[allow(dead_code, reason = "read by the sheet, checks and run tasks")]
pub mod metrics;
mod run;
pub mod sheet;

use bevy::prelude::*;

pub struct AnalysisPlugin;

impl Plugin for AnalysisPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(sheet::SheetPlugin);
    }
}
