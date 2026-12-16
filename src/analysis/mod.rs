//! Analysis: turns a telemetry run (`crate::telemetry`) into numbers scored against
//! `assets/reference/cat-reference.json` (`crate::reference`).
//!
//! - `metrics`: `score(scene, telemetry)`, every reference check, audit invariant and walk joint-curve
//!   error measurable from that scene, each with its band and pass/fail; and, for any recording, stride
//!   gait labels (`label_gaits`), the gait metrics over a window (`score_gait`) and the gait transitions.
//! - `sheet`: the per-move sheets drawn from those numbers.
//! - `checks`: every metric as a `cargo test` check over in-process scene runs.
//! - `run`: runs a lab scene in-process (no window, no GPU) and returns its telemetry.
//! - `shape`: the skin's shape at rest, measured against the reference's `body_shape`.

#[cfg(test)]
mod checks;
#[allow(dead_code, reason = "read by the sheet, checks and run tasks")]
pub mod metrics;
#[cfg(test)]
mod run;
pub mod shape;
pub mod sheet;

use bevy::prelude::*;

pub struct AnalysisPlugin;

impl Plugin for AnalysisPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(sheet::SheetPlugin);
    }
}
