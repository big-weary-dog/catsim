//! Every metric from `metrics::score` as a `cargo test` check over in-process scene runs (`run`): one
//! `#[test]` per metric id, passing when the id is in band in every scene it lists. One file per area.
//!
//! A check today's cat fails is `#[ignore]`d with its baseline and target; turn it on by deleting the
//! ignore once the cat meets it. `every_metric_is_checked` fails when `score` grows an id with no check,
//! and `baseline` fails when any scene's metrics differ from the stored ones.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Mutex, OnceLock};

use super::metrics::{self, Metric, Status};
use super::run::{RunOpts, cached};
use crate::telemetry::scenes::lab_scenes;

mod baseline;
mod body;
mod camera;
mod gait;
mod jump;
mod pose;
mod proportions;

/// Every lab scene.
pub(super) const ALL: &[&str] = &[
    "a-walk",
    "a-trot",
    "a-gallop",
    "a-prowl",
    "a-charge",
    "a-jump-ledge",
    "a-jump-long",
    "a-drop-05",
    "a-drop-10",
    "a-righting",
    "a-strafe",
    "a-turn-walk",
    "a-turn-trot",
    "a-turn-gallop",
    "a-camera-walls",
];

/// Game time a scene runs past its last snap or view, s, so a landing or a stop settles.
const TAIL_S: f32 = 1.0;
/// Render and fixed rates of a `Rate::Split` run, as in play where they differ.
const SPLIT_RENDER_HZ: f32 = 144.0;
const SPLIT_FIXED_HZ: f32 = 64.0;

/// The rates a check's scenes run at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Rate {
    /// One fixed step per frame at `CAPTURE_HZ`, as capture runs scenes.
    Capture,
    /// Frames at `SPLIT_RENDER_HZ`, physics at `SPLIT_FIXED_HZ`.
    Split,
}

/// How `scene` is run at `rate`: until `TAIL_S` after its last snap or view.
pub(super) fn opts(scene: &str, rate: Rate) -> RunOpts {
    let scene = lab_scenes()
        .into_iter()
        .find(|s| s.name == scene)
        .unwrap_or_else(|| panic!("no lab scene `{scene}`"));
    let last = scene
        .snaps
        .iter()
        .chain(scene.views.iter().map(|v| &v.at))
        .fold(0.0_f32, |a, b| a.max(*b));
    let seconds = last + TAIL_S;
    match rate {
        Rate::Capture => RunOpts::capture(seconds),
        Rate::Split => RunOpts {
            render_hz: SPLIT_RENDER_HZ,
            fixed_hz: SPLIT_FIXED_HZ,
            seconds,
        },
    }
}

/// `metrics::score` of `scene` run at `rate`, scored once per process.
fn scored(scene: &str, rate: Rate) -> &'static [Metric] {
    type Scores = HashMap<(String, Rate), &'static OnceLock<Vec<Metric>>>;
    static SCORES: OnceLock<Mutex<Scores>> = OnceLock::new();
    let cell: &'static OnceLock<Vec<Metric>> = SCORES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry((scene.to_owned(), rate))
        .or_insert_with(|| Box::leak(Box::default()));
    cell.get_or_init(|| metrics::score(scene, cached(scene, opts(scene, rate))))
}

/// Asserts metric `id` is measured and in band in every one of `scenes` run at `rate`.
/// Where a scene's speed falls outside every sourced speed span of `id`, the measurement is
/// reported visibly as outside the sourced speed span rather than counted as a pass or failure.
fn check(id: &str, scenes: &[&str], rate: Rate) {
    let mut band = None;
    let mut fails = Vec::new();
    for scene in scenes {
        let metric = scored(scene, rate)
            .iter()
            .find(|m| m.id == id)
            .unwrap_or_else(|| panic!("`{scene}` does not measure `{id}`"));
        band = Some((metric.min, metric.max, metric.unit));
        match metric.status {
            Status::Pass => {}
            Status::OutsideSourcedSpeedSpan => {
                eprintln!(
                    "{id} ({scene}): {} — measured {:.4} {} ({})",
                    metric.status.label(),
                    metric.value,
                    metric.unit,
                    metric.source
                );
            }
            Status::Fail => {
                fails.push(format!("{scene} {:.4}", metric.value));
            }
        }
    }
    let (min, max, unit) = band.expect("a check lists scenes");
    assert!(
        fails.is_empty(),
        "{id} outside {min} .. {max} {unit}: {}",
        fails.join(", ")
    );
}

/// One `#[test]` per metric: `test_name: "metric_id" in SCENES at Rate;`, attributes (an `#[ignore]`)
/// before it. Also makes `IDS`, the ids the file checks.
macro_rules! checks {
    ($($(#[$attr:meta])* $test:ident: $id:literal in $scenes:expr, at $rate:ident;)*) => {
        #[allow(dead_code, reason = "read by `every_metric_is_checked`")]
        pub(super) const IDS: &[&str] = &[$($id),*];
        $(
            $(#[$attr])*
            #[test]
            fn $test() {
                super::check($id, $scenes, super::Rate::$rate);
            }
        )*
    };
}
use checks;

#[test]
fn all_is_every_lab_scene() {
    let names: Vec<String> = lab_scenes().into_iter().map(|s| s.name).collect();
    assert_eq!(names, ALL);
}

#[test]
fn every_metric_is_checked() {
    let checked: Vec<&str> = [
        body::IDS,
        camera::IDS,
        gait::IDS,
        jump::IDS,
        pose::IDS,
        proportions::IDS,
    ]
    .concat();
    let unique: BTreeSet<&str> = checked.iter().copied().collect();
    assert_eq!(unique.len(), checked.len(), "an id is checked twice");
    let scored: BTreeSet<&str> = ALL
        .iter()
        .flat_map(|scene| scored(scene, Rate::Capture))
        .map(|m| m.id.as_str())
        .collect();
    let missing: Vec<_> = scored.difference(&unique).collect();
    let stale: Vec<_> = unique.difference(&scored).collect();
    assert!(missing.is_empty(), "no check for {missing:?}");
    assert!(stale.is_empty(), "no scene scores {stale:?}");
}

#[test]
fn split_rate_runs_at_its_rates() {
    let t = cached("a-walk", opts("a-walk", Rate::Split));
    assert_eq!((t.render_hz, t.fixed_hz), (SPLIT_RENDER_HZ, SPLIT_FIXED_HZ));
    let frames = t
        .records
        .iter()
        .filter(|r| r.kind == crate::telemetry::RecordKind::Frame)
        .count();
    let want = (opts("a-walk", Rate::Split).seconds * SPLIT_RENDER_HZ).round() as usize;
    assert_eq!(frames, want);
}
