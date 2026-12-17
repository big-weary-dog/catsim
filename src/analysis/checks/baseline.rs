//! Every `a-*` scene's metrics, stored: `a_metrics_match_the_baseline` fails when any id, value, band or
//! pass of any scene (run as captured) differs from `baseline.json`. The physcat prototype keeps these
//! identical (docs/design/physcat-prototype.md); a change that means to move them rewrites the file
//! with `cargo test write_a_baseline -- --ignored` and says why in its PR.

use serde::{Deserialize, Serialize};

use super::super::metrics::Status;
use super::{ALL, Rate, scored};

const FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/analysis/checks/baseline.json"
);

/// One scored metric of one scene. Numbers are stored as Rust prints them (shortest round-trip, `NaN`,
/// `inf`), so equal text is equal bits and NaN matches NaN.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Row {
    scene: String,
    id: String,
    value: String,
    min: String,
    max: String,
    unit: String,
    pass: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    status: Option<String>,
}

fn rows() -> Vec<Row> {
    ALL.iter()
        .flat_map(|scene| {
            scored(scene, Rate::Capture).iter().map(|m| Row {
                scene: (*scene).into(),
                id: m.id.clone(),
                value: format!("{:?}", m.value),
                min: format!("{:?}", m.min),
                max: format!("{:?}", m.max),
                unit: m.unit.into(),
                pass: m.pass,
                status: (m.status == Status::OutsideSourcedSpeedSpan)
                    .then(|| m.status.label().into()),
            })
        })
        .collect()
}

#[test]
fn a_metrics_match_the_baseline() {
    let text = std::fs::read_to_string(FILE).expect("the baseline is stored");
    let stored: Vec<Row> = serde_json::from_str(&text).expect("the baseline parses");
    let now = rows();
    assert_eq!(stored.len(), now.len(), "metric count changed");
    let changed: Vec<String> = stored
        .iter()
        .zip(&now)
        .filter(|(a, b)| a != b)
        .map(|(a, b)| format!("{} {}: {a:?} -> {b:?}", a.scene, a.id))
        .collect();
    assert!(
        changed.is_empty(),
        "metrics changed:\n{}",
        changed.join("\n")
    );
}

#[test]
#[ignore = "rewrites the stored baseline"]
fn write_a_baseline() {
    let text = serde_json::to_string_pretty(&rows()).expect("rows serialise");
    std::fs::write(FILE, text + "\n").expect("the baseline is written");
}
