//! Checks assets/reference/cat-gait-angles.json: its shape, and that its generator reproduces it.

use serde_json::Value;

const JSON: &str = include_str!("../assets/reference/cat-gait-angles.json");
const POINTS: usize = 51;
const JOINTS: [&str; 12] = [
    "scapula",
    "shoulder",
    "elbow",
    "carpus",
    "mcp",
    "hip",
    "knee",
    "ankle",
    "mtp",
    "trunk_pitch",
    "trunk_roll",
    "head_pitch",
];

fn numbers(v: &Value, what: &str) -> Vec<f64> {
    let a = v
        .as_array()
        .unwrap_or_else(|| panic!("{what} is not an array"));
    assert_eq!(a.len(), POINTS, "{what} has {} points", a.len());
    a.iter()
        .map(|x| {
            x.as_f64()
                .unwrap_or_else(|| panic!("{what} holds a non-number"))
        })
        .collect()
}

#[test]
fn every_curve_is_banded_cited_and_closed() {
    let doc: Value = serde_json::from_str(JSON).expect("cat-gait-angles.json parses");
    let sources = doc["sources"].as_object().expect("sources table");
    for gait in ["walk", "trot"] {
        let joints = &doc["gaits"][gait]["joints"];
        for joint in JOINTS {
            let e = &joints[joint];
            let what = format!("{gait}.{joint}");
            assert!(
                ["M", "D", "E"].contains(&e["conf"].as_str().unwrap_or("")),
                "{what}: conf must be M, D or E"
            );
            assert!(
                e["method"].as_str().is_some_and(|m| !m.is_empty()),
                "{what}: method missing"
            );
            for s in e["src"].as_array().expect("src list") {
                let s = s.as_str().expect("src name");
                assert!(sources.contains_key(s), "{what}: source {s} not cited");
            }
            let mean = numbers(&e["mean"], &format!("{what}.mean"));
            let lo = numbers(&e["lo"], &format!("{what}.lo"));
            let hi = numbers(&e["hi"], &format!("{what}.hi"));
            for i in 0..POINTS {
                assert!(
                    lo[i] <= mean[i] && mean[i] <= hi[i],
                    "{what}: point {i} has lo {} mean {} hi {}",
                    lo[i],
                    mean[i],
                    hi[i]
                );
            }
            // Phase 0 and phase 1 are both touchdown, so a cycle must close.
            assert!(
                (mean[0] - mean[POINTS - 1]).abs() < 0.2,
                "{what}: stride does not close"
            );
        }
    }
}

#[test]
fn generator_reproduces_checked_in_json() {
    let generator = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("docs/reference/gait-angles/gait-angles-gen.py");
    let out = std::env::temp_dir().join(format!(
        "catsim-gait-angles-gen-{}.json",
        std::process::id()
    ));
    let output = match std::process::Command::new("python3")
        .arg("-I")
        .arg(&generator)
        .arg(&out)
        .output()
    {
        Ok(output) => output,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "SKIP generator_reproduces_checked_in_json: python3 not found on PATH; \
                 cannot verify {} reproduces assets/reference/cat-gait-angles.json",
                generator.display()
            );
            return;
        }
        Err(e) => panic!("failed to run python3 {}: {e}", generator.display()),
    };
    assert!(
        output.status.success(),
        "gait-angles-gen.py failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let generated = std::fs::read_to_string(&out).expect("read generated cat-gait-angles.json");
    let _ = std::fs::remove_file(&out);
    if generated != JSON {
        let diff = generated
            .lines()
            .zip(JSON.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b)
            .map(|(i, (a, b))| format!("line {}:\n  generated: {a}\n  checked-in: {b}", i + 1))
            .unwrap_or_else(|| {
                format!(
                    "length differs: generated {} bytes vs checked-in {} bytes",
                    generated.len(),
                    JSON.len()
                )
            });
        panic!(
            "assets/reference/cat-gait-angles.json is out of date with gait-angles-gen.py; \
             rerun it. First difference at {diff}"
        );
    }
}
