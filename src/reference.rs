//! Cat anatomy and locomotion reference, embedded from `assets/reference/cat-reference.json`.
//! Dossier and confidence tags ([M]easured, [D]erived, [E]stimated): `docs/reference/`.

use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::OnceLock;

const JSON: &str = include_str!("../assets/reference/cat-reference.json");

static REFERENCE: OnceLock<CatReference> = OnceLock::new();

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct CatReference {
    pub bones: Vec<Bone>,
    pub body_shape: BodyShape,
    pub rest_pose: RestPose,
    pub joint_rom: JointRom,
    pub gaits: Gaits,
    pub jump: Value,
    pub landing: Value,
    pub righting: Value,
    pub turning: Value,
    pub tail: Value,
    pub checks: Vec<Check>,
    #[serde(skip)]
    root: Value,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct Bone {
    pub name: String,
    pub parent: Option<String>,
    pub catsim_from: Option<String>,
    pub catsim_to: Option<String>,
    pub length_m: Option<f64>,
    pub range_m: Option<[f64; 2]>,
    pub ratio_to_shoulder_hip: Option<f64>,
    pub conf: String,
    pub src: Vec<String>,
    pub note: Option<String>,
}

/// The skin's shape at the standing rest pose: ratios and sizes with their bands, and outlines to draw.
#[derive(Debug, Deserialize)]
pub struct BodyShape {
    /// Keyed by measure id, each the id of a test in `analysis::shape`.
    pub measures: BTreeMap<String, ShapeMeasure>,
    pub outlines: Outlines,
    /// What the posed skin must hold to, keyed by measure id (`analysis::shape`).
    pub skin_integrity: SkinIntegrity,
}

/// The bounds of the posed skin: stretch, normal flips, ring crossings and ring collapse.
#[derive(Debug, Deserialize)]
pub struct SkinIntegrity {
    pub measures: BTreeMap<String, ShapeMeasure>,
}

/// One shape measure: what is measured, its typical value and its band.
#[derive(Debug, Deserialize)]
#[allow(
    dead_code,
    reason = "the sheet shows value and range; conf and src document them"
)]
pub struct ShapeMeasure {
    pub metric: String,
    pub value: f64,
    pub range: [f64; 2],
    pub conf: String,
    pub src: Vec<String>,
}

/// Normalised silhouettes as closed polygons: `side` and `top` run from the nose tip (x = 0) to the
/// tail base (x = 1) over head-body length, with y up (side) or left (top); `front` is x left and y up
/// over withers height.
#[derive(Debug, Deserialize)]
pub struct Outlines {
    pub side: Vec<[f64; 2]>,
    pub front: Vec<[f64; 2]>,
    pub top: Vec<[f64; 2]>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct RestPose {
    pub joints_deg: RestJoints,
    pub segment_angles_from_vertical_deg: SegmentAngles,
}

/// A value with its plausible range.
#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct RangedValue {
    pub value: f64,
    pub range: [f64; 2],
    pub conf: String,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct RestJoints {
    pub scapula_spine_from_vertical: RangedValue,
    pub shoulder: RangedValue,
    pub elbow: RangedValue,
    pub carpus: RangedValue,
    pub mcp: RangedValue,
    pub hip: RangedValue,
    pub stifle: RangedValue,
    pub hock: RangedValue,
    pub mtp: RangedValue,
}

/// Segment angles from vertical, keyed by segment name (`humerus`, `radius`, ...).
#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct SegmentAngles {
    pub footfall: BTreeMap<String, f64>,
    pub midstance: BTreeMap<String, f64>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct Rom {
    pub flexion_deg: f64,
    pub extension_deg: f64,
    pub sd: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct JointRom {
    pub shoulder: Rom,
    pub elbow: Rom,
    pub carpus: Rom,
    pub hip: Rom,
    pub stifle: Rom,
    pub tarsus: Rom,
    pub mtp: Rom,
    /// scapula, spine, neck, tail and landmarks, which have no flexion/extension pair.
    #[serde(flatten)]
    pub other: BTreeMap<String, Value>,
}

/// Fraction of the stride cycle at which each paw touches down, LH = 0.
#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct FootfallPhase {
    #[serde(rename = "LH")]
    pub lh: f64,
    #[serde(rename = "RH")]
    pub rh: f64,
    #[serde(rename = "LF")]
    pub lf: f64,
    #[serde(rename = "RF")]
    pub rf: f64,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct Gait {
    pub footfall_phase: FootfallPhase,
    /// Shape differs per gait: a range list, or an object with `range` and extras.
    pub duty_factor: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct WalkDuty {
    pub hind_formula: String,
    pub fore_formula: String,
    pub range: [f64; 2],
}

/// One joint's included angle (degrees) sampled at `pct` of its own limb's stride.
#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct JointCurve {
    pub pct: Vec<f64>,
    pub deg: Vec<f64>,
    pub conf: String,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct JointCurves {
    pub hip: JointCurve,
    pub stifle: JointCurve,
    pub hock: JointCurve,
    pub mtp: JointCurve,
    pub shoulder: JointCurve,
    pub elbow: JointCurve,
    pub carpus: JointCurve,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct Walk {
    pub footfall_phase: FootfallPhase,
    pub duty_factor: WalkDuty,
    pub joint_curves: JointCurves,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks read these fields")]
pub struct Gaits {
    pub walk: Walk,
    pub pace: Gait,
    pub trot: Gait,
    pub half_bound: Gait,
    pub gallop_rotary: Gait,
    pub gallop_transverse: Gait,
    pub crouched_walk_and_stalk: Value,
}

/// A numeric acceptance band for a measurable cat quantity.
#[derive(Debug, Deserialize)]
#[allow(dead_code, reason = "later tasks assert against these bands")]
pub struct Check {
    pub id: String,
    pub metric: String,
    pub min: f64,
    pub max: f64,
    pub src: Vec<String>,
    /// Speed spans (m/s) backed by `src`; empty means the band applies at all speeds.
    #[serde(default)]
    pub speed_spans_mps: Vec<[f64; 2]>,
}

impl Check {
    /// Whether `speed_mps` falls inside at least one sourced speed span, or the check is unscoped.
    pub fn covers_speed(&self, speed_mps: f64) -> bool {
        self.speed_spans_mps.is_empty()
            || self
                .speed_spans_mps
                .iter()
                .any(|&[lo, hi]| (lo..=hi).contains(&speed_mps))
    }
}

impl CatReference {
    pub fn get() -> &'static CatReference {
        REFERENCE.get_or_init(|| {
            let root: Value = serde_json::from_str(JSON).expect("cat-reference.json is valid JSON");
            let mut reference: CatReference =
                serde_json::from_value(root.clone()).expect("cat-reference.json matches schema");
            reference.root = root;
            reference
        })
    }

    /// The check with this id. Panics on an unknown id.
    #[allow(dead_code, reason = "later tasks assert against checks")]
    pub fn check(&self, id: &str) -> &Check {
        self.checks
            .iter()
            .find(|c| c.id == id)
            .unwrap_or_else(|| panic!("unknown reference check `{id}`"))
    }

    /// `(min, max)` at a dot-separated path from the JSON root, e.g. `jump.com_rise_m`.
    /// Accepts an object with `range`, a two-number array, or an object with only `value`.
    /// Panics if the path is missing or has none of those shapes.
    #[allow(dead_code, reason = "later tasks read ranges by path")]
    pub fn range(&self, path: &str) -> (f64, f64) {
        let node = path
            .split('.')
            .try_fold(&self.root, |v, key| v.get(key))
            .unwrap_or_else(|| panic!("no reference path `{path}`"));
        let pair = |v: &Value| match v.as_array().map(Vec::as_slice) {
            Some([a, b]) => a.as_f64().zip(b.as_f64()),
            _ => None,
        };
        pair(node)
            .or_else(|| node.get("range").and_then(pair))
            .or_else(|| node.get("value").and_then(Value::as_f64).map(|v| (v, v)))
            .unwrap_or_else(|| panic!("reference path `{path}` has no range"))
    }

    /// The number at a dot-separated path from the JSON root: a bare number, or an object's `value`.
    /// Panics if the path is missing or has neither shape.
    pub fn value(&self, path: &str) -> f64 {
        let node = path
            .split('.')
            .try_fold(&self.root, |v, key| v.get(key))
            .unwrap_or_else(|| panic!("no reference path `{path}`"));
        node.as_f64()
            .or_else(|| node.get("value").and_then(Value::as_f64))
            .unwrap_or_else(|| panic!("reference path `{path}` has no value"))
    }

    /// The top-level JSON section `key`, for sections no typed field covers. Panics if missing.
    pub fn section(&self, key: &str) -> &Value {
        self.root
            .get(key)
            .unwrap_or_else(|| panic!("no reference section `{key}`"))
    }

    /// The shape measure `id` in `body_shape`. Panics on an unknown id.
    pub fn shape(&self, id: &str) -> &ShapeMeasure {
        self.body_shape
            .measures
            .get(id)
            .unwrap_or_else(|| panic!("unknown shape measure `{id}`"))
    }

    /// The skin integrity bound `id` in `body_shape.skin_integrity`. Panics on an unknown id.
    pub fn integrity(&self, id: &str) -> &ShapeMeasure {
        self.body_shape
            .skin_integrity
            .measures
            .get(id)
            .unwrap_or_else(|| panic!("unknown skin integrity bound `{id}`"))
    }

    /// The bone named `name` in `bones`. Panics on an unknown name.
    pub fn bone(&self, name: &str) -> &Bone {
        self.bones
            .iter()
            .find(|b| b.name == name)
            .unwrap_or_else(|| panic!("unknown reference bone `{name}`"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn parses() {
        let r = CatReference::get();
        assert!(!r.bones.is_empty());
        assert!(!r.gaits.walk.joint_curves.hip.deg.is_empty());
    }

    #[test]
    fn checks_are_unique_and_ordered() {
        let r = CatReference::get();
        assert_eq!(r.checks.len(), 78);
        let ids: HashSet<_> = r.checks.iter().map(|c| &c.id).collect();
        assert_eq!(ids.len(), r.checks.len());
        for c in &r.checks {
            assert!(c.min <= c.max, "{}", c.id);
        }
    }

    #[test]
    fn brachial_ratio() {
        let c = CatReference::get().check("bone_ratio_brachial");
        assert_eq!((c.min, c.max), (0.9, 1.0));
    }

    #[test]
    fn ranges_by_path() {
        let r = CatReference::get();
        assert_eq!(r.range("jump.com_rise_m"), (0.42, 0.86));
        assert_eq!(r.range("tail.vertebrae"), (20.0, 24.0));
        assert_eq!(r.range("jump.launch_duration_s"), (0.15, 0.15));
    }

    #[test]
    fn values_by_path() {
        let r = CatReference::get();
        assert_eq!(r.value("body.shoulder_to_hip_joint_m"), 0.32);
        assert_eq!(r.value("vertebrae.formula.thoracic"), 13.0);
        assert_eq!(r.bone("humerus").length_m, Some(0.095));
    }

    #[test]
    fn body_shape_bands_and_outlines() {
        let r = CatReference::get();
        for (id, m) in &r.body_shape.measures {
            assert!(m.range[0] <= m.value && m.value <= m.range[1], "{id}");
        }
        assert_eq!(r.shape("head_width_over_chest_width").range, [0.65, 0.85]);
        let o = &r.body_shape.outlines;
        assert!(o.side.len() > 10 && o.front.len() > 10 && o.top.len() > 10);
    }

    #[test]
    fn gaits_have_four_footfall_phases() {
        let g = &CatReference::get().gaits;
        for p in [
            &g.walk.footfall_phase,
            &g.pace.footfall_phase,
            &g.trot.footfall_phase,
            &g.half_bound.footfall_phase,
            &g.gallop_rotary.footfall_phase,
            &g.gallop_transverse.footfall_phase,
        ] {
            assert!(
                [p.lh, p.rh, p.lf, p.rf]
                    .iter()
                    .all(|v| (0.0..1.0).contains(v))
            );
        }
    }

    #[test]
    fn recomputed_gait_bands_and_speed_scope() {
        let r = CatReference::get();
        assert_eq!(r.gaits.walk.duty_factor.hind_formula, "0.888 - 0.173*f");
        assert_eq!(r.range("gaits.trot.duty_factor"), (0.34, 0.56));
        assert_eq!(r.range("gaits.gallop_rotary.duty_factor"), (0.29, 0.44));
        assert_eq!(r.value("gaits.gallop_rotary.halbertsma_cycle_s"), 0.308);
        let gd = r.check("gallop_duty");
        assert_eq!((gd.min, gd.max), (0.29, 0.44));
        assert_eq!(gd.speed_spans_mps, vec![[2.0, 2.6]]);
        assert!(gd.covers_speed(2.2));
        assert!(!gd.covers_speed(5.0));
    }

    #[test]
    fn generator_reproduces_checked_in_json() {
        let generator = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("docs/reference/cat-reference-gen.py");
        let out = std::env::temp_dir().join(format!(
            "catsim-cat-reference-gen-{}.json",
            std::process::id()
        ));
        let output = match std::process::Command::new("python3")
            .arg(&generator)
            .arg(&out)
            .output()
        {
            Ok(output) => output,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!(
                    "SKIP reference::tests::generator_reproduces_checked_in_json: \
                     python3 not found on PATH; cannot verify {} reproduces \
                     assets/reference/cat-reference.json",
                    generator.display()
                );
                return;
            }
            Err(e) => panic!("failed to run python3 {}: {e}", generator.display()),
        };
        assert!(
            output.status.success(),
            "cat-reference-gen.py failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let generated = std::fs::read(&out).expect("read generated cat-reference.json");
        let _ = std::fs::remove_file(&out);
        if generated != JSON.as_bytes() {
            let gen_str = String::from_utf8_lossy(&generated);
            let first_diff = gen_str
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
                "cat-reference-gen.py output differs from assets/reference/cat-reference.json \
                 ({first_diff}); regenerate with: \
                 python3 docs/reference/cat-reference-gen.py assets/reference/cat-reference.json"
            );
        }
    }
}
