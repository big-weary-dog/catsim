//! The 31-body cat's anatomy (`anatomy31` in `assets/reference/cat-reference.json`, made by
//! `docs/reference/cat-reference-gen.py`, each value with its source and confidence there): 15 axial and 16
//! limb segments with mass, centre of mass, principal radii of gyration, joint axes, ranges of motion and
//! passive stiffness. Engine-neutral: `Table::get()` is the segment table, nothing here builds a body.
//!
//! - Masses are fractions of the reference body; `mass_kg` scales them, inertia is `mass × radius²` about
//!   the segment's centre of mass, principal axes long (proximal to distal) then the two transverse ones.
//! - A degree of freedom's `convention` says what its angles mean: `column` (spine, from a straight
//!   column), `included` (limb goniometry, 180 straight) or `from_rest`.
#![cfg_attr(
    not(test),
    allow(dead_code, reason = "the 31-body physcat will build from this table")
)]

use std::collections::HashMap;
use std::sync::LazyLock;

use serde::Deserialize;

use crate::reference::CatReference;

/// One joint axis of a segment, angles in degrees.
#[derive(Debug, Clone, Deserialize)]
pub struct Dof {
    pub name: String,
    /// Axis in rest root space.
    pub axis: [f64; 3],
    pub convention: String,
    pub lo_deg: f64,
    pub hi_deg: f64,
    pub rest_deg: f64,
    /// Passive stiffness, N·m/rad; `None` where the joint is muscle-driven.
    pub stiffness_nm_per_rad: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct Row {
    id: String,
    region: String,
    parent: Option<String>,
    vertebrae: Option<String>,
    intervertebral_joints: usize,
    length_m: f64,
    mass_fraction: f64,
    com_from_proximal_m: f64,
    radii_of_gyration_m: [f64; 3],
    dofs: Vec<Dof>,
    damping_ratio: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct Tolerances {
    mass_fraction_sum: [f64; 2],
    lump_mass_rel: f64,
    lump_inertia_rel: f64,
}

#[derive(Debug, Deserialize)]
struct Raw {
    reference_mass_kg: f64,
    segments: Vec<Row>,
    lumps_for_18_body_cat: HashMap<String, Vec<String>>,
    tolerances: Tolerances,
}

/// One segment of the table.
#[derive(Debug, Clone)]
pub struct Segment {
    pub id: String,
    /// `lumbar`, `thorax`, `neck`, `head`, `tail`, `forelimb` or `hindlimb`.
    pub region: String,
    pub parent: Option<usize>,
    pub vertebrae: Option<String>,
    pub intervertebral_joints: usize,
    pub length_m: f64,
    pub mass_fraction: f64,
    /// Centre of mass along the segment from its proximal joint, m.
    pub com_from_proximal_m: f64,
    /// Principal radii of gyration about the centre of mass, m: long axis, then the transverse pair.
    pub radii_m: [f64; 3],
    pub dofs: Vec<Dof>,
    pub damping_ratio: Option<f64>,
}

impl Segment {
    pub fn mass_kg(&self, body_kg: f64) -> f64 {
        self.mass_fraction * body_kg
    }

    /// Principal moments of inertia about the centre of mass, kg·m².
    pub fn inertia_kgm2(&self, body_kg: f64) -> [f64; 3] {
        self.radii_m.map(|k| self.mass_kg(body_kg) * k * k)
    }
}

/// The 31-body segment table, parents first.
#[derive(Debug)]
pub struct Table {
    pub reference_mass_kg: f64,
    pub segments: Vec<Segment>,
    /// The segments each 18-body cat body (`rear`, `front`) lumps.
    pub lumps: HashMap<String, Vec<usize>>,
    pub mass_sum_band: (f64, f64),
    pub lump_mass_rel: f64,
    pub lump_inertia_rel: f64,
}

static TABLE: LazyLock<Table> = LazyLock::new(|| {
    let raw: Raw = serde_json::from_value(CatReference::get().section("anatomy31").clone())
        .expect("anatomy31 matches its schema");
    let index: HashMap<&str, usize> = raw
        .segments
        .iter()
        .enumerate()
        .map(|(i, r)| (r.id.as_str(), i))
        .collect();
    let find = |id: &str| *index.get(id).unwrap_or_else(|| panic!("no segment {id}"));
    let segments = raw
        .segments
        .iter()
        .map(|r| Segment {
            id: r.id.clone(),
            region: r.region.clone(),
            parent: r.parent.as_deref().map(find),
            vertebrae: r.vertebrae.clone(),
            intervertebral_joints: r.intervertebral_joints,
            length_m: r.length_m,
            mass_fraction: r.mass_fraction,
            com_from_proximal_m: r.com_from_proximal_m,
            radii_m: r.radii_of_gyration_m,
            dofs: r.dofs.clone(),
            damping_ratio: r.damping_ratio,
        })
        .collect();
    Table {
        reference_mass_kg: raw.reference_mass_kg,
        segments,
        lumps: raw
            .lumps_for_18_body_cat
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().map(|id| find(id)).collect()))
            .collect(),
        mass_sum_band: (
            raw.tolerances.mass_fraction_sum[0],
            raw.tolerances.mass_fraction_sum[1],
        ),
        lump_mass_rel: raw.tolerances.lump_mass_rel,
        lump_inertia_rel: raw.tolerances.lump_inertia_rel,
    }
});

impl Table {
    pub fn get() -> &'static Table {
        &TABLE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physcat::body::BODY;
    use crate::telemetry::joints::{Side, Skeleton};
    use bevy::prelude::*;
    use std::collections::BTreeMap;

    #[test]
    fn thirty_one_bodies_in_tree_order() {
        let t = Table::get();
        assert_eq!(t.segments.len(), 31);
        let axial = t
            .segments
            .iter()
            .filter(|s| !s.region.ends_with("limb"))
            .count();
        assert_eq!(axial, 15);
        for (i, s) in t.segments.iter().enumerate() {
            assert!(s.parent.is_none_or(|p| p < i), "{} before its parent", s.id);
        }
        assert_eq!(t.segments.iter().filter(|s| s.parent.is_none()).count(), 1);
        // The vertebrae the hinges span: 13 thoracic, 7 cervical, 20 caudal (`vertebrae.formula`).
        let joints = |region: &str| -> usize {
            t.segments
                .iter()
                .filter(|s| s.region == region)
                .map(|s| s.intervertebral_joints)
                .sum()
        };
        assert_eq!(
            (joints("thorax"), joints("neck"), joints("tail")),
            (13, 7, 20)
        );
        assert!(t.segments.iter().any(|s| s.vertebrae.is_some()));
    }

    #[test]
    fn masses_sum_to_the_body_mass() {
        let t = Table::get();
        let sum: f64 = t.segments.iter().map(|s| s.mass_fraction).sum();
        assert!(
            (t.mass_sum_band.0..=t.mass_sum_band.1).contains(&sum),
            "fractions sum to {sum}"
        );
        let body = CatReference::get().value("body.mass_kg");
        assert_eq!(body, t.reference_mass_kg);
        let kg: f64 = t.segments.iter().map(|s| s.mass_kg(body)).sum();
        assert!((kg - body).abs() < 0.005 * body, "{kg} kg of {body}");
        assert!(t.segments.iter().all(|s| s.mass_fraction > 0.0));
    }

    #[test]
    fn inertias_are_physical() {
        let t = Table::get();
        for s in &t.segments {
            let i = s.inertia_kgm2(t.reference_mass_kg);
            assert!(i.iter().all(|v| *v > 0.0), "{} inertia {i:?}", s.id);
            for (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
                assert!(
                    i[a] + i[b] >= i[c] * (1.0 - 1e-9),
                    "{} breaks the triangle inequality: {i:?}",
                    s.id
                );
            }
            assert!(
                (0.0..=s.length_m).contains(&s.com_from_proximal_m),
                "{} centre of mass off the segment",
                s.id
            );
        }
    }

    #[test]
    fn ranges_contain_the_rest_pose() {
        let t = Table::get();
        for s in &t.segments {
            assert_eq!(s.parent.is_none(), s.dofs.is_empty(), "{}", s.id);
            for d in &s.dofs {
                assert!(
                    d.lo_deg <= d.rest_deg && d.rest_deg <= d.hi_deg && d.lo_deg < d.hi_deg,
                    "{} {}: {} not in [{}, {}]",
                    s.id,
                    d.name,
                    d.rest_deg,
                    d.lo_deg,
                    d.hi_deg
                );
                let n = Vec3::from_array(d.axis.map(|v| v as f32)).length();
                assert!((n - 1.0).abs() < 1e-6, "{} {} axis not unit", s.id, d.name);
                if s.region.ends_with("limb") && d.convention == "included" {
                    assert!(d.hi_deg <= 200.0 && d.lo_deg >= 0.0);
                }
                assert!(s.damping_ratio.is_none_or(|z| z > 0.0));
                if s.region == "tail" || s.region == "head" || s.region == "neck" {
                    assert!(d.stiffness_nm_per_rad.is_some_and(|k| k > 0.0));
                }
            }
        }
    }

    /// Where the 18-body cat's rows sit: the rest skeleton's joints, as `body.rs` reads them.
    fn rest_points() -> impl Fn(&str) -> Vec3 {
        let rest: BTreeMap<String, Transform> = crate::cat::skeleton::rest_root_space()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        move |name| Skeleton(&rest).point(name, Side::Left).expect("joint")
    }

    /// The 31 segments of `ids` laid along the rest spine and summed: mass, centre of mass and the trace of
    /// the inertia about it. The spans are the `MASSES` rows' ends; a region's segments share its span by
    /// length.
    fn lump(ids: &[usize], at: &dyn Fn(&str) -> Vec3) -> (f64, Vec3, f64) {
        let t = Table::get();
        let kg = t.reference_mass_kg;
        let span = |region: &str| match region {
            "lumbar" => (at("pelvis"), at("thoracolumbar")),
            "thorax" => (at("thoracolumbar"), at("neck_base")),
            "neck" => (at("neck_base"), at("head")),
            "head" => (at("head"), at("nose")),
            "tail" => (at("tail_base"), at("tail_tip")),
            r => panic!("no span for {r}"),
        };
        // (mass, centre, own trace) per segment.
        let mut parts = Vec::new();
        for region in ["lumbar", "thorax", "neck", "head", "tail"] {
            let members: Vec<usize> = ids
                .iter()
                .copied()
                .filter(|i| t.segments[*i].region == region)
                .collect();
            let total: f64 = members.iter().map(|i| t.segments[*i].length_m).sum();
            let (a, b) = span(region);
            let mut done = 0.0;
            for i in members {
                let s = &t.segments[i];
                let mid = (done + s.com_from_proximal_m) / total;
                done += s.length_m;
                let trace = s.inertia_kgm2(kg).iter().sum::<f64>();
                parts.push((s.mass_kg(kg), a.lerp(b, mid as f32), trace));
            }
        }
        let mass: f64 = parts.iter().map(|p| p.0).sum();
        let com = parts.iter().map(|p| p.1 * p.0 as f32).sum::<Vec3>() / mass as f32;
        let trace = parts
            .iter()
            .map(|p| p.2 + p.0 * f64::from((p.1 - com).length_squared()) * 2.0)
            .sum();
        (mass, com, trace)
    }

    /// The 18-body cat's trunk halves are the 31-body sums within the sources' spread (the tolerances in the
    /// table), and so are its limb bodies.
    #[test]
    fn the_eighteen_body_lumps_match_the_sums() {
        let t = Table::get();
        let at = rest_points();
        for (name, ids) in &t.lumps {
            let body = &BODY.segments[BODY.index(name)];
            let (mass, com, trace) = lump(ids, &at);
            let rel = |a: f64, b: f64| ((a - b) / b).abs();
            assert!(
                rel(mass, f64::from(body.mass)) < t.lump_mass_rel,
                "{name} mass {mass} vs {}",
                body.mass
            );
            assert!(
                (com - body.com).length() < 0.005,
                "{name} centre of mass {com} vs {}",
                body.com
            );
            let m = body.inertia;
            let body_trace = f64::from(m.x_axis.x + m.y_axis.y + m.z_axis.z);
            assert!(
                rel(trace, body_trace) < t.lump_inertia_rel,
                "{name} inertia trace {trace} vs {body_trace}"
            );
        }
        for s in t.segments.iter().filter(|s| s.region.ends_with("limb")) {
            let body = &BODY.segments[BODY.index(&s.id)];
            let kg = t.reference_mass_kg;
            assert!(
                (s.mass_kg(kg) - f64::from(body.mass)).abs()
                    < t.lump_mass_rel * f64::from(body.mass),
                "{} mass {} vs {}",
                s.id,
                s.mass_kg(kg),
                body.mass
            );
            let m = body.inertia;
            let body_trace = f64::from(m.x_axis.x + m.y_axis.y + m.z_axis.z);
            let trace: f64 = s.inertia_kgm2(kg).iter().sum();
            assert!(
                ((trace - body_trace) / body_trace).abs() < t.lump_inertia_rel,
                "{} inertia trace {trace} vs {body_trace}",
                s.id
            );
        }
    }
}
