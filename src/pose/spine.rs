//! Per-segment spine, neck and head range of motion and distribution, driven by
//! `assets/reference/cat-reference.json` (`anatomy31` and `joint_rom`).
//!
//! # Citation audit and confidence tags
//! - Thoracic torsion total 180° (±90° each way) over T4–T11 (7 intervertebral joints): `[M]`
//!   Macpherson & Ye 1998 (*Exp Brain Res* 119:324–332). Mapped across the 4 animated thoracic
//!   torsion bones (`thoracic_1`..`thoracic_4`, spanning T11–T4).
//! - Lateral flexion limit ≤ 5° per intervertebral joint: `[M]` Macpherson & Ye 1998. Enforced per
//!   animated `SPINE` bone (`joint_rom.spine.lateral_flexion_per_joint_deg_max`) and scaled by
//!   intervertebral joint count in `anatomy31` for `neck_1` (C7–C5, ±15°) and `neck_2` (C4–C1, ±20°).
//! - Atlanto-occipital (`head`, C0–C1) pitch total 90–105° (±48.5° centred on rest): `[M]` Graf et
//!   al. 1995 (*J Anat* 186:55–74); centring on rest pose `[E]`.
//! - Lumbar roll (`±4°` per 2-joint `anatomy31` segment, ±12° total), thoracolumbar/chest
//!   transitional roll, cervical roll (`neck_1` ±45°, `neck_2` ±60° including C1–C2 atlanto-axial),
//!   head roll/yaw (±10°), per-joint sagittal ranges (10–20° read from figures), and passive
//!   stiffness: `[E]` (primary measurements not read in `cat-reference.json`: Graf et al. 1995
//!   atlanto-axial roll not read; Higurashi et al. 2026 primary not read; Boszczyk 2001 not read).

use std::collections::HashMap;
use std::sync::OnceLock;

use bevy::prelude::*;
use serde_json::Value;

use crate::cat::skeleton::{SPINE, TORSION};
use crate::reference::CatReference;

use super::solve::rest_local;

/// Every axial bone of the animated skeleton, pelvis-to-head order (`SPINE`, `NECK`, `head`).
#[cfg(test)]
const AXIAL: [&str; 11] = [
    "lumbar_1",
    "lumbar_2",
    "thoracolumbar",
    "thoracic_1",
    "thoracic_2",
    "thoracic_3",
    "thoracic_4",
    "chest",
    "neck_1",
    "neck_2",
    "head",
];

/// Neck plus head, shoulders to skull.
pub(super) const NECK_HEAD: [&str; 3] = ["neck_1", "neck_2", "head"];
/// Cervicothoracic junction plus neck, T5 to C1, for prowl neck reach (`Graf1995` [M], `MacphersonYe1998` [M]).
pub(super) const PROWL_NECK: [&str; 4] = ["thoracic_4", "chest", "neck_1", "neck_2"];

/// One animated axial bone's range of motion from its rest pose, rad, and passive roll stiffness
/// from `anatomy31` (`[E]`).
#[derive(Debug, Clone, Copy)]
pub(super) struct AxialRom {
    pub name: &'static str,
    /// One-way axial torsion (roll about local Z) limit from rest, rad.
    pub roll_rad: f32,
    /// One-way lateral bend (yaw about local Y) limit from rest, rad.
    pub yaw_rad: f32,
    /// Ventral flexion (negative pitch about local X) limit from rest, rad (≤ 0).
    pub pitch_lo_rad: f32,
    /// Dorsal extension (positive pitch about local X) limit from rest, rad (≥ 0).
    pub pitch_hi_rad: f32,
    /// Passive roll stiffness from `anatomy31`, N·m/rad (`[E]`).
    #[allow(dead_code, reason = "read in tests and kept alongside ROM table")]
    pub roll_stiffness: f32,
}

impl AxialRom {
    /// Pitch capacity in the direction of `target_rad`, rad (positive).
    fn pitch_capacity(&self, target_rad: f32) -> f32 {
        if target_rad >= 0.0 {
            self.pitch_hi_rad
        } else {
            -self.pitch_lo_rad
        }
    }
}

/// One DOF entry extracted from `anatomy31.segments[*].dofs[*]`.
#[derive(Debug, Clone, Copy)]
struct SegDof {
    lo_deg: f32,
    hi_deg: f32,
    rest_deg: f32,
    stiffness: f32,
}

impl SegDof {
    fn half_range_deg(self) -> f32 {
        self.hi_deg.abs().max(self.lo_deg.abs())
    }

    /// Ventral (negative) and dorsal (positive) travel from rest, deg.
    fn rest_delta_deg(self) -> (f32, f32) {
        (
            (self.lo_deg - self.rest_deg).min(0.0),
            (self.hi_deg - self.rest_deg).max(0.0),
        )
    }
}

fn seg_dof(segments: &[Value], id: &str, dof_name: &str) -> SegDof {
    let seg = segments
        .iter()
        .find(|s| s["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("anatomy31 missing segment `{id}`"));
    let dof = seg["dofs"]
        .as_array()
        .expect("anatomy31 segment dofs is array")
        .iter()
        .find(|d| d["name"].as_str() == Some(dof_name))
        .unwrap_or_else(|| panic!("anatomy31 segment `{id}` missing dof `{dof_name}`"));
    SegDof {
        lo_deg: dof["lo_deg"].as_f64().expect("lo_deg number") as f32,
        hi_deg: dof["hi_deg"].as_f64().expect("hi_deg number") as f32,
        rest_deg: dof["rest_deg"].as_f64().expect("rest_deg number") as f32,
        stiffness: dof["stiffness_nm_per_rad"]
            .as_f64()
            .expect("stiffness_nm_per_rad number") as f32,
    }
}

fn build_axial_rom(reference: &CatReference) -> [AxialRom; 11] {
    let segments = reference.section("anatomy31")["segments"]
        .as_array()
        .expect("anatomy31.segments is an array");

    // Per-segment DOFs from `anatomy31` in `assets/reference/cat-reference.json`.
    let l1_r = seg_dof(segments, "lumbar_1", "roll");
    let l2_r = seg_dof(segments, "lumbar_2", "roll");
    let l3_r = seg_dof(segments, "lumbar_3", "roll");
    let t1_r = seg_dof(segments, "thorax_1", "roll");
    let t2_r = seg_dof(segments, "thorax_2", "roll");
    let n1_r = seg_dof(segments, "neck_1", "roll");
    let n2_r = seg_dof(segments, "neck_2", "roll");
    let hd_r = seg_dof(segments, "head", "roll");

    let l1_p = seg_dof(segments, "lumbar_1", "pitch");
    let l2_p = seg_dof(segments, "lumbar_2", "pitch");
    let l3_p = seg_dof(segments, "lumbar_3", "pitch");
    let t1_p = seg_dof(segments, "thorax_1", "pitch");
    let t2_p = seg_dof(segments, "thorax_2", "pitch");
    let n1_p = seg_dof(segments, "neck_1", "pitch");
    let n2_p = seg_dof(segments, "neck_2", "pitch");
    let hd_p = seg_dof(segments, "head", "pitch");

    let n1_y = seg_dof(segments, "neck_1", "yaw");
    let n2_y = seg_dof(segments, "neck_2", "yaw");
    let hd_y = seg_dof(segments, "head", "yaw");

    // Spine lateral flexion limit per animated trunk joint: 5 deg [M, MacphersonYe1998].
    let spine_yaw_deg = reference.value("joint_rom.spine.lateral_flexion_per_joint_deg_max") as f32;

    // Lumbar total roll: sum of anatomy31 lumbar_1..3 (±4° each = ±12° over 6 joints) [E].
    // Animated skeleton splits the 7 lumbar vertebrae evenly into `lumbar_1` (3.5v) and `lumbar_2` (3.5v).
    let lumbar_roll_total = l1_r.half_range_deg() + l2_r.half_range_deg() + l3_r.half_range_deg();
    let lumbar_roll_each = lumbar_roll_total / 2.0; // ±6.0° each [E]
    let lumbar_roll_k = (l1_r.stiffness + l2_r.stiffness + l3_r.stiffness) / 3.0;

    // Transitional segments outside T4-T11 (`thoracolumbar` T13-T12, `chest` T3-T1): stiff,
    // assigned the lumbar per-2-joint roll baseline (±4.0°) [E].
    let trans_roll_deg = l3_r.half_range_deg(); // ±4.0° [E]

    // Thoracic torsion: 180° total (±90° each way) over T4-T11 [M, MacphersonYe1998], read from
    // `anatomy31` thorax_1 (±51.4°) + thorax_2 (±38.55°), split across the 4 `TORSION` bones.
    let thorax_roll_total = t1_r.half_range_deg() + t2_r.half_range_deg();
    let torsion_roll_each = thorax_roll_total / TORSION.len() as f32; // ±22.49° each [M]

    // Sagittal (pitch) ranges from rest: sum lumbar_1..3 and split evenly across `lumbar_1`/`lumbar_2`;
    // split thorax_1 (7 joints: T13-T7) across `thoracolumbar` (3v), `thoracic_1` (2v), `thoracic_2` (2v),
    // and thorax_2 (6 joints: T6-T1) across `thoracic_3` (2v), `thoracic_4` (2v), `chest` (2v) [E].
    let (l1_lo, l1_hi) = l1_p.rest_delta_deg();
    let (l2_lo, l2_hi) = l2_p.rest_delta_deg();
    let (l3_lo, l3_hi) = l3_p.rest_delta_deg();
    let lum_lo = (l1_lo + l2_lo + l3_lo) / 2.0;
    let lum_hi = (l1_hi + l2_hi + l3_hi) / 2.0;
    let (t1_lo, t1_hi) = t1_p.rest_delta_deg();
    let (t2_lo, t2_hi) = t2_p.rest_delta_deg();
    let (n1_lo, n1_hi) = n1_p.rest_delta_deg();
    let (n2_lo, n2_hi) = n2_p.rest_delta_deg();
    let (hd_lo, hd_hi) = hd_p.rest_delta_deg();

    let mk = |name: &'static str,
              roll_deg: f32,
              yaw_deg: f32,
              pitch_lo_deg: f32,
              pitch_hi_deg: f32,
              roll_stiffness: f32| AxialRom {
        name,
        roll_rad: roll_deg.to_radians(),
        yaw_rad: yaw_deg.to_radians(),
        pitch_lo_rad: pitch_lo_deg.to_radians(),
        pitch_hi_rad: pitch_hi_deg.to_radians(),
        roll_stiffness,
    };

    [
        mk(
            "lumbar_1",
            lumbar_roll_each,
            spine_yaw_deg,
            lum_lo,
            lum_hi,
            lumbar_roll_k,
        ),
        mk(
            "lumbar_2",
            lumbar_roll_each,
            spine_yaw_deg,
            lum_lo,
            lum_hi,
            lumbar_roll_k,
        ),
        mk(
            "thoracolumbar",
            trans_roll_deg,
            spine_yaw_deg,
            t1_lo * (3.0 / 7.0),
            t1_hi * (3.0 / 7.0),
            l3_r.stiffness,
        ),
        mk(
            "thoracic_1",
            torsion_roll_each,
            spine_yaw_deg,
            t1_lo * (2.0 / 7.0),
            t1_hi * (2.0 / 7.0),
            t1_r.stiffness,
        ),
        mk(
            "thoracic_2",
            torsion_roll_each,
            spine_yaw_deg,
            t1_lo * (2.0 / 7.0),
            t1_hi * (2.0 / 7.0),
            t1_r.stiffness,
        ),
        mk(
            "thoracic_3",
            torsion_roll_each,
            spine_yaw_deg,
            t2_lo * (2.0 / 6.0),
            t2_hi * (2.0 / 6.0),
            t2_r.stiffness,
        ),
        mk(
            "thoracic_4",
            torsion_roll_each,
            spine_yaw_deg,
            t2_lo * (2.0 / 6.0),
            t2_hi * (2.0 / 6.0),
            t2_r.stiffness,
        ),
        mk(
            "chest",
            trans_roll_deg,
            spine_yaw_deg,
            t2_lo * (2.0 / 6.0),
            t2_hi * (2.0 / 6.0),
            t2_r.stiffness,
        ),
        mk(
            "neck_1",
            n1_r.half_range_deg(),
            n1_y.half_range_deg(),
            n1_lo,
            n1_hi,
            n1_r.stiffness,
        ),
        mk(
            "neck_2",
            n2_r.half_range_deg(),
            n2_y.half_range_deg(),
            n2_lo,
            n2_hi,
            n2_r.stiffness,
        ),
        mk(
            "head",
            hd_r.half_range_deg(),
            hd_y.half_range_deg(),
            hd_lo,
            hd_hi,
            hd_r.stiffness,
        ),
    ]
}

static AXIAL_ROM: OnceLock<[AxialRom; 11]> = OnceLock::new();

/// Per-segment axial ROM table, built once from `assets/reference/cat-reference.json`.
pub(super) fn axial_rom() -> &'static [AxialRom; 11] {
    AXIAL_ROM.get_or_init(|| build_axial_rom(CatReference::get()))
}

/// ROM entry for bone `name`, if it is in the axial chain (`SPINE`, `NECK`, or `head`).
pub(super) fn rom_of(name: &str) -> AxialRom {
    axial_rom()
        .iter()
        .copied()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("not an axial bone: `{name}`"))
}

/// Distributes `total_rad` across `bones` in proportion to each bone's `capacity`, clamping every
/// share to `[-capacity, +capacity]` (so the sum never exceeds the chain's combined ROM).
fn distribute_by<F>(bones: &[&'static str], total_rad: f32, capacity: F) -> Vec<(&'static str, f32)>
where
    F: Fn(&AxialRom) -> f32,
{
    let caps: Vec<f32> = bones
        .iter()
        .map(|n| capacity(&rom_of(n)).max(0.0))
        .collect();
    let sum: f32 = caps.iter().sum();
    if sum <= 1e-6 || total_rad.abs() <= 1e-7 {
        return bones.iter().map(|&n| (n, 0.0)).collect();
    }
    let scale = (total_rad / sum).clamp(-1.0, 1.0);
    bones
        .iter()
        .zip(caps)
        .map(|(&name, cap)| (name, scale * cap))
        .collect()
}

/// Distributes axial roll (`total_rad`) across `bones` in proportion to per-segment roll ROM.
pub(super) fn distribute_roll(bones: &[&'static str], total_rad: f32) -> Vec<(&'static str, f32)> {
    distribute_by(bones, total_rad, |r| r.roll_rad)
}

/// Distributes lateral bend (`total_rad`, yaw) across `bones` in proportion to per-segment yaw ROM.
pub(super) fn distribute_yaw(bones: &[&'static str], total_rad: f32) -> Vec<(&'static str, f32)> {
    distribute_by(bones, total_rad, |r| r.yaw_rad)
}

/// Distributes sagittal pitch (`total_rad`) across `bones` in proportion to per-segment pitch ROM
/// in the direction of `total_rad`.
pub(super) fn distribute_pitch(bones: &[&'static str], total_rad: f32) -> Vec<(&'static str, f32)> {
    distribute_by(bones, total_rad, |r| r.pitch_capacity(total_rad))
}

/// Applies a root-space rotation `delta_root` distributed across `chain` (`neck_1`, `neck_2`, `head`)
/// in proportion to each bone's per-axis ROM, starting from the chain's current local rotations.
///
/// Walking proximal to distal, each bone absorbs its share `(yaw_i, pitch_i, roll_i)` about the
/// root's axes, converted into the bone's current parent frame so tilted neck bones do not whip
/// sideways when rolling the head upright.
pub(super) fn distribute_root_rotation(
    locals: &mut HashMap<&'static str, Transform>,
    parent_rot: Quat,
    chain: &[&'static str],
    delta_root: Quat,
) {
    let (dyaw, dpitch, droll) = delta_root.to_euler(EulerRot::YXZ);
    let yaws = distribute_yaw(chain, dyaw);
    let pitches = distribute_pitch(chain, dpitch);
    let rolls = distribute_roll(chain, droll);

    let mut parent = parent_rot;
    for i in 0..chain.len() {
        let name = chain[i];
        let step_root = Quat::from_euler(EulerRot::YXZ, yaws[i].1, pitches[i].1, rolls[i].1);
        let current = locals
            .get(name)
            .copied()
            .unwrap_or_else(|| rest_local(name));
        let local_rot = (parent.inverse() * step_root * parent * current.rotation).normalize();
        locals.insert(name, current.with_rotation(local_rot));
        parent = (parent * local_rot).normalize();
    }
}

/// Clamps every axial bone (`SPINE`, `NECK`, `head`) in `locals` to its per-segment yaw, pitch and
/// roll limits from `assets/reference/cat-reference.json` (`anatomy31` and `joint_rom`).
pub(super) fn clamp_axial(locals: &mut HashMap<&'static str, Transform>) {
    for rom in axial_rom() {
        let Some(local) = locals.get_mut(rom.name) else {
            continue;
        };
        let rest = rest_local(rom.name).rotation;
        let (yaw, pitch, roll) = (rest.inverse() * local.rotation).to_euler(EulerRot::YXZ);
        let kept_yaw = yaw.clamp(-rom.yaw_rad, rom.yaw_rad);
        let kept_pitch = pitch.clamp(rom.pitch_lo_rad, rom.pitch_hi_rad);
        let kept_roll = roll.clamp(-rom.roll_rad, rom.roll_rad);
        if kept_yaw != yaw || kept_pitch != pitch || kept_roll != roll {
            local.rotation = (rest
                * Quat::from_euler(EulerRot::YXZ, kept_yaw, kept_pitch, kept_roll))
            .normalize();
        }
    }
}

/// Total one-way roll capacity across `SPINE` (`lumbar_1`..`chest`), rad.
pub(super) fn spine_roll_capacity() -> f32 {
    SPINE.iter().map(|n| rom_of(n).roll_rad).sum()
}

/// Total one-way roll capacity across `NECK_HEAD` (`neck_1`, `neck_2`, `head`), rad.
pub(super) fn neck_head_roll_capacity() -> f32 {
    NECK_HEAD.iter().map(|n| rom_of(n).roll_rad).sum()
}

/// Distributes sagittal pitch (`total_rad`) across `bones` with per-bone weights `weights`
/// (e.g. `pitch_capacity * lever_arm`), clamping each bone to its pitch ROM.
pub(super) fn distribute_pitch_weighted(
    bones: &[(&'static str, f32)],
    total_rad: f32,
) -> Vec<(&'static str, f32)> {
    let caps: Vec<f32> = bones
        .iter()
        .map(|(n, _)| rom_of(n).pitch_capacity(total_rad).max(0.0))
        .collect();
    let weights: Vec<f32> = bones
        .iter()
        .zip(&caps)
        .map(|((_, w), &cap)| (w.max(0.0) * cap).max(0.0))
        .collect();
    let sum: f32 = weights.iter().sum();
    if sum <= 1e-6 || total_rad.abs() <= 1e-7 {
        return bones.iter().map(|&(n, _)| (n, 0.0)).collect();
    }
    bones
        .iter()
        .zip(weights)
        .zip(caps)
        .map(|((&(name, _), w), cap)| {
            let share = (total_rad * (w / sum)).clamp(-cap, cap);
            (name, share)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thoracic_torsion_carries_the_bulk_of_spine_roll() {
        let shares = distribute_roll(&SPINE, 90.0_f32.to_radians());
        let sum_of = |names: &[&str]| -> f32 {
            shares
                .iter()
                .filter(|(n, _)| names.contains(n))
                .map(|(_, a)| a.to_degrees())
                .sum()
        };
        let thoracic = sum_of(&TORSION);
        let lumbar = sum_of(&["lumbar_1", "lumbar_2"]);
        let total = sum_of(&SPINE);
        // Macpherson & Ye 1998 [M]: T4-T11 carries the majority of torsion; lumbar is stiff [E].
        assert!(
            (total - 90.0).abs() < 1e-2,
            "90° twist preserved (got {total:.2}°)"
        );
        assert!(
            thoracic > 70.0,
            "thoracic T4-T11 should take >70° of 90° twist (got {thoracic:.2}°)"
        );
        assert!(
            lumbar < 12.0,
            "lumbar should stay under its 12° ROM (got {lumbar:.2}°)"
        );
    }

    #[test]
    fn atlanto_axial_segment_carries_more_neck_roll_than_base() {
        let shares = distribute_roll(&NECK_HEAD, 60.0_f32.to_radians());
        let deg = |name: &str| {
            shares
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1
                .to_degrees()
        };
        // `neck_2` spans C4-C1 including C1-C2 (atlanto-axial), so it takes more roll than `neck_1` (C7-C5).
        assert!(
            deg("neck_2") > deg("neck_1"),
            "neck_2 ({:.1}°) should exceed neck_1 ({:.1}°)",
            deg("neck_2"),
            deg("neck_1")
        );
        assert!(deg("head") < deg("neck_1"));
    }

    #[test]
    fn clamp_axial_caps_lumbar_thoracic_and_neck_roll() {
        let mut locals: HashMap<&'static str, Transform> = AXIAL
            .iter()
            .map(|&n| {
                let r = rest_local(n);
                (
                    n,
                    r.with_rotation(r.rotation * Quat::from_rotation_z(80.0_f32.to_radians())),
                )
            })
            .collect();
        clamp_axial(&mut locals);
        for rom in axial_rom() {
            let rest = rest_local(rom.name).rotation;
            let (_, _, roll) = (rest.inverse() * locals[rom.name].rotation).to_euler(EulerRot::YXZ);
            assert!(
                roll.abs() <= rom.roll_rad + 1e-4,
                "{} roll {:.2}° exceeded {:.2}°",
                rom.name,
                roll.to_degrees(),
                rom.roll_rad.to_degrees()
            );
        }
    }
}
