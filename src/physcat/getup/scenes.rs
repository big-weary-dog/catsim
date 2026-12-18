//! Seeded fallen poses, gates, determinism check, and clip/contact-sheet report for `physcat::getup`.
//!
//! Run gates:
//!     HEAVY_NOBROWSER=1 heavy cargo test --release --lib physcat::getup::scenes -- --nocapture
//!
//! Write clips (side + end GIFs per pose), contact sheet PNG, and markdown timing table:
//!     PHYSCAT_GETUP_OUT=/home/dog/.fleet/catsim/shots/physcat-getup \
//!         HEAVY_NOBROWSER=1 heavy cargo test --release --lib physcat::getup::scenes::getup_report -- --ignored --nocapture

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use avian3d::prelude::{Friction, SimpleCollider};
use bevy::math::{DQuat, DVec3};
use bevy::prelude::Vec3;

use super::draw::{Frame, SheetRow, View, write_contact_sheet, write_gif};
use super::{Getup, HEIGHT_SHARE, MAX_GETUP_S, Phase, STILL_MPS, Status, Tuning};
use crate::physcat::aba::caps::{CapModel, Caps, HillCaps};
use crate::physcat::aba::harness;
use crate::physcat::aba::model::Tree;
use crate::physcat::aba::solver::{Aba, Drive, Pad, Settings};
use crate::physcat::aba::world::Obstacle;
use crate::physcat::landing::{centre_of_mass, ground_under};
use crate::physcat::{FRICTION, PHYSICS_HZ, plant};

/// Allowed joint-limit slack, rad (matches `landing::scenes::RANGE_SLACK_RAD`).
const RANGE_SLACK_RAD: f64 = 0.01;
/// Allowed torque-over-cap numerical tolerance (1% slack for unboxed motor solver residual
/// between substep start and end joint rates; boxed motors are strictly capped by `Caps::Hill`).
const CAP_TOL: f64 = 1e-2;
/// Maximum allowed active downward head impact speed onto the ground after the initial settle, m/s [E].
const MAX_HEAD_IMPACT_MPS: f64 = 0.65;
/// Ledge height for the ledge-edge get-up pose, m (matches `landing::scenes::LEDGE_TOP_M`).
const LEDGE_TOP_M: f64 = 0.30;
/// How long each seeded pose (and each in-game scenario) runs, s: a window to see whether the cat re-stands,
/// matching the in-game scenarios' 6 s. Not a timing gate: times are measured against the cited `MAX_GETUP_S`.
const RUN_S: f64 = 6.0;
/// Clip frame rate, Hz (divisor of 100 for GIF centiseconds and of 240 Hz physics).
const CLIP_FPS: usize = 20;

/// Cached Hill muscle cap model for `Tree::anatomy31()` so 14 poses don't rebuild bilinear tables.
fn hill_caps(tree: &Tree) -> Arc<dyn CapModel> {
    static CAPS: OnceLock<Arc<dyn CapModel>> = OnceLock::new();
    Arc::clone(CAPS.get_or_init(|| Arc::new(HillCaps::new(tree))))
}

/// Engine settings for all get-up runs: Hill muscle caps + compliant paw pads.
fn settings() -> Settings {
    Settings {
        pad: Some(Pad::cat()),
        caps: Caps::Hill,
        ..Settings::default()
    }
}

/// Standing reference cat on level ground.
fn standing_cat(s: Settings) -> Aba {
    let tree = Tree::anatomy31();
    let caps = hill_caps(&tree);
    let mut aba = harness::stance(tree, s, vec![plant::ground()], Vec3::ZERO);
    aba.caps = caps;
    aba
}

/// Every seeded fallen pose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoseKind {
    LeftSideRest,
    RightSideRest,
    LeftSideTucked,
    RightSideSprawled,
    BackSupineLeft,
    BackSupineRight,
    BackSupineCenter,
    BellySprawledWide,
    BellySprawledFlat,
    PitchedHeadDown,
    ShoveSideways,
    ShoveForward,
    TumblingRoll,
    LedgeEdgeSide,
}

pub const ALL_POSES: [PoseKind; 14] = [
    PoseKind::LeftSideRest,
    PoseKind::RightSideRest,
    PoseKind::LeftSideTucked,
    PoseKind::RightSideSprawled,
    PoseKind::BackSupineLeft,
    PoseKind::BackSupineRight,
    PoseKind::BackSupineCenter,
    PoseKind::BellySprawledWide,
    PoseKind::BellySprawledFlat,
    PoseKind::PitchedHeadDown,
    PoseKind::ShoveSideways,
    PoseKind::ShoveForward,
    PoseKind::TumblingRoll,
    PoseKind::LedgeEdgeSide,
];

impl PoseKind {
    pub fn name(self) -> &'static str {
        match self {
            PoseKind::LeftSideRest => "left-side-rest",
            PoseKind::RightSideRest => "right-side-rest",
            PoseKind::LeftSideTucked => "left-side-tucked",
            PoseKind::RightSideSprawled => "right-side-sprawled",
            PoseKind::BackSupineLeft => "back-supine-left",
            PoseKind::BackSupineRight => "back-supine-right",
            PoseKind::BackSupineCenter => "back-supine-center",
            PoseKind::BellySprawledWide => "belly-sprawled-wide",
            PoseKind::BellySprawledFlat => "belly-sprawled-flat",
            PoseKind::PitchedHeadDown => "pitched-head-down",
            PoseKind::ShoveSideways => "shove-sideways",
            PoseKind::ShoveForward => "shove-forward",
            PoseKind::TumblingRoll => "tumbling-roll",
            PoseKind::LedgeEdgeSide => "ledge-edge-side",
        }
    }
}

/// Places the cat so its lowest collision shape sits `clearance_m` above `surface_y`.
fn place_above_surface(aba: &mut Aba, surface_y: f64, clearance_m: f64) {
    let states = aba.states();
    let mut min_y = f64::INFINITY;
    for (i, l) in aba.tree.links.iter().enumerate() {
        let (at, rot, ..) = states[i];
        for s in &l.shapes {
            let c = at + rot * s.offset;
            let b = s.collider.aabb(c.as_vec3(), rot.as_quat(), 0.0);
            min_y = min_y.min(f64::from(b.min.y));
        }
    }
    if min_y.is_finite() {
        aba.root_at.y += surface_y + clearance_m - min_y;
    }
}

/// Rotates the whole cat about its COM by `turn`.
fn rotate_about_com(aba: &mut Aba, turn: DQuat) {
    let states = aba.states();
    let (_, com, _) = centre_of_mass(aba, &states);
    aba.root_at = com + turn * (aba.root_at - com);
    aba.root_rot = (turn * aba.root_rot).normalize();
}

/// Lets the cat settle passively under gravity for `secs` with soft damping so it starts genuinely resting
/// on the ground (no magical floating start).
fn passive_settle(aba: &mut Aba, secs: f64) {
    let dt = 1.0 / PHYSICS_HZ;
    let steps = (secs / dt).round() as usize;
    for i in 1..aba.n() {
        if aba.tree.is_sling(i) {
            continue;
        }
        aba.drives[i] = Drive::Law {
            k: 0.4,
            c: 0.12,
            theta_eq: aba.q[i],
            group: None,
        };
    }
    for _ in 0..steps {
        aba.step(dt);
    }
}

fn set_joint_share(aba: &mut Aba, prefix: &str, share: f64) {
    for (i, l) in aba.tree.links.iter().enumerate() {
        if l.name.starts_with(prefix) && !l.name.contains('.') {
            let target = if share >= 0.0 {
                share * l.hi.max(0.0)
            } else {
                -share * l.lo.min(0.0)
            };
            aba.q[i] = target.clamp(l.lo * 0.85, l.hi * 0.85);
        }
    }
}

/// Builds the starting `Aba` state for `kind`, with `substeps = 1` so the caller can step substeps
/// individually and inspect every substep's torque vs Hill cap.
fn spawn_pose(kind: PoseKind) -> Aba {
    let s = Settings {
        substeps: 1,
        ..settings()
    };
    let mut aba = standing_cat(s);
    match kind {
        PoseKind::LeftSideRest => {
            rotate_about_com(&mut aba, DQuat::from_rotation_z(90.0_f64.to_radians()));
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::RightSideRest => {
            rotate_about_com(&mut aba, DQuat::from_rotation_z(-90.0_f64.to_radians()));
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::LeftSideTucked => {
            set_joint_share(&mut aba, "forearm_", 0.65);
            set_joint_share(&mut aba, "femur_", 0.55);
            set_joint_share(&mut aba, "tibia_", -0.60);
            rotate_about_com(&mut aba, DQuat::from_rotation_z(105.0_f64.to_radians()));
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::RightSideSprawled => {
            set_joint_share(&mut aba, "humerus_", 0.55);
            set_joint_share(&mut aba, "forearm_", -0.50);
            set_joint_share(&mut aba, "tibia_", 0.45);
            rotate_about_com(&mut aba, DQuat::from_rotation_z(-80.0_f64.to_radians()));
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::BackSupineLeft => {
            rotate_about_com(&mut aba, DQuat::from_rotation_z(168.0_f64.to_radians()));
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::BackSupineRight => {
            rotate_about_com(&mut aba, DQuat::from_rotation_z(-168.0_f64.to_radians()));
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::BackSupineCenter => {
            rotate_about_com(&mut aba, DQuat::from_rotation_z(180.0_f64.to_radians()));
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::BellySprawledWide => {
            set_joint_share(&mut aba, "fore_carrier_", 0.80);
            set_joint_share(&mut aba, "hind_carrier_", 0.80);
            set_joint_share(&mut aba, "forearm_", 0.70);
            set_joint_share(&mut aba, "tibia_", -0.65);
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::BellySprawledFlat => {
            set_joint_share(&mut aba, "humerus_", 0.75);
            set_joint_share(&mut aba, "forearm_", -0.55);
            set_joint_share(&mut aba, "femur_", -0.60);
            set_joint_share(&mut aba, "tibia_", 0.50);
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::PitchedHeadDown => {
            let turn = DQuat::from_rotation_z(15.0_f64.to_radians())
                * DQuat::from_rotation_x(-42.0_f64.to_radians());
            rotate_about_com(&mut aba, turn);
            place_above_surface(&mut aba, 0.0, 0.005);
            passive_settle(&mut aba, 0.25);
        }
        PoseKind::ShoveSideways => {
            // 0.5 m/s lateral shove (`p-push-strong`), with legs initially relaxed so the cat tumbles.
            let trunk: Vec<usize> = aba
                .tree
                .links
                .iter()
                .enumerate()
                .filter(|(_, l)| {
                    l.is_body()
                        && (l.name == "pelvis"
                            || l.name.starts_with("lumbar")
                            || l.name.starts_with("thorax"))
                })
                .map(|(i, _)| i)
                .collect();
            aba.push(&trunk, DVec3::X * 0.5);
            passive_settle(&mut aba, 0.22);
        }
        PoseKind::ShoveForward => {
            // 0.5 m/s forward shove (`p-push-strong`), tipping nose-down before recovery.
            let trunk: Vec<usize> = aba
                .tree
                .links
                .iter()
                .enumerate()
                .filter(|(_, l)| {
                    l.is_body()
                        && (l.name == "pelvis"
                            || l.name.starts_with("lumbar")
                            || l.name.starts_with("thorax"))
                })
                .map(|(i, _)| i)
                .collect();
            aba.push(&trunk, DVec3::NEG_Z * 0.5);
            passive_settle(&mut aba, 0.22);
        }
        PoseKind::TumblingRoll => {
            rotate_about_com(&mut aba, DQuat::from_rotation_z(120.0_f64.to_radians()));
            place_above_surface(&mut aba, 0.0, 0.04);
            let all_bodies: Vec<usize> = aba
                .tree
                .links
                .iter()
                .enumerate()
                .filter(|(_, l)| l.is_body())
                .map(|(i, _)| i)
                .collect();
            aba.push(&all_bodies, DVec3::new(0.35, -0.25, 0.0));
            aba.root_vel.w += DVec3::new(0.0, 0.0, 2.2);
        }
        PoseKind::LedgeEdgeSide => {
            // Elevated ledge top at y = LEDGE_TOP_M, edge at x = +0.35 and z = -0.35 (plenty of room
            // to roll and stand without falling off the edge if horizontal drift is controlled).
            aba.obstacles.push(
                Obstacle::cuboid(
                    DVec3::new(-0.15, LEDGE_TOP_M / 2.0, 0.15),
                    DVec3::new(1.0, LEDGE_TOP_M, 1.0),
                    DQuat::IDENTITY,
                )
                .with_friction(Friction::new(FRICTION)),
            );
            rotate_about_com(&mut aba, DQuat::from_rotation_z(85.0_f64.to_radians()));
            place_above_surface(&mut aba, LEDGE_TOP_M, 0.005);
            passive_settle(&mut aba, 0.25);
        }
    }
    aba
}

fn phase_label(p: Phase) -> &'static str {
    match p {
        Phase::Standing => "stand",
        Phase::RollToSternal { .. } => "roll",
        Phase::Gather => "gather",
        Phase::StandFore => "fore",
        Phase::StandAll => "rise",
        Phase::HandOff => "handoff",
    }
}

/// Metrics and trace of one get-up run.
pub struct RunResult {
    pub kind: PoseKind,
    pub tree: Tree,
    pub obstacles: Vec<Obstacle>,
    pub stood_s: Option<f64>,
    pub handoff_s: Option<f64>,
    /// Cumulative seconds spent in `[RollToSternal, Gather, StandFore, StandAll]` before hand-off.
    pub phase_s: [f64; 4],
    pub max_torque_over_cap: (f64, String),
    pub max_overrun: (f64, String),
    pub head_max_down_mps: f64,
    pub final_com_height_share: f64,
    pub final_speed_mps: f64,
    pub blew_up: bool,
    pub state_bytes: Vec<u8>,
    pub frames: Vec<Frame>,
    pub trace_summary: String,
}

fn head_lowest_point(
    aba: &Aba,
    states: &[(DVec3, DQuat, DVec3, DVec3)],
    head_idx: usize,
) -> (DVec3, f64) {
    let l = &aba.tree.links[head_idx];
    let (at, rot, v, w) = states[head_idx];
    let com = at + rot * (l.com - l.origin);
    let mut low_y = f64::INFINITY;
    let mut low_p = com;
    for s in &l.shapes {
        let c = at + rot * s.offset;
        let b = s.collider.aabb(c.as_vec3(), rot.as_quat(), 0.0);
        if f64::from(b.min.y) < low_y {
            low_y = f64::from(b.min.y);
            low_p = DVec3::new(
                f64::from(b.min.x + b.max.x) * 0.5,
                low_y,
                f64::from(b.min.z + b.max.z) * 0.5,
            );
        }
    }
    let vy = (v + w.cross(low_p - com)).y;
    (low_p, vy)
}

fn serialize_state(aba: &Aba) -> Vec<u8> {
    let mut out = Vec::with_capacity(1024);
    for v in [
        aba.root_at.x,
        aba.root_at.y,
        aba.root_at.z,
        aba.root_rot.x,
        aba.root_rot.y,
        aba.root_rot.z,
        aba.root_rot.w,
        aba.root_vel.w.x,
        aba.root_vel.w.y,
        aba.root_vel.w.z,
        aba.root_vel.v.x,
        aba.root_vel.v.y,
        aba.root_vel.v.z,
    ] {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for &x in &aba.q {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    for &x in &aba.qd {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    out
}

/// Runs one seeded fallen pose for up to `RUN_S` (plus a 0.2 s hold window once handed off).
pub fn run_pose(kind: PoseKind, tuning: Tuning, record_frames: bool) -> RunResult {
    run_aba(kind, spawn_pose(kind), tuning, record_frames)
}

fn run_aba(kind: PoseKind, mut aba: Aba, tuning: Tuning, record_frames: bool) -> RunResult {
    let mut stand = standing_cat(settings());
    let mut ctrl = Getup::new(&aba, &mut stand, tuning);
    ctrl.engage(&mut aba);

    let dt = 1.0 / PHYSICS_HZ;
    let substeps = settings().substeps;
    let h = dt / f64::from(substeps);
    let head_idx = aba.tree.index("head").expect("head link");
    let total_steps = ((RUN_S + 0.25) / dt).round() as usize;
    let frame_every = (PHYSICS_HZ as usize / CLIP_FPS).max(1);

    let mut stood_s = None;
    let mut handoff_s = None;
    let mut phase_s = [0.0f64; 4];
    let mut max_torque_over_cap = (0.0f64, String::new());
    let mut max_overrun = (0.0f64, String::new());
    let mut head_max_down_mps = 0.0f64;
    let mut blew_up = false;
    let mut frames = Vec::new();
    let mut trace_summary = String::new();

    for step in 0..total_steps {
        let t = step as f64 * dt;
        if step % (PHYSICS_HZ as usize / 2) == 0 {
            let st = aba.states();
            let pr = super::body_roll(st[aba.tree.index("pelvis").unwrap()].1).to_degrees();
            let tr = super::body_roll(st[aba.tree.index("thorax_2").unwrap()].1).to_degrees();
            let n_paws = aba
                .paw_forces
                .iter()
                .filter(|f| f.y > 0.05 * ctrl.weight())
                .count();
            let (_, com_t, _) = centre_of_mass(&aba, &st);
            let paws_t = ctrl.paws(&aba, &st);
            let paws_yt = paws_t.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
            let ht = (com_t.y - paws_yt) / ctrl.standing_com_m();
            trace_summary.push_str(&format!(
                " [{t:.1}s {}:p={pr:.0},t={tr:.0},n={n_paws},h={ht:.2}]",
                phase_label(ctrl.phase())
            ));
        }
        if record_frames && step % frame_every == 0 {
            let states = aba.states();
            let (_, com, _) = centre_of_mass(&aba, &states);
            frames.push(Frame {
                t,
                com,
                pose: states.iter().map(|s| (s.0, s.1)).collect(),
                phase: phase_label(ctrl.phase()),
            });
        }

        let status = ctrl.step(&mut aba, dt);
        if handoff_s.is_none() {
            match ctrl.phase() {
                Phase::RollToSternal { .. } => phase_s[0] += dt,
                Phase::Gather => phase_s[1] += dt,
                Phase::StandFore => phase_s[2] += dt,
                Phase::StandAll => phase_s[3] += dt,
                Phase::Standing | Phase::HandOff => {}
            }
        }
        if status == Status::HandOffToStance && handoff_s.is_none() {
            handoff_s = Some(t);
        }

        for _ in 0..substeps {
            let q0 = aba.q.clone();
            aba.step(h);

            // Check torque against Hill caps at the substep's end rate.
            for i in 1..aba.n() {
                if let Drive::Law { group: Some(g), .. } = aba.drives[i] {
                    let tau = aba.drive_torque[i];
                    let slack = aba.residual + 1e-9;
                    let mut cap_now = 0.0_f64;
                    for q in [q0[i], aba.q[i]] {
                        for w in [aba.qd[i] - slack, aba.qd[i], aba.qd[i] + slack] {
                            let [down, up] = aba.caps.caps_moving(i, g, q, w, 1.0, aba.cap_rates());
                            cap_now = cap_now.max(if tau >= 0.0 { up } else { down });
                        }
                    }
                    if cap_now.is_finite() && tau.abs() > 1e-9 {
                        let ratio = tau.abs() / cap_now.max(1e-9);
                        if ratio > max_torque_over_cap.0 {
                            max_torque_over_cap = (ratio, aba.tree.links[i].name.clone());
                        }
                    }
                }
            }
        }

        if !aba.root_at.is_finite()
            || aba.q.iter().any(|x| !x.is_finite())
            || aba.qd.iter().any(|x| x.abs() > 1e4 || !x.is_finite())
        {
            blew_up = true;
            break;
        }

        // Joint limit check.
        for (i, l) in aba.tree.links.iter().enumerate().skip(1) {
            let over = (aba.q[i] - l.hi).max(l.lo - aba.q[i]);
            if over > max_overrun.0 {
                max_overrun = (over, l.name.clone());
            }
        }

        let states = aba.states();
        // Head never driven into the ground: check downward velocity when head is within 2 cm of ground
        // after the first 0.08 s of active control (ignores initial falling velocity on tumbling pose).
        if t > 0.08 {
            let (hp, hvy) = head_lowest_point(&aba, &states, head_idx);
            let clear = hp.y - ground_under(&aba.obstacles, hp);
            if clear < 0.02 && hvy < 0.0 && -hvy > head_max_down_mps {
                head_max_down_mps = -hvy;
            }
        }

        if ctrl.is_standing(&aba, &states) {
            if stood_s.is_none() {
                stood_s = Some(t + dt);
            }
        } else {
            stood_s = None;
        }

        // Once handed off and held stably for 0.2 s, we can stop early.
        if let Some(ho) = handoff_s
            && t >= ho + 0.20
            && stood_s.is_some()
        {
            break;
        }
    }

    let states = aba.states();
    let (_, com, com_v) = centre_of_mass(&aba, &states);
    let paws = ctrl.paws(&aba, &states);
    let paws_y = paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
    let final_com_height_share = (com.y - paws_y) / ctrl.standing_com_m();
    let final_speed_mps = com_v.length();

    if record_frames {
        frames.push(Frame {
            t: ctrl.t,
            com,
            pose: states.iter().map(|s| (s.0, s.1)).collect(),
            phase: phase_label(ctrl.phase()),
        });
    }

    let state_bytes = serialize_state(&aba);
    RunResult {
        kind,
        tree: aba.tree,
        obstacles: aba.obstacles,
        stood_s,
        handoff_s,
        phase_s,
        max_torque_over_cap,
        max_overrun,
        head_max_down_mps,
        final_com_height_share,
        final_speed_mps,
        blew_up,
        state_bytes,
        frames,
        trace_summary,
    }
}

pub fn failures_within(r: &RunResult, max_s: f64) -> Vec<String> {
    let mut out = Vec::new();
    if r.blew_up {
        out.push("solver blew up".into());
    }
    match r.handoff_s {
        Some(t) if t <= max_s => {}
        other => out.push(format!(
            "did not re-stand within {max_s:.1}s (handoff={other:?}, stood={:?}, h={:.2}, v={:.2})",
            r.stood_s, r.final_com_height_share, r.final_speed_mps
        )),
    }
    if r.max_torque_over_cap.0 > 1.0 + CAP_TOL {
        out.push(format!(
            "torque/cap {:.4} on {}",
            r.max_torque_over_cap.0, r.max_torque_over_cap.1
        ));
    }
    if r.max_overrun.0 > RANGE_SLACK_RAD {
        out.push(format!(
            "joint overrun {:.4} rad on {}",
            r.max_overrun.0, r.max_overrun.1
        ));
    }
    if r.head_max_down_mps > MAX_HEAD_IMPACT_MPS {
        out.push(format!(
            "head driven into ground ({:.2} m/s > {MAX_HEAD_IMPACT_MPS:.2})",
            r.head_max_down_mps
        ));
    }
    if r.final_com_height_share < HEIGHT_SHARE {
        out.push(format!(
            "final COM height share {:.2} < {HEIGHT_SHARE:.2}",
            r.final_com_height_share
        ));
    }
    if r.final_speed_mps > STILL_MPS * 2.0 {
        out.push(format!("final speed {:.3} m/s", r.final_speed_mps));
    }
    out
}

pub fn failures(r: &RunResult) -> Vec<String> {
    failures_within(r, RUN_S)
}

/// Gated poses: each re-stands within the `RUN_S` window, within Hill caps and joint limits, without driving
/// the head into the ground, in every run of its round-off ensemble (`getup_pose_ensembles`), and no slower
/// than its `POSE_P95_S` baseline. Their time to hand-off is also a named measurement against the cited
/// `MAX_GETUP_S` (printed as `cited=PASS` or `cited=+x.xxs`): no direct timing of a cat getting up from its
/// side or back exists to gate on (see `MAX_GETUP_S`).
const GATED_POSES: [PoseKind; 13] = [
    PoseKind::LeftSideRest,
    PoseKind::RightSideRest,
    PoseKind::LeftSideTucked,
    PoseKind::RightSideSprawled,
    PoseKind::BackSupineLeft,
    PoseKind::BackSupineRight,
    PoseKind::BackSupineCenter,
    PoseKind::BellySprawledWide,
    PoseKind::BellySprawledFlat,
    PoseKind::ShoveForward,
    PoseKind::TumblingRoll,
    PoseKind::LedgeEdgeSide,
    PoseKind::PitchedHeadDown,
];

/// 95th-percentile hand-off time per gated pose over its 81-run `ROUNDOFF_EPS` ensemble with the time-scheduled
/// roll of #115 and no prop reflex, s, measured by `getup_pose_ensembles`' harness: the no-regression baseline.
/// `RightSideRest` capsized in 5 of those 81 runs (its p95 is over the other 76); `PitchedHeadDown` drove its
/// head into the ground in every run, so it has no baseline and gates on re-standing cleanly only.
const POSE_P95_S: [(PoseKind, f64); 12] = [
    (PoseKind::LeftSideRest, 2.90),
    (PoseKind::RightSideRest, 2.93),
    (PoseKind::LeftSideTucked, 2.89),
    (PoseKind::RightSideSprawled, 2.93),
    (PoseKind::BackSupineLeft, 2.90),
    (PoseKind::BackSupineRight, 2.90),
    (PoseKind::BackSupineCenter, 2.88),
    (PoseKind::BellySprawledWide, 1.52),
    (PoseKind::BellySprawledFlat, 1.43),
    (PoseKind::ShoveForward, 0.58),
    (PoseKind::TumblingRoll, 2.92),
    (PoseKind::LedgeEdgeSide, 2.90),
];

/// Poses that do not yet re-stand cleanly, tracked as named measurements in `getup_remaining_measurements` and
/// rendered in `getup_report` clips: `ShoveSideways` re-stands but drives the head into the ground.
const MEASUREMENT_POSES: [PoseKind; 1] = [PoseKind::ShoveSideways];

/// Runs `poses` and returns their failed checks.
fn run_gate_group(poses: &[PoseKind]) -> Vec<String> {
    let tuning = Tuning::default();
    let results: Vec<(PoseKind, RunResult)> = std::thread::scope(|s| {
        let handles: Vec<_> = poses
            .iter()
            .copied()
            .map(|kind| s.spawn(move || (kind, run_pose(kind, tuning, false))))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("gate worker panicked"))
            .collect()
    });
    let mut failed = Vec::new();
    for (kind, r) in results {
        let f = failures(&r);
        eprintln!(
            "{:<20} handoff={:<6} cited={:<8} [roll={:.2} gath={:.2} fore={:.2} rise={:.2}] stood={:<6} tau/cap={:.3}({}) over={:.4} head_v={:.2} h={:.2} v={:.3} -> {}",
            kind.name(),
            r.handoff_s
                .map_or_else(|| "-".into(), |x| format!("{x:.2}s")),
            match r.handoff_s {
                Some(t) if t <= MAX_GETUP_S => "PASS".to_string(),
                Some(t) => format!("+{:.2}s", t - MAX_GETUP_S),
                None => "-".into(),
            },
            r.phase_s[0],
            r.phase_s[1],
            r.phase_s[2],
            r.phase_s[3],
            r.stood_s.map_or_else(|| "-".into(), |x| format!("{x:.2}s")),
            r.max_torque_over_cap.0,
            r.max_torque_over_cap.1,
            r.max_overrun.0,
            r.head_max_down_mps,
            r.final_com_height_share,
            r.final_speed_mps,
            if f.is_empty() {
                "PASS".into()
            } else {
                f.join("; ")
            }
        );
        if !f.is_empty() {
            eprintln!("   trace:{}", r.trace_summary);
            failed.push(format!("{}: {}", kind.name(), f.join("; ")));
        }
    }
    failed
}

/// Gate: every gated pose re-stands cleanly (see `GATED_POSES`); times are measurements against the cited
/// `MAX_GETUP_S`.
#[test]
fn getup_gates() {
    let failed = run_gate_group(&GATED_POSES);
    assert!(failed.is_empty(), "\n{}", failed.join("\n"));
}

/// Named measurements for the remaining fallen poses that do not yet re-stand cleanly in every run.
#[test]
#[ignore = "measurement: remaining poses tracked for follow-up widening"]
fn getup_remaining_measurements() {
    let tuning = Tuning::default();
    for kind in MEASUREMENT_POSES {
        let r = run_pose(kind, tuning, false);
        let f = failures(&r);
        println!(
            "{:<20} handoff={:<6} [roll={:.2} gath={:.2} fore={:.2} rise={:.2}] stood={:<6} tau/cap={:.3}({}) over={:.4} head_v={:.2} h={:.2} v={:.3} -> {}",
            kind.name(),
            r.handoff_s
                .map_or_else(|| "-".into(), |x| format!("{x:.2}s")),
            r.phase_s[0],
            r.phase_s[1],
            r.phase_s[2],
            r.phase_s[3],
            r.stood_s.map_or_else(|| "-".into(), |x| format!("{x:.2}s")),
            r.max_torque_over_cap.0,
            r.max_torque_over_cap.1,
            r.max_overrun.0,
            r.head_max_down_mps,
            r.final_com_height_share,
            r.final_speed_mps,
            if f.is_empty() {
                "PASS".into()
            } else {
                f.join("; ")
            }
        );
    }
}

/// Gate: explicit hand-off API (`is_down`, `engage`, `ready_for_stance`, `weight`).
#[test]
fn getup_handoff_api() {
    let mut stand = standing_cat(settings());
    let mut fallen = spawn_pose(PoseKind::LeftSideRest);
    let mut ctrl = Getup::new(&fallen, &mut stand, Tuning::default());
    assert!(ctrl.weight() > 20.0);
    assert!(ctrl.is_down(&mut fallen));
    ctrl.engage(&mut fallen);
    assert!(!ctrl.ready_for_stance());
}

/// Mirrors an `Aba` state and its obstacles across the sagittal plane (`X = 0`),
/// starting from a clean solver cache so warm-start impulses from the unmirrored side don't bias step 0.
fn mirror_aba(src: &Aba) -> Aba {
    let mut dst = standing_cat(src.settings);
    dst.obstacles = src.obstacles.clone();
    dst.root_at = DVec3::new(-src.root_at.x, src.root_at.y, src.root_at.z);
    dst.root_rot = DQuat::from_xyzw(
        src.root_rot.x,
        -src.root_rot.y,
        -src.root_rot.z,
        src.root_rot.w,
    )
    .normalize();
    dst.root_vel.v = DVec3::new(-src.root_vel.v.x, src.root_vel.v.y, src.root_vel.v.z);
    dst.root_vel.w = DVec3::new(src.root_vel.w.x, -src.root_vel.w.y, -src.root_vel.w.z);
    dst.paw_forces = src.paw_forces;
    dst.paw_forces.swap(0, 1);
    dst.paw_forces.swap(2, 3);
    for f in &mut dst.paw_forces {
        f.x = -f.x;
    }
    dst.q = src.q.clone();
    dst.qd = src.qd.clone();
    for obs in &mut dst.obstacles {
        obs.at.x = -obs.at.x;
        obs.rot = DQuat::from_xyzw(obs.rot.x, -obs.rot.y, -obs.rot.z, obs.rot.w).normalize();
    }
    let n = dst.n();
    let mut visited = vec![false; n];
    for i in 1..n {
        if visited[i] {
            continue;
        }
        let name = &dst.tree.links[i].name;
        if let Some(stem) = name.strip_suffix("_l") {
            let pair_name = format!("{stem}_r");
            if let Some(j) = dst.tree.index(&pair_name) {
                let (ql, qr) = (src.q[i], src.q[j]);
                let (qdl, qdr) = (src.qd[i], src.qd[j]);
                dst.q[i] = qr;
                dst.q[j] = ql;
                dst.qd[i] = qdr;
                dst.qd[j] = qdl;
                visited[i] = true;
                visited[j] = true;
            }
        } else if !name.ends_with("_r") {
            // Axial hinge: pitch (X axis) keeps sign, roll/yaw (Z/Y axis) negates.
            let ax = dst.tree.links[i].axis;
            if ax.x.abs() < 0.5 {
                dst.q[i] = -src.q[i];
                dst.qd[i] = -src.qd[i];
            }
            visited[i] = true;
        }
    }
    dst
}

/// Gate: mirroring a gated pose across the sagittal plane (`X = 0`) gives the same outcome. Each pose and its
/// mirror run as an 81-run ensemble over `MIRROR_EPS`; both sides must re-stand cleanly in every run, and
/// their outcome mixes must agree: the two sides' hand-off times, pooled, split into modes at gaps over
/// `MODE_GAP_S`, and each mode's share on the two sides within a binomial bound, `|p_a − p_b| ≤ 3·√(2·p·(1 −
/// p)/n)` with `p` the pooled share (`binomial_mismatch`). Their median final COM height shares must agree
/// within 0.03. Skips `BackSupineCenter`, whose exact ±180° tie-break always rolls left.
///
/// Both sides are built by `mirror_aba` (the unmirrored side mirrored twice, which is exact), so both start with
/// the solver's warm-start caches empty. The solver steps a pose and its mirror as reflections (`aba::solver`'s
/// `mirror` test), but the get-up amplifies round-off, so their runs part within a second; with the prop reflex
/// (`Getup::drive_gather`) it ends in one of a few discrete outcomes about 0.1 s apart, and the gate compares
/// how often each side lands in each. Before the solver was symmetric, its left/right bias failed this check:
/// right-side-rest's slow mode took 37 of 81 runs against 1 of 81 mirrored.
#[test]
fn getup_mirror_symmetry() {
    let failed = mirror_failures();
    assert!(failed.is_empty(), "\n{}", failed.join("\n"));
}

/// `binomial_mismatch` catches the old solver's bias (right-side-rest's slow mode in 37 of 81 runs against
/// 1 of 81 mirrored) and passes a mix that differs by chance (40 against 44).
#[test]
fn the_outcome_mix_check_catches_a_bias() {
    let side = |slow: usize| -> Vec<f64> {
        (0..81)
            .map(|k| {
                if k < slow {
                    2.44
                } else {
                    2.30 + 1e-4 * k as f64
                }
            })
            .collect()
    };
    let biased = binomial_mismatch(&side(37), &side(1), 81);
    assert_eq!(biased.len(), 2, "{biased:?}");
    assert!(binomial_mismatch(&side(40), &side(44), 81).is_empty());
}

/// Hinge-rate scalings `1 ± eps` for `getup_mirror_symmetry`'s ensemble.
const MIRROR_EPS: [f64; 4] = [1e-6, 2e-6, 5e-6, 1e-5];

/// Hand-off times further apart than this start another outcome mode, s [E: the modes sit about 0.1 s apart].
const MODE_GAP_S: f64 = 0.04;

/// For each outcome mode of the hand-off times `a` and `b` (pooled, sorted, split at gaps over `MODE_GAP_S`),
/// a description of it if its shares of the `n` runs on each side differ by more than three standard
/// deviations of a pooled binomial, `3·√(2·p·(1 − p)/n)`.
fn binomial_mismatch(a: &[f64], b: &[f64], n: usize) -> Vec<String> {
    let mut pooled: Vec<(f64, bool)> = a
        .iter()
        .map(|&t| (t, false))
        .chain(b.iter().map(|&t| (t, true)))
        .collect();
    pooled.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut modes: Vec<Vec<(f64, bool)>> = Vec::new();
    for &(t, side) in &pooled {
        match modes.last_mut() {
            Some(mode) if t - mode.last().expect("a mode has a time").0 <= MODE_GAP_S => {
                mode.push((t, side))
            }
            _ => modes.push(vec![(t, side)]),
        }
    }
    let n = n as f64;
    modes
        .iter()
        .filter_map(|mode| {
            let on_b = mode.iter().filter(|m| m.1).count() as f64;
            let on_a = mode.len() as f64 - on_b;
            let (pa, pb) = (on_a / n, on_b / n);
            let p = (on_a + on_b) / (2.0 * n);
            let bound = 3.0 * (2.0 * p * (1.0 - p) / n).sqrt();
            ((pa - pb).abs() > bound).then(|| {
                format!(
                    "mode {:.2}–{:.2} s: {on_a} of {n} runs against {on_b} mirrored (bound ±{:.0} runs)",
                    mode[0].0,
                    mode[mode.len() - 1].0,
                    bound * n
                )
            })
        })
        .collect()
}

/// The median of `xs`.
fn median(xs: &mut [f64]) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs.get(xs.len() / 2).copied().unwrap_or(f64::NAN)
}

/// `getup_mirror_symmetry`'s checks.
fn mirror_failures() -> Vec<String> {
    let tuning = Tuning::default();
    let ensemble = roundoff_ensemble(&MIRROR_EPS);
    let poses: Vec<PoseKind> = GATED_POSES
        .iter()
        .copied()
        .filter(|&kind| kind != PoseKind::BackSupineCenter)
        .collect();
    let runs: Vec<(PoseKind, bool, RunResult)> = std::thread::scope(|s| {
        let handles: Vec<_> = poses
            .iter()
            .flat_map(|&kind| {
                ensemble
                    .iter()
                    .flat_map(move |&n| [(kind, false, n), (kind, true, n)])
            })
            .map(|(kind, mirrored, nudge)| {
                s.spawn(move || {
                    super::ROUNDOFF_NUDGE.set(nudge);
                    let raw = spawn_pose(kind);
                    let aba = if mirrored {
                        mirror_aba(&raw)
                    } else {
                        mirror_aba(&mirror_aba(&raw))
                    };
                    (kind, mirrored, run_aba(kind, aba, tuning, false))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("mirror symmetry worker panicked"))
            .collect()
    });
    let mut errs = Vec::new();
    for kind in poses {
        let side = |m: bool| {
            runs.iter()
                .filter(move |r| r.0 == kind && r.1 == m)
                .map(|r| &r.2)
        };
        let [(clean_a, mut t_a, mut h_a), (clean_b, mut t_b, mut h_b)] = [false, true].map(|m| {
            (
                side(m).filter(|r| failures(r).is_empty()).count(),
                side(m).filter_map(|r| r.handoff_s).collect::<Vec<_>>(),
                side(m)
                    .map(|r| r.final_com_height_share)
                    .collect::<Vec<_>>(),
            )
        });
        let p = |t: &mut Vec<f64>| if t.is_empty() { f64::NAN } else { p95(t) };
        let (ta, tb, ha, hb) = (p(&mut t_a), p(&mut t_b), median(&mut h_a), median(&mut h_b));
        let n = ensemble.len();
        eprintln!(
            "mirror {:<20} orig=(clean {clean_a}/{n} p95={ta:.2}s h={ha:.2}) mirr=(clean {clean_b}/{n} p95={tb:.2}s h={hb:.2})",
            kind.name()
        );
        if clean_a < n || clean_b < n {
            errs.push(format!(
                "{}: re-stood cleanly in {clean_a}/{n} runs, mirrored {clean_b}/{n}",
                kind.name()
            ));
        }
        for mode in binomial_mismatch(&t_a, &t_b, n) {
            errs.push(format!("{}: {mode}", kind.name()));
        }
        if (ha - hb).abs() > 0.03 || (ha - hb).is_nan() {
            errs.push(format!(
                "{}: median final COM height share mismatch ({ha:.3} vs {hb:.3})",
                kind.name()
            ));
        }
    }
    errs
}

/// Gate: a deterministic rerun is byte-identical.
#[test]
fn getup_deterministic() {
    let tuning = Tuning::default();
    for kind in [
        PoseKind::LeftSideRest,
        PoseKind::BackSupineCenter,
        PoseKind::TumblingRoll,
    ] {
        let a = run_pose(kind, tuning, false);
        let b = run_pose(kind, tuning, false);
        assert_eq!(
            a.state_bytes,
            b.state_bytes,
            "{}: rerun not byte-identical",
            kind.name()
        );
    }
}

/// CMA-ES search for Gather + Stand parameters on the current `RollPlan` so lateral, supine,
/// and tumbling poses all stand stably (< 2.5 s) with all 4 paws planted and zero mirror sensitivity.
#[test]
#[ignore = "offline CMA-ES roll tuner"]
fn tune_roll() {
    use super::{Pose, body_roll};
    use crate::physcat::cma::{Cma, Score};

    let def = Tuning::default();
    let x0 = vec![
        def.gather.scapula,
        def.gather.shoulder,
        def.gather.elbow,
        def.gather.hip,
        def.gather.knee,
        def.gather.ankle,
        def.gather_min_s,
        def.fore_lead_s,
        def.rise_s,
        def.rise_hz,
        def.horiz_center,
        def.horiz_damp,
    ];
    let mut cma = Cma::new(x0, 0.20, 14, 911);
    let _ = standing_cat(settings());
    let poses = [
        PoseKind::LeftSideRest,
        PoseKind::LeftSideTucked,
        PoseKind::BackSupineLeft,
        PoseKind::TumblingRoll,
    ];
    let substeps = settings().substeps;

    let eval_one = |cand: &[f64]| -> Score {
        let tuning = Tuning {
            gather: Pose {
                scapula: cand[0].clamp(-0.6, 1.5),
                shoulder: cand[1].clamp(-0.6, 1.8),
                elbow: cand[2].clamp(0.2, 2.1),
                hip: cand[3].clamp(-0.4, 1.4),
                knee: cand[4].clamp(-1.4, 0.6),
                ankle: cand[5].clamp(0.1, 1.8),
            },
            gather_min_s: cand[6].clamp(0.20, 0.48),
            fore_lead_s: cand[7].clamp(0.03, 0.16),
            rise_s: cand[8].clamp(0.18, 0.42),
            rise_hz: cand[9].clamp(2.2, 4.2),
            horiz_center: cand[10].clamp(4.0, 35.0),
            horiz_damp: cand[11].clamp(2.0, 14.0),
            ..def
        };
        let mut viol = 0.0;
        let mut eff = 0.0;
        for &kind in &poses {
            let mut aba = spawn_pose(kind);
            let mut stand = standing_cat(settings());
            let mut ctrl = Getup::new(&aba, &mut stand, tuning);
            ctrl.engage(&mut aba);
            let dt = 1.0 / PHYSICS_HZ;
            let h = dt / f64::from(substeps);
            let p_idx = aba.tree.index("pelvis").unwrap();
            let t_idx = aba.tree.index("thorax_2").unwrap();
            let h_idx = aba.tree.index("head").unwrap();
            let mut head_v = 0.0f64;
            let mut max_over = 0.0f64;
            let mut handoff_t = None;
            let steps = (3.0 / dt).round() as usize;
            for step in 0..steps {
                let t = step as f64 * dt;
                let st_res = ctrl.step(&mut aba, dt);
                for _ in 0..substeps {
                    aba.step(h);
                }
                if !aba.root_at.is_finite() || aba.q.iter().any(|x| !x.is_finite()) {
                    return Score {
                        violation: 1e4,
                        effort: 1e4,
                    };
                }
                for (i, l) in aba.tree.links.iter().enumerate().skip(1) {
                    max_over = max_over.max((aba.q[i] - l.hi).max(l.lo - aba.q[i]));
                }
                let st = aba.states();
                if t > 0.08 {
                    let (hp, hvy) = head_lowest_point(&aba, &st, h_idx);
                    if hp.y - ground_under(&aba.obstacles, hp) < 0.02 && hvy < 0.0 {
                        head_v = head_v.max(-hvy);
                    }
                }
                if st_res == Status::HandOffToStance {
                    handoff_t = Some(t);
                    break;
                }
            }
            let st = aba.states();
            let pr = body_roll(st[p_idx].1).abs();
            let tr = body_roll(st[t_idx].1).abs();
            let (_, com, com_v) = centre_of_mass(&aba, &st);
            let paws = ctrl.paws(&aba, &st);
            let paws_y = paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
            let h_share = (com.y - paws_y) / ctrl.standing_com_m();
            let n_paws = aba
                .paw_forces
                .iter()
                .filter(|f| f.y > 0.05 * ctrl.weight())
                .count();
            if let Some(ts) = handoff_t {
                eff += ts;
            } else {
                viol += (0.90 - h_share).max(0.0) * 2.5
                    + (4 - n_paws) as f64 * 0.20
                    + pr.max(tr) * 0.5
                    + (com_v.length() - 0.05).max(0.0);
                eff += 4.0 + (1.0 - h_share).max(0.0);
            }
            if head_v > 0.55 {
                viol += (head_v - 0.55) * 3.0;
            }
            if max_over > 0.008 {
                viol += (max_over - 0.008) * 100.0;
            }
        }
        Score {
            violation: viol,
            effort: eff,
        }
    };

    for g in 0..35 {
        let pop = cma.ask().to_vec();
        let scores: Vec<Score> = std::thread::scope(|s| {
            let handles: Vec<_> = pop.iter().map(|cand| s.spawn(|| eval_one(cand))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        cma.tell(&scores);
        let (_best_x, best_s) = cma.best.as_ref().unwrap();
        eprintln!(
            "gen {:02}: viol={:.4} eff={:.4} sigma={:.3}",
            g, best_s.violation, best_s.effort, cma.sigma
        );
        if best_s.violation == 0.0 && best_s.effort < 9.6 {
            eprintln!("CONVERGED at gen {g}!");
            break;
        }
    }
    if let Some((best_x, best_s)) = &cma.best {
        eprintln!("BEST viol={:.4} eff={:.4}", best_s.violation, best_s.effort);
        eprintln!(
            "gather = Pose {{ scapula: {:.3}, shoulder: {:.3}, elbow: {:.3}, hip: {:.3}, knee: {:.3}, ankle: {:.3} }}",
            best_x[0].clamp(-0.6, 1.5),
            best_x[1].clamp(-0.6, 1.8),
            best_x[2].clamp(0.2, 2.1),
            best_x[3].clamp(-0.4, 1.4),
            best_x[4].clamp(-1.4, 0.6),
            best_x[5].clamp(0.1, 1.8),
        );
        eprintln!(
            "gather_min_s={:.3} fore_lead_s={:.3} rise_s={:.3} rise_hz={:.3} horiz_center={:.2} horiz_damp={:.2}",
            best_x[6].clamp(0.20, 0.48),
            best_x[7].clamp(0.03, 0.16),
            best_x[8].clamp(0.18, 0.42),
            best_x[9].clamp(2.2, 4.2),
            best_x[10].clamp(4.0, 35.0),
            best_x[11].clamp(2.0, 14.0),
        );
    }
}

/// Report: writes side and end view GIFs for every pose, a PNG contact sheet, and `getup.md`.
#[test]
#[ignore = "a measurement: writes side/end clips, contact sheet and timing table"]
fn getup_report() {
    let out = std::env::var_os("PHYSCAT_GETUP_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("shots/getup"));
    std::fs::create_dir_all(&out).expect("create out dir");

    let tuning = Tuning::default();
    let mut results = Vec::new();
    let mut table = String::from(
        "| pose | handoff (s) | stood (s) | max tau/cap | max overrun (deg) | head impact (m/s) | final height share | gates |\n|---|---|---|---|---|---|---|---|\n",
    );

    for kind in ALL_POSES {
        let r = run_pose(kind, tuning, true);
        let f = failures(&r);
        table.push_str(&format!(
            "| {} | {} | {} | {:.3} ({}) | {:.2} ({}) | {:.2} | {:.2} | {} |\n",
            kind.name(),
            r.handoff_s.map_or("—".into(), |s| format!("{s:.2}")),
            r.stood_s.map_or("—".into(), |s| format!("{s:.2}")),
            r.max_torque_over_cap.0,
            r.max_torque_over_cap.1,
            r.max_overrun.0.to_degrees(),
            r.max_overrun.1,
            r.head_max_down_mps,
            r.final_com_height_share,
            if f.is_empty() {
                "pass".into()
            } else {
                f.join("; ")
            }
        ));

        for view in [View::Side, View::End] {
            let gif = out.join(format!("{}-{}.gif", kind.name(), view.name()));
            write_gif(
                &r.tree,
                &r.obstacles,
                &r.frames,
                view,
                kind.name(),
                (100 / CLIP_FPS) as u32,
                &gif,
            )
            .expect("write gif");
        }
        results.push(r);
    }

    // Contact sheet: 5 evenly spaced keyframes per pose.
    let tree = Tree::anatomy31();
    let rows: Vec<SheetRow<'_>> = results
        .iter()
        .map(|r| {
            let n = r.frames.len().max(1);
            let idxs = [0, n / 4, n / 2, (3 * n) / 4, n - 1];
            SheetRow {
                label: r.kind.name(),
                obstacles: &r.obstacles,
                frames: idxs.iter().map(|&i| &r.frames[i.min(n - 1)]).collect(),
            }
        })
        .collect();
    write_contact_sheet(&tree, &rows, &out.join("contact-sheet.png")).expect("contact sheet");
    std::fs::write(out.join("getup.md"), &table).expect("write getup.md");
    println!("{table}");
}

/// Scene-vs-`Live` (`AbaCat31`) parity test: runs the exact same seeded fallen poses through the
/// `getup::scenes` harness and through `Live::on31_from_aba` (the 31-body in-game `Harness` +
/// `control::Controller` + `AbaCat31` + `Getup` stack), asserting outcome and time-to-stand match.
#[test]
fn getup_live_parity() {
    use crate::physcat::control::Intent;
    use crate::physcat::{Live, gains};

    // Poses that start down (`is_down() == true` at t = 0) so `Live::on31` auto-engages get-up on
    // tick 0 just as `run_aba` does.
    let poses = [
        PoseKind::LeftSideRest,
        PoseKind::RightSideRest,
        PoseKind::LeftSideTucked,
        PoseKind::BackSupineLeft,
        PoseKind::BackSupineRight,
        PoseKind::BellySprawledFlat,
        PoseKind::BellySprawledWide,
        PoseKind::TumblingRoll,
        PoseKind::LedgeEdgeSide,
    ];
    let tuning = Tuning::default();
    let dt = 1.0 / PHYSICS_HZ;
    let max_steps = (3.5 * PHYSICS_HZ) as usize;

    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = poses
            .iter()
            .copied()
            .map(|kind| {
                s.spawn(move || {
                    let scene_res = run_pose(kind, tuning, false);
                    let mut aba = spawn_pose(kind);
                    // `spawn_pose` sets `substeps = 1` so `run_aba` can inspect every substep;
                    // restore `Settings::default().substeps` (2) so `Live::on31_from_aba` runs the
                    // same 2 substeps per 240 Hz step as `Live::on31` and `run_aba`.
                    aba.settings.substeps = settings().substeps;
                    let (mut live, getup) = Live::on31_from_aba(gains(), aba);
                    let mut live_handoff_s = None;
                    for step in 0..max_steps {
                        live.step(Intent::default());
                        let r = getup.get();
                        if r.handed_off_count > 0 {
                            live_handoff_s = Some((step + 1) as f64 * dt);
                            break;
                        }
                    }
                    (kind, scene_res.handoff_s, live_handoff_s, getup.get())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("parity worker panicked"))
            .collect()
    });

    let mut mismatches = Vec::new();
    for (kind, scene_t, live_t, r) in results {
        eprintln!(
            "parity {:<20} scene={:<8} live={:<8} eng={} ho={}",
            kind.name(),
            scene_t.map_or_else(|| "-".into(), |t| format!("{t:.2}s")),
            live_t.map_or_else(|| "-".into(), |t| format!("{t:.2}s")),
            r.engaged_count,
            r.handed_off_count,
        );
        match (scene_t, live_t) {
            (Some(st), Some(lt)) => {
                if (st - lt).abs() > 0.15 {
                    mismatches.push(format!(
                        "{}: scene={st:.2}s vs live={lt:.2}s (diff {:.2}s > 0.15s)",
                        kind.name(),
                        (st - lt).abs()
                    ));
                }
            }
            (st, lt) => {
                mismatches.push(format!(
                    "{}: outcome mismatch scene={st:?} vs live={lt:?}",
                    kind.name()
                ));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "scene vs Live::on31 parity mismatches:\n{}",
        mismatches.join("\n")
    );
}

/// In-game 31-body `Live::on31` get-up scenarios matching `src/physview.rs` (`physcat-shove-getup`,
/// `physcat-tip-left`, `physcat-tip-back`), each run as a round-off ensemble (`roundoff_ensemble`) so no verdict
/// hangs on one trajectory. Gates:
/// - every run engages get-up after the perturbation, hands off cleanly to `Standing` and stays upright through
///   6.0 s (the cat re-stands in 100% of the ensemble: no capsize);
/// - no regression: the ensemble's 95th-percentile time from fallen (`|roll| > 75°` or `com < 0.10 m`) to
///   hand-off is at most `INGAME_P95_S` plus `INGAME_P95_TOL_S`.
///
/// The time is also a named measurement against the cited `MAX_GETUP_S` (median and p95 printed).
#[test]
fn getup_ingame_live_scenarios() {
    let failed = ingame_verdicts();
    assert!(failed.is_empty(), "\n{}", failed.join("\n"));
}

/// Hinges whose rates the round-off ensembles scale (`ROUNDOFF_NUDGE`): spine, hips, shoulders, pelvis, neck,
/// a shank and a forearm.
const ROUNDOFF_LINKS: [&str; 10] = [
    "thorax_1",
    "femur_l",
    "humerus_r",
    "femur_r",
    "humerus_l",
    "pelvis",
    "neck_1",
    "tibia_l",
    "forearm_r",
    "lumbar_1",
];

/// Rate scalings `1 ± eps` in the round-off ensemble: about one to five ulps per tick.
const ROUNDOFF_EPS: [f64; 4] = [1e-14, 2e-14, 3e-14, 5e-14];

/// The round-off ensemble: the nominal run, then each `ROUNDOFF_LINKS` hinge's rate scaled by `1 ± eps` for
/// each `eps` in `epss` on every tick get-up sees.
fn roundoff_ensemble(epss: &[f64]) -> Vec<Option<(usize, f64)>> {
    let aba = spawn_pose(PoseKind::LeftSideRest);
    let mut out = vec![None];
    for name in ROUNDOFF_LINKS {
        let link = aba.tree.index(name).expect("round-off probe link");
        for &eps in epss {
            out.push(Some((link, 1.0 + eps)));
            out.push(Some((link, 1.0 - eps)));
        }
    }
    out
}

/// Main's 95th-percentile fallen-to-hand-off time per in-game scenario over the 81-run `ROUNDOFF_EPS` ensemble,
/// s: the time-scheduled roll of #115, measured by this test at the time it was written.
const INGAME_P95_S: [(&str, f64); 3] = [
    ("physcat-shove-getup", P95_SHOVE),
    ("physcat-tip-left", P95_TIP_LEFT),
    ("physcat-tip-back", P95_TIP_BACK),
];
const P95_SHOVE: f64 = 2.96;
const P95_TIP_LEFT: f64 = 3.27;
const P95_TIP_BACK: f64 = 2.95;

/// Tolerance on `INGAME_P95_S`, s [E]: one 20 Hz clip frame, about 2% of the times gated, and above the
/// 0.01–0.02 s the p95 moves between disjoint round-off ensembles.
const INGAME_P95_TOL_S: f64 = 0.05;

/// The 95th percentile of `xs` (nearest rank).
fn p95(xs: &mut [f64]) -> f64 {
    xs.sort_by(f64::total_cmp);
    let rank = ((0.95 * xs.len() as f64).ceil() as usize).clamp(1, xs.len());
    xs[rank - 1]
}

/// `getup_ingame_live_scenarios`' verdicts on the `ROUNDOFF_EPS` ensemble.
fn ingame_verdicts() -> Vec<String> {
    let starts: Vec<IngameStart> = roundoff_ensemble(&ROUNDOFF_EPS)
        .into_iter()
        .map(|n| (n, None))
        .collect();
    let runs = ingame_runs(&starts);
    let mut failed = Vec::new();
    for (case, main_p95) in INGAME_P95_S {
        let mine: Vec<_> = runs.iter().filter(|r| r.0 == case).collect();
        let clean = mine.iter().filter(|r| r.2.is_empty()).count();
        let mut times: Vec<f64> = mine.iter().filter_map(|r| r.1).collect();
        let p = if times.is_empty() {
            f64::NAN
        } else {
            p95(&mut times)
        };
        let med = times.get(times.len() / 2).copied().unwrap_or(f64::NAN);
        eprintln!(
            "ingame {case:<20} re-stood {clean}/{} runs; fallen to hand-off median {med:.2}s p95 {p:.2}s \
             (main p95 {main_p95:.2}s); vs cited {MAX_GETUP_S:.1}s: median over by {:.2}s (named measurement)",
            mine.len(),
            med - MAX_GETUP_S
        );
        if clean < mine.len() {
            failed.push(format!(
                "{case}: re-stood cleanly in {clean}/{} runs",
                mine.len()
            ));
            failed.extend(mine.iter().flat_map(|r| r.2.iter().cloned()));
        }
        if p > main_p95 + INGAME_P95_TOL_S || p.is_nan() {
            failed.push(format!(
                "{case}: p95 fallen to hand-off {p:.2}s > main's {main_p95:.2}s + {INGAME_P95_TOL_S:.2}s"
            ));
        }
    }
    failed
}

/// Runs each in-game scenario once per `nudges` entry (installed as that worker's `ROUNDOFF_NUDGE`) and
/// returns each run's scenario, fallen-to-hand-off time and failed checks.
fn ingame_runs(starts: &[IngameStart]) -> Vec<(&'static str, Option<f64>, Vec<String>)> {
    use crate::physcat::control::Intent;
    use crate::physcat::plant::Layout;
    use crate::physcat::{Live, gains};

    let cases: [(&'static str, Option<Vec3>, Option<f32>); 3] = [
        ("physcat-shove-getup", Some(Vec3::new(0.5, 0.0, 0.0)), None),
        // physview's `TIP_SIDE_NMS`, which says why 0.60.
        ("physcat-tip-left", None, Some(0.60)),
        ("physcat-tip-back", None, Some(0.62)),
    ];
    let dt = 1.0 / PHYSICS_HZ;
    let total = (6.0 * PHYSICS_HZ) as usize;
    let trigger = (1.0 * PHYSICS_HZ) as usize;

    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = cases
            .iter()
            .copied()
            .flat_map(|c| starts.iter().map(move |&n| (c, n)))
            .map(|((name, shove, tip), (nudge, posture))| {
                s.spawn(move || {
                    super::ROUNDOFF_NUDGE.set(nudge);
                    super::ENGAGE_POSTURE.set(posture);
                    let (mut live, _next, getup) = Live::on31(gains(), &Layout::default());
                    let mut first_engage_s = None;
                    let mut first_handoff = None;
                    let mut phase_s = [0.0f64; 4];
                    let mut roll_retries = 0usize;
                    let mut prev_phase = Phase::Standing;
                    let mut prev_dir = 0.0f64;
                    let mut eng_roll_deg = 0.0f64;
                    let mut eng_com_m = 0.0f64;
                    let mut first_low_s = None;
                    for step in 0..total {
                        if step == trigger {
                            if let Some(dv) = shove {
                                live.push(dv);
                            }
                            if let Some(tau) = tip {
                                let axis =
                                    live.segments()[crate::physcat::body::REAR].rot * Vec3::Z;
                                live.torque_impulse(axis * tau);
                            }
                        }
                        live.step(Intent::default());
                        let r = getup.get();
                        let t = (step + 1) as f64 * dt;
                        if first_engage_s.is_none() && r.engaged_count > 0 {
                            first_engage_s = Some(t);
                            if let Some(d) = r.down {
                                eng_roll_deg = d.roll_rad.to_degrees();
                                eng_com_m = d.com_above_paws_m;
                            }
                        }
                        if first_engage_s.is_some() && first_handoff.is_none() {
                            if let Some(d) = r.down
                                && first_low_s.is_none()
                                && (d.com_above_paws_m < 0.10
                                    || d.roll_rad.abs() > 75.0_f64.to_radians())
                            {
                                first_low_s = Some(t);
                            }
                            match r.phase {
                                Phase::RollToSternal { dir, .. } => {
                                    phase_s[0] += dt;
                                    if matches!(prev_phase, Phase::RollToSternal { .. })
                                        && (dir - prev_dir).abs() > 0.5
                                    {
                                        roll_retries += 1;
                                    }
                                    prev_dir = dir;
                                }
                                Phase::Gather => phase_s[1] += dt,
                                Phase::StandFore => phase_s[2] += dt,
                                Phase::StandAll => phase_s[3] += dt,
                                Phase::Standing | Phase::HandOff => {}
                            }
                            prev_phase = r.phase;
                        }
                        if first_handoff.is_none() && r.handed_off_count > 0 {
                            first_handoff = Some((t, r));
                        }
                    }
                    (
                        name,
                        nudge.is_none() && posture.is_none(),
                        first_engage_s,
                        first_low_s,
                        eng_roll_deg,
                        eng_com_m,
                        phase_s,
                        roll_retries,
                        first_handoff,
                        getup.get(),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("live scenario worker panicked"))
            .collect()
    });

    let mut out = Vec::new();
    for (name, nominal, eng_s, low_s, eng_roll_deg, eng_com_m, phase_s, roll_retries, ho, end_r) in
        results
    {
        let mut failed = Vec::new();
        let mut fallen_dt = None;
        let end_d = end_r.down.expect("down state reported");
        let dur_str = match (eng_s, ho) {
            (Some(e), Some((h, _))) => format!("{:.2}s", h - e),
            _ => "-".into(),
        };
        let ho_str = ho.map_or_else(
            || "-".into(),
            |(t, r)| {
                let d = r.down.unwrap();
                format!(
                    "{t:.2}s(roll={:+.1}°,paws={},com={:.3}m)",
                    d.roll_rad.to_degrees(),
                    d.paws_loaded,
                    d.com_above_paws_m
                )
            },
        );
        if nominal {
            eprintln!(
                "ingame {:<20} engage={:<6}(r={:+.0}°,h={:.2}m) low={:<6} dt={:<6} [roll={:.2}({roll_retries}) gath={:.2} fore={:.2} rise={:.2}] handoff={:<32} end={:?}(roll={:+.1}°,paws={},com={:.3}m)",
                name,
                eng_s.map_or_else(|| "-".into(), |t| format!("{t:.2}s")),
                eng_roll_deg,
                eng_com_m,
                low_s.map_or_else(|| "-".into(), |t| format!("{t:.2}s")),
                dur_str,
                phase_s[0],
                phase_s[1],
                phase_s[2],
                phase_s[3],
                ho_str,
                end_r.phase,
                end_d.roll_rad.to_degrees(),
                end_d.paws_loaded,
                end_d.com_above_paws_m,
            );
        }
        if end_r.engaged_count == 0 {
            failed.push(format!("{name}: never engaged get-up"));
        }
        match ho {
            None => failed.push(format!("{name}: never handed off to stance within 6.0 s")),
            Some((ho_s, r)) => {
                fallen_dt = low_s.map(|ls| ho_s - ls);
                let d = r.down.unwrap();
                if d.roll_rad.abs() > 25.0_f64.to_radians()
                    || d.com_above_paws_m < 0.19
                    || d.paws_loaded < 4
                {
                    failed.push(format!(
                        "{name}: hand-off state not standing (roll={:+.1}°, paws={}, com={:.3}m)",
                        d.roll_rad.to_degrees(),
                        d.paws_loaded,
                        d.com_above_paws_m,
                    ));
                }
            }
        }
        if end_r.active
            || end_d.roll_rad.abs() > 25.0_f64.to_radians()
            || end_d.com_above_paws_m < 0.19
        {
            failed.push(format!(
                "{name}: did not stay upright through 6.0 s (active={}, roll={:+.1}°, com={:.3}m)",
                end_r.active,
                end_d.roll_rad.to_degrees(),
                end_d.com_above_paws_m,
            ));
        }
        if phase_s[1] > GATHER_STALL_S {
            failed.push(format!(
                "{name}: stalled in Gather ({:.2}s > {GATHER_STALL_S:.2}s)",
                phase_s[1]
            ));
        }
        out.push((name, fallen_dt, failed));
    }
    out
}

/// One in-game run's start: its `ROUNDOFF_NUDGE` and its `ENGAGE_POSTURE`.
type IngameStart = (Option<(usize, f64)>, Option<[f64; 3]>);

/// Total time in `Gather` before hand-off past which an in-game run counts as stalled, s: the controller's own
/// 1.2 s Gather failure limit, after which it aborts and retries.
const GATHER_STALL_S: f64 = 1.2;

/// Start-posture shares for `getup_ingame_postures`, each a share of its hinges' range (see `ENGAGE_POSTURE`):
/// lumbar flex at half its range either way, trunk roll at 0.45 of the lumbar and thoracic roll ranges either
/// way (about 40° of pelvis-to-thorax twist at engage), tail pitch at 0.4 of its range either way.
const POSTURE_FLEX: [f64; 3] = [-0.5, 0.0, 0.5];
const POSTURE_ROLL: [f64; 3] = [-0.45, 0.0, 0.45];
const POSTURE_TAIL: [f64; 3] = [-0.4, 0.0, 0.4];

/// Every combination of `POSTURE_FLEX`, `rolls` and `POSTURE_TAIL` as in-game starts.
fn posture_starts(rolls: [f64; 3]) -> Vec<IngameStart> {
    let mut starts = Vec::new();
    for flex in POSTURE_FLEX {
        for roll in rolls {
            for tail in POSTURE_TAIL {
                starts.push((None, Some([flex, roll, tail])));
            }
        }
    }
    starts
}

/// Runs the in-game scenarios from `starts`, prints each scenario's clean count, and returns the failures.
fn posture_failures(starts: &[IngameStart]) -> Vec<String> {
    let runs = ingame_runs(starts);
    let mut failed = Vec::new();
    for (case, _) in INGAME_P95_S {
        let mine: Vec<_> = runs.iter().filter(|r| r.0 == case).collect();
        let clean = mine.iter().filter(|r| r.2.is_empty()).count();
        eprintln!("posture {case:<20} re-stood cleanly {clean}/{}", mine.len());
        for (r, start) in mine.iter().zip(starts) {
            if !r.2.is_empty() {
                failed.push(format!("{:?}: {}", start.1, r.2.join("; ")));
            }
        }
    }
    failed
}

/// Gate: the in-game get-up does not depend on its start posture. Each in-game scenario runs from every
/// combination of `POSTURE_FLEX`, `POSTURE_ROLL` and `POSTURE_TAIL` set at engage (27 starts, 81 runs), and
/// every run re-stands and stays upright with no capsize and no `Gather` stall (`GATHER_STALL_S`).
#[test]
fn getup_ingame_postures() {
    let failed = posture_failures(&posture_starts(POSTURE_ROLL));
    assert!(failed.is_empty(), "\n{}", failed.join("\n"));
}

/// Named measurement: the twisted-chest corner past `POSTURE_ROLL`. At trunk roll ±0.5 of range (about 45° of
/// pelvis-to-thorax twist) the shove fails 2 of 27 starts, both with the lumbar flexed (-0.5) and the trunk
/// rolled +0.5: the pelvis levels but the thorax stays at 18-19° with the chest on the floor; the one loaded
/// downhill fore paw carries only 0.07-0.12 of body weight of its levelling push and the uphill fore paw is off
/// the floor, so `Gather` neither reaches its 18° exit band nor clears its tuck (which needs both girdles under
/// 15°), and stalls.
#[test]
#[ignore = "measurement: twisted-chest start postures past the gated range"]
fn getup_ingame_twisted_chest_measurement() {
    let failed = posture_failures(&posture_starts([-0.5, 0.0, 0.5]));
    for f in &failed {
        println!("{f}");
    }
}

/// Regression test for single-owner hand-off: `physcat-tip-back` engages get-up, hands off to the
/// stance controller (which resets from a fresh stance state), and stays standing for 3.0 s after
/// hand-off without re-engaging get-up or tipping.
#[test]
fn getup_tip_back_stays_standing_after_handoff() {
    use crate::physcat::control::Intent;
    use crate::physcat::plant::Layout;
    use crate::physcat::{Live, gains};

    let (mut live, _next, getup) = Live::on31(gains(), &Layout::default());
    let dt = 1.0 / PHYSICS_HZ;
    let trigger = (1.0 * PHYSICS_HZ) as usize;
    let max_handoff_steps = (6.0 * PHYSICS_HZ) as usize;
    let hold_steps = (3.0 * PHYSICS_HZ) as usize;

    let mut handoff_step = None;
    for step in 0..max_handoff_steps {
        if step == trigger {
            let axis = live.segments()[crate::physcat::body::REAR].rot * Vec3::Z;
            live.torque_impulse(axis * 0.62);
        }
        live.step(Intent::default());
        if getup.get().handed_off_count > 0 {
            handoff_step = Some(step);
            break;
        }
    }
    let ho_step = handoff_step.expect("tip-back should hand off to stance within 6.0 s");
    let ho_s = (ho_step + 1) as f64 * dt;

    let mut max_roll_deg = 0.0f64;
    let mut min_com_m = f64::INFINITY;
    for step in 0..hold_steps {
        live.step(Intent::default());
        let r = getup.get();
        let d = r.down.expect("down state reported");
        max_roll_deg = max_roll_deg.max(d.roll_rad.abs().to_degrees());
        min_com_m = min_com_m.min(d.com_above_paws_m);
        assert!(
            !r.active,
            "tip-back re-engaged get-up {:.2}s after hand-off (t={:.2}s, roll={:+.1}°, com={:.3}m)",
            (step + 1) as f64 * dt,
            ho_s + (step + 1) as f64 * dt,
            d.roll_rad.to_degrees(),
            d.com_above_paws_m,
        );
        assert!(
            d.roll_rad.abs() <= 25.0_f64.to_radians() && d.com_above_paws_m >= 0.19,
            "tip-back lost stance {:.2}s after hand-off (roll={:+.1}°, com={:.3}m)",
            (step + 1) as f64 * dt,
            d.roll_rad.to_degrees(),
            d.com_above_paws_m,
        );
    }
    eprintln!(
        "tip-back post-handoff 3.0s hold: handoff={ho_s:.2}s max_roll={max_roll_deg:.1}° min_com={min_com_m:.3}m -> PASS"
    );
}

/// Gate: every gated pose re-stands cleanly in all 81 runs of its round-off ensemble (`roundoff_ensemble` over
/// `ROUNDOFF_EPS`: no capsize hides behind one lucky trajectory), and the ensemble's 95th-percentile hand-off
/// time is at most its `POSE_P95_S` baseline plus `INGAME_P95_TOL_S`.
#[test]
fn getup_pose_ensembles() {
    let tuning = Tuning::default();
    let ensemble = roundoff_ensemble(&ROUNDOFF_EPS);
    let runs: Vec<(PoseKind, RunResult)> = std::thread::scope(|s| {
        let handles: Vec<_> = GATED_POSES
            .iter()
            .flat_map(|&kind| ensemble.iter().map(move |&nudge| (kind, nudge)))
            .map(|(kind, nudge)| {
                s.spawn(move || {
                    super::ROUNDOFF_NUDGE.set(nudge);
                    (kind, run_pose(kind, tuning, false))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("pose ensemble worker panicked"))
            .collect()
    });
    let mut failed = Vec::new();
    for kind in GATED_POSES {
        let mine: Vec<&RunResult> = runs.iter().filter(|r| r.0 == kind).map(|r| &r.1).collect();
        let bad: Vec<String> = mine
            .iter()
            .map(|r| failures(r))
            .filter(|f| !f.is_empty())
            .map(|f| f.join("; "))
            .collect();
        let mut times: Vec<f64> = mine.iter().filter_map(|r| r.handoff_s).collect();
        let p = if times.is_empty() {
            f64::NAN
        } else {
            p95(&mut times)
        };
        let base = POSE_P95_S.iter().find(|b| b.0 == kind).map(|b| b.1);
        let n = mine.len();
        eprintln!(
            "pose {:<20} re-stood cleanly {}/{n}; hand-off p95 {p:.2}s (baseline {})",
            kind.name(),
            n - bad.len(),
            base.map_or_else(|| "-".into(), |b| format!("{b:.2}s"))
        );
        if let Some(first) = bad.first() {
            failed.push(format!(
                "{}: {} of {n} runs failed, first: {first}",
                kind.name(),
                bad.len()
            ));
        }
        if let Some(b) = base
            && (p > b + INGAME_P95_TOL_S || p.is_nan())
        {
            failed.push(format!(
                "{}: hand-off p95 {p:.2}s > baseline {b:.2}s + {INGAME_P95_TOL_S:.2}s",
                kind.name()
            ));
        }
    }
    assert!(failed.is_empty(), "\n{}", failed.join("\n"));
}

/// Measurement: ground-roll duration (engage to first `Gather`) and the gather tuck, for every pose and its
/// mirror. For the tuck it reports which condition cleared it (limbs reached the tuck angles, or the 0.40 s
/// fallback) and how many paws carried more than `TOUCH_BW` of body weight while it ran.
#[test]
#[ignore = "a measurement: roll duration distribution and gather tuck unloading"]
fn getup_roll_measurement() {
    use crate::physcat::landing::TOUCH_BW;
    let tuning = Tuning::default();
    let rows: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = ALL_POSES
            .iter()
            .flat_map(|&kind| [(kind, false), (kind, true)])
            .map(|(kind, mirrored)| {
                s.spawn(move || {
                    let raw = spawn_pose(kind);
                    let mut aba = if mirrored {
                        mirror_aba(&raw)
                    } else {
                        mirror_aba(&mirror_aba(&raw))
                    };
                    let substeps = settings().substeps;
                    let mut stand = standing_cat(settings());
                    let mut ctrl = Getup::new(&aba, &mut stand, tuning);
                    ctrl.engage(&mut aba);
                    let dt = 1.0 / PHYSICS_HZ;
                    let mut roll_s = 0.0;
                    let mut rolled = false;
                    let mut roll_end = None;
                    let mut tuck = (0usize, 0usize, 0usize);
                    let mut tuck_s = 0.0;
                    let mut tuck_by = "-";
                    for _ in 0..(RUN_S / dt) as usize {
                        let was_tucked = ctrl.gather_tucked;
                        let in_gather = ctrl.phase() == Phase::Gather;
                        ctrl.step(&mut aba, dt);
                        if let Phase::RollToSternal { .. } = ctrl.phase() {
                            rolled = true;
                            if roll_end.is_none() {
                                roll_s += dt;
                            }
                        } else if rolled && roll_end.is_none() {
                            roll_end = Some(roll_s);
                        }
                        if in_gather && ctrl.phase() == Phase::Gather && !was_tucked {
                            tuck_s += dt;
                            let loaded = aba
                                .paw_forces
                                .iter()
                                .filter(|f| f.y > TOUCH_BW * ctrl.weight())
                                .count();
                            tuck = (tuck.0 + loaded, tuck.1 + 1, tuck.2.max(loaded));
                            if ctrl.gather_tucked {
                                tuck_by = if ctrl.phase_t > 0.40 { "timer" } else { "angles" };
                            }
                        }
                        for _ in 0..substeps {
                            aba.step(dt / f64::from(substeps));
                        }
                        if ctrl.ready_for_stance() {
                            break;
                        }
                    }
                    format!(
                        "{:<20} {:<4} roll={:<6} tuck={:.2}s by={:<6} paws_loaded mean={:.1} max={}",
                        kind.name(),
                        if mirrored { "mirr" } else { "orig" },
                        match (rolled, roll_end) {
                            (false, _) => "-".into(),
                            (true, Some(t)) => format!("{t:.2}s"),
                            (true, None) => "stuck".into(),
                        },
                        tuck_s,
                        tuck_by,
                        tuck.0 as f64 / tuck.1.max(1) as f64,
                        tuck.2
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("worker"))
            .collect()
    });
    for r in rows {
        println!("{r}");
    }
}
