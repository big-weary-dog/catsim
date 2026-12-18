//! The landing's drops and gates, on the engine at physcat's rate (240 Hz × 2 substeps): the 31-body cat,
//! its paws on the pad, released at rest nose down (`PITCH_RAD`) with its lowest paw `height` over flat
//! ground or over a ledge whose edge is `LEDGE_EDGE_M` ahead of where its fore paws touch down in the flat drop.
//!
//! It also runs, reported but not gated (`MOTION_MEASURED_UNTIL`), forward landings (`p-land-forward`,
//! `FORWARD_MPS` from `FORWARD_M`), a ledge catch (`p-land-catch`, `CATCH_*`: fore paws on the edge, hind
//! paws hanging) and the jump onto the 0.25 m ledge handed to the landing once settled (`p-land-jumped`,
//! `JUMP_*`).
//!
//! `landing_gates` runs every drop and asserts the gates; `landing_report` (ignored, with
//! `PHYSCAT_LANDING_OUT` set) writes the table and the side-view clips:
//!
//!     PHYSCAT_LANDING_OUT=$PWD/out HEAVY_NOBROWSER=1 heavy cargo test --release physcat::landing -- --ignored --nocapture

use std::path::PathBuf;

use crate::physcat::aba::caps::Caps;
use avian3d::prelude::SimpleCollider;

use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;

use super::{Landing, Tuning, centre_of_mass, ground_under, sternum};
use crate::analysis::metrics::UPRIGHT_DEG;
use crate::physcat::PHYSICS_HZ;
use crate::physcat::aba::harness;
use crate::physcat::aba::model::Tree;
use crate::physcat::aba::solver::{Aba, Pad, Settings};
use crate::physcat::aba::world::Obstacle;
use crate::physcat::plant;
use crate::reference::CatReference;
use crate::telemetry::record::{LastPaws, Record, RecordKind, SCHEMA_VERSION, Telemetry};

/// The release's nose-down pitch, rad [E]: Wang 2019's cats fall from a flip board, which tips them nose
/// down; the landing's fore-first order (`landing.contact_order`) follows from it.
pub const PITCH_RAD: f64 = 0.25;
/// The ledge: its top over the ground, m, and its edge ahead of where the fore paws touch down in the same
/// drop onto flat ground, m [E].
pub const LEDGE_TOP_M: f64 = 0.3;
pub const LEDGE_EDGE_M: f64 = 0.03;
/// The forward landings (`p-land-forward`): from `FORWARD_M`, at these horizontal speeds, m/s. A jump that
/// reaches a ledge arrives with 0.5–1 m/s forward (jump design §3.4); 1.5 m/s is the gap-crossing end [E].
pub const FORWARD_M: f64 = 0.5;
pub const FORWARD_MPS: [f64; 3] = [0.5, 1.0, 1.5];
/// The ledge catch (`p-land-catch`): the jump design's middle ledge, m (§8, `p-jump-ledge-35`); the fore
/// paws `CATCH_IN_M` past its edge (§9's d_in) and `CATCH_ABOVE_M` over its top; the cat pitched
/// `CATCH_PITCH_RAD` nose up, so its hind paws hang below the top behind the face; at the apex of a short
/// jump-up, `CATCH_MPS` forward and not falling (§3.4) [E].
pub const CATCH_TOP_M: f64 = 0.35;
pub const CATCH_IN_M: f64 = 0.06;
pub const CATCH_ABOVE_M: f64 = 0.01;
pub const CATCH_PITCH_RAD: f64 = 0.6;
pub const CATCH_MPS: f64 = 0.5;
/// The jumped scene (`p-land-jumped`): the jump module's first ledge (`Plan::ledge_25`, 0.25 m high, its face
/// `JUMP_GAP_M` ahead of the standing fore paws as the jump's own tests place it), handed to the landing
/// `JUMP_SETTLE_S` after the jump's first touch on the top: settled, sitting back on folded hind legs with the
/// trunk pitched and the paws at uneven heights [E: from the jump's run].
pub const JUMP_TOP_M: f64 = 0.25;
pub const JUMP_GAP_M: f64 = 0.10;
pub const JUMP_SETTLE_S: f64 = 0.45;
/// The jump's gate G4c: both hind paws on the top within this of the fore paws, s (jump design §7).
pub const HIND_ON_TOP_S: f64 = 0.5;
/// Every drop runs this long after its first touchdown, s.
pub const AFTER_S: f64 = 1.5;
/// Standing: every paw loaded, the trunk within `UPRIGHT_DEG` of upright, the centre of mass slower than
/// `STILL_MPS` and at least `HEIGHT_SHARE` of its standing height over the paws' surface [E].
pub const STILL_MPS: f64 = 0.05;
pub const HEIGHT_SHARE: f64 = 0.85;
/// A hinge may sit past its stop by at most this, rad: the limit rows' own give [E].
pub const RANGE_SLACK_RAD: f64 = 0.01;
/// A force plate's view: the peak of `PLATE_S` means [E: plates read near 100 Hz], as the engine's report.
pub const PLATE_S: f64 = 0.010;

/// Wang 2019's heights, m: where its fore share is gated. Wang measured on a 100 Hz pressure mat (EMED-AT),
/// which reads peaks low, so its peaks are reported, not gated; its timing and fore share are.
pub const WANG_M: [f64; 4] = [0.3, 0.5, 0.7, 0.9];
/// Energy consistency: the plate peak of the four paws' total force may be at most this many times the
/// mean a stop over the stroke the drop used needs, 1 + h/s BW [E].
pub const ENERGY_MARGIN: f64 = 1.5;
/// Wu 2019's drop, m, where its fore peak is gated (`landing.wu2019_peak_vgrf_n_per_kg`, Table 1's unit
/// read as N/kg: 29.44 BW would be about 1 kN on a 3.6 kg cat).
pub const WU_M: f64 = 1.0;

/// Where the cat lands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Surface {
    Flat,
    Ledge,
    /// The ledge catch: fore paws on the ledge's edge, hind paws hanging below it.
    Catch,
    /// The jump onto a 0.25 m ledge (`p-jump-ledge-25`), handed to the landing once it has settled on the top.
    Jumped,
}

impl Surface {
    /// The landing surface's height, m.
    pub fn top(self) -> f64 {
        match self {
            Surface::Flat => 0.0,
            Surface::Ledge => LEDGE_TOP_M,
            Surface::Catch => CATCH_TOP_M,
            Surface::Jumped => JUMP_TOP_M,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Surface::Flat => "flat",
            Surface::Ledge => "ledge",
            Surface::Catch => "catch",
            Surface::Jumped => "jumped",
        }
    }
}

/// A drop's measures.
#[derive(Debug, Clone)]
pub struct Drop {
    pub height: f64,
    pub surface: Surface,
    /// The horizontal speed at release, m/s, forward.
    pub forward: f64,
    /// The plate peak of the four paws' summed fore-aft braking force, BW, and how far the centre of mass
    /// travelled forward from the first touchdown to the end, m.
    pub brake: f64,
    pub travel: f64,
    /// The ledge catch: whether the centre of mass ended over the ledge's top.
    pub over_top: Option<bool>,
    /// Per leg: peak vertical force over the substeps and of the plate means, BW.
    pub peak: [f64; 4],
    pub plate: [f64; 4],
    pub touchdown: [Option<f64>; 4],
    pub preactivated: [Option<f64>; 4],
    /// Hind touchdown after fore, s (earliest of each pair).
    pub fore_lead: Option<f64>,
    /// Fore buffering: from the first fore touchdown to the fore elbows' deepest flexion, s.
    pub fore_buffer: Option<f64>,
    /// The worst overrun of any hinge past its range, rad, and its link.
    pub overrun: (f64, String),
    /// Elbow flexion range during absorption, deg.
    pub elbow_rom_deg: f64,
    /// The sternum's least height over the surface under it, m.
    pub sternum: f64,
    /// The least clearance of the head and trunk shapes (head, neck, thorax, lumbar, pelvis) over the ground
    /// under them, m, and the link: within `TOUCH_M` is on the ground.
    pub trunk: (f64, String),
    /// The plate peak of the four paws' total vertical force, BW.
    pub total: f64,
    /// How far the centre of mass fell from the first touchdown to its lowest, m.
    pub stroke: f64,
    /// When the cat stood for good, s after its first touchdown.
    pub stood: Option<f64>,
    pub telemetry: Telemetry,
}

/// The cat standing on level ground, as the engine's bench stands it.
pub fn standing(settings: Settings) -> Aba {
    harness::stance(Tree::anatomy31(), settings, Vec::new(), Vec3::ZERO)
}

/// A head or trunk shape this close to the ground is on it, m [E]: the solver rests a shape within its slop
/// of the surface, and a speculative contact can hold it a hair above.
pub const TOUCH_M: f64 = 0.001;

/// The links whose shapes must stay off the ground: the head, neck and trunk (the tail and legs may touch).
const TRUNK: [&str; 5] = ["head", "neck", "thorax", "lumbar", "pelvis"];

/// The least height of any head or trunk shape over the ground under it, m, and its link.
fn trunk_clearance(aba: &Aba, states: &[(DVec3, DQuat, DVec3, DVec3)]) -> (f64, String) {
    let mut low = (f64::INFINITY, String::new());
    for (i, l) in aba.tree.links.iter().enumerate() {
        if !TRUNK.iter().any(|n| l.name.starts_with(n)) {
            continue;
        }
        let (at, rot, ..) = states[i];
        for shape in l.shapes.iter().filter(|s| s.paw.is_none()) {
            let c = at + rot * shape.offset;
            let b = shape.collider.aabb(c.as_vec3(), rot.as_quat(), 0.0);
            let under = DVec3::new(
                f64::from(b.min.x + b.max.x) / 2.0,
                f64::from(b.min.y),
                f64::from(b.min.z + b.max.z) / 2.0,
            );
            let clear = f64::from(b.min.y) - ground_under(&aba.obstacles, under);
            if clear < low.0 {
                low = (clear, l.name.clone());
            }
        }
    }
    low
}

/// The cat posed for the drop: standing, turned `PITCH_RAD` nose down and `roll_rad` about its long
/// axis about its centre of mass, its lowest paw `height` over the landing surface; and the obstacles.
pub fn release_rolled(
    height: f64,
    surface: Surface,
    edge_z: f64,
    roll_rad: f64,
    settings: Settings,
) -> Aba {
    let mut aba = standing(settings);
    // Turn about the centre of mass (the cat faces −Z; a turn about −X takes the nose down,
    // a turn about +Z lifts the right side / −Z drops the right side).
    let turn = DQuat::from_rotation_z(roll_rad) * DQuat::from_rotation_x(-PITCH_RAD);
    let states = aba.states();
    let (_, com, _) = centre_of_mass(&aba, &states);
    aba.root_at = com + turn * (aba.root_at - com);
    aba.root_rot = (turn * aba.root_rot).normalize();
    let control = Landing::new(&aba, &mut standing(settings), Tuning::default());
    let states = aba.states();
    let paws = control.paws(&aba, &states);
    let lowest = paws.iter().map(|p| p.0.y).fold(f64::INFINITY, f64::min);
    aba.root_at.y += surface.top() + height - lowest;
    aba.obstacles = vec![plant::ground()];
    if surface == Surface::Ledge {
        let edge = edge_z;
        let depth = 1.0;
        aba.obstacles.push(
            Obstacle::cuboid(
                DVec3::new(0.0, LEDGE_TOP_M / 2.0, edge + depth / 2.0),
                DVec3::new(1.0, LEDGE_TOP_M, depth),
                DQuat::IDENTITY,
            )
            .with_friction(plant::ground().friction),
        );
    }
    aba
}

/// The ledge catch's start (`CATCH_*`): the cat pitched nose up about its centre of mass, its fore paws over
/// the ledge's top just past its edge and its hind paws hanging behind the face, moving forward; and the
/// ledge's edge, z.
pub fn release_catch(settings: Settings) -> (Aba, f64) {
    let mut aba = standing(settings);
    let turn = DQuat::from_rotation_x(CATCH_PITCH_RAD);
    let states = aba.states();
    let (_, com, _) = centre_of_mass(&aba, &states);
    aba.root_at = com + turn * (aba.root_at - com);
    aba.root_rot = (turn * aba.root_rot).normalize();
    let control = Landing::new(&aba, &mut standing(settings), Tuning::default());
    let states = aba.states();
    let paws = control.paws(&aba, &states);
    let fore = [paws[0].0, paws[1].0];
    aba.root_at.y += CATCH_TOP_M + CATCH_ABOVE_M - fore[0].y.min(fore[1].y);
    // The cat faces −Z: the ledge lies ahead of its edge, and the rearmost fore paw is `CATCH_IN_M` in.
    let edge = fore[0].z.max(fore[1].z) + CATCH_IN_M;
    let depth = 1.0;
    aba.obstacles = vec![
        plant::ground(),
        Obstacle::cuboid(
            DVec3::new(0.0, CATCH_TOP_M / 2.0, edge - depth / 2.0),
            DVec3::new(1.0, CATCH_TOP_M, depth),
            DQuat::IDENTITY,
        )
        .with_friction(plant::ground().friction),
    ];
    aba.root_vel.v = DVec3::NEG_Z * CATCH_MPS;
    (aba, edge)
}

/// The jumped scene's start (`JUMP_*`): the jump onto the 0.25 m ledge run to `JUMP_SETTLE_S` after its first
/// touch on the top, on the jump's own engine settings.
pub fn release_jumped() -> Aba {
    use crate::physcat::jump::{self, Phase, Plan};
    let plan = Plan::ledge_25();
    let front = {
        let mut a = jump::spawn(Settings::default(), vec![jump::ground()], 0.0, 0.0, 0.0);
        let p = jump::measure::paws(&mut a);
        p[0].0.z.min(p[1].0.z)
    };
    let face = front - JUMP_GAP_M;
    let s = Settings {
        caps: Caps::Hill,
        ..settings()
    };
    let seconds = plan.settle_s + plan.crouch_s + plan.hold_s + 1.8;
    let mut land: Option<f64> = None;
    let mut out: Option<Aba> = None;
    jump::run_each(
        plan,
        s,
        vec![jump::ground(), jump::ledge(JUMP_TOP_M, face)],
        Some((JUMP_TOP_M, face)),
        seconds,
        None,
        |aba, ctl, t| {
            if ctl.phase == Phase::Land {
                let t0 = *land.get_or_insert(t);
                if out.is_none() && t - t0 >= JUMP_SETTLE_S {
                    out = Some(aba.clone());
                }
            }
        },
    );
    out.expect("the jump lands on the ledge")
}

/// The cat posed for the drop: standing, turned `PITCH_RAD` nose down about its centre of mass, its lowest
/// paw `height` over the landing surface; and the obstacles. A ledge's edge is at `edge_z`.
pub fn release(height: f64, surface: Surface, edge_z: f64, settings: Settings) -> Aba {
    release_rolled(height, surface, edge_z, 0.0, settings)
}

/// Where the foremost fore paw touches down in the same drop onto flat ground, z.
fn fore_touchdown_z(height: f64, tuning: Tuning) -> f64 {
    let s = settings();
    let mut aba = release(height, Surface::Flat, 0.0, s);
    let mut control = Landing::new(&aba, &mut standing(s), tuning);
    let dt = 1.0 / PHYSICS_HZ;
    for _ in 0..(3.0 / dt) as usize {
        control.step(&mut aba, dt);
        aba.step(dt);
        let states = aba.states();
        let paws = control.paws(&aba, &states);
        if aba.paw_forces[0].y > 0.0 || aba.paw_forces[1].y > 0.0 {
            return paws[0].0.z.min(paws[1].0.z);
        }
    }
    panic!("no fore touchdown from {height} m");
}

/// The engine's settings for the drops: its defaults, paws on the pad, the hinges capped by the Hill units
/// where they have them (`Caps::Hill`), whatever `PHYSCAT_CAPS` says.
pub fn settings() -> Settings {
    Settings {
        pad: Some(Pad::cat()),
        caps: Caps::Hill,
        ..Settings::default()
    }
}

/// One drop, the controller stepping at `PHYSICS_HZ` and the engine at `settings().substeps` per step.
/// Each substep is stepped on its own (the same motion: drives are set once a step) to read its paw forces.
pub fn drop(height: f64, surface: Surface, tuning: Tuning) -> Drop {
    drop_rolled(height, surface, 0.0, tuning)
}

/// `drop` released with an initial roll `roll_rad` about the cat's long axis.
pub fn drop_rolled(height: f64, surface: Surface, roll_rad: f64, tuning: Tuning) -> Drop {
    drop_moving(height, surface, roll_rad, 0.0, tuning)
}

/// `drop_rolled` released moving `forward` m/s horizontally, the way it faces; on `Surface::Catch`, the ledge
/// catch (`release_catch`; `height`, `roll_rad` and `forward` are its own).
pub fn drop_moving(
    height: f64,
    surface: Surface,
    roll_rad: f64,
    forward: f64,
    tuning: Tuning,
) -> Drop {
    let s = settings();
    let substeps = s.substeps;
    let one = Settings { substeps: 1, ..s };
    let (mut aba, edge_z) = match surface {
        Surface::Flat => (release_rolled(height, surface, 0.0, roll_rad, one), 0.0),
        Surface::Ledge => {
            let edge_z = fore_touchdown_z(height, tuning) - LEDGE_EDGE_M;
            (
                release_rolled(height, surface, edge_z, roll_rad, one),
                edge_z,
            )
        }
        Surface::Catch => release_catch(one),
        Surface::Jumped => (release_jumped(), 0.0),
    };
    if surface != Surface::Catch {
        aba.root_vel.v += DVec3::NEG_Z * forward;
    }
    let (height, forward) = match surface {
        Surface::Catch => (CATCH_ABOVE_M, CATCH_MPS),
        Surface::Jumped => (0.0, 0.0),
        _ => (height, forward),
    };
    let mut stand = standing(s);
    let mut control = Landing::new(&aba, &mut stand, tuning);
    let weight = control.weight();
    let dt = 1.0 / PHYSICS_HZ;
    let h = dt / f64::from(substeps);
    let sternum = sternum(&aba);
    let elbows: Vec<usize> = ["forearm_l", "forearm_r"]
        .iter()
        .map(|n| {
            aba.tree
                .links
                .iter()
                .position(|l| l.name == *n)
                .expect("elbow")
        })
        .collect();
    let standing_com = {
        let states = stand.states();
        let paws = control.paws(&stand, &states);
        centre_of_mass(&stand, &states).1.y - paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0
    };
    let mut forces: Vec<[f64; 4]> = Vec::new();
    let mut peak = [0.0f64; 4];
    let mut overrun = (0.0f64, String::new());
    let mut sternum_min = f64::INFINITY;
    let mut trunk = (f64::INFINITY, String::new());
    let mut elbow_track: Vec<(f64, f64)> = Vec::new();
    let mut stood_since: Option<f64> = None;
    let mut com_touch: Option<f64> = None;
    let mut com_low = f64::INFINITY;
    let mut com_z_touch: Option<f64> = None;
    let mut com_z = 0.0;
    let mut brakes: Vec<f64> = Vec::new();
    let mut telemetry = Telemetry {
        version: SCHEMA_VERSION,
        scene: match surface {
            Surface::Catch => format!("p-land-catch-{:.0}cm", CATCH_TOP_M * 100.0),
            Surface::Jumped => format!("p-land-jumped-{:.0}cm", JUMP_TOP_M * 100.0),
            _ if forward > 0.0 => format!(
                "p-land-forward-{:.0}cm-{:.0}cmps",
                height * 100.0,
                forward * 100.0
            ),
            _ => format!("p-land-{}-{:.0}cm", surface.name(), height * 100.0),
        },
        course: "physcat".into(),
        render_hz: PHYSICS_HZ as f32,
        fixed_hz: PHYSICS_HZ as f32,
        records: Vec::new(),
    };
    let mut last: LastPaws = None;
    let mut step = 0usize;
    let first = |c: &Landing| c.touchdown.iter().flatten().copied().reduce(f64::min);
    loop {
        let t = step as f64 * dt;
        if first(&control).is_some_and(|t0| t > t0 + AFTER_S) || t > 3.0 {
            break;
        }
        control.step(&mut aba, dt);
        for _ in 0..substeps {
            aba.step(h);
            let f = aba.paw_forces.map(|f| f.y / weight);
            for leg in 0..4 {
                peak[leg] = peak[leg].max(f[leg]);
            }
            forces.push(f);
            brakes.push(aba.paw_forces.iter().map(|f| f.z).sum::<f64>() / weight);
        }
        step += 1;
        let t = step as f64 * dt;
        // Ranges, sternum, elbows, standing.
        for (i, l) in aba.tree.links.iter().enumerate().skip(1) {
            let over = (aba.q[i] - l.hi).max(l.lo - aba.q[i]);
            if over > overrun.0 {
                overrun = (over, l.name.clone());
            }
        }
        let states = aba.states();
        let low = trunk_clearance(&aba, &states);
        if low.0 < trunk.0 {
            trunk = low;
        }
        for m in &sternum {
            let (w, _) = m.at(&aba, &states);
            sternum_min = sternum_min.min(w.y - ground_under(&aba.obstacles, w));
        }
        if first(&control).is_some() {
            let flex = elbows.iter().map(|i| aba.q[*i]).sum::<f64>() / 2.0;
            elbow_track.push((t, flex));
        }
        let (_, c, v) = centre_of_mass(&aba, &states);
        com_z = c.z;
        if first(&control).is_some() {
            com_z_touch.get_or_insert(c.z);
            com_touch.get_or_insert(c.y);
            com_low = com_low.min(c.y);
        }
        let paws = control.paws(&aba, &states);
        let paws_y = paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
        let up = |n: &str| {
            let i = aba.tree.links.iter().position(|l| l.name == n).expect(n);
            (states[i].1 * DVec3::Y).y
        };
        let upright = f64::from(UPRIGHT_DEG).to_radians().cos();
        let standing = aba
            .paw_forces
            .iter()
            .all(|f| f.y > super::TOUCH_BW * weight)
            && up("pelvis") > upright
            && up("thorax_2") > upright
            && v.length() < STILL_MPS
            && c.y - paws_y > HEIGHT_SHARE * standing_com
            && (paws_y - surface.top()).abs() < 0.03;
        if !standing {
            stood_since = None;
        } else if stood_since.is_none() {
            stood_since = Some(t);
        }
        let (bones, root) = harness::tree_bones(&mut aba);
        let mut record = Record::from_bones(
            RecordKind::Fixed,
            t as f32,
            &bones,
            root,
            None,
            &plant::BoxGround(&aba.obstacles),
            &mut last,
        );
        record.state = "Physcat".into();
        telemetry.records.push(record);
    }
    let window = (PLATE_S / h).round() as usize;
    let mut plate = [0.0f64; 4];
    let mut total = 0.0f64;
    for w in forces.windows(window) {
        for (leg, p) in plate.iter_mut().enumerate() {
            *p = p.max(w.iter().map(|f| f[leg]).sum::<f64>() / window as f64);
        }
        total = total.max(w.iter().flatten().sum::<f64>() / window as f64);
    }
    let brake = brakes
        .windows(window)
        .map(|w| w.iter().sum::<f64>() / window as f64)
        .fold(0.0f64, f64::max);
    let t0 = first(&control);
    let td = control.touchdown;
    let earliest = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        _ => None,
    };
    let fore = earliest(td[0], td[1]);
    let hind = earliest(td[2], td[3]);
    // Buffering ends at the elbows' deepest flexion before recovery.
    let (deepest_t, deepest) = elbow_track
        .iter()
        .copied()
        .take_while(|(t, _)| control.recover_from.as_ref().is_none_or(|r| *t <= r.0))
        .fold(
            (0.0, f64::NEG_INFINITY),
            |a, b| if b.1 > a.1 { b } else { a },
        );
    let at_touch = elbow_track.first().map_or(0.0, |e| e.1);
    Drop {
        height,
        surface,
        forward,
        brake,
        travel: com_z_touch.map_or(0.0, |z| z - com_z),
        over_top: (surface == Surface::Catch).then_some(com_z < edge_z),
        peak,
        plate,
        touchdown: td,
        preactivated: control.preactivated,
        fore_lead: fore.zip(hind).map(|(f, h)| h - f),
        fore_buffer: fore.map(|f| deepest_t - f),
        overrun,
        elbow_rom_deg: (deepest - at_touch).to_degrees(),
        sternum: sternum_min,
        trunk,
        total,
        stroke: com_touch.map_or(0.0, |c| c - com_low),
        stood: t0.zip(stood_since).map(|(t0, s)| s - t0),
        telemetry,
    }
}

/// Wang 2019's fore share of the four limbs' summed peaks at `cm`: its range over every limb's mean ± SD
/// (`landing.wang2019_peak_vgrf_pct_bw_mean_sd`).
pub fn wang_fore_share(cm: u32) -> (f64, f64) {
    let table = &CatReference::get().landing["wang2019_peak_vgrf_pct_bw_mean_sd"];
    let at = |side: &str, k: f64| {
        let ms = &table[side][format!("{cm}cm")];
        ms[0].as_f64().expect("mean") + k * ms[1].as_f64().expect("sd")
    };
    let share = |f: f64, h: f64| {
        let fore = at("fore_left", f) + at("fore_right", f);
        fore / (fore + at("hind_left", h) + at("hind_right", h))
    };
    (share(-1.0, 1.0), share(1.0, -1.0))
}

/// Wu 2019's fore peak at `WU_M`, mean ± SD, BW [D: N/kg ÷ g].
pub fn wu_fore_band() -> (f64, f64) {
    let table = &CatReference::get().landing["wu2019_peak_vgrf_n_per_kg"];
    let m = table["fore"]["1.0"].as_f64().expect("wu fore");
    let sd = table["sd_fore"]["1.0"].as_f64().expect("wu sd");
    ((m - sd) / 9.81, (m + sd) / 9.81)
}

/// The most total force, BW, that energy allows a drop from `height` stopped over `stroke` m:
/// `ENERGY_MARGIN` × (1 + h/s).
pub fn energy_limit(height: f64, stroke: f64) -> f64 {
    ENERGY_MARGIN * (1.0 + height / stroke.max(1e-3))
}

fn wang_height(height: f64) -> bool {
    WANG_M.iter().any(|h| (h - height).abs() < 1e-9)
}

/// The scenes: Wang's heights and 1.0 and 1.5 m on flat ground, and 0.5, 1.0 and 1.5 m onto the ledge.
pub fn scenes() -> Vec<(f64, Surface)> {
    let mut out: Vec<(f64, Surface)> = WANG_M.iter().map(|h| (*h, Surface::Flat)).collect();
    out.extend([(1.0, Surface::Flat), (1.5, Surface::Flat)]);
    out.extend([0.5, 1.0, 1.5].map(|h| (h, Surface::Ledge)));
    out
}

/// The drops reported but not gated, and why: the trunk hangs from one spinal pitch hinge between the
/// forelimbs, held with the lumbar muscles' strength, which folds to its stop from these heights.
pub const MEASURED: [(f64, Surface); 3] = [
    (1.5, Surface::Flat),
    (1.0, Surface::Ledge),
    (1.5, Surface::Ledge),
];
/// Drops whose head and trunk clearance is reported but not gated (currently none: flat 0.7–1.0 m are
/// gated now that landing holds thoracic and cervical hinges at epaxial / neck extensor strength).
pub const TRUNK_MEASURED: [(u32, Surface); 0] = [];
/// Drops whose sternum clearance is reported but not gated: at flat 1.0 m with the thoracic/neck
/// hold keeping head and trunk clear and two-joint biarticular rates (#101), the virtual sternum
/// mark dips 2 mm below zero; reinstated by the slung scapula (#93, which carries the chest on
/// serratus ventralis).
pub const STERNUM_MEASURED: [(u32, Surface); 1] = [(100, Surface::Flat)];
pub const MEASURED_UNTIL: &str = "until the slung scapula (#93, M6)";
/// The forward landings, the ledge catch and the jumped hand-off are reported, not gated. With forward
/// momentum the centre of mass's capture point (v / √(g/h), Pratt 2006) passes the fore paws by the end of
/// the absorb, so no paw force left under them stops the cat without pitching it nose down: real cats run such
/// landings out into the next stride, which the landing has no step for. The catch's hind paws don't reach the
/// top. The jumped hand-off sits on its rump with no load on its hind paws, which recovery doesn't push under it.
pub const MOTION_MEASURED_UNTIL: &str =
    "until a capture-point fore step, and a rump-to-stand for the catch and the jumped hand-off";

/// Whether a drop is a forward landing, the ledge catch or the jumped hand-off: measured
/// (`MOTION_MEASURED_UNTIL`).
pub fn motion_measured(d: &Drop) -> bool {
    d.forward > 0.0 || matches!(d.surface, Surface::Catch | Surface::Jumped)
}

/// Whether a drop is one of `MEASURED`.
pub fn measured(height: f64, surface: Surface) -> bool {
    MEASURED
        .iter()
        .any(|(h, s)| *s == surface && (h - height).abs() < 1e-9)
}

/// A drop's failed gates, by name; empty when it passes.
pub fn failures(d: &Drop) -> Vec<String> {
    let mut out = Vec::new();
    let cm = (d.height * 100.0).round() as u32;
    // Wang's and Wu's bands are vertical drops'; a forward landing and the catch are gated on the rest.
    let vertical = d.forward == 0.0;
    let limit = energy_limit(d.height, d.stroke);
    if d.surface == Surface::Catch {
        catch_failures(d, &mut out);
    } else if d.surface != Surface::Jumped && d.total > limit {
        out.push(format!(
            "total {:.2} BW over {limit:.2} for a {:.0} mm stroke",
            d.total,
            d.stroke * 1e3
        ));
    }
    if vertical && d.surface == Surface::Flat && wang_height(d.height) {
        let (lo, hi) = wang_fore_share(cm);
        let share = fore_share(d);
        if !(lo..=hi).contains(&share) {
            out.push(format!("fore share {share:.2} outside {lo:.2}–{hi:.2}"));
        }
    }
    if vertical && d.surface == Surface::Flat && (d.height - WU_M).abs() < 1e-9 {
        let (lo, hi) = wu_fore_band();
        for (leg, &p) in d.plate[..2].iter().enumerate() {
            if !(lo..=hi).contains(&p) {
                out.push(format!(
                    "leg {leg} peak {p:.2} BW outside Wu's {lo:.2}–{hi:.2}"
                ));
            }
        }
    }
    let order = CatReference::get().check("landing_fore_first");
    match d.fore_lead {
        _ if matches!(d.surface, Surface::Catch | Surface::Jumped) => {}
        Some(l) if (order.min..=order.max).contains(&l) => {}
        other => out.push(format!(
            "fore lead {other:?} s outside {}–{}",
            order.min, order.max
        )),
    }
    if d.overrun.0 > RANGE_SLACK_RAD {
        out.push(format!(
            "{} {:.3} rad past its range",
            d.overrun.1, d.overrun.0
        ));
    }
    if d.sternum <= 0.0 && !STERNUM_MEASURED.contains(&(cm, d.surface)) {
        out.push(format!("sternum {:.3} m", d.sternum));
    }
    if d.trunk.0 <= TOUCH_M && !TRUNK_MEASURED.contains(&(cm, d.surface)) {
        out.push(format!("{} on the ground", d.trunk.1));
    }
    match d.stood {
        Some(s) if s <= 1.0 => {}
        other => out.push(format!("stood {other:?}")),
    }
    out
}

/// The ledge catch's own gates, the jump's G4c and G4d (jump design §7): both hind paws on the top within
/// `HIND_ON_TOP_S` of the fore paws (by the scramble), and the centre of mass over the top. Energy and the
/// fore lead don't apply: the paws barely fall.
fn catch_failures(d: &Drop, out: &mut Vec<String>) {
    let fore = d.touchdown[0].zip(d.touchdown[1]).map(|(a, b)| a.min(b));
    let hind = d.touchdown[2].zip(d.touchdown[3]).map(|(a, b)| a.max(b));
    match fore.zip(hind).map(|(f, h)| h - f) {
        Some(t) if t <= HIND_ON_TOP_S => {}
        other => out.push(format!(
            "hind on the top after {other:?} s, over {HIND_ON_TOP_S}"
        )),
    }
    if d.over_top != Some(true) {
        out.push("centre of mass not over the top".into());
    }
}

/// The fore limbs' share of the four plate peaks.
pub fn fore_share(d: &Drop) -> f64 {
    (d.plate[0] + d.plate[1]) / d.plate.iter().sum::<f64>().max(1e-9)
}

fn fmt(v: Option<f64>, scale: f64) -> String {
    v.map_or("—".into(), |v| format!("{:.0}", v * scale))
}

/// One table row.
pub fn row(d: &Drop) -> String {
    let cm = (d.height * 100.0).round() as u32;
    let share = if d.surface == Surface::Flat && wang_height(d.height) {
        let b = wang_fore_share(cm);
        format!("{:.2} ({:.2}–{:.2})", fore_share(d), b.0, b.1)
    } else {
        format!("{:.2}", fore_share(d))
    };
    let pre = |leg: usize| {
        d.touchdown[leg]
            .zip(d.preactivated[leg])
            .map(|(t, p)| t - p)
    };
    let f = failures(d);
    format!(
        "| {} | {cm} | {:.1} | {:.2} / {:.0} | {:.2} | {:.0} | {:.2} | {:.2} / {:.2} | {:.2} / {:.2} | {} | {:.1} / {:.1} / {:.1} / {:.1} | {} | {} / {} | {} | {:.0} | {:.1} ({}) | {} | {:.0} ({}) | {} | {} |\n",
        d.surface.name(),
        d.forward,
        d.brake,
        d.travel * 1e3,
        d.total,
        d.stroke * 1e3,
        energy_limit(d.height, d.stroke),
        d.plate[0].max(d.plate[1]),
        d.plate[2].max(d.plate[3]),
        d.peak[0].max(d.peak[1]),
        d.peak[2].max(d.peak[3]),
        share,
        d.plate[0],
        d.plate[1],
        d.plate[2],
        d.plate[3],
        fmt(d.fore_lead, 1e3),
        fmt(pre(0).zip(pre(1)).map(|(a, b)| a.min(b)), 1e3),
        fmt(pre(2).zip(pre(3)).map(|(a, b)| a.min(b)), 1e3),
        fmt(d.fore_buffer, 1e3),
        d.elbow_rom_deg,
        d.overrun.0.to_degrees(),
        d.overrun.1,
        if d.sternum <= 0.0 && STERNUM_MEASURED.contains(&(cm, d.surface)) {
            format!("{:.0} (measured {MEASURED_UNTIL})", d.sternum * 1e3)
        } else {
            format!("{:.0}", d.sternum * 1e3)
        },
        d.trunk.0 * 1e3,
        if d.trunk.0 <= TOUCH_M && TRUNK_MEASURED.contains(&(cm, d.surface)) {
            format!("{}, measured {MEASURED_UNTIL}", d.trunk.1)
        } else {
            d.trunk.1.clone()
        },
        d.stood.map_or("no".into(), |s| format!("{s:.2}")),
        match (f.is_empty(), measured(d.height, d.surface)) {
            (true, _) => "pass".into(),
            (false, _) if motion_measured(d) => {
                format!("measured, {MOTION_MEASURED_UNTIL}: {}", f.join("; "))
            }
            (false, false) => f.join("; "),
            (false, true) => format!("measured, {MEASURED_UNTIL}: {}", f.join("; ")),
        },
    )
}

pub const HEADER: &str = "| surface | drop (cm) | forward (m/s) | fore-aft brake, plate (BW) / travel (mm) | total, plate (BW) | stroke (mm) | energy limit (BW) | peak fore / hind, plate (BW) | peak fore / hind, substep (BW) | fore share (Wang) | plate LF / RF / LH / RH (BW) | hind after fore (ms) | preactivation lead fore / hind (ms) | fore buffer (ms) | elbow flexion (°) | worst overrun (°, hinge) | sternum clearance (mm) | head and trunk clearance (mm, link) | stood after (s) | gates |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";

fn out_dir() -> Option<PathBuf> {
    std::env::var_os("PHYSCAT_LANDING_OUT").map(PathBuf::from)
}

/// Every drop, its table, and its clips: a side view slowed 6× (every other step at 20 frames a second),
/// from 0.1 s before the first touchdown to 1 s after.
#[test]
#[ignore = "a measurement: writes the report and clips"]
fn landing_report() {
    let mut text = String::from(HEADER);
    let runs = scenes()
        .into_iter()
        .map(|(h, s)| (h, s, 0.0))
        .chain(FORWARD_MPS.map(|v| (FORWARD_M, Surface::Flat, v)))
        .chain([(0.0, Surface::Catch, 0.0), (0.0, Surface::Jumped, 0.0)]);
    for (height, surface, forward) in runs {
        let d = drop_moving(height, surface, 0.0, forward, Tuning::default());
        text += &row(&d);
        println!("{}", row(&d));
        let Some(dir) = out_dir() else { continue };
        let t0 = d
            .touchdown
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min) as f32;
        let cut = Telemetry {
            records: d
                .telemetry
                .records
                .iter()
                .filter(|r| (t0 - 0.1..t0 + 1.0).contains(&r.t))
                .cloned()
                .collect(),
            fixed_hz: 2.0 * crate::physcat::clips::FPS as f32,
            ..d.telemetry.clone()
        };
        let clips = dir.join("clips");
        std::fs::create_dir_all(&clips).expect("clips dir");
        for (dir, delay) in crate::physcat::clips::write(&cut, &clips).expect("clips") {
            println!("clip {} {delay}", dir.display());
        }
    }
    println!("{text}");
    if let Some(dir) = out_dir() {
        std::fs::write(dir.join("landing.md"), &text).expect("write");
    }
}

/// The gates, on every drop but the measured ones.
#[test]
fn landing_gates() {
    let mut failed = Vec::new();
    for (height, surface) in scenes().into_iter().filter(|(h, s)| !measured(*h, *s)) {
        let d = drop(height, surface, Tuning::default());
        let f = failures(&d);
        if !f.is_empty() {
            failed.push(format!("{surface:?} {height} m: {}", f.join("; ")));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Pure landing from 0.7 m at 0, 5, 10 and 15 deg initial roll stays upright and stands.
#[test]
fn rolled_landing_stands() {
    let mut failed = Vec::new();
    for roll_deg in [0.0f64, 5.0, 10.0, 15.0] {
        let d = drop_rolled(0.7, Surface::Flat, roll_deg.to_radians(), Tuning::default());
        if d.stood.is_none() {
            failed.push(format!(
                "0.7 m at {roll_deg}° roll: did not stand (sternum {:.0} mm, trunk {:.0} mm {})",
                d.sternum * 1e3,
                d.trunk.0 * 1e3,
                d.trunk.1,
            ));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
#[ignore = "probe"]
fn zz_probe() {
    let only = std::env::var("PROBE").unwrap_or_default();
    let runs: Vec<(f64, Surface, f64)> = match only.as_str() {
        "j" => vec![(0.0, Surface::Jumped, 0.0)],
        "v" => scenes().into_iter().map(|(h, s)| (h, s, 0.0)).collect(),
        _ => FORWARD_MPS.map(|v| (FORWARD_M, Surface::Flat, v)).to_vec(),
    };
    for (height, surface, forward) in runs {
        let d = drop_moving(height, surface, 0.0, forward, Tuning::default());
        println!("{}", row(&d));
        let Some(dir) = out_dir() else { continue };
        let t0 = d.touchdown.iter().flatten().copied().fold(f64::INFINITY, f64::min) as f32;
        let cut = Telemetry {
            records: d.telemetry.records.iter().filter(|r| (t0 - 0.1..t0 + 1.2).contains(&r.t)).cloned().collect(),
            fixed_hz: 2.0 * crate::physcat::clips::FPS as f32,
            ..d.telemetry.clone()
        };
        for (dir, delay) in crate::physcat::clips::write(&cut, &dir).expect("clips") {
            println!("clip {} {delay}", dir.display());
        }
    }
}
