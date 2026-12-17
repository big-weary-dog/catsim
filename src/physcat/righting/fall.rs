//! End-to-end fall: air righting (`Righting`) hands off to the landing controller (`landing::Landing`)
//! on a measured time-to-contact trigger.
//!
//! Released on its back from rest, the cat turns feet-down by shape change alone (`Phase::Righting`).
//! Once both trunk halves are righted (within `RIGHTED_TILT_RAD` of upright) and the predicted time to
//! contact from height over the ground and vertical speed reaches `HANDOVER_TC_S` (or any paw touches
//! down), control hands off permanently to `landing::Landing` (`Phase::Landing`), which reaches,
//! preactivates (`landing.pre_activation_ms`), absorbs the impact and recovers to standing.

use avian3d::prelude::SimpleCollider;
use bevy::math::{DQuat, DVec3};
use bevy::prelude::Vec3;

use super::super::PHYSICS_HZ;
use super::super::aba::caps::Caps;
use super::super::aba::harness;
use super::super::aba::model::Tree;
use super::super::aba::solver::{Aba, Pad, Settings};
use super::super::landing::{Landing, TOUCH_BW, Tuning, centre_of_mass, ground_under, sternum};
use super::{
    Plan, RIGHTED_TILT_RAD, Righting, SAMPLE_S, Sample, Trace, blown_up, release, roll, tilt,
    unwrap,
};
use crate::analysis::metrics::UPRIGHT_DEG;
use crate::reference::CatReference;

/// Time-to-contact threshold at which a righted cat hands off from `Righting` to `Landing`, s [E].
///
/// Extensor EMG preactivation begins 50–100 ms before touchdown (`landing.pre_activation_ms`;
/// Prochazka 1977 and McKinley 1983 not read: [E]). Handing off at `0.15 s` gives `Landing::Phase::Reach`
/// time to extend the limbs before `Landing::Phase::Preactive` fires at `landing::preactivation_s()` (60 ms).
pub const HANDOVER_TC_S: f64 = 0.15;

/// Every drop runs this long after its first touchdown, s.
pub const AFTER_S: f64 = 1.5;
/// Standing criteria, matching `landing::scenes` [E].
pub const STILL_MPS: f64 = 0.05;
pub const HEIGHT_SHARE: f64 = 0.85;
/// A hinge may sit past its stop by at most this, rad [E].
pub const RANGE_SLACK_RAD: f64 = 0.01;
/// A force plate's view: the peak of `PLATE_S` means [E: plates read near 100 Hz].
pub const PLATE_S: f64 = 0.010;
/// Energy consistency margin, matching `landing::scenes` [E].
pub const ENERGY_MARGIN: f64 = 1.5;
/// A head or trunk shape this close to the ground is on it, m [E].
pub const TOUCH_M: f64 = 0.001;
/// Links whose shapes must stay off the ground: head, neck and trunk (legs and tail may touch).
const TRUNK: [&str; 5] = ["head", "neck", "thorax", "lumbar", "pelvis"];

/// Gated drop heights (m), on today's Hill caps.
pub const GATED_M: [f64; 3] = [0.5, 0.7, 1.0];
/// Measured-only drop heights (m), reported with clips.
pub const MEASURED_M: [f64; 1] = [1.5];
/// Heights (cm) where head-and-trunk clearance is measured, not gated, matching `landing::scenes`:
/// the thoracic hinge folds to its stop and the head touches down until the slung scapula (#93).
pub const TRUNK_MEASURED_CM: [u32; 2] = [70, 100];
pub const MEASURED_UNTIL: &str = "until the slung scapula (#93, M6)";

/// Which controller owns the cat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Righting,
    Landing,
}

/// Ballistic time to contact (s) from vertical clearance `d` (m) and downward speed `fall` (m/s):
/// solves `d = fall * t + 0.5 * g * t^2`.
pub fn time_to_contact(d: f64, fall: f64, g: f64) -> f64 {
    let d = d.max(0.0);
    let fall = fall.max(0.0);
    (-fall + (fall * fall + 2.0 * g * d).sqrt()) / g
}

/// The unified fall controller: righting in flight, handing off to `Landing` at `handover_tc_s`.
pub struct Fall {
    righting: Righting,
    pub landing: Landing,
    pub phase: Phase,
    /// When handoff occurred, s after release.
    pub handed_over: Option<f64>,
    /// Predicted time to contact at the moment of handoff, s.
    pub handover_tc: Option<f64>,
    pub t: f64,
    front: usize,
    rear: usize,
    stand_com_y: f64,
    righting_done_s: f64,
    pub handover_tc_s: f64,
}

impl Fall {
    pub fn new(aba: &Aba, standing: &mut Aba, plan: Plan, tuning: Tuning) -> Self {
        let righting_done_s = plan.keys.last().map_or(0.0, |k| k.0) + plan.reach_s;
        let righting = Righting::new(&aba.tree, plan, &aba.q);
        let landing = Landing::new(aba, standing, tuning);
        let find = |n: &str| {
            aba.tree
                .links
                .iter()
                .position(|l| l.name == n)
                .unwrap_or_else(|| panic!("no link {n}"))
        };
        let stand_states = standing.states();
        let stand_paws = landing.paws(standing, &stand_states);
        let floor = stand_paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
        let stand_com_y = centre_of_mass(standing, &stand_states).1.y - floor;
        Self {
            righting,
            landing,
            phase: Phase::Righting,
            handed_over: None,
            handover_tc: None,
            t: 0.0,
            front: find("thorax_2"),
            rear: find("pelvis"),
            stand_com_y,
            righting_done_s,
            handover_tc_s: HANDOVER_TC_S,
        }
    }

    /// Sets every hinge's drive for the next step of `dt`.
    pub fn step(&mut self, aba: &mut Aba, dt: f64) {
        if self.phase == Phase::Righting {
            let states = aba.states();
            let (_, com, com_v) = centre_of_mass(aba, &states);
            let ground = ground_under(&aba.obstacles, com);
            let d = com.y - ground - self.stand_com_y;
            let tc = time_to_contact(d, -com_v.y, aba.settings.gravity);
            // Wait until righting has finished its timed turn and both trunk halves are upright
            // (matching `Trace::righted_at`), and time-to-contact reaches `handover_tc_s`.
            let righted = self.t >= self.righting_done_s
                && tilt(states[self.front].1) <= RIGHTED_TILT_RAD
                && tilt(states[self.rear].1) <= RIGHTED_TILT_RAD;
            let paw_down = aba
                .paw_forces
                .iter()
                .any(|f| f.y > TOUCH_BW * self.landing.weight());
            if (righted && tc <= self.handover_tc_s) || paw_down {
                self.phase = Phase::Landing;
                self.handed_over = Some(self.t);
                self.handover_tc = Some(tc);
                self.landing.t = self.t;
            }
        }
        match self.phase {
            Phase::Righting => self.righting.drive(aba, self.t),
            Phase::Landing => self.landing.step(aba, dt),
        }
        self.t += dt;
    }
}

/// The engine's settings for end-to-end fall drops: Hill caps, compliant paw pad, 240 Hz × 2 substeps.
pub fn settings() -> Settings {
    Settings {
        pad: Some(Pad::cat()),
        caps: Caps::Hill,
        ..Settings::default()
    }
}

/// The cat standing on level ground, as `landing::scenes` stands it.
pub fn standing(s: Settings) -> Aba {
    harness::stance(Tree::anatomy31(), s, Vec::new(), Vec3::ZERO)
}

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

/// The most total force, BW, that energy allows a drop from `height` stopped over `stroke` m.
pub fn energy_limit(height: f64, stroke: f64) -> f64 {
    ENERGY_MARGIN * (1.0 + height / stroke.max(1e-3))
}

/// Measures from one end-to-end fall.
#[derive(Debug, Clone)]
pub struct Drop {
    pub height: f64,
    /// When handoff occurred, s, and predicted time-to-contact then, s.
    pub handed_over: Option<f64>,
    pub handover_tc: Option<f64>,
    /// Per leg: peak of the plate means, BW.
    pub plate: [f64; 4],
    /// Hind touchdown after fore, s (earliest of each pair).
    pub fore_lead: Option<f64>,
    /// The worst overrun of any hinge past its range, rad, and its link.
    pub overrun: (f64, String),
    /// The sternum's least height over the ground under it, m.
    pub sternum: f64,
    /// The least clearance of head and trunk shapes over the ground under them, m, and the link.
    pub trunk: (f64, String),
    /// The plate peak of the four paws' total vertical force, BW.
    pub total: f64,
    /// How far the centre of mass fell from the first touchdown to its lowest, m.
    pub stroke: f64,
    /// When the cat stood for good, s after its first touchdown.
    pub stood: Option<f64>,
    /// Full pose trace for righting checks and side/end clips.
    pub trace: Trace,
}

/// Runs one end-to-end fall from `height` m on its back from rest, on Hill caps.
pub fn drop(height: f64) -> Drop {
    drop_with(height, Plan::tuned(), Tuning::default(), HANDOVER_TC_S)
}

/// `drop` with explicit plan, landing tuning and handover threshold.
pub fn drop_with(height: f64, plan: Plan, tuning: Tuning, handover_tc_s: f64) -> Drop {
    let s = settings();
    let substeps = s.substeps;
    let mut aba = release(height, Settings { substeps: 1, ..s }, true);
    let mut stand = standing(s);
    let mut ctl = Fall::new(&aba, &mut stand, plan, tuning);
    ctl.handover_tc_s = handover_tc_s;
    let weight = ctl.landing.weight();
    let dt = 1.0 / PHYSICS_HZ;
    let h = dt / f64::from(substeps);
    let sternum_marks = sternum(&aba);
    let standing_com = {
        let states = stand.states();
        let paws = ctl.landing.paws(&stand, &states);
        centre_of_mass(&stand, &states).1.y - paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0
    };
    let n = aba.n();
    let names: Vec<String> = aba.tree.links.iter().map(|l| l.name.clone()).collect();
    let find = |name: &str| names.iter().position(|x| x == name).expect("a link");
    let (front, rear, head) = (find("thorax_2"), find("pelvis"), find("head"));

    let mut trace = Trace {
        samples: Vec::new(),
        torque_over_cap: vec![0.0; n],
        torque: vec![0.0; n],
        rate: vec![0.0; n],
        overrun: 0.0,
        settle_qd: 0.0,
        touchdown: None,
        paws_first: false,
        names,
        blew_up: false,
    };
    let mut rolls = [std::f64::consts::PI; 3];
    let mut forces: Vec<[f64; 4]> = Vec::new();
    let mut overrun = (0.0f64, String::new());
    let mut sternum_min = f64::INFINITY;
    let mut trunk = (f64::INFINITY, String::new());
    let mut stood_since: Option<f64> = None;
    let mut com_touch: Option<f64> = None;
    let mut com_low = f64::INFINITY;
    let every = (SAMPLE_S / dt).round().max(1.0) as usize;
    let first_td = |c: &Landing| c.touchdown.iter().flatten().copied().reduce(f64::min);

    let mut step = 0usize;
    loop {
        let t = step as f64 * dt;
        let paws_hit = aba.max_pad > 0.0 || aba.paw_forces.iter().any(|f| f.length() > 0.0);
        if trace.touchdown.is_none() && (paws_hit || aba.max_penetration > 0.0) {
            trace.touchdown = Some(t);
            trace.paws_first = paws_hit;
        }
        if step.is_multiple_of(every) {
            let states = aba.states();
            let (ang, _) = aba.momenta();
            for (k, i) in [front, rear, head].into_iter().enumerate() {
                rolls[k] = unwrap(rolls[k], roll(states[i].1));
            }
            let (_, at, _) = centre_of_mass(&aba, &states);
            trace.samples.push(Sample {
                t,
                front: rolls[0],
                rear: rolls[1],
                head: rolls[2],
                front_tilt: tilt(states[front].1),
                rear_tilt: tilt(states[rear].1),
                momentum: ang.length(),
                com: at,
                pose: states.iter().map(|st| (st.0, st.1)).collect(),
            });
        }
        if first_td(&ctl.landing).is_some_and(|t0| t > t0 + AFTER_S) || t > 3.0 {
            break;
        }

        ctl.step(&mut aba, dt);
        for _ in 0..substeps {
            aba.step(h);
            let f = aba.paw_forces.map(|f| f.y / weight);
            forces.push(f);
        }
        if blown_up(&aba) {
            trace.blew_up = true;
            break;
        }
        step += 1;
        let t = step as f64 * dt;

        // Ranges, sternum, head/trunk clearance, stroke, standing.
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
        for m in &sternum_marks {
            let (w, _) = m.at(&aba, &states);
            sternum_min = sternum_min.min(w.y - ground_under(&aba.obstacles, w));
        }
        let (_, c, v) = centre_of_mass(&aba, &states);
        if first_td(&ctl.landing).is_some() {
            com_touch.get_or_insert(c.y);
            com_low = com_low.min(c.y);
        }
        let paws = ctl.landing.paws(&aba, &states);
        let paws_y = paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
        let upright = f64::from(UPRIGHT_DEG).to_radians().cos();
        let is_standing = aba.paw_forces.iter().all(|f| f.y > TOUCH_BW * weight)
            && (states[rear].1 * DVec3::Y).y > upright
            && (states[front].1 * DVec3::Y).y > upright
            && v.length() < STILL_MPS
            && c.y - paws_y > HEIGHT_SHARE * standing_com
            && paws_y.abs() < 0.03;
        if !is_standing {
            stood_since = None;
        } else if stood_since.is_none() {
            stood_since = Some(t);
        }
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
    let t0 = first_td(&ctl.landing);
    let td = ctl.landing.touchdown;
    let earliest = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        _ => None,
    };
    let fore = earliest(td[0], td[1]);
    let hind = earliest(td[2], td[3]);
    Drop {
        height,
        handed_over: ctl.handed_over,
        handover_tc: ctl.handover_tc,
        plate,
        fore_lead: fore.zip(hind).map(|(f, h)| h - f),
        overrun,
        sternum: sternum_min,
        trunk,
        total,
        stroke: com_touch.map_or(0.0, |c| c - com_low),
        stood: t0.zip(stood_since).map(|(t0, s)| s - t0),
        trace,
    }
}

/// Failed gates for an end-to-end fall; empty when it passes.
pub fn failures(d: &Drop) -> Vec<String> {
    let mut out = Vec::new();
    let cm = (d.height * 100.0).round() as u32;
    if d.trace.blew_up {
        out.push("blew up".into());
        return out;
    }
    if !d.trace.righted_at_contact() {
        out.push("not righted on paws at contact".into());
    }
    if d.handed_over.is_none() {
        out.push("never handed over to landing".into());
    }
    let limit = energy_limit(d.height, d.stroke);
    if d.total > limit {
        out.push(format!(
            "total {:.2} BW over {limit:.2} for a {:.0} mm stroke",
            d.total,
            d.stroke * 1e3
        ));
    }
    let order = CatReference::get().check("landing_fore_first");
    match d.fore_lead {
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
    if d.sternum <= 0.0 {
        out.push(format!("sternum {:.3} m", d.sternum));
    }
    if d.trunk.0 <= TOUCH_M && !TRUNK_MEASURED_CM.contains(&cm) {
        out.push(format!("{} on the ground", d.trunk.1));
    }
    match d.stood {
        Some(s) if s <= 1.0 => {}
        other => out.push(format!("stood {other:?}")),
    }
    out
}

/// One markdown table row for `d`.
pub fn row(d: &Drop) -> String {
    let cm = (d.height * 100.0).round() as u32;
    let ms = |v: Option<f64>| v.map_or("—".into(), |x| format!("{:.0}", x * 1e3));
    let f = failures(d);
    let is_measured = MEASURED_M.iter().any(|h| (h - d.height).abs() < 1e-9);
    format!(
        "| {cm} | {} | {} | {} | {:.2} | {:.0} | {:.2} | {:.2} / {:.2} | {} | {:.1} ({}) | {:.0} | {:.0} ({}) | {} | {} |\n",
        ms(d.trace.righted_at()),
        ms(d.handed_over),
        ms(d.handover_tc),
        d.total,
        d.stroke * 1e3,
        energy_limit(d.height, d.stroke),
        d.plate[0].max(d.plate[1]),
        d.plate[2].max(d.plate[3]),
        ms(d.fore_lead),
        d.overrun.0.to_degrees(),
        d.overrun.1,
        d.sternum * 1e3,
        d.trunk.0 * 1e3,
        if d.trunk.0 <= TOUCH_M && TRUNK_MEASURED_CM.contains(&cm) {
            format!("{}, measured {MEASURED_UNTIL}", d.trunk.1)
        } else {
            d.trunk.1.clone()
        },
        d.stood.map_or("no".into(), |s| format!("{s:.2}")),
        match (f.is_empty(), is_measured) {
            (true, _) => "pass".into(),
            (false, false) => f.join("; "),
            (false, true) => format!("measured, {MEASURED_UNTIL}: {}", f.join("; ")),
        },
    )
}

pub const HEADER: &str = "| drop (cm) | righted (ms) | handoff (ms) | tc at handoff (ms) | total, plate (BW) | stroke (mm) | energy limit (BW) | peak fore / hind, plate (BW) | hind after fore (ms) | worst overrun (°, hinge) | sternum clearance (mm) | head and trunk clearance (mm, link) | stood after (s) | gates |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::physcat::righting::draw::{self, View};

    /// End-to-end fall gates on Hill caps: 0.5, 0.7 and 1.0 m.
    #[test]
    fn fall_gates() {
        let mut failed = Vec::new();
        for height in GATED_M {
            let d = drop(height);
            let f = failures(&d);
            if !f.is_empty() {
                failed.push(format!("{height} m: {}", f.join("; ")));
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// Measurements, side/end clips and contact sheet at 0.5, 0.7, 1.0 and 1.5 m.
    ///
    ///     FALL_OUT=$PWD/out HEAVY_NOBROWSER=1 heavy cargo test --release physcat::righting::fall::tests::fall_report -- --ignored --nocapture
    #[test]
    #[ignore = "a measurement: writes the report, side/end clips and contact sheet"]
    fn fall_report() {
        let out = std::env::var_os("FALL_OUT").map(PathBuf::from);
        if let Some(dir) = &out {
            std::fs::create_dir_all(dir).expect("out dir");
        }
        let tree = Tree::anatomy31();
        let mut text = String::from(HEADER);
        let mut gated_drops: Vec<(u32, Drop)> = Vec::new();
        for height in GATED_M.into_iter().chain(MEASURED_M) {
            let d = drop(height);
            let r = row(&d);
            print!("{r}");
            text += &r;
            let cm = (height * 100.0).round() as u32;
            if let Some(dir) = &out {
                for (v, name) in [(View::Side, "side"), (View::End, "end")] {
                    draw::gif(
                        &tree,
                        &d.trace,
                        v,
                        &format!("{cm} cm fall, {name}"),
                        5,
                        2,
                        &dir.join(format!("fall-{cm}cm-{name}.gif")),
                    )
                    .expect("gif");
                }
            }
            if GATED_M.iter().any(|h| (h - height).abs() < 1e-9) {
                gated_drops.push((cm, d));
            }
        }
        println!("\n{text}");
        if let Some(dir) = &out {
            let at_t = |trace: &Trace, t: f64| -> usize {
                trace
                    .samples
                    .iter()
                    .position(|s| s.t >= t)
                    .unwrap_or(trace.samples.len().saturating_sub(1))
            };
            let labels: Vec<String> = gated_drops
                .iter()
                .flat_map(|(cm, _)| [format!("{cm} cm side"), format!("{cm} cm end")])
                .collect();
            let mut rows = Vec::new();
            for (idx, (_, d)) in gated_drops.iter().enumerate() {
                let ho = d.handed_over.unwrap_or(0.25);
                let td = d.trace.touchdown.unwrap_or(ho + 0.1);
                let stand_t = td + d.stood.unwrap_or(0.8).max(0.5);
                let cols = vec![
                    (0, "drop"),
                    (at_t(&d.trace, 0.11), "twist"),
                    (at_t(&d.trace, ho), "handoff"),
                    (at_t(&d.trace, td), "contact"),
                    (at_t(&d.trace, td + 0.08), "absorb"),
                    (at_t(&d.trace, stand_t), "stand"),
                ];
                rows.push(draw::SheetRow {
                    trace: &d.trace,
                    view: View::Side,
                    label: &labels[idx * 2],
                    cols: cols.clone(),
                });
                rows.push(draw::SheetRow {
                    trace: &d.trace,
                    view: View::End,
                    label: &labels[idx * 2 + 1],
                    cols,
                });
            }
            draw::contact_sheet(&tree, &rows, &dir.join("contact-sheet.png"))
                .expect("contact sheet");
            std::fs::write(dir.join("fall.md"), &text).expect("write");
        }
    }
}
