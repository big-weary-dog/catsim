//! The hybrid walk's checks, read from a run's rows over its steady window (from a second after the speed
//! ramp ends): no fall; each tracked joint inside the reference's mean ± 2 SD for at least `IN_BAND` of the
//! stride; duty factor and stride frequency (from the paws' contacts) within the gait table's row by
//! `DUTY_BAND` and `FREQUENCY_BAND`; COM lateral sway per stride and step width against the reference walk's.

use std::fmt;

use bevy::prelude::*;

use super::controller::CONTACT_BW;
use super::reference::Joint;
use super::{Row, Run, STAND_S, heading, ramp_end};
use crate::physcat::body::BODY;
use crate::physcat::control::{centre_of_mass, paw_centre};
use crate::physcat::gait::{Graph, TABLE};
use crate::reference::CatReference;
use crate::telemetry::joints::LEGS;

/// The share of the stride a joint must spend inside the band (the brief).
pub const IN_BAND: f32 = 0.8;
/// How far measured duty may sit from the table's row [E]: the right hind's longer stance in Halbertsma's
/// law is ~0.03, so ±0.05 holds a cat's own left–right spread.
pub const DUTY_BAND: f32 = 0.05;
/// How far measured stride frequency may sit from the table's row, as a share [E]: the reference's band at
/// 0.6 m/s, 1.2–1.6 Hz about 1.37.
pub const FREQUENCY_BAND: f32 = 0.12;

#[derive(Debug, Clone, Default)]
pub struct Report {
    pub scene: String,
    pub fell_at: Option<f32>,
    /// The steady window, s.
    pub window: (f32, f32),
    pub speed_mps: f32,
    /// Per tracked joint, fore then hind: share of steady steps inside mean ± 2 SD, both sides pooled.
    pub in_band: Vec<(&'static str, f32)>,
    /// Per leg: measured duty and the table's.
    pub duty: [(f32, f32); 4],
    /// Per leg: measured duty from the start to the ramp's end (reported, not checked).
    pub ramp_duty: [f32; 4],
    /// Stride frequency, Hz: measured (left hind touchdowns) and the table's.
    pub frequency: (f32, f32),
    /// COM lateral peak-to-peak per stride, m (mean), and the reference band.
    pub sway_m: f32,
    pub sway_band: (f32, f32),
    /// Step width at touchdown, fore and hind, m (mean), and the reference bands.
    pub step_width_m: [f32; 2],
    pub width_band: [(f32, f32); 2],
}

impl Report {
    pub fn joints_pass(&self) -> bool {
        // A run that falls before its steady window has no joints to check: that is no pass.
        !self.in_band.is_empty() && self.in_band.iter().all(|(_, s)| *s >= IN_BAND)
    }
    pub fn timing_pass(&self) -> bool {
        self.duty.iter().all(|(m, t)| (m - t).abs() <= DUTY_BAND)
            && (self.frequency.0 / self.frequency.1 - 1.0).abs() <= FREQUENCY_BAND
    }
    pub fn sway_pass(&self) -> bool {
        (self.sway_band.0..=self.sway_band.1).contains(&self.sway_m)
    }
    pub fn width_pass(&self) -> [bool; 2] {
        std::array::from_fn(|g| {
            (self.width_band[g].0..=self.width_band[g].1).contains(&self.step_width_m[g])
        })
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mark = |ok: bool| if ok { "pass" } else { "FAIL" };
        writeln!(f, "## {}", self.scene)?;
        writeln!(
            f,
            "- fall: {} | steady window {:.1}-{:.1} s, mean speed {:.3} m/s",
            self.fell_at
                .map_or("none".into(), |t| format!("at {t:.2} s")),
            self.window.0,
            self.window.1,
            self.speed_mps
        )?;
        let joints: Vec<String> = self
            .in_band
            .iter()
            .map(|(n, s)| format!("{n} {:.0}%", s * 100.0))
            .collect();
        writeln!(
            f,
            "- joints inside mean ± 2 SD (need {:.0}%): {} [{}]",
            IN_BAND * 100.0,
            joints.join(", "),
            mark(self.joints_pass())
        )?;
        let duty: Vec<String> = self
            .duty
            .iter()
            .zip(LEGS)
            .map(|((m, t), (n, ..))| format!("{n} {m:.2} (table {t:.2})"))
            .collect();
        writeln!(
            f,
            "- duty: {}; stride frequency {:.2} Hz (table {:.2}) [{}]",
            duty.join(", "),
            self.frequency.0,
            self.frequency.1,
            mark(self.timing_pass())
        )?;
        let ramp: Vec<String> = self
            .ramp_duty
            .iter()
            .zip(LEGS)
            .map(|(m, (n, ..))| format!("{n} {m:.2}"))
            .collect();
        writeln!(
            f,
            "- duty during the ramp from the slowest row (measured, not checked): {}",
            ramp.join(", ")
        )?;
        writeln!(
            f,
            "- lateral sway {:.1} mm pp per stride (reference {:.0}-{:.0}) [{}]",
            self.sway_m * 1e3,
            self.sway_band.0 * 1e3,
            self.sway_band.1 * 1e3,
            mark(self.sway_pass())
        )?;
        let w = self.width_pass();
        writeln!(
            f,
            "- step width fore {:.1} mm (reference {:.0}-{:.0}) [{}], hind {:.1} mm ({:.0}-{:.0}) [{}]",
            self.step_width_m[0] * 1e3,
            self.width_band[0].0 * 1e3,
            self.width_band[0].1 * 1e3,
            mark(w[0]),
            self.step_width_m[1] * 1e3,
            self.width_band[1].0 * 1e3,
            self.width_band[1].1 * 1e3,
            mark(w[1]),
        )
    }
}

fn band(path: &str) -> (f32, f32) {
    let (lo, hi) = CatReference::get().range(path);
    (lo as f32, hi as f32)
}

/// The checks over `run`.
pub fn report(run: &Run) -> Report {
    let body = &*BODY;
    let v = run.scene.intent(run.scene.seconds).speed;
    let start = ramp_end(v) + 1.0;
    let end = run.fell_at.unwrap_or(run.scene.seconds);
    let ramp_rows: Vec<_> = run
        .rows
        .iter()
        .filter(|r| r.t >= STAND_S && r.t < ramp_end(v).min(end))
        .collect();
    let rows: Vec<_> = run
        .rows
        .iter()
        .filter(|r| r.t >= start && r.t < end)
        .collect();
    let mut out = Report {
        scene: run.scene.name.into(),
        fell_at: run.fell_at,
        window: (start, end),
        sway_band: band("gaits.walk.com_lateral_pp_m.value"),
        width_band: [
            band("gaits.walk.step_width_m.fore"),
            band("gaits.walk.step_width_m.hind"),
        ],
        ..Default::default()
    };
    out.ramp_duty = duty(&ramp_rows);
    if rows.len() < 2 {
        return out;
    }
    let fwd = heading(&run.scene);
    let right = fwd.cross(Vec3::Y);
    let com: Vec<Vec3> = rows
        .iter()
        .map(|r| centre_of_mass(body, &r.segments).0)
        .collect();
    let span = rows[rows.len() - 1].t - rows[0].t;
    out.speed_mps = (com[com.len() - 1] - com[0]).dot(fwd) / span.max(1e-3);

    // Joints.
    for (k, j) in Joint::FORE
        .iter()
        .enumerate()
        .chain(Joint::HIND.iter().enumerate())
    {
        let legs: Vec<usize> = (0..4).filter(|l| Joint::of(*l).contains(j)).collect();
        let (mut inside, mut n) = (0usize, 0usize);
        for r in &rows {
            for &l in &legs {
                let (mean, sd) = r.decision.band[l][k];
                inside += usize::from((r.decision.measured[l][k] - mean).abs() <= 2.0 * sd);
                n += 1;
            }
        }
        out.in_band
            .push((j.name(), inside as f32 / n.max(1) as f32));
    }

    let touchdowns = touchdowns(&rows);
    let graph = if v >= super::clock::trot_mps() as f32 {
        Graph::Trot
    } else {
        Graph::Walk
    };
    let timing = TABLE.timing(graph, f64::from(v));
    let measured = duty(&rows);
    for l in 0..4 {
        out.duty[l] = (measured[l], timing.duty(l) as f32);
    }
    let lh = &touchdowns[2];
    let period = if lh.len() >= 2 {
        (rows[lh[lh.len() - 1]].t - rows[lh[0]].t) / (lh.len() - 1) as f32
    } else {
        f32::INFINITY
    };
    out.frequency = (1.0 / period, 1.0 / timing.period_s as f32);

    // Sway: per left-hind stride, the lateral COM's peak-to-peak about its straight line.
    let mut sways = Vec::new();
    for w in lh.windows(2) {
        let (a, b) = (w[0], w[1]);
        let ya = com[a].dot(right);
        let yb = com[b].dot(right);
        let (lo, hi) = (a..=b)
            .map(|i| com[i].dot(right) - (ya + (yb - ya) * (i - a) as f32 / (b - a) as f32))
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), y| {
                (lo.min(y), hi.max(y))
            });
        sways.push(hi - lo);
    }
    out.sway_m = sways.iter().sum::<f32>() / sways.len().max(1) as f32;

    // Step width: each touchdown's lateral place against its girdle partner's last.
    for (g, legs) in [[0usize, 1usize], [2, 3]].iter().enumerate() {
        let mut events: Vec<(usize, usize)> = legs
            .iter()
            .flat_map(|l| touchdowns[*l].iter().map(move |i| (*i, *l)))
            .collect();
        events.sort();
        let at = |(i, l): (usize, usize)| {
            let (c, _) = paw_centre(body, &rows[(i + 12).min(rows.len() - 1)].segments, l);
            c.dot(right)
        };
        let widths: Vec<f32> = events
            .windows(2)
            .filter(|w| w[0].1 != w[1].1)
            .map(|w| (at(w[1]) - at(w[0])).abs())
            .collect();
        out.step_width_m[g] = widths.iter().sum::<f32>() / widths.len().max(1) as f32;
    }
    out
}

/// Each leg's touchdowns: rising edges of load > `CONTACT_BW` after two steps off.
fn touchdowns(rows: &[&Row]) -> [Vec<usize>; 4] {
    std::array::from_fn(|l| {
        (2..rows.len())
            .filter(|&i| {
                let on = |i: usize| rows[i].load[l] > CONTACT_BW;
                on(i) && !on(i - 1) && !on(i - 2)
            })
            .collect()
    })
}

/// Each leg's duty over whole strides (touchdown to touchdown) in `rows`.
fn duty(rows: &[&Row]) -> [f32; 4] {
    let td = touchdowns(rows);
    std::array::from_fn(|l| {
        let (mut on, mut all) = (0usize, 0usize);
        for w in td[l].windows(2) {
            on += (w[0]..w[1])
                .filter(|i| rows[*i].load[l] > CONTACT_BW)
                .count();
            all += w[1] - w[0];
        }
        on as f32 / all.max(1) as f32
    })
}
