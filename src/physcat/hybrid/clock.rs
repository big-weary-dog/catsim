//! The gait clock (Coros et al. 2011 §4: a phase per gait graph): one global phase Φ advancing at the measured
//! gait table's stride frequency for the speed asked (`gait::TABLE`), each leg's touchdown phase from the same
//! row. A leg is in stance from its touchdown phase for the row's duty. A graph switch (walk to trot, at the
//! trot rows' first speed) moves each leg's touchdown phase at `gait::SLEW` cycles per stride, and the joint
//! reference blends from walk to trot with the slew.

use crate::physcat::gait::{Graph, SLEW, TABLE, Timing};

#[derive(Debug, Clone)]
pub struct Clock {
    /// Φ, cycles; `None` before the start.
    phi: Option<f64>,
    graph: Graph,
    /// Each leg's touchdown phase now (slewing towards the graph's).
    touchdown: [f64; 4],
    /// The slew's distance left at the switch, cycles (0 with no switch).
    switch_from: f64,
    timing: Timing,
}

/// The speed the trot graph starts at, m/s: its first row.
pub fn trot_mps() -> f64 {
    TABLE.rows(Graph::Trot).speed_mps[0]
}

impl Default for Clock {
    fn default() -> Self {
        let timing = TABLE.timing(Graph::Walk, TABLE.start_mps());
        Self {
            phi: None,
            graph: Graph::Walk,
            touchdown: timing.touchdown,
            switch_from: 0.0,
            timing,
        }
    }
}

impl Clock {
    pub fn started(&self) -> bool {
        self.phi.is_some()
    }

    /// Advances by `dt` at speed `v` (m/s). The first step with `v` > 0 starts the clock just before the
    /// left hind's lift-off, when every leg is on the ground (the walk rows' LH, LF, RH, RF order).
    pub fn step(&mut self, dt: f64, v: f64) {
        if self.phi.is_none() && v <= 0.0 {
            return;
        }
        let graph = if v >= trot_mps() {
            Graph::Trot
        } else {
            Graph::Walk
        };
        let v = v.max(TABLE.start_mps());
        self.timing = TABLE.timing(graph, v);
        if graph != self.graph {
            self.graph = graph;
            self.switch_from = self.distance();
        }
        if self.phi.is_none() {
            let lh = 2;
            self.touchdown = self.timing.touchdown;
            self.phi = Some(self.touchdown[lh] + self.timing.duty(lh) - 1e-3);
        }
        let strides = dt / self.timing.period_s;
        for (now, want) in self.touchdown.iter_mut().zip(self.timing.touchdown) {
            let gap = wrap(want - *now);
            *now += gap.clamp(-SLEW * strides, SLEW * strides);
        }
        if let Some(phi) = self.phi.as_mut() {
            *phi += strides;
        }
    }

    /// The largest touchdown phase still to slew, cycles.
    fn distance(&self) -> f64 {
        self.touchdown
            .iter()
            .zip(self.timing.touchdown)
            .map(|(a, b)| wrap(b - a).abs())
            .fold(0.0, f64::max)
    }

    pub fn graph(&self) -> Graph {
        self.graph
    }

    pub fn timing(&self) -> Timing {
        self.timing
    }

    /// How far the joint reference has moved to the trot: 0 walking, 1 once the trot's phases are reached.
    pub fn trot_share(&self) -> f32 {
        match self.graph {
            Graph::Walk => 0.0,
            _ if self.switch_from <= 0.0 => 1.0,
            _ => (1.0 - self.distance() / self.switch_from).clamp(0.0, 1.0) as f32,
        }
    }

    /// Holds `leg` at `phase` (a lift waiting on its gate); the slew brings it back to the graph's after.
    pub fn hold(&mut self, leg: usize, phase: f64) {
        if let Some(phi) = self.phi {
            self.touchdown[leg] = phi - phase;
        }
    }

    /// `leg`'s stride phase from its touchdown, cycles in [0, 1); 0 before the start (mid-stance standing).
    pub fn phase(&self, leg: usize) -> f64 {
        self.phi
            .map_or(0.0, |phi| (phi - self.touchdown[leg]).rem_euclid(1.0))
    }

    pub fn duty(&self, leg: usize) -> f64 {
        self.timing.duty(leg)
    }

    /// Whether the clock has `leg` on the ground: always before the start.
    pub fn stance(&self, leg: usize) -> bool {
        !self.started() || self.phase(leg) < self.duty(leg)
    }

    /// Seconds until `leg`'s next touchdown (swing legs), and the share of its swing done.
    pub fn swing(&self, leg: usize) -> (f64, f64) {
        let (p, d) = (self.phase(leg), self.duty(leg));
        let s = ((p - d) / (1.0 - d)).clamp(0.0, 1.0);
        ((1.0 - p) * self.timing.period_s, s)
    }
}

/// x wrapped to [−½, ½) cycles.
fn wrap(x: f64) -> f64 {
    x - (x + 0.5).floor()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_start_has_every_paw_down_and_lh_lifts_first() {
        let mut c = Clock::default();
        assert!((0..4).all(|l| c.stance(l)));
        c.step(1e-4, 0.4);
        assert!((0..4).all(|l| c.stance(l)), "all down at the start");
        c.step(0.01, 0.4);
        assert!(!c.stance(2), "LH lifts first");
        assert!(c.stance(0) && c.stance(1) && c.stance(3));
    }

    #[test]
    fn the_trot_slews_in() {
        let mut c = Clock::default();
        for _ in 0..240 {
            c.step(1.0 / 240.0, 0.9);
        }
        assert_eq!(c.trot_share(), 0.0);
        for _ in 0..240 * 6 {
            c.step(1.0 / 240.0, 1.0);
        }
        assert_eq!(c.graph(), Graph::Trot);
        assert!((c.trot_share() - 1.0).abs() < 1e-6);
        let t = c.timing();
        for l in 0..4 {
            assert!(wrap(c.touchdown[l] - t.touchdown[l]).abs() < 1e-9);
        }
    }
}
