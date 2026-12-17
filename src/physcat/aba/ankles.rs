//! M6.0's first muscled hinges (design `docs/design/physcat-muscle-actuation.md`): the hind ankles on their
//! muscle–tendon units, as the solver's muscle rows (`solver::Actuators`), picked by the cap model
//! (`Caps::Ankles`). Each hind ankle is driven by its plantarflexors, soleus, the gastrocnemii and
//! plantaris (`ANKLE_UNITS`), every one a `hill::mtu::MtuState` stepped by backward Euler at the solver's
//! substep: a row per unit, its force law half-weighted on the step's end (`FORCE_THETA`), re-linearised
//! at the length reached until the row and the state it commits agree. The gastrocnemii and plantaris
//! cross the knee too, so their rows pull on both hinges.
//!
//! The controller's PD law at the ankle (`take_law`) sets the units' excitation rather than driving the
//! hinge: the torque it asks for over what the units pull isometrically at full and at the least activation,
//! clamped to 0–1. No unit dorsiflexes, so the ankle is flexed only by the load on it [E: M6.0's first
//! step; the flexors come with the rest of the leg].

use super::caps::{HillHinge, hill_hinge};
use super::model::Tree;
use super::solver::{Actuators, MuscleRow};
use crate::physcat::body::BODY;
use crate::physcat::hill::geometry::Joint;
use crate::physcat::hill::mtu::{
    A_MIN, FORCE_THETA, Implicit, MtuState, ROW_LENGTH_TOL_M, ROW_TOL,
};
use crate::physcat::hill::{self, params::Muscle};
use crate::physcat::muscle::Group;

/// The units that drive a muscled ankle, by Hill id: soleus (slow), medial and lateral gastrocnemius and
/// plantaris (fast). Their strengths are the reference's (Cui et al. 2008; Karabulut et al. 2020 after
/// MacFadden & Brown 2010 for the lateral gastrocnemius).
pub const ANKLE_UNITS: [&str; 4] = ["SOL", "MG", "LG", "PLA"];

/// The hind ankles' muscle rows.
#[derive(Debug, Clone)]
pub struct Ankles {
    legs: Vec<Leg>,
}

/// One hind leg's ankle and its units.
#[derive(Debug, Clone)]
struct Leg {
    /// The knee's and the ankle's links, and how Hill sees their hinges.
    knee: (usize, HillHinge),
    ankle: (usize, HillHinge),
    /// The controller's law at the ankle, (k, c, θ_eq), if one was commanded.
    law: Option<(f64, f64, f64)>,
    units: Vec<Unit>,
}

/// One unit: its index in Hill's model, its fibre state, and its substep in flight.
#[derive(Debug, Clone)]
struct Unit {
    muscle: usize,
    state: MtuState,
    /// The substep's start length (m) and force (N), and its step solved at the trial length.
    l_start: f64,
    f_start: f64,
    step: Option<Implicit>,
    excitation: f64,
}

impl Ankles {
    /// The hind ankles of `tree` (matched to `BODY` by name), their units settled at the least activation
    /// at hinge angles `q`.
    pub fn new(tree: &Tree, q: &[f64]) -> Self {
        let model = hill::model();
        let link = |seg: usize| {
            tree.links
                .iter()
                .position(|l| l.name == BODY.segments[seg].name)
        };
        let legs = [2, 3]
            .into_iter()
            .map(|leg| {
                let hinge = |group: Group| {
                    let seg = *BODY.legs[leg]
                        .iter()
                        .find(|&&s| BODY.segments[s].hinge.is_some_and(|h| h.group == group))
                        .expect("a hind leg hinge");
                    (
                        link(seg).expect("the hinge's link"),
                        hill_hinge(seg).expect("a Hill hinge"),
                    )
                };
                let mut leg = Leg {
                    knee: hinge(Group::Knee),
                    ankle: hinge(Group::Ankle),
                    law: None,
                    units: Vec::new(),
                };
                let angles = leg.angles(q);
                leg.units = ANKLE_UNITS
                    .iter()
                    .map(|id| {
                        let muscle = model
                            .muscles
                            .iter()
                            .position(|m| m.id == *id)
                            .expect("an ankle unit");
                        let m = &model.muscles[muscle];
                        Unit {
                            muscle,
                            state: MtuState::settled(model, m, m.length(&angles), A_MIN),
                            l_start: 0.0,
                            f_start: 0.0,
                            step: None,
                            excitation: A_MIN,
                        }
                    })
                    .collect();
                leg
            })
            .collect();
        Self { legs }
    }
}

impl Leg {
    /// Hill's joint angles at hinge angles `q`: the knee and ankle from theirs, the rest at rest.
    fn angles(&self, q: &[f64]) -> [f64; 5] {
        let mut out = self.ankle.1.rest;
        for (link, h) in [self.knee, self.ankle] {
            out[h.joint.index()] = h.rest[h.joint.index()] + h.slope * q[link];
        }
        out
    }

    /// Hill's joint rates at hinge rates `qd`.
    fn rates(&self, qd: &[f64]) -> [f64; 5] {
        let mut out = [0.0; 5];
        for (link, h) in [self.knee, self.ankle] {
            out[h.joint.index()] = h.slope * qd[link];
        }
        out
    }

    /// The unit's length's derivative by each hinge's angle, m/rad: minus its arm there, by the hinge's
    /// turn of the joint.
    fn joints(&self, m: &Muscle, angles: &[f64; 5]) -> Vec<(usize, f64)> {
        [self.knee, self.ankle]
            .into_iter()
            .filter_map(|(link, h)| {
                let arm = m.arm(h.joint, angles);
                (arm != 0.0).then_some((link, -arm * h.slope))
            })
            .collect()
    }

    /// The units' excitation for the ankle's law at angles `q`, rates `qd`: the torque asked over the
    /// units' isometric torque at full activation, both above the least activation's, in 0–1.
    fn excitation(&self, q: &[f64], qd: &[f64]) -> f64 {
        let Some((k, c, theta_eq)) = self.law else {
            return A_MIN;
        };
        let (link, h) = self.ankle;
        let want = k * (theta_eq - q[link]) - c * qd[link];
        let model = hill::model();
        let angles = self.angles(q);
        let torque = |a: f64| {
            self.units
                .iter()
                .map(|u| {
                    let m = &model.muscles[u.muscle];
                    let f = m
                        .equilibrium(&model.passive, m.length(&angles), 0.0, a)
                        .force;
                    m.arm(Joint::Ankle, &angles) * h.slope * f
                })
                .sum::<f64>()
        };
        let (least, full) = (torque(A_MIN), torque(1.0));
        if (full - least).abs() < 1e-9 {
            return A_MIN;
        }
        ((want - least) / (full - least)).clamp(A_MIN, 1.0)
    }
}

impl Unit {
    /// Its row from step `step`, the substep's start length and `h`: the step's force law in the end
    /// length, as a force at the speed that reaches the trial length, rising with the end speed.
    fn row(&self, joints: Vec<(usize, f64)>, step: &Implicit, h: f64) -> MuscleRow {
        let (force, slope) = step.row_law(self.f_start, FORCE_THETA);
        MuscleRow {
            joints,
            force,
            slope: h * slope,
            v_hat: (step.l - self.l_start) / h,
        }
    }
}

impl Actuators for Ankles {
    fn rows(&mut self, q: &[f64], qd_pred: &[f64], h: f64, out: &mut Vec<MuscleRow>) {
        let model = hill::model();
        for leg in &mut self.legs {
            let (angles, rates) = (leg.angles(q), leg.rates(qd_pred));
            let u = leg.excitation(q, qd_pred);
            for i in 0..leg.units.len() {
                let m = &model.muscles[leg.units[i].muscle];
                let joints = leg.joints(m, &angles);
                let unit = &mut leg.units[i];
                unit.excitation = u;
                unit.l_start = m.length(&angles);
                unit.f_start = unit.state.force(model, m, unit.l_start);
                let trial = unit.l_start + h * m.speed(&angles, &rates);
                let step = unit.state.implicit(model, m, trial, u, h);
                out.push(unit.row(joints, &step, h));
                unit.step = Some(step);
            }
        }
    }

    fn relinearise(&mut self, v_end: &[f64], rows: &mut [MuscleRow], h: f64) -> bool {
        let model = hill::model();
        let mut moved = false;
        let units = self.legs.iter_mut().flat_map(|l| l.units.iter_mut());
        for ((unit, row), v) in units.zip(rows.iter_mut()).zip(v_end) {
            let m = &model.muscles[unit.muscle];
            let step = unit.step.expect("rows before relinearise");
            let reached = unit.l_start + h * v;
            if (reached - step.l).abs() <= ROW_LENGTH_TOL_M
                && unit.state.row_mismatch(model, m, &step, reached, h) <= ROW_TOL * m.f0
            {
                continue;
            }
            let step = unit.state.implicit(model, m, reached, unit.excitation, h);
            *row = unit.row(std::mem::take(&mut row.joints), &step, h);
            unit.step = Some(step);
            moved = true;
        }
        moved
    }

    fn after(&mut self, q_end: &[f64], _qd_end: &[f64], _impulses: &[f64], _v_end: &[f64], h: f64) {
        let model = hill::model();
        for leg in &mut self.legs {
            let angles = leg.angles(q_end);
            for unit in &mut leg.units {
                let m = &model.muscles[unit.muscle];
                let step = unit.step.take().expect("rows before after");
                unit.state.commit(model, m, &step, m.length(&angles), h);
            }
        }
    }

    fn take_law(&mut self, link: usize, law: Option<(f64, f64, f64)>) -> bool {
        let Some(leg) = self.legs.iter_mut().find(|l| l.ankle.0 == link) else {
            return false;
        };
        leg.law = law;
        true
    }

    fn clone_box(&self) -> Box<dyn Actuators> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physcat::aba::caps::Caps;
    use crate::physcat::aba::harness::AbaCat;
    use crate::physcat::aba::solver::Settings;
    use crate::physcat::body::REAR;
    use crate::physcat::plant::{Engine, Layout};
    use crate::physcat::{DROP_M, Harness, PHYSICS_HZ, gains, scene, standing};

    /// p-stand on the ABA, its plant on `caps`: whether it fell, and its rear half's height at the end, m.
    fn stand(caps: Caps, seconds: f32) -> (Option<f32>, f32) {
        let mut sc = scene("p-stand");
        sc.seconds = seconds;
        let layout = Layout::default();
        let mut h = Harness::new(Engine::Aba, &sc, gains(), DROP_M, &layout, false);
        let st = standing(sc.yaw, DROP_M, layout.floor, layout.offset);
        let settings = Settings {
            caps,
            ..Settings::default()
        };
        h.plant = Box::new(AbaCat::cat(
            settings,
            st.pose[REAR],
            &st.angles,
            layout.boxes.clone(),
        ));
        let steps = (f64::from(seconds) * PHYSICS_HZ).round() as usize;
        while h.step < steps {
            h.advance();
        }
        (h.fell_at, h.plant.states()[REAR].pos.y)
    }

    /// M6.0's first visible step: the cat stands on its muscled hind ankles as it does on the Hill caps,
    /// its rear half within a centimetre of the same height.
    #[test]
    fn the_cat_stands_on_muscled_ankles() {
        let (fell, muscled) = stand(Caps::Ankles, 3.0);
        let (_, capped) = stand(Caps::Hill, 3.0);
        eprintln!("rear half at {muscled:.4} m on the muscled ankles, {capped:.4} m capped");
        assert_eq!(fell, None);
        assert!((muscled - capped).abs() < 0.01);
    }

    /// Each hind ankle has its four units, and the gastrocnemii and plantaris pull on the knee too
    /// (flexing it) while soleus crosses the ankle only; every unit extends the ankle.
    #[test]
    fn the_ankle_units_span_their_joints() {
        let tree = Tree::cat();
        let q = vec![0.0; tree.links.len()];
        let ankles = Ankles::new(&tree, &q);
        assert_eq!(ankles.legs.len(), 2);
        let model = hill::model();
        for leg in &ankles.legs {
            let angles = leg.angles(&q);
            for unit in &leg.units {
                let m = &model.muscles[unit.muscle];
                let joints = leg.joints(m, &angles);
                let spans_knee = joints.iter().any(|(l, _)| *l == leg.knee.0);
                assert_eq!(spans_knee, m.id != "SOL", "{}", m.id);
                let (_, dl) = joints
                    .iter()
                    .find(|(l, _)| *l == leg.ankle.0)
                    .expect("crosses the ankle");
                // Extending the ankle shortens the unit: dl/dθ against the joint's opening.
                assert!(dl * leg.ankle.1.slope < 0.0, "{} {dl}", m.id);
            }
        }
    }
}
