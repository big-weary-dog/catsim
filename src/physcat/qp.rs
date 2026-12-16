//! physcat's body-force QP (coupling amendment §3.2): the ground forces the stance paws are asked for.
//!
//! ```text
//! min_F  ‖S(A F − w*)‖²  +  Σᵢ Σ_j∈legᵢ ((Jᵢᵀ Fᵢ)_j / (τmax_j(dir) · cᵢ))²
//! s.t.   F_z,i ≥ 0,   |F_x,i|, |F_y,i| ≤ μ·F_z,i / √2         (stance paws only)
//! S = diag(1/(m g) ×3, 1/(m g ℓ) ×3) × 10³
//! ```
//!
//! A F is the wrench the paw forces put on the body about its centre of mass, w* the wrench the postural
//! loops want. The 10³ makes tracking dominate, so effort only chooses within what tracks; an unreachable
//! wrench gets the closest feasible forces.
//!
//! **Solver.** An exact primal active-set method (Nocedal & Wright 2006, §16.5) over the paws' five pyramid
//! rows each, dense and in f64, warm-started from the last step's forces and active rows. The amendment
//! named projected Gauss–Seidel; it doesn't converge here (the tracking weight leaves the effort optimum in
//! the internal-force null space, which no one-paw update can move along), so it was replaced. Each hinge's
//! effort weight takes the cap of the direction it pulls at the warm start; if a hinge's torque changes sign
//! in the solution, the problem is solved once more with the weights it gave. A solve that needs more than
//! `MAX_CHANGES` active-set changes returns its current, feasible iterate and counts a cap hit.

use bevy::math::{DMat3, DVec3};
use bevy::prelude::*;

/// Active-set changes (a row added or dropped) before a solve returns its iterate and counts a cap hit.
pub const MAX_CHANGES: usize = 30;
/// The wrench weight's factor over effort (§3.2).
const TRACKING: f64 = 1e3;
/// A step shorter than this, N, is no step: the working set is optimal or a row must go.
const STEP_N: f64 = 1e-9;

/// One hinge of a stance leg: the torque a paw force F asks of it is `lever · F`, and it pulls at most
/// `cap_plus` one way and `cap_minus` the other, N·m.
#[derive(Debug, Clone, Copy)]
pub struct Hinge {
    pub lever: Vec3,
    pub cap_plus: f32,
    pub cap_minus: f32,
}

/// A stance paw: where it touches, its leg's hinges and its support weight cᵢ.
#[derive(Debug, Clone)]
pub struct Paw {
    pub contact: Vec3,
    pub hinges: Vec<Hinge>,
    pub support: f32,
}

/// One step's problem.
#[derive(Debug, Clone)]
pub struct Problem {
    pub com: Vec3,
    /// Wanted force and moment about `com`, world, N and N·m.
    pub force: Vec3,
    pub moment: Vec3,
    /// Body weight m·g, N, and the girdle separation ℓ, m.
    pub weight: f32,
    pub girdles_m: f32,
    pub friction: f32,
    /// The pyramid's horizontal axes: across and along the heading.
    pub right: Vec3,
    pub heading: Vec3,
    /// Per leg; `None` off the ground.
    pub paws: [Option<Paw>; 4],
}

/// What one solve gave.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Solution {
    /// The ground force on each paw, world, N (zero off the ground).
    pub forces: [Vec3; 4],
    /// ‖S(A F − w*)‖.
    pub residual: f32,
    /// Active-set changes made.
    pub changes: usize,
    pub capped: bool,
}

/// The solver's memory: the warm start and the cap counter.
#[derive(Debug, Clone, Default)]
pub struct Solver {
    /// Last step's forces in each paw's (right, up, heading) frame, and its active rows.
    warm: [DVec3; 4],
    active: [[bool; ROWS]; 4],
    pub cap_hits: usize,
}

/// Pyramid rows per paw, each `row · f ≥ 0` on the paw's (right, up, heading) force: the four faces, which
/// imply up ≥ 0 (so that row is left out: at the apex it would only make the working set dependent).
const ROWS: usize = 4;

fn rows(edge: f64) -> [DVec3; ROWS] {
    [
        DVec3::new(-1.0, edge, 0.0),
        DVec3::new(1.0, edge, 0.0),
        DVec3::new(0.0, edge, -1.0),
        DVec3::new(0.0, edge, 1.0),
    ]
}

/// Solves the square system `m x = rhs` (row-major `n × n`) by Gaussian elimination with partial pivoting.
fn solve_dense(m: &mut [f64], rhs: &mut [f64], n: usize) -> Option<()> {
    for col in 0..n {
        let pivot =
            (col..n).max_by(|a, b| m[a * n + col].abs().total_cmp(&m[b * n + col].abs()))?;
        if m[pivot * n + col].abs() < 1e-14 {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                m.swap(pivot * n + k, col * n + k);
            }
            rhs.swap(pivot, col);
        }
        for r in col + 1..n {
            let f = m[r * n + col] / m[col * n + col];
            if f != 0.0 {
                for k in col..n {
                    m[r * n + k] -= f * m[col * n + k];
                }
                rhs[r] -= f * rhs[col];
            }
        }
    }
    for col in (0..n).rev() {
        let mut v = rhs[col];
        for k in col + 1..n {
            v -= m[col * n + k] * rhs[k];
        }
        rhs[col] = v / m[col * n + col];
    }
    Some(())
}

/// The paws on the ground, in their order, with what the QP needs of each.
struct Setup {
    legs: Vec<usize>,
    /// Per paw: S-scaled wrench map columns (force rows, moment rows) in its local frame.
    map: Vec<[[DVec3; 2]; 3]>,
    /// Per paw: hinge levers in its local frame, caps and support.
    hinges: Vec<Vec<(DVec3, f64, f64)>>,
    support: Vec<f64>,
    /// S·w*.
    target: [DVec3; 2],
    basis: DMat3,
    edge: f64,
}

impl Setup {
    fn new(p: &Problem) -> Self {
        let s_f = TRACKING / f64::from(p.weight);
        let s_m = TRACKING / (f64::from(p.weight) * f64::from(p.girdles_m));
        let basis = DMat3::from_cols(p.right.as_dvec3(), DVec3::Y, p.heading.as_dvec3());
        let mut setup = Setup {
            legs: Vec::new(),
            map: Vec::new(),
            hinges: Vec::new(),
            support: Vec::new(),
            target: [p.force.as_dvec3() * s_f, p.moment.as_dvec3() * s_m],
            basis,
            edge: f64::from(p.friction) / std::f64::consts::SQRT_2,
        };
        for (leg, paw) in p.paws.iter().enumerate() {
            let Some(paw) = paw else { continue };
            let r = (paw.contact - p.com).as_dvec3();
            setup.legs.push(leg);
            setup.map.push(std::array::from_fn(|c| {
                let axis = basis.col(c);
                [axis * s_f, r.cross(axis) * s_m]
            }));
            setup.hinges.push(
                paw.hinges
                    .iter()
                    .map(|h| {
                        (
                            basis.transpose() * h.lever.as_dvec3(),
                            f64::from(h.cap_plus),
                            f64::from(h.cap_minus),
                        )
                    })
                    .collect(),
            );
            setup.support.push(f64::from(paw.support));
        }
        setup
    }

    /// The Hessian (row-major, 3n × 3n) and linear term of ½xᵀHx + cᵀx, each hinge weighted by the cap
    /// of the direction `x` has it pull.
    fn quadratic(&self, x: &[DVec3]) -> (Vec<f64>, Vec<f64>) {
        let n = 3 * self.legs.len();
        let mut h = vec![0.0; n * n];
        let mut c = vec![0.0; n];
        for (k, map_k) in self.map.iter().enumerate() {
            for (a, col_a) in map_k.iter().enumerate() {
                let i = 3 * k + a;
                c[i] = -(col_a[0].dot(self.target[0]) + col_a[1].dot(self.target[1]));
                for (l, map_l) in self.map.iter().enumerate() {
                    for (b, col_b) in map_l.iter().enumerate() {
                        h[i * n + 3 * l + b] = col_a[0].dot(col_b[0]) + col_a[1].dot(col_b[1]);
                    }
                }
            }
            for &(lever, plus, minus) in &self.hinges[k] {
                let cap = if lever.dot(x[k]) >= 0.0 { plus } else { minus } * self.support[k];
                let w = 1.0 / (cap * cap);
                for a in 0..3 {
                    for b in 0..3 {
                        h[(3 * k + a) * n + 3 * k + b] += w * lever[a] * lever[b];
                    }
                }
            }
        }
        (h, c)
    }

    fn signs(&self, x: &[DVec3]) -> Vec<bool> {
        self.hinges
            .iter()
            .zip(x)
            .flat_map(|(hs, f)| hs.iter().map(move |(lever, ..)| lever.dot(*f) >= 0.0))
            .collect()
    }

    fn residual(&self, x: &[DVec3]) -> f64 {
        let mut w = [-self.target[0], -self.target[1]];
        for (map, f) in self.map.iter().zip(x) {
            for (c, col) in map.iter().enumerate() {
                w[0] += col[0] * f[c];
                w[1] += col[1] * f[c];
            }
        }
        (w[0].length_squared() + w[1].length_squared()).sqrt()
    }
}

/// One primal active-set solve from the feasible `x` with working rows `active`, counting its changes into
/// `changes`; false past `MAX_CHANGES`, with `x` the last feasible iterate.
fn active_set(
    setup: &Setup,
    h: &[f64],
    c: &[f64],
    x: &mut [DVec3],
    active: &mut [[bool; ROWS]],
    changes: &mut usize,
) -> bool {
    let rows = rows(setup.edge);
    let paws = x.len();
    let n = 3 * paws;
    // After a step of length zero, rows are dropped by Bland's rule (the first with a negative
    // multiplier), so a degenerate vertex can't cycle.
    let mut degenerate = false;
    loop {
        let held: &[[bool; ROWS]] = active;
        let working: Vec<(usize, usize)> = (0..paws)
            .flat_map(|k| (0..ROWS).filter(move |r| held[k][*r]).map(move |r| (k, r)))
            .collect();
        let m = working.len();
        let size = n + m;
        // [H −Aᵀ; A 0] [p; λ] = [−(Hx + c); 0]
        let mut kkt = vec![0.0; size * size];
        let mut rhs = vec![0.0; size];
        for i in 0..n {
            let mut g = c[i];
            for j in 0..n {
                kkt[i * size + j] = h[i * n + j];
                g += h[i * n + j] * x[j / 3][j % 3];
            }
            rhs[i] = -g;
        }
        for (w, &(k, r)) in working.iter().enumerate() {
            for a in 0..3 {
                kkt[(3 * k + a) * size + n + w] = -rows[r][a];
                kkt[(n + w) * size + 3 * k + a] = rows[r][a];
            }
        }
        if solve_dense(&mut kkt, &mut rhs, size).is_none() {
            // A dependent working set: drop its last row and go on.
            let (k, r) = *working.last().expect("a singular system has working rows");
            active[k][r] = false;
            *changes += 1;
            if *changes > MAX_CHANGES {
                return false;
            }
            continue;
        }
        let step: Vec<DVec3> = (0..paws)
            .map(|k| DVec3::new(rhs[3 * k], rhs[3 * k + 1], rhs[3 * k + 2]))
            .collect();
        let length = step.iter().map(|s| s.length_squared()).sum::<f64>().sqrt();
        if length < STEP_N {
            let negative = (0..m).filter(|w| rhs[n + w] < 0.0);
            let drop = if degenerate {
                negative.min()
            } else {
                negative.min_by(|a, b| rhs[n + a].total_cmp(&rhs[n + b]))
            };
            let Some(w) = drop else {
                return true;
            };
            let (k, r) = working[w];
            active[k][r] = false;
        } else {
            let mut alpha = 1.0;
            let mut blocking = None;
            for k in 0..paws {
                for (r, row) in rows.iter().enumerate() {
                    // A row the working set already spans has `along` zero, up to rounding.
                    let along = row.dot(step[k]);
                    if active[k][r] || along >= -1e-9 * row.length() * length {
                        continue;
                    }
                    let to = (-row.dot(x[k]) / along).max(0.0);
                    if to < alpha {
                        alpha = to;
                        blocking = Some((k, r));
                    }
                }
            }
            for (f, s) in x.iter_mut().zip(&step) {
                *f += *s * alpha;
            }
            degenerate = alpha == 0.0;
            let Some((k, r)) = blocking else { continue };
            active[k][r] = true;
        }
        *changes += 1;
        if *changes > MAX_CHANGES {
            return false;
        }
    }
}

impl Solver {
    pub fn solve(&mut self, p: &Problem) -> Solution {
        let setup = Setup::new(p);
        if setup.legs.is_empty() {
            self.warm = [DVec3::ZERO; 4];
            self.active = [[false; ROWS]; 4];
            return Solution::default();
        }
        let rows = rows(setup.edge);
        // The warm start, put back on the pyramid, keeping the rows that were active and still hold.
        let mut x: Vec<DVec3> = setup
            .legs
            .iter()
            .map(|&leg| {
                let f = self.warm[leg];
                let up = f.y.max(0.0);
                let bound = setup.edge * up;
                DVec3::new(f.x.clamp(-bound, bound), up, f.z.clamp(-bound, bound))
            })
            .collect();
        let mut active: Vec<[bool; ROWS]> = setup
            .legs
            .iter()
            .zip(&x)
            .map(|(&leg, f)| {
                let mut a = [false; ROWS];
                for (r, row) in rows.iter().enumerate() {
                    a[r] = self.active[leg][r] && row.dot(*f).abs() < 1e-9;
                }
                // At the apex every face holds; three span it.
                if a.iter().all(|b| *b) {
                    a[3] = false;
                }
                a
            })
            .collect();
        let mut changes = 0;
        let mut converged = true;
        let mut signs = setup.signs(&x);
        for _ in 0..2 {
            let (h, c) = setup.quadratic(&x);
            converged = active_set(&setup, &h, &c, &mut x, &mut active, &mut changes);
            let now = setup.signs(&x);
            if !converged || now == signs {
                break;
            }
            signs = now;
        }
        if !converged {
            self.cap_hits += 1;
        }
        let mut forces = [Vec3::ZERO; 4];
        self.warm = [DVec3::ZERO; 4];
        self.active = [[false; ROWS]; 4];
        for (k, &leg) in setup.legs.iter().enumerate() {
            self.warm[leg] = x[k];
            self.active[leg] = active[k];
            forces[leg] = (setup.basis * x[k]).as_vec3();
        }
        Solution {
            forces,
            residual: setup.residual(&x) as f32,
            changes,
            capped: !converged,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A symmetric four-paw stance under the body's own weight, each leg one ab/ad hinge at its girdle.
    fn stance(force: Vec3, moment: Vec3) -> Problem {
        let com = Vec3::new(0.0, 0.25, 0.0);
        let paw = |x: f32, z: f32| {
            let contact = Vec3::new(x, 0.0, z);
            let girdle = Vec3::new(x.signum() * 0.04, 0.22, z);
            let axis = Vec3::Z * x.signum();
            Some(Paw {
                contact,
                hinges: vec![
                    Hinge {
                        lever: -axis.cross(contact - girdle),
                        cap_plus: 0.4,
                        cap_minus: 1.2,
                    },
                    Hinge {
                        lever: -Vec3::X.cross(contact - girdle),
                        cap_plus: 2.0,
                        cap_minus: 2.0,
                    },
                ],
                support: 1.0,
            })
        };
        Problem {
            com,
            force,
            moment,
            weight: 40.0,
            girdles_m: 0.3,
            friction: 1.0,
            right: Vec3::X,
            heading: Vec3::NEG_Z,
            paws: [
                paw(-0.04, -0.15),
                paw(0.04, -0.15),
                paw(-0.075, 0.15),
                paw(0.075, 0.15),
            ],
        }
    }

    #[test]
    fn symmetric_stance_gets_mirrored_inward_forces() {
        let mut solver = Solver::default();
        let p = stance(Vec3::Y * 40.0, Vec3::ZERO);
        let first = solver.solve(&p);
        let again = solver.solve(&p);
        for s in [first, again] {
            assert!(!s.capped, "{s:?}");
            let f = s.forces;
            let total: Vec3 = f.iter().sum();
            assert!((total - Vec3::Y * 40.0).length() < 0.05, "{total}");
            for (l, r) in [(0, 1), (2, 3)] {
                assert!(
                    (f[l] - f[r] * Vec3::new(-1.0, 1.0, 1.0)).length() < 1e-3,
                    "{f:?}"
                );
            }
            // The hind paws stand outside their girdles: least ab/ad effort pushes them in.
            assert!(f[2].x > 0.1 && f[3].x < -0.1, "{f:?}");
        }
        assert_eq!(
            again.changes, 0,
            "a warm start at the optimum moves nothing"
        );
    }

    #[test]
    fn an_unreachable_wrench_stays_on_the_pyramid() {
        let mut solver = Solver::default();
        let s = solver.solve(&stance(Vec3::new(60.0, 40.0, 0.0), Vec3::ZERO));
        assert!(!s.capped);
        for f in s.forces {
            let bound = f.y / std::f32::consts::SQRT_2 + 1e-4;
            assert!(
                f.y >= -1e-6 && f.x.abs() <= bound && f.z.abs() <= bound,
                "{f}"
            );
        }
        assert!(s.residual > 1.0);
    }
}
