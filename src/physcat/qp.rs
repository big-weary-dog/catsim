//! physcat's body-force QP (coupling amendment §3.2): the ground forces the stance paws are asked for.
//!
//! ```text
//! min_F  ‖S(A F − w*)‖²  +  Σᵢ Σ_j∈legᵢ ((Jᵢᵀ Fᵢ)_j / (τmax_j(dir) · cᵢ))²
//! s.t.   F_z,i ≥ 0,   |F_x,i|, |F_y,i| ≤ μ·F_z,i / √2         (stance paws only)
//!        F_z,i ≥ f_min,i                                    (where the caller floors a paw)
//!        −max(0, cap⁻_j + g_j) ≤ (Jᵢᵀ Fᵢ)_j ≤ max(0, cap⁺_j − g_j)   (each hinge, design rev 3.3 §9.1 item 3)
//! S = diag(1/(m g) ×3;  1/(m g ℓ_p) about the right, 1/(m g ℓ) about the up, 1/(m g ℓ_r) about the heading) × 10³
//! ```
//!
//! A F is the wrench the paw forces put on the body about its centre of mass, w* the wrench the postural
//! loops want. Each moment axis has its own lever: ℓ_p pitch's, ℓ yaw's (the girdle separation), ℓ_r roll's. A
//! single moment scale for all three weights a miss about a short lever (ℓ/lever)² too little, so an
//! unreachable wrench gives up that axis first; the caller picks the levers (a walk's stance: pitch on the
//! half girdle separation, roll on the paws' half-track). The 10³ makes tracking dominate, so effort only chooses within what tracks; an unreachable
//! wrench gets the closest feasible forces, and its miss shows in the residual.
//!
//! **Torque rows.** The caps are the muscle's at the hinge's measured angle and rate; g_j is the torque that
//! holds up the limb below it, taken out of what the QP may ask. Every bound is floored at 0, so F = 0 is
//! always feasible: the solver's start, and no weight trading torque excess against wrench error. A hinge
//! whose limb needs more than its cap gets bound 0 (gravity-limited; the caller counts it).
//!
//! **Normal floor.** A caller may floor a paw's normal force (`Problem::fz_min`) so that the effort optimum
//! doesn't unload a paw it means to keep down. The floored paw starts at (0, f_min, 0) instead of F = 0
//! when its warm start is below the floor; if its torque rows refuse that point, its floor is dropped for
//! the step, so the problem stays feasible.
//!
//! **Solver.** An exact primal active-set method (Nocedal & Wright 2006, §16.5) over the paws' five pyramid
//! rows each, dense and in f64, warm-started from the last step's forces and active rows. The amendment
//! named projected Gauss–Seidel; it doesn't converge here (the tracking weight leaves the effort optimum in
//! the internal-force null space, which no one-paw update can move along), so it was replaced. Each paw has
//! its four pyramid rows and two torque rows per hinge; a warm start the torque rows refuse is pulled
//! toward F = 0 until they hold. Each hinge's
//! effort weight takes the cap of the direction it pulls at the warm start; if a hinge's torque changes sign
//! in the solution, the problem is solved once more with the weights it gave. A solve that needs more than
//! `MAX_CHANGES` active-set changes returns its current, feasible iterate and counts a cap hit.

use bevy::math::{DMat3, DVec3};
use bevy::prelude::*;

/// Active-set changes (a row added or dropped) before a solve returns its iterate and counts a cap hit
/// [E]: about 2× the rows of four paws (16 pyramid and 32 torque rows), the ratio 30 had to the 16
/// pyramid rows alone.
pub const MAX_CHANGES: usize = 96;
/// The wrench weight's factor over effort (§3.2).
const TRACKING: f64 = 1e3;
/// A step shorter than this, N, is no step: the working set is optimal or a row must go.
const STEP_N: f64 = 1e-9;

/// One hinge of a stance leg: the torque a paw force F asks of it is `lever · F`, and it pulls at most
/// `cap_plus` one way and `cap_minus` the other, N·m (the effort weights). The torque rows hold
/// `−bound_minus ≤ lever · F ≤ bound_plus` (`bounds`).
#[derive(Debug, Clone, Copy)]
pub struct Hinge {
    pub lever: Vec3,
    pub cap_plus: f32,
    pub cap_minus: f32,
    pub bound_plus: f32,
    pub bound_minus: f32,
}

/// The least cap an effort weight divides by, N·m: `plant`'s floor on the same caps.
const MIN_CAP: f64 = 1e-6;

/// The torque rows' bounds (`bound_plus`, `bound_minus`) of a hinge with caps `cap_plus`, `cap_minus` (N·m,
/// both ≥ 0) whose limb takes `g` (signed in the plus direction): what each direction has left after
/// holding the limb, floored at 0.
pub fn bounds(cap_plus: f32, cap_minus: f32, g: f32) -> (f32, f32) {
    ((cap_plus - g).max(0.0), (cap_minus + g).max(0.0))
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
    /// Body weight m·g, N.
    pub weight: f32,
    /// Each moment axis's lever, m: yaw's, the girdle separation ℓ; pitch's ℓ_p; roll's ℓ_r.
    pub girdles_m: f32,
    pub pitch_m: f32,
    pub roll_m: f32,
    pub friction: f32,
    /// The pyramid's horizontal axes: across and along the heading.
    pub right: Vec3,
    pub heading: Vec3,
    /// Per leg; `None` off the ground.
    pub paws: [Option<Paw>; 4],
    /// Per leg: the least normal force the QP may give a paw on the ground, N; 0 is none.
    pub fz_min: [f32; 4],
}

/// What one solve gave.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Solution {
    /// The ground force on each paw, world, N (zero off the ground).
    pub forces: [Vec3; 4],
    /// ‖S(A F − w*)‖.
    pub residual: f32,
    /// A F − w*, unscaled, per row: the force miss (N) and the moment miss (N·m).
    pub miss: [Vec3; 2],
    /// Active-set changes made.
    pub changes: usize,
    pub capped: bool,
}

/// The solver's memory: the warm start and the cap counter.
#[derive(Debug, Clone, Default)]
pub struct Solver {
    /// Last step's forces in each paw's (right, up, heading) frame, and its active rows.
    warm: [DVec3; 4],
    active: [Vec<bool>; 4],
    pub cap_hits: usize,
}

/// Pyramid rows per paw, each `row · f ≥ 0` on the paw's (right, up, heading) force: the four faces, which
/// imply up ≥ 0 (so that row is left out: at the apex it would only make the working set dependent).
const PYRAMID: usize = 4;

fn pyramid(edge: f64) -> [DVec3; PYRAMID] {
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
    /// Per paw: its rows `row · f ≥ b`, the pyramid's, two per hinge, then the normal floor's if it has one.
    rows: Vec<Vec<(DVec3, f64)>>,
    /// Per paw: its normal floor, N (0: none, and no row).
    floor: Vec<f64>,
    support: Vec<f64>,
    /// S·w*.
    target: [DVec3; 2],
    /// S's force factor and moment matrix (world).
    scale: (f64, DMat3),
    basis: DMat3,
}

impl Setup {
    fn new(p: &Problem) -> Self {
        let s_f = TRACKING / f64::from(p.weight);
        let basis = DMat3::from_cols(p.right.as_dvec3(), DVec3::Y, p.heading.as_dvec3());
        let per = |lever: f32| TRACKING / (f64::from(p.weight) * f64::from(lever));
        let s_m = basis
            * DMat3::from_diagonal(DVec3::new(per(p.pitch_m), per(p.girdles_m), per(p.roll_m)))
            * basis.transpose();
        let mut setup = Setup {
            legs: Vec::new(),
            map: Vec::new(),
            hinges: Vec::new(),
            rows: Vec::new(),
            floor: Vec::new(),
            support: Vec::new(),
            target: [p.force.as_dvec3() * s_f, s_m * p.moment.as_dvec3()],
            scale: (s_f, s_m),
            basis,
        };
        let edge = f64::from(p.friction) / std::f64::consts::SQRT_2;
        for (leg, paw) in p.paws.iter().enumerate() {
            let Some(paw) = paw else { continue };
            let r = (paw.contact - p.com).as_dvec3();
            setup.legs.push(leg);
            setup.map.push(std::array::from_fn(|c| {
                let axis = basis.col(c);
                [axis * s_f, s_m * r.cross(axis)]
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
            let mut rows: Vec<(DVec3, f64)> = pyramid(edge).map(|r| (r, 0.0)).into();
            for h in &paw.hinges {
                let lever = basis.transpose() * h.lever.as_dvec3();
                rows.push((lever, -f64::from(h.bound_minus)));
                rows.push((-lever, -f64::from(h.bound_plus)));
            }
            let floor = f64::from(p.fz_min[leg].max(0.0));
            if floor > 0.0 {
                rows.push((DVec3::Y, floor));
            }
            setup.floor.push(floor);
            setup.rows.push(rows);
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
                // A direction whose muscles are slack (a Hill cap of 0 at that angle) is held by its bound
                // row; its weight is floored as the avian plant floors the same cap, so it stays finite.
                let cap = (if lever.dot(x[k]) >= 0.0 { plus } else { minus } * self.support[k])
                    .max(MIN_CAP);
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

    /// S(A F − w*).
    fn miss(&self, x: &[DVec3]) -> [DVec3; 2] {
        let mut w = [-self.target[0], -self.target[1]];
        for (map, f) in self.map.iter().zip(x) {
            for (c, col) in map.iter().enumerate() {
                w[0] += col[0] * f[c];
                w[1] += col[1] * f[c];
            }
        }
        w
    }
}

/// One primal active-set solve from the feasible `x` with working rows `active`, counting its changes into
/// `changes`; false past `MAX_CHANGES`, with `x` the last feasible iterate.
fn active_set(
    setup: &Setup,
    h: &[f64],
    c: &[f64],
    x: &mut [DVec3],
    active: &mut [Vec<bool>],
    changes: &mut usize,
) -> bool {
    let rows = &setup.rows;
    let paws = x.len();
    let n = 3 * paws;
    // After a step of length zero, rows are dropped by Bland's rule (the first with a negative
    // multiplier), so a degenerate vertex can't cycle.
    let mut degenerate = false;
    let mut optimal = false;
    loop {
        let held: &[Vec<bool>] = active;
        let working: Vec<(usize, usize)> = (0..paws)
            .flat_map(|k| {
                (0..held[k].len())
                    .filter(move |r| held[k][*r])
                    .map(move |r| (k, r))
            })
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
                kkt[(3 * k + a) * size + n + w] = -rows[k][r].0[a];
                kkt[(n + w) * size + 3 * k + a] = rows[k][r].0[a];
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
        if length < STEP_N || std::mem::take(&mut optimal) {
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
                for (r, &(row, b)) in rows[k].iter().enumerate() {
                    // A row the working set already spans has `along` zero, up to rounding.
                    let along = row.dot(step[k]);
                    if active[k][r] || along >= -1e-9 * row.length() * length {
                        continue;
                    }
                    let to = ((b - row.dot(x[k])) / along).max(0.0);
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
            let Some((k, r)) = blocking else {
                // A full step lands on the working set's optimum: the next pass only reads its
                // multipliers (Nocedal & Wright, Alg. 16.3), whatever rounding leaves in its step.
                optimal = true;
                continue;
            };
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
        let mut setup = Setup::new(p);
        if setup.legs.is_empty() {
            self.warm = [DVec3::ZERO; 4];
            self.active = Default::default();
            return Solution::default();
        }
        let edge = f64::from(p.friction) / std::f64::consts::SQRT_2;
        // The warm start, put back on the pyramid, then pulled toward F = 0 (feasible: every bound is ≥ 0)
        // until its torque rows hold; keeping the rows that were active and still hold. A floored paw left
        // below its floor starts on it, at (0, f_min, 0), if its torque rows hold there; if not, its floor
        // is dropped for this step.
        let mut x: Vec<DVec3> = Vec::with_capacity(setup.legs.len());
        for k in 0..setup.legs.len() {
            let torque = PYRAMID..PYRAMID + 2 * setup.hinges[k].len();
            let holds = |f: DVec3| {
                setup.rows[k][torque.clone()]
                    .iter()
                    .all(|(row, b)| row.dot(f) >= *b - 1e-12)
            };
            let f = self.warm[setup.legs[k]];
            let up = f.y.max(0.0);
            let bound = edge * up;
            let f = DVec3::new(f.x.clamp(-bound, bound), up, f.z.clamp(-bound, bound));
            let t = setup.rows[k][torque.clone()]
                .iter()
                .filter(|(row, b)| row.dot(f) < *b)
                .map(|(row, b)| b / row.dot(f))
                .fold(1.0_f64, f64::min);
            let mut f = f * t;
            let floor = setup.floor[k];
            if floor > 0.0 && f.y < floor {
                let on = DVec3::new(0.0, floor, 0.0);
                if holds(on) {
                    f = on;
                } else {
                    setup.rows[k].pop();
                    setup.floor[k] = 0.0;
                }
            }
            x.push(f);
        }
        let mut active: Vec<Vec<bool>> = setup
            .legs
            .iter()
            .zip(&x)
            .zip(&setup.rows)
            .map(|((&leg, f), rows)| {
                let was = &self.active[leg];
                let mut a: Vec<bool> = rows
                    .iter()
                    .enumerate()
                    .map(|(r, (row, b))| {
                        was.len() == rows.len() && was[r] && (row.dot(*f) - b).abs() < 1e-9
                    })
                    .collect();
                // At the apex every face holds; three span it.
                if a[..PYRAMID].iter().all(|b| *b) {
                    a[PYRAMID - 1] = false;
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
        self.active = Default::default();
        for (k, &leg) in setup.legs.iter().enumerate() {
            self.warm[leg] = x[k];
            self.active[leg] = active[k].clone();
            forces[leg] = (setup.basis * x[k]).as_vec3();
        }
        let miss = setup.miss(&x);
        Solution {
            forces,
            residual: (miss[0].length_squared() + miss[1].length_squared()).sqrt() as f32,
            miss: [
                (miss[0] / setup.scale.0).as_vec3(),
                (setup.scale.1.inverse() * miss[1]).as_vec3(),
            ],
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
                        bound_plus: 1e3,
                        bound_minus: 1e3,
                    },
                    Hinge {
                        lever: -Vec3::X.cross(contact - girdle),
                        cap_plus: 2.0,
                        cap_minus: 2.0,
                        bound_plus: 1e3,
                        bound_minus: 1e3,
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
            pitch_m: 0.15,
            roll_m: 0.06,
            friction: 1.0,
            right: Vec3::X,
            heading: Vec3::NEG_Z,
            paws: [
                paw(-0.04, -0.15),
                paw(0.04, -0.15),
                paw(-0.075, 0.15),
                paw(0.075, 0.15),
            ],
            fz_min: [0.0; 4],
        }
    }

    /// The normal floor: a sideways force with no roll moment needs a load transfer across the paws. Unfloored,
    /// the effort optimum unloads a paw; floored at 1.2 N, every paw keeps the floor, the fores take a share of
    /// the transfer, and the wrench still tracks.
    #[test]
    fn the_floor_keeps_every_paw_loaded() {
        let free = stance(Vec3::new(8.0, 40.0, 0.0), Vec3::ZERO);
        let floored = Problem {
            fz_min: [1.2; 4],
            ..free.clone()
        };
        let a = Solver::default().solve(&free);
        let b = Solver::default().solve(&floored);
        let normals = |s: &Solution| s.forces.map(|f| f.y);
        eprintln!(
            "free {:?} floored {:?} miss {:?}",
            normals(&a),
            normals(&b),
            b.miss
        );
        assert!(normals(&a).iter().any(|n| *n < 1.2), "{:?}", normals(&a));
        assert!(
            normals(&b).iter().all(|n| *n >= 1.2 - 1e-4),
            "{:?}",
            normals(&b)
        );
        assert!(
            b.miss[0].length() < 0.05 && b.miss[1].length() < 0.01,
            "{:?}",
            b.miss
        );
        let fores = |s: &Solution| (s.forces[0].y - s.forces[1].y).abs();
        assert!(fores(&b) > fores(&a), "the fores take more of the transfer");
    }

    /// A floored paw whose torque rows refuse its floor point (a gravity-limited hinge: no torque either
    /// way) loses the floor for the step: the solve starts feasible and stays so, the torque row holding.
    #[test]
    fn a_floor_the_torque_rows_refuse_falls_back() {
        let mut p = stance(Vec3::new(0.0, 40.0, 0.0), Vec3::ZERO);
        p.fz_min = [1.2; 4];
        if let Some(paw) = &mut p.paws[2] {
            paw.hinges[0].bound_plus = 0.0;
            paw.hinges[0].bound_minus = 0.0;
        }
        let s = Solver::default().solve(&p);
        let lever = p.paws[2].as_ref().expect("paw").hinges[0].lever;
        assert!(s.forces.iter().all(|f| f.is_finite()));
        assert!(lever.dot(s.forces[2]).abs() < 1e-4, "the torque row holds");
        assert!(
            lever.y.abs() > 1e-3,
            "the floor point (0, 1.2, 0) asks the bound-0 hinge for torque, so its start is refused"
        );
        assert!(!s.capped);
        assert!(
            s.forces
                .iter()
                .enumerate()
                .all(|(l, f)| l == 2 || f.y >= 1.2 - 1e-4)
        );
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
    fn each_moment_axis_is_scaled_by_its_own_lever() {
        // The same 1 N·m miss about each axis: pitch's scaled over m·g·ℓ_p, yaw's over m·g·ℓ, roll's over m·g·ℓ_r.
        let p = stance(Vec3::ZERO, Vec3::ZERO);
        let setup = Setup::new(&p);
        let per = |lever: f32| TRACKING / f64::from(p.weight * lever);
        for (axis, lever) in [
            (p.right, p.pitch_m),
            (Vec3::Y, p.girdles_m),
            (p.heading, p.roll_m),
        ] {
            let scaled = setup.scale.1 * axis.as_dvec3();
            assert!(
                (scaled - axis.as_dvec3() * per(lever)).length() < 1e-6 * per(lever),
                "{axis}: {scaled}"
            );
        }
        // So a roll miss weighs (ℓ_p/ℓ_r)² a pitch miss of the same moment.
        let ratio = (setup.scale.1 * p.heading.as_dvec3()).length_squared()
            / (setup.scale.1 * p.right.as_dvec3()).length_squared();
        let want = f64::from(p.pitch_m / p.roll_m).powi(2);
        assert!((ratio / want - 1.0).abs() < 1e-6, "{ratio} vs {want}");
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

    /// Every paw's every torque row, as `(lever · F, −bound_minus, bound_plus)`.
    fn torques(p: &Problem, s: &Solution) -> Vec<(f32, f32, f32)> {
        p.paws
            .iter()
            .zip(s.forces)
            .filter_map(|(paw, f)| paw.as_ref().map(|paw| (paw, f)))
            .flat_map(|(paw, f)| {
                paw.hinges
                    .iter()
                    .map(move |h| (h.lever.dot(f), -h.bound_minus, h.bound_plus))
            })
            .collect()
    }

    #[test]
    fn torque_rows_hold_and_the_shortfall_is_residual() {
        // A push along the heading only the pitch hinges (lever along z) can make.
        let free = stance(Vec3::new(0.0, 40.0, -20.0), Vec3::ZERO);
        let open = Solver::default().solve(&free);
        assert!(open.residual < 0.05, "{open:?}");
        // Each hinge allowed a third of the torque the free solve asked of it, the way it pulled.
        let mut p = free.clone();
        for (paw, f) in p.paws.iter_mut().zip(open.forces) {
            for h in &mut paw.as_mut().unwrap().hinges {
                let tau = h.lever.dot(f);
                (h.bound_plus, h.bound_minus) =
                    bounds(tau.max(0.0) / 3.0, (-tau).max(0.0) / 3.0, 0.0);
            }
        }
        let s = Solver::default().solve(&p);
        assert!(!s.capped, "{s:?}");
        for (tau, lo, hi) in torques(&p, &s) {
            assert!(
                tau >= lo - 1e-6 && tau <= hi + 1e-6,
                "{tau} outside {lo}–{hi}"
            );
        }
        assert!(
            s.residual > open.residual + 1.0,
            "{} vs {}",
            s.residual,
            open.residual
        );
        assert!(
            (s.miss[0].z - 20.0 / 1.5).abs() < 0.1,
            "the two thirds of the push not made show as the force miss: {:?}",
            s.miss
        );
    }

    #[test]
    fn a_gravity_limited_hinge_gets_nothing_and_the_solve_is_feasible() {
        let mut p = stance(Vec3::Y * 40.0, Vec3::ZERO);
        // The limb below takes more than either cap: both bounds 0, so only F = 0 holds the rows.
        for paw in p.paws.iter_mut() {
            let h = &mut paw.as_mut().unwrap().hinges[1];
            (h.bound_plus, h.bound_minus) = bounds(h.cap_plus, h.cap_minus, 5.0);
            assert_eq!(h.bound_plus, 0.0);
        }
        let mut solver = Solver::default();
        // A warm start that the rows refuse, from a solve without them.
        solver.solve(&stance(Vec3::Y * 40.0, Vec3::ZERO));
        let s = solver.solve(&p);
        assert!(!s.capped, "{s:?}");
        for (tau, lo, hi) in torques(&p, &s) {
            assert!(
                tau >= lo - 1e-6 && tau <= hi + 1e-6,
                "{tau} outside {lo}–{hi}"
            );
        }
        for f in s.forces {
            let bound = f.y / std::f32::consts::SQRT_2 + 1e-4;
            assert!(
                f.y >= -1e-6 && f.x.abs() <= bound && f.z.abs() <= bound,
                "{f}"
            );
        }
    }

    #[test]
    fn at_the_shortening_limit_that_direction_has_no_bound() {
        use super::super::muscle::{self, Group};
        let theta = 0.0;
        // The knee's shortening limit turning +: the first whole rad/s where its muscles stop pulling.
        let limit = (1..400)
            .map(|w| w as f32)
            .find(|&w| muscle::cap(Group::Knee, 1.0, theta, w) <= 0.0)
            .expect("a shortening limit");
        let plus = muscle::cap(Group::Knee, 1.0, theta, limit);
        let minus = muscle::cap(Group::Knee, -1.0, theta, limit);
        let (hi, lo) = bounds(plus, minus, 0.0);
        assert!(hi < 1e-6, "{hi}");
        assert!(lo > 0.0, "lengthening keeps its cap: {lo}");
    }
}
