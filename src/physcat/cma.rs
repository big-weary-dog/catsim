//! physcat's CMA-ES (coupling amendment §6.3, `reports/catsim-physcat-coupling.md`): the standard
//! (μ/μ_w, λ) strategy of Hansen's tutorial ("The CMA Evolution Strategy: A Tutorial", 2016, Table 1
//! defaults), minimising over candidates ranked by `Score`.
//!
//! The whole search is one serde struct, `Cma`: mean, σ, C, the two paths, the generation, the RNG and the
//! population being scored, and the best so far. Nothing else carries state between generations (B and D
//! are recomputed from C), so a `Cma` written after any generation and read back resumes bit for bit.
//! `ask` samples a population (once per generation; a resumed state keeps its population), `tell` takes its
//! scores and moves the search.

use std::cmp::Ordering;

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use serde::{Deserialize, Serialize};

/// A candidate's score: smaller `violation` ranks first, and at equal violation, smaller `effort`
/// (§6.2: feasibility first, then effort; no weight between them).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub violation: f64,
    pub effort: f64,
}

impl Score {
    /// Lexicographic, NaN last.
    pub fn cmp(&self, other: &Score) -> Ordering {
        let key = |s: &Score| {
            (
                if s.violation.is_nan() {
                    f64::INFINITY
                } else {
                    s.violation
                },
                if s.effort.is_nan() {
                    f64::INFINITY
                } else {
                    s.effort
                },
            )
        };
        let (a, b) = (key(self), key(other));
        a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
    }

    /// One number for logs (§6.2): 10⁶ + V when infeasible, else J. Never used to rank.
    pub fn logged(&self) -> f64 {
        if self.violation > 0.0 {
            1.0e6 + self.violation
        } else {
            self.effort
        }
    }
}

/// The search state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cma {
    pub generation: usize,
    pub lambda: usize,
    pub mean: Vec<f64>,
    pub sigma: f64,
    /// The covariance, row-major n × n.
    pub c: Vec<f64>,
    pub p_sigma: Vec<f64>,
    pub p_c: Vec<f64>,
    pub rng: SplitMix,
    /// This generation's candidates and their scores so far; empty between generations.
    pub population: Vec<Vec<f64>>,
    pub scores: Vec<Option<Score>>,
    /// The best candidate seen, and its score.
    pub best: Option<(Vec<f64>, Score)>,
}

/// The strategy's constants for `n` dimensions and population `lambda` (Hansen 2016, Table 1).
struct Params {
    weights: Vec<f64>,
    mu_eff: f64,
    c_sigma: f64,
    d_sigma: f64,
    c_c: f64,
    c_1: f64,
    c_mu: f64,
    chi_n: f64,
}

impl Params {
    fn new(n: usize, lambda: usize) -> Params {
        let nf = n as f64;
        let mu = lambda / 2;
        let raw: Vec<f64> = (1..=mu)
            .map(|i| ((lambda as f64 + 1.0) / 2.0).ln() - (i as f64).ln())
            .collect();
        let sum: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|w| w / sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let c_sigma = (mu_eff + 2.0) / (nf + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf);
        let c_1 = 2.0 / ((nf + 1.3).powi(2) + mu_eff);
        let c_mu =
            (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0).powi(2) + mu_eff));
        let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));
        Params {
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
        }
    }
}

impl Cma {
    /// A search from `mean` with step `sigma`, population `lambda`, the RNG seeded with `seed`.
    pub fn new(mean: Vec<f64>, sigma: f64, lambda: usize, seed: u64) -> Cma {
        let n = mean.len();
        assert!(n > 0 && lambda >= 4, "CMA-ES needs n ≥ 1 and λ ≥ 4");
        Cma {
            generation: 0,
            lambda,
            c: DMatrix::<f64>::identity(n, n).as_slice().to_vec(),
            p_sigma: vec![0.0; n],
            p_c: vec![0.0; n],
            rng: SplitMix(seed),
            population: Vec::new(),
            scores: Vec::new(),
            best: None,
            mean,
            sigma,
        }
    }

    fn n(&self) -> usize {
        self.mean.len()
    }

    fn covariance(&self) -> DMatrix<f64> {
        DMatrix::from_row_slice(self.n(), self.n(), &self.c)
    }

    /// C's eigenvectors B and the square roots of its eigenvalues D.
    fn eigen(&self) -> (DMatrix<f64>, DVector<f64>) {
        let e = SymmetricEigen::new(self.covariance());
        let d = e.eigenvalues.map(|v| v.max(0.0).sqrt());
        (e.eigenvectors, d)
    }

    /// This generation's candidates: sampled on the first call, the same ones after.
    pub fn ask(&mut self) -> &[Vec<f64>] {
        if self.population.is_empty() {
            let (b, d) = self.eigen();
            let n = self.n();
            let mean = DVector::from_column_slice(&self.mean);
            for _ in 0..self.lambda {
                let z = DVector::from_fn(n, |_, _| self.rng.normal());
                let x = &mean + self.sigma * (&b * d.component_mul(&z));
                self.population.push(x.as_slice().to_vec());
            }
            self.scores = vec![None; self.lambda];
        }
        &self.population
    }

    /// Scores every candidate of `ask`'s population (in its order) and moves the search.
    pub fn tell(&mut self, scores: &[Score]) {
        assert_eq!(
            scores.len(),
            self.population.len(),
            "one score per candidate"
        );
        let n = self.n();
        let p = Params::new(n, self.lambda);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|a, b| scores[*a].cmp(&scores[*b]));
        let top = order[0];
        if self
            .best
            .as_ref()
            .is_none_or(|(_, s)| scores[top].cmp(s) == Ordering::Less)
        {
            self.best = Some((self.population[top].clone(), scores[top]));
        }

        let mean = DVector::from_column_slice(&self.mean);
        let ys: Vec<DVector<f64>> = order[..p.weights.len()]
            .iter()
            .map(|i| (DVector::from_column_slice(&self.population[*i]) - &mean) / self.sigma)
            .collect();
        let y_w = ys
            .iter()
            .zip(&p.weights)
            .fold(DVector::zeros(n), |acc, (y, w)| acc + y * *w);
        let new_mean = &mean + self.sigma * &y_w;

        // C^(-1/2) y_w = B D⁻¹ Bᵀ y_w.
        let (b, d) = self.eigen();
        let inv_d = d.map(|v| if v > 0.0 { 1.0 / v } else { 0.0 });
        let c_inv_sqrt_y = &b * inv_d.component_mul(&(b.transpose() * &y_w));
        let p_sigma = DVector::from_column_slice(&self.p_sigma) * (1.0 - p.c_sigma)
            + c_inv_sqrt_y * (p.c_sigma * (2.0 - p.c_sigma) * p.mu_eff).sqrt();
        let g = (self.generation + 1) as f64;
        let h_sigma = p_sigma.norm() / (1.0 - (1.0 - p.c_sigma).powf(2.0 * g)).sqrt()
            < (1.4 + 2.0 / (n as f64 + 1.0)) * p.chi_n;
        let h = if h_sigma { 1.0 } else { 0.0 };
        let p_c = DVector::from_column_slice(&self.p_c) * (1.0 - p.c_c)
            + &y_w * (h * (p.c_c * (2.0 - p.c_c) * p.mu_eff).sqrt());

        let old = self.covariance();
        let rank_mu = ys
            .iter()
            .zip(&p.weights)
            .fold(DMatrix::zeros(n, n), |acc, (y, w)| {
                acc + (y * y.transpose()) * *w
            });
        let c = &old * (1.0 - p.c_1 - p.c_mu)
            + (&p_c * p_c.transpose() + &old * ((1.0 - h) * p.c_c * (2.0 - p.c_c))) * p.c_1
            + rank_mu * p.c_mu;
        // Keep C exactly symmetric.
        let c = (&c + c.transpose()) * 0.5;

        self.sigma *= ((p.c_sigma / p.d_sigma) * (p_sigma.norm() / p.chi_n - 1.0)).exp();
        self.mean = new_mean.as_slice().to_vec();
        self.p_sigma = p_sigma.as_slice().to_vec();
        self.p_c = p_c.as_slice().to_vec();
        self.c = c.transpose().as_slice().to_vec();
        self.population.clear();
        self.scores.clear();
        self.generation += 1;
    }
}

/// SplitMix64 (Steele, Lea & Flood 2014): one u64 of state, so the RNG serialises with the search.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1].
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal (Box–Muller, one of the pair).
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rosenbrock(x: &[f64]) -> f64 {
        x.windows(2)
            .map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2))
            .sum()
    }

    fn generation(cma: &mut Cma) {
        let scores: Vec<Score> = cma
            .ask()
            .iter()
            .map(|x| Score {
                violation: 0.0,
                effort: rosenbrock(x),
            })
            .collect();
        cma.tell(&scores);
    }

    /// §6.3: 6 generations on 22-D Rosenbrock equal 3, written to RON and read back, plus 3, bit for bit.
    #[test]
    fn resume_is_exact() {
        let start = || Cma::new(vec![0.0; 22], 0.4, 15, 1);
        let mut straight = start();
        for _ in 0..6 {
            generation(&mut straight);
        }
        let mut first = start();
        for _ in 0..3 {
            generation(&mut first);
        }
        // Mid-generation too: the sampled population is part of the state.
        first.ask();
        let text = ron::to_string(&first).expect("serialise");
        let mut resumed: Cma = ron::from_str(&text).expect("deserialise");
        assert_eq!(resumed, first);
        for _ in 0..3 {
            generation(&mut resumed);
        }
        assert_eq!(resumed, straight);
        assert_eq!(
            ron::to_string(&resumed).unwrap(),
            ron::to_string(&straight).unwrap()
        );
    }

    #[test]
    fn minimises_rosenbrock() {
        let mut cma = Cma::new(vec![0.0; 8], 0.5, 12, 7);
        for _ in 0..2000 {
            generation(&mut cma);
        }
        let (x, s) = cma.best.expect("a best");
        assert!(s.effort < 1e-8, "best {} at {x:?}", s.effort);
    }

    #[test]
    fn feasibility_ranks_first() {
        let feasible = Score {
            violation: 0.0,
            effort: 50.0,
        };
        let slight = Score {
            violation: 0.01,
            effort: 0.0,
        };
        assert_eq!(feasible.cmp(&slight), Ordering::Less);
        assert_eq!(
            Score {
                violation: f64::NAN,
                effort: 0.0
            }
            .cmp(&slight),
            Ordering::Greater
        );
    }
}
