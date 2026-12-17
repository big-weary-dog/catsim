//! The Brown–Cheng–Loeb curves (Cheng, Brown & Loeb 2000, Table 1), dimensionless: lengths in optimal
//! fibre lengths L0 (Lmax for the parallel element, L0T for the tendon), velocities in L0/s with + =
//! lengthening, forces in F0. Constants come from `hill.curves` in the reference.

use serde::Deserialize;

/// One fibre type's force–length and force–velocity constants.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct FibreCurves {
    pub omega: f64,
    pub beta: f64,
    pub rho: f64,
    /// Unloaded shortening speed, L0/s, negative (shortening).
    pub vmax: f64,
    pub cv0: f64,
    pub cv1: f64,
    pub av0: f64,
    pub av1: f64,
    pub av2: f64,
    pub bv: f64,
}

/// Lowest `cv0 + cv1·L` the concentric branch uses: below −1 its denominator can cross zero inside
/// [0, 1] (fast fibres shorter than 0.62 L0), where the fit was never meant to reach.
const CV_FLOOR: f64 = -0.99;

impl FibreCurves {
    /// This set's force–velocity rescaled to an unloaded shortening speed of `vmax` L0/s (positive):
    /// Cheng App. A scales `vmax` and `bv` together; the force–length is unchanged.
    pub fn at_speed(&self, vmax: f64) -> Self {
        let s = vmax / -self.vmax;
        Self {
            vmax: -vmax,
            bv: self.bv * s,
            ..*self
        }
    }

    /// Active force–length, FL(L) = exp(−|(L^β − 1)/ω|^ρ).
    pub fn fl(&self, l: f64) -> f64 {
        if l <= 0.0 {
            return 0.0;
        }
        (-((l.powf(self.beta) - 1.0) / self.omega)
            .abs()
            .powf(self.rho))
        .exp()
    }

    fn cv(&self, l: f64) -> f64 {
        (self.cv0 + self.cv1 * l).max(CV_FLOOR)
    }

    fn av(&self, l: f64) -> f64 {
        self.av0 + self.av1 * l + self.av2 * l * l
    }

    /// Force–velocity at fibre speed `v` (L0/s, + lengthening) and length `l`: 0 at and past `vmax`, 1
    /// isometric, rising to the plateau `eccentric_plateau(l)` when lengthening fast.
    pub fn fv(&self, v: f64, l: f64) -> f64 {
        if v <= 0.0 {
            let den = self.vmax + self.cv(l) * v;
            if den >= 0.0 {
                return 0.0;
            }
            ((self.vmax - v) / den).max(0.0)
        } else {
            (self.bv - self.av(l) * v) / (self.bv + v)
        }
    }

    /// The force–velocity factor's limit when lengthening fast, −(av0 + av1·L + av2·L²).
    pub fn eccentric_plateau(&self, l: f64) -> f64 {
        -self.av(l)
    }

    /// The fibre speed (L0/s) at which `fv(v, l) = f`; `f` is clamped into [0, plateau).
    pub fn fv_inverse(&self, f: f64, l: f64) -> f64 {
        let plateau = self.eccentric_plateau(l);
        if f <= 1.0 {
            let f = f.max(0.0);
            self.vmax * (1.0 - f) / (1.0 + self.cv(l) * f)
        } else {
            let f = f.min(plateau - 1e-6);
            self.bv * (1.0 - f) / (f - plateau)
        }
    }
}

/// The curves every fibre type shares: parallel elastic FPE1, thick-filament compression FPE2, tendon FSE.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Passive {
    pub c1: f64,
    pub k1: f64,
    pub lr1: f64,
    pub eta: f64,
    pub c2: f64,
    pub k2: f64,
    pub lr2: f64,
    pub ct: f64,
    pub kt: f64,
    pub ltr: f64,
}

/// ln(eˣ + 1) without overflow.
fn softplus(x: f64) -> f64 {
    if x > 30.0 { x } else { x.exp().ln_1p() }
}

/// The logistic function, softplus's derivative.
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Passive {
    /// FPE1 at fibre length `l_over_lmax` (in Lmax) and speed `v` (L0/s).
    pub fn fpe1(&self, l_over_lmax: f64, v: f64) -> f64 {
        self.c1 * self.k1 * softplus((l_over_lmax - self.lr1) / self.k1) + self.eta * v
    }

    /// FPE2 at fibre length `l` (L0): the thick filaments resisting compression, ≤ 0.
    pub fn fpe2(&self, l: f64) -> f64 {
        (self.c2 * ((self.k2 * (l - self.lr2)).exp() - 1.0)).min(0.0)
    }

    /// Tendon force at tendon length `lt` (in L0T, its length at F0).
    pub fn fse(&self, lt: f64) -> f64 {
        self.ct * self.kt * softplus((lt - self.ltr) / self.kt)
    }

    /// d FSE / d lt.
    pub fn fse_slope(&self, lt: f64) -> f64 {
        self.ct * logistic((lt - self.ltr) / self.kt)
    }

    /// Tendon strain from slack (taken as `ltr`·L0T) at F0.
    pub fn strain_at_f0(&self) -> f64 {
        1.0 / self.ltr - 1.0
    }
}
