//! One muscle–tendon unit's force: the pure quasi-static equilibrium (`Muscle::equilibrium`) and a stateful
//! fibre-length integrator (`MtuState`). The fibre has constant thickness `height` across the tendon line,
//! so its length along the tendon is x and its own length √(x² + height²).

use super::curves::Passive;
use super::params::{Model, Muscle};

/// Activation floor [E], shared by both forms: keeps the integrator's force–velocity inversion defined.
pub const A_MIN: f64 = 0.01;
/// The integrator's largest step, s.
pub const DT_MAX: f64 = 1e-4;
/// Lowest `a · FL` the integrator divides by [E].
const DRIVE_MIN: f64 = 1e-4;
/// Lowest cos(pennation) the integrator divides by.
const COS_MIN: f64 = 0.1;

/// A unit's state at an instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eval {
    /// Tendon force, N.
    pub force: f64,
    /// Fibre length, m.
    pub fibre: f64,
    /// Fibre lengthening speed, m/s.
    pub fibre_speed: f64,
    /// Tendon length, m.
    pub tendon: f64,
}

impl Muscle {
    /// Tendon force (N) at tendon length `lt`.
    pub fn tendon_force(&self, p: &Passive, lt: f64) -> f64 {
        self.f0 * p.fse(lt / self.tendon_at_f0)
    }

    /// Tendon stiffness (N/m) at tendon length `lt`.
    pub fn tendon_stiffness(&self, p: &Passive, lt: f64) -> f64 {
        self.f0 * p.fse_slope(lt / self.tendon_at_f0) / self.tendon_at_f0
    }

    /// The fibre's force along the tendon (N, ≥ 0) at along-tendon length `x`, activation `a` and fibre
    /// speed `v` (L0/s).
    pub fn fibre_force(&self, p: &Passive, x: f64, a: f64, v: f64) -> f64 {
        let lf = x.hypot(self.height);
        let l = lf / self.l0;
        let c = &self.curves;
        let f = a * (c.fl(l) * c.fv(v, l) + p.fpe2(l)) + p.fpe1(lf / self.lmax, v);
        self.f0 * f.max(0.0) * x / lf
    }

    /// The along-tendon fibre length where tendon and fibre forces balance, by bisection.
    fn balance(&self, p: &Passive, l_mtu: f64, a: f64, v: f64) -> f64 {
        let lo0 = 1e-4 * self.l0;
        let slack = (p.ltr - 20.0 * p.kt) * self.tendon_at_f0;
        let (mut lo, mut hi) = (lo0, (l_mtu - slack).max(2.0 * lo0));
        let g = |x: f64| self.tendon_force(p, l_mtu - x) - self.fibre_force(p, x, a, v);
        if g(hi) > 0.0 {
            return hi;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if g(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// The quasi-static state at MTU length `l_mtu`, lengthening speed `v_mtu` (m/s) and activation `a`:
    /// balance isometric, split `v_mtu` between fibre and tendon by their stiffnesses in series, then balance
    /// again at that fibre speed.
    pub fn equilibrium(&self, p: &Passive, l_mtu: f64, v_mtu: f64, a: f64) -> Eval {
        let a = a.clamp(A_MIN, 1.0);
        let x0 = self.balance(p, l_mtu, a, 0.0);
        let h = 1e-6 * self.l0;
        let k_m =
            (self.fibre_force(p, x0 + h, a, 0.0) - self.fibre_force(p, x0 - h, a, 0.0)) / (2.0 * h);
        let k_t = self.tendon_stiffness(p, l_mtu - x0);
        let v_x = v_mtu * k_t / (k_t + k_m.max(0.0));
        let lf0 = x0.hypot(self.height);
        let v = v_x * x0 / lf0 / self.l0;
        let x = self.balance(p, l_mtu, a, v);
        Eval {
            force: self.tendon_force(p, l_mtu - x),
            fibre: x.hypot(self.height),
            fibre_speed: v * self.l0,
            tendon: l_mtu - x,
        }
    }

    /// d x / d t for the integrator: the fibre speed whose force–velocity factor balances the tendon.
    fn x_rate(&self, p: &Passive, x: f64, a: f64, l_mtu: f64) -> f64 {
        let lf = x.hypot(self.height);
        let l = lf / self.l0;
        let cos = (x / lf).max(COS_MIN);
        let c = &self.curves;
        let target = self.tendon_force(p, l_mtu - x) / (self.f0 * cos);
        let drive = (a * c.fl(l)).max(DRIVE_MIN);
        let solve = |v_damp: f64| {
            let fv = (target - p.fpe1(lf / self.lmax, v_damp) - a * p.fpe2(l)) / drive;
            c.fv_inverse(fv, l).clamp(-self.vmax, 2.0 * self.vmax)
        };
        // FPE1's damping term depends on the speed being solved for: one fixed-point pass.
        let v = solve(solve(0.0));
        v * self.l0 * lf / x
    }
}

/// A unit's integrated state: along-tendon fibre length and activation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtuState {
    pub x: f64,
    pub a: f64,
}

impl MtuState {
    /// At rest: the isometric balance at `l_mtu` and activation `a`.
    pub fn settled(model: &Model, m: &Muscle, l_mtu: f64, a: f64) -> Self {
        let a = a.clamp(A_MIN, 1.0);
        Self {
            x: m.balance(&model.passive, l_mtu, a, 0.0),
            a,
        }
    }

    /// Tendon force (N) with the MTU at length `l_mtu`.
    pub fn force(&self, model: &Model, m: &Muscle, l_mtu: f64) -> f64 {
        m.tendon_force(&model.passive, l_mtu - self.x)
    }

    /// Advance `dt` with the MTU moving linearly from `l_from` to `l_to` and excitation `u` held: first-order
    /// activation (exact over each substep), RK4 on the fibre length, substeps of at most `DT_MAX`.
    pub fn step(&mut self, model: &Model, m: &Muscle, l_from: f64, l_to: f64, u: f64, dt: f64) {
        let p = &model.passive;
        let n = (dt / DT_MAX).ceil().max(1.0) as usize;
        let h = dt / n as f64;
        let u = u.clamp(A_MIN, 1.0);
        for i in 0..n {
            let tau = if u > self.a {
                model.tau_act
            } else {
                model.tau_deact
            };
            let a_end = u + (self.a - u) * (-h / tau).exp();
            let a_mid = u + (self.a - u) * (-0.5 * h / tau).exp();
            let l = |s: f64| l_from + (l_to - l_from) * (i as f64 + s) / n as f64;
            let x = self.x;
            let k1 = m.x_rate(p, x, self.a, l(0.0));
            let k2 = m.x_rate(p, x + 0.5 * h * k1, a_mid, l(0.5));
            let k3 = m.x_rate(p, x + 0.5 * h * k2, a_mid, l(0.5));
            let k4 = m.x_rate(p, x + h * k3, a_end, l(1.0));
            self.x = (x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).max(1e-4 * m.l0);
            self.a = a_end;
        }
    }
}
