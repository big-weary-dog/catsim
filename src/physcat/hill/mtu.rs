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
/// Half the fibre span the equilibrium's fibre stiffness is a secant over, in L0 [E].
const STIFFNESS_SPAN: f64 = 5e-3;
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

    /// The along-tendon fibre length where tendon and fibre forces balance: the first crossing from the short
    /// end, where the tendon stops out-pulling the fibre. That is the stable balance, since a longer fibre
    /// there pulls back. It is found on a grid, then by bisection. Past the slack end there is none: the tendon
    /// is slack.
    fn balance(&self, p: &Passive, l_mtu: f64, a: f64, v: f64) -> f64 {
        const GRID: usize = 64;
        let lo0 = 1e-4 * self.l0;
        let slack = (p.ltr - 20.0 * p.kt) * self.tendon_at_f0;
        let top = (l_mtu - slack).max(2.0 * lo0);
        let g = |x: f64| self.tendon_force(p, l_mtu - x) - self.fibre_force(p, x, a, v);
        let at = |k: usize| lo0 + (top - lo0) * k as f64 / GRID as f64;
        let Some(k) = (1..=GRID).find(|&k| g(at(k)) <= 0.0) else {
            return top;
        };
        let (mut lo, mut hi) = (at(k - 1), at(k));
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if g(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// The quasi-static state at MTU length `l_mtu`, lengthening speed `v_mtu` (m/s) and activation `a`. The
    /// fibre speed is the unknown of a consistent fixed point, as in Millard et al. 2013's equilibrium model
    /// (J Biomech Eng 135:021005), where the fibre speed is solved from the force balance at the state it
    /// produces. Here: at fibre speed v the fibre length balances the tendon (`balance`), and v must be the share
    /// of `v_mtu` the fibre takes there, by fibre and tendon stiffness in series, along the fibre. Solved by
    /// bisection between 0 and the MTU's own speed (the fibre can take no more), bounded by −Vmax when
    /// shortening. If the fibre cannot shorten fast enough even with all of it, it shortens at Vmax and carries
    /// only its passive force. So the force falls continuously to that at the shortening limit.
    pub fn equilibrium(&self, p: &Passive, l_mtu: f64, v_mtu: f64, a: f64) -> Eval {
        let a = a.clamp(A_MIN, 1.0);
        // The fibre speed (L0/s) this one implies, and the fibre length it balances at.
        let implied = |v: f64| {
            let x = self.balance(p, l_mtu, a, v);
            // A secant, not a tangent: the passive thick-filament curve (FPE2) has a kink at its threshold
            // length, and a tangent stiffness that jumps there would make the fixed point jump between roots.
            let h = STIFFNESS_SPAN * self.l0;
            let k_m =
                (self.fibre_force(p, x + h, a, v) - self.fibre_force(p, x - h, a, v)) / (2.0 * h);
            let k_t = self.tendon_stiffness(p, l_mtu - x);
            let v_x = if k_t + k_m.max(0.0) > 0.0 {
                v_mtu * k_t / (k_t + k_m.max(0.0))
            } else {
                v_mtu
            };
            (v_x * x / x.hypot(self.height) / self.l0, x)
        };
        let all = v_mtu / self.l0;
        let (mut lo, mut hi) = if all < 0.0 {
            (all.max(-self.vmax), 0.0)
        } else {
            (0.0, all)
        };
        // r(v) = v − implied(v): ≤ 0 at the shortening end unless the fibre cannot keep up, ≥ 0 at the other.
        let r = |v: f64| v - implied(v).0;
        let v = if all == 0.0 {
            0.0
        } else if all < 0.0 && r(lo) > 0.0 {
            lo
        } else {
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if r(mid) > 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            0.5 * (lo + hi)
        };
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
