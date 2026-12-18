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

/// The equilibrium's roots are found to this share of their bracket's scale, or of the residual's (F0 for
/// the balance, Vmax for the fibre speed) [E: 1e-13, four orders inside the equivalence test's 1e-9 so it holds for forces down to 1e-3 F0].
const ROOT_REL: f64 = 1e-13;

/// Halvings of the fibre-speed bracket before false position takes over [E: enough to separate the
/// crossing bisection chose from the spurious pair at the shortening limit, held by the equivalence test].
const SPEED_HALVINGS: usize = 8;

/// The root of `f` between `a` (where `f` is `fa` > 0) and `b` (`fb` ≤ 0), to within `tol`, or where |f| ≤ `ftol`: false position
/// with the Illinois weighting, and a bisection step whenever two steps in a row leave the bracket more than
/// half as wide, so it is never slower than bisection by more than a factor of three. Returns the end of
/// the last bracket that holds the root's side the way bisection's midpoint would (`(a + b) / 2`).
fn bracketed_root(
    f: impl Fn(f64) -> f64,
    a: f64,
    fa: f64,
    b: f64,
    fb: f64,
    tol: f64,
    ftol: f64,
) -> f64 {
    let (mut a, mut fa, mut b, mut fb) = (a, fa, b, fb);
    let (mut side, mut slow) = (0, 0);
    for _ in 0..200 {
        let width = (b - a).abs();
        if width <= tol {
            break;
        }
        let c = if slow >= 2 {
            slow = 0;
            0.5 * (a + b)
        } else {
            let c = (a * fb - b * fa) / (fb - fa);
            if c.is_finite() && (c - a) * (c - b) < 0.0 {
                c
            } else {
                0.5 * (a + b)
            }
        };
        let fc = f(c);
        if fc.abs() <= ftol {
            return c;
        }
        if fc > 0.0 {
            (a, fa) = (c, fc);
            if side == 1 {
                fb *= 0.5;
            }
            side = 1;
        } else {
            (b, fb) = (c, fc);
            if side == -1 {
                fa *= 0.5;
            }
            side = -1;
        }
        if (b - a).abs() > 0.5 * width {
            slow += 1;
        } else {
            slow = 0;
        }
    }
    0.5 * (a + b)
}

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
    /// there pulls back. It is found on a grid, then by false position (`bracketed_root`). Past the slack end
    /// there is none: the tendon is slack.
    fn balance(&self, p: &Passive, l_mtu: f64, a: f64, v: f64) -> f64 {
        self.balance_near(p, l_mtu, a, v, None).0
    }

    /// `balance`, and the grid cell its crossing lies in. Given `near`, a cell a nearby balance (the same
    /// unit at a close speed) crossed in, that cell is tried first: if the crossing is still there and the
    /// grid point before it still out-pulls, the scan from the short end is skipped [E: the fibre speed
    /// moves the curve smoothly, so a new first crossing below the old one would need a new fold within one
    /// equilibrium's bracket; the equivalence test against the full scan holds it to 1e-9].
    fn balance_near(
        &self,
        p: &Passive,
        l_mtu: f64,
        a: f64,
        v: f64,
        near: Option<usize>,
    ) -> (f64, Option<usize>) {
        const GRID: usize = 64;
        let lo0 = 1e-4 * self.l0;
        let slack = (p.ltr - 20.0 * p.kt) * self.tendon_at_f0;
        let top = (l_mtu - slack).max(2.0 * lo0);
        let g = |x: f64| self.tendon_force(p, l_mtu - x) - self.fibre_force(p, x, a, v);
        let at = |k: usize| lo0 + (top - lo0) * k as f64 / GRID as f64;
        let seeded = near.and_then(|k| {
            let (ga, gb) = (g(at(k - 1)), g(at(k)));
            (ga > 0.0 && gb <= 0.0).then_some((k, ga, gb))
        });
        let found = seeded.or_else(|| {
            let mut before = g(at(0));
            (1..=GRID).find_map(|k| {
                let now = g(at(k));
                let hit = (now <= 0.0).then_some((k, before, now));
                before = now;
                hit
            })
        });
        let Some((k, ga, gb)) = found else {
            return (top, None);
        };
        // The grid's first point may itself not out-pull (a fibre that is already longer than the balance):
        // the root is then at that point's end of the cell, as bisection would reach.
        if ga <= 0.0 {
            return (at(k - 1), Some(k));
        }
        let x = bracketed_root(
            g,
            at(k - 1),
            ga,
            at(k),
            gb,
            ROOT_REL * top,
            ROOT_REL * self.f0,
        );
        (x, Some(k))
    }

    /// The quasi-static state at MTU length `l_mtu`, lengthening speed `v_mtu` (m/s) and activation `a`. The
    /// fibre speed is the unknown of a consistent fixed point, as in Millard et al. 2013's equilibrium model
    /// (J Biomech Eng 135:021005), where the fibre speed is solved from the force balance at the state it
    /// produces. Here: at fibre speed v the fibre length balances the tendon (`balance`), and v must be the share
    /// of `v_mtu` the fibre takes there, by fibre and tendon stiffness in series, along the fibre. Solved by
    /// false position (`bracketed_root`) between 0 and the MTU's own speed (the fibre can take no more),
    /// bounded by −Vmax when shortening. If the fibre cannot shorten fast enough even with all of it, it
    /// shortens at Vmax and carries only its passive force. So the force falls continuously to that at the
    /// shortening limit.
    pub fn equilibrium(&self, p: &Passive, l_mtu: f64, v_mtu: f64, a: f64) -> Eval {
        let a = a.clamp(A_MIN, 1.0);
        // The last balance's grid cell, which the next (at a nearby speed) tries first.
        let cell = std::cell::Cell::new(None);
        // The fibre speed (L0/s) this one implies, and the fibre length it balances at.
        let implied = |v: f64| {
            let (x, k) = self.balance_near(p, l_mtu, a, v, cell.get());
            cell.set(k);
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
        let (lo, hi) = if all < 0.0 {
            (all.max(-self.vmax), 0.0)
        } else {
            (0.0, all)
        };
        // r(v) = v − implied(v): ≤ 0 at the shortening end unless the fibre cannot keep up, ≥ 0 at the other.
        let r = |v: f64| v - implied(v).0;
        let v = if all == 0.0 {
            0.0
        } else {
            let r_lo = r(lo);
            if all < 0.0 && r_lo > 0.0 {
                lo
            } else {
                let r_hi = r(hi);
                if r_lo <= 0.0 && r_hi > 0.0 {
                    // r can cross more than once near the shortening limit, where the tendon goes slack:
                    // halve first, as bisection did, to close on the crossing it chose, then false position.
                    let (mut lo, mut r_lo, mut hi, mut r_hi) = (lo, r_lo, hi, r_hi);
                    for _ in 0..SPEED_HALVINGS {
                        let mid = 0.5 * (lo + hi);
                        let r_mid = r(mid);
                        if r_mid > 0.0 {
                            (hi, r_hi) = (mid, r_mid);
                        } else {
                            (lo, r_lo) = (mid, r_mid);
                        }
                    }
                    bracketed_root(
                        r,
                        hi,
                        r_hi,
                        lo,
                        r_lo,
                        ROOT_REL * (hi - lo),
                        ROOT_REL * self.vmax,
                    )
                } else {
                    // No sign change across the bracket: bisection's limit, as before.
                    let (mut lo, mut hi) = (lo, hi);
                    for _ in 0..40 {
                        let mid = 0.5 * (lo + hi);
                        if r(mid) > 0.0 {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    0.5 * (lo + hi)
                }
            }
        };
        let (x, _) = self.balance_near(p, l_mtu, a, v, cell.get());
        Eval {
            force: self.tendon_force(p, l_mtu - x),
            fibre: x.hypot(self.height),
            fibre_speed: v * self.l0,
            tendon: l_mtu - x,
        }
    }

    /// `equilibrium` as it was solved before false position: bisection on fibre speed (40 halvings) over
    /// a balance found by a full grid scan and 50 halvings. The reference the equivalence tests hold the
    /// faster solve to.
    #[cfg(test)]
    pub(crate) fn equilibrium_bisected(&self, p: &Passive, l_mtu: f64, v_mtu: f64, a: f64) -> Eval {
        let balance = |a: f64, v: f64| {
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
        };
        let a = a.clamp(A_MIN, 1.0);
        let implied = |v: f64| {
            let x = balance(a, v);
            let h = STIFFNESS_SPAN * self.l0;
            let k_m =
                (self.fibre_force(p, x + h, a, v) - self.fibre_force(p, x - h, a, v)) / (2.0 * h);
            let k_t = self.tendon_stiffness(p, l_mtu - x);
            let v_x = if k_t + k_m.max(0.0) > 0.0 {
                v_mtu * k_t / (k_t + k_m.max(0.0))
            } else {
                v_mtu
            };
            v_x * x / x.hypot(self.height) / self.l0
        };
        let all = v_mtu / self.l0;
        let (mut lo, mut hi) = if all < 0.0 {
            (all.max(-self.vmax), 0.0)
        } else {
            (0.0, all)
        };
        let r = |v: f64| v - implied(v);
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
        let x = balance(a, v);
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

/// One backward-Euler step of a unit's fibre over a physics substep, solved at a trial MTU length: the
/// state it reaches and the force law the solver's muscle row applies, linearised from the same step
/// (design `docs/design/physcat-muscle-actuation.md` §2, §3.2; van den Bogert et al. 2011, De Groote et
/// al. 2016). With x⁺ the end fibre length, R(x⁺) = F_T(l⁺ − x⁺) − F_fibre(x⁺, a⁺, (x⁺ − x)/h) = 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Implicit {
    /// The trial MTU length l̂⁺ the step was solved at, m.
    pub l: f64,
    /// The end fibre length x̂⁺ there, m.
    pub x: f64,
    /// The end activation.
    pub a: f64,
    /// The tendon force at (l̂⁺, x̂⁺), N.
    pub force: f64,
    /// dx⁺/dl⁺ of the step: the fibre's share of a length change, by tendon and fibre stiffness in series.
    pub dx_dl: f64,
    /// dF/dl⁺ of the step, N/m (≥ 0): tendon stiffness in series with the fibre's, the fibre's including
    /// its force–velocity slope over h. The row's force at end length l⁺ is
    /// `force + df_dl · (l⁺ − l)`, floored at 0.
    pub df_dl: f64,
}

/// The row's weight on the step's end force: the impulse is h·(θ·F⁺ + (1 − θ)·F), F the force at the step's
/// start [E: ½, the trapezoidal rule, keeps more of a tendon's bounce than backward Euler (θ = 1) at the
/// solver's substep; measured in the hill tests' damping gate]. The fibre itself stays backward Euler: the
/// trapezoidal rule there rings and gains energy on the stiff tendon.
pub const FORCE_THETA: f64 = 0.5;
/// The row's force may differ from the state's at the reached length by this, in F0, before the solver
/// re-linearises it there [E: half the 1% gate, so one pass lands within it].
pub const ROW_TOL: f64 = 0.005;
/// Nor may the length reached stray from the trial length the step was solved at by more than this, m [E:
/// the coordinator's M6.0 gate, 0.2 mm].
pub const ROW_LENGTH_TOL_M: f64 = 2e-4;
/// Residual evaluations the backward-Euler root may take [E: false position reaches 1e-6 F0 in about 14].
const IMPLICIT_EVALS: usize = 60;
/// The root's force tolerance, in F0.
const IMPLICIT_TOL: f64 = 1e-7;

impl Muscle {
    /// The backward-Euler residual R(x⁺) of a step from fibre length `x0` over `h` to MTU length `l` at
    /// activation `a`, at end fibre length `xp`.
    fn implicit_residual(&self, p: &Passive, x0: f64, h: f64, l: f64, a: f64, xp: f64) -> f64 {
        let lf = xp.hypot(self.height);
        let v = (xp - x0) / h * xp / lf / self.l0;
        self.tendon_force(p, l - xp) - self.fibre_force(p, xp, a, v)
    }

    /// The end fibre lengths a step from `x0` over `h` to MTU length `l` may reach: from the fibre
    /// shortening at Vmax to a slack tendon.
    fn implicit_bracket(&self, p: &Passive, x0: f64, h: f64, l: f64) -> (f64, f64) {
        let slack = (p.ltr - 20.0 * p.kt) * self.tendon_at_f0;
        let floor = 1e-4 * self.l0;
        let lo = (x0 - h * self.vmax * self.l0).max(floor);
        (lo, (l - slack).max(lo + floor))
    }

    /// The end fibre length of a backward-Euler step from `x0` over `h` to MTU length `l` at activation
    /// `a`: the root of `implicit_residual`, bracketed between the fibre shortening at Vmax (its limit) and
    /// a slack tendon, by false position (Illinois). Below the bracket (the fibre cannot shorten fast enough
    /// to keep the tendon taut at Vmax) the fibre ends at Vmax.
    fn implicit_root(&self, p: &Passive, x0: f64, h: f64, l: f64, a: f64) -> f64 {
        let r = |xp: f64| self.implicit_residual(p, x0, h, l, a, xp);
        let (lo, hi) = self.implicit_bracket(p, x0, h, l);
        let (mut a_, mut b) = (lo, hi);
        let (mut fa, mut fb) = (r(a_), r(b));
        if fa <= 0.0 {
            return a_;
        }
        if fb >= 0.0 {
            return b;
        }
        let tol = IMPLICIT_TOL * self.f0;
        let mut side = 0;
        let mut c = a_;
        for _ in 0..IMPLICIT_EVALS {
            c = (a_ * fb - b * fa) / (fb - fa);
            let fc = r(c);
            if fc.abs() < tol {
                break;
            }
            if fc * fb > 0.0 {
                (b, fb) = (c, fc);
                if side == -1 {
                    fa *= 0.5;
                }
                side = -1;
            } else {
                (a_, fa) = (c, fc);
                if side == 1 {
                    fb *= 0.5;
                }
                side = 1;
            }
        }
        c
    }
}

impl MtuState {
    /// The end activation after `h` with excitation `u` held: first-order, exact over the step.
    fn activation_after(&self, model: &Model, u: f64, h: f64) -> f64 {
        let u = u.clamp(A_MIN, 1.0);
        let tau = if u > self.a {
            model.tau_act
        } else {
            model.tau_deact
        };
        u + (self.a - u) * (-h / tau).exp()
    }

    /// The backward-Euler step over `h` to trial MTU length `l` with excitation `u`, and its linearisation
    /// in l⁺. Does not change the state: `commit` does, at the length the solver reached.
    pub fn implicit(&self, model: &Model, m: &Muscle, l: f64, u: f64, h: f64) -> Implicit {
        let p = &model.passive;
        let a = self.activation_after(model, u, h);
        let x = m.implicit_root(p, self.x, h, l, a);
        let force = m.tendon_force(p, l - x);
        // dx⁺/dl⁺ = −(∂R/∂l⁺)/(∂R/∂x⁺), by central differences of the residual; dF/dl⁺ = k_T·(1 − dx⁺/dl⁺).
        let e = 1e-7 * m.l0;
        let r = |xp: f64, lp: f64| m.implicit_residual(p, self.x, h, lp, a, xp);
        let r_x = (r(x + e, l) - r(x - e, l)) / (2.0 * e);
        let r_l = (r(x, l + e) - r(x, l - e)) / (2.0 * e);
        let dx_dl = if r_x < 0.0 {
            (-r_l / r_x).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let df_dl = m.tendon_stiffness(p, l - x) * (1.0 - dx_dl);
        Implicit {
            l,
            x,
            a,
            force,
            dx_dl,
            df_dl,
        }
    }

    /// Take the step `step` was solved for, at the MTU length `l` the solver reached: the fibre from the
    /// linearised x̂⁺ + dx/dl · (l − l̂⁺), corrected by one Newton step of the residual there, within the
    /// step's bracket (`Muscle::implicit_bracket`: at Vmax the fibre goes no faster). Returns the
    /// state's force at `l`, N, to compare with the row's (`Implicit::row_force`).
    pub fn commit(&mut self, model: &Model, m: &Muscle, step: &Implicit, l: f64, h: f64) -> f64 {
        let p = &model.passive;
        let x_lin = step.x + step.dx_dl * (l - step.l);
        let r = |xp: f64| m.implicit_residual(p, self.x, h, l, step.a, xp);
        let e = 1e-7 * m.l0;
        let slope = (r(x_lin + e) - r(x_lin - e)) / (2.0 * e);
        let x = if slope < 0.0 {
            x_lin - r(x_lin) / slope
        } else {
            x_lin
        };
        let (lo, hi) = m.implicit_bracket(p, self.x, h, l);
        self.x = x.clamp(lo, hi);
        self.a = step.a;
        m.tendon_force(p, l - self.x)
    }

    /// How far the row's end force at the reached length `l` is from the force the state would commit
    /// there, N. Past `ROW_TOL`·F0, or with `l` past `ROW_LENGTH_TOL_M` from the step's trial length, the solver
    /// re-linearises: `implicit` at `l`.
    pub fn row_mismatch(&self, model: &Model, m: &Muscle, step: &Implicit, l: f64, h: f64) -> f64 {
        let mut after = *self;
        (step.row_force(l) - after.commit(model, m, step, l, h)).abs()
    }
}

impl Implicit {
    /// The row's force law in the end MTU length, with the step's start force `f_start` (N), weighted
    /// `theta` on the step's end (`FORCE_THETA` in the solver): (force at the trial length, dF/dl⁺). Its
    /// force at l⁺ is `force + slope·(l⁺ − l)`, floored at 0.
    pub fn row_law(&self, f_start: f64, theta: f64) -> (f64, f64) {
        (
            theta * self.force + (1.0 - theta) * f_start,
            theta * self.df_dl,
        )
    }

    /// The row's force at end MTU length `l`, N: the step's linearisation, floored at 0 (a muscle only pulls).
    pub fn row_force(&self, l: f64) -> f64 {
        (self.force + self.df_dl * (l - self.l)).max(0.0)
    }
}
