//! The hill model against its sources. Checks marked [E] test the model against its own estimated curves,
//! not against a measurement; their reference checks are NOT_SCORED.

use super::geometry::Joint;
use super::mtu::{A_MIN, FORCE_THETA, MtuState, ROW_LENGTH_TOL_M, ROW_TOL};
use super::params::Muscle;
use super::{MUSCLES, joint_torques, model};
use crate::reference::CatReference;

fn muscle(id: &str) -> (usize, &'static Muscle) {
    model()
        .muscles
        .iter()
        .enumerate()
        .find(|(_, m)| m.id == id)
        .unwrap_or_else(|| panic!("no muscle {id}"))
}

fn band(id: &str) -> (f64, f64) {
    let c = CatReference::get().check(id);
    (c.min, c.max)
}

fn in_band(id: &str, v: f64) {
    let (lo, hi) = band(id);
    assert!((lo..=hi).contains(&v), "{id}: {v:.4} outside {lo}..{hi}");
}

/// Hind limb at Burkholder & Nichols' stance, fore limb mid-walking (Rahmati's convention).
fn stance() -> [f64; 5] {
    [90.0, 100.0, 110.0, 105.0, 96.0].map(f64::to_radians)
}

fn only(i: usize, a: f64) -> [f64; MUSCLES] {
    let mut act = [0.0; MUSCLES];
    act[i] = a;
    act
}

#[test]
fn force_length_and_passive_shape() {
    let m = model();
    for mu in &m.muscles {
        let c = &mu.curves;
        assert!((c.fl(1.0) - 1.0).abs() < 1e-12, "{}", mu.id);
        assert!(c.fl(0.5) < 0.6 && c.fl(1.6) < 0.6, "{}", mu.id);
        assert!(
            mu.lmax > mu.l0,
            "{}: Lmax {:.4} under L0 {:.4}",
            mu.id,
            mu.lmax,
            mu.l0
        );
    }
    let p = &m.passive;
    // Parallel element: nothing at L0, stiffening past 1.17 Lmax; thick filaments only below 0.7 L0.
    assert!(p.fpe1(0.8, 0.0) < 1e-3 && p.fpe1(1.3, 0.0) > 2.0);
    assert!(p.fpe2(0.8) == 0.0 && p.fpe2(0.5) < -0.5);
    assert!((p.fse(1.0) - 1.0).abs() < 0.02, "tendon at L0T carries F0");
    in_band("hill_tendon_strain_at_f0", p.strain_at_f0());
}

#[test]
fn force_velocity_matches_spector_vmax_and_inverts() {
    // Spector 1980's Vmax via Cheng 2000 (Spector not read); Brown 1996's measured curve not read either.
    for (id, check) in [("SOL", "hill_soleus_vmax"), ("MG", "hill_mg_vmax")] {
        let c = &muscle(id).1.curves;
        let vmax = -c.vmax;
        in_band(check, vmax);
        assert!(c.fv(-vmax, 1.0).abs() < 1e-9 && (c.fv(0.0, 1.0) - 1.0).abs() < 1e-12);
        assert!(
            c.fv(-0.3 * vmax, 1.0) < 0.5,
            "{id}: concentric curve too flat"
        );
        let plateau = c.eccentric_plateau(1.0);
        assert!(
            (1.3..2.0).contains(&plateau),
            "{id}: eccentric plateau {plateau}"
        );
        for f in [0.05, 0.3, 0.8, 1.0, 1.2, 1.5] {
            let v = c.fv_inverse(f, 1.0);
            assert!((c.fv(v, 1.0) - f).abs() < 1e-9, "{id}: inverse at {f}");
        }
    }
}

#[test]
fn moment_arm_is_minus_length_slope() {
    let m = model();
    let h = 1e-6;
    for mu in &m.muscles {
        for arm in &mu.arms {
            let j = arm.joint.index();
            let (lo, hi) = m.rom[j];
            for k in 0..=20 {
                let mut q = stance();
                q[j] = lo + (hi - lo) * k as f64 / 20.0;
                let (mut up, mut dn) = (q, q);
                up[j] += h;
                dn[j] -= h;
                let slope = (mu.length(&up) - mu.length(&dn)) / (2.0 * h);
                let r = mu.arm(arm.joint, &q);
                assert!(
                    (r + slope).abs() < 1e-6,
                    "{} {}: arm {r:.5} vs -dl/dq {:.5} at {:.1} deg",
                    mu.id,
                    arm.joint.name(),
                    -slope,
                    q[j].to_degrees()
                );
            }
        }
    }
}

#[test]
fn fore_moment_arms_match_rahmati_walking() {
    // Rahmati 2025 Fig. 5C over the walking cycle (figure-read), mm, + extension (protraction at the shoulder).
    let rows = [
        ("SHP", Joint::Shoulder, 7.0, 9.0),
        ("SHR", Joint::Shoulder, -14.0, -5.0),
        ("ELE", Joint::Elbow, 4.0, 6.5),
        ("ELF", Joint::Elbow, -5.5, -2.8),
        ("BB", Joint::Shoulder, 9.0, 11.0),
        ("BB", Joint::Elbow, -11.5, -5.0),
        ("TLONG", Joint::Shoulder, -10.0, -8.0),
        ("TLONG", Joint::Elbow, 11.0, 13.0),
    ];
    let walk = [(86.8, 124.3), (78.5, 113.5)];
    for (id, joint, lo, hi) in rows {
        let mu = muscle(id).1;
        let (a, b) = walk[joint.index() - 3];
        for k in 0..=10 {
            let mut q = stance();
            q[joint.index()] = (a + (b - a) * k as f64 / 10.0).to_radians();
            let r = mu.arm(joint, &q) * 1000.0;
            assert!((lo..=hi).contains(&r), "{id} {}: {r:.2} mm", joint.name());
        }
    }
}

#[test]
fn biarticular_torque_signs() {
    let q = stance();
    let rows = [
        ("RF", [(Joint::Hip, -1.0), (Joint::Knee, 1.0)]),
        ("HAM", [(Joint::Hip, 1.0), (Joint::Knee, -1.0)]),
        ("MG", [(Joint::Knee, -1.0), (Joint::Ankle, 1.0)]),
        ("PLA", [(Joint::Knee, -1.0), (Joint::Ankle, 1.0)]),
        ("BB", [(Joint::Shoulder, 1.0), (Joint::Elbow, -1.0)]),
        ("TLONG", [(Joint::Shoulder, -1.0), (Joint::Elbow, 1.0)]),
    ];
    for (id, signs) in rows {
        let tau = joint_torques(&q, &[0.0; 5], &only(muscle(id).0, 1.0));
        for (j, s) in signs {
            assert!(
                tau[j.index()] * s > 0.0,
                "{id} {}: {:.3} N m",
                j.name(),
                tau[j.index()]
            );
        }
    }
}

/// Ankle torque of the named muscles at full activation, knee 100°, over ankle angles 40–170°.
fn ankle_sweep(ids: &[&str]) -> Vec<(f64, f64)> {
    let mut act = [0.0; MUSCLES];
    for id in ids {
        act[muscle(id).0] = 1.0;
    }
    (40..=170)
        .map(|d| {
            let mut q = stance();
            q[Joint::Ankle.index()] = f64::from(d).to_radians();
            let passive = joint_torques(&q, &[0.0; 5], &[0.0; MUSCLES])[Joint::Ankle.index()];
            (
                f64::from(d),
                joint_torques(&q, &[0.0; 5], &act)[Joint::Ankle.index()] - passive,
            )
        })
        .collect()
}

#[test]
fn ankle_extensor_torque_angle() {
    // [E] check: Σ Po · stance moment arm (Cui 2008, Burkholder & Nichols 2004) against the model's own curves.
    let sweep = ankle_sweep(&["SOL", "MG", "PLA"]);
    let (peak_at, peak) = sweep
        .iter()
        .copied()
        .fold((0.0, f64::MIN), |b, p| if p.1 > b.1 { p } else { b });
    in_band("hill_ankle_extensor_peak_nm", peak);
    let at_110 = sweep.iter().find(|p| p.0 == 110.0).unwrap().1;
    assert!(
        at_110 >= 0.8 * peak,
        "110 deg: {at_110:.2} of peak {peak:.2} at {peak_at}"
    );
    // Unimodal: rises to the peak, falls after (allowing 1% wiggle).
    for w in sweep.windows(2) {
        let rising = w[1].0 <= peak_at;
        assert!(
            if rising {
                w[1].1 >= w[0].1 - 0.01 * peak
            } else {
                w[1].1 <= w[0].1 + 0.01 * peak
            },
            "not unimodal at {} deg",
            w[1].0
        );
    }
    let sol = ankle_sweep(&["SOL"]);
    let best = sol
        .iter()
        .copied()
        .fold((0.0, f64::MIN), |b, p| if p.1 > b.1 { p } else { b })
        .0;
    in_band("hill_soleus_best_ankle_deg", best);
}

#[test]
fn equilibrium_matches_integrated_steady_state() {
    let m = model();
    for id in ["SOL", "MG", "VL", "SHP", "ELF"] {
        let mu = muscle(id).1;
        let l = mu.length(&stance());
        for a in [0.2, 1.0] {
            let eq = mu.equilibrium(&m.passive, l, 0.0, a);
            let mut s = MtuState::settled(m, mu, l - 0.002, a);
            for _ in 0..200 {
                s.step(m, mu, l, l, a, 0.01);
            }
            let f = s.force(m, mu, l);
            assert!(
                (f - eq.force).abs() < 1e-3 * mu.f0,
                "{id} a={a}: held {f:.3} vs {:.3} N",
                eq.force
            );
        }
        // Steady shortening at 0.5 L0/s and lengthening at 0.2 L0/s: the integrated force tracks the
        // stiffness-split quasi-static one within 3% of F0.
        for v in [-0.5 * mu.l0, 0.2 * mu.l0] {
            let l0 = l - 0.15 * v;
            let mut s = MtuState::settled(m, mu, l0, 1.0);
            let dt = 0.001;
            for k in 0..300 {
                let t = k as f64 * dt;
                s.step(m, mu, l0 + v * t, l0 + v * (t + dt), 1.0, dt);
            }
            let l_end = l0 + v * 0.3;
            let eq = mu.equilibrium(&m.passive, l_end, v, 1.0);
            let f = s.force(m, mu, l_end);
            assert!(
                (f - eq.force).abs() < 0.03 * mu.f0,
                "{id} v={v:.4}: {f:.2} vs {:.2} N",
                eq.force
            );
        }
    }
}

/// One hop-like stretch–shorten cycle of MG at the ankle (knee 100°): the ankle flexes 20° and extends back
/// over `period` with excitation on through the cycle; returns tendon (stored, returned) work over the
/// last of three cycles, J.
pub(super) fn ssc_cycle(period: f64) -> (f64, f64, Vec<(f64, f64, f64)>) {
    let m = model();
    let mu = muscle("MG").1;
    let len = |t: f64| {
        let mut q = stance();
        q[Joint::Ankle.index()] =
            (110.0 - 10.0 * (1.0 - (std::f64::consts::TAU * t / period).cos())).to_radians();
        mu.length(&q)
    };
    let u = 0.6;
    let mut s = MtuState::settled(m, mu, len(0.0), u);
    let dt = 1e-4;
    let n = (period / dt).round() as usize;
    let (mut stored, mut returned) = (0.0, 0.0);
    let mut trace = Vec::new();
    let mut lt_prev = len(0.0) - s.x;
    let mut f_prev = s.force(m, mu, len(0.0));
    for k in 0..3 * n {
        let t = k as f64 * dt;
        s.step(m, mu, len(t), len(t + dt), u, dt);
        let lt = len(t + dt) - s.x;
        let f = s.force(m, mu, len(t + dt));
        if k >= 2 * n {
            let w = 0.5 * (f + f_prev) * (lt - lt_prev);
            if w > 0.0 {
                stored += w
            } else {
                returned -= w
            }
            trace.push((t + dt - 2.0 * period, f, lt));
        }
        lt_prev = lt;
        f_prev = f;
    }
    (stored, returned, trace)
}

#[test]
fn stretch_shorten_tendon_returns_its_energy() {
    // [E] check: the model tendon is purely elastic (Cheng 2000's FSE); real hysteresis was not read.
    let (stored, returned, _) = ssc_cycle(0.3);
    assert!(stored > 1e-3, "tendon stored only {stored:.5} J");
    in_band("hill_ssc_tendon_return", returned / stored);
}

#[test]
fn summary() {
    let m = model();
    for mu in &m.muscles {
        let q = stance();
        let eq = mu.equilibrium(&m.passive, mu.length(&q), 0.0, 1.0);
        eprintln!(
            "{:5} {} F0 {:6.1} N  L0 {:5.1} mm  pennation {:4.1}  Lmax/L0 {:4.2}  fibre at stance {:4.2} L0  F {:6.1} N",
            mu.id,
            if mu.hind { "hind" } else { "fore" },
            mu.f0,
            mu.l0 * 1e3,
            mu.pennation_at_l0.to_degrees(),
            mu.lmax / mu.l0,
            eq.fibre / mu.l0,
            eq.force
        );
    }
}

/// The quasi-static force is continuous in MTU speed, through each unit's shortening limit: over a sweep from
/// three times its unloaded shortening speed (along the tendon) to lengthening at it, at stance and full
/// activation, no step of 1/4000 of the sweep changes the force by more than 1% of F0.
#[test]
fn equilibrium_is_continuous_in_speed() {
    let m = model();
    let q = stance();
    let n = 4000;
    for mu in &m.muscles {
        let l = mu.length(&q);
        let top = mu.vmax * mu.l0;
        let at = |k: usize| {
            let v = -3.0 * top + 4.0 * top * k as f64 / n as f64;
            (v, mu.equilibrium(&m.passive, l, v, 1.0).force)
        };
        let mut last = at(0);
        for k in 1..=n {
            let now = at(k);
            assert!(
                (now.1 - last.1).abs() <= 0.01 * mu.f0,
                "{}: {:.2} N at {:.4} m/s to {:.2} N at {:.4} m/s",
                mu.id,
                last.1,
                last.0,
                now.1,
                now.0
            );
            last = now;
        }
    }
}

/// The solver's substep, s (240 Hz × 2).
const SUBSTEP: f64 = 1.0 / 480.0;

/// A Josephson (1985) work loop: MTU length l_mid + amp·sin(2πft), full excitation from
/// just before shortening (phase 0.1) to its middle (0.5), as Josephson stimulates, and `A_MIN` otherwise; the net work the unit does on its ends over the
/// third cycle, J (> 0 when it does work). `step` advances one state over one `dt` to the next length.
fn work_loop(
    mu: &Muscle,
    freq: f64,
    dt: f64,
    step: &mut dyn FnMut(&mut MtuState, f64, f64, f64, f64),
) -> f64 {
    let m = model();
    let l_mid = mu.length(&stance());
    let amp = 0.05 * mu.l0;
    let len = |t: f64| l_mid + amp * (std::f64::consts::TAU * freq * t).sin();
    let mut s = MtuState::settled(m, mu, len(0.0), super::mtu::A_MIN);
    let n = (1.0 / freq / dt).round() as usize;
    let mut work = 0.0;
    let mut f_prev = s.force(m, mu, len(0.0));
    for k in 0..3 * n {
        let t = k as f64 * dt;
        let phase = (freq * t).fract();
        let u = if (0.1..0.5).contains(&phase) {
            1.0
        } else {
            super::mtu::A_MIN
        };
        step(&mut s, len(t), len(t + dt), u, dt);
        let f = s.force(m, mu, len(t + dt));
        if k >= 2 * n {
            work -= 0.5 * (f + f_prev) * (len(t + dt) - len(t));
        }
        f_prev = f;
    }
    work
}

/// M6.0's work-loop gate (design §9, verification): a unit's net work per cycle by the backward-Euler step
/// at the solver's substep is within 1% of the RK4 integrator's at 0.1 ms at 1 Hz, and 5% at 3 Hz (a trot;
/// the step's error is first order in h) [E: coordinator, M6.0].
#[test]
fn implicit_step_does_the_integrators_work_loop() {
    let m = model();
    for id in ["SOL", "MG", "VL", "BFA", "SHP", "ELE"] {
        let mu = muscle(id).1;
        for (freq, tol) in [(1.0, 0.01), (3.0, 0.05)] {
            let fine = work_loop(mu, freq, 1e-4, &mut |s, a, b, u, dt| {
                s.step(m, mu, a, b, u, dt)
            });
            let coarse = work_loop(mu, freq, SUBSTEP, &mut |s, _, b, u, dt| {
                let st = s.implicit(m, mu, b, u, dt);
                s.commit(m, mu, &st, b, dt);
            });
            assert!(
                fine > 0.0,
                "{id} {freq} Hz: the loop does no work ({fine:.2e} J)"
            );
            assert!(
                (coarse - fine).abs() <= tol * fine,
                "{id} {freq} Hz: {coarse:.4e} J against the integrator's {fine:.4e} J"
            );
        }
    }
}

/// A mass hung on one unit under a constant pull (gravity), stepped as the solver steps a muscle row: the
/// unit's fibre by `MtuState::implicit` at the trial length, the row's force law (`Implicit::row_law`,
/// weighted `theta` on the step's end) implicit in the end speed, pulling only, then the state committed
/// at the reached length.
#[derive(Clone)]
struct Rig<'a> {
    mu: &'a Muscle,
    s: MtuState,
    u: f64,
    mass: f64,
    g: f64,
    h: f64,
    theta: f64,
    /// MTU length, m, and its lengthening speed, m/s.
    l: f64,
    v: f64,
    /// The worst row–state force mismatch after re-linearising, N, and the most re-linearisations a step
    /// took.
    worst: f64,
    passes: usize,
}

impl<'a> Rig<'a> {
    /// Hung at balance at excitation `u`: the length where the settled unit holds `mass` under `g`.
    fn hung(mu: &'a Muscle, u: f64, mass: f64, g: f64, h: f64, theta: f64) -> Self {
        let m = model();
        let mut l = mu.length(&stance());
        let mut s = MtuState::settled(m, mu, l, u);
        for _ in 0..80 {
            let e = 1e-6 * mu.l0;
            let k = (MtuState::settled(m, mu, l + e, u).force(m, mu, l + e)
                - MtuState::settled(m, mu, l - e, u).force(m, mu, l - e))
                / (2.0 * e);
            l += (mass * g - s.force(m, mu, l)) / k.max(1e-3 * mu.f0 / mu.l0);
            s = MtuState::settled(m, mu, l, u);
        }
        let off = s.force(m, mu, l) - mass * g;
        assert!(
            off.abs() < 1e-6 * mu.f0,
            "{}: no balance for the hung mass ({off:.3e} N)",
            mu.id
        );
        Rig {
            mu,
            s,
            u,
            mass,
            g,
            h,
            theta,
            l,
            v: 0.0,
            worst: 0.0,
            passes: 0,
        }
    }

    /// Settled at length `l` and excitation `u`, with the pull `g` set to balance its force there.
    fn held(mu: &'a Muscle, u: f64, l: f64, mass: f64, h: f64, theta: f64) -> Self {
        let m = model();
        let s = MtuState::settled(m, mu, l, u);
        let g = s.force(m, mu, l) / mass;
        Rig {
            mu,
            s,
            u,
            mass,
            g,
            h,
            theta,
            l,
            v: 0.0,
            worst: 0.0,
            passes: 0,
        }
    }

    fn step(&mut self) {
        let (m, mu, h) = (model(), self.mu, self.h);
        let f_start = self.s.force(m, mu, self.l);
        let trial = self.l + h * (self.v + h * self.g);
        let mut st = self.s.implicit(m, mu, trial, self.u, h);
        let mut passes = 0;
        let v = loop {
            let (f, slope) = st.row_law(f_start, self.theta);
            // m·(v⁺ − v) = h·(m·g − f − slope·(l + h·v⁺ − l̂⁺)), the force ≥ 0.
            let mut v = (self.mass * self.v
                + h * (self.mass * self.g - f + slope * (st.l - self.l)))
                / (self.mass + h * h * slope);
            if f + slope * (self.l + h * v - st.l) <= 0.0 {
                v = self.v + h * self.g;
            }
            // Re-linearise at the reached length, as the solver does (at most `RELINEARISE` times).
            let reached = self.l + h * v;
            if passes == RELINEARISE
                || ((reached - st.l).abs() <= ROW_LENGTH_TOL_M
                    && self.s.row_mismatch(m, mu, &st, reached, h) <= ROW_TOL * mu.f0)
            {
                break v;
            }
            st = self.s.implicit(m, mu, reached, self.u, h);
            passes += 1;
        };
        self.passes = self.passes.max(passes);
        self.worst = self
            .worst
            .max(self.s.row_mismatch(m, mu, &st, self.l + h * v, h));
        self.l += h * v;
        self.v = v;
        self.s.commit(m, mu, &st, self.l, h);
    }
}

/// The length's peak-to-peak swing over each of `cycles` windows of `period`, from `rig`.
fn swings(mut rig: Rig, period: f64, cycles: usize) -> Vec<f64> {
    let n = (period / rig.h).round() as usize;
    let mut out = Vec::new();
    for _ in 0..cycles {
        let (mut lo, mut hi) = (rig.l, rig.l);
        for _ in 0..n {
            rig.step();
            lo = lo.min(rig.l);
            hi = hi.max(rig.l);
        }
        out.push(hi - lo);
    }
    out
}

/// The same scheme on a lossless linear spring of stiffness `k`, N/m, carrying `mass`: the swing it keeps
/// after `cycles` windows of `period`, as a fraction of its first. All of the loss is the scheme's.
fn spring_keeps(k: f64, mass: f64, h: f64, theta: f64, period: f64, cycles: usize) -> f64 {
    let (mut x, mut v) = (2e-3, 0.0);
    let n = (period / h).round() as usize;
    let mut first = 0.0;
    let mut last = 0.0;
    for c in 0..cycles {
        let (mut lo, mut hi) = (x, x);
        for _ in 0..n {
            // m·(v⁺ − v) = −h·k·(θ·x⁺ + (1 − θ)·x), x⁺ = x + h·v⁺.
            v = (mass * v - h * k * x) / (mass + theta * h * h * k);
            x += h * v;
            lo = lo.min(x);
            hi = hi.max(x);
        }
        if c == 0 {
            first = hi - lo;
        }
        last = hi - lo;
    }
    last / first
}

/// The re-linearisations the solver allows a muscle row per substep.
const RELINEARISE: usize = 3;

/// M6.0's row-consistency gate (design §3.2; coordinator, M6.0): with the solver's re-linearisation at the
/// reached length, the row's end force is within 1% F0 [E] of the force the fibre state commits there,
/// through hard impacts (a held mass struck at 1.5 m/s lengthening, at rest and fully active).
#[test]
fn the_row_force_matches_the_committed_state() {
    let (_, h, theta) = SCHEMES[CHOSEN];
    for mu in &model().muscles {
        for u in [0.05, 1.0] {
            let mut rig = Rig::held(mu, u, mu.length(&stance()), 0.3 * mu.f0 / 9.81, h, theta);
            rig.v = 1.5;
            for _ in 0..(0.2 / h) as usize {
                rig.step();
            }
            assert!(
                rig.worst <= 0.01 * mu.f0,
                "{} u={u}: row and state differ by {:.4} F0 ({} passes)",
                mu.id,
                rig.worst / mu.f0,
                rig.passes
            );
        }
    }
}

/// The two schemes measured for M6.0's muscle rows: the half-weighted row at the solver's substep, and
/// backward Euler (θ = 1) at twice the rate.
const SCHEMES: [(&str, f64, f64); 2] = [
    ("θ½ 480 Hz", SUBSTEP, FORCE_THETA),
    ("BE 960 Hz", SUBSTEP / 2.0, 1.0),
];

/// A hung mass's bounce at low activation: the swing kept after four 0.1 s windows by the scheme at `h`,
/// relative to the same at h/16 (the scheme's own loss), and the equal linear spring's under the scheme.
fn bounce_keeps(id: &str, u: f64, h: f64, theta: f64) -> (f64, f64) {
    let mu = muscle(id).1;
    let mass = 0.2 * mu.f0 / 9.81;
    let start = |h: f64| {
        let mut r = Rig::hung(mu, u, mass, 9.81, h, theta);
        r.l += 2e-3;
        r
    };
    let coarse = swings(start(h), 0.1, 4);
    let fine = swings(start(h / 16.0), 0.1, 4);
    let keeps = (coarse[3] / coarse[0]) / (fine[3] / fine[0]);
    let rig = Rig::hung(mu, u, mass, 9.81, h, theta);
    let m = model();
    let k = rig.s.implicit(m, mu, rig.l, u, h).df_dl;
    (keeps, spring_keeps(k, mass, h, theta, 0.1, 4))
}

/// M6.0's numerical-dissipation gate (coordinator, M6.0): a mass bouncing on a unit at low activation keeps
/// its swing, against the same at a sixteenth of the step, no worse than the scheme keeps an equal lossless
/// linear spring's, less 5%: the muscle row damps no more than the solver damps any spring.
#[test]
fn the_muscle_row_damps_no_more_than_a_spring() {
    let (_, h, theta) = SCHEMES[CHOSEN];
    for (id, u) in [("SOL", 0.05), ("MG", 0.05), ("VL", 0.2)] {
        let (muscle, spring) = bounce_keeps(id, u, h, theta);
        assert!(
            muscle >= spring - 0.05,
            "{id}: keeps {muscle:.3} of its swing against the spring's {spring:.3}"
        );
    }
}

/// A squat-jump catapult at the jump's timescale: the unit, held isometric at stance length, is excited
/// fully over `SSC_LOAD_S` (its fibre shortens and stretches the tendon), then the mass is let go under a
/// load of a quarter of the force it was held at. Returns (the mass's peak kinetic energy, J, the tendon's
/// elastic energy at release, J, the time from release to the peak speed, s).
fn catapult(mu: &Muscle, mass: f64, h: f64, theta: f64) -> (f64, f64, f64) {
    let m = model();
    let l0 = mu.length(&stance());
    let mut rig = Rig::held(mu, super::mtu::A_MIN, l0, mass, h, theta);
    for _ in 0..(SSC_LOAD_S / h).round() as usize {
        let st = rig.s.implicit(m, mu, l0, 1.0, h);
        rig.s.commit(m, mu, &st, l0, h);
    }
    rig.u = 1.0;
    let f = rig.s.force(m, mu, l0);
    let stored = tendon_energy(mu, l0 - rig.s.x);
    rig.g = 0.25 * f / mass;
    let (mut peak, mut t, mut t_peak) = (0.0f64, 0.0, 0.0);
    while t < 0.5 {
        rig.step();
        t += h;
        let ke = 0.5 * mass * rig.v * rig.v;
        if rig.v < 0.0 && ke > peak {
            (peak, t_peak) = (ke, t);
        }
        if rig.v >= 0.0 && t_peak > 0.0 {
            break;
        }
    }
    (peak, stored, t_peak)
}

/// The tendon's elastic energy at length `lt`, J: ∫ F_T over its stretch from slack.
fn tendon_energy(mu: &Muscle, lt: f64) -> f64 {
    let p = &model().passive;
    let lo = (p.ltr - 20.0 * p.kt) * mu.tendon_at_f0;
    let n = 400;
    let d = (lt - lo).max(0.0) / n as f64;
    (0..n)
        .map(|i| mu.tendon_force(p, lo + (i as f64 + 0.5) * d) * d)
        .sum()
}

/// How long the unit is excited before the release, s [E: the coordinator's 0.15 s stretch].
const SSC_LOAD_S: f64 = 0.15;
/// The push-off's time to peak speed, s [E: a cat's jump push-off, about 0.1 s; the mass is chosen so].
const SSC_PUSH_S: f64 = 0.1;

/// The mass whose catapult on `mu` reaches its peak speed at `SSC_PUSH_S`, at step `h` (heavier is slower).
fn catapult_mass(mu: &Muscle, h: f64) -> f64 {
    let (mut lo, mut hi) = (1e-3_f64, 1e3_f64);
    for _ in 0..30 {
        let mid = (lo * hi).sqrt();
        if catapult(mu, mid, h, 1.0).2 < SSC_PUSH_S {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo * hi).sqrt()
}

/// The catapult's peak kinetic energy by the scheme at `h`, `theta`, over the same at h/16.
fn ssc_returns(id: &str, h: f64, theta: f64) -> f64 {
    let mu = muscle(id).1;
    let mass = catapult_mass(mu, SUBSTEP / 16.0);
    catapult(mu, mass, h, theta).0 / catapult(mu, mass, h / 16.0, theta).0
}

/// M6.0's elastic-return gate (coordinator, M6.0): the tendon's stored energy is the jump's catapult, so a
/// catapult at the jump's timescale (`catapult`: 0.15 s loading the tendon, then a 0.1 s push-off) throws
/// its mass, by the solver's scheme, with its kinetic energy within 5% of the same at a sixteenth of the
/// step.
#[test]
fn the_muscle_row_returns_the_tendons_energy() {
    let (_, h, theta) = SCHEMES[CHOSEN];
    for id in ["MG", "SOL", "VL"] {
        let r = ssc_returns(id, h, theta);
        assert!(
            (r - 1.0).abs() <= 0.05,
            "{id}: returns {r:.3} of the fine step's energy"
        );
    }
}

/// Which of `SCHEMES` the solver uses.
const CHOSEN: usize = 0;

#[test]
#[ignore = "measurement: cargo test --release measure_m6_schemes -- --ignored --nocapture"]
fn measure_m6_schemes() {
    let m = model();
    for (name, h, theta) in SCHEMES {
        for (id, u) in [("SOL", 0.05), ("MG", 0.05), ("VL", 0.2)] {
            let (mk, sk) = bounce_keeps(id, u, h, theta);
            eprintln!("{name} bounce {id}: muscle keeps {mk:.3}, spring {sk:.3}");
        }
        for id in ["MG", "SOL", "VL"] {
            let mu = muscle(id).1;
            let mass = catapult_mass(mu, SUBSTEP / 16.0);
            let (ke, stored, t) = catapult(mu, mass, SUBSTEP / 16.0, theta);
            let r = ssc_returns(id, h, theta);
            eprintln!(
                "{name} catapult {id}: mass {mass:.3} kg, fine KE {ke:.2e} J, tendon at release {stored:.2e} J, push {t:.3} s; coarse/fine {r:.3}"
            );
        }
    }
    // Fibre cost: implicit + commit per unit-step, all units.
    let t0 = std::time::Instant::now();
    let mut n = 0;
    for _ in 0..200 {
        for mu in &m.muscles {
            let l = mu.length(&stance());
            let mut s = MtuState::settled(m, mu, l, 0.5);
            let st = s.implicit(m, mu, l + 1e-4, 1.0, SUBSTEP);
            s.commit(m, mu, &st, l + 1.5e-4, SUBSTEP);
            n += 1;
        }
    }
    eprintln!(
        "fibre {:.2} us per unit-step",
        t0.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let states: Vec<_> = m
        .muscles
        .iter()
        .map(|mu| {
            let l = mu.length(&stance());
            (mu, l, MtuState::settled(m, mu, l, 0.5))
        })
        .collect();
    let reps = 2000;
    let t0 = std::time::Instant::now();
    let mut acc = 0.0;
    for k in 0..reps {
        for (mu, l, s) in &states {
            acc += s
                .implicit(m, mu, l + 1e-4 * (k % 3) as f64, 1.0, SUBSTEP)
                .force;
        }
    }
    let ti = t0.elapsed().as_secs_f64() * 1e6 / (reps * states.len()) as f64;
    let sts: Vec<_> = states
        .iter()
        .map(|(mu, l, s)| s.implicit(m, mu, l + 1e-4, 1.0, SUBSTEP))
        .collect();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        for ((mu, l, s), st) in states.iter().zip(&sts) {
            let mut c = *s;
            acc += c.commit(m, mu, st, l + 1.5e-4, SUBSTEP);
        }
    }
    let tc = t0.elapsed().as_secs_f64() * 1e6 / (reps * states.len()) as f64;
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        for (mu, l, s) in &states {
            acc += mu.fibre_force(&m.passive, s.x, 0.5, 0.1) + mu.tendon_force(&m.passive, l - s.x);
        }
    }
    let te = t0.elapsed().as_secs_f64() * 1e6 / (reps * states.len()) as f64;
    eprintln!("implicit {ti:.2} us, commit {tc:.2} us, one residual {te:.3} us ({acc:.1})");
}

/// Where the equilibrium's fixed point sits on a jump of its balance, the most the two sides' forces may
/// differ by, in F0 [E: the largest such jump in the sampled tables, 1.7e-3 F0, with margin].
pub(crate) const TAIL_JUMP: f64 = 5e-3;

/// The equilibrium's false-position solve lands where the bisection it replaced did, for every unit, over
/// its joints' range, shortening to lengthening at up to 1.5 Vmax, at low to full activation: within 1e-9
/// relative, except where the fibre shortens too fast to keep the tendon taut. There the balance has two
/// fibre lengths, the fixed point sits on the jump between them, and bisection lands on either side by
/// round-off (inputs 1e-9 apart flip it), so the two need only agree to within the jump: one side's force
/// under 1e-3 F0, the other within `TAIL_JUMP` F0 of it.
#[test]
fn equilibrium_matches_the_bisected_reference() {
    let m = model();
    let p = &m.passive;
    let (mut worst, mut tail, mut cases) = ((0.0_f64, String::new()), 0, 0);
    for mu in &m.muscles {
        let (lo, hi) = (0..=36)
            .map(|k| {
                let mut q = mu.q_ref;
                for (j, qj) in q.iter_mut().enumerate() {
                    if mu.arm(Joint::ALL[j], &mu.q_ref) != 0.0 {
                        *qj = (10.0 + 160.0 * k as f64 / 36.0).to_radians();
                    }
                }
                mu.length(&q)
            })
            .fold((f64::INFINITY, 0.0_f64), |(a, b), l| (a.min(l), b.max(l)));
        for i in 0..=12 {
            let l = lo + (hi - lo) * i as f64 / 12.0;
            for s in -8..=8 {
                // Up to 1.5 Vmax either way, denser near still.
                let v = mu.vmax * mu.l0 * (s as f64 / 8.0).powi(3) * 1.5;
                for a in [A_MIN, 0.05, 0.3, 1.0] {
                    cases += 1;
                    let new = mu.equilibrium(p, l, v, a).force;
                    let old = mu.equilibrium_bisected(p, l, v, a).force;
                    let err = (new - old).abs() / old.abs().max(1e-6 * mu.f0);
                    if err <= 1e-9 {
                        continue;
                    }
                    let at = format!("{} l {l:.5} v {v:.4} a {a}: {new} vs {old}", mu.id);
                    assert!(
                        v < 0.0
                            && new.min(old) < 1e-3 * mu.f0
                            && (new - old).abs() < TAIL_JUMP * mu.f0,
                        "off by {err:.2e} outside the slack tail at {at}"
                    );
                    tail += 1;
                    if err > worst.0 {
                        worst = (err, at);
                    }
                }
            }
        }
    }
    println!(
        "{tail} of {cases} on a balance jump, worst {:.2e} at {}",
        worst.0, worst.1
    );
    assert!(tail * 100 < cases, "{tail} of {cases} on a balance jump");
}
