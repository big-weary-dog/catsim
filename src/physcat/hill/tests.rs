//! The hill model against its sources. Checks marked [E] test the model against its own estimated curves,
//! not against a measurement; their reference checks are NOT_SCORED.

use super::geometry::Joint;
use super::mtu::MtuState;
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
