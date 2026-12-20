//! Muscle-like hinge actuation (design §5): each hinge's avian `RevoluteJoint` motor is set every step so
//! that it acts as a physical spring-damper, τ = k·(θ_eq − θ) − c·θ̇, capped by what its muscle group can
//! pull at this angle and speed.
//!
//! **Compensation.** avian's `SpringDamper` motor is mass-normalised: it is set by a frequency and a
//! damping ratio over the hinge's `w_sum = n·(I₁⁻¹ + I₂⁻¹)·n`, and solved implicitly per substep (length h).
//! Measured on a free hinge pair (`motor_stiffness_is_physical`), it holds a static load at stiffness ω²/w
//! exactly, and damps at 2ζω/w plus the solver's own k·h. So `motor_setting` sets ω = √(k·w) and the
//! damping ratio of c − k·h: the design's ζ − ωh/2. The design's frequency term ω/√(1 − ω²h²) would make
//! the hinge statically stiff by 1/(1 − ω²h²), so it is left out. A hinge needs c ≥ k·h: the solver cannot
//! damp less than that (`motor_setting` asserts it).
//!
//! **Strength.** `cap` is physcat's one source of what a hinge's muscles can pull, used by the controller,
//! the effort QP and both plants. The shoulder, elbow, hip, knee and ankle hinges take it from the Hill
//! muscle–tendon units (`physcat::hill`, through `aba::caps::hill_cap`), whose force–length and moment
//! arms follow the joint's angle (the elbow extensors are strongest flexed, as landing needs). The scapula,
//! ab/adduction and lumbar hinges, which have no Hill units, take `lumped_cap`: τmax per group and
//! direction, Σ σ·PCSA·r over its muscles (`STRENGTH`), times Hill's force–velocity f_V(θ̇), with no
//! force–length term (the rest-peaked Gaussian it had was an estimate with no source, and made the elbow
//! extensors 10× too weak flexed). avian clamps the motor torque symmetrically, so `max_torque` is set each
//! step from the direction the command pulls.

/// What one hinge drives (design §2), named by its anatomical motion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Group {
    /// Lumbar pitch, + = dorsiflexion (extension).
    Lumbar,
    /// Bilateral spine, neck and head roll and yaw (obliques, multifidus/rotatores, splenius): symmetric ±.
    AxialRollYaw,
    /// Thorax–scapula pitch, + = protraction.
    Scapula,
    /// Scapula–carrier and pelvis–carrier ab/adduction, + = abduction.
    ForeAbduction,
    HindAbduction,
    /// Carrier–humerus, + = protraction (humerus forward; the shoulder's included angle opens).
    Shoulder,
    /// + = flexion (forearm forward; the elbow closes).
    Elbow,
    /// + = flexion (femur forward).
    Hip,
    /// + = extension (tibia forward; the stifle opens).
    Knee,
    /// + = dorsiflexion (tarsus forward; the hock closes).
    Ankle,
}

/// One direction's muscles: peak isometric torque, the group's representative moment arm and optimal
/// fibre length.
#[derive(Debug, Clone, Copy)]
pub struct Muscles {
    /// σ·Σ PCSA·r, N·m.
    pub tau_max: f32,
    pub moment_arm_m: f32,
    pub fibre_m: f32,
}

const fn muscles(tau_max: f32, moment_arm_m: f32, fibre_m: f32) -> Muscles {
    Muscles {
        tau_max,
        moment_arm_m,
        fibre_m,
    }
}

/// A group's strength, by the sign of the torque: `plus` drives the hinge angle up, `minus` down.
#[derive(Debug, Clone, Copy)]
pub struct Strength {
    pub group: Group,
    pub plus: Muscles,
    pub minus: Muscles,
}

/// Strength for a 4.0 kg cat at σ = 22.5 N/cm². Fore limb from Rahmati et al. 2025 (J Physiol 603:447,
/// Tables 5 and 7: per-muscle PCSA and wrapping radius, 5.0 kg cats, scaled to 4.0 kg by mass^(2/3) for
/// PCSA and mass^(1/3) for lengths) [D]: shoulder protractors and biceps against retractors and triceps
/// longus; elbow extensors with triceps longus against flexors, biceps and the elbow-flexing wrist
/// flexors. The ab/adduction rows use the same muscles' sagittal radii as frontal moment arms [E]. Hind
/// limb, scapular rotators and the lumbar spine: [E] estimates of the order of Sacks & Roy 1982's PCSA and
/// Burkholder & Nichols 2004's moment arms, whose tables were not to hand; replace them when they are.
pub const STRENGTH: &[Strength] = &[
    Strength {
        group: Group::Lumbar,
        plus: muscles(2.4, 0.015, 0.03),
        minus: muscles(2.2, 0.025, 0.03),
    },
    // Bilateral axial roll/yaw (obliques, multifidus/rotatores, splenius): Cuff et al. 2016 II S1 lists
    // domestic-cat multifidus PCSA 0.273 cm² (deep rotators only, without obliques/splenius), so the
    // whole-segment cap takes the symmetric mean of Lumbar's sagittal ext/flex pair [E].
    Strength {
        group: Group::AxialRollYaw,
        plus: muscles(2.3, 0.020, 0.03),
        minus: muscles(2.3, 0.020, 0.03),
    },
    Strength {
        group: Group::Scapula,
        plus: muscles(1.3, 0.018, 0.03),
        minus: muscles(1.3, 0.018, 0.03),
    },
    Strength {
        group: Group::ForeAbduction,
        plus: muscles(0.4, 0.0025, 0.015),
        minus: muscles(1.2, 0.005, 0.012),
    },
    Strength {
        group: Group::Shoulder,
        plus: muscles(4.1, 0.0074, 0.015),
        minus: muscles(0.8, 0.003, 0.03),
    },
    Strength {
        group: Group::Elbow,
        plus: muscles(0.8, 0.0045, 0.041),
        minus: muscles(2.2, 0.011, 0.022),
    },
    Strength {
        group: Group::HindAbduction,
        plus: muscles(1.1, 0.010, 0.03),
        minus: muscles(1.9, 0.012, 0.03),
    },
    Strength {
        group: Group::Hip,
        plus: muscles(1.2, 0.012, 0.03),
        minus: muscles(4.4, 0.015, 0.04),
    },
    Strength {
        group: Group::Knee,
        plus: muscles(3.2, 0.012, 0.03),
        minus: muscles(2.6, 0.013, 0.04),
    },
    Strength {
        group: Group::Ankle,
        plus: muscles(0.6, 0.010, 0.025),
        minus: muscles(3.2, 0.018, 0.03),
    },
];

/// Hill's G (Hill 1938).
const HILL_G: f32 = 4.0;
/// Maximum shortening speed, fibre lengths per second: Rahmati et al. 2025 Table 5 measure 10–11.6.
const V_MAX_FIBRES_PER_S: f32 = 10.0;
/// Force while lengthening fast, × isometric (Katz 1939).
const LENGTHENING_PLATEAU: f32 = 1.5;
/// How much steeper the force rises lengthening than it falls shortening, at zero speed (Katz 1939) [E].
const LENGTHENING_SLOPE: f32 = 6.0;

pub fn strength(group: Group) -> &'static Strength {
    STRENGTH
        .iter()
        .find(|s| s.group == group)
        .unwrap_or_else(|| panic!("no strength for {group:?}"))
}

impl Muscles {
    /// Joint angular speed at which these muscles stop pulling, rad/s.
    pub fn omega_max(&self) -> f32 {
        V_MAX_FIBRES_PER_S * self.fibre_m / self.moment_arm_m
    }

    /// Force–velocity factor at `shortening` rad/s (negative when the muscle lengthens), in f64: the
    /// solver's caps are read as a function of the rate, and an f32 cap is a staircase with no root for
    /// its root search to find [E: f32 caps left 1159 of 4306 fall-drop solves at the sweep limit].
    pub fn f_v(&self, shortening: f64) -> f64 {
        let w_max =
            f64::from(V_MAX_FIBRES_PER_S) * f64::from(self.fibre_m) / f64::from(self.moment_arm_m);
        let g = f64::from(HILL_G);
        if shortening >= 0.0 {
            ((w_max - shortening) / (w_max + g * shortening)).max(0.0)
        } else {
            // Initial slope LENGTHENING_SLOPE × Hill's (1 + G)/ω_max, saturating at the plateau.
            let plateau = f64::from(LENGTHENING_PLATEAU);
            let rate = f64::from(LENGTHENING_SLOPE) * (1.0 + g) / w_max / (plateau - 1.0);
            plateau - (plateau - 1.0) * (rate * shortening).exp()
        }
    }
}

/// What the controller asks of one hinge this step.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Command {
    /// Stiffness, N·m/rad.
    pub k: f32,
    /// Damping, N·m·s/rad.
    pub c: f32,
    /// Equilibrium angle from rest, rad.
    pub theta_eq: f32,
    /// The rate the damper works against, rad/s (design §6.3's θ̇_ref; 0 outside stance).
    pub theta_dot_ref: f32,
}

/// avian `SpringDamper` frequency (Hz) and damping ratio that make the motor stiffness `k` and damping
/// `c` on a hinge of inverse inertia `w_sum`, with substep `h`.
#[cfg(test)]
pub fn motor_setting(k: f32, c: f32, w_sum: f32, h: f32) -> (f32, f32) {
    let extra = c - k * h;
    assert!(
        extra >= 0.0,
        "hinge damping {c} under the solver's own k·h = {} (k {k}); raise SubstepCount or the damping",
        k * h
    );
    let omega = (k * w_sum).sqrt();
    (
        omega / std::f32::consts::TAU,
        extra * (w_sum / k).sqrt() / 2.0,
    )
}

/// The torque `cmd` pulls with at `theta`, `theta_dot`, before the cap: the damper resists only the rate
/// away from `theta_dot_ref`.
#[cfg(test)]
pub fn torque(cmd: Command, theta: f32, theta_dot: f32) -> f32 {
    cmd.k * (cmd.theta_eq - theta) - cmd.c * (theta_dot - cmd.theta_dot_ref)
}

/// The most `group`'s muscles can pull the way `tau` points (+ up, − down) at `theta` from rest and rate
/// `theta_dot`, N·m (≥ 0): the Hill units' net torque where the group has them, `lumped_cap` elsewhere.
#[cfg(test)]
pub fn cap(group: Group, tau: f32, theta: f32, theta_dot: f32) -> f32 {
    let up = tau >= 0.0;
    match super::aba::caps::hill_cap(group, f64::from(theta), f64::from(theta_dot)) {
        Some([down, plus]) => (if up { plus } else { down }) as f32,
        None => lumped_cap(group, f64::from(tau), f64::from(theta_dot)) as f32,
    }
}

/// `group`'s lumped strength the way `tau` points, τmax · f_V(θ̇): no force–length term.
pub fn lumped_cap(group: Group, tau: f64, theta_dot: f64) -> f64 {
    let s = strength(group);
    let (m, shortening) = if tau >= 0.0 {
        (s.plus, theta_dot)
    } else {
        (s.minus, -theta_dot)
    };
    f64::from(m.tau_max) * m.f_v(shortening)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_damper_works_against_the_reference_rate() {
        let cmd = Command {
            k: 4.0,
            c: 0.3,
            theta_eq: 0.2,
            theta_dot_ref: 1.5,
        };
        let spring = torque(cmd, 0.2, 1.5);
        assert_eq!(spring, 0.0, "moving at θ̇_ref: no damping torque");
        let delta = 0.4;
        let damped = torque(cmd, 0.2, 1.5 + delta);
        assert!((damped - -cmd.c * delta).abs() < 1e-6, "{damped}");
    }

    #[test]
    fn hill_and_katz_shapes() {
        let m = strength(Group::Knee).plus;
        assert!((m.f_v(0.0) - 1.0).abs() < 1e-6);
        assert!(m.f_v(f64::from(m.omega_max())) < 1e-6);
        assert!(m.f_v(-1e-3) > 1.0);
        assert!((m.f_v(-1e3) - f64::from(LENGTHENING_PLATEAU)).abs() < 1e-3);
    }

    #[test]
    fn every_group_has_a_strength() {
        for g in [
            Group::Lumbar,
            Group::AxialRollYaw,
            Group::Scapula,
            Group::ForeAbduction,
            Group::HindAbduction,
            Group::Shoulder,
            Group::Elbow,
            Group::Hip,
            Group::Knee,
            Group::Ankle,
        ] {
            let s = strength(g);
            assert!(s.plus.tau_max > 0.0 && s.minus.tau_max > 0.0);
        }
    }

    #[test]
    fn axial_roll_yaw_is_symmetric() {
        for w in [-10.0_f64, -2.0, 0.0, 2.0, 10.0] {
            let plus = lumped_cap(Group::AxialRollYaw, 1.0, w);
            let minus = lumped_cap(Group::AxialRollYaw, -1.0, -w);
            assert!(
                (plus - minus).abs() < 1e-6,
                "AxialRollYaw cap asymmetric at w={w}: plus={plus} minus={minus}"
            );
        }
    }

    #[test]
    fn setting_takes_the_solvers_damping_off() {
        let (k, c, w, h) = (3.0, 0.004, 5.0e4, 1.0 / 960.0);
        let (f, z) = motor_setting(k, c, w, h);
        let o = f * std::f32::consts::TAU;
        assert!((o * o / w - k).abs() / k < 1e-4);
        assert!((2.0 * z * o / w + k * h - c).abs() / c < 1e-4);
    }
}
