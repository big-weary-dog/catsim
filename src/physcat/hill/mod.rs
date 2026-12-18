//! Hill-type muscle–tendon units for one side of the cat, from the reference's `hill` section (sources and
//! confidence per value there; `docs/reference/README.md`). Engine-neutral and not wired into control:
//! a library the physcat can later drive its hinges with.
//!
//! - Each unit is a contractile element with the Brown–Cheng–Loeb force–length, force–velocity and thick-filament
//!   curves (`curves`), a parallel elastic element and a compliant tendon, with constant-thickness pennation:
//!   fibre force = F0 · (a · (FL · FV + FPE2) + FPE1), × cos(pennation) along the tendon.
//! - Joints are `[hip, knee, ankle, shoulder, elbow]` (`Joint`), included angles in radians, 180° straight.
//!   Moment arms and torques are + where they open the joint (extension; protraction at the shoulder).
//!   Each arm's `Shape` integrates to the MTU length, so a moment arm is exactly −d(length)/d(angle).
//! - `joint_torques` is the pure form: every unit at its quasi-static equilibrium (`Muscle::equilibrium`).
//!   `MtuState` integrates one unit's fibre length and activation instead, for stretch–shorten work.
//! - Fore limb units are Rahmati et al.'s equivalent MTUs; the elbow angle follows their convention, which
//!   reads 15–20° less than the reference rest pose's elbow.
#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "a muscle library the physcat will drive its hinges with"
    )
)]

pub mod curves;
pub mod geometry;
pub mod mtu;
pub mod params;
#[cfg(test)]
pub(crate) mod plots;
#[cfg(test)]
pub(crate) mod tests;

use std::sync::LazyLock;

pub use params::Model;

/// How many units `joint_torques` takes activations for, in the reference table's order.
pub const MUSCLES: usize = 23;

static MODEL: LazyLock<Model> = LazyLock::new(|| {
    let m = params::build();
    assert_eq!(m.muscles.len(), MUSCLES, "hill.muscles count");
    m
});

/// The muscle model, built once from the reference.
pub fn model() -> &'static Model {
    &MODEL
}

/// Joint torques (N·m, + extension) of every unit at its quasi-static equilibrium, for joint angles `q`
/// (rad), joint speeds `qdot` (rad/s) and activations `act` (0–1, table order).
pub fn joint_torques(q: &[f64; 5], qdot: &[f64; 5], act: &[f64; MUSCLES]) -> [f64; 5] {
    let model = model();
    let mut tau = [0.0; 5];
    for (m, &a) in model.muscles.iter().zip(act) {
        let force = m
            .equilibrium(&model.passive, m.length(q), m.speed(q, qdot), a)
            .force;
        for arm in &m.arms {
            let j = arm.joint.index();
            tau[j] += arm.shape.arm(q[j]) * force;
        }
    }
    tau
}
