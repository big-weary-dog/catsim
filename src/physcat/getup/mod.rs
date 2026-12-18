//! physcat's get-up controller on the reduced-coordinate engine (`aba`), for the 31-body cat (`anatomy31`).
//!
//! From any resting or tumbling fallen pose on the ground (lateral, supine, sprawled sternal, pitched
//! head-down, shoved, or near a ledge edge), the controller drives the cat back to a stable stand using only
//! the engine's muscle-capped joint drives (`Drive::Law` with `Caps::Hill` through the plant): no external
//! forces and no root forcing.
//!
//! ## Biological sequence and citations
//!
//! 1. **Detect down (`DownState` / `Getup::is_down`).** Trunk tilt (`pelvis` and `thorax_2` dorsal axes vs
//!    `UPRIGHT_DEG`, 30° from `analysis::metrics`), COM height over the paws' surface, and paw loading.
//! 2. **Roll to sternal (`Phase::RollToSternal`).** Real cats right from supine or lateral recumbency in a
//!    cranial-to-caudal wave: head first (labyrinthine/body-righting reflexes, Magnus 1924), then forequarters
//!    via cervical and thoracic spine torsion (Kane & Scher 1969; Marey 1894; Higurashi 2026,
//!    `righting.sequence` in `assets/reference/cat-reference.json`; on the ground, Pellis et al. 1991, 1997),
//!    then hindquarters. The roll is a feedback law on the trunk's roll angle and rate (`RollPlan`), not a
//!    schedule: posture follows the thorax's remaining roll, the spine twists the thorax ahead of the pelvis
//!    and untwists as the pelvis comes round, grounded paws push against the ground to track a braking
//!    roll-rate profile, and when the roll stalls on the side the cat pumps (swings back to build roll
//!    momentum), so the roll's duration comes from the muscle caps, contacts and inertia. The shortest roll
//!    direction toward the legs is chosen, and the neck/head lifts away from the ground so the head is never
//!    driven into it [E: anchors and gains fitted by `scenes::tune_roll`; no quantitative feline floor-getup
//!    kinematics in `cat-reference.json`].
//! 3. **Gather legs (`Phase::Gather`).** Once sternal, splayed or trailing limbs adduct and flex into a
//!    crouched sphinx/sternal-tuck posture beneath the shoulder and hip girdles [E: feline sternal gather
//!    posture and 0.25–0.4 s settle window, analogous to quadruped sit-to-stand preparation; Feeney et al.
//!    2007, *Am J Vet Res* 68:277, measure dog sit-to-stand joint ranges, not its duration].
//! 4. **Stand fore then hind (`Phase::StandFore`, `Phase::StandAll`).** Real cats elevate the forequarters
//!    first, then the hindquarters, keeping the head clear throughout [E: 0.18 s fore-lead ramp]. Each girdle
//!    uses a critically damped vertical spring plus gentle horizontal COM stabilization mapped onto grounded
//!    paws via Jacobian transpose (`−Jᵀ·F`), blended onto the stance hold (`landing::Tuning`'s hold law).
//! 5. **Hand-off (`Phase::HandOff` / `Status::HandOffToStance`).** Once the stance controller's standing
//!    criteria hold continuously for `Tuning::settle_s`, `step` returns `Status::HandOffToStance` while
//!    maintaining the stance hold so `landing` or the game can take over cleanly on any step.
#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the game and landing will step it once the engine is the game's plant"
    )
)]

#[cfg(test)]
pub(crate) mod draw;
#[cfg(test)]
mod scenes;

use bevy::math::{DQuat, DVec3};

use super::aba::solver::{Aba, Drive};
use super::landing::{
    Leg, Mark, Pose, Role, States, TOUCH_BW, centre_of_mass, ground_under, sternum,
};
use super::muscle::{self, Group};
use crate::analysis::metrics::UPRIGHT_DEG;
use crate::physcat::body::BODY;

/// Standing speed threshold, m/s (matches `landing::scenes::STILL_MPS` and `metrics::SETTLED_MPS`).
pub const STILL_MPS: f64 = 0.05;
/// Standing COM height share over the paws' surface (matches `landing::scenes::HEIGHT_SHARE`).
pub const HEIGHT_SHARE: f64 = 0.85;
#[cfg(test)]
thread_local! {
    /// Test-only round-off probe for this thread: `(link, factor)` scales one hinge's rate on every tick
    /// `Getup` sees (`is_down` before engaging, `step` after), so tests can check that their verdicts do
    /// not hang on round-off (`scenes::getup_pose_ensembles`, `scenes::getup_ingame_live_scenarios`).
    pub(crate) static ROUNDOFF_NUDGE: std::cell::Cell<Option<(usize, f64)>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Test-only start-posture probe for this thread: shares of each hinge's range `[lumbar flex, trunk roll,
    /// tail pitch]` added to the lumbar pitch hinges, the lumbar and thoracic roll hinges, and the tail pitch
    /// hinges at the first `engage`, then cleared (`scenes::getup_ingame_postures`).
    pub(crate) static ENGAGE_POSTURE: std::cell::Cell<Option<[f64; 3]>> =
        const { std::cell::Cell::new(None) };
}

/// Applies and clears this thread's `ENGAGE_POSTURE` (tests only; a no-op otherwise).
#[cfg_attr(not(test), allow(unused_variables))]
fn engage_posture(aba: &mut Aba) {
    #[cfg(test)]
    if let Some([flex, roll, tail]) = ENGAGE_POSTURE.take() {
        for i in 1..aba.n() {
            let l = &aba.tree.links[i];
            let trunk = l.name.starts_with("lumbar") || l.name.starts_with("thorax");
            let share = if trunk && l.name.ends_with(".pitch") && l.name.starts_with("lumbar") {
                flex
            } else if trunk && !l.name.contains('.') {
                roll
            } else if l.name.starts_with("tail") && l.name.ends_with(".pitch") {
                tail
            } else {
                continue;
            };
            aba.q[i] = (aba.q[i] + share_angle(share, l.lo, l.hi)).clamp(l.lo, l.hi);
        }
    }
}

/// Applies this thread's `ROUNDOFF_NUDGE` (tests only; a no-op otherwise).
#[cfg_attr(not(test), allow(unused_variables))]
fn roundoff_nudge(aba: &mut Aba) {
    #[cfg(test)]
    if let Some((link, factor)) = ROUNDOFF_NUDGE.get() {
        aba.qd[link] *= factor;
    }
}

/// Time to reach a stable stand from a fallen pose, s: a cited ceiling, scaled from dogs.
///
/// No study times a cat (or a rat, on contact righting) from lateral or supine recumbency to standing;
/// Pellis et al. 1991/1997 describe the cephalocaudal sequence but give no durations. The nearest
/// measured quadruped transition is sit-to-stand in greyhounds: 1.14 ± 0.16 s, range 0.64–1.94 s
/// (Ellis, Rankin & Hutchinson 2018, *Front Bioeng Biotechnol* 6:162; 27 kg dogs). Under dynamic
/// similarity, movement time scales as `√(L/g)` with `L ∝ M^(1/3)`, so a 4 kg cat takes
/// `√((4/27)^(1/3)) = 0.73` of a greyhound's time: 0.83 s mean, 0.47–1.42 s range. Getting up from the side
/// adds a roll to sternal before the sit-to-stand-like rise, so the ceiling is the top of the scaled range,
/// rounded up: 1.5 s. Poses slower than this are reported as named measurements (see `scenes`), not failed.
pub const MAX_GETUP_S: f64 = 1.5;
/// Failure limit on one ground-roll attempt before it aborts and retries, s [E].
const ROLL_FAIL_S: f64 = 1.5;
/// Prop reflex (`Getup::drive_gather`): look-ahead on a girdle's roll rate, s [E].
const PROP_LOOKAHEAD_S: f64 = 0.10;
/// Prop reflex: outward roll rate a girdle must exceed for its downhill legs to prop, rad/s [E]. Below it a
/// held tilt is left to the gather's levelling push: propping a static tilt makes the loaded downhill leg a
/// strut that holds it.
const PROP_RATE_RADS: f64 = 1.5;
/// Prop reflex: predicted girdle roll past which the downhill legs prop, rad [E] (10°).
const PROP_ON_RAD: f64 = 0.1745;
/// Prop reflex: downhill paw push per radian of predicted roll, share of body weight [E].
const PROP_PUSH_PER_RAD: f64 = 0.6;
/// Prop reflex: cap on that push, share of body weight [E].
const PROP_PUSH_MAX: f64 = 0.35;
/// Prop reflex: abduction of the downhill legs, share of the hinge's range [E].
const PROP_ABDUCTION: f64 = 0.55;
/// Fraction of a joint's range a posture target may use so it never drives into the inelastic stop [E].
const REACH: f64 = 0.88;

/// Which phase of the get-up sequence the controller is in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Phase {
    /// Already standing stably; no get-up active.
    Standing,
    /// Rolling from supine or lateral recumbency to sternal, in `dir` (+1 about +Z / right-side-down toward
    /// sternal; -1 about -Z / left-side-down toward sternal). `untwist` latches true once the pelvis rolls
    /// past lateral so the hindlimbs anchor and the thoracic spine untwists the forequarters to sternal.
    RollToSternal { dir: f64, untwist: bool },
    /// Sternal: adducting and tucking all four limbs under the girdles into a crouched ready pose.
    Gather,
    /// Lifting the forequarters first while hind limbs anchor and begin gathering load.
    StandFore,
    /// Lifting both fore and hind girdles to standing height and stabilizing COM.
    StandAll,
    /// Standing criteria met; ready for explicit hand-off to the stance controller.
    HandOff,
}

/// Result of one controller step, exposing explicit hand-off to `landing` and the game.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Status {
    /// Get-up is actively running in `Phase`.
    Active(Phase),
    /// The cat satisfies the stance controller's standing criteria and is ready for hand-off.
    HandOffToStance,
}

/// Instantaneous "down" detection readout from trunk orientation, COM height, and paw loading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DownState {
    pub pelvis_up_y: f64,
    pub thorax_up_y: f64,
    /// Signed roll of the trunk from upright, rad (`+` = left side down, `-` = right side down).
    pub roll_rad: f64,
    /// Signed pitch of the trunk from level, rad (`+` = nose up, `-` = nose down).
    pub pitch_rad: f64,
    pub paws_loaded: usize,
    pub com_above_paws_m: f64,
    pub is_down: bool,
}

/// One keyframe of the ground-roll posture sequence (`RollPlan`), in channel shares `[-1, 1]` mapped onto
/// each joint's `[lo, hi] * REACH` (so targets never drive past joint limits). Mirror-symmetric by `dir`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollKey {
    pub spine_roll: f64,
    pub spine_pitch: f64,
    pub spine_yaw: f64,
    pub tgt_fore_abd: f64,
    pub tgt_fore_sh: f64,
    pub tgt_fore_el: f64,
    pub tgt_hind_abd: f64,
    pub tgt_hind_hip: f64,
    pub tgt_hind_kn: f64,
    pub opp_fore_abd: f64,
    pub opp_fore_sh: f64,
    pub opp_fore_el: f64,
    pub opp_hind_abd: f64,
    pub opp_hind_hip: f64,
    pub opp_hind_kn: f64,
}

impl RollKey {
    fn lerp(a: Self, b: Self, u: f64) -> Self {
        let m = |x: f64, y: f64| x + (y - x) * u;
        Self {
            spine_roll: m(a.spine_roll, b.spine_roll),
            spine_pitch: m(a.spine_pitch, b.spine_pitch),
            spine_yaw: m(a.spine_yaw, b.spine_yaw),
            tgt_fore_abd: m(a.tgt_fore_abd, b.tgt_fore_abd),
            tgt_fore_sh: m(a.tgt_fore_sh, b.tgt_fore_sh),
            tgt_fore_el: m(a.tgt_fore_el, b.tgt_fore_el),
            tgt_hind_abd: m(a.tgt_hind_abd, b.tgt_hind_abd),
            tgt_hind_hip: m(a.tgt_hind_hip, b.tgt_hind_hip),
            tgt_hind_kn: m(a.tgt_hind_kn, b.tgt_hind_kn),
            opp_fore_abd: m(a.opp_fore_abd, b.opp_fore_abd),
            opp_fore_sh: m(a.opp_fore_sh, b.opp_fore_sh),
            opp_fore_el: m(a.opp_fore_el, b.opp_fore_el),
            opp_hind_abd: m(a.opp_hind_abd, b.opp_hind_abd),
            opp_hind_hip: m(a.opp_hind_hip, b.opp_hind_hip),
            opp_hind_kn: m(a.opp_hind_kn, b.opp_hind_kn),
        }
    }
}

/// State-feedback ground roll (`Phase::RollToSternal`), mirror-symmetric via `dir = ±1`. No clock: every
/// output is a function of the trunk's roll angle and rate.
///
/// - **Posture by roll state.** The three postures `k1` (supine curl), `k2` (forequarters over the downside
///   shoulder) and `k3` (forequarters sternal, spine untwisting, hindquarters following) are anchored at the
///   thorax's remaining roll to sternal `e_t`: `k1` at `e_t >= e_supine`, `k2` at `e_lateral`, `k3` at
///   `e_t <= e_sternal`. The head and thorax lead and the pelvis follows through spine torsion
///   (cephalocaudal sequence, Pellis et al. 1991, 1997).
/// - **Pumping.** While the thorax rolls toward sternal slower than `w_commit`, the posture blends toward
///   `kp` by `smoothstep((w_commit - w_t) / w_pump)`, fading out between `e_pump_top` and the supine anchor and once the thorax is past lateral, so the cat swings like a pumped pendulum: energy goes in phase with the
///   roll rate until the roll carries past the downside limbs. How many swings that takes is up to the
///   dynamics.
/// - **Limb pushes by roll rate.** Grounded paws push against the ground with a force (share of body weight)
///   proportional to the shortfall of the thorax roll rate below a braking profile
///   `ω*(e) = min(rate_max, √(2·decel·e))`, which arrives at sternal with no roll rate left. Above the
///   profile, the push reverses and brakes. Mapped onto the leg joints by Jacobian transpose.
///
/// Its duration therefore comes from the muscle caps, contacts and inertia, not a schedule [E: anchors and
/// gains fitted by `scenes::tune_roll`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollPlan {
    /// Thorax remaining roll at which `k1`, `k2` and `k3` apply fully, rad.
    pub e_supine: f64,
    pub e_lateral: f64,
    pub e_sternal: f64,
    /// Thorax remaining roll above which pumping fades out, reaching none at `e_supine`, rad.
    pub e_pump_top: f64,
    /// Roll-rate braking profile: cap, rad/s, and deceleration, rad/s².
    pub rate_max: f64,
    pub decel: f64,
    /// Paw push per rad/s of roll-rate shortfall, and its cap, both as shares of body weight.
    pub push_gain: f64,
    pub push_max: f64,
    /// Roll rate away from sternal at which the pumping posture `kp` applies fully, rad/s.
    pub w_pump: f64,
    /// Roll rate toward sternal below which the cat keeps pumping (it has not yet committed), rad/s.
    pub w_commit: f64,
    pub k1: RollKey,
    pub k2: RollKey,
    pub k3: RollKey,
    pub kp: RollKey,
}

impl RollPlan {
    /// Posture for the thorax's remaining roll to sternal `e_t` (rad) and roll rate toward it `w_t` (rad/s).
    fn key_at(&self, e_t: f64, w_t: f64) -> RollKey {
        // Pump only below the supine anchor: at the top of the back-swing the supine posture takes over.
        let top = smoothstep((e_t - self.e_pump_top) / (self.e_supine - self.e_pump_top).max(0.05));
        // Nor once the forequarters are past lateral: from there the hindquarters follow (Pellis et al.).
        let past =
            1.0 - smoothstep((e_t - self.e_sternal) / (self.e_lateral - self.e_sternal).max(0.05));
        let pump =
            smoothstep((self.w_commit - w_t) / self.w_pump.max(0.05)) * (1.0 - top) * (1.0 - past);
        RollKey::lerp(self.anchor_at(e_t), self.kp, pump)
    }

    fn anchor_at(&self, e_t: f64) -> RollKey {
        if e_t >= self.e_lateral {
            let u = smoothstep((e_t - self.e_lateral) / (self.e_supine - self.e_lateral).max(0.05));
            RollKey::lerp(self.k2, self.k1, u)
        } else {
            let u =
                smoothstep((e_t - self.e_sternal) / (self.e_lateral - self.e_sternal).max(0.05));
            RollKey::lerp(self.k3, self.k2, u)
        }
    }

    /// Paw push toward sternal (+) or braking (−) as a share of body weight, from the remaining roll `e`
    /// (rad) and the roll rate toward sternal `w` (rad/s).
    fn push_share(&self, e: f64, w: f64) -> f64 {
        let target = self.rate_max.min((2.0 * self.decel * e.max(0.0)).sqrt());
        (self.push_gain * (target - w)).clamp(-self.push_max, self.push_max)
    }
}

impl Default for RollPlan {
    fn default() -> Self {
        Self {
            e_supine: 162.4_f64.to_radians(),
            e_lateral: 91.0_f64.to_radians(),
            e_sternal: 66.7_f64.to_radians(),
            e_pump_top: 139.4_f64.to_radians(),
            rate_max: 5.842,
            decel: 29.127,
            push_gain: 0.535,
            push_max: 0.592,
            w_pump: 0.603,
            w_commit: 0.513,
            k1: RollKey {
                spine_roll: -0.957,
                spine_pitch: 0.910,
                spine_yaw: -1.000,
                tgt_fore_abd: -0.047,
                tgt_fore_sh: 0.945,
                tgt_fore_el: 1.000,
                tgt_hind_abd: -0.227,
                tgt_hind_hip: -1.000,
                tgt_hind_kn: 0.844,
                opp_fore_abd: -0.493,
                opp_fore_sh: 0.865,
                opp_fore_el: -0.825,
                opp_hind_abd: 0.886,
                opp_hind_hip: 0.381,
                opp_hind_kn: 1.000,
            },
            k2: RollKey {
                spine_roll: -0.293,
                spine_pitch: -0.032,
                spine_yaw: -0.994,
                tgt_fore_abd: -0.150,
                tgt_fore_sh: 0.332,
                tgt_fore_el: 0.694,
                tgt_hind_abd: 0.568,
                tgt_hind_hip: -1.000,
                tgt_hind_kn: -0.362,
                opp_fore_abd: -0.228,
                opp_fore_sh: -0.018,
                opp_fore_el: 0.072,
                opp_hind_abd: 0.693,
                opp_hind_hip: 0.847,
                opp_hind_kn: 0.136,
            },
            k3: RollKey {
                spine_roll: -0.043,
                spine_pitch: -0.446,
                spine_yaw: -0.959,
                tgt_fore_abd: -0.245,
                tgt_fore_sh: 0.568,
                tgt_fore_el: -0.368,
                tgt_hind_abd: 1.000,
                tgt_hind_hip: -0.460,
                tgt_hind_kn: 0.867,
                opp_fore_abd: 0.733,
                opp_fore_sh: -0.316,
                opp_fore_el: 1.000,
                opp_hind_abd: -0.474,
                opp_hind_hip: 0.843,
                opp_hind_kn: -1.000,
            },
            kp: RollKey {
                spine_roll: -1.000,
                spine_pitch: 0.504,
                spine_yaw: 0.769,
                tgt_fore_abd: -0.779,
                tgt_fore_sh: 0.905,
                tgt_fore_el: 1.000,
                tgt_hind_abd: -0.758,
                tgt_hind_hip: -0.798,
                tgt_hind_kn: 0.999,
                opp_fore_abd: -1.000,
                opp_fore_sh: -0.108,
                opp_fore_el: -0.849,
                opp_hind_abd: -0.105,
                opp_hind_hip: 0.916,
                opp_hind_kn: 1.000,
            },
        }
    }
}

/// Controller tuning parameters. All values are [E] fitted on the 31-body ABA fallen poses in `scenes`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tuning {
    /// Two-keyframe roll sequence for `Phase::RollToSternal`.
    pub roll: RollPlan,
    /// Gathered crouch posture (rad from rest) for fore and hind limbs.
    pub gather: Pose,
    /// Tucked limb posture on the target (downhill) side during roll.
    pub roll_tuck: Pose,
    /// Extended/pushing limb posture on the uphill (opposite) side during supine/lateral roll.
    pub roll_push: Pose,
    /// Stance hold stiffness per N·m of group mean strength (N·m/rad) and damping time (s), matching `landing`.
    pub hold: f64,
    pub hold_damping_s: f64,
    /// Limb stiffness multiplier during roll and gather (share of `hold`).
    pub roll_share: f64,
    pub gather_share: f64,
    /// Axial spine/neck stiffness multiplier (share of `hold`).
    pub spine_share: f64,
    /// Minimum time spent gathering legs once sternal before starting the rise, s.
    pub gather_min_s: f64,
    /// Maximum time in gather before forcing the rise (prevents stalling), s.
    pub gather_max_s: f64,
    /// Fore-quarter lead time before hind-quarter rise begins, s.
    pub fore_lead_s: f64,
    /// Rise ramp duration for each girdle, s.
    pub rise_s: f64,
    /// Vertical girdle spring natural frequency during rise, Hz (critically damped).
    pub rise_hz: f64,
    /// Horizontal COM damping gain during rise and hold, 1/s.
    pub horiz_damp: f64,
    /// Horizontal COM centering stiffness toward support polygon centroid, 1/s².
    pub horiz_center: f64,
    /// Continuous time standing criteria must hold before declaring `HandOffToStance`, s.
    pub settle_s: f64,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            roll: RollPlan::default(),
            gather: Pose {
                scapula: 1.442,
                shoulder: 1.067,
                elbow: 0.854,
                hip: 0.303,
                knee: 0.509,
                ankle: 0.719,
            },
            roll_tuck: Pose {
                scapula: -0.20,
                shoulder: -0.35,
                elbow: 1.30,
                hip: 0.85,
                knee: -1.15,
                ankle: 0.85,
            },
            roll_push: Pose {
                scapula: -0.30,
                shoulder: 0.70,
                elbow: -0.45,
                hip: -0.15,
                knee: 0.40,
                ankle: -0.35,
            },
            hold: 7.9,
            hold_damping_s: 0.15,
            roll_share: 1.0,
            gather_share: 1.0,
            spine_share: 0.95,
            gather_min_s: 0.386,
            gather_max_s: 0.55,
            fore_lead_s: 0.030,
            rise_s: 0.420,
            rise_hz: 3.742,
            horiz_damp: 4.47,
            horiz_center: 12.82,
            settle_s: 0.08,
        }
    }
}

/// Which axial region and axis a non-limb hinge belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axial {
    SpineRoll,
    SpinePitch,
    SpineYaw,
    NeckHeadRoll,
    NeckHeadPitch,
    NeckHeadYaw,
    Tail,
}

fn axial_of(name: &str) -> Option<Axial> {
    if name.starts_with("tail") {
        return Some(Axial::Tail);
    }
    let (body, axis) = name.split_once('.').unwrap_or((name, "roll"));
    match (body, axis) {
        ("lumbar_1" | "lumbar_2" | "lumbar_3" | "thorax_1" | "thorax_2", "roll") => {
            Some(Axial::SpineRoll)
        }
        ("lumbar_1" | "lumbar_2" | "lumbar_3" | "thorax_1" | "thorax_2", "pitch") => {
            Some(Axial::SpinePitch)
        }
        ("lumbar_1" | "lumbar_2" | "lumbar_3" | "thorax_1" | "thorax_2", "yaw") => {
            Some(Axial::SpineYaw)
        }
        ("neck_1" | "neck_2" | "head", "roll") => Some(Axial::NeckHeadRoll),
        ("neck_1" | "neck_2" | "head", "pitch") => Some(Axial::NeckHeadPitch),
        ("neck_1" | "neck_2" | "head", "yaw") => Some(Axial::NeckHeadYaw),
        _ => None,
    }
}

fn axial_group(ax: Axial) -> Group {
    match ax {
        Axial::SpinePitch | Axial::NeckHeadPitch => Group::Lumbar,
        Axial::SpineRoll | Axial::SpineYaw | Axial::NeckHeadRoll | Axial::NeckHeadYaw => {
            Group::AxialRollYaw
        }
        Axial::Tail => Group::AxialRollYaw,
    }
}

fn mean_strength(group: Group) -> f64 {
    let s = muscle::strength(group);
    f64::from(0.5 * (s.plus.tau_max + s.minus.tau_max))
}

fn clamp_to_range(target: f64, lo: f64, hi: f64) -> f64 {
    let lo_s = lo * REACH;
    let hi_s = hi * REACH;
    target.clamp(lo_s.min(hi_s), lo_s.max(hi_s))
}

fn share_angle(share: f64, lo: f64, hi: f64) -> f64 {
    let s = share.clamp(-1.0, 1.0) * REACH;
    if s >= 0.0 {
        s * hi.max(0.0)
    } else {
        -s * lo.min(0.0)
    }
}

fn smoothstep(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn role_of(group: Group) -> Role {
    match group {
        Group::Scapula => Role::Scapula,
        Group::ForeAbduction | Group::HindAbduction => Role::Abduction,
        Group::Shoulder => Role::Shoulder,
        Group::Elbow => Role::Elbow,
        Group::Hip => Role::Hip,
        Group::Knee => Role::Knee,
        Group::Ankle => Role::Ankle,
        Group::Lumbar | Group::AxialRollYaw => unreachable!("not a limb hinge"),
    }
}

fn pose_angle(role: Role, pose: &Pose, abduction: f64) -> f64 {
    match role {
        Role::Scapula => pose.scapula,
        Role::Abduction => abduction,
        Role::Shoulder => pose.shoulder,
        Role::Elbow => pose.elbow,
        Role::Hip => pose.hip,
        Role::Knee => pose.knee,
        Role::Ankle => pose.ankle,
    }
}

/// Signed roll of a link from upright, rad (`+` = left side down, `-` = right side down).
pub fn body_roll(rot: DQuat) -> f64 {
    let right = rot * DVec3::X;
    let up = rot * DVec3::Y;
    right.y.atan2(up.y)
}

/// Signed pitch of a link from level, rad (`+` = nose up, `-` = nose down; cat faces `-Z`).
pub fn body_pitch(rot: DQuat) -> f64 {
    let fwd = rot * DVec3::NEG_Z;
    fwd.y.clamp(-1.0, 1.0).asin()
}

/// A link's remaining roll to sternal when rolling in `dir`, rad (`> 0` still to go, `< 0` overshot;
/// past supine the wrong way counts as more to go), and its roll rate toward sternal, rad/s.
fn roll_to_go(state: (DVec3, DQuat, DVec3, DVec3), dir: f64) -> (f64, f64) {
    let (_, rot, _, w) = state;
    let e = -dir * body_roll(rot);
    let e = if e < -std::f64::consts::FRAC_PI_2 {
        e + std::f64::consts::TAU
    } else {
        e
    };
    (e, dir * w.dot(rot * DVec3::Z))
}

/// Shortest roll direction toward sternal (`+1.0` rolls about `+Z`, `-1.0` rolls about `-Z`).
/// Deterministic tie-break at exact ±π: rolls over the left side (`-1.0`).
pub fn choose_roll_dir(roll_rad: f64) -> f64 {
    if roll_rad >= 0.0 { -1.0 } else { 1.0 }
}

/// The roll-to-sternal tumble redirect: the new direction when tumbling momentum has carried the trunk over
/// its back onto the other side, `None` to keep rolling in `dir`.
///
/// It fires only when both girdles sit between lateral and supine (75°–155°) on the side `dir` no longer
/// takes the short way from, *and* the thorax has rolled through ±180° since the roll began
/// (`thorax_travel_rad`, its roll unwrapped from the phase's start). The second clause keeps one direction
/// per fall: `Gather` picks `dir` with the trunk's momentum, the long way over the back when it predicts
/// the roll will carry past ±180°. Without that clause, the first check read that deliberate choice as a
/// tumble and turned the roll against the momentum, and the second, once the trunk crossed, turned it
/// back. The in-game shove did this in all 81 round-off runs (roll phase 1.52 s with two flips against
/// 1.33 s with none).
pub fn tumble_redirect(
    dir: f64,
    pelvis_roll: f64,
    thorax_roll: f64,
    thorax_travel_rad: f64,
) -> Option<f64> {
    let between = |r: f64| (75.0_f64.to_radians()..155.0_f64.to_radians()).contains(&r.abs());
    (between(pelvis_roll)
        && between(thorax_roll)
        && choose_roll_dir(pelvis_roll) != dir
        && choose_roll_dir(thorax_roll) != dir
        && thorax_travel_rad.abs() > std::f64::consts::PI)
        .then(|| choose_roll_dir(pelvis_roll))
}

/// Girdle geometry for vertical lifting during stand.
#[derive(Debug, Clone, Copy)]
struct Girdle {
    mark: Mark,
    mass: f64,
    stand_m: f64,
}

/// The get-up controller for the 31-body ABA cat.
#[derive(Debug, Clone)]
pub struct Getup {
    pub tuning: Tuning,
    pub legs: [Leg; 4],
    /// Standing joint angles, rad.
    stand: Vec<f64>,
    /// Limb muscle group per link (`None` for axial links).
    groups: Vec<Option<Group>>,
    /// Axial classification per link.
    axial: Vec<Option<Axial>>,
    /// Key body link indices.
    pelvis: usize,
    thorax: usize,
    head: usize,
    /// Front (sternum) and rear (pelvis) girdles.
    girdles: [Girdle; 2],
    /// Standing COM height over the four paws, m.
    standing_com_m: f64,
    /// Total cat weight, N.
    weight: f64,
    /// Current phase.
    phase: Phase,
    /// Time spent in the current phase, s.
    phase_t: f64,
    /// Total elapsed controller time, s.
    t: f64,
    /// Girdle heights when `StandFore` / `StandAll` started.
    rise_from: [f64; 2],
    /// Elapsed `StandFore` duration carried into `StandAll` so the fore-girdle rise ramp is continuous.
    fore_t0: f64,
    /// True once `Gather`'s initial unweighting tuck has cleared (or was not needed).
    gather_tucked: bool,
    /// Continuous time standing criteria have held, s.
    stood_for: f64,
    /// The thorax roll unwrapped since `RollToSternal` began (`tumble_redirect`), and its last wrapped value,
    /// rad.
    thorax_travel: f64,
    last_thorax_roll: f64,
}

fn legs_of(aba: &Aba) -> ([Leg; 4], Vec<Option<Group>>) {
    let tree = &aba.tree;
    let groups: Vec<Option<Group>> = tree
        .links
        .iter()
        .map(|l| {
            BODY.segments
                .iter()
                .find(|s| s.name == l.name)
                .and_then(|s| s.hinge)
                .map(|h| h.group)
        })
        .collect();
    let legs = std::array::from_fn(|leg| {
        let (paw_link, shape) = tree
            .links
            .iter()
            .enumerate()
            .find_map(|(i, l)| l.shapes.iter().find(|s| s.paw == Some(leg)).map(|s| (i, s)))
            .expect("a paw");
        let radius = f64::from(
            shape
                .collider
                .shape_scaled()
                .as_ball()
                .map_or(0.0, |b| b.radius),
        );
        let mut hinges = Vec::new();
        let mut at = Some(paw_link);
        while let Some(i) = at {
            match groups[i] {
                Some(Group::Lumbar) => break,
                Some(g) => hinges.push((i, g, role_of(g))),
                None => {}
            }
            at = tree.links[i].parent;
        }
        hinges.reverse();
        Leg {
            fore: hinges.iter().any(|h| h.2 == Role::Elbow),
            hinges,
            paw: (paw_link, shape.offset, radius),
        }
    });
    (legs, groups)
}

impl Getup {
    /// Builds the controller for `aba`'s cat, referencing `standing` (the same tree standing on level ground).
    pub fn new(aba: &Aba, standing: &mut Aba, tuning: Tuning) -> Self {
        let (legs, groups) = legs_of(aba);
        let axial: Vec<Option<Axial>> = aba.tree.links.iter().map(|l| axial_of(&l.name)).collect();
        let link = |n: &str| {
            aba.tree
                .index(n)
                .unwrap_or_else(|| panic!("no link named {n}"))
        };
        let pelvis = link("pelvis");
        let thorax = link("thorax_2");
        let head = link("head");

        let states = standing.states();
        let (mass, com, _) = centre_of_mass(standing, &states);
        let paws: [DVec3; 4] = std::array::from_fn(|leg| {
            let (l, offset, r) = legs[leg].paw;
            let (at, rot, ..) = states[l];
            at + rot * offset - DVec3::Y * r
        });
        let floor = paws.iter().map(|p| p.y).sum::<f64>() / 4.0;
        let standing_com_m = com.y - floor;
        let (fz, hz) = ((paws[0].z + paws[1].z) / 2.0, (paws[2].z + paws[3].z) / 2.0);
        let front = ((hz - com.z) / (hz - fz)).clamp(0.0, 1.0);
        let sternum_mark = sternum(aba)[0];
        let pelvis_mark = Mark {
            link: pelvis,
            rest: aba.tree.links[pelvis].origin,
        };
        let height = |m: Mark| m.at(standing, &states).0.y - floor;
        let girdles = [
            Girdle {
                mark: sternum_mark,
                mass: mass * front,
                stand_m: height(sternum_mark),
            },
            Girdle {
                mark: pelvis_mark,
                mass: mass * (1.0 - front),
                stand_m: height(pelvis_mark),
            },
        ];

        Self {
            tuning,
            legs,
            stand: standing.q.clone(),
            groups,
            axial,
            pelvis,
            thorax,
            head,
            girdles,
            standing_com_m,
            weight: mass * aba.settings.gravity,
            phase: Phase::Standing,
            phase_t: 0.0,
            t: 0.0,
            rise_from: [girdles[0].stand_m, girdles[1].stand_m],
            fore_t0: 0.0,
            gather_tucked: false,
            stood_for: 0.0,
            thorax_travel: 0.0,
            last_thorax_roll: 0.0,
        }
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn weight(&self) -> f64 {
        self.weight
    }

    pub fn standing_com_m(&self) -> f64 {
        self.standing_com_m
    }

    /// True once the cat has met the stance controller's standing criteria continuously for `settle_s`.
    pub fn ready_for_stance(&self) -> bool {
        matches!(self.phase, Phase::HandOff | Phase::Standing)
    }

    /// Each paw's lowest point and velocity, world.
    pub fn paws(&self, aba: &Aba, states: &States) -> [(DVec3, DVec3); 4] {
        std::array::from_fn(|leg| {
            let (link, offset, r) = self.legs[leg].paw;
            let c = Mark {
                link,
                rest: aba.tree.links[link].origin + offset,
            }
            .at(aba, states);
            (c.0 - DVec3::Y * r, c.1)
        })
    }

    /// Detects whether the cat is currently "down" from trunk orientation, COM height, and paw loading.
    pub fn sense_down(&self, aba: &Aba, states: &States) -> DownState {
        let pelvis_rot = states[self.pelvis].1;
        let thorax_rot = states[self.thorax].1;
        let pelvis_up_y = (pelvis_rot * DVec3::Y).y;
        let thorax_up_y = (thorax_rot * DVec3::Y).y;
        let roll_rad = body_roll(thorax_rot);
        let pitch_rad = 0.5 * (body_pitch(pelvis_rot) + body_pitch(thorax_rot));
        let paws_loaded = aba
            .paw_forces
            .iter()
            .filter(|f| f.y > TOUCH_BW * self.weight)
            .count();
        let (_, com, _) = centre_of_mass(aba, states);
        let paws = self.paws(aba, states);
        let paws_y = paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
        let com_above_paws_m = com.y - paws_y;
        let upright_cos = f64::from(UPRIGHT_DEG).to_radians().cos();
        let tilted = pelvis_up_y < upright_cos || thorax_up_y < upright_cos;
        let low = com_above_paws_m < 0.72 * self.standing_com_m;
        let unsupported = paws_loaded < 3 && com_above_paws_m < 0.85 * self.standing_com_m;
        DownState {
            pelvis_up_y,
            thorax_up_y,
            roll_rad,
            pitch_rad,
            paws_loaded,
            com_above_paws_m,
            is_down: tilted || low || unsupported,
        }
    }

    /// Convenience predicate for `landing` and the game: true if the cat is down and needs get-up.
    pub fn is_down(&self, aba: &mut Aba) -> bool {
        roundoff_nudge(aba);
        let states = aba.states();
        self.sense_down(aba, &states).is_down
    }

    /// Stance controller's standing criteria (matches `landing::scenes` standing gate).
    pub fn is_standing(&self, aba: &Aba, states: &States) -> bool {
        let (_, com, com_v) = centre_of_mass(aba, states);
        let paws = self.paws(aba, states);
        let paws_y = paws.iter().map(|p| p.0.y).sum::<f64>() / 4.0;
        let upright_cos = f64::from(UPRIGHT_DEG).to_radians().cos();
        let pelvis_up = (states[self.pelvis].1 * DVec3::Y).y;
        let thorax_up = (states[self.thorax].1 * DVec3::Y).y;
        aba.paw_forces.iter().all(|f| f.y > TOUCH_BW * self.weight)
            && pelvis_up > upright_cos
            && thorax_up > upright_cos
            && com_v.length() < STILL_MPS
            && com.y - paws_y > HEIGHT_SHARE * self.standing_com_m
    }

    /// Explicitly engages the get-up controller from `aba`'s current state (for `landing` or game hand-off).
    pub fn engage(&mut self, aba: &mut Aba) {
        engage_posture(aba);
        let states = aba.states();
        let down = self.sense_down(aba, &states);
        self.stood_for = 0.0;
        self.phase_t = 0.0;
        if !down.is_down && self.is_standing(aba, &states) {
            self.phase = Phase::HandOff;
            return;
        }
        let pelvis_roll = body_roll(states[self.pelvis].1);
        let thorax_roll = body_roll(states[self.thorax].1);
        let max_roll = pelvis_roll.abs().max(thorax_roll.abs());
        if max_roll > 38.0_f64.to_radians() {
            // Choose shortest roll direction toward the legs (preferring thorax orientation when split).
            let dir = choose_roll_dir(if thorax_roll.abs() >= 15.0_f64.to_radians() {
                thorax_roll
            } else {
                pelvis_roll
            });
            self.phase = Phase::RollToSternal {
                dir,
                untwist: false,
            };
        } else if down.paws_loaded >= 4 && down.com_above_paws_m > 0.65 * self.standing_com_m {
            // Already upright with all four paws loaded (e.g. forward shove): stabilize directly
            // without tucking limbs into Gather (which can rear the forequarters up).
            self.rise_from = self.girdle_heights(aba, &states);
            self.fore_t0 = 0.0;
            self.phase = Phase::StandAll;
        } else {
            self.gather_tucked = false;
            self.phase = Phase::Gather;
        }
    }

    fn set_phase(&mut self, next: Phase) {
        if self.phase != next {
            self.phase = next;
            self.phase_t = 0.0;
            if next == Phase::Gather {
                self.gather_tucked = false;
            }
        }
    }

    /// Steps the get-up controller by `dt`, setting `aba.drives` (all muscle-capped) and returning `Status`.
    pub fn step(&mut self, aba: &mut Aba, dt: f64) -> Status {
        roundoff_nudge(aba);
        let states = aba.states();
        let down = self.sense_down(aba, &states);
        let standing_now = self.is_standing(aba, &states);

        // Auto-engage if called while Standing and the cat has been knocked down.
        if self.phase == Phase::Standing && down.is_down {
            self.engage(aba);
        }

        // Track continuous standing duration once rising or handed off.
        if standing_now {
            self.stood_for += dt;
        } else {
            self.stood_for = 0.0;
            if self.phase == Phase::HandOff && down.is_down {
                self.engage(aba);
            }
        }

        // Phase transitions — state-triggered by trunk orientation, paw contact force, and girdle
        // height; time is used only as a failure limit that aborts and retries (Pellis et al. 1991,
        // 1997 cephalocaudal contact righting: head/forequarters rotate to prone first, then spine
        // untwists to bring hindquarters sternal; Feeney et al. 2007 quadruped sit-to-stand).
        let pelvis_roll = body_roll(states[self.pelvis].1);
        let thorax_roll = body_roll(states[self.thorax].1);
        let pelvis_up = (states[self.pelvis].1 * DVec3::Y).y;
        let thorax_up = (states[self.thorax].1 * DVec3::Y).y;
        let (_, _, com_v) = centre_of_mass(aba, &states);
        let pelvis_ang = states[self.pelvis].3.length();
        if matches!(self.phase, Phase::RollToSternal { .. }) && self.phase_t > 0.0 {
            let step = (thorax_roll - self.last_thorax_roll + std::f64::consts::PI)
                .rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            self.thorax_travel += step;
        } else {
            self.thorax_travel = thorax_roll;
        }
        self.last_thorax_roll = thorax_roll;
        // Sternal reached by trunk roll and pitch (both girdles flat < 24°, upright, level pitch).
        let sternal = pelvis_up > 0.50
            && thorax_up > 0.50
            && down.pitch_rad.abs() < 35.0_f64.to_radians()
            && thorax_roll.abs() < 24.0_f64.to_radians()
            && pelvis_roll.abs() < 24.0_f64.to_radians();

        match self.phase {
            Phase::Standing => {}
            Phase::RollToSternal { dir, untwist } => {
                if sternal {
                    self.set_phase(Phase::Gather);
                } else if !untwist && thorax_roll.abs() < 65.0_f64.to_radians() {
                    // Cephalocaudal sequence (Pellis et al. 1991, 1997): forequarters past lateral,
                    // now untwist spine so hindquarters follow to sternal.
                    self.phase = Phase::RollToSternal { dir, untwist: true };
                } else if let Some(next) = (self.phase_t > 0.12)
                    .then(|| tumble_redirect(dir, pelvis_roll, thorax_roll, self.thorax_travel))
                    .flatten()
                {
                    // Tumbling momentum carried both girdles past ±180° onto the other side:
                    // abort and retry toward the new shortest path.
                    self.set_phase(Phase::RollToSternal {
                        dir: next,
                        untwist: false,
                    });
                } else if self.phase_t > ROLL_FAIL_S {
                    // Failure limit [E]: roll failed to reach sternal — abort and retry
                    // (flipping direction if stuck supine past 135°).
                    let next_dir = if pelvis_roll.abs() > 135.0_f64.to_radians() {
                        -dir
                    } else {
                        choose_roll_dir(thorax_roll)
                    };
                    self.phase = Phase::RollToSternal {
                        dir: next_dir,
                        untwist: false,
                    };
                    self.phase_t = 0.0;
                    self.thorax_travel = thorax_roll;
                }
            }
            Phase::Gather => {
                if pelvis_roll.abs() > 80.0_f64.to_radians()
                    || thorax_roll.abs() > 80.0_f64.to_radians()
                {
                    // Fell back onto the side: roll the short way back to sternal from where the thorax is
                    // now. (A look-ahead on the fall's roll rate picked the over-the-back way at the
                    // 10-11 rad/s of a side fall, which stalls supine and reverses; a tumble that really
                    // carries both girdles past ±180° is redirected by the roll phase itself.)
                    let dir = choose_roll_dir(thorax_roll);
                    self.set_phase(Phase::RollToSternal {
                        dir,
                        untwist: false,
                    });
                } else if self.stood_for >= self.tuning.settle_s {
                    self.set_phase(Phase::HandOff);
                } else {
                    // State-triggered Gather -> StandFore:
                    // 1. Brief unweighting tuck clears post-roll/splayed paws from floor friction
                    //    once flat and still.
                    // 2. Once untucked, wait until spine is straightened and limbs reach the gather
                    //    crouch at stance abduction width with low body speed — no fallthrough timer.
                    let pitch_ok = down.pitch_rad > -25.0_f64.to_radians();
                    let roll_ok = pelvis_roll.abs() < 18.0_f64.to_radians()
                        && thorax_roll.abs() < 18.0_f64.to_radians();
                    let settled = com_v.length() < 0.25 && pelvis_ang < 1.2;
                    let flat_and_still = pelvis_roll.abs() < 15.0_f64.to_radians()
                        && thorax_roll.abs() < 15.0_f64.to_radians()
                        && com_v.length() < 0.25
                        && pelvis_ang < 1.0;
                    if !self.gather_tucked {
                        if flat_and_still
                            && (self.limbs_near_tuck(aba, 0.35) || self.phase_t > 0.40)
                        {
                            self.gather_tucked = true;
                        }
                    } else if pitch_ok
                        && roll_ok
                        && settled
                        && self.spine_straight(aba, 0.25)
                        && self.limbs_near(aba, &self.tuning.gather, 0.42)
                        && self.limbs_settled(aba, 1.2)
                    {
                        self.rise_from = self.girdle_heights(aba, &states);
                        self.set_phase(Phase::StandFore);
                    }
                    if self.phase == Phase::Gather && self.phase_t > 1.20 {
                        // Failure limit [E]: failed to gather paws — abort and retry.
                        if pelvis_roll.abs() > 30.0_f64.to_radians()
                            || thorax_roll.abs() > 30.0_f64.to_radians()
                        {
                            self.set_phase(Phase::RollToSternal {
                                dir: choose_roll_dir(thorax_roll),
                                untwist: false,
                            });
                        } else {
                            self.phase_t = 0.0;
                        }
                    }
                }
            }
            Phase::StandFore => {
                if pelvis_roll.abs() > 80.0_f64.to_radians()
                    || thorax_roll.abs() > 80.0_f64.to_radians()
                {
                    let dir = choose_roll_dir(thorax_roll);
                    self.set_phase(Phase::RollToSternal {
                        dir,
                        untwist: false,
                    });
                } else if self.stood_for >= self.tuning.settle_s {
                    self.set_phase(Phase::HandOff);
                } else {
                    // State-triggered StandFore -> StandAll: fore girdle has lifted by 15 mm
                    // with at least one fore paw loaded — no fallthrough timer.
                    let h = self.girdle_heights(aba, &states);
                    let fore_loaded = [0, 1]
                        .into_iter()
                        .filter(|&l| aba.paw_forces[l].y > 0.02 * self.weight)
                        .count();
                    let fore_target =
                        (self.rise_from[0] + 0.015).min(0.80 * self.girdles[0].stand_m);
                    if fore_loaded >= 1 && h[0] >= fore_target {
                        self.fore_t0 = self.phase_t.min(0.14);
                        self.rise_from[1] = h[1];
                        self.set_phase(Phase::StandAll);
                    } else if self.phase_t > 0.60 {
                        // Failure limit [E]: forequarters stalled — abort back to Gather.
                        self.set_phase(Phase::Gather);
                    }
                }
            }
            Phase::StandAll => {
                if pelvis_roll.abs() > 80.0_f64.to_radians()
                    || thorax_roll.abs() > 80.0_f64.to_radians()
                {
                    let dir = choose_roll_dir(thorax_roll);
                    self.set_phase(Phase::RollToSternal {
                        dir,
                        untwist: false,
                    });
                } else if self.stood_for >= self.tuning.settle_s {
                    self.set_phase(Phase::HandOff);
                }
            }
            Phase::HandOff => {}
        }
        // Clear any stale drives left by a prior controller (e.g. axial hold on shoulder slings)
        // before writing get-up's own drives for the active phase.
        aba.drives.fill(Drive::Free);
        // Compute and apply muscle-capped joint drives for the active phase.
        match self.phase {
            Phase::Standing | Phase::HandOff => self.drive_stance_hold(aba, &states),
            Phase::RollToSternal { dir, untwist } => self.drive_roll(aba, &states, dir, untwist),
            Phase::Gather => self.drive_gather(aba, &states, down.pitch_rad),
            Phase::StandFore => self.drive_stand(aba, &states, true),
            Phase::StandAll => self.drive_stand(aba, &states, false),
        }

        self.phase_t += dt;
        self.t += dt;

        if matches!(self.phase, Phase::HandOff | Phase::Standing) && standing_now {
            Status::HandOffToStance
        } else {
            Status::Active(self.phase)
        }
    }

    /// True when all spine roll and yaw hinges are within `max_err_rad` of neutral standing posture.
    fn spine_straight(&self, aba: &Aba, max_err_rad: f64) -> bool {
        (1..aba.n()).all(|i| {
            !matches!(self.axial[i], Some(Axial::SpineRoll | Axial::SpineYaw))
                || (aba.q[i] - self.stand[i]).abs() < max_err_rad
        })
    }

    /// True when the four limbs' mean joint-angle speed is below `max_qd_rads`.
    fn limbs_settled(&self, aba: &Aba, max_qd_rads: f64) -> bool {
        let mut sum_qd = 0.0;
        let mut count = 0usize;
        for leg in &self.legs {
            for &(i, _, _) in &leg.hinges {
                sum_qd += aba.qd[i].abs();
                count += 1;
            }
        }
        count > 0 && (sum_qd / count as f64) < max_qd_rads
    }

    /// True when the four limbs' mean joint-angle error relative to `roll_tuck` (with tucked
    /// abduction `-0.35`) is below `max_err_rad`.
    fn limbs_near_tuck(&self, aba: &Aba, max_err_rad: f64) -> bool {
        let mut sum_err = 0.0;
        let mut count = 0usize;
        for leg in &self.legs {
            for &(i, _, role) in &leg.hinges {
                let l = &aba.tree.links[i];
                let abd = share_angle(-0.35, l.lo, l.hi);
                let target =
                    clamp_to_range(pose_angle(role, &self.tuning.roll_tuck, abd), l.lo, l.hi);
                sum_err += (aba.q[i] - target).abs();
                count += 1;
            }
        }
        count > 0 && (sum_err / count as f64) < max_err_rad
    }

    /// True when the four limbs' mean joint-angle error relative to `pose` (with `stand` abduction)
    /// is below `max_err_rad`.
    fn limbs_near(&self, aba: &Aba, pose: &Pose, max_err_rad: f64) -> bool {
        let mut sum_err = 0.0;
        let mut count = 0usize;
        for leg in &self.legs {
            for &(i, _, role) in &leg.hinges {
                let l = &aba.tree.links[i];
                let target = clamp_to_range(pose_angle(role, pose, self.stand[i]), l.lo, l.hi);
                sum_err += (aba.q[i] - target).abs();
                count += 1;
            }
        }
        count > 0 && (sum_err / count as f64) < max_err_rad
    }

    fn girdle_heights(&self, aba: &Aba, states: &States) -> [f64; 2] {
        let paws = self.paws(aba, states);
        std::array::from_fn(|k| {
            let (p, _) = self.girdles[k].mark.at(aba, states);
            let pair = if k == 0 { [0, 1] } else { [2, 3] };
            let floor = pair
                .iter()
                .map(|&l| {
                    let g = ground_under(&aba.obstacles, paws[l].0);
                    if g.is_finite() { g } else { paws[l].0.y }
                })
                .sum::<f64>()
                / 2.0;
            (p.y - floor).max(0.02)
        })
    }

    /// Drives the neck and head to lift away from the ground and orient upright, so the head is never
    /// driven into the ground in any phase.
    fn head_lift_target(
        &self,
        aba: &Aba,
        states: &States,
        i: usize,
        ax: Axial,
        roll_dir: f64,
    ) -> f64 {
        let l = &aba.tree.links[i];
        let (head_at, head_rot, ..) = states[self.head];
        let head_com =
            head_at + head_rot * (aba.tree.links[self.head].com - aba.tree.links[self.head].origin);
        let (j_at, j_rot, ..) = states[i];
        let axis_w = j_rot * l.axis;
        // Positive torque about `axis_w` lifts the head COM if `(axis_w × (head_com - j_at)).y > 0`.
        let lift_sens = axis_w.cross(head_com - j_at).y;
        let head_clear = head_com.y - ground_under(&aba.obstacles, head_com);

        match ax {
            Axial::NeckHeadPitch => {
                // Always lift head away from ground when low or pitched nose-down.
                let base = if head_clear < 0.14 {
                    if lift_sens >= 0.0 { 0.65 } else { -0.45 }
                } else {
                    0.20
                };
                share_angle(base, l.lo, l.hi)
            }
            Axial::NeckHeadRoll => {
                // Cranial-first righting: roll head toward upright.
                let head_roll = body_roll(head_rot);
                let target_share = if head_roll.abs() > 15.0_f64.to_radians() {
                    roll_dir * (head_roll.abs() / std::f64::consts::FRAC_PI_2).clamp(0.3, 0.85)
                } else {
                    0.0
                };
                share_angle(target_share, l.lo, l.hi)
            }
            Axial::NeckHeadYaw => {
                // When very low on side/back, slight yaw lift away from floor; otherwise centered.
                if head_clear < 0.10 && lift_sens.abs() > 0.02 {
                    share_angle(0.45 * lift_sens.signum(), l.lo, l.hi)
                } else {
                    self.stand[i]
                }
            }
            _ => self.stand[i],
        }
    }

    fn drive_roll(&self, aba: &mut Aba, states: &States, dir: f64, untwist: bool) {
        let tune = self.tuning;
        let plan = tune.roll;
        // State feedback (no clock): posture from the thorax's remaining roll, untwist from the
        // pelvis's, and paw pushes from the thorax roll rate against `RollPlan::push_share`'s profile.
        let (e_t, w_t) = roll_to_go(states[self.thorax], dir);
        let (e_p, _) = roll_to_go(states[self.pelvis], dir);
        let mut key = plan.key_at(e_t, w_t);
        // Once the forequarters are past lateral, untwist the spine as the pelvis comes round, so the
        // thorax is never held tilted once the hindquarters are sternal.
        if untwist {
            let twist_scale = smoothstep(e_p / 40.0_f64.to_radians());
            key.spine_roll *= twist_scale;
            key.spine_yaw *= twist_scale;
        }
        let push = plan.push_share(e_t, w_t);

        let lumbar_s = mean_strength(Group::Lumbar);
        for i in 1..aba.n() {
            if aba.tree.is_sling(i) || self.groups[i].is_some() {
                continue;
            }
            let l = &aba.tree.links[i];
            let ax = match self.axial[i] {
                Some(a) => a,
                None => continue,
            };
            if ax == Axial::Tail {
                aba.drives[i] = Drive::Law {
                    k: 1.2,
                    c: 0.15,
                    theta_eq: self.stand[i],
                    group: None,
                };
                continue;
            }
            let is_lumbar = l.name.starts_with("lumbar");
            let is_neck = matches!(
                ax,
                Axial::NeckHeadPitch | Axial::NeckHeadRoll | Axial::NeckHeadYaw
            );
            let k = tune.hold
                * tune.spine_share
                * lumbar_s
                * if is_lumbar && ax == Axial::SpineRoll {
                    0.35
                } else if is_lumbar {
                    0.55
                } else if is_neck {
                    0.40
                } else {
                    1.0
                };
            let damp_s = if is_neck {
                0.22
            } else if is_lumbar {
                0.14
            } else {
                0.10
            };
            let theta_eq = match ax {
                Axial::SpineRoll => {
                    let s = if is_lumbar {
                        key.spine_roll * 0.40
                    } else {
                        key.spine_roll
                    };
                    share_angle(dir * s, l.lo, l.hi)
                }
                Axial::SpinePitch => {
                    let s = if is_lumbar {
                        key.spine_pitch * 0.70
                    } else {
                        key.spine_pitch * 0.85
                    };
                    share_angle(s, l.lo, l.hi)
                }
                Axial::SpineYaw => {
                    let s = if is_lumbar {
                        key.spine_yaw * 0.70
                    } else {
                        key.spine_yaw * 0.85
                    };
                    share_angle(dir * s, l.lo, l.hi)
                }
                Axial::NeckHeadPitch | Axial::NeckHeadRoll | Axial::NeckHeadYaw => {
                    self.head_lift_target(aba, states, i, ax, dir)
                }
                Axial::Tail => self.stand[i],
            };
            aba.drives[i] = Drive::Law {
                k,
                c: k * damp_s,
                theta_eq: clamp_to_range(theta_eq, l.lo, l.hi),
                group: Some(axial_group(ax)),
            };
        }

        // Jacobian roll-assist on any grounded paw whose upward ground reaction force creates
        // torque in the desired `dir * spine_z` roll direction.
        let paws = self.paws(aba, states);
        let (_, com, _) = centre_of_mass(aba, states);
        let spine_z = (states[self.pelvis].1 * DVec3::Z).normalize_or(DVec3::Z);
        // A negative push share brakes: it asks for roll torque against `dir`.
        let tau_dir = spine_z * dir * push.signum();

        // dir < 0 => rolling over LEFT side (target = LEFT [0,2], opposite = RIGHT [1,3]).
        // dir > 0 => rolling over RIGHT side (target = RIGHT [1,3], opposite = LEFT [0,2]).
        let target_is_left = dir < 0.0;
        for leg in 0..4 {
            let is_left = leg == 0 || leg == 2;
            let is_target = is_left == target_is_left;
            let p = paws[leg].0;
            let grounded = aba.paw_forces[leg].y > 0.01 * self.weight;
            let f_assist = if grounded {
                let r = p - com;
                let dir_f = tau_dir.cross(r);
                if dir_f.y > 0.01 {
                    let unit = dir_f.normalize();
                    let fy = (unit.y * push.abs() * self.weight).max(0.0);
                    let fh = DVec3::new(unit.x, 0.0, unit.z) * (push.abs() * self.weight);
                    let max_h = 0.6 * fy;
                    let fh = if fh.length() > max_h {
                        fh.normalize() * max_h
                    } else {
                        fh
                    };
                    DVec3::new(fh.x, fy, fh.z)
                } else {
                    DVec3::ZERO
                }
            } else {
                DVec3::ZERO
            };

            for &(i, group, role) in &self.legs[leg].hinges {
                let l = &aba.tree.links[i];
                let s = mean_strength(group);
                let k = tune.hold * tune.roll_share * s;
                let share = match (is_target, role) {
                    (true, Role::Abduction) => key.tgt_fore_abd,
                    (false, Role::Abduction) => key.opp_fore_abd,
                    (true, Role::Scapula) => -0.25 * key.tgt_fore_sh,
                    (true, Role::Shoulder) => key.tgt_fore_sh,
                    (true, Role::Elbow) => key.tgt_fore_el,
                    (true, Role::Hip) => key.tgt_hind_hip,
                    (true, Role::Knee) => key.tgt_hind_kn,
                    (true, Role::Ankle) => -key.tgt_hind_kn,
                    (false, Role::Scapula) => -0.25 * key.opp_fore_sh,
                    (false, Role::Shoulder) => key.opp_fore_sh,
                    (false, Role::Elbow) => key.opp_fore_el,
                    (false, Role::Hip) => key.opp_hind_hip,
                    (false, Role::Knee) => key.opp_hind_kn,
                    (false, Role::Ankle) => -key.opp_hind_kn,
                };
                let share = if role == Role::Abduction && !self.legs[leg].fore {
                    if is_target {
                        key.tgt_hind_abd
                    } else {
                        key.opp_hind_abd
                    }
                } else {
                    share
                };
                let (at, rot, ..) = states[i];
                let axis = rot * l.axis;
                let tau = -axis.cross(p - at).dot(f_assist);
                let base = share_angle(share, l.lo, l.hi);
                let theta_eq = clamp_to_range(base + tau / k, l.lo, l.hi);
                aba.drives[i] = Drive::Law {
                    k,
                    c: k * 0.11,
                    theta_eq,
                    group: Some(group),
                };
            }
        }
    }

    fn drive_gather(&self, aba: &mut Aba, states: &States, pitch_rad: f64) {
        let tune = self.tuning;
        let lumbar_s = mean_strength(Group::Lumbar);
        let head_down = pitch_rad < -18.0_f64.to_radians();
        let paws = self.paws(aba, states);
        let (_, _, com_v) = centre_of_mass(aba, states);
        let pelvis_roll = body_roll(states[self.pelvis].1);
        let thorax_roll = body_roll(states[self.thorax].1);
        let settled_roll =
            pelvis_roll.abs() < 28.0_f64.to_radians() && thorax_roll.abs() < 28.0_f64.to_radians();
        let flat_and_still = pelvis_roll.abs() < 15.0_f64.to_radians()
            && thorax_roll.abs() < 15.0_f64.to_radians()
            && com_v.length() < 0.25
            && states[self.pelvis].3.length() < 1.0;
        // Smooth entry ramp when arriving from a dynamic roll so the spine/limbs never snap;
        // full authority immediately when already flat and still (e.g. belly-sprawled-flat)
        // or bracing out of a nose-down pitch.
        let ramp = if flat_and_still || head_down {
            1.0
        } else {
            0.35 + 0.65 * smoothstep(self.phase_t / 0.20)
        };

        // Axial: smoothly straighten spine roll/yaw, lift head/neck if nose is low.
        for i in 1..aba.n() {
            if aba.tree.is_sling(i) || self.groups[i].is_some() {
                continue;
            }
            let l = &aba.tree.links[i];
            let ax = match self.axial[i] {
                Some(a) => a,
                None => continue,
            };
            if ax == Axial::Tail {
                aba.drives[i] = Drive::Law {
                    k: 1.5,
                    c: 0.25,
                    theta_eq: self.stand[i],
                    group: None,
                };
                continue;
            }
            let is_lumbar = l.name.starts_with("lumbar");
            let is_neck = matches!(
                ax,
                Axial::NeckHeadPitch | Axial::NeckHeadRoll | Axial::NeckHeadYaw
            );
            let k = tune.hold
                * tune.spine_share
                * lumbar_s
                * if is_neck {
                    0.75
                } else if is_lumbar && ax == Axial::SpineRoll {
                    0.35 * ramp
                } else if is_lumbar {
                    0.60 * ramp
                } else {
                    0.85 * ramp
                };
            let damp_s = if is_neck { 0.22 } else { 0.18 };
            let theta_eq = match ax {
                Axial::SpineRoll | Axial::SpineYaw => self.stand[i],
                Axial::SpinePitch => {
                    if head_down {
                        // Dorsiflex spine gently to pull front end up out of a nose-down pitch.
                        share_angle(0.35, l.lo, l.hi)
                    } else {
                        self.stand[i]
                    }
                }
                Axial::NeckHeadPitch | Axial::NeckHeadRoll | Axial::NeckHeadYaw => {
                    self.head_lift_target(aba, states, i, ax, 0.0)
                }
                Axial::Tail => self.stand[i],
            };
            aba.drives[i] = Drive::Law {
                k,
                c: k * damp_s,
                theta_eq: clamp_to_range(theta_eq, l.lo, l.hi),
                group: Some(axial_group(ax)),
            };
        }

        // Limbs: settle sternal posture with soft damped compliance first, then gather paws under trunk.
        let fore_push = if head_down {
            0.35 * self.weight * ramp
        } else if settled_roll {
            0.22 * self.weight * ramp
        } else {
            0.0
        };

        // Gentle per-girdle differential roll stabilization only once nearly level.
        let girdle_roll_df = |link_idx: usize, max_share: f64| -> f64 {
            let r = body_roll(states[link_idx].1);
            let z = (states[link_idx].1 * DVec3::Z).normalize_or(DVec3::Z);
            let w = states[link_idx].3.dot(z);
            ((0.30 * r + 0.06 * w) * self.weight)
                .clamp(-max_share * self.weight, max_share * self.weight)
        };
        let roll_df_fore = if settled_roll {
            girdle_roll_df(self.thorax, 0.12)
        } else {
            0.0
        };
        let roll_df_hind = if settled_roll {
            girdle_roll_df(self.pelvis, 0.12)
        } else {
            0.0
        };

        // Prop reflex: a girdle still rolling outward toward one side (faster than `PROP_RATE_RADS`, with its roll
        // plus `PROP_LOOKAHEAD_S` of that rate past `PROP_ON_RAD`; a static tilt does not fire it) abducts the legs on the side going down in the gather crouch and plants their paws, while
        // the legs on the side going up keep flexed. In standing cats a lateral push excites the extensors of
        // the limb on the side the trunk moves toward and inhibits those of the other (Karayannidou et al.
        // 2009, *J Neurophysiol* 101:8-19).
        let prop = |link_idx: usize| -> Option<(bool, f64)> {
            let r = body_roll(states[link_idx].1);
            let z = (states[link_idx].1 * DVec3::Z).normalize_or(DVec3::Z);
            let w = states[link_idx].3.dot(z);
            let r_pred = r + PROP_LOOKAHEAD_S * w;
            let rolling_out = w * r_pred > 0.0 && w.abs() > PROP_RATE_RADS;
            (!head_down && rolling_out && r_pred.abs() > PROP_ON_RAD)
                .then_some((r_pred > 0.0, r_pred.abs()))
        };
        let prop_fore = prop(self.thorax);
        let prop_hind = prop(self.pelvis);

        for leg in 0..4 {
            let is_fore = self.legs[leg].fore;
            let is_left = leg == 0 || leg == 2;
            let roll_df = if is_fore { roll_df_fore } else { roll_df_hind };
            // `Some(true)`: this leg is on the side going down; `Some(false)`: the side going up.
            let prop_side = if is_fore { prop_fore } else { prop_hind };
            let prop_down = prop_side.map(|(left_down, _)| left_down == is_left);
            let p = paws[leg].0;
            let grounded = aba.paw_forces[leg].y > 0.02 * self.weight;
            // Gentle horizontal braking on grounded paws to stop sliding/tumbling.
            let f_horiz = if grounded {
                DVec3::new(-com_v.x, 0.0, -com_v.z) * (self.weight / aba.settings.gravity) * 0.8
            } else {
                DVec3::ZERO
            };
            let base_y = if is_fore {
                fore_push
            } else if settled_roll {
                0.20 * self.weight * ramp
            } else {
                0.0
            };
            let need_tuck = flat_and_still && !self.gather_tucked;
            let push_y = match (grounded, prop_down, prop_side) {
                (true, Some(true), Some((_, r))) => {
                    base_y + (PROP_PUSH_PER_RAD * r).min(PROP_PUSH_MAX) * self.weight
                }
                (true, _, _) => (base_y + if is_left { roll_df } else { -roll_df }).max(0.0),
                _ => 0.0,
            };
            let f_push = DVec3::new(f_horiz.x, push_y, f_horiz.z);
            for &(i, group, role) in &self.legs[leg].hinges {
                let l = &aba.tree.links[i];
                let s = mean_strength(group);
                let k = tune.hold * tune.gather_share * s * ramp;
                let (at, rot, ..) = states[i];
                let axis = rot * l.axis;
                let tau = -axis.cross(p - at).dot(f_push);
                // If the pelvis is still finishing its roll (> 22°) while the thorax is sternal,
                // tuck the downside hind leg out from underneath so spine untwisting flattens the pelvis.
                let hind_downside = !is_fore
                    && pelvis_roll.abs() > 22.0_f64.to_radians()
                    && ((pelvis_roll > 0.0) == is_left);
                let propping = prop_down == Some(true);
                let target_pose = if propping {
                    tune.gather
                } else if is_fore && head_down {
                    Pose {
                        scapula: self.stand[i],
                        shoulder: 0.35,
                        elbow: 0.55,
                        hip: tune.gather.hip,
                        knee: tune.gather.knee,
                        ankle: tune.gather.ankle,
                    }
                } else if hind_downside || need_tuck {
                    // Brief tight tuck unweights stretched-out or splayed paws so they slide under the girdles.
                    tune.roll_tuck
                } else {
                    tune.gather
                };
                let abd = if propping {
                    share_angle(PROP_ABDUCTION, l.lo, l.hi)
                } else if hind_downside || need_tuck {
                    share_angle(-0.35, l.lo, l.hi)
                } else {
                    self.stand[i]
                };
                let base = pose_angle(role, &target_pose, abd);
                let theta_eq = clamp_to_range(base + tau / k, l.lo, l.hi);
                let limb_damp = if need_tuck { 0.10 } else { 0.16 };
                aba.drives[i] = Drive::Law {
                    k,
                    c: k * limb_damp,
                    theta_eq,
                    group: Some(group),
                };
            }
        }
    }

    fn drive_stand(&self, aba: &mut Aba, states: &States, fore_only: bool) {
        let tune = self.tuning;
        let g = aba.settings.gravity;
        let paws = self.paws(aba, states);
        let (mass, com, com_v) = centre_of_mass(aba, states);
        let lumbar_s = mean_strength(Group::Lumbar);

        // Axial hinges: return smoothly to standing posture while keeping head clear of ground.
        for i in 1..aba.n() {
            if aba.tree.is_sling(i) || self.groups[i].is_some() {
                continue;
            }
            let l = &aba.tree.links[i];
            let ax = match self.axial[i] {
                Some(a) => a,
                None => continue,
            };
            if ax == Axial::Tail {
                aba.drives[i] = Drive::Law {
                    k: 1.5,
                    c: 0.25,
                    theta_eq: self.stand[i],
                    group: None,
                };
                continue;
            }
            let k = tune.hold * lumbar_s;
            let theta_eq = match ax {
                Axial::NeckHeadPitch => {
                    let (head_at, head_rot, ..) = states[self.head];
                    let head_com = head_at
                        + head_rot
                            * (aba.tree.links[self.head].com - aba.tree.links[self.head].origin);
                    let clear = head_com.y - ground_under(&aba.obstacles, head_com);
                    if clear < 0.12 {
                        self.head_lift_target(aba, states, i, ax, 0.0)
                    } else {
                        self.stand[i]
                    }
                }
                _ => self.stand[i],
            };
            aba.drives[i] = Drive::Law {
                k,
                c: k * tune.hold_damping_s,
                theta_eq: clamp_to_range(theta_eq, l.lo, l.hi),
                group: Some(axial_group(ax)),
            };
        }

        // Progress [0..1] for fore girdle (0) and hind girdle (1): fore continues smoothly from
        // where `StandFore` loaded the front paws / started lifting.
        let u_fore = if fore_only {
            (self.phase_t / tune.rise_s).clamp(0.0, 1.0)
        } else {
            ((self.phase_t + self.fore_t0) / tune.rise_s).clamp(0.0, 1.0)
        };
        let u_hind = if fore_only {
            0.0
        } else {
            (self.phase_t / tune.rise_s).clamp(0.0, 1.0)
        };
        let u = [u_fore, u_hind];

        // Vertical girdle forces (critically damped spring along smoothstep ramp, as in `landing`).
        let heights = self.girdle_heights(aba, states);
        let w = std::f64::consts::TAU * tune.rise_hz;
        let fy: [f64; 2] = std::array::from_fn(|k| {
            let gd = &self.girdles[k];
            let (_, v) = gd.mark.at(aba, states);
            let s = smoothstep(u[k]);
            let ds = if (0.0..1.0).contains(&u[k]) {
                6.0 * u[k] * (1.0 - u[k]) / tune.rise_s
            } else {
                0.0
            };
            let target = self.rise_from[k] + (gd.stand_m - self.rise_from[k]) * s;
            let rate = (gd.stand_m - self.rise_from[k]) * ds;
            gd.mass * (g + w * w * (target - heights[k]) + 2.0 * w * (rate - v.y)).max(0.0)
        });

        // Horizontal COM stabilization over the grounded paws' centroid.
        let grounded_paws: Vec<DVec3> = (0..4)
            .filter(|&l| aba.paw_forces[l].y > 0.02 * self.weight)
            .map(|l| paws[l].0)
            .collect();
        let n_ground = grounded_paws.len();
        let f_horiz_total = if n_ground >= 2 {
            let center = grounded_paws.iter().copied().sum::<DVec3>() / n_ground as f64;
            let err = DVec3::new(center.x - com.x, 0.0, center.z - com.z);
            let vel = DVec3::new(com_v.x, 0.0, com_v.z);
            let f = mass * (tune.horiz_center * err - tune.horiz_damp * vel);
            // Cap horizontal virtual force to friction cone (~0.45 BW) so paws don't slip.
            let max_h = 0.45 * self.weight;
            if f.length() > max_h {
                f.normalize() * max_h
            } else {
                f
            }
        } else {
            DVec3::ZERO
        };

        // Gentle per-girdle differential roll stabilization during rise.
        let girdle_roll_df = |link_idx: usize, max_share: f64| -> f64 {
            let r = body_roll(states[link_idx].1);
            let z = (states[link_idx].1 * DVec3::Z).normalize_or(DVec3::Z);
            let w = states[link_idx].3.dot(z);
            ((0.40 * r + 0.12 * w) * self.weight)
                .clamp(-max_share * self.weight, max_share * self.weight)
        };
        let roll_df_fore = girdle_roll_df(self.thorax, 0.15);
        let roll_df_hind = girdle_roll_df(self.pelvis, 0.15);

        for leg in 0..4 {
            let k_girdle = if self.legs[leg].fore { 0 } else { 1 };
            let is_left = leg == 0 || leg == 2;
            let roll_df = if k_girdle == 0 {
                roll_df_fore
            } else {
                roll_df_hind
            };
            let pair = if self.legs[leg].fore { [0, 1] } else { [2, 3] };
            let pair_grounded = pair
                .iter()
                .filter(|&&l| aba.paw_forces[l].y > 0.02 * self.weight)
                .count()
                .max(1);
            let is_grounded = aba.paw_forces[leg].y > 0.02 * self.weight;
            let push_y = if is_grounded {
                (fy[k_girdle] / pair_grounded as f64 + if is_left { roll_df } else { -roll_df })
                    .max(0.0)
            } else {
                0.0
            };
            let push_h = if is_grounded && n_ground > 0 {
                f_horiz_total / n_ground as f64
            } else {
                DVec3::ZERO
            };
            let push = DVec3::new(push_h.x, push_y, push_h.z);
            let s_ramp = smoothstep(u[k_girdle]);
            let p = paws[leg].0;
            for &(i, group, role) in &self.legs[leg].hinges {
                let l = &aba.tree.links[i];
                let s = mean_strength(group);
                let hold_k = tune.hold * s;
                let k = hold_k * (tune.gather_share + (1.0 - tune.gather_share) * s_ramp);
                let (at, rot, ..) = states[i];
                let axis = rot * l.axis;
                let tau = -axis.cross(p - at).dot(push);
                let gather_a = pose_angle(role, &tune.gather, self.stand[i]);
                let s_joint = if role == Role::Ankle {
                    smoothstep((u[k_girdle] * 1.5).min(1.0))
                } else {
                    s_ramp
                };
                let mut base = gather_a + (self.stand[i] - gather_a) * s_joint;
                if role == Role::Ankle && heights[1] < self.girdles[1].stand_m * 0.92 {
                    base -= 0.25 * s_joint;
                }
                // Do not clamp `base + tau / k` to `[l.lo, l.hi]`: as in `landing::Landing`,
                // `theta_eq` is a virtual spring target producing gravity-compensation torque `tau`
                // (capped by `Caps::Hill` in the plant); clamping chops off support torque near limits.
                let theta_eq = clamp_to_range(base, l.lo, l.hi) + (tau / k).clamp(-1.5, 1.5);
                aba.drives[i] = Drive::Law {
                    k,
                    c: k * tune.hold_damping_s,
                    theta_eq,
                    group: Some(group),
                };
            }
        }
    }

    fn drive_stance_hold(&self, aba: &mut Aba, states: &States) {
        let tune = self.tuning;
        let lumbar_s = mean_strength(Group::Lumbar);
        for i in 1..aba.n() {
            if aba.tree.is_sling(i) || self.groups[i].is_some() {
                continue;
            }
            let ax = match self.axial[i] {
                Some(a) => a,
                None => continue,
            };
            if ax == Axial::Tail {
                aba.drives[i] = Drive::Law {
                    k: 1.5,
                    c: 0.25,
                    theta_eq: self.stand[i],
                    group: None,
                };
                continue;
            }
            let k = tune.hold * lumbar_s;
            aba.drives[i] = Drive::Law {
                k,
                c: k * tune.hold_damping_s,
                theta_eq: self.stand[i],
                group: Some(axial_group(ax)),
            };
        }
        // Hold standing posture with gentle vertical + horizontal support damping so the cat stays still.
        let paws = self.paws(aba, states);
        let (mass, com, com_v) = centre_of_mass(aba, states);
        let grounded: Vec<DVec3> = (0..4)
            .filter(|&l| aba.paw_forces[l].y > 0.02 * self.weight)
            .map(|l| paws[l].0)
            .collect();
        let n_ground = grounded.len();
        let f_horiz = if n_ground >= 2 {
            let center = grounded.iter().copied().sum::<DVec3>() / n_ground as f64;
            let err = DVec3::new(center.x - com.x, 0.0, center.z - com.z);
            let vel = DVec3::new(com_v.x, 0.0, com_v.z);
            mass * (tune.horiz_center * err - tune.horiz_damp * vel)
        } else {
            DVec3::ZERO
        };

        let heights = self.girdle_heights(aba, states);
        let fy: [f64; 2] = std::array::from_fn(|k| {
            let gd = &self.girdles[k];
            let (_, v) = gd.mark.at(aba, states);
            gd.mass
                * (aba.settings.gravity + 28.0 * (gd.stand_m * 1.02 - heights[k]) - 12.0 * v.y)
                    .max(0.0)
        });

        for leg in 0..4 {
            let k_girdle = if self.legs[leg].fore { 0 } else { 1 };
            let push_y = fy[k_girdle] / 2.0;
            let push_h = if n_ground > 0 && aba.paw_forces[leg].y > 0.02 * self.weight {
                f_horiz / n_ground as f64
            } else {
                DVec3::ZERO
            };
            let push = DVec3::new(push_h.x, push_y, push_h.z);
            let p = paws[leg].0;
            for &(i, group, _) in &self.legs[leg].hinges {
                let l = &aba.tree.links[i];
                let k = tune.hold * mean_strength(group);
                let (at, rot, ..) = states[i];
                let axis = rot * l.axis;
                let tau = -axis.cross(p - at).dot(push);
                aba.drives[i] = Drive::Law {
                    k,
                    c: k * tune.hold_damping_s,
                    theta_eq: self.stand[i] + tau / k,
                    group: Some(group),
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::tumble_redirect;

    /// One direction per fall when `Gather` sends the roll the long way, with the momentum, and a redirect
    /// once a roll has really been carried over the back.
    #[test]
    fn tumble_redirect_needs_a_crossing() {
        let deg = f64::to_radians;
        // The in-game shove: `Gather` at −80°, rolling fast toward −180°, picks −1. Before the trunk
        // crosses, both girdles' short way is +1, but the roll keeps its direction.
        assert_eq!(
            tumble_redirect(-1.0, deg(-148.0), deg(-136.0), deg(-136.0)),
            None
        );
        // Past ±180° the short way agrees with −1 again.
        assert_eq!(
            tumble_redirect(-1.0, deg(154.0), deg(149.0), deg(-211.0)),
            None
        );
        // A shortest-way roll from +100° (−1) that momentum carried over the back to −150°: redirected.
        assert_eq!(
            tumble_redirect(-1.0, deg(-150.0), deg(-150.0), deg(210.0)),
            Some(1.0)
        );
        // Mirrored.
        assert_eq!(
            tumble_redirect(1.0, deg(150.0), deg(150.0), deg(-210.0)),
            Some(-1.0)
        );
        // Supine past 155° is the retry's (the stuck-supine flip), not the redirect's.
        assert_eq!(
            tumble_redirect(-1.0, deg(-170.0), deg(-170.0), deg(190.0)),
            None
        );
    }
}
