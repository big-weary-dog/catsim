//! Gait checks: walk, trot, gallop and prowl numbers from their lane runs, the walk's joint curves,
//! and lean and lateral bend (turning).

use super::{ALL, Rate, checks, opts, scored};
use crate::analysis::metrics::{Gait, Status, by_kind, gait_state, gait_window, label_gaits};
use crate::analysis::run::cached;
use crate::telemetry::RecordKind;

/// The turning circles.
const TURNS: &[&str] = &["a-turn-walk", "a-turn-trot", "a-turn-gallop"];

checks! {
    #[ignore = "baseline 0.3146 m (a-walk), target 0.4-0.49 m"]
    walk_stride_length_at_0_6: "walk_stride_length_at_0.6" in &["a-walk"], at Capture;
    #[ignore = "baseline 1.907 Hz (a-walk), target 1.2-1.6 Hz"]
    walk_frequency_at_0_6: "walk_frequency_at_0.6" in &["a-walk"], at Capture;
    #[ignore = "baseline 0.1635 s (a-walk), target 0.2-0.4 s"]
    walk_swing_s: "walk_swing_s" in &["a-walk"], at Capture;
    walk_duty_hind: "walk_duty_hind" in &["a-walk"], at Capture;
    #[ignore = "baseline -0.012 (a-walk), target 0-0.08"]
    walk_duty_fore_minus_hind: "walk_duty_fore_minus_hind" in &["a-walk"], at Capture;
    walk_lf_phase: "walk_LF_phase" in &["a-walk"], at Capture;
    walk_rh_phase: "walk_RH_phase" in &["a-walk"], at Capture;
    #[ignore = "baseline 0.075 m (a-walk), target 0.02-0.05 m"]
    walk_step_width: "walk_step_width" in &["a-walk"], at Capture;
    #[ignore = "baseline -0.1472 (a-walk), target -0.05 to 0.15"]
    walk_register: "walk_register" in &["a-walk"], at Capture;
    walk_paw_clearance: "walk_paw_clearance" in &["a-walk"], at Capture;
    walk_com_bob_pp: "walk_com_bob_pp" in &["a-walk"], at Capture;
    walk_shoulder_bob_pp: "walk_shoulder_bob_pp" in &["a-walk"], at Capture;
    walk_head_vertical_pp: "walk_head_vertical_pp" in &["a-walk"], at Capture;
    #[ignore = "baseline 0 deg (a-walk), target 1-5 deg"]
    walk_head_pitch_pp: "walk_head_pitch_pp" in &["a-walk"], at Capture;
    #[ignore = "baseline 9.984 deg (a-walk), target 0-5 deg"]
    walk_spine_pitch_pp: "walk_spine_pitch_pp" in &["a-walk"], at Capture;
    #[ignore = "baseline 54.98 deg (a-walk), target 0-10 deg"]
    curve_walk_hip: "curve_walk_hip" in &["a-walk"], at Capture;
    #[ignore = "baseline 49.72 deg (a-walk), target 0-10 deg"]
    curve_walk_stifle: "curve_walk_stifle" in &["a-walk"], at Capture;
    #[ignore = "baseline 34 deg (a-walk), target 0-10 deg"]
    curve_walk_hock: "curve_walk_hock" in &["a-walk"], at Capture;
    #[ignore = "baseline 76.62 deg (a-walk), target 0-10 deg"]
    curve_walk_mtp: "curve_walk_mtp" in &["a-walk"], at Capture;
    #[ignore = "baseline 14.7 deg (a-walk; was passing), target 0-10 deg, until gait-engine: the shoulder \
        peaks at swing start where the reference dips; poses tuned for the old skeleton"]
    curve_walk_shoulder: "curve_walk_shoulder" in &["a-walk"], at Capture;
    #[ignore = "baseline 25.94 deg (a-walk), target 0-10 deg"]
    curve_walk_elbow: "curve_walk_elbow" in &["a-walk"], at Capture;
    #[ignore = "baseline 29.43 deg (a-walk), target 0-10 deg"]
    curve_walk_carpus: "curve_walk_carpus" in &["a-walk"], at Capture;
    trot_duty: "trot_duty" in &["a-trot"], at Capture;
    trot_diagonal_sync: "trot_diagonal_sync" in &["a-trot"], at Capture;
    #[ignore = "baseline 3.284 Hz (a-trot), target 2.2-2.9 Hz"]
    trot_frequency: "trot_frequency" in &["a-trot"], at Capture;
    #[ignore = "baseline 4.352 Hz (a-gallop), target 2.5-4 Hz"]
    gallop_frequency: "gallop_frequency" in &["a-gallop"], at Capture;
    gallop_duty: "gallop_duty" in &["a-gallop"], at Capture;
    gallop_hind_sep: "gallop_hind_sep" in &["a-gallop"], at Capture;
    #[ignore = "baseline 0.0781 (a-gallop), target 0.18-0.3"]
    gallop_fore_sep: "gallop_fore_sep" in &["a-gallop"], at Capture;
    #[ignore = "baseline 0.0397 m (a-gallop), target 0.04-0.08 m"]
    gallop_com_bob_pp: "gallop_com_bob_pp" in &["a-gallop"], at Capture;
    #[ignore = "baseline 49.59 deg (a-gallop), target 20-45 deg"]
    gallop_spine_pitch_pp: "gallop_spine_pitch_pp" in &["a-gallop"], at Capture;
    crouch_hip_height_ratio: "crouch_hip_height_ratio" in &["a-prowl"], at Capture;
    crouch_stride_scale: "crouch_stride_scale" in &["a-prowl"], at Capture;
    #[ignore = "baseline 0.6 m/s (a-prowl), target 0.05-0.3 m/s"]
    stalk_speed: "stalk_speed" in &["a-prowl"], at Capture;
    #[ignore = "baseline 15.29 deg (worst, a-turn-gallop; 2 scenes fail), target 0-5 deg"]
    turn_lean: "turn_lean" in TURNS, at Capture;
    #[ignore = "baseline 6.667 deg (worst, a-turn-walk; 3 scenes fail), target 0-5 deg"]
    spine_lateral_per_joint: "spine_lateral_per_joint" in TURNS, at Capture;
    #[ignore = "baseline 42.15 deg (worst, a-turn-gallop; 2 scenes fail), target 0-25 deg"]
    inv_lean: "inv_lean" in ALL, at Capture;
    #[ignore = "baseline 6.667 deg (worst, a-walk; 15 scenes fail), target 0-5 deg"]
    inv_bend: "inv_bend" in ALL, at Capture;
}

/// `label_gaits` names each lane run's strides (`gait_window`) as that run's gait. The window's first
/// stride is left out: it still holds the start from the placed stand, where all four paws land together.
#[test]
fn steady_lane_strides_label_as_their_gait() {
    for (scene, want) in [
        ("a-walk", Gait::Walk),
        ("a-trot", Gait::Trot),
        ("a-gallop", Gait::Gallop),
        ("a-prowl", Gait::Walk),
    ] {
        let t = cached(scene, opts(scene, Rate::Capture));
        let frames = by_kind(t, RecordKind::Frame);
        let state = gait_state(scene).expect("a lane run");
        let labels = label_gaits(&gait_window(&frames, state));
        assert!(labels.len() >= 3, "{scene}: {} strides", labels.len());
        let wrong: Vec<_> = labels[1..]
            .iter()
            .filter(|l| l.gait != Some(want))
            .collect();
        assert!(wrong.is_empty(), "{scene}: {wrong:?}");
    }
}

/// `a-gallop` runs at 5 m/s, outside Afelt & Kasicki's 2.0-2.6 m/s span for `gallop_duty`: it must
/// report `"outside sourced speed span"` with the measured value, distinct from pass.
#[test]
fn gallop_duty_reports_outside_sourced_speed_span_at_5_mps() {
    let m = scored("a-gallop", Rate::Capture)
        .iter()
        .find(|m| m.id == "gallop_duty")
        .expect("a-gallop measures gallop_duty");
    assert_eq!(m.status, Status::OutsideSourcedSpeedSpan);
    assert!(!m.pass);
    assert!(m.value.is_finite());
    assert_eq!((m.min, m.max), (0.29, 0.44));
}
