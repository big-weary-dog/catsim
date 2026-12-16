//! Proportion checks: bone ratios and the standing pose, from the settled stand before `a-walk` moves.

use super::checks;

checks! {
    bone_ratio_brachial: "bone_ratio_brachial" in &["a-walk"], at Capture;
    bone_ratio_crural: "bone_ratio_crural" in &["a-walk"], at Capture;
    #[ignore = "baseline 1.20 (a-walk), target 1.3-1.45: the reference disagrees with itself, its rig \
        lengths (hind 25.4 cm, fore 30.6 cm) against DayJayne2007's band; the band or the lengths \
        needs fixing"]
    bone_ratio_hind_fore: "bone_ratio_hind_fore" in &["a-walk"], at Capture;
    humerus_over_shoulder_hip: "humerus_over_shoulder_hip" in &["a-walk"], at Capture;
    femur_over_shoulder_hip: "femur_over_shoulder_hip" in &["a-walk"], at Capture;
    stance_withers_height: "stance_withers_height" in &["a-walk"], at Capture;
    stance_hip_height: "stance_hip_height" in &["a-walk"], at Capture;
    stance_shoulder_joint_height: "stance_shoulder_joint_height" in &["a-walk"], at Capture;
    stance_elbow_deg: "stance_elbow_deg" in &["a-walk"], at Capture;
    stance_carpus_deg: "stance_carpus_deg" in &["a-walk"], at Capture;
    stance_stifle_deg: "stance_stifle_deg" in &["a-walk"], at Capture;
    stance_hock_deg: "stance_hock_deg" in &["a-walk"], at Capture;
    stance_humerus_seg_deg: "stance_humerus_seg_deg" in &["a-walk"], at Capture;
    stance_femur_seg_deg: "stance_femur_seg_deg" in &["a-walk"], at Capture;
    stance_scapula_tilt_deg: "stance_scapula_tilt_deg" in &["a-walk"], at Capture;
}
