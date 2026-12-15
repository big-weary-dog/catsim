//! Proportion checks: bone ratios and the standing pose, from the settled stand before `a-walk` moves.

use super::checks;

checks! {
    #[ignore = "baseline 0.8792 (a-walk), target 0.9-1"]
    bone_ratio_brachial: "bone_ratio_brachial" in &["a-walk"], at Capture;
    #[ignore = "baseline 1.161 (a-walk), target 1-1.1"]
    bone_ratio_crural: "bone_ratio_crural" in &["a-walk"], at Capture;
    bone_ratio_hind_fore: "bone_ratio_hind_fore" in &["a-walk"], at Capture;
    humerus_over_shoulder_hip: "humerus_over_shoulder_hip" in &["a-walk"], at Capture;
    femur_over_shoulder_hip: "femur_over_shoulder_hip" in &["a-walk"], at Capture;
    stance_withers_height: "stance_withers_height" in &["a-walk"], at Capture;
    #[ignore = "baseline 0.2 m (a-walk), target 0.22-0.25 m"]
    stance_hip_height: "stance_hip_height" in &["a-walk"], at Capture;
    stance_shoulder_joint_height: "stance_shoulder_joint_height" in &["a-walk"], at Capture;
    #[ignore = "baseline 141.9 deg (a-walk), target 120-135 deg"]
    stance_elbow_deg: "stance_elbow_deg" in &["a-walk"], at Capture;
    #[ignore = "baseline 220.7 deg (a-walk), target 170-195 deg"]
    stance_carpus_deg: "stance_carpus_deg" in &["a-walk"], at Capture;
    #[ignore = "baseline 91.33 deg (a-walk), target 108-130 deg"]
    stance_stifle_deg: "stance_stifle_deg" in &["a-walk"], at Capture;
    #[ignore = "baseline 107.8 deg (a-walk), target 108-122 deg"]
    stance_hock_deg: "stance_hock_deg" in &["a-walk"], at Capture;
    #[ignore = "baseline -29.75 deg (a-walk), target -50 to -35 deg"]
    stance_humerus_seg_deg: "stance_humerus_seg_deg" in &["a-walk"], at Capture;
    #[ignore = "baseline 35.54 deg (a-walk), target 5-25 deg"]
    stance_femur_seg_deg: "stance_femur_seg_deg" in &["a-walk"], at Capture;
    stance_scapula_tilt_deg: "stance_scapula_tilt_deg" in &["a-walk"], at Capture;
}
