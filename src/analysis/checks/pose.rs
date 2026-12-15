//! Pose checks: paw contact, slip, penetration, pose continuity at hand-overs and range of motion.

use super::{ALL, checks};

checks! {
    #[ignore = "baseline 1.008 m (worst, a-drop-10; 3 scenes fail), target -0.005 to 0.01 m"]
    inv_paw_planted: "inv_paw_planted" in ALL, at Capture;
    inv_slip: "inv_slip" in ALL, at Capture;
    #[ignore = "baseline 0.005 m (a-walk), target 0-0.003 m"]
    foot_slip_stance: "foot_slip_stance" in &["a-walk"], at Capture;
    #[ignore = "baseline 0.25 m (worst, a-drop-10; 6 scenes fail), target 0-0.005 m"]
    inv_paw_below: "inv_paw_below" in ALL, at Capture;
    #[ignore = "baseline 0.25 m (worst, a-drop-10; 3 scenes fail), target 0 m"]
    inv_trunk_below: "inv_trunk_below" in ALL, at Capture;
    #[ignore = "baseline 20525 deg/s (worst, a-righting; 15 scenes fail), target 0-1200 deg/s"]
    inv_pose_continuity: "inv_pose_continuity" in ALL, at Capture;
    #[ignore = "baseline 195.9 deg (worst, a-camera-walls; 15 scenes fail), target 0 deg"]
    rom_all_joints: "rom_all_joints" in ALL, at Capture;
}
