//! Pose checks: paw contact, slip, penetration, pose continuity at hand-overs and range of motion.

use super::{ALL, checks};

/// The scenes the cat spends on its feet, where the pose solve owns every paw: the gaits, turns, the
/// strafe and the camera pass.
const ON_FOOT: &[&str] = &[
    "a-walk",
    "a-trot",
    "a-gallop",
    "a-prowl",
    "a-strafe",
    "a-turn-walk",
    "a-turn-trot",
    "a-turn-gallop",
    "a-camera-walls",
];

checks! {
    // Not yet in a-charge (0.21 m), a-drop-05 (0.51 m), a-drop-10 (1.01 m): the air and landing layers.
    inv_paw_planted: "inv_paw_planted" in &[
        "a-walk",
        "a-trot",
        "a-gallop",
        "a-prowl",
        "a-jump-ledge",
        "a-jump-long",
        "a-righting",
        "a-strafe",
        "a-turn-walk",
        "a-turn-trot",
        "a-turn-gallop",
        "a-camera-walls",
    ], at Capture;
    inv_slip: "inv_slip" in ALL, at Capture;
    #[ignore = "baseline 0.005 m (a-walk), target 0-0.003 m"]
    foot_slip_stance: "foot_slip_stance" in &["a-walk"], at Capture;
    // Not yet in a-charge, the jumps, the drops or a-righting (worst 0.25 m, a-drop-10): the air and
    // landing layers.
    inv_paw_below: "inv_paw_below" in ON_FOOT, at Capture;
    // Not yet in a-drop-05 (0.10 m), a-drop-10 (0.25 m) or a-strafe (0.0035 m).
    inv_trunk_below: "inv_trunk_below" in &[
        "a-walk",
        "a-trot",
        "a-gallop",
        "a-prowl",
        "a-charge",
        "a-jump-ledge",
        "a-jump-long",
        "a-righting",
        "a-turn-walk",
        "a-turn-trot",
        "a-turn-gallop",
        "a-camera-walls",
    ], at Capture;
    #[ignore = "now 20526 deg/s (worst, a-righting; 15 scenes fail), target 0-1200 deg/s"]
    inv_pose_continuity: "inv_pose_continuity" in ALL, at Capture;
    #[ignore = "now 194.6 deg (worst, a-gallop; 15 scenes fail: planted legs the gait stretches past \
                range, and the air and landing layers after the solve), target 0 deg"]
    rom_all_joints: "rom_all_joints" in ALL, at Capture;
}
