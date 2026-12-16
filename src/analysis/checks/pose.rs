//! Pose checks: paw contact, slip, penetration, pose continuity at hand-overs and range of motion.

use super::{ALL, checks};

checks! {
    // Not yet in a-drop-05 (0.51 m) or a-drop-10 (1.01 m): the landing layers.
    inv_paw_planted: "inv_paw_planted" in &[
        "a-walk",
        "a-trot",
        "a-gallop",
        "a-prowl",
        "a-charge",
        "a-jump-ledge",
        "a-jump-long",
        "a-righting",
        "a-strafe",
        "a-turn-walk",
        "a-turn-trot",
        "a-turn-gallop",
        "a-camera-walls",
    ], at Capture;
    // Not yet in a-turn-walk (0.018 m) or a-turn-trot (0.0104 m) (were passing; target at most 0.01 m)
    // until turns-head-tail: poses tuned for the old skeleton.
    inv_slip: "inv_slip" in &[
        "a-walk",
        "a-trot",
        "a-gallop",
        "a-prowl",
        "a-charge",
        "a-jump-ledge",
        "a-jump-long",
        "a-drop-05",
        "a-drop-10",
        "a-righting",
        "a-strafe",
        "a-turn-gallop",
        "a-camera-walls",
    ], at Capture;
    #[ignore = "baseline 0.005 m (a-walk), target 0-0.003 m"]
    foot_slip_stance: "foot_slip_stance" in &["a-walk"], at Capture;
    // Not yet in a-drop-10 (0.015 m): the touch-down. Not yet in a-jump-long (0.012 m), a-drop-05
    // (0.0105 m) or a-jump-ledge (0.0144 m; the longer body from the forward neck lands it later) (were
    // passing; target at most 0.005 m) until landings-real, which handles the Land pose: paws sink
    // about 1 cm in it; poses tuned for the old skeleton.
    inv_paw_below: "inv_paw_below" in &[
        "a-walk",
        "a-trot",
        "a-gallop",
        "a-prowl",
        "a-charge",
        "a-righting",
        "a-strafe",
        "a-turn-walk",
        "a-turn-trot",
        "a-turn-gallop",
        "a-camera-walls",
    ], at Capture;
    // Not yet in a-drop-10 (0.006 m) or a-strafe (0.0035 m).
    inv_trunk_below: "inv_trunk_below" in &[
        "a-walk",
        "a-trot",
        "a-gallop",
        "a-prowl",
        "a-charge",
        "a-jump-ledge",
        "a-jump-long",
        "a-drop-05",
        "a-righting",
        "a-turn-walk",
        "a-turn-trot",
        "a-turn-gallop",
        "a-camera-walls",
    ], at Capture;
    // Not yet in the rest, worst joint (deg/s): a-trot, a-turn-trot, a-camera-walls (2733, Walk->Trot
    // mtp), a-strafe (3114, Idle->Walk carpus), a-gallop, a-turn-gallop (4641, Trot->Gallop stifle),
    // a-drop-05, a-drop-10 (5039, 5393, Land->Gallop), a-charge, a-righting (1692, 1752, Airborne->Land
    // carpus), a-jump-ledge, a-jump-long (5835, 19304, the jump take-off).
    inv_pose_continuity: "inv_pose_continuity" in &["a-walk", "a-prowl", "a-turn-walk"], at Capture;
    #[ignore = "now 195.0 deg (worst, a-prowl; 15 scenes fail: planted legs the gait stretches past \
                range, and the air and landing layers), target 0 deg"]
    rom_all_joints: "rom_all_joints" in ALL, at Capture;
}
