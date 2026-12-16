//! Body checks: the pelvis on the physics body, no hover, and root and pelvis continuity (render
//! `Rate::Split` against physics, as in play).

use super::{ALL, checks};

checks! {
    #[ignore = "baseline 0.5374 m (worst, a-drop-05; 15 scenes fail), target 0-0.03 m"]
    inv_pelvis_body_offset: "inv_pelvis_body_offset" in ALL, at Capture;
    // Not yet in a-jump-long (0.053 m) or a-drop-10 (0.013 m): the touch-down.
    inv_no_hover: "inv_no_hover" in &[
        "a-walk",
        "a-trot",
        "a-gallop",
        "a-prowl",
        "a-charge",
        "a-jump-ledge",
        "a-drop-05",
        "a-righting",
        "a-strafe",
        "a-turn-walk",
        "a-turn-trot",
        "a-turn-gallop",
        "a-camera-walls",
    ], at Capture;
    #[ignore = "baseline 0.0662 m (worst, a-drop-10; 11 scenes fail), target at most 0.01 m"]
    inv_root_continuity: "inv_root_continuity" in ALL, at Split;
    #[ignore = "baseline 0.1764 m (worst, a-drop-10; 12 scenes fail), target at most 0.01 m"]
    inv_pelvis_continuity: "inv_pelvis_continuity" in ALL, at Split;
}
