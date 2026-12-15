//! Body checks: the pelvis on the physics body, no hover, and root and pelvis continuity (render
//! `Rate::Split` against physics, as in play).

use super::{ALL, checks};

checks! {
    #[ignore = "baseline 0.5374 m (worst, a-drop-05; 15 scenes fail), target 0-0.03 m"]
    inv_pelvis_body_offset: "inv_pelvis_body_offset" in ALL, at Capture;
    #[ignore = "baseline 0.2029 m (worst, a-charge; 5 scenes fail), target at most 0.01 m"]
    inv_no_hover: "inv_no_hover" in ALL, at Capture;
    #[ignore = "baseline 0.0662 m (worst, a-drop-10; 11 scenes fail), target at most 0.01 m"]
    inv_root_continuity: "inv_root_continuity" in ALL, at Split;
    #[ignore = "baseline 0.1764 m (worst, a-drop-10; 12 scenes fail), target at most 0.01 m"]
    inv_pelvis_continuity: "inv_pelvis_continuity" in ALL, at Split;
}
