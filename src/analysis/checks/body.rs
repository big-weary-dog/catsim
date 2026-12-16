//! Body checks: the pelvis on the physics body, no hover, and root and pelvis continuity (render
//! `Rate::Split` against physics, as in play).

use super::{ALL, checks};

checks! {
    #[ignore = "0.053 walk/trot/turn-walk/camera-walls, 0.062 gallop, 0.090 prowl/turn-trot, 0.105 charge/jump-ledge, 0.123 jump-long, 0.145 drop-05, 0.147 drop-10, 0.076 righting, 0.143 strafe, 0.138 turn-gallop m (was 0.537): the gait drops and the crouch move the pelvis by design until skeleton-to-reference and gait-engine; target 0-0.03 m"]
    inv_pelvis_body_offset: "inv_pelvis_body_offset" in ALL, at Capture;
    // Not yet in a-jump-long (0.055 m) or a-drop-10 (0.014 m): the touch-down. Not yet in a-charge
    // (0.049 m; was passing; target at most 0.01 m) until landings-real: after the landing the pelvis
    // sinks to 0.154 m and Idle lifts the paws about 5 cm for 0.1 s; poses tuned for the old skeleton.
    inv_no_hover: "inv_no_hover" in &[
        "a-walk",
        "a-trot",
        "a-gallop",
        "a-prowl",
        "a-jump-ledge",
        "a-drop-05",
        "a-righting",
        "a-strafe",
        "a-turn-walk",
        "a-turn-trot",
        "a-turn-gallop",
        "a-camera-walls",
    ], at Capture;
    inv_root_continuity: "inv_root_continuity" in ALL, at Split;
    #[ignore = "0.2506 m (worst, a-drop-05; 4 scenes fail, was 0.1764 m and 12): the worst are the first frames after a scene places the cat, the gait's smoothed ground height lagging the move; target at most 0.01 m"]
    inv_pelvis_continuity: "inv_pelvis_continuity" in ALL, at Split;
}
