//! Camera checks: eye and turn continuity (render `Rate::Split` against physics, as in play), and a
//! straight stick keeping a straight path.

use super::{ALL, checks};

/// The scenes with a long enough stretch of one held stick.
const STRAIGHT: &[&str] = &["a-strafe"];

checks! {
    inv_camera_eye: "inv_camera_eye" in ALL, at Split;
    inv_camera_turn: "inv_camera_turn" in ALL, at Split;
    inv_strafe_drift: "inv_strafe_drift" in STRAIGHT, at Capture;
}
