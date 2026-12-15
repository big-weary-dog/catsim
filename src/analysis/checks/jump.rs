//! Jump checks: take-off, landing and righting.

use super::checks;

/// The jumps.
const JUMPS: &[&str] = &["a-charge", "a-jump-ledge", "a-jump-long"];
/// The landings.
const LANDINGS: &[&str] = &["a-jump-long", "a-drop-05", "a-drop-10"];

checks! {
    #[ignore = "baseline 6.175 m/s (worst, a-jump-long; 3 scenes fail), target 2.9-4.1 m/s"]
    jump_takeoff_speed: "jump_takeoff_speed" in JUMPS, at Capture;
    #[ignore = "baseline 0 s (worst, a-charge; 3 scenes fail), target 0.1-0.2 s"]
    jump_launch_duration: "jump_launch_duration" in JUMPS, at Capture;
    #[ignore = "baseline 14.34 m/s^2 (worst, a-charge; 3 scenes fail), target 9.3-10.3 m/s^2"]
    jump_gravity: "jump_gravity" in JUMPS, at Capture;
    #[ignore = "baseline -0.1167 s (worst, a-jump-long; 3 scenes fail), target 0.015-0.08 s"]
    landing_fore_first: "landing_fore_first" in LANDINGS, at Capture;
    #[ignore = "baseline 0.3 s (worst, a-jump-long; 3 scenes fail), target 0.035-0.06 s"]
    landing_fore_buffer: "landing_fore_buffer" in LANDINGS, at Capture;
    righting_front_before_rear: "righting_front_before_rear" in &["a-righting"], at Capture;
    righting_total: "righting_total" in &["a-righting"], at Capture;
}
