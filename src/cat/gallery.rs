//! The cat gallery: one headless photo set of the settled cat, so every look task shows it the same way.
//! `cargo run -- --scene cat-gallery --out <dir>` saves a turntable of eight views at 45 degree steps
//! (`turn-000` .. `turn-315`, `turn-000` from the front) plus `face`, `paws` and `top`, and the
//! proportions page `cat-proportions.png` (`analysis::sheet`).
//! Later scenes (a coat, a named cat) reuse `gallery_views`.

use bevy::prelude::*;

use super::CAT_SPAWN;
use crate::capture::{self, AddCaptureScene, CaptureScene};

/// Name of the gallery scene.
const GALLERY: &str = "cat-gallery";

/// The settled cat's body centre in world space: it drops from `CAT_SPAWN` onto the ground.
pub(crate) const CAT_CENTRE: Vec3 = Vec3::new(CAT_SPAWN.x, 0.17, CAT_SPAWN.z);

/// Seconds the cat rests before the first view, and between views (each view gets its own frame).
const SETTLE: f32 = 0.5;
const VIEW_GAP: f32 = 0.1;
/// Turntable: step between views, and the close framing.
const TURN_STEP_DEG: u32 = 45;
const TURN_RADIUS: f32 = 0.7;
const TURN_HEIGHT: f32 = 0.15;

/// A camera eye on a circle round `target`: `angle_deg` about +Y from the cat's front (-Z) towards its
/// left (-X), `radius` away horizontally and `height` above `target`.
pub(crate) fn orbit_eye(target: Vec3, angle_deg: f32, radius: f32, height: f32) -> Vec3 {
    let a = angle_deg.to_radians();
    target + Vec3::new(-a.sin() * radius, height, -a.cos() * radius)
}

/// The gallery's camera views as `(at, eye, target, name)` for `CaptureScene::with_views`, for a cat
/// resting at `CAT_CENTRE`: the turntable, then `face`, `paws` and `top`.
pub(crate) fn gallery_views() -> Vec<(f32, Vec3, Vec3, String)> {
    let mut views: Vec<(Vec3, Vec3, String)> = (0..360 / TURN_STEP_DEG)
        .map(|i| {
            let deg = i * TURN_STEP_DEG;
            let eye = orbit_eye(CAT_CENTRE, deg as f32, TURN_RADIUS, TURN_HEIGHT);
            (eye, CAT_CENTRE, format!("turn-{deg:03}"))
        })
        .collect();
    let head = CAT_CENTRE + Vec3::new(0.0, 0.1, -0.1);
    views.push((orbit_eye(head, 0.0, 0.45, 0.0), head, "face".into()));
    let paws = Vec3::new(CAT_CENTRE.x, 0.03, CAT_CENTRE.z);
    views.push((orbit_eye(paws, 35.0, 0.5, 0.12), paws, "paws".into()));
    // Straight above would make the up vector degenerate, so lean the eye slightly back.
    views.push((
        CAT_CENTRE + Vec3::new(0.0, 0.8, 0.02),
        CAT_CENTRE,
        "top".into(),
    ));
    views
        .into_iter()
        .enumerate()
        .map(|(i, (eye, target, name))| (SETTLE + i as f32 * VIEW_GAP, eye, target, name))
        .collect()
}

/// The photos show the mesh alone, without the body outline other modules draw.
fn hide_gizmos(mut store: ResMut<GizmoConfigStore>) {
    if capture::running(GALLERY) {
        store.config_mut::<DefaultGizmoConfigGroup>().0.enabled = false;
    }
}

pub(super) struct GalleryPlugin;

impl Plugin for GalleryPlugin {
    fn build(&self, app: &mut App) {
        let views = gallery_views();
        let views = views
            .iter()
            .map(|(at, eye, target, name)| (*at, *eye, *target, name.as_str()))
            .collect();
        app.add_systems(Startup, hide_gizmos)
            .add_capture_scene(CaptureScene::new(GALLERY, vec![]).with_views(views));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_eye_goes_round_the_target() {
        let t = Vec3::new(1.0, 0.2, 2.0);
        let near = |a: Vec3, b: Vec3| a.distance(b) < 1e-5;
        assert!(near(
            orbit_eye(t, 0.0, 2.0, 0.5),
            t + Vec3::new(0.0, 0.5, -2.0)
        ));
        // 90 degrees is the cat's left, -X.
        assert!(near(
            orbit_eye(t, 90.0, 2.0, 0.5),
            t + Vec3::new(-2.0, 0.5, 0.0)
        ));
        assert!(near(
            orbit_eye(t, 180.0, 2.0, 0.5),
            t + Vec3::new(0.0, 0.5, 2.0)
        ));
        let eye = orbit_eye(t, 135.0, 2.0, 0.5);
        assert!((Vec2::new(eye.x - t.x, eye.z - t.z).length() - 2.0).abs() < 1e-5);
    }

    #[test]
    fn views_are_valid_and_named() {
        let views = gallery_views();
        let names: Vec<&str> = views.iter().map(|v| v.3.as_str()).collect();
        assert_eq!(names.len(), 11);
        assert_eq!(names[0], "turn-000");
        assert_eq!(names[7], "turn-315");
        assert_eq!(&names[8..], ["face", "paws", "top"]);
        assert!(views[0].0 >= SETTLE);
        let borrowed = views
            .iter()
            .map(|(at, eye, target, name)| (*at, *eye, *target, name.as_str()))
            .collect();
        CaptureScene::new(GALLERY, vec![])
            .with_views(borrowed)
            .validate()
            .unwrap();
    }
}
