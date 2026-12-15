//! Course tour: `--scene tour-<stem>` saves four overview pictures of any course in `assets/courses`: a
//! high three-quarter view, two lower side views from opposite corners, and an eye-level view from just
//! behind the start looking along its heading.

use bevy::prelude::*;

use super::course::{CourseFile, courses_dir, list_courses, load_course};
use crate::capture::{AddCaptureScene, CaptureScene};

/// Vertical field of view the framing assumes (Bevy's default) and the picture's width over height.
const FRAME_FOV: f32 = std::f32::consts::FRAC_PI_4;
const FRAME_ASPECT: f32 = 1280.0 / 720.0;
/// Extra room around the course in the picture.
const FRAME_MARGIN: f32 = 1.15;
/// Height of the eye-level view, about a cat's eye.
const CAT_EYE_Y: f32 = 0.4;
/// How far behind the start the eye-level camera stands.
const BEHIND_START: f32 = 2.0;
/// Seconds between the frames the views are saved on (each view needs its own frame).
const VIEW_GAP: f32 = 0.2;

/// Directions from the course centre towards each overview camera (x, up, z), not yet normalised.
const HIGH_DIR: Vec3 = Vec3::new(1.0, 1.0, 1.0);
const SIDE_A_DIR: Vec3 = Vec3::new(1.0, 0.25, -1.0);
const SIDE_B_DIR: Vec3 = Vec3::new(-1.0, 0.25, 1.0);

pub(crate) struct TourPlugin;

impl Plugin for TourPlugin {
    fn build(&self, app: &mut App) {
        for stem in list_courses(&courses_dir()) {
            match load_course(&courses_dir().join(format!("{stem}.ron"))) {
                Ok(course) => {
                    app.add_capture_scene(tour_scene(&stem, &course));
                }
                Err(err) => warn!("no tour for course `{stem}`: {err}"),
            }
        }
    }
}

/// The corners of the box around the ground, the start and every course box.
fn bounds(course: &CourseFile) -> (Vec3, Vec3) {
    let mut min = course.start.at.min(Vec3::ZERO);
    let mut max = course.start.at.max(Vec3::ZERO);
    for block in course.blocks.iter().map(|b| b.block()) {
        min = min.min(block.center - block.size / 2.0);
        max = max.max(block.center + block.size / 2.0);
    }
    (min, max)
}

/// Where to put a camera so the box `min..max` fills the picture: the target is the box's centre and the
/// eye is out along `dir` (any length), as near as keeps all eight corners in view.
fn frame(min: Vec3, max: Vec3, dir: Vec3) -> (Vec3, Vec3) {
    let target = (min + max) / 2.0;
    let dir = dir.normalize();
    let forward = -dir;
    let right = forward.cross(Vec3::Y).normalize();
    let up = right.cross(forward);
    let tan_v = (FRAME_FOV / 2.0).tan();
    let tan_h = tan_v * FRAME_ASPECT;
    let half = (max - min) / 2.0;
    let mut fit = 0.0_f32;
    for corner in 0..8 {
        let sign = |bit: u32| if corner & bit == 0 { -1.0 } else { 1.0 };
        let p = half * Vec3::new(sign(1), sign(2), sign(4));
        let depth = p.dot(forward);
        fit = fit
            .max(p.dot(right).abs() / tan_h - depth)
            .max(p.dot(up).abs() / tan_v - depth);
    }
    (target + dir * fit * FRAME_MARGIN, target)
}

/// The scene `tour-<stem>` with its four views.
fn tour_scene(stem: &str, course: &CourseFile) -> CaptureScene {
    let (min, max) = bounds(course);
    let (high_eye, high_target) = frame(min, max, HIGH_DIR);
    let (a_eye, a_target) = frame(min, max, SIDE_A_DIR);
    let (b_eye, b_target) = frame(min, max, SIDE_B_DIR);

    let heading = Quat::from_rotation_y(course.start.heading);
    let forward = heading * Vec3::NEG_Z;
    let ground = Vec3::new(course.start.at.x, CAT_EYE_Y, course.start.at.z);
    let eye = ground - forward * BEHIND_START;
    let look = ground + forward * 10.0;

    CaptureScene::new(format!("tour-{stem}"), Vec::new())
        .on_course(stem)
        .with_views(vec![
            (VIEW_GAP, high_eye, high_target, "high"),
            (2.0 * VIEW_GAP, a_eye, a_target, "side-a"),
            (3.0 * VIEW_GAP, b_eye, b_target, "side-b"),
            (4.0 * VIEW_GAP, eye, look, "eye"),
        ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the fog ends (`add_camera_fog` in `world/mod.rs`); a camera must stay within it.
    const FOG_END: f32 = 140.0;

    #[test]
    fn eye_is_outside_and_above_and_target_inside() {
        let (min, max) = (Vec3::new(-5.0, 0.0, -20.0), Vec3::new(8.0, 3.0, 4.0));
        let (eye, target) = frame(min, max, HIGH_DIR);
        assert!(eye.y > max.y, "eye {eye} is not above the bounds");
        assert!(
            eye.x > max.x || eye.x < min.x || eye.z > max.z || eye.z < min.z,
            "eye {eye} is not outside the bounds"
        );
        assert!(target.cmpge(min).all() && target.cmple(max).all());
    }

    #[test]
    fn every_course_tour_stays_in_fog_range() {
        let stems = list_courses(&courses_dir());
        assert!(!stems.is_empty());
        for stem in stems {
            let course = load_course(&courses_dir().join(format!("{stem}.ron"))).unwrap();
            let scene = tour_scene(&stem, &course);
            scene.validate().unwrap();
            assert_eq!(scene.views.len(), 4);
            let (min, max) = bounds(&course);
            for view in &scene.views {
                assert!(
                    view.eye.distance((min + max) / 2.0) < FOG_END,
                    "{stem}: {} is beyond the fog",
                    view.name
                );
            }
        }
    }
}
