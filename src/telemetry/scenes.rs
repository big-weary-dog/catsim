//! The measuring scenes, all on the `lab` course (`assets/courses/lab.ron`), named `a-*`. Run them with
//! `--telemetry` for their numbers; each also saves up to three side-on frames.
//!
//! Side-on scenes keep one camera direction (looking along -Z, so stick +x is world +X) and move the
//! camera along with the cat at each view, close enough that the cat fills about a third of the frame
//! height. The view spots are where the cat is at that moment in today's motion; a change in speed or
//! timing moves the cat in the frame, not out of the measurement.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy::prelude::*;

use crate::capture::{CaptureScene, ScriptedInput};

/// The course every scene here runs on.
pub const LAB: &str = "lab";

/// Seconds every gait scene stands still before moving.
const SETTLE_S: f32 = 1.0;
/// How far in front of the cat the side-on camera stands, m.
const SIDE_M: f32 = 0.9;
/// How far the camera stands above the point it looks at, m.
const EYE_RISE_M: f32 = 0.06;
/// Height of a standing cat's middle (between paws and head), m.
const STAND_Y: f32 = 0.165;
/// Stick deflection for a 0.6 m/s walk: walk speed (0.9 m/s) scales with deflection up to 0.5.
const WALK_STICK: f32 = 0.6 / 0.9 * 0.5;
/// Steps per second of a scripted turn's stick.
const TURN_INPUT_HZ: f32 = 20.0;
/// The gait lane: z of its centre line and where runs start along x.
const LANE_Z: f32 = 0.0;
const LANE_START_X: f32 = -25.0;
/// Heading that faces +X (screen right for the side-on camera).
const FACE_X: f32 = -FRAC_PI_2;

/// A side-on view at `at` seconds of the cat whose middle is at `(x, y, z)`.
fn side(at: f32, x: f32, y: f32, z: f32, name: &str) -> (f32, Vec3, Vec3, &str) {
    let cat = Vec3::new(x, y, z);
    (at, cat + Vec3::new(0.0, EYE_RISE_M, SIDE_M), cat, name)
}

/// A side-on scene: the camera starts at the first view's spot, so the stick's frame never turns.
fn side_on(
    name: &str,
    start: Vec3,
    heading: f32,
    views: Vec<(f32, Vec3, Vec3, &str)>,
) -> CaptureScene {
    let (_, eye, target, _) = views[0];
    CaptureScene::new(name, vec![])
        .on_course(LAB)
        .starting_at(start, heading)
        .with_camera(eye, target)
        .with_views(views)
}

/// A straight run along the gait lane: settle, then hold `input` from `SETTLE_S`.
fn gait(name: &str, input: ScriptedInput, views: [(f32, f32); 3]) -> CaptureScene {
    let names = ["early", "mid", "late"];
    side_on(
        name,
        Vec3::new(LANE_START_X, 0.3, LANE_Z),
        FACE_X,
        views
            .iter()
            .zip(names)
            .map(|((at, x), n)| side(*at, *x, STAND_Y, LANE_Z, n))
            .collect(),
    )
    .with_inputs(vec![ScriptedInput::at(SETTLE_S), input])
}

/// A full circle: settle, run straight for `straight_s` along +X, then turn the stick left at a steady
/// rate for one turn plus a quarter (the body lags the stick), then let go.
fn turn(
    name: &str,
    input: ScriptedInput,
    straight_s: f32,
    lap_s: f32,
    views: [(f32, f32, f32); 3],
) -> CaptureScene {
    let start = Vec3::new(-15.0, 0.3, 15.0);
    let turn_at = SETTLE_S + straight_s;
    let steps = (lap_s * 1.25 * TURN_INPUT_HZ).ceil() as usize;
    let mut inputs = vec![ScriptedInput::at(SETTLE_S), input];
    inputs.extend((1..=steps).map(|i| {
        let t = i as f32 / TURN_INPUT_HZ;
        let angle = TAU * t / lap_s;
        ScriptedInput {
            at: turn_at + t,
            move_dir: Vec2::from_angle(angle) * input.move_dir.length(),
            ..input
        }
    }));
    inputs.push(ScriptedInput::at(turn_at + steps as f32 / TURN_INPUT_HZ));
    let names = ["start", "half", "full"];
    side_on(
        name,
        start,
        FACE_X,
        views
            .iter()
            .zip(names)
            .map(|((at, x, z), n)| side(*at, *x, STAND_Y, *z, n))
            .collect(),
    )
    .with_inputs(inputs)
}

/// Every measuring scene.
pub fn lab_scenes() -> Vec<CaptureScene> {
    let walk = ScriptedInput::at(SETTLE_S).moving(Vec2::X * WALK_STICK);
    let trot = ScriptedInput::at(SETTLE_S).moving(Vec2::X);
    let gallop = trot.sprinting();
    let prowl = trot.prowling();
    vec![
        // Gaits along the lane, each well past four strides after the settle.
        gait("a-walk", walk, [(4.0, -23.2), (5.0, -22.6), (6.0, -22.0)]),
        gait("a-trot", trot, [(2.5, -21.4), (3.25, -19.5), (4.0, -17.6)]),
        gait(
            "a-gallop",
            gallop,
            [(3.0, -16.1), (3.5, -13.6), (4.0, -11.1)],
        ),
        gait("a-prowl", prowl, [(4.0, -23.2), (5.0, -22.6), (6.0, -22.0)]),
        // Stand, hold jump for a second, let go: coil and spring straight up.
        side_on(
            "a-charge",
            Vec3::new(0.0, 0.3, LANE_Z),
            FACE_X,
            vec![
                side(0.9, 0.0, STAND_Y, LANE_Z, "stand"),
                side(1.9, 0.0, 0.35, LANE_Z, "coiled"),
                side(2.25, 0.0, 1.17, LANE_Z, "up"),
            ],
        )
        .with_inputs(vec![
            ScriptedInput::at(1.0).jumping(),
            ScriptedInput::at(2.0),
        ]),
        // A charged jump with the stick forward onto the 0.5 m ledge (its near edge at x = -6.5).
        side_on(
            "a-jump-ledge",
            Vec3::new(-8.0, 0.3, -15.0),
            FACE_X,
            vec![
                side(1.5, -7.7, 0.35, -15.0, "coil"),
                side(1.95, -6.7, 1.17, -15.0, "flight"),
                side(2.4, -5.0, 0.68, -15.0, "top"),
            ],
        )
        .with_inputs(vec![
            ScriptedInput::at(SETTLE_S).moving(Vec2::X).jumping(),
            ScriptedInput::at(1.7).moving(Vec2::X),
            ScriptedInput::at(2.2),
        ]),
        // A gallop and a tap of jump: the running leap.
        side_on(
            "a-jump-long",
            Vec3::new(LANE_START_X, 0.3, LANE_Z),
            FACE_X,
            vec![
                side(2.95, -16.25, 0.6, LANE_Z, "takeoff"),
                side(3.25, -14.5, 0.85, LANE_Z, "flight"),
                side(3.55, -12.65, 0.19, LANE_Z, "landing"),
            ],
        )
        .with_inputs(vec![
            ScriptedInput::at(SETTLE_S).moving(Vec2::X).sprinting(),
            ScriptedInput::at(2.9).moving(Vec2::X).sprinting().jumping(),
            ScriptedInput::at(3.0).moving(Vec2::X).sprinting(),
        ]),
        drop(
            "a-drop-05",
            -10.0,
            0.5,
            [(-8.25, 0.64), (-7.5, 0.29), (-7.05, 0.11)],
        ),
        drop(
            "a-drop-10",
            0.0,
            1.0,
            [(1.75, 1.14), (2.5, 0.79), (3.0, 0.22)],
        ),
        // Upside down 2 m up, facing +X: the righting turn and the landing.
        side_on(
            "a-righting",
            Vec3::new(20.0, 2.0, -15.0),
            0.0,
            vec![
                side(0.05, 20.0, 2.05, -15.0, "flipped"),
                side(0.3, 20.0, 1.3, -15.0, "turning"),
                side(0.75, 20.0, STAND_Y, -15.0, "landed"),
            ],
        )
        .starting_rotated(
            Vec3::new(20.0, 2.0, -15.0),
            Quat::from_rotation_y(FACE_X) * Quat::from_rotation_z(PI),
        ),
        // Through the game camera: the stick held right with no look input for 3 s, so the path is the
        // camera's doing if it bends.
        CaptureScene::new("a-strafe", vec![1.5, 2.5, 3.9])
            .on_course(LAB)
            .following()
            .starting_at(Vec3::new(25.0, 0.3, 15.0), 0.0)
            .with_inputs(vec![
                ScriptedInput::at(SETTLE_S).moving(Vec2::X),
                ScriptedInput::at(SETTLE_S + 3.0),
            ]),
        turn(
            "a-turn-walk",
            walk,
            1.0,
            7.5,
            [
                (2.0, -14.4, 15.0),
                (5.75, -14.35, 13.6),
                (9.25, -14.5, 15.0),
            ],
        ),
        turn(
            "a-turn-trot",
            trot,
            0.6,
            3.8,
            [(1.6, -13.6, 15.0), (3.5, -13.5, 12.0), (5.25, -14.0, 14.9)],
        ),
        turn(
            "a-turn-gallop",
            gallop,
            1.2,
            3.8,
            [(2.2, -10.05, 15.0), (4.1, -9.8, 9.0), (6.0, -10.0, 15.0)],
        ),
        // Through the game camera at a trot: down the 1.6 m wall corridor and past the box edges.
        CaptureScene::new("a-camera-walls", vec![4.0, 9.5, 13.0])
            .on_course(LAB)
            .following()
            .starting_at(Vec3::new(-10.0, 0.3, 30.0), FACE_X)
            .with_inputs(vec![ScriptedInput::at(SETTLE_S).moving(Vec2::Y)]),
    ]
}

/// Settle on a drop platform `height` m high centred at `x` (z = -30), trot off its +x edge and land;
/// `views` are the cat's middle (x, y) at the edge, falling and landing.
fn drop(name: &str, x: f32, height: f32, views: [(f32, f32); 3]) -> CaptureScene {
    let z = -30.0;
    let [edge, fall, landing] = views;
    side_on(
        name,
        Vec3::new(x - 0.5, height + 0.3, z),
        FACE_X,
        vec![
            side(1.45, edge.0, edge.1, z, "edge"),
            side(1.7, fall.0, fall.1, z, "fall"),
            side(1.85, landing.0, landing.1, z, "landing"),
        ],
    )
    .with_inputs(vec![ScriptedInput::at(0.5).moving(Vec2::X)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scenes_are_valid_on_the_lab_with_few_frames() {
        let scenes = lab_scenes();
        assert_eq!(scenes.len(), 15);
        for scene in &scenes {
            assert!(scene.validate().is_ok(), "{}", scene.name);
            assert_eq!(scene.course, LAB);
            assert!(scene.snaps.len() + scene.views.len() <= 3, "{}", scene.name);
        }
    }

    #[test]
    fn side_on_views_keep_one_camera_direction() {
        for scene in lab_scenes().iter().filter(|s| !s.follow) {
            for view in &scene.views {
                let look = (view.target - view.eye).normalize();
                assert!(look.z < -0.99, "{} {}", scene.name, view.name);
            }
        }
    }

    #[test]
    fn turns_go_round_once_and_let_go() {
        let scene = &lab_scenes()
            .into_iter()
            .find(|s| s.name == "a-turn-trot")
            .unwrap();
        let last = scene.inputs.last().unwrap();
        assert_eq!(last.move_dir, Vec2::ZERO);
        let turned = scene.inputs[scene.inputs.len() - 2].move_dir;
        // A turn and a quarter ends pointing forward (+y), at full trot deflection.
        assert!(turned.abs_diff_eq(Vec2::Y, 0.05), "{turned}");
    }
}
