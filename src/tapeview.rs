//! A recorded physcat walk, replayed in the game's own view: the capture scenes `tape-side` and `tape-34`
//! read a pose tape (the file `CATSIM_TAPE` names, written by `tools/learn`'s `play.py` or `course.py`)
//! and pose a skinned cat on it, frame by frame, on the lab's open floor. The camera follows the trunk
//! from the cat's right (`tape-side`) or from in front of it and to its right, above (`tape-34`), turning with it. A tape with goals shows
//! each as a disc on the floor. Nothing is simulated here: the tape is played as recorded.
//!
//! The tape is JSON: `dt` (s between frames), `goals` (`[x, z]` per goal, possibly empty) and `frames`,
//! each one `[x, y, z, qx, qy, qz, qw]` per body of `BODY` (origin and rotation), in the env's world (floor
//! at y = 0, the cat starting near the origin facing −Z). With no tape the scenes show nothing new.

use bevy::prelude::*;
use serde::Deserialize;

use crate::capture::{AddCaptureScene, CaptureScene, SceneEnded, SceneStarted};
use crate::cat::skeleton::{rest_root_space, spawn_skeleton};
use crate::cat::{Cat, CatBones, mesh};
use crate::physcat::control::SegmentState;
use crate::physview::bone_locals;

/// The environment variable naming the tape.
pub const TAPE_VAR: &str = "CATSIM_TAPE";
/// How long a tape scene runs at most, s, and how often it saves a frame.
const CLIP_MAX_S: f32 = 20.0;
const CLIP_FPS: f32 = 20.0;
/// The camera's offset from the trunk in the cat's frame (facing −Z, its right +X), turned with the cat:
/// from its right, and from in front and to its right, above, m; and how far above the floor it looks.
const SIDE_EYE: Vec3 = Vec3::new(1.3, 0.3, 0.0);
const QUARTER_EYE: Vec3 = Vec3::new(0.9, 0.55, -0.9);
const LOOK_Y_M: f32 = 0.15;
/// How fast the camera catches up with the trunk and turns with the cat's heading (per s): a smooth follow
/// over a stride's sway.
const FOLLOW_PER_S: f32 = 4.0;
const TURN_PER_S: f32 = 1.5;
/// A goal's disc: its radius (the reach radius) and thickness, m.
const GOAL_RADIUS_M: f32 = 0.15;
const GOAL_THICK_M: f32 = 0.004;

#[derive(Deserialize)]
struct Tape {
    dt: f32,
    #[serde(default)]
    goals: Vec<[f32; 2]>,
    frames: Vec<Vec<[f32; 7]>>,
}

impl Tape {
    /// The tape `CATSIM_TAPE` names, or `None` with none named; a tape named but unreadable panics, as a
    /// scene asked for and not played would be a silent failure.
    fn load() -> Option<Self> {
        let path = std::env::var_os(TAPE_VAR)?;
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{TAPE_VAR}={}: {e}", path.to_string_lossy()));
        let tape: Self = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("{TAPE_VAR}={}: {e}", path.to_string_lossy()));
        assert!(
            tape.dt > 0.0 && !tape.frames.is_empty(),
            "{TAPE_VAR}: an empty tape"
        );
        Some(tape)
    }

    fn seconds(&self) -> f32 {
        self.frames.len() as f32 * self.dt
    }

    /// Each body's state at `t` s (the frame at or before it; the last after the end).
    fn at(&self, t: f32) -> Vec<SegmentState> {
        let i = ((t / self.dt).max(0.0) as usize).min(self.frames.len() - 1);
        self.frames[i]
            .iter()
            .map(|p| SegmentState {
                pos: Vec3::new(p[0], p[1], p[2]),
                rot: Quat::from_xyzw(p[3], p[4], p[5], p[6]).normalize(),
                ..default()
            })
            .collect()
    }
}

pub struct TapeViewPlugin;

impl Plugin for TapeViewPlugin {
    fn build(&self, app: &mut App) {
        let tape = Tape::load();
        let seconds = tape.as_ref().map_or(1.0, |t| t.seconds().min(CLIP_MAX_S));
        let clip: Vec<f32> = (0..(seconds * CLIP_FPS) as usize)
            .map(|i| i as f32 / CLIP_FPS)
            .collect();
        let scene = |name: &str, eye: Vec3| {
            CaptureScene::new(name, clip.clone())
                .on_course("lab")
                .starting_at(Vec3::new(0.0, 0.5, 0.0), 0.0)
                .with_camera(eye, Vec3::Y * LOOK_Y_M)
        };
        app.insert_resource(TapeView { tape, ..default() })
            .add_systems(Update, (scene_switch, play).chain())
            .add_capture_scene(scene("tape-side", SIDE_EYE))
            .add_capture_scene(scene("tape-34", QUARTER_EYE));
    }
}

#[derive(Resource, Default)]
struct TapeView {
    tape: Option<Tape>,
    /// The running scene's camera offset and time into it, s.
    scene: Option<(Vec3, f32)>,
    /// The tape cat's root and the goal discs, while a scene runs.
    spawned: Vec<Entity>,
    /// Where the camera looks, following the trunk, and the heading it frames the cat from.
    look: Vec3,
    facing: Vec3,
}

/// Spawns the tape cat (and hides the game's) when a tape scene starts, and takes it away after.
#[expect(clippy::too_many_arguments, reason = "a Bevy system")]
fn scene_switch(
    mut commands: Commands,
    time: Res<Time>,
    mut started: MessageReader<SceneStarted>,
    mut ended: MessageReader<SceneEnded>,
    mut view: ResMut<TapeView>,
    mut cats: Query<&mut Visibility, With<Cat>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for s in started.read() {
        for e in view.spawned.drain(..) {
            commands.entity(e).despawn();
        }
        let eye = match s.name.as_str() {
            "tape-side" => SIDE_EYE,
            "tape-34" => QUARTER_EYE,
            _ => {
                view.scene = None;
                continue;
            }
        };
        let Some(goals) = view.tape.as_ref().map(|t| t.goals.clone()) else {
            warn!("{}: no tape ({TAPE_VAR} unset)", s.name);
            view.scene = None;
            continue;
        };
        view.scene = Some((eye, -time.delta_secs()));
        view.look = Vec3::Y * LOOK_Y_M;
        let root = commands
            .spawn((
                Name::new("TapeCat"),
                Transform::IDENTITY,
                Visibility::default(),
            ))
            .id();
        let bones = spawn_skeleton(&mut commands, root);
        mesh::spawn_mesh(&mut commands, root, &bones, &mut meshes, &mut materials);
        view.spawned.push(root);
        let disc = meshes.add(Cylinder::new(GOAL_RADIUS_M, GOAL_THICK_M));
        let tone = materials.add(Color::srgb(0.95, 0.45, 0.2));
        for (k, g) in goals.iter().enumerate() {
            let e = commands
                .spawn((
                    Name::new(format!("TapeGoal{k}")),
                    Mesh3d(disc.clone()),
                    MeshMaterial3d(tone.clone()),
                    Transform::from_xyz(g[0], GOAL_THICK_M / 2.0, g[1]),
                ))
                .id();
            view.spawned.push(e);
        }
    }
    for e in ended.read() {
        if e.name.starts_with("tape-") {
            // The scene's last frames are read back after it ends: leave the cat until the next scene.
            view.scene = None;
        }
    }
    let playing = !view.spawned.is_empty();
    for mut shown in &mut cats {
        let want = if playing {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
        if *shown != want {
            *shown = want;
        }
    }
}

/// Poses the tape cat at the scene's time and moves the camera after its trunk.
fn play(
    time: Res<Time>,
    mut view: ResMut<TapeView>,
    roots: Query<&CatBones>,
    mut transforms: Query<&mut Transform>,
    cameras: Query<Entity, With<Camera3d>>,
    mut rest: Local<Option<std::collections::HashMap<&'static str, Transform>>>,
) {
    let dt = time.delta_secs();
    let Some((eye, t)) = view.scene.as_mut() else {
        return;
    };
    *t += dt;
    let (eye, t) = (*eye, *t);
    let Some(root) = view.spawned.first().copied() else {
        return;
    };
    let Some(tape) = view.tape.as_ref() else {
        return;
    };
    let states = tape.at(t);
    let rest = rest.get_or_insert_with(rest_root_space);
    if let Ok(cat_bones) = roots.get(root) {
        for (name, local) in bone_locals(&states, rest) {
            if let Some(Ok(mut b)) = cat_bones.get(name).map(|e| transforms.get_mut(e)) {
                *b = local;
            }
        }
    }
    let trunk = (states[0].pos + states[1].pos) / 2.0;
    let target = trunk.with_y(LOOK_Y_M);
    // The front half's origin ahead of the rear's: the cat's heading on the floor.
    let heading = (states[1].pos - states[0].pos)
        .with_y(0.0)
        .try_normalize()
        .unwrap_or(Vec3::NEG_Z);
    let (look, facing) = if t <= dt {
        (target, heading)
    } else {
        (
            view.look.lerp(target, 1.0 - (-FOLLOW_PER_S * dt).exp()),
            view.facing
                .lerp(heading, 1.0 - (-TURN_PER_S * dt).exp())
                .try_normalize()
                .unwrap_or(heading),
        )
    };
    (view.look, view.facing) = (look, facing);
    let turn = Quat::from_rotation_arc(Vec3::NEG_Z, facing);
    for camera in &cameras {
        if let Ok(mut c) = transforms.get_mut(camera) {
            *c = Transform::from_translation(look + turn * eye).looking_at(look, Vec3::Y);
        }
    }
}
