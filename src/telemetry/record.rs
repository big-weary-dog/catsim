//! The telemetry record: one `Record` per rendered frame and per fixed step, gathered into a `Telemetry`
//! that serialises to JSON (`SCHEMA_VERSION`). `Recorder` holds the run being recorded; `record_step`
//! samples the world into it, so any runner (capture, or an in-process test) can drive it. What a record
//! reads from the bones is `Record::from_bones`, which a runner without the game's cat can call with its
//! own bones and `GroundProbe`.

use std::collections::BTreeMap;
use std::path::Path;

use avian3d::prelude::*;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use super::joints::{LEGS, SPINE, Side, Skeleton, TRUNK, bone_of, pitch_yaw_roll_deg};
use crate::cat::Cat;
use crate::cat::bone_def;
use crate::cat::mesh::{DqSkinnedMesh, DualQuat};
use crate::cat::skeleton::Bone;
use crate::input::CatInput;
use crate::movement::Movement;

/// Bumped whenever the JSON shape changes.
pub const SCHEMA_VERSION: u32 = 1;

/// How far above a point the ground ray starts, m, so a point a little under the floor still finds it.
const RAY_LIFT_M: f32 = 0.25;
/// How far down the ground ray looks, m.
const RAY_REACH_M: f32 = 50.0;

/// One recorded run.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct Telemetry {
    pub version: u32,
    pub scene: String,
    pub course: String,
    /// Rendered frames per second of game time.
    pub render_hz: f32,
    /// Fixed (physics) steps per second of game time.
    pub fixed_hz: f32,
    pub records: Vec<Record>,
}

impl Telemetry {
    pub fn write(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    }

    #[allow(dead_code, reason = "read by the sheets-and-checks task")]
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// When a record was taken.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    /// After a rendered frame's pose and transforms: what is on screen.
    Frame,
    /// After a fixed step's physics: what the simulation holds.
    Fixed,
}

/// A position and rotation.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct Pose {
    pub at: Vec3,
    pub rotation: Quat,
}

impl From<Transform> for Pose {
    fn from(t: Transform) -> Self {
        Self {
            at: t.translation,
            rotation: t.rotation,
        }
    }
}

/// `CatInput` as recorded.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct InputRecord {
    pub move_dir: Vec2,
    pub look: Vec2,
    pub prowl: bool,
    pub sprint: bool,
    pub jump: bool,
}

/// The physics body: avian's `Position`, `Rotation` and `LinearVelocity`.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct BodyRecord {
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
}

/// One leg's angles, degrees (see `joints`).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct LegRecord {
    /// Included joint angles, 180 = straight, and `scapula_tilt` for a fore leg.
    pub joints: BTreeMap<String, f32>,
    /// Segment angles from vertical, + = distal end in front.
    pub segments: BTreeMap<String, f32>,
}

/// One spine joint's rotation from rest, degrees.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct SpineRecord {
    pub joint: String,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct HeadRecord {
    /// The head bone's forward axis against the horizontal, degrees, + = nose up.
    pub pitch_deg: f32,
    /// The head joint's height above the ground under it, m.
    pub height_m: Option<f32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct PawRecord {
    /// Where the paw meets the ground (`fore_contact`/`hind_contact`), world space.
    pub contact: Vec3,
    /// Height of `contact` above the ground under it, m; negative below it; `None` over nothing.
    pub height_m: Option<f32>,
    /// Horizontal velocity of `contact` (x, z) since the previous record of the same kind, m/s.
    pub velocity: Vec2,
    /// The physics engine's debounced contact of the paw with the ground; `None` where the run did not
    /// measure it. Not a threshold on `height_m`.
    #[serde(default)]
    pub in_contact: Option<bool>,
}

/// What a rhythm source commanded at one moment, by leg (LF, RF, LH, RH) and girdle (fore, hind). Names
/// are neutral to the source: a table, a network or a hand-written clock fills them alike.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct GaitRecord {
    /// Commanded touchdown phase of each leg in the stride, LH = 0, cycles.
    pub touchdown_phase: [f64; 4],
    /// Commanded duty factor of each girdle.
    pub duty: [f64; 2],
    /// Commanded stride frequency, Hz.
    pub frequency_hz: f64,
    /// Commanded speed v*, m/s.
    pub speed_mps: f64,
    /// Name of the commanded phase graph.
    pub graph: String,
    /// How long each leg's lift-off has been held by the load gate, s.
    pub load_wait_s: [f32; 4],
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct TrunkRecord {
    /// The lowest point of the trunk's skin, world space.
    pub lowest: Vec3,
    /// Its height above the ground under it, m.
    pub height_m: Option<f32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraRecord {
    pub eye: Vec3,
    /// Unit direction the camera looks.
    pub aim: Vec3,
    pub fov_deg: f32,
    /// From the eye to the cat's root, m.
    pub distance_m: f32,
}

/// Everything sampled at one moment.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Record {
    pub kind: RecordKind,
    /// Game seconds since the recording started.
    pub t: f32,
    /// `MoveState`, by name.
    pub state: String,
    pub input: InputRecord,
    /// The cat root's `Transform`.
    pub root: Pose,
    pub body: Option<BodyRecord>,
    /// Every bone's world transform, by bone name.
    pub bones: BTreeMap<String, Pose>,
    /// By leg: LF, RF, LH, RH.
    pub legs: BTreeMap<String, LegRecord>,
    pub spine: Vec<SpineRecord>,
    pub head: HeadRecord,
    /// By leg: LF, RF, LH, RH.
    pub paws: BTreeMap<String, PawRecord>,
    pub trunk: Option<TrunkRecord>,
    /// Centre of mass from the bones and `joints::MASSES`.
    pub centre_of_mass: Option<Vec3>,
    pub camera: Option<CameraRecord>,
    /// The commanded rhythm, when the run has one.
    #[serde(default)]
    pub gait: Option<GaitRecord>,
}

/// The trunk's skin, read once from the cat's `DqSkinnedMesh`: rest positions in the cat root's space,
/// with their joints and weights, and each joint's bone entity and rest bind transform.
struct TrunkSkin {
    vertices: Vec<(Vec3, [u16; 4], [f32; 4])>,
    joints: Vec<Entity>,
    bind: Vec<Transform>,
}

/// The run being recorded. Start it with `start`, sample with `record_step` (or the plugin's systems),
/// and `stop` to take the telemetry.
#[derive(Resource, Default)]
pub struct Recorder {
    active: Option<Telemetry>,
    /// Game time (`Time<Virtual>`) when recording started, s.
    started_at: f64,
    /// Last paw contacts per kind, with their record time.
    last_paws: [LastPaws; 2],
    trunk: Option<TrunkSkin>,
    /// The last run stopped, for whoever runs after `TelemetrySet::Write`.
    pub finished: Option<Telemetry>,
}

impl Recorder {
    /// Starts a new recording at game time `now` (`Time<Virtual>::elapsed_secs_f64`).
    pub fn start(&mut self, scene: &str, course: &str, render_hz: f32, fixed_hz: f32, now: f64) {
        self.active = Some(Telemetry {
            version: SCHEMA_VERSION,
            scene: scene.into(),
            course: course.into(),
            render_hz,
            fixed_hz,
            records: Vec::new(),
        });
        self.started_at = now;
        self.last_paws = [None, None];
    }

    pub fn is_recording(&self) -> bool {
        self.active.is_some()
    }

    /// Ends the recording; returns it and keeps a copy in `finished`.
    pub fn stop(&mut self) -> Option<Telemetry> {
        let done = self.active.take();
        self.finished.clone_from(&done);
        done
    }
}

/// What a record reads from the cat's root.
type CatParts = (
    Entity,
    &'static Transform,
    Option<&'static Movement>,
    Option<&'static Position>,
    Option<&'static Rotation>,
    Option<&'static LinearVelocity>,
);

/// What a record reads from the world.
#[derive(SystemParam)]
pub struct Sources<'w, 's> {
    time: Res<'w, Time>,
    input: Res<'w, CatInput>,
    spatial: SpatialQuery<'w, 's>,
    cats: Query<'w, 's, CatParts, With<Cat>>,
    children: Query<'w, 's, &'static Children>,
    bones: Query<'w, 's, (&'static Bone, &'static Transform, &'static ChildOf)>,
    skins: Query<'w, 's, &'static DqSkinnedMesh>,
    cameras: Query<'w, 's, (&'static GlobalTransform, &'static Projection), With<Camera3d>>,
}

/// Samples the world into the active recording, if there is one.
pub fn record_step(world: &mut World, kind: RecordKind) {
    if let Err(err) = world.run_system_cached_with(record, kind) {
        error!("telemetry: {err}");
    }
}

/// Samples the world into the active recording (a system taking the record's kind).
pub fn record(In(kind): In<RecordKind>, src: Sources, mut recorder: ResMut<Recorder>) {
    let recorder = &mut *recorder;
    let Some(telemetry) = recorder.active.as_mut() else {
        return;
    };
    let Ok((cat, root, movement, position, rotation, velocity)) = src.cats.single() else {
        return;
    };
    let t = (src.time.elapsed_secs_f64() - recorder.started_at) as f32;

    // World transforms of every bone under the cat, parents first, from the local transforms: valid in
    // the fixed schedule too, before this frame's transform propagation.
    let mut world_of: BTreeMap<Entity, Transform> = BTreeMap::from([(cat, *root)]);
    let mut bones = Bones::default();
    for entity in src.children.iter_descendants(cat) {
        let Ok((bone, local, child_of)) = src.bones.get(entity) else {
            continue;
        };
        let Some(parent) = world_of.get(&child_of.parent()).copied() else {
            continue;
        };
        let world = parent.mul_transform(*local);
        world_of.insert(entity, world);
        bones.world.insert(bone.0.into(), world);
        bones.local.push((bone.0, local.rotation));
    }

    let ground = RayGround {
        spatial: &src.spatial,
        filter: SpatialQueryFilter::from_excluded_entities([cat]),
    };
    let body = match (position, rotation, velocity) {
        (Some(p), Some(r), Some(v)) => Some(BodyRecord {
            position: p.0,
            rotation: r.0,
            velocity: v.0,
        }),
        _ => None,
    };
    let mut record = Record::from_bones(
        kind,
        t,
        &bones,
        *root,
        body,
        &ground,
        &mut recorder.last_paws[kind as usize],
    );
    if let Some(movement) = movement {
        record.state = format!("{:?}", movement.state);
    }
    record.input = InputRecord {
        move_dir: src.input.move_dir,
        look: src.input.look,
        prowl: src.input.prowl,
        sprint: src.input.sprint,
        jump: src.input.jump,
    };

    if recorder.trunk.is_none() {
        recorder.trunk = trunk_skin(&src, cat);
    }
    record.trunk = recorder.trunk.as_ref().and_then(|skin| {
        let lowest = lowest_point(skin, &world_of)?;
        Some(TrunkRecord {
            lowest,
            height_m: ground.height_above(lowest),
        })
    });

    record.camera = src.cameras.iter().next().map(|(camera, projection)| {
        let eye = camera.translation();
        CameraRecord {
            eye,
            aim: camera.forward().as_vec3(),
            fov_deg: match projection {
                Projection::Perspective(p) => p.fov.to_degrees(),
                _ => 0.0,
            },
            distance_m: eye.distance(root.translation),
        }
    });

    telemetry.records.push(record);
}

/// A cat's bones at one moment: each bone's world transform by name, and its rotation in its parent's
/// frame (the spine angles are read from these).
#[derive(Debug, Clone, Default)]
pub struct Bones {
    pub world: BTreeMap<String, Transform>,
    pub local: Vec<(&'static str, Quat)>,
}

/// Where the ground is under a point.
pub trait GroundProbe {
    /// Height of `at` above the ground under it, m; negative below it; `None` over nothing.
    fn height_above(&self, at: Vec3) -> Option<f32>;
}

/// The ground found by a ray cast straight down through `at`, skipping what `filter` excludes.
pub struct RayGround<'a, 'w, 's> {
    pub spatial: &'a SpatialQuery<'w, 's>,
    pub filter: SpatialQueryFilter,
}

impl GroundProbe for RayGround<'_, '_, '_> {
    fn height_above(&self, at: Vec3) -> Option<f32> {
        self.spatial
            .cast_ray(
                at + Vec3::Y * RAY_LIFT_M,
                Dir3::NEG_Y,
                RAY_REACH_M,
                true,
                &self.filter,
            )
            .map(|hit| hit.distance - RAY_LIFT_M)
    }
}

/// The last paw contacts of one record kind (LF, RF, LH, RH), with their record time, from which the next
/// record's paw velocities are taken.
pub type LastPaws = Option<(f32, [Vec3; 4])>;

impl Record {
    /// A record of the cat from its bones: legs, spine, head, paws and centre of mass, with `root` and
    /// `body` as given. Paw velocities are taken against `last` (then set to this record's contacts).
    /// `state` is "None", and input, trunk and camera are empty, for the caller to fill.
    pub fn from_bones(
        kind: RecordKind,
        t: f32,
        bones: &Bones,
        root: Transform,
        body: Option<BodyRecord>,
        ground: &impl GroundProbe,
        last: &mut LastPaws,
    ) -> Self {
        let skeleton = Skeleton(&bones.world);
        let mut legs = BTreeMap::new();
        let mut paws = BTreeMap::new();
        let mut contacts = [Vec3::ZERO; 4];
        for (i, (name, limb, side)) in LEGS.iter().enumerate() {
            let (joints, segments) = skeleton.leg(*limb, *side);
            legs.insert((*name).into(), LegRecord { joints, segments });
            let contact_joint = match limb {
                super::joints::Limb::Fore => "fore_contact",
                super::joints::Limb::Hind => "hind_contact",
            };
            let Some(contact) = skeleton.point(contact_joint, *side) else {
                continue;
            };
            contacts[i] = contact;
            let velocity = match *last {
                Some((then, last)) if t > then => {
                    let d = (contact - last[i]) / (t - then);
                    Vec2::new(d.x, d.z)
                }
                _ => Vec2::ZERO,
            };
            paws.insert(
                (*name).into(),
                PawRecord {
                    contact,
                    height_m: ground.height_above(contact),
                    velocity,
                    in_contact: None,
                },
            );
        }
        *last = Some((t, contacts));

        let spine = SPINE
            .iter()
            .filter_map(|joint| {
                let (bone, _) = bone_of(joint, Side::Left)?;
                let (_, local) = bones.local.iter().find(|(name, _)| *name == bone)?;
                let rest = bone_def(bone).map_or(Quat::IDENTITY, |def| def.rest_rotation());
                let pyr = pitch_yaw_roll_deg(*local, rest);
                Some(SpineRecord {
                    joint: (*joint).into(),
                    pitch: pyr.x,
                    yaw: pyr.y,
                    roll: pyr.z,
                })
            })
            .collect();

        let head = skeleton
            .bone("head", Side::Left)
            .map_or(HeadRecord::default(), |head| HeadRecord {
                pitch_deg: (head.rotation * Vec3::NEG_Z)
                    .y
                    .clamp(-1.0, 1.0)
                    .asin()
                    .to_degrees(),
                height_m: ground.height_above(head.translation),
            });

        Record {
            kind,
            t,
            state: "None".into(),
            input: InputRecord::default(),
            root: root.into(),
            body,
            bones: bones
                .world
                .iter()
                .map(|(k, v)| (k.clone(), (*v).into()))
                .collect(),
            legs,
            spine,
            head,
            paws,
            trunk: None,
            centre_of_mass: skeleton.centre_of_mass(),
            camera: None,
            gait: None,
        }
    }
}

/// Reads the trunk's vertices from the cat's skinned mesh: those bound mostly to a `joints::TRUNK` bone.
fn trunk_skin(src: &Sources, cat: Entity) -> Option<TrunkSkin> {
    let skin = src
        .children
        .iter_descendants(cat)
        .find_map(|e| src.skins.get(e).ok())?;
    let trunk_bones: Vec<&str> = TRUNK
        .iter()
        .filter_map(|j| bone_of(j, Side::Left).map(|(b, _)| b))
        .collect();
    let is_trunk = |joint: u16| {
        skin.bone_entities
            .get(joint as usize)
            .and_then(|e| src.bones.get(*e).ok())
            .is_some_and(|(bone, _, _)| trunk_bones.contains(&bone.0))
    };
    let vertices = skin
        .rest_positions
        .iter()
        .zip(&skin.joints)
        .zip(&skin.weights)
        .filter(|((_, j), w)| {
            let heaviest = (0..4).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap_or(0);
            is_trunk(j[heaviest])
        })
        .map(|((p, j), w)| (*p, *j, *w))
        .collect();
    Some(TrunkSkin {
        vertices,
        joints: skin.bone_entities.clone(),
        bind: skin.bind.clone(),
    })
}

/// The lowest skinned trunk vertex in world space, dual-quaternion skinned as the live mesh is.
fn lowest_point(skin: &TrunkSkin, world_of: &BTreeMap<Entity, Transform>) -> Option<Vec3> {
    let dqs: Vec<DualQuat> = skin
        .joints
        .iter()
        .zip(&skin.bind)
        .map(|(e, bind)| Some(DualQuat::from_pose_and_bind(*world_of.get(e)?, *bind)))
        .collect::<Option<_>>()?;
    skin.vertices
        .iter()
        .map(|(at, joints, weights)| DualQuat::blend(&dqs, *joints, *weights).transform_point(*at))
        .min_by(|a, b| a.y.total_cmp(&b.y))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Telemetry {
        let mut legs = BTreeMap::new();
        legs.insert(
            "LF".into(),
            LegRecord {
                joints: BTreeMap::from([("elbow".into(), 127.5)]),
                segments: BTreeMap::from([("humerus".into(), -45.0)]),
            },
        );
        Telemetry {
            version: SCHEMA_VERSION,
            scene: "a-walk".into(),
            course: "lab".into(),
            render_hz: 60.0,
            fixed_hz: 64.0,
            records: vec![Record {
                kind: RecordKind::Fixed,
                t: 0.25,
                state: "Walk".into(),
                input: InputRecord {
                    move_dir: Vec2::new(0.3, 0.0),
                    prowl: true,
                    ..default()
                },
                root: Pose {
                    at: Vec3::new(1.0, 0.2, -3.0),
                    rotation: Quat::from_rotation_y(0.5),
                },
                body: Some(BodyRecord {
                    position: Vec3::ONE,
                    rotation: Quat::IDENTITY,
                    velocity: Vec3::X,
                }),
                bones: BTreeMap::from([("pelvis".into(), Pose::default())]),
                legs,
                spine: vec![SpineRecord {
                    joint: "chest".into(),
                    pitch: 1.0,
                    yaw: -2.0,
                    roll: 0.5,
                }],
                head: HeadRecord {
                    pitch_deg: -12.0,
                    height_m: Some(0.3),
                },
                paws: BTreeMap::from([(
                    "RH".into(),
                    PawRecord {
                        contact: Vec3::new(0.1, 0.0, 0.2),
                        height_m: None,
                        velocity: Vec2::new(0.5, 0.0),
                        in_contact: Some(true),
                    },
                )]),
                trunk: Some(TrunkRecord {
                    lowest: Vec3::new(0.0, 0.09, 0.0),
                    height_m: Some(0.09),
                }),
                centre_of_mass: Some(Vec3::new(0.0, 0.18, 0.02)),
                camera: Some(CameraRecord {
                    eye: Vec3::new(0.0, 0.3, 1.0),
                    aim: Vec3::NEG_Z,
                    fov_deg: 62.0,
                    distance_m: 0.9,
                }),
                gait: Some(GaitRecord {
                    touchdown_phase: [0.5, 0.0, 0.0, 0.5],
                    duty: [0.6, 0.6],
                    frequency_hz: 2.0,
                    speed_mps: 1.0,
                    graph: "walk".into(),
                    load_wait_s: [0.0, 0.01, 0.0, 0.0],
                }),
            }],
        }
    }

    #[test]
    fn json_round_trips_with_its_version() {
        let telemetry = sample();
        let text = serde_json::to_string(&telemetry).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["version"], SCHEMA_VERSION);
        assert_eq!(value["records"][0]["kind"], "Fixed");
        assert_eq!(value["records"][0]["legs"]["LF"]["joints"]["elbow"], 127.5);
        let back: Telemetry = serde_json::from_str(&text).unwrap();
        assert_eq!(back, telemetry);

        let dir = std::env::temp_dir().join(format!("catsim-telemetry-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a-walk-telemetry.json");
        telemetry.write(&path).unwrap();
        assert_eq!(Telemetry::read(&path).unwrap(), telemetry);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn record_step_samples_a_world_without_capture() {
        use crate::cat::skeleton::{BONES, rest_root_space, spawn_skeleton};

        let mut world = World::new();
        world.insert_resource(Time::<()>::default());
        world.init_resource::<CatInput>();
        world.init_resource::<Recorder>();
        world.init_resource::<avian3d::collider_tree::ColliderTrees>();
        let cat = world.spawn((Cat, Transform::from_xyz(1.0, 0.0, 2.0))).id();
        spawn_skeleton(&mut world.commands(), cat);
        world.flush();

        record_step(&mut world, RecordKind::Frame);
        assert!(!world.resource::<Recorder>().is_recording());
        world
            .resource_mut::<Recorder>()
            .start("a", "lab", 60.0, 60.0, 0.0);
        record_step(&mut world, RecordKind::Frame);
        record_step(&mut world, RecordKind::Fixed);
        let done = world.resource_mut::<Recorder>().stop().unwrap();
        assert_eq!(done.records.len(), 2);
        let frame = &done.records[0];
        assert_eq!(frame.kind, RecordKind::Frame);
        assert_eq!(frame.bones.len(), BONES.len());
        assert_eq!(frame.root.at, Vec3::new(1.0, 0.0, 2.0));
        let pelvis = frame.bones["pelvis"].at;
        let rest = rest_root_space()["pelvis"].translation;
        assert!(
            pelvis.abs_diff_eq(Vec3::new(1.0, 0.0, 2.0) + rest, 1e-5),
            "{pelvis}"
        );
        assert!((frame.legs["LF"].joints["elbow"] - 127.0).abs() < 0.05);
        assert!(frame.legs["RH"].joints.contains_key("stifle"));
        assert_eq!(frame.paws.len(), 4);
        // No colliders: no ground under the paws, and no skin to find the trunk on.
        assert!(frame.paws["LF"].height_m.is_none() && frame.trunk.is_none());
        assert_eq!(frame.spine.len(), super::super::joints::SPINE.len());
        assert!(frame.centre_of_mass.is_some() && frame.camera.is_none());
    }

    #[test]
    fn trunk_skinned_on_the_cpu_matches_the_rest_mesh() {
        use crate::cat::mesh::{build, spawn_mesh};
        use crate::cat::skeleton::{BONES, spawn_skeleton};

        let mut world = World::new();
        world.insert_resource(Time::<()>::default());
        world.init_resource::<CatInput>();
        world.init_resource::<Recorder>();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<StandardMaterial>>();
        world.init_resource::<avian3d::collider_tree::ColliderTrees>();
        let lift = Vec3::new(2.0, 0.5, -1.0);
        let cat = world.spawn((Cat, Transform::from_translation(lift))).id();
        let bones = spawn_skeleton(&mut world.commands(), cat);
        world.flush();
        world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
            world.resource_scope(|world, mut materials: Mut<Assets<StandardMaterial>>| {
                let mut commands = world.commands();
                spawn_mesh(&mut commands, cat, &bones, &mut meshes, &mut materials);
            });
        });
        world.flush();
        world
            .resource_mut::<Recorder>()
            .start("a", "lab", 60.0, 60.0, 0.0);
        record_step(&mut world, RecordKind::Frame);
        let done = world.resource_mut::<Recorder>().stop().unwrap();
        let lowest = done.records[0].trunk.unwrap().lowest;

        // At rest skinning moves nothing: the lowest trunk vertex of the built mesh, moved with the root.
        let trunk: Vec<u16> = BONES
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                TRUNK
                    .iter()
                    .any(|j| bone_of(j, Side::Left).unwrap().0 == b.name)
            })
            .map(|(i, _)| i as u16)
            .collect();
        let mesh = build();
        let want = mesh
            .positions
            .iter()
            .zip(&mesh.joints)
            .zip(&mesh.weights)
            .filter(|((_, j), w)| {
                let heaviest = (0..4).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap();
                trunk.contains(&j[heaviest])
            })
            .map(|((p, _), _)| p[1])
            .fold(f32::INFINITY, f32::min);
        assert!(
            (lowest.y - lift.y - want).abs() < 1e-5,
            "{lowest} vs {want}"
        );
        assert!(want > 0.05, "the trunk sits above the paws at rest: {want}");
    }

    /// Flat ground at `y = 0`.
    struct Floor;

    impl GroundProbe for Floor {
        fn height_above(&self, at: Vec3) -> Option<f32> {
            Some(at.y)
        }
    }

    #[test]
    fn from_bones_reads_a_rest_skeleton_over_a_probe() {
        use crate::cat::skeleton::{BONES, rest_root_space};

        let rest = rest_root_space();
        let at = |root: Transform| Bones {
            world: BONES
                .iter()
                .map(|b| (b.name.into(), root.mul_transform(rest[b.name])))
                .collect(),
            local: BONES.iter().map(|b| (b.name, b.rest_rotation())).collect(),
        };
        let root = Transform::from_xyz(0.0, 0.01, 0.0);
        let mut last = None;
        let first = Record::from_bones(
            RecordKind::Fixed,
            0.0,
            &at(root),
            root,
            None,
            &Floor,
            &mut last,
        );
        assert_eq!(
            (first.state.as_str(), first.root.at),
            ("None", root.translation)
        );
        assert_eq!(first.bones.len(), BONES.len());
        assert!(
            first
                .spine
                .iter()
                .all(|s| s.pitch.abs() < 1e-3 && s.yaw.abs() < 1e-3)
        );
        for paw in first.paws.values() {
            assert_eq!(paw.height_m, Some(paw.contact.y));
            assert_eq!(paw.velocity, Vec2::ZERO);
        }

        // A tenth of a second later, 5 cm further along x: every paw moved at 0.5 m/s.
        let moved = root.with_translation(root.translation + Vec3::X * 0.05);
        let next = Record::from_bones(
            RecordKind::Fixed,
            0.1,
            &at(moved),
            moved,
            None,
            &Floor,
            &mut last,
        );
        for paw in next.paws.values() {
            assert!(
                paw.velocity.abs_diff_eq(Vec2::new(0.5, 0.0), 1e-4),
                "{}",
                paw.velocity
            );
        }
        assert!(next.trunk.is_none() && next.camera.is_none() && next.centre_of_mass.is_some());
    }

    #[test]
    fn recorder_starts_and_stops() {
        let mut recorder = Recorder::default();
        assert!(!recorder.is_recording() && recorder.stop().is_none());
        recorder.start("a", "lab", 60.0, 64.0, 2.0);
        assert!(recorder.is_recording());
        let done = recorder.stop().unwrap();
        assert_eq!((done.scene.as_str(), done.version), ("a", SCHEMA_VERSION));
        assert_eq!(recorder.finished, Some(done));
        assert!(!recorder.is_recording());
    }
}
