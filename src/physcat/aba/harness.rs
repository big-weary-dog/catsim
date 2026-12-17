//! physcat's standing controller on the ABA: the `Plant` trait is what the controller needs of a body
//! (its segment states and paw loads in, hinge commands out), `AbaCat` is the ABA's side of it, and `run`
//! steps a physcat `Scene` on it as `physcat::run` steps one on avian: the same spawn, perturbations, fall
//! rule and record, so `analysis::metrics` scores both alike. `control.rs` is used as it is.

use std::collections::BTreeMap;
use std::time::Instant;

use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;

use super::model::{Tree, d3};
use super::solver::{Aba, Drive, Settings};
use super::world::Obstacle;
use crate::analysis::metrics::UPRIGHT_DEG;
use crate::cat::skeleton::{BONES, rest_root_space};
use crate::physcat::body::{BODY, FRONT, REAR};
use crate::physcat::control::{self, Controller, Gains, SegmentState, Sensed};
use crate::physcat::muscle::{self, Command};
use crate::physcat::{
    DROP_M, FRICTION, GROUND_WIDTH_M, GROUND_X, PHYSICS_HZ, Perturbation, Scene, platform_velocity,
};
use crate::telemetry::joints::{LEGS, Limb, bone_of};
use crate::telemetry::record::{
    BodyRecord, Bones, GroundProbe, LastPaws, Record, RecordKind, SCHEMA_VERSION, Telemetry,
};
use avian3d::prelude::Friction;

/// What the controller needs of a body.
pub trait Plant {
    /// Every segment's state and each paw's normal load per body weight, from the last step.
    fn sense(&mut self) -> Sensed;
    /// One physics step under these hinge commands (by segment).
    fn step(&mut self, commands: &[Option<Command>], dt: f32);
}

/// The ABA cat as a `Plant`.
pub struct AbaCat {
    pub aba: Aba,
}

/// The ground's thickness, as the harness's.
const GROUND_DEPTH_M: f64 = 1.0;

/// The harness's ground: a box from `GROUND_X`, `GROUND_WIDTH_M` wide, its top at y = 0, with physcat's
/// friction.
pub fn ground() -> Obstacle {
    let (a, b) = (f64::from(GROUND_X.0), f64::from(GROUND_X.1));
    Obstacle::cuboid(
        DVec3::new((a + b) / 2.0, -GROUND_DEPTH_M / 2.0, 0.0),
        DVec3::new(b - a, GROUND_DEPTH_M, f64::from(GROUND_WIDTH_M)),
        DQuat::IDENTITY,
    )
    .with_friction(Friction::new(FRICTION))
}

impl AbaCat {
    /// physcat's cat in its standing posture facing `yaw`, its lowest paw `DROP_M` above y = `floor`,
    /// moved by `offset` (as the harness's `spawn`).
    pub fn new(settings: Settings, yaw: f32, floor: f32, offset: Vec3) -> Self {
        let body = &*BODY;
        let angles = body.standing_angles();
        let turn = Quat::from_rotation_y(yaw);
        let pose = body.pose(&angles);
        let lowest = body
            .standing_paws()
            .iter()
            .zip(&body.legs)
            .map(|(c, segs)| {
                c.y - body.segments[*segs.last().expect("a leg")]
                    .paw
                    .expect("paw")
                    .1
            })
            .fold(f32::INFINITY, f32::min);
        let lift = Vec3::Y * (floor + DROP_M - lowest) + offset;
        let (at, rot) = pose[REAR];
        let aba = Aba::new(
            Tree::cat(),
            settings,
            d3(turn * at + lift),
            (turn * rot).as_dquat().normalize(),
            &angles.iter().map(|a| f64::from(*a)).collect::<Vec<_>>(),
        );
        Self { aba }
    }

    pub fn segments(&mut self) -> Vec<SegmentState> {
        self.aba
            .states()
            .into_iter()
            .map(|(p, r, v, w)| SegmentState {
                pos: p.as_vec3(),
                rot: r.as_quat(),
                vel: v.as_vec3(),
                ang: w.as_vec3(),
            })
            .collect()
    }
}

impl Plant for AbaCat {
    fn sense(&mut self) -> Sensed {
        let weight = f64::from(BODY.total_mass) * self.aba.settings.gravity;
        Sensed {
            segments: self.segments(),
            load: std::array::from_fn(|leg| (self.aba.paw_forces[leg].y.max(0.0) / weight) as f32),
        }
    }

    fn step(&mut self, commands: &[Option<Command>], dt: f32) {
        for (i, cmd) in commands.iter().enumerate() {
            let hinge = BODY.segments[i].hinge;
            self.aba.drives[i] = match (cmd, hinge) {
                (Some(c), Some(h)) => Drive::Law {
                    k: f64::from(c.k),
                    c: f64::from(c.c),
                    theta_eq: f64::from(c.theta_eq),
                    group: Some(h.group),
                },
                _ => Drive::Free,
            };
        }
        self.aba.step(f64::from(dt));
    }
}

/// The bench's own stance hold, per radian per N·m of the hinge group's mean strength [E: the shipped
/// avian gains when the bench was built]. The bench's, not the shipped gains, so retuning those for avian does
/// not move the solver's tests; fitting the hold to the ABA cat will replace it.
pub const HOLD_STIFFNESS: f64 = 7.9;
/// The stance hold's damping time, c = k × this (s) [E: as `HOLD_STIFFNESS`].
pub const HOLD_DAMPING_S: f64 = 0.03;

/// `tree` standing on `obstacles` facing `yaw`, moved by `offset`: its root where `AbaCat::new` puts the
/// 18-body cat's, the limb hinges at `BODY`'s standing angles (by name) and the rest at rest, and every hinge
/// held there by the stance law, as the scale bench holds it: k = `HOLD_STIFFNESS` × the hinge group's
/// mean muscle strength (2.3 N·m where the hinge has no group, the bench's [E]), c = k × `HOLD_DAMPING_S`.
pub fn stance(tree: Tree, settings: Settings, obstacles: Vec<Obstacle>, offset: Vec3) -> Aba {
    let cat = AbaCat::new(settings, 0.0, 0.0, offset);
    let standing = BODY.standing_angles();
    let n = tree.links.len();
    let of = |name: &str| BODY.segments.iter().position(|s| s.name == name);
    let angles: Vec<f64> = tree
        .links
        .iter()
        .map(|l| of(&l.name).map_or(0.0, |i| f64::from(standing[i])))
        .collect();
    let groups: Vec<_> = tree
        .links
        .iter()
        .map(|l| {
            of(&l.name)
                .and_then(|i| BODY.segments[i].hinge)
                .map(|h| h.group)
        })
        .collect();
    let mut aba = Aba::new(tree, settings, cat.aba.root_at, cat.aba.root_rot, &angles);
    aba.obstacles = obstacles;
    for i in 1..n {
        let strength = groups[i].map_or(2.3, |g| {
            let s = muscle::strength(g);
            0.5 * (s.plus.tau_max + s.minus.tau_max)
        });
        let k = HOLD_STIFFNESS * f64::from(strength);
        aba.drives[i] = Drive::Law {
            k,
            c: k * HOLD_DAMPING_S,
            theta_eq: angles[i],
            group: None,
        };
    }
    aba
}

/// The ground under a point among the world's obstacles: the highest top below it (within 0.5 m above).
pub struct BoxGround<'a>(pub &'a [Obstacle]);

impl GroundProbe for BoxGround<'_> {
    fn height_above(&self, at: Vec3) -> Option<f32> {
        let p = d3(at);
        self.0
            .iter()
            .filter_map(|o| o.top_below(p, 0.5))
            .filter(|top| *top <= p.y + 0.5)
            .reduce(f64::max)
            .map(|top| (p.y - top) as f32)
    }
}

#[derive(Debug, Clone)]
pub struct Layout {
    /// The boxes; the first is the platform the scene's translations move.
    pub boxes: Vec<Obstacle>,
    /// The cat's spawn offset, and the height its paws start over.
    pub offset: Vec3,
    pub floor: f32,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            boxes: vec![ground()],
            offset: Vec3::ZERO,
            floor: 0.0,
        }
    }
}

/// A finished ABA run, as `physcat::Run`'s.
#[derive(Debug, Clone)]
pub struct AbaRun {
    pub telemetry: Telemetry,
    pub fell_at: Option<f32>,
    pub max_joint_gap: f32,
    pub max_penetration: f32,
    /// Wall time per physics step: the whole step (controller and record too), and the solver alone, s.
    pub step_seconds: f64,
    pub solver_seconds: f64,
    /// Per step: the share of hinges over their muscle cap.
    pub over_cap: Vec<f32>,
    /// Per step: the segments after it, the commands it ran and the ground's force on each paw.
    pub log: Vec<Step>,
}

/// One step's log.
#[derive(Debug, Clone)]
pub struct Step {
    pub segments: Vec<SegmentState>,
    pub commands: Vec<Option<Command>>,
    pub grf: [Vec3; 4],
}

/// Runs `scene` on the ABA with physcat's controller and `gains`, recording every step.
pub fn run(scene: &Scene, gains: Gains, settings: Settings, layout: &Layout) -> AbaRun {
    let body = &*BODY;
    let mut cat = AbaCat::new(settings, scene.yaw, layout.floor, layout.offset);
    cat.aba.obstacles = layout.boxes.clone();
    let standing_height = {
        let lowest: Vec<f32> = body
            .standing_paws()
            .iter()
            .zip(&body.legs)
            .map(|(c, segs)| {
                c.y - body.segments[*segs.last().expect("a leg")]
                    .paw
                    .expect("paw")
                    .1
            })
            .collect();
        body.com().y - lowest.iter().sum::<f32>() / 4.0
    };
    let mut controller = Controller::new(gains, standing_height);
    let dt = 1.0 / PHYSICS_HZ as f32;
    let steps = (f64::from(scene.seconds) * PHYSICS_HZ).round() as usize;
    let mut telemetry = Telemetry {
        version: SCHEMA_VERSION,
        scene: format!("{}-aba", scene.name),
        course: "physcat".into(),
        render_hz: PHYSICS_HZ as f32,
        fixed_hz: PHYSICS_HZ as f32,
        records: Vec::new(),
    };
    let mut last: LastPaws = None;
    let mut fell_at = None;
    let mut max_gap = 0.0f32;
    let mut max_pen = 0.0f32;
    let mut solver = 0.0;
    let mut over_cap = Vec::with_capacity(steps);
    let mut log = Vec::with_capacity(steps);
    let start = Instant::now();
    for step in 0..steps {
        let t = step as f32 / PHYSICS_HZ as f32;
        // Perturb: the platform's velocity, and pushes.
        let v = d3(platform_velocity(scene, t));
        if let Some(platform) = cat.aba.obstacles.first_mut() {
            platform.vel = v;
        }
        for (at, p) in &scene.perturbations {
            if let Perturbation::Push(dv) = p
                && t <= *at
                && *at < t + dt
            {
                cat.aba.push(&[REAR, FRONT], d3(*dv));
            }
        }
        let sensed = cat.sense();
        let commands = controller.step(&sensed, scene.intent(t));
        let s = &sensed.segments;
        let mut over = 0;
        let mut hinges = 0;
        for (i, cmd) in commands.iter().enumerate() {
            if let (Some(cmd), Some(h)) = (cmd, body.segments[i].hinge) {
                let (theta, rate) = control::hinge_angle(body, s, i);
                let tau = muscle::torque(*cmd, theta, rate);
                hinges += 1;
                if tau.abs() > muscle::cap(h.group, tau, theta, rate) {
                    over += 1;
                }
            }
        }
        over_cap.push(over as f32 / hinges.max(1) as f32);
        let tick = Instant::now();
        cat.step(&commands, dt);
        solver += tick.elapsed().as_secs_f64();
        let dv = v * f64::from(dt);
        if let Some(platform) = cat.aba.obstacles.first_mut() {
            platform.at += dv;
        }

        // Measure, as the harness's `measure`.
        let t = (step + 1) as f32 / PHYSICS_HZ as f32;
        let s = cat.segments();
        let tipped = [REAR, FRONT]
            .iter()
            .any(|i| (s[*i].rot * Vec3::Y).y < UPRIGHT_DEG.to_radians().cos());
        let off = s[REAR].pos.z.abs() > GROUND_WIDTH_M / 2.0
            || !(GROUND_X.0..GROUND_X.1).contains(&s[REAR].pos.x)
            || s[REAR].pos.y < layout.floor - 0.5;
        if (tipped || off) && fell_at.is_none() {
            fell_at = Some(t);
        }
        for (i, seg) in body.segments.iter().enumerate() {
            if let Some(p) = seg.parent {
                let from_parent = s[p].pos + s[p].rot * (seg.origin - body.segments[p].origin);
                max_gap = max_gap.max(from_parent.distance(s[i].pos));
            }
        }
        max_pen = max_pen.max(cat.aba.max_penetration as f32);
        let (bones, root) = bones(&s);
        let mut record = Record::from_bones(
            RecordKind::Fixed,
            t,
            &bones,
            root,
            Some(BodyRecord {
                position: s[REAR].pos,
                rotation: s[REAR].rot,
                velocity: s[REAR].vel,
            }),
            &BoxGround(&cat.aba.obstacles),
            &mut last,
        );
        record.state = "Physcat".into();
        telemetry.records.push(record);
        log.push(Step {
            segments: s,
            commands,
            grf: cat.aba.paw_forces.map(|f| f.as_vec3()),
        });
    }
    AbaRun {
        telemetry,
        fell_at,
        max_joint_gap: max_gap,
        max_penetration: max_pen,
        step_seconds: start.elapsed().as_secs_f64() / steps as f64,
        solver_seconds: solver / steps as f64,
        over_cap,
        log,
    }
}

/// The skeleton's bones on the segments and the root, as the harness's `bones` (private in `mod.rs`): each
/// bone at its rest offset in its segment's frame, the toe tips at their paw sphere's lowest point.
pub fn bones(s: &[SegmentState]) -> (Bones, Transform) {
    let body = &*BODY;
    let rest = rest_root_space();
    let f = s[REAR].rot * Vec3::NEG_Z;
    let root = Transform::from_translation(s[REAR].pos.with_y(0.0))
        .with_rotation(Quat::from_rotation_y((-f.x).atan2(-f.z)));
    let mut world: BTreeMap<String, Transform> = BTreeMap::new();
    let mut local = Vec::new();
    let tips: Vec<(&str, usize)> = LEGS
        .iter()
        .enumerate()
        .map(|(leg, (_, limb, side))| {
            let joint = match limb {
                Limb::Fore => "fore_contact",
                Limb::Hind => "hind_contact",
            };
            (bone_of(joint, *side).expect("contact bone").0, leg)
        })
        .collect();
    for def in BONES.iter() {
        let i = body.bone_segment[def.name];
        let r = rest[def.name];
        let mut t = Transform::from_translation(
            s[i].pos + s[i].rot * (r.translation - body.segments[i].origin),
        )
        .with_rotation(s[i].rot * r.rotation);
        if let Some((_, leg)) = tips.iter().find(|(n, _)| *n == def.name) {
            let (c, radius) = control::paw_centre(body, s, *leg);
            t.translation = c - Vec3::Y * radius;
        }
        let parent = def.parent.map_or(root, |p| world[p]);
        local.push((def.name, parent.rotation.inverse() * t.rotation));
        world.insert(def.name.to_string(), t);
    }
    (Bones { world, local }, root)
}

/// The skeleton's bones on any tree's links (the 31-body cat's too), and the root, for a record of a run
/// that has no `BODY` segments: each bone rides the body link named as its `BODY` segment (the limbs), or
/// else the nearest axial body link to its rest place (the 31-body cat's spine, neck, head and tail, each
/// link spanning its origin to twice its centre of mass). Toe tips sit at their paw sphere's lowest point.
pub fn tree_bones(aba: &mut Aba) -> (Bones, Transform) {
    let states = aba.states();
    let tree = &aba.tree;
    let rest = rest_root_space();
    let named: Vec<&str> = BODY.segments.iter().map(|s| s.name).collect();
    let axial: Vec<usize> = (0..tree.links.len())
        .filter(|&i| tree.links[i].is_body() && !named.contains(&tree.links[i].name.as_str()))
        .collect();
    let link_of = |bone: &str, at: DVec3| -> usize {
        let seg = BODY.segments[BODY.bone_segment[bone]].name;
        tree.links
            .iter()
            .position(|l| l.name == seg)
            .unwrap_or_else(|| {
                let off = |i: &usize| {
                    let l = &tree.links[*i];
                    let (a, b) = (l.origin, 2.0 * l.com - l.origin);
                    let t =
                        ((at - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0);
                    at.distance(a.lerp(b, t))
                };
                *axial
                    .iter()
                    .min_by(|x, y| off(x).total_cmp(&off(y)))
                    .expect("an axial link")
            })
    };
    let pose = |i: usize| (states[i].0.as_vec3(), states[i].1.as_quat());
    let (root_at, root_rot) = pose(0);
    let f = root_rot * Vec3::NEG_Z;
    let root = Transform::from_translation(root_at.with_y(0.0))
        .with_rotation(Quat::from_rotation_y((-f.x).atan2(-f.z)));
    let tips: Vec<(&str, usize)> = LEGS
        .iter()
        .enumerate()
        .map(|(leg, (_, limb, side))| {
            let joint = match limb {
                Limb::Fore => "fore_contact",
                Limb::Hind => "hind_contact",
            };
            (bone_of(joint, *side).expect("contact bone").0, leg)
        })
        .collect();
    let mut world: BTreeMap<String, Transform> = BTreeMap::new();
    let mut local = Vec::new();
    for def in BONES.iter() {
        let r = rest[def.name];
        let i = link_of(def.name, d3(r.translation));
        let (at, rot) = pose(i);
        let origin = tree.links[i].origin.as_vec3();
        let mut t = Transform::from_translation(at + rot * (r.translation - origin))
            .with_rotation(rot * r.rotation);
        if let Some((_, leg)) = tips.iter().find(|(n, _)| *n == def.name) {
            let paw = tree.links.iter().enumerate().find_map(|(k, l)| {
                l.shapes
                    .iter()
                    .find(|s| s.paw == Some(*leg))
                    .map(|s| (k, s))
            });
            if let Some((k, shape)) = paw {
                let (at, rot) = pose(k);
                let radius = shape
                    .collider
                    .shape_scaled()
                    .as_ball()
                    .map_or(0.0, |b| b.radius);
                t.translation = at + rot * shape.offset.as_vec3() - Vec3::Y * radius;
            }
        }
        let parent = def.parent.map_or(root, |p| world[p]);
        local.push((def.name, parent.rotation.inverse() * t.rotation));
        world.insert(def.name.to_string(), t);
    }
    (Bones { world, local }, root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physcat::gains;

    #[test]
    #[ignore = "smoke"]
    fn smoke_stand() {
        let mut scene = crate::physcat::scene("p-stand");
        scene.seconds = 4.0;
        let run = run(&scene, gains(), Settings::default(), &Layout::default());
        for r in run.telemetry.records.iter().step_by(48) {
            eprintln!("t {:.2} pelvis {:.4}", r.t, r.bones["pelvis"].at.y);
        }
        eprintln!(
            "fell {:?} gap {} pen {} step {:.3} ms solver {:.3} ms",
            run.fell_at,
            run.max_joint_gap,
            run.max_penetration,
            run.step_seconds * 1e3,
            run.solver_seconds * 1e3
        );
    }
}
