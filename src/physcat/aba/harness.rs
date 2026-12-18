//! The ABA's side of physcat's plant seam: `AbaCat` steps physcat's cat (or any `Tree`) on the solver as a
//! `Plant`, so `physcat::run`, the gate and the game run on it as they run on avian. `stance` is the
//! scale bench's stance hold, and `tree_bones` the skeleton on any tree's links.

use std::collections::BTreeMap;

use bevy::math::DVec3;
use bevy::prelude::*;

use super::ankles::Ankles;
use super::caps::Caps;
use super::model::{Tree, d3};
use super::solver::{Aba, Drive, Settings};
use super::spatial::Force;
use super::world::Obstacle;
use crate::cat::skeleton::{BONES, rest_root_space};
use crate::physcat::PHYSICS_HZ;
use crate::physcat::body::BODY;
use crate::physcat::control::SegmentState;
use crate::physcat::muscle::{Command, Group};
use crate::physcat::plant::{BoxGround, Plant};
use crate::telemetry::joints::{LEGS, Limb, bone_of};
use crate::telemetry::record::{Bones, GroundProbe};
#[cfg(test)]
use {crate::physcat::body::REAR, crate::physcat::muscle};

/// A cat on the ABA, as a `Plant`. Its bodies are the tree's links (for `Tree::cat`, `BODY`'s segments).
#[derive(Clone)]
pub struct AbaCat {
    pub aba: Aba,
    /// Each link's hinge group, whose strength caps its drive (`None`: uncapped).
    pub groups: Vec<Option<Group>>,
    weight: f64,
}

impl AbaCat {
    /// `tree` at `angles` (by link), its root at `root_at` turned `root_rot`, at rest, on `obstacles`.
    pub fn new(
        tree: Tree,
        settings: Settings,
        root: (Vec3, Quat),
        angles: &[f32],
        groups: Vec<Option<Group>>,
        obstacles: Vec<Obstacle>,
    ) -> Self {
        let weight = tree.links.iter().map(|l| l.mass).sum::<f64>() * settings.gravity;
        let mut aba = Aba::new(
            tree,
            settings,
            d3(root.0),
            root.1.as_dquat().normalize(),
            &angles.iter().map(|a| f64::from(*a)).collect::<Vec<_>>(),
        );
        aba.obstacles = obstacles;
        if settings.caps == Caps::Ankles {
            let ankles = Ankles::new(&aba.tree, &aba.q);
            aba.actuators = Some(Box::new(ankles));
        }
        Self {
            aba,
            groups,
            weight,
        }
    }

    /// physcat's cat (`Tree::cat`) at `angles` (by segment), its rear half at `root`, each hinge capped by
    /// its group.
    pub fn cat(
        settings: Settings,
        root: (Vec3, Quat),
        angles: &[f32],
        obstacles: Vec<Obstacle>,
    ) -> Self {
        let groups = BODY
            .segments
            .iter()
            .map(|s| s.hinge.map(|h| h.group))
            .collect();
        Self::new(Tree::cat(), settings, root, angles, groups, obstacles)
    }
}

impl Plant for AbaCat {
    fn states(&mut self) -> Vec<SegmentState> {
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

    fn drive(&mut self, commands: &[Option<Command>]) {
        for (i, cmd) in commands.iter().enumerate() {
            // A hinge its muscle rows drive takes the law as their excitation, its own drive left free.
            let law = cmd.as_ref().map(|c| {
                (
                    f64::from(c.k),
                    f64::from(c.c),
                    f64::from(c.theta_eq),
                    f64::from(c.theta_dot_ref),
                )
            });
            if let Some(actuators) = self.aba.actuators.as_mut()
                && actuators.take_law(i, law)
            {
                self.aba.drives[i] = Drive::Free;
                continue;
            }
            // The damper's reference rate rides beside the law (`Aba::theta_dot_ref`); zero with no command.
            self.aba.theta_dot_ref[i] = cmd.as_ref().map_or(0.0, |c| f64::from(c.theta_dot_ref));
            self.aba.drives[i] = match cmd {
                Some(c) if self.aba.tree.links[i].parent.is_some() => Drive::Law {
                    k: f64::from(c.k),
                    c: f64::from(c.c),
                    theta_eq: f64::from(c.theta_eq),
                    group: self.groups[i],
                },
                _ => Drive::Free,
            };
        }
    }

    fn push(&mut self, bodies: &[usize], dv: Vec3) {
        self.aba.push(bodies, d3(dv));
    }

    fn set_force(&mut self, body: usize, force: Vec3) {
        // Through the centre of mass; `applied` is cleared by each step, so it is set again before each.
        let (at, rot, ..) = self.aba.states()[body];
        let l = &self.aba.tree.links[body];
        self.aba.applied[body] = Force::at(at + rot * (l.com - l.origin), d3(force));
    }

    fn set_platform_velocity(&mut self, v: Vec3) {
        if let Some(platform) = self.aba.obstacles.first_mut() {
            platform.vel = d3(v);
        }
    }

    fn step(&mut self) {
        self.aba.step(1.0 / PHYSICS_HZ);
        if let Some(platform) = self.aba.obstacles.first_mut() {
            platform.at += platform.vel / PHYSICS_HZ;
        }
    }

    fn paws(&self) -> ([f32; 4], [Vec3; 4]) {
        let f = self.aba.paw_forces;
        (
            std::array::from_fn(|leg| (f[leg].y.max(0.0) / self.weight) as f32),
            f.map(|f| f.as_vec3()),
        )
    }

    fn ground(&mut self, f: &mut dyn FnMut(&dyn GroundProbe)) {
        f(&BoxGround(&self.aba.obstacles));
    }

    fn max_penetration(&self) -> Option<f32> {
        Some(self.aba.max_penetration as f32)
    }
}

#[cfg(test)]
/// The bench's own stance hold, per radian per N·m of the hinge group's mean strength [E: the shipped
/// avian gains when the bench was built]. The bench's, not the shipped gains, so retuning those for avian does
/// not move the solver's tests; fitting the hold to the ABA cat will replace it.
pub const HOLD_STIFFNESS: f64 = 7.9;
/// The stance hold's damping time, c = k × this (s) [E: as `HOLD_STIFFNESS`].
#[cfg(test)]
pub const HOLD_DAMPING_S: f64 = 0.03;

#[cfg(test)]
/// `tree` standing on `obstacles`, moved by `offset`: its root where physcat's harness spawns the 18-body
/// cat's rear half (`physcat::standing`), the limb hinges at `BODY`'s standing angles (by name) and the rest at rest, and every hinge
/// held there by the stance law, as the scale bench holds it: k = `HOLD_STIFFNESS` × the hinge group's
/// mean muscle strength (2.3 N·m where the hinge has no group, the bench's [E]), c = k × `HOLD_DAMPING_S`.
/// A slung scapula's sling joints are left undriven, held by its passive sling (`Tree::sling`).
pub fn stance(tree: Tree, settings: Settings, obstacles: Vec<Obstacle>, offset: Vec3) -> Aba {
    let (at, rot) = crate::physcat::standing(0.0, crate::physcat::DROP_M, 0.0, offset).pose[REAR];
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
    let springs = tree.sling(settings.gravity);
    let mut aba = Aba::new(tree, settings, d3(at), rot.as_dquat().normalize(), &angles);
    aba.obstacles = obstacles;
    // A slung scapula hangs in its passive sling, its sling joints undriven.
    aba.springs = springs;
    for i in 1..n {
        if aba.tree.is_sling(i) {
            continue;
        }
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
