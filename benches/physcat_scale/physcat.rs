//! The bench's avian and ABA engines: physcat's own (`catsim::bench`), each stepped through physcat's
//! plant seam (`Plant`) with the bench's cats converted to what the engine takes.
//!
//! - avian: physcat's `AvianCat` (one body per segment, XPBD revolute joints with spring-damper motors set
//!   by `muscle::motor_setting`), on a `Body` built from the cat's `Seg`s: paw spheres, no trunk capsules,
//!   angle limits on, motors uncapped (the bench's hold is not a muscle law).
//! - ABA: physcat's reduced-coordinate solver (`AbaCat`, `src/physcat/aba/REPORT.md`) on a `Tree` built
//!   from the `Seg`s, paw spheres only, its drives uncapped.
//!
//! Both stand on physcat's ground (`ground()`), and every hinge holds `model::target` with the `Seg`'s k
//! and c, as the rapier engine does.

use std::collections::HashMap;

use bevy::math::{Quat, Vec3};
use catsim::bench::{
    AbaCat, AvianCat, BODY, Body, Command, FRICTION, Group, Hinge, Link, PHYSICS_HZ, Passive,
    Plant, Rig, Segment, Settings, Shape, Tree, avian_app, ground,
};

use crate::model::{self, Seg};
use crate::{CONTROL_HZ, STEPS_PER_FRAME, Sim};

/// A physcat plant holding a bench cat.
pub struct PlantSim<P: Plant> {
    plant: P,
    segs: Vec<Seg>,
    all: Vec<usize>,
}

impl<P: Plant> PlantSim<P> {
    fn new(plant: P, segs: &[Seg]) -> Self {
        assert_eq!(PHYSICS_HZ, CONTROL_HZ, "the bench steps at physcat's rate");
        Self {
            plant,
            segs: segs.to_vec(),
            all: (0..segs.len()).collect(),
        }
    }
}

impl<P: Plant> Sim for PlantSim<P> {
    fn step(&mut self, t: f32) {
        let commands: Vec<Option<Command>> = self
            .segs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                s.parent.map(|_| Command {
                    k: s.k,
                    c: s.c,
                    theta_eq: model::target(&self.segs, i, t),
                    theta_dot_ref: 0.0,
                })
            })
            .collect();
        self.plant.drive(&commands);
        self.plant.step();
    }

    fn poses(&mut self) -> Vec<(Vec3, Quat)> {
        self.plant
            .states()
            .into_iter()
            .map(|s| (s.pos, s.rot))
            .collect()
    }

    fn push(&mut self, dv: Vec3) {
        self.plant.push(&self.all, dv);
    }

    fn velocities(&mut self) -> Vec<Vec3> {
        self.plant.states().into_iter().map(|s| s.vel).collect()
    }
}

/// A hinge's group: `BODY`'s where the segment is one of physcat's, else the lumbar group (the axial
/// hinges'). Only names the hinge: the bench's motors are uncapped.
fn group(name: &str) -> Group {
    BODY.segments
        .iter()
        .find(|s| s.name == name)
        .and_then(|s| s.hinge)
        .map_or(Group::Lumbar, |h| h.group)
}

/// The paws in order: each paw segment's leg index.
fn legs(segs: &[Seg]) -> Vec<Option<usize>> {
    let mut next = 0;
    segs.iter()
        .map(|s| {
            s.paw.map(|_| {
                next += 1;
                next - 1
            })
        })
        .collect()
}

/// `segs` as physcat's `Body` (leaked: `AvianCat` takes a `'static` body).
fn body(segs: &[Seg]) -> &'static Body {
    let leg = legs(segs);
    let mut legs: [Vec<usize>; 4] = Default::default();
    let segments = segs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if let Some(l) = leg[i] {
                legs[l].push(i);
            }
            Segment {
                name: Box::leak(s.name.clone().into_boxed_str()),
                parent: s.parent,
                origin: s.origin,
                mass: s.mass,
                com: s.com,
                inertia: s.inertia,
                hinge: s.parent.map(|_| Hinge {
                    axis: s.axis,
                    lo: s.lo,
                    hi: s.hi,
                    group: group(&s.name),
                }),
                paw: s.paw,
                pad: None,
                leg: leg[i],
            }
        })
        .collect();
    Box::leak(Box::new(Body {
        segments,
        bone_segment: HashMap::new(),
        legs,
        total_mass: model::total_mass(segs),
    }))
}

/// physcat's `AvianCat` with the cat, at `substeps` × `passes`.
pub fn avian(segs: &[Seg], substeps: u32, passes: usize) -> PlantSim<AvianCat> {
    let cat = AvianCat::new(
        body(segs),
        &model::start(segs),
        None,
        &[ground()],
        Rig {
            substeps,
            joint_passes: passes,
            trunk: false,
            caps: false,
            ..Rig::default()
        },
    );
    PlantSim::new(cat, segs)
}

/// `segs` as the ABA's `Tree`: one link per body, its paw sphere its only shape.
fn tree(segs: &[Seg]) -> Tree {
    let leg = legs(segs);
    let links = segs
        .iter()
        .enumerate()
        .map(|(i, s)| Link {
            name: s.name.clone(),
            parent: s.parent,
            origin: s.origin.as_dvec3(),
            mass: f64::from(s.mass),
            com: s.com.as_dvec3(),
            inertia: s.inertia.as_dmat3(),
            axis: s.axis.as_dvec3(),
            lo: f64::from(s.lo),
            hi: f64::from(s.hi),
            slide: false,
            passive: Passive::NONE,
            carry_cap: false,
            shapes: s
                .paw
                .map(|(c, r)| Shape {
                    collider: avian3d::prelude::Collider::sphere(r),
                    offset: (c - s.origin).as_dvec3(),
                    friction: avian3d::prelude::Friction::new(FRICTION),
                    restitution: avian3d::prelude::Restitution::default(),
                    paw: leg[i],
                })
                .into_iter()
                .collect(),
        })
        .collect();
    Tree { links }
}

/// physcat's `AbaCat` with the cat, at `substeps` (the rest of the solver's settings its defaults).
pub fn aba(segs: &[Seg], substeps: u32) -> PlantSim<AbaCat> {
    let start = model::start(segs);
    let angles: Vec<f32> = segs.iter().map(|s| s.stand).collect();
    let cat = AbaCat::new(
        tree(segs),
        Settings {
            substeps,
            ..Settings::default()
        },
        start[0],
        &angles,
        vec![None; segs.len()],
        vec![ground()],
    );
    PlantSim::new(cat, segs)
}

/// avian's app with nothing in it but physcat's ground: the cost of stepping its schedule, ms per frame
/// (the quietest of `repeats` runs of `frames` frames).
pub fn empty_avian_ms_per_frame(substeps: u32, frames: usize, repeats: usize) -> f64 {
    use avian3d::prelude::*;
    (0..repeats)
        .map(|_| {
            let mut app = avian_app(CONTROL_HZ, substeps, |_| {});
            let g = ground();
            app.world_mut().spawn((
                RigidBody::Kinematic,
                g.collider,
                Position(g.at.as_vec3()),
                Rotation(g.rot.as_quat()),
            ));
            let clock = std::time::Instant::now();
            for _ in 0..frames * STEPS_PER_FRAME {
                app.update();
            }
            clock.elapsed().as_secs_f64() * 1e3 / frames as f64
        })
        .fold(f64::INFINITY, f64::min)
}
