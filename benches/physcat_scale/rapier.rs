//! rapier3d 0.36 multibody joints: the cat as one reduced-coordinate articulation (a free root and one
//! coordinate per hinge), so its joints can't open. Rapier forms the dense joint-space mass matrix and
//! LU-factors it each step (`Multibody::inv_augmented_mass`), O(n³) in the coordinates, rather than running
//! the O(n) articulated-body algorithm; contacts are solved against it in its soft-step iterations. Hinge motors are
//! rapier's force-based spring-dampers (N·m/rad, N·m·s/rad), solved implicitly with the contacts.

use bevy::math::{Quat, Vec3};
use rapier3d::glamx;
use rapier3d::prelude::*;

use crate::model::{self, Seg};
use catsim::bench::FRICTION;

use crate::{CONTROL_HZ, Sim};

fn v(a: Vec3) -> Vector {
    Vector::new(a.x, a.y, a.z)
}

pub struct Rapier {
    world: PhysicsWorld,
    segs: Vec<Seg>,
    bodies: Vec<RigidBodyHandle>,
    joints: Vec<Option<MultibodyJointHandle>>,
}

impl Rapier {
    /// `iterations`: rapier's solver iterations per step (its substeps); `pgs`: inner PGS passes each.
    pub fn new(segs: &[Seg], iterations: usize, pgs: usize) -> Self {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::new(0.0, -9.81, 0.0);
        world.integration_parameters.dt = (1.0 / CONTROL_HZ) as f32;
        world.integration_parameters.num_solver_iterations = iterations;
        world.integration_parameters.num_internal_pgs_iterations = pgs;
        let ground =
            InteractionGroups::new(Group::GROUP_2, Group::GROUP_1, InteractionTestMode::And);
        let cat = InteractionGroups::new(Group::GROUP_1, Group::GROUP_2, InteractionTestMode::And);
        world.insert(
            RigidBodyBuilder::fixed().translation(Vector::new(0.0, -0.5, 0.0)),
            ColliderBuilder::cuboid(50.0, 0.5, 50.0)
                .friction(FRICTION)
                .collision_groups(ground),
        );
        let start = model::start(segs);
        let mut bodies = Vec::new();
        for (s, (at, rot)) in segs.iter().zip(&start) {
            let r = glamx::Rot3::from_xyzw(rot.x, rot.y, rot.z, rot.w);
            let body = RigidBodyBuilder::dynamic()
                .pose(Pose::from_parts(v(*at), r))
                .can_sleep(false)
                .additional_mass_properties(MassProperties::with_inertia_matrix(
                    v(s.com_local()),
                    s.mass,
                    glamx::Mat3::from_cols_array(&s.inertia.to_cols_array()),
                ));
            let h = world.insert_body(body);
            if let Some((c, r)) = s.paw {
                world.insert_collider(
                    ColliderBuilder::ball(r)
                        .translation(v(c - s.origin))
                        .density(0.0)
                        .friction(FRICTION)
                        .collision_groups(cat),
                    Some(h),
                );
            }
            bodies.push(h);
        }
        let mut joints = vec![None; segs.len()];
        for (i, s) in segs.iter().enumerate() {
            let Some(p) = s.parent else { continue };
            let joint = RevoluteJointBuilder::new(v(s.axis))
                .local_anchor1(v(s.origin - segs[p].origin))
                .local_anchor2(Vector::ZERO)
                .limits([s.lo, s.hi])
                .motor_model(MotorModel::ForceBased)
                .motor_position(s.stand, s.k, s.c)
                .contacts_enabled(false);
            joints[i] = world.insert_multibody_joint(bodies[p], bodies[i], joint);
        }
        // Multibody links start at zero coordinates: turn the hinges to their standing angles.
        let links: Vec<(usize, f32)> = (0..segs.len())
            .filter(|i| joints[*i].is_some())
            .map(|i| {
                let link = world.multibody_joints.rigid_body_link(bodies[i]);
                (link.expect("a link").id, segs[i].stand)
            })
            .collect();
        let (mb, _) = world
            .multibody_joints
            .get_mut(joints[1].expect("a hinge"))
            .expect("multibody");
        let mut disp = vec![0.0; mb.ndofs()];
        for (link, stand) in links {
            disp[mb.link(link).expect("link").assembly_id()] = stand;
        }
        mb.apply_displacements(&disp);
        mb.forward_kinematics(&world.bodies, true);
        mb.update_rigid_bodies(&mut world.bodies, true);
        Self {
            world,
            segs: segs.to_vec(),
            bodies,
            joints,
        }
    }
}

impl Sim for Rapier {
    fn step(&mut self, t: f32) {
        for (i, h) in self.joints.iter().enumerate() {
            let Some(h) = h else { continue };
            let target = model::target(&self.segs, i, t);
            let (mb, link) = self.world.multibody_joints.get_mut(*h).expect("joint");
            let s = &self.segs[i];
            mb.link_mut(link)
                .expect("link")
                .joint
                .data
                .set_motor_position(JointAxis::AngX, target, s.k, s.c);
        }
        self.world.step();
    }

    fn poses(&mut self) -> Vec<(Vec3, Quat)> {
        self.bodies
            .iter()
            .map(|h| {
                let p = self.world.bodies[*h].position();
                let t = p.translation;
                let r = p.rotation;
                (
                    Vec3::new(t.x, t.y, t.z),
                    Quat::from_xyzw(r.x, r.y, r.z, r.w),
                )
            })
            .collect()
    }

    fn push(&mut self, dv: Vec3) {
        let (mb, _) = self
            .world
            .multibody_joints
            .get_mut(self.joints[1].expect("a hinge"))
            .expect("multibody");
        let mut vel = mb.generalized_velocity_mut();
        vel[0] += dv.x;
        vel[1] += dv.y;
        vel[2] += dv.z;
    }

    fn velocities(&mut self) -> Vec<Vec3> {
        self.bodies
            .iter()
            .map(|h| {
                let l = self.world.bodies[*h].linvel();
                Vec3::new(l.x, l.y, l.z)
            })
            .collect()
    }
}
