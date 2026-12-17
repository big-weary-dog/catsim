//! A minimal own reduced-coordinate solver: Featherstone's articulated-body algorithm (Featherstone 2008,
//! *Rigid Body Dynamics Algorithms*, ch. 7 and 9, floating base) with spatial quantities in world
//! coordinates about the world origin, one coordinate per hinge, so the joints can't open.
//!
//! - Hinge motors are spring-dampers solved implicitly: a step of semi-implicit Euler at the end-of-step
//!   angle and rate adds `h·c + h²·k` to the joint's articulated inertia (as an armature).
//! - Angle limits are a one-sided spring of `LIMIT_STIFFNESS` times the hinge's own, inside the same
//!   implicit term [E].
//! - Paws meet the ground with penalty springs: a normal spring-damper and a tangential spring to where the
//!   contact stuck, capped at the Coulomb cone (the anchor slides with it) [E]. These are explicit, so they
//!   set the substep.

use bevy::math::{Quat, Vec3};
use nalgebra::{Matrix3, Matrix6, UnitQuaternion, Vector3, Vector6};

use crate::model::{self, Seg};
use crate::{CONTROL_HZ, FRICTION, Sim};

type V3 = Vector3<f64>;
type V6 = Vector6<f64>;
type M6 = Matrix6<f64>;

const G: f64 = 9.81;
/// Paw contact: normal and tangential stiffness, N/m, and damping, N·s/m [E: about 0.5 mm of sink under a
/// quarter of body weight].
const CONTACT_K: f64 = 2.0e4;
const CONTACT_C: f64 = 20.0;
/// Angle limit stiffness, as a multiple of the hinge's own [E].
const LIMIT_STIFFNESS: f64 = 10.0;

fn v3(v: Vec3) -> V3 {
    V3::new(v.x.into(), v.y.into(), v.z.into())
}

fn skew(v: &V3) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Spatial motion cross product matrix, `[ω; v]` ordering.
fn crm(v: &V6) -> M6 {
    let w = skew(&v.fixed_rows::<3>(0).into_owned());
    let u = skew(&v.fixed_rows::<3>(3).into_owned());
    let mut m = M6::zeros();
    m.fixed_view_mut::<3, 3>(0, 0).copy_from(&w);
    m.fixed_view_mut::<3, 3>(3, 0).copy_from(&u);
    m.fixed_view_mut::<3, 3>(3, 3).copy_from(&w);
    m
}

/// Spatial force cross product matrix, `−crm(v)ᵀ`.
fn crf(v: &V6) -> M6 {
    -crm(v).transpose()
}

/// Spatial inertia about the world origin of mass `m` at `c` with inertia `ic` about `c` (world axes).
fn spatial_inertia(m: f64, c: &V3, ic: &Matrix3<f64>) -> M6 {
    let cx = skew(c);
    let mut i = M6::zeros();
    i.fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&(ic + m * cx * cx.transpose()));
    i.fixed_view_mut::<3, 3>(0, 3).copy_from(&(m * cx));
    i.fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&(m * cx.transpose()));
    i.fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&(Matrix3::identity() * m));
    i
}

fn force_at(point: &V3, f: &V3) -> V6 {
    let mut s = V6::zeros();
    s.fixed_rows_mut::<3>(0).copy_from(&point.cross(f));
    s.fixed_rows_mut::<3>(3).copy_from(f);
    s
}

fn angular(v: &V6) -> V3 {
    v.fixed_rows::<3>(0).into_owned()
}

fn linear(v: &V6) -> V3 {
    v.fixed_rows::<3>(3).into_owned()
}

/// Each body's frame from the root's and the hinge angles; parents come first.
fn kinematics(
    segs: &[Seg],
    root_at: V3,
    root_rot: UnitQuaternion<f64>,
    angle: &[f64],
    at: &mut [V3],
    rot: &mut [UnitQuaternion<f64>],
) {
    for (i, seg) in segs.iter().enumerate() {
        match seg.parent {
            None => {
                at[i] = root_at;
                rot[i] = root_rot;
            }
            Some(p) => {
                at[i] = at[p] + rot[p] * v3(seg.origin - segs[p].origin);
                rot[i] = rot[p]
                    * UnitQuaternion::from_axis_angle(
                        &nalgebra::Unit::new_normalize(v3(seg.axis)),
                        angle[i],
                    );
            }
        }
    }
}

/// The hinge's motion subspace: turning about world axis `a` through `at`.
fn subspace(a: &V3, at: &V3) -> V6 {
    let mut s = V6::zeros();
    s.fixed_rows_mut::<3>(0).copy_from(a);
    s.fixed_rows_mut::<3>(3).copy_from(&at.cross(a));
    s
}

pub struct Aba {
    segs: Vec<Seg>,
    substeps: u32,
    /// The root body's frame and spatial velocity (about the world origin).
    root_at: V3,
    root_rot: UnitQuaternion<f64>,
    root_vel: V6,
    angle: Vec<f64>,
    rate: Vec<f64>,
    /// Each paw's stuck point on the ground, while it touches.
    anchors: Vec<Option<V3>>,
    // Per-substep scratch, by body.
    at: Vec<V3>,
    rot: Vec<UnitQuaternion<f64>>,
    s: Vec<V6>,
    vel: Vec<V6>,
    bias_acc: Vec<V6>,
    ia: Vec<M6>,
    pa: Vec<V6>,
    u_vec: Vec<V6>,
    d: Vec<f64>,
    u: Vec<f64>,
    acc: Vec<V6>,
}

impl Aba {
    pub fn new(segs: &[Seg], substeps: u32) -> Self {
        let n = segs.len();
        let start = model::start(segs);
        let (at, rot) = start[0];
        Self {
            segs: segs.to_vec(),
            substeps,
            root_at: v3(at),
            root_rot: UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
                rot.w.into(),
                rot.x.into(),
                rot.y.into(),
                rot.z.into(),
            )),
            root_vel: V6::zeros(),
            angle: segs.iter().map(|s| f64::from(s.stand)).collect(),
            rate: vec![0.0; n],
            anchors: vec![None; n],
            at: vec![V3::zeros(); n],
            rot: vec![UnitQuaternion::identity(); n],
            s: vec![V6::zeros(); n],
            vel: vec![V6::zeros(); n],
            bias_acc: vec![V6::zeros(); n],
            ia: vec![M6::zeros(); n],
            pa: vec![V6::zeros(); n],
            u_vec: vec![V6::zeros(); n],
            d: vec![0.0; n],
            u: vec![0.0; n],
            acc: vec![V6::zeros(); n],
        }
    }

    fn substep(&mut self, h: f64, targets: &[f64]) {
        let n = self.segs.len();
        kinematics(
            &self.segs,
            self.root_at,
            self.root_rot,
            &self.angle,
            &mut self.at,
            &mut self.rot,
        );
        // Velocities, bias accelerations, inertias and bias forces, root to leaves.
        for i in 0..n {
            let seg = &self.segs[i];
            let r = self.rot[i].to_rotation_matrix();
            let com = self.at[i] + r * v3(seg.com_local());
            let local =
                Matrix3::from_iterator(seg.inertia.to_cols_array().iter().map(|x| f64::from(*x)));
            let ic = r.matrix() * local * r.matrix().transpose();
            let m = f64::from(seg.mass);
            self.ia[i] = spatial_inertia(m, &com, &ic);
            match seg.parent {
                None => {
                    self.vel[i] = self.root_vel;
                    self.bias_acc[i] = V6::zeros();
                }
                Some(p) => {
                    let a = self.rot[p] * v3(seg.axis);
                    let s = subspace(&a, &self.at[i]);
                    self.s[i] = s;
                    let vj = s * self.rate[i];
                    self.vel[i] = self.vel[p] + vj;
                    self.bias_acc[i] = crm(&self.vel[i]) * vj;
                }
            }
            let mut external = force_at(&com, &V3::new(0.0, -m * G, 0.0));
            if let Some((c, radius)) = seg.paw {
                let centre = self.at[i] + r * v3(c - seg.origin);
                let point = centre - V3::new(0.0, radius.into(), 0.0);
                let sink = f64::from(radius) - centre.y;
                if sink > 0.0 {
                    let v = linear(&self.vel[i]) + angular(&self.vel[i]).cross(&point);
                    let normal = (CONTACT_K * sink - CONTACT_C * v.y).max(0.0);
                    let anchor = self.anchors[i].get_or_insert(point);
                    let mut slip = point - *anchor;
                    slip.y = 0.0;
                    let mut tangent = -CONTACT_K * slip - CONTACT_C * V3::new(v.x, 0.0, v.z);
                    let cone = f64::from(FRICTION) * normal;
                    if tangent.norm() > cone {
                        tangent *= cone / tangent.norm();
                        *anchor = point + tangent / CONTACT_K;
                    }
                    external += force_at(&point, &V3::new(tangent.x, normal, tangent.z));
                } else {
                    self.anchors[i] = None;
                }
            }
            self.pa[i] = crf(&self.vel[i]) * (self.ia[i] * self.vel[i]) - external;
        }
        // Articulated inertias, leaves to root.
        for i in (1..n).rev() {
            let seg = &self.segs[i];
            let p = seg.parent.expect("a hinge");
            let (k, c) = (f64::from(seg.k), f64::from(seg.c));
            let (lo, hi) = (f64::from(seg.lo), f64::from(seg.hi));
            let th = self.angle[i];
            let w = self.rate[i];
            let mut stiff = k;
            let mut tau = k * (targets[i] - th - h * w) - c * w;
            let limit = (k * LIMIT_STIFFNESS).max(1.0);
            for edge in [lo, hi] {
                if (edge == lo && th < lo) || (edge == hi && th > hi) {
                    stiff += limit;
                    tau += limit * (edge - th - h * w);
                }
            }
            let s = self.s[i];
            let uv = self.ia[i] * s;
            let d = s.dot(&uv) + h * c + h * h * stiff;
            let u = tau - s.dot(&self.pa[i]);
            let ia = self.ia[i] - uv * uv.transpose() / d;
            let pa = self.pa[i] + ia * self.bias_acc[i] + uv * (u / d);
            self.ia[p] += ia;
            self.pa[p] += pa;
            self.u_vec[i] = uv;
            self.d[i] = d;
            self.u[i] = u;
        }
        // Accelerations, root to leaves.
        let root_acc = -self.ia[0]
            .cholesky()
            .expect("root articulated inertia")
            .solve(&self.pa[0]);
        self.acc[0] = root_acc;
        for i in 1..n {
            let p = self.segs[i].parent.expect("a hinge");
            let a = self.acc[p] + self.bias_acc[i];
            let qdd = (self.u[i] - self.u_vec[i].dot(&a)) / self.d[i];
            self.acc[i] = a + self.s[i] * qdd;
            self.rate[i] += h * qdd;
            self.angle[i] += h * self.rate[i];
        }
        // The root: semi-implicit Euler on its spatial velocity, then its frame.
        self.root_vel += h * root_acc;
        let w = angular(&self.root_vel);
        let v = linear(&self.root_vel) + w.cross(&self.root_at);
        self.root_at += h * v;
        self.root_rot = UnitQuaternion::from_scaled_axis(w * h) * self.root_rot;
    }
}

impl Sim for Aba {
    fn step(&mut self, t: f32) {
        let targets: Vec<f64> = (0..self.segs.len())
            .map(|i| f64::from(model::target(&self.segs, i, t)))
            .collect();
        let h = 1.0 / (CONTROL_HZ * f64::from(self.substeps));
        for _ in 0..self.substeps {
            self.substep(h, &targets);
        }
    }

    fn poses(&self) -> Vec<(Vec3, Quat)> {
        let (at, rot) = self.frames();
        at.iter()
            .zip(&rot)
            .map(|(a, r)| {
                (
                    Vec3::new(a.x as f32, a.y as f32, a.z as f32),
                    Quat::from_xyzw(r.i as f32, r.j as f32, r.k as f32, r.w as f32),
                )
            })
            .collect()
    }

    fn push(&mut self, dv: Vec3) {
        let mut add = V6::zeros();
        add.fixed_rows_mut::<3>(3).copy_from(&v3(dv));
        self.root_vel += add;
    }

    fn velocities(&self) -> Vec<Vec3> {
        let (at, rot) = self.frames();
        let mut vel = vec![V6::zeros(); self.segs.len()];
        let mut out = Vec::with_capacity(self.segs.len());
        for (i, seg) in self.segs.iter().enumerate() {
            vel[i] = match seg.parent {
                None => self.root_vel,
                Some(p) => vel[p] + subspace(&(rot[p] * v3(seg.axis)), &at[i]) * self.rate[i],
            };
            let com = at[i] + rot[i] * v3(seg.com_local());
            let v = linear(&vel[i]) + angular(&vel[i]).cross(&com);
            out.push(Vec3::new(v.x as f32, v.y as f32, v.z as f32));
        }
        out
    }
}

impl Aba {
    fn frames(&self) -> (Vec<V3>, Vec<UnitQuaternion<f64>>) {
        let n = self.segs.len();
        let (mut at, mut rot) = (vec![V3::zeros(); n], vec![UnitQuaternion::identity(); n]);
        kinematics(
            &self.segs,
            self.root_at,
            self.root_rot,
            &self.angle,
            &mut at,
            &mut rot,
        );
        (at, rot)
    }
}
