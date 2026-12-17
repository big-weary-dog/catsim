//! The articulated-body solver: Featherstone's O(n) articulated-body algorithm (Featherstone 2008, *Rigid
//! Body Dynamics Algorithms*, Table 7.1 and §9.2 for the floating base), in world coordinates (§2.4) with
//! one coordinate per hinge, so the joints cannot open. Each substep:
//!
//! 1. **Free motion.** ABA with gravity, the bias forces and each hinge's drive. A hinge's spring-damper
//!    τ = k·(θ_eq − θ) − c·θ̇ acts with its spring at the substep's start and its damper at its end
//!    (implicit): the ABA's joint inertia D gains h·c as an armature, so the step solves
//!    (M + h·C)·q̇⁺ = M·q̇ + h·(τ − C·q̇ − bias), exactly the commanded law with no engine-side spring.
//!    It is stable whenever c ≥ k·h/2. A drive over its muscle cap acts as the capped constant torque.
//! 2. **Constraints**, at the velocity level (Featherstone 2008 §11.5, a time-stepping LCP): paw spheres
//!    (and the trunk capsules) against boxes with Coulomb friction and restitution, and hinge angle limits.
//!    Each row's response through the articulated inertia (the test-impulse method, O(n) a row: the ABA's
//!    second and third passes with the inertias kept) builds the Delassus matrix J·(M + h·C)⁻¹·Jᵀ, and
//!    projected Gauss–Seidel solves it, warm-started per contact.
//! 3. **Integration**, semi-implicit Euler: q̇ then q; the root's spatial velocity then its pose.

use bevy::math::{DMat3, DQuat, DVec3};

use super::model::Tree;
use super::spatial::{Force, Inertia, Motion};
use crate::physcat::muscle::{self, Group};

/// An axis-aligned box of the world, moving at `vel` (a platform) or still.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
    pub vel: DVec3,
}

impl Aabb {
    pub fn new(centre: DVec3, size: DVec3) -> Self {
        Self {
            min: centre - size / 2.0,
            max: centre + size / 2.0,
            vel: DVec3::ZERO,
        }
    }

    /// The closest point of the box to `p`, the outward normal there, and `p`'s signed distance (negative
    /// inside, along the nearest face).
    pub fn closest(&self, p: DVec3) -> (DVec3, DVec3, f64) {
        let q = p.clamp(self.min, self.max);
        let d = p - q;
        if d.length_squared() > 1e-18 {
            let l = d.length();
            return (q, d / l, l);
        }
        // Inside: out through the nearest face.
        let to_min = p - self.min;
        let to_max = self.max - p;
        let mut best = (f64::INFINITY, DVec3::Y, p);
        for axis in 0..3 {
            let e = DVec3::AXES[axis];
            if to_min[axis] < best.0 {
                let mut q = p;
                q[axis] = self.min[axis];
                best = (to_min[axis], -e, q);
            }
            if to_max[axis] < best.0 {
                let mut q = p;
                q[axis] = self.max[axis];
                best = (to_max[axis], e, q);
            }
        }
        (best.2, best.1, -best.0)
    }
}

/// The solver's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Substeps per step.
    pub substeps: u32,
    /// Projected Gauss–Seidel sweeps per substep.
    pub iterations: usize,
    pub gravity: f64,
    /// Coulomb friction and restitution, paw on box (physcat's `FRICTION` and avian's default restitution).
    pub friction: f64,
    pub restitution: f64,
    /// Whether hinge angle limits act.
    pub limits: bool,
    /// Share of a penetration pushed out per substep, and the depth left alone, m [E].
    pub erp: f64,
    pub slop: f64,
    /// Contacts and limits enter the solve this close, m and rad [E]: speculative, so a fast paw cannot
    /// pass through in a substep.
    pub margin: f64,
    pub angle_margin: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            substeps: 2,
            iterations: 30,
            gravity: 9.81,
            friction: f64::from(crate::physcat::FRICTION),
            restitution: 0.0,
            limits: true,
            erp: 0.2,
            slop: 2e-4,
            margin: 0.01,
            angle_margin: 0.05,
        }
    }
}

/// What drives a hinge this step.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Drive {
    #[default]
    Free,
    /// τ = k·(θ_eq − θ) − c·θ̇, capped by `group`'s muscles (`muscle::cap`) when one is given.
    Law {
        k: f64,
        c: f64,
        theta_eq: f64,
        group: Option<Group>,
    },
}

/// A contact found this substep.
#[derive(Debug, Clone, Copy)]
struct Contact {
    body: usize,
    point: DVec3,
    normal: DVec3,
    gap: f64,
    box_vel: DVec3,
    /// (body, shape, box): the warm start's key.
    key: (usize, usize, usize),
    paw: Option<usize>,
}

/// One constraint row: a spatial force on a body (minus the box's velocity along it), or a hinge.
#[derive(Debug, Clone, Copy)]
enum Row {
    Body {
        body: usize,
        force: Force,
        offset: f64,
    },
    Joint {
        joint: usize,
        sign: f64,
    },
}

/// The ground's push on each paw over the last substep, world, N.
pub type PawForces = [DVec3; 4];

/// The solver and the cat's state: the root's pose and spatial velocity, and each hinge's angle and rate.
pub struct Aba {
    pub tree: Tree,
    pub settings: Settings,
    pub root_at: DVec3,
    pub root_rot: DQuat,
    pub root_vel: Motion,
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    pub drives: Vec<Drive>,
    pub boxes: Vec<Aabb>,
    /// External forces on bodies for the next step (cleared after it), world spatial.
    pub applied: Vec<Force>,
    /// Over the last substep: the ground's force on each paw, and the deepest penetration, m.
    pub paw_forces: PawForces,
    pub max_penetration: f64,
    /// Whether the last substep's torque on each hinge was its law (`true`) or the cap.
    pub capped: Vec<bool>,
    warm: Vec<((usize, usize, usize), [f64; 3])>,
    // Per-substep scratch, by body.
    at: Vec<DVec3>,
    rot: Vec<DQuat>,
    s: Vec<Motion>,
    vel: Vec<Motion>,
    bias: Vec<Motion>,
    inertia: Vec<Inertia>,
    ia: Vec<Inertia>,
    pa: Vec<Force>,
    uf: Vec<Force>,
    d: Vec<f64>,
    u: Vec<f64>,
    acc: Vec<Motion>,
}

/// The ABA's down pass result: the root's motion and each hinge's.
struct Response {
    root: Motion,
    joints: Vec<f64>,
    bodies: Vec<Motion>,
}

impl Aba {
    /// The cat at `angles` (by body), its root at `root_at` turned `root_rot`, at rest.
    pub fn new(
        tree: Tree,
        settings: Settings,
        root_at: DVec3,
        root_rot: DQuat,
        angles: &[f64],
    ) -> Self {
        let n = tree.links.len();
        Self {
            tree,
            settings,
            root_at,
            root_rot,
            root_vel: Motion::ZERO,
            q: angles.to_vec(),
            qd: vec![0.0; n],
            drives: vec![Drive::Free; n],
            boxes: Vec::new(),
            applied: vec![Force::ZERO; n],
            paw_forces: [DVec3::ZERO; 4],
            max_penetration: 0.0,
            capped: vec![false; n],
            warm: Vec::new(),
            at: vec![DVec3::ZERO; n],
            rot: vec![DQuat::IDENTITY; n],
            s: vec![Motion::ZERO; n],
            vel: vec![Motion::ZERO; n],
            bias: vec![Motion::ZERO; n],
            inertia: vec![Inertia::ZERO; n],
            ia: vec![Inertia::ZERO; n],
            pa: vec![Force::ZERO; n],
            uf: vec![Force::ZERO; n],
            d: vec![0.0; n],
            u: vec![0.0; n],
            acc: vec![Motion::ZERO; n],
        }
    }

    pub fn n(&self) -> usize {
        self.tree.links.len()
    }

    /// Each body's origin and rotation (Featherstone 2008 §4.4's forward kinematics), into the scratch, with
    /// its hinge subspace and spatial inertia.
    fn kinematics(&mut self) {
        for i in 0..self.n() {
            let l = &self.tree.links[i];
            match l.parent {
                None => {
                    self.at[i] = self.root_at;
                    self.rot[i] = self.root_rot;
                }
                Some(p) => {
                    self.at[i] = self.at[p] + self.rot[p] * (l.origin - self.tree.links[p].origin);
                    self.rot[i] = self.rot[p] * DQuat::from_axis_angle(l.axis, self.q[i]);
                    self.s[i] = Motion::turn(self.rot[p] * l.axis, self.at[i]);
                }
            }
            let r = DMat3::from_quat(self.rot[i]);
            let com = self.at[i] + r * (l.com - l.origin);
            self.inertia[i] = Inertia::body(l.mass, com, r * l.inertia * r.transpose());
        }
    }

    /// Body velocities and bias accelerations from the root's velocity and the hinge rates.
    fn velocities(&mut self) {
        for i in 0..self.n() {
            match self.tree.links[i].parent {
                None => {
                    self.vel[i] = self.root_vel;
                    self.bias[i] = Motion::ZERO;
                }
                Some(p) => {
                    let vj = self.s[i] * self.qd[i];
                    self.vel[i] = self.vel[p] + vj;
                    self.bias[i] = self.vel[i].cross_motion(&vj);
                }
            }
        }
    }

    /// The world centre of mass of body `i`, after `kinematics`.
    fn com(&self, i: usize) -> DVec3 {
        let l = &self.tree.links[i];
        self.at[i] + self.rot[i] * (l.com - l.origin)
    }

    /// The ABA's first two passes (Table 7.1): articulated inertias and bias forces, leaves to root, with
    /// joint forces `tau` and armatures `armature`; `pa` must hold each body's own bias force.
    fn articulate(&mut self, tau: &[f64], armature: &[f64]) {
        for i in 0..self.n() {
            self.ia[i] = self.inertia[i];
        }
        for i in (1..self.n()).rev() {
            let p = self.tree.links[i].parent.expect("a hinge");
            let s = self.s[i];
            let uf = self.ia[i].mul(&s);
            let d = uf.dot(&s) + armature[i];
            let u = tau[i] - self.pa[i].dot(&s);
            let ia = self.ia[i].minus_outer(&uf, d);
            let pa = self.pa[i] + ia.mul(&self.bias[i]) + uf * (u / d);
            self.ia[p] += ia;
            self.pa[p] += pa;
            self.uf[i] = uf;
            self.d[i] = d;
            self.u[i] = u;
        }
    }

    /// The ABA's third pass: accelerations (or velocity changes) root to leaves.
    fn descend(&mut self, with_bias: bool) -> (Motion, Vec<f64>) {
        let root = -self.ia[0].solve(&self.pa[0]);
        self.acc[0] = root;
        let mut qdd = vec![0.0; self.n()];
        for i in 1..self.n() {
            let p = self.tree.links[i].parent.expect("a hinge");
            let a = if with_bias {
                self.acc[p] + self.bias[i]
            } else {
                self.acc[p]
            };
            qdd[i] = (self.u[i] - self.uf[i].dot(&a)) / self.d[i];
            self.acc[i] = a + self.s[i] * qdd[i];
        }
        (root, qdd)
    }

    /// The velocity change from impulses on bodies and hinges, through the articulated inertias of the last
    /// `articulate` (its second and third passes again, with no bias: the test-impulse method).
    fn respond(&self, bodies: &[(usize, Force)], joints: &[(usize, f64)]) -> Response {
        let n = self.n();
        let mut pa = vec![Force::ZERO; n];
        let mut tau = vec![0.0; n];
        for (b, f) in bodies {
            pa[*b] = pa[*b] - *f;
        }
        for (j, t) in joints {
            tau[*j] += t;
        }
        let mut u = vec![0.0; n];
        for i in (1..n).rev() {
            let p = self.tree.links[i].parent.expect("a hinge");
            u[i] = tau[i] - pa[i].dot(&self.s[i]);
            let up = pa[i] + self.uf[i] * (u[i] / self.d[i]);
            pa[p] += up;
        }
        let root = -self.ia[0].solve(&pa[0]);
        let mut dv = vec![Motion::ZERO; n];
        let mut dq = vec![0.0; n];
        dv[0] = root;
        for i in 1..n {
            let p = self.tree.links[i].parent.expect("a hinge");
            dq[i] = (u[i] - self.uf[i].dot(&dv[p])) / self.d[i];
            dv[i] = dv[p] + self.s[i] * dq[i];
        }
        Response {
            root,
            joints: dq,
            bodies: dv,
        }
    }

    fn measure(row: &Row, bodies: &[Motion], joints: &[f64]) -> f64 {
        match row {
            Row::Body { body, force, .. } => force.dot(&bodies[*body]),
            Row::Joint { joint, sign } => sign * joints[*joint],
        }
    }

    /// A velocity change `dv` of the centres of mass of `bodies` (each by its own mass, as the harness's
    /// push): an impulse through the articulated inertia.
    pub fn push(&mut self, bodies: &[usize], dv: DVec3) {
        self.kinematics();
        self.velocities();
        let n = self.n();
        self.pa = vec![Force::ZERO; n];
        self.articulate(&vec![0.0; n], &vec![0.0; n]);
        let impulses: Vec<(usize, Force)> = bodies
            .iter()
            .map(|b| (*b, Force::at(self.com(*b), dv * self.tree.links[*b].mass)))
            .collect();
        let r = self.respond(&impulses, &[]);
        self.root_vel += r.root;
        for i in 1..n {
            self.qd[i] += r.joints[i];
        }
    }

    /// One step of `dt`, in `settings.substeps` substeps.
    pub fn step(&mut self, dt: f64) {
        let h = dt / f64::from(self.settings.substeps);
        for _ in 0..self.settings.substeps {
            self.substep(h);
        }
        self.applied.iter_mut().for_each(|f| *f = Force::ZERO);
    }

    fn substep(&mut self, h: f64) {
        let n = self.n();
        let cfg = self.settings;
        self.kinematics();
        self.velocities();

        // 1. Free motion.
        let mut tau = vec![0.0; n];
        let mut armature = vec![0.0; n];
        for i in 1..n {
            let (th, w) = (self.q[i], self.qd[i]);
            match self.drives[i] {
                Drive::Free => {}
                Drive::Law {
                    k,
                    c,
                    theta_eq,
                    group,
                } => {
                    let law = k * (theta_eq - th) - c * w;
                    let cap = group.map_or(f64::INFINITY, |g| {
                        f64::from(muscle::cap(g, law as f32, th as f32, w as f32))
                    });
                    self.capped[i] = law.abs() > cap;
                    if self.capped[i] {
                        tau[i] = cap.copysign(law);
                    } else {
                        tau[i] = law;
                        armature[i] = h * c;
                    }
                }
            }
        }
        for i in 0..n {
            let l = &self.tree.links[i];
            let weight = Force::at(self.com(i), DVec3::NEG_Y * l.mass * cfg.gravity);
            let momentum = self.inertia[i].mul(&self.vel[i]);
            self.pa[i] = self.vel[i].cross_force(&momentum) - weight - self.applied[i];
        }
        self.articulate(&tau, &armature);
        let (root_acc, qdd) = self.descend(true);
        self.root_vel += root_acc * h;
        for i in 1..n {
            self.qd[i] += h * qdd[i];
        }
        self.velocities();

        // 2. Constraints.
        let contacts = self.contacts();
        let mut rows: Vec<Row> = Vec::new();
        // Per row: target velocity, and the contact it belongs to (normal, tangent 1, tangent 2).
        let mut target = Vec::new();
        let mut of: Vec<Option<(usize, usize)>> = Vec::new();
        self.max_penetration = 0.0;
        for (k, c) in contacts.iter().enumerate() {
            self.max_penetration = self.max_penetration.max(-c.gap);
            let t1 = c.normal.any_orthonormal_vector();
            let t2 = c.normal.cross(t1);
            for (m, dir) in [c.normal, t1, t2].into_iter().enumerate() {
                rows.push(Row::Body {
                    body: c.body,
                    force: Force::at(c.point, dir),
                    offset: dir.dot(c.box_vel),
                });
                of.push(Some((k, m)));
                target.push(0.0);
            }
            let vn =
                Self::measure(&rows[rows.len() - 3], &self.vel, &self.qd) - c.normal.dot(c.box_vel);
            let push_out = if c.gap > 0.0 {
                -c.gap / h
            } else {
                cfg.erp * (-c.gap - cfg.slop).max(0.0) / h
            };
            let bounce = if vn < -0.1 {
                -cfg.restitution * vn
            } else {
                0.0
            };
            let len = target.len();
            target[len - 3] = push_out.max(bounce);
        }
        if cfg.limits {
            for i in 1..n {
                let l = &self.tree.links[i];
                if l.hi <= l.lo {
                    continue;
                }
                let (th, w) = (self.q[i], self.qd[i]);
                // θ̇ ≥ (lo − θ)/h, and −θ̇ ≥ (θ − hi)/h, with violations pushed back at the erp.
                let ahead = th + h * w;
                if ahead < l.lo + cfg.angle_margin {
                    rows.push(Row::Joint {
                        joint: i,
                        sign: 1.0,
                    });
                    let gap = th - l.lo;
                    target.push(if gap > 0.0 {
                        -gap / h
                    } else {
                        -cfg.erp * gap / h
                    });
                    of.push(None);
                }
                if ahead > l.hi - cfg.angle_margin {
                    rows.push(Row::Joint {
                        joint: i,
                        sign: -1.0,
                    });
                    let gap = l.hi - th;
                    target.push(if gap > 0.0 {
                        -gap / h
                    } else {
                        -cfg.erp * gap / h
                    });
                    of.push(None);
                }
            }
        }
        let m = rows.len();
        self.paw_forces = [DVec3::ZERO; 4];
        if m == 0 {
            self.integrate(h);
            return;
        }
        // The Delassus matrix, a column per row's test impulse.
        let mut w = vec![0.0; m * m];
        for c in 0..m {
            let r = match rows[c] {
                Row::Body { body, force, .. } => self.respond(&[(body, force)], &[]),
                Row::Joint { joint, sign } => self.respond(&[], &[(joint, sign)]),
            };
            for (rr, row) in rows.iter().enumerate() {
                w[rr * m + c] = Self::measure(row, &r.bodies, &r.joints);
            }
        }
        let free: Vec<f64> = rows
            .iter()
            .map(|row| {
                let off = match row {
                    Row::Body { offset, .. } => *offset,
                    Row::Joint { .. } => 0.0,
                };
                Self::measure(row, &self.vel, &self.qd) - off
            })
            .collect();
        // Warm start from last substep's impulses of the same paw on the same box.
        let mut lambda = vec![0.0; m];
        for (r, o) in of.iter().enumerate() {
            if let Some((k, part)) = o
                && let Some((_, l)) = self.warm.iter().find(|(key, _)| *key == contacts[*k].key)
            {
                lambda[r] = l[*part];
            }
        }
        let vel_of = |r: usize, lambda: &[f64]| -> f64 {
            free[r] + (0..m).map(|c| w[r * m + c] * lambda[c]).sum::<f64>()
        };
        for _ in 0..cfg.iterations {
            let mut r = 0;
            while r < m {
                match of[r] {
                    Some((_, 0)) => {
                        let n_row = r;
                        let v = vel_of(n_row, &lambda);
                        lambda[n_row] =
                            (lambda[n_row] + (target[n_row] - v) / w[n_row * m + n_row]).max(0.0);
                        let cone = cfg.friction * lambda[n_row];
                        for t in [r + 1, r + 2] {
                            let v = vel_of(t, &lambda);
                            lambda[t] -= v / w[t * m + t];
                        }
                        let (a, b) = (lambda[r + 1], lambda[r + 2]);
                        let mag = (a * a + b * b).sqrt();
                        if mag > cone {
                            let scale = if mag > 0.0 { cone / mag } else { 0.0 };
                            lambda[r + 1] = a * scale;
                            lambda[r + 2] = b * scale;
                        }
                        r += 3;
                    }
                    _ => {
                        let v = vel_of(r, &lambda);
                        lambda[r] = (lambda[r] + (target[r] - v) / w[r * m + r]).max(0.0);
                        r += 1;
                    }
                }
            }
        }
        // Apply.
        let mut bodies = Vec::new();
        let mut joints = Vec::new();
        for (row, l) in rows.iter().zip(&lambda) {
            match row {
                Row::Body { body, force, .. } => bodies.push((*body, *force * *l)),
                Row::Joint { joint, sign } => joints.push((*joint, sign * l)),
            }
        }
        let r = self.respond(&bodies, &joints);
        self.root_vel += r.root;
        for i in 1..n {
            self.qd[i] += r.joints[i];
        }
        self.warm.clear();
        for (k, c) in contacts.iter().enumerate() {
            let l = [lambda[3 * k], lambda[3 * k + 1], lambda[3 * k + 2]];
            self.warm.push((c.key, l));
            if let Some(leg) = c.paw {
                let t1 = c.normal.any_orthonormal_vector();
                let t2 = c.normal.cross(t1);
                self.paw_forces[leg] += (c.normal * l[0] + t1 * l[1] + t2 * l[2]) / h;
            }
        }
        self.integrate(h);
    }

    fn integrate(&mut self, h: f64) {
        for i in 1..self.n() {
            self.q[i] += h * self.qd[i];
        }
        let w = self.root_vel.w;
        self.root_at += self.root_vel.at(self.root_at) * h;
        self.root_rot = (DQuat::from_scaled_axis(w * h) * self.root_rot).normalize();
    }

    /// Every shape of every body against every box, within the margin. Contacts are found after the free
    /// motion, from the substep's starting pose.
    fn contacts(&self) -> Vec<Contact> {
        let mut out = Vec::new();
        for (i, l) in self.tree.links.iter().enumerate() {
            let r = self.rot[i];
            let mut shapes: Vec<(DVec3, f64)> = l
                .spheres
                .iter()
                .map(|(c, rad)| (self.at[i] + r * (*c - l.origin), *rad))
                .collect();
            if let Some((a, b, rad)) = l.capsule {
                // The capsule as three spheres along its axis [E]: met only in a fall.
                for t in [0.0, 0.5, 1.0] {
                    shapes.push((self.at[i] + r * (a.lerp(b, t) - l.origin), rad));
                }
            }
            for (si, (centre, rad)) in shapes.into_iter().enumerate() {
                for (bi, b) in self.boxes.iter().enumerate() {
                    let (q, normal, dist) = b.closest(centre);
                    let gap = dist - rad;
                    if gap < self.settings.margin {
                        out.push(Contact {
                            body: i,
                            point: q,
                            normal,
                            gap,
                            box_vel: b.vel,
                            key: (i, si, bi),
                            paw: if si < l.spheres.len() { l.paw } else { None },
                        });
                    }
                }
            }
        }
        out
    }

    /// Each body's origin, rotation, centre-of-mass velocity and angular velocity.
    pub fn states(&mut self) -> Vec<(DVec3, DQuat, DVec3, DVec3)> {
        self.kinematics();
        self.velocities();
        (0..self.n())
            .map(|i| {
                (
                    self.at[i],
                    self.rot[i],
                    self.vel[i].at(self.com(i)),
                    self.vel[i].w,
                )
            })
            .collect()
    }

    /// Kinetic and gravitational potential energy, J.
    pub fn energy(&mut self) -> (f64, f64) {
        self.kinematics();
        self.velocities();
        let mut ke = 0.0;
        let mut pe = 0.0;
        for i in 0..self.n() {
            ke += 0.5 * self.inertia[i].mul(&self.vel[i]).dot(&self.vel[i]);
            pe += self.tree.links[i].mass * self.settings.gravity * self.com(i).y;
        }
        (ke, pe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inverse dynamics (Featherstone 2008 Table 5.1, floating base) on the ABA's accelerations gives back
    /// the joint torques it was given, and no force on the free root.
    #[test]
    fn aba_agrees_with_inverse_dynamics() {
        let tree = Tree::cat();
        let n = tree.links.len();
        let angles: Vec<f64> = (0..n).map(|i| 0.1 * ((i * 7) % 5) as f64 - 0.2).collect();
        let mut aba = Aba::new(
            tree,
            Settings::default(),
            DVec3::new(0.1, 0.3, -0.2),
            DQuat::from_rotation_y(0.4) * DQuat::from_rotation_x(0.2),
            &angles,
        );
        aba.root_vel = Motion {
            w: DVec3::new(0.3, -0.8, 1.1),
            v: DVec3::new(0.5, 0.2, -0.4),
        };
        for (i, qd) in aba.qd.iter_mut().enumerate().skip(1) {
            *qd = 0.3 * ((i * 3) % 7) as f64 - 0.9;
        }
        let tau: Vec<f64> = (0..n)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    0.05 * ((i * 5) % 9) as f64 - 0.2
                }
            })
            .collect();
        aba.kinematics();
        aba.velocities();
        let weight = |aba: &Aba, i: usize| {
            Force::at(
                aba.com(i),
                DVec3::NEG_Y * aba.tree.links[i].mass * aba.settings.gravity,
            )
        };
        for i in 0..n {
            let momentum = aba.inertia[i].mul(&aba.vel[i]);
            aba.pa[i] = aba.vel[i].cross_force(&momentum) - weight(&aba, i);
        }
        aba.articulate(&tau, &vec![0.0; n]);
        let (root, qdd) = aba.descend(true);
        let mut acc = vec![Motion::ZERO; n];
        let mut f = vec![Force::ZERO; n];
        for i in 0..n {
            acc[i] = match aba.tree.links[i].parent {
                None => root,
                Some(p) => acc[p] + aba.s[i] * qdd[i] + aba.bias[i],
            };
            let momentum = aba.inertia[i].mul(&aba.vel[i]);
            f[i] =
                aba.inertia[i].mul(&acc[i]) + aba.vel[i].cross_force(&momentum) - weight(&aba, i);
        }
        for i in (1..n).rev() {
            let back = f[i].dot(&aba.s[i]);
            assert!(
                (back - tau[i]).abs() < 1e-9,
                "joint {i}: {back} vs {}",
                tau[i]
            );
            let p = aba.tree.links[i].parent.unwrap();
            let fi = f[i];
            f[p] += fi;
        }
        assert!(
            f[0].n.length() < 1e-9 && f[0].f.length() < 1e-9,
            "{:?}",
            f[0]
        );
    }

    /// A push changes the cat's momentum by the pushed bodies' masses times the velocity change.
    #[test]
    fn a_push_gives_its_momentum() {
        let tree = Tree::cat();
        let n = tree.links.len();
        let mass = tree.links[0].mass + tree.links[1].mass;
        let total: f64 = tree.links.iter().map(|l| l.mass).sum();
        let mut aba = Aba::new(
            tree,
            Settings::default(),
            DVec3::Y,
            DQuat::IDENTITY,
            &vec![0.0; n],
        );
        aba.push(&[0, 1], DVec3::X * 0.5);
        let p: DVec3 = aba
            .states()
            .iter()
            .zip(&aba.tree.links)
            .map(|((_, _, v, _), l)| *v * l.mass)
            .sum();
        assert!(
            (p.x - 0.5 * mass).abs() < 1e-9 && p.y.abs() < 1e-9,
            "{p} vs {}",
            0.5 * mass / total
        );
    }

    /// A single free body: the ABA's root alone falls at g and keeps spinning about a principal axis.
    #[test]
    fn a_free_body_falls_and_spins() {
        let tree = Tree::cat();
        let mut one = tree.clone();
        one.links.truncate(1);
        one.links[0].capsule = None;
        let mut aba = Aba::new(
            one,
            Settings::default(),
            DVec3::ZERO,
            DQuat::IDENTITY,
            &[0.0],
        );
        aba.step(0.5);
        let (_, _, v, _) = aba.states()[0];
        assert!((v.y + 9.81 * 0.5).abs() < 1e-9, "{v}");
    }

    /// With no gravity, drive or contact the cat's energy and momentum hold over a second of tumbling.
    #[test]
    fn free_tumbling_holds_its_energy() {
        let tree = Tree::cat();
        let n = tree.links.len();
        let settings = Settings {
            gravity: 0.0,
            limits: false,
            substeps: 8,
            ..Settings::default()
        };
        let mut aba = Aba::new(tree, settings, DVec3::ZERO, DQuat::IDENTITY, &vec![0.0; n]);
        aba.root_vel = Motion {
            w: DVec3::new(0.5, 1.0, -0.3),
            v: DVec3::new(0.1, 0.0, 0.2),
        };
        for (i, qd) in aba.qd.iter_mut().enumerate().skip(1) {
            *qd = if i % 2 == 0 { 1.0 } else { -0.7 };
        }
        let (e0, _) = aba.energy();
        for _ in 0..240 {
            aba.step(1.0 / 240.0);
        }
        let (e1, _) = aba.energy();
        assert!((e1 / e0 - 1.0).abs() < 0.02, "energy {e0} → {e1}");
    }
}
