//! Spatial vector algebra (Featherstone 2008, ch. 2), in world coordinates about the world origin, f64.
//! A motion is `[ω; v]` (v the velocity of the body point at the origin), a force `[n; f]` (n the moment
//! about the origin), and a spatial inertia the symmetric 6×6 `[[A, B], [Bᵀ, C]]`.

use bevy::math::{DMat3, DVec3};

/// A spatial motion vector.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Motion {
    pub w: DVec3,
    pub v: DVec3,
}

/// A spatial force vector.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Force {
    pub n: DVec3,
    pub f: DVec3,
}

/// A symmetric spatial (or articulated-body) inertia.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Inertia {
    pub a: DMat3,
    pub b: DMat3,
    pub c: DMat3,
}

/// `a·bᵀ`.
pub fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// The cross-product matrix of `v`: `skew(v)·u = v × u`.
pub fn skew(v: DVec3) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(0.0, v.z, -v.y),
        DVec3::new(-v.z, 0.0, v.x),
        DVec3::new(v.y, -v.x, 0.0),
    )
}

impl Motion {
    pub const ZERO: Self = Self {
        w: DVec3::ZERO,
        v: DVec3::ZERO,
    };

    /// `[w; v]`'s six numbers.
    pub fn to_array(self) -> [f64; 6] {
        let (w, v) = (self.w, self.v);
        [w.x, w.y, w.z, v.x, v.y, v.z]
    }

    /// A turn about the world axis `axis` through `at` (a hinge's motion subspace).
    pub fn turn(axis: DVec3, at: DVec3) -> Self {
        Self {
            w: axis,
            v: at.cross(axis),
        }
    }

    /// Velocity of the body point at `p`.
    pub fn at(&self, p: DVec3) -> DVec3 {
        self.v + self.w.cross(p)
    }

    /// `self ×m m` (eq. 2.31).
    pub fn cross_motion(&self, m: &Motion) -> Motion {
        Motion {
            w: self.w.cross(m.w),
            v: self.w.cross(m.v) + self.v.cross(m.w),
        }
    }

    /// `self ×* f` (eq. 2.32).
    pub fn cross_force(&self, f: &Force) -> Force {
        Force {
            n: self.w.cross(f.n) + self.v.cross(f.f),
            f: self.w.cross(f.f),
        }
    }
}

impl std::ops::Add for Motion {
    type Output = Motion;
    fn add(self, o: Motion) -> Motion {
        Motion {
            w: self.w + o.w,
            v: self.v + o.v,
        }
    }
}

impl std::ops::AddAssign for Motion {
    fn add_assign(&mut self, o: Motion) {
        self.w += o.w;
        self.v += o.v;
    }
}

impl std::ops::Neg for Motion {
    type Output = Motion;
    fn neg(self) -> Motion {
        Motion {
            w: -self.w,
            v: -self.v,
        }
    }
}

impl std::ops::Mul<f64> for Motion {
    type Output = Motion;
    fn mul(self, s: f64) -> Motion {
        Motion {
            w: self.w * s,
            v: self.v * s,
        }
    }
}

impl Force {
    pub const ZERO: Self = Self {
        n: DVec3::ZERO,
        f: DVec3::ZERO,
    };

    /// `[n; f]`'s six numbers.
    pub fn to_array(self) -> [f64; 6] {
        let (n, f) = (self.n, self.f);
        [n.x, n.y, n.z, f.x, f.y, f.z]
    }

    /// A linear force `f` acting at `p`.
    pub fn at(p: DVec3, f: DVec3) -> Self {
        Self { n: p.cross(f), f }
    }

    /// The power of this force on motion `m`.
    pub fn dot(&self, m: &Motion) -> f64 {
        self.n.dot(m.w) + self.f.dot(m.v)
    }
}

impl std::ops::Add for Force {
    type Output = Force;
    fn add(self, o: Force) -> Force {
        Force {
            n: self.n + o.n,
            f: self.f + o.f,
        }
    }
}

impl std::ops::AddAssign for Force {
    fn add_assign(&mut self, o: Force) {
        self.n += o.n;
        self.f += o.f;
    }
}

impl std::ops::Sub for Force {
    type Output = Force;
    fn sub(self, o: Force) -> Force {
        Force {
            n: self.n - o.n,
            f: self.f - o.f,
        }
    }
}

impl std::ops::Neg for Force {
    type Output = Force;
    fn neg(self) -> Force {
        Force {
            n: -self.n,
            f: -self.f,
        }
    }
}

impl std::ops::Mul<f64> for Force {
    type Output = Force;
    fn mul(self, s: f64) -> Force {
        Force {
            n: self.n * s,
            f: self.f * s,
        }
    }
}

impl Inertia {
    pub const ZERO: Self = Self {
        a: DMat3::ZERO,
        b: DMat3::ZERO,
        c: DMat3::ZERO,
    };

    /// A rigid body of `mass` with its centre of mass at `com` and inertia `ic` about it, world axes
    /// (eq. 2.63, shifted to the origin).
    pub fn body(mass: f64, com: DVec3, ic: DMat3) -> Self {
        let cx = skew(com);
        Self {
            a: ic + cx * cx.transpose() * mass,
            b: cx * mass,
            c: DMat3::IDENTITY * mass,
        }
    }

    pub fn mul(&self, m: &Motion) -> Force {
        Force {
            n: self.a * m.w + self.b * m.v,
            f: self.b.transpose() * m.w + self.c * m.v,
        }
    }

    /// `self − u·uᵀ/d`, `u` a force (the articulated-inertia update, eq. 7.40).
    pub fn minus_outer(&self, u: &Force, d: f64) -> Self {
        Self {
            a: self.a - outer(u.n, u.n) / d,
            b: self.b - outer(u.n, u.f) / d,
            c: self.c - outer(u.f, u.f) / d,
        }
    }

    /// The motion `m` with `self·m = f`, by the Schur complement on the linear block.
    pub fn solve(&self, f: &Force) -> Motion {
        self.factor().solve(f)
    }

    /// The inverses `solve` takes, for solving many forces against one inertia.
    pub fn factor(&self) -> Factored {
        let ci = self.c.inverse();
        let schur = self.a - self.b * ci * self.b.transpose();
        Factored {
            ci,
            schur_inv: schur.inverse(),
            b: self.b,
            bt: self.b.transpose(),
        }
    }
}

/// An inertia's `solve`, its inverses worked out once (`Inertia::factor`).
#[derive(Debug, Clone, Copy)]
pub struct Factored {
    ci: DMat3,
    schur_inv: DMat3,
    b: DMat3,
    bt: DMat3,
}

impl Factored {
    /// The motion `m` with `inertia·m = f`, by the Schur complement on the linear block.
    pub fn solve(&self, f: &Force) -> Motion {
        let w = self.schur_inv * (f.n - self.b * (self.ci * f.f));
        let v = self.ci * (f.f - self.bt * w);
        Motion { w, v }
    }
}

impl std::ops::AddAssign for Inertia {
    fn add_assign(&mut self, o: Inertia) {
        self.a += o.a;
        self.b += o.b;
        self.c += o.c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_inertia_gives_momentum_and_solves_back() {
        let (m, c) = (2.0, DVec3::new(0.3, -0.2, 0.5));
        let ic = DMat3::from_diagonal(DVec3::new(0.01, 0.02, 0.03));
        let i = Inertia::body(m, c, ic);
        let mo = Motion {
            w: DVec3::new(0.4, -1.0, 0.2),
            v: DVec3::new(1.0, 0.5, -0.3),
        };
        let h = i.mul(&mo);
        // Linear momentum is m times the centre of mass's velocity.
        assert!((h.f - mo.at(c) * m).length() < 1e-12);
        // Angular momentum about the origin: c × p + I_c ω.
        assert!((h.n - (c.cross(h.f) + ic * mo.w)).length() < 1e-12);
        let back = i.solve(&h);
        assert!((back.w - mo.w).length() < 1e-9 && (back.v - mo.v).length() < 1e-9);
    }
}
