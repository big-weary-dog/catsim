//! physcat's reduced-coordinate engine (REPORT.md: the prototype's measurements and the migration plan).
//! `solver` is Featherstone's O(n) articulated-body algorithm (Featherstone 2008, *Rigid Body Dynamics
//! Algorithms*) with a velocity-level contact and limit solve; `model` is the cat it steps (physcat's
//! 18-body `BODY` or the 31-body `anatomy31`); `caps` is what its muscle-driven hinges can pull (`muscle::cap`'s lumped strengths, or the Hill units);
//! `world` is the obstacles it meets, through avian's
//! narrowphase; `harness` is its side of the plant seam (`AbaCat`, a `physcat::plant::Plant`), so the
//! learned walk, the trainer's exam and the game run on it.

pub mod ankles;
pub mod caps;
#[cfg(test)]
mod golden;
pub mod harness;
pub mod model;
pub mod solver;
pub mod spatial;
pub mod world;
