//! A reduced-coordinate prototype engine for physcat's cat, measured against avian (the brief: build it,
//! measure it, migrate nothing). `solver` is Featherstone's O(n) articulated-body algorithm (Featherstone
//! 2008, *Rigid Body Dynamics Algorithms*) with a velocity-level contact and limit solve; `harness` drives
//! physcat's own standing controller on it; `compare` runs both engines on the same scenes and writes the
//! report (`cargo test --release aba::compare -- --ignored`, with `PHYSCAT_ABA_OUT` set).

#![cfg(test)]

pub mod avian;
pub mod compare;
pub mod harness;
pub mod model;
pub mod solver;
pub mod spatial;
