//! The hybrid walk (owner decision 18 Dec): the muscled physics cat tracks the measured joint-angle reference
//! with balance feedback, after Coros et al. 2011 (`controller`). The rhythm is the measured gait table's
//! (`clock`), the angles the open cat kinematics data's (`reference`, #128). No playback and no root forces:
//! the cat moves only through hinge torques and contacts.
//!
//! `run` steps its own harness on physcat's plant (`spawn`, `Plant::drive`/`step`/`paws`, the fall rule
//! `trunk_tilted`), recording every step for `measure` (the checks) and `draw` (the clips). The scenes are
//! `h-walk` (0.4 m/s) and `h-trot` (1.0 m/s, the trot rows' first speed), 20 s each from a quiet stand.

pub mod clock;
pub mod controller;
pub mod draw;
pub mod measure;
pub mod reference;
#[cfg(test)]
mod tests;

use bevy::prelude::*;

use super::control::SegmentState;
use super::plant::{Engine, Layout};
use super::{COURSE_YAW, DROP_M, PHYSICS_HZ, Scene, spawn, trunk_tilted};
use controller::{Controller, Decision, Settings};

/// Standing before the speed ramp starts, s.
pub const STAND_S: f32 = 1.0;
/// The speed ramp from standing, m/s² [E] (walk review §3.3).
pub const RAMP_MPS2: f32 = 0.15;
/// The scenes' length, s.
pub const SCENE_S: f32 = 20.0;
pub const WALK_MPS: f32 = 0.4;
pub const TROT_MPS: f32 = 1.0;

/// The hybrid scenes: stand `STAND_S`, ramp at `RAMP_MPS2`, hold.
pub fn scene(name: &str) -> Scene {
    let v = match name {
        "h-walk" => WALK_MPS,
        "h-trot" => TROT_MPS,
        other => panic!("no hybrid scene `{other}`"),
    };
    Scene {
        name: if v == WALK_MPS { "h-walk" } else { "h-trot" },
        seconds: SCENE_S,
        perturbations: Vec::new(),
        speed: vec![(0.0, 0.0), (STAND_S, 0.0), (STAND_S + v / RAMP_MPS2, v)],
        yaw: COURSE_YAW,
    }
}

/// One recorded step.
#[derive(Debug, Clone)]
pub struct Row {
    pub t: f32,
    pub v_star: f32,
    pub segments: Vec<SegmentState>,
    /// Paw loads, BW.
    pub load: [f32; 4],
    pub decision: Decision,
}

/// A finished run.
#[derive(Debug, Clone)]
pub struct Run {
    pub scene: Scene,
    pub rows: Vec<Row>,
    pub fell_at: Option<f32>,
    pub height_ref: f32,
}

/// Runs `scene` with `settings` on `engine`, recording every step; stops one second after a fall.
pub fn run(scene: &Scene, settings: Settings, engine: Engine) -> Run {
    let layout = Layout::default();
    let (mut plant, _) = spawn(engine, scene.yaw, DROP_M, &layout);
    let mut controller = Controller::new(settings);
    let steps = (f64::from(scene.seconds) * PHYSICS_HZ).round() as usize;
    let mut load = [0.0; 4];
    let mut rows = Vec::with_capacity(steps);
    let mut fell_at = None;
    for step in 0..steps {
        let t = step as f32 / PHYSICS_HZ as f32;
        let s = plant.states();
        let intent = scene.intent(t);
        let (commands, decision) = controller.step(&s, load, intent.speed, intent.heading);
        plant.drive(&commands);
        plant.step();
        (load, _) = plant.paws();
        rows.push(Row {
            t,
            v_star: intent.speed,
            segments: s,
            load,
            decision,
        });
        if fell_at.is_none() && trunk_tilted(&plant.states()) {
            fell_at = Some(t);
        }
        if fell_at.is_some_and(|f| t > f + 1.0) {
            break;
        }
    }
    Run {
        scene: scene.clone(),
        rows,
        fell_at,
        height_ref: controller.height_ref(),
    }
}

/// The run's heading, world.
pub fn heading(scene: &Scene) -> Vec3 {
    Vec3::new(-scene.yaw.sin(), 0.0, -scene.yaw.cos())
}
