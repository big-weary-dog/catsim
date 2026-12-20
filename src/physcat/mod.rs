//! physcat: the physical cat prototype (`docs/design/physcat-prototype.md`, the one owner of its
//! decisions). A reduced articulated cat (`body`) on muscle-like hinges (`muscle`), its rhythm from measured
//! cat gait timing (`gait`), driven by virtual forces and foot placement (`control`), on its own ground.
//!
//! `run(scene, gains, record)` runs the harness (design §6) on a `plant::Plant`: avian in its own headless
//! app, or the reduced-coordinate solver (`aba`), picked by `--physcat-engine avian|aba` (`plant::Engine`).
//! There is no `Cat`, Tnua, pose solve, camera or renderer. Each physics step (`PHYSICS_HZ`) the scene script
//! perturbs, the controller reads the bodies and last step's paw contacts and sets every hinge law; after
//! the plant's step the harness measures (fall, slip, work, head motion) and, with `record`, writes a
//! `telemetry::Record` from the segments' bones (`Record::from_bones`), so `analysis::metrics` scores it.
//! `Live` is the same harness stepped by its caller, the game's physcat view (`physview`).
//!
//! `optimise` is `catsim --physcat-optimise <p0|p1>`: CMA-ES over the gains, writing `GAINS_PATH`. `clips` is
//! `catsim --physcat-clips <p-scene> --out <dir>`: a run's clips and their page, drawn from its record.

pub mod aba;
pub mod anatomy31;
pub mod axial;
pub mod body;
pub mod clips;
pub mod cma;
pub mod control;
pub mod gait;
#[cfg(test)]
mod gate;
pub mod getup;
pub mod hill;
pub mod jump;
pub mod landing;
pub mod learn;
#[cfg(test)]
mod motor_hold;
pub mod muscle;
pub mod optimise;
pub mod plant;
pub mod qp;
pub mod rates;
pub mod righting;

use std::collections::BTreeMap;
use std::time::Instant;

use avian3d::prelude::*;
use bevy::prelude::*;

use aba::harness::AbaCat;
use body::{BODY, FRONT, REAR};
use control::{Balance, Controller, Gains, Intent, SegmentState, Sensed};
use muscle::Command;
use plant::{AvianCat, Engine, Layout, Plant, Probe, Rig};

use crate::analysis::metrics::UPRIGHT_DEG;
use crate::cat::skeleton::{BONES, rest_root_space};
use crate::telemetry::joints::LEGS;
use crate::telemetry::record::GaitRecord;
use crate::telemetry::record::{
    BodyRecord, Bones, LastPaws, Record, RecordKind, SCHEMA_VERSION, Telemetry,
};

/// The physics rate, Hz (design §1: the one owner).
pub const PHYSICS_HZ: f64 = 240.0;
/// Substeps per physics step.
pub const SUBSTEPS: u32 = 32;
/// The substep, s: what the hinge compensation takes off (`plant::Rig::substep` at physcat's count).
#[cfg(test)]
pub fn substep() -> f32 {
    (1.0 / (PHYSICS_HZ * f64::from(SUBSTEPS))) as f32
}
/// Passes of each hinge's axis, limit and pivot constraints per substep. With one, the pivot's correction
/// leaves the axis out of line until the next substep and the hinge rates ring at the substep rate
/// (`hinge_rates_follow_the_angle`); three is the fewest that holds the standing slip band.
pub const JOINT_ITERATIONS: usize = 3;
/// The cat starts with its lowest paw this far above the ground, m (design §6).
pub const DROP_M: f32 = 0.02;
/// The ground: a flat cuboid, x from -20 to 480 m, 20 m wide (design §6).
pub const GROUND_X: (f32, f32) = (-20.0, 480.0);
pub const GROUND_WIDTH_M: f32 = 20.0;
/// Paw and ground friction (design §2).
pub const FRICTION: f32 = 1.0;
/// A paw counts as loaded (for slip) above this share of body weight [E].
const LOADED: f32 = 0.02;
/// Where the gains live; only the optimiser writes it.
pub const GAINS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/tuning/physcat_gains.ron"
);

/// The objective's weights (design §7: no reference metric in any), fixed before the first run.
pub mod weights {
    /// Per (m/s)² of mean speed error.
    pub const SPEED: f32 = 10.0;
    /// Per rad² of mean heading error.
    pub const HEADING: f32 = 1.0;
    /// Per (rad/s)² of mean head angular speed.
    pub const HEAD: f32 = 0.01;
    /// Per m of loaded paw slip.
    pub const SLIP: f32 = 20.0;
    /// Per m/s of positive hinge work per body weight (W / (m·g)).
    pub const WORK: f32 = 1.0;
    /// A fall: this, plus the seconds of the scene left.
    pub const FALL: f32 = 100.0;
    /// Gains no cat could have (`Gains::feasible`), or a hinge damped under the solver's own.
    pub const INFEASIBLE: f32 = 1.0e4;
}

#[derive(PhysicsLayer, Clone, Copy, Debug, Default)]
pub enum Layer {
    #[default]
    Ground,
    Cat,
}

/// A scripted perturbation (design §6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Perturbation {
    /// A velocity change given to both trunk halves at once.
    Push(Vec3),
    /// The ground translated by this displacement in `platform_velocity`'s ramp and hold.
    Platform(Vec3),
    /// A steady horizontal force on the trunk's centre of mass for `TOW_S`, in body weights along it.
    Tow(Vec3),
    /// The wrench probe: a force added to the stance QP's target for `PROBE_S`, in body weights (world). Only
    /// the controller sees it; the plant is untouched.
    Bias(Vec3),
    /// The stance hinges' damper zeroed (c = 0, θ̇_ref = 0) for `PROBE_S`: the probe's diagnostic arm.
    Undamped,
}

impl Perturbation {
    /// How long it acts, s (a push is one step).
    pub fn seconds(&self) -> f32 {
        match self {
            Perturbation::Push(_) => 1.0 / PHYSICS_HZ as f32,
            Perturbation::Platform(_) => PLATFORM_S,
            Perturbation::Tow(_) => TOW_S,
            Perturbation::Bias(_) => PROBE_S,
            Perturbation::Undamped => PROBE_S,
        }
    }
}

/// A calibrated tow [E]: a test device, not cat data. Its steady force needs the stance to push back on
/// the ground by as much, so the wrench gate can measure force realisation against a known load.
pub const TOW_BW: f32 = 0.1;
pub const TOW_S: f32 = 1.0;

/// A platform translation (Torres-Oviedo, Macpherson & Ting 2006, Methods): "ramp-and-hold displacements
/// of 5-cm amplitude, 370-ms duration, and 15-cm/s mean peak velocity in 12 or 16 directions evenly spaced
/// in the horizontal plane". Cats keep their paws in place under it.
pub const PLATFORM_M: f32 = 0.05;
pub const PLATFORM_S: f32 = 0.370;
pub const PLATFORM_PEAK_MPS: f32 = 0.15;
/// `p-walk`'s speed, m/s: where the reference's walk bands are measured (`walk_*_at_0.6`).
pub const WALK_MPS: f32 = 0.6;

/// When `p-start`'s v* leaves 0, s.
pub const START_S: f32 = 3.0;
/// How long after v* first asks for travel the start may take to release, s [E]: about one walk stride
/// period, the time a cat at rest takes to start walking on the cue. G-start fails a later release, and P1
/// scores one as a fall at the ask.
pub const START_DEADLINE_S: f32 = 1.0;
/// How long each wrench-probe step lasts, s, and its size, BW [E]: as big as the tow, long enough to see
/// the realised force settle under the slow balance loops.
pub const PROBE_S: f32 = 0.3;
pub const PROBE_BW: f32 = 0.1;
/// When the probe scenes' steps begin, s (after the drop has settled, as p-stand's quiet window).
pub const PROBE_AT: [f32; 4] = [10.0, 12.0, 14.0, 16.0];
/// The crawl scene's v*, m/s: the walk table's slowest row.
pub const CRAWL_MPS: f32 = 0.2;

/// The ground's long axis, +X, as a yaw (0 faces −Z, as the game's): a scene that travels heads this way,
/// its ψ* = 0 (design §6), and the cat starts facing it.
pub const COURSE_YAW: f32 = -std::f32::consts::FRAC_PI_2;

/// A harness scene (design §6).
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub name: &'static str,
    pub seconds: f32,
    /// What happens to the cat, and when (s).
    pub perturbations: Vec<(f32, Perturbation)>,
    /// The target speed v*(t): (t, m/s) points, linear between them and held past the last; none is
    /// standing.
    pub speed: Vec<(f32, f32)>,
    /// The target heading ψ* and the cat's starting yaw, rad.
    pub yaw: f32,
}

impl Scene {
    /// When the perturbation at `at` hands over: the next perturbation, or the scene's end. Recovery from
    /// it is judged before then, so a later perturbation's response is not counted against it.
    pub fn next_perturbation(&self, at: f32) -> f32 {
        self.perturbations
            .iter()
            .map(|(t, _)| *t)
            .filter(|t| *t > at)
            .fold(self.seconds, f32::min)
    }

    /// Target speed along the heading, and the heading, at `t`.
    pub fn intent(&self, t: f32) -> Intent {
        let speed = match self.speed.iter().position(|(at, _)| *at > t) {
            None => self.speed.last().map_or(0.0, |p| p.1),
            Some(0) => self.speed[0].1,
            Some(i) => {
                let ((t0, v0), (t1, v1)) = (self.speed[i - 1], self.speed[i]);
                v0 + (v1 - v0) * (t - t0) / (t1 - t0)
            }
        };
        Intent {
            speed,
            heading: self.yaw,
        }
    }
}

/// The scenes by name.
pub fn scene(name: &str) -> Scene {
    match name {
        // 10 s standing, then the platform translations cats stand through: to the left at 10 s (the cat
        // is carried left, its body lags to the right), and back and to the left at 14 s (the paper's
        // 16 directions include the diagonals). Then the tow, forward at 18 s.
        "p-stand" => Scene {
            name: "p-stand",
            seconds: 20.0,
            perturbations: vec![
                (10.0, Perturbation::Platform(Vec3::NEG_X * PLATFORM_M)),
                (
                    14.0,
                    Perturbation::Platform(Vec3::new(-1.0, 0.0, 1.0).normalize() * PLATFORM_M),
                ),
                (18.0, Perturbation::Tow(Vec3::NEG_Z * TOW_BW)),
            ],
            speed: Vec::new(),
            yaw: 0.0,
        },
        // A measurement, not a gate: 10 s standing, then the tow to the right at 10 s. Cats answer a steady
        // side load by stepping (Macpherson's stepping strategy), which a feet-in-place stance doesn't have.
        "p-stand-tow-lateral" => Scene {
            name: "p-stand-tow-lateral",
            seconds: 14.0,
            perturbations: vec![(10.0, Perturbation::Tow(Vec3::X * TOW_BW))],
            speed: Vec::new(),
            yaw: 0.0,
        },
        // A measurement, not a gate: 0.5 m/s pushes on the trunk halves, to the right at 10 s and from
        // behind at 14 s. About 2.3× the platform's speed, so the cat must step; no cat data covers it.
        "p-push-strong" => Scene {
            name: "p-push-strong",
            seconds: 18.0,
            perturbations: vec![
                (10.0, Perturbation::Push(Vec3::X * 0.5)),
                (14.0, Perturbation::Push(Vec3::NEG_Z * 0.5)),
            ],
            speed: Vec::new(),
            yaw: 0.0,
        },
        // The start (coupling amendment §8): 3 s standing, then v* ramps 0 → 0.6 m/s over 1 s, held to 15 s.
        "p-start" => Scene {
            name: "p-start",
            seconds: 15.0,
            perturbations: Vec::new(),
            speed: vec![(0.0, 0.0), (START_S, 0.0), (START_S + 1.0, WALK_MPS)],
            yaw: COURSE_YAW,
        },
        // The wrench probe (a measurement): standing, then the QP's target stepped by ±`PROBE_BW` across and
        // along the course, one at a time; `-undamped` zeroes the stance damper through each step.
        "p-probe" | "p-probe-undamped" => {
            let undamped = name == "p-probe-undamped";
            let steps = [Vec3::X, Vec3::NEG_X, Vec3::NEG_Z, Vec3::Z];
            let mut perturbations: Vec<(f32, Perturbation)> = PROBE_AT
                .iter()
                .zip(steps)
                .map(|(at, d)| (*at, Perturbation::Bias(d * PROBE_BW)))
                .collect();
            if undamped {
                perturbations.extend(PROBE_AT.iter().map(|at| (*at, Perturbation::Undamped)));
            }
            Scene {
                name: if undamped {
                    "p-probe-undamped"
                } else {
                    "p-probe"
                },
                seconds: PROBE_AT[3] + 1.0,
                perturbations,
                speed: Vec::new(),
                yaw: 0.0,
            }
        }
        // The crawl (walk-start review step 1's check): 3 s standing, then v* = 0.2 m/s, the walk table's
        // slowest row, to 40 s: about 20 strides at its 1.4 s period after the start. A measurement scene.
        "p-crawl" => Scene {
            name: "p-crawl",
            seconds: 40.0,
            perturbations: Vec::new(),
            speed: vec![(0.0, 0.0), (START_S, 0.0), (START_S + 0.5, CRAWL_MPS)],
            yaw: COURSE_YAW,
        },
        // A steady walk: 0.6 m/s along the course for 40 s, from the drop.
        "p-walk" => Scene {
            name: "p-walk",
            seconds: 40.0,
            perturbations: Vec::new(),
            speed: vec![(0.0, WALK_MPS)],
            yaw: COURSE_YAW,
        },
        other => panic!("no physcat scene `{other}`"),
    }
}

/// Quiet standing from contact (design §9.1 items 2, 4 and 7): `p-stand` without its perturbations, for
/// `STILL_S`, every paw spawned on the ground.
pub const STILL_S: f32 = 30.0;

pub fn still_scene() -> Scene {
    Scene {
        name: "p-stand-still",
        seconds: STILL_S,
        perturbations: Vec::new(),
        speed: Vec::new(),
        yaw: scene("p-stand").yaw,
    }
}

/// `still_scene`, recorded.
pub fn run_still(gains: Gains) -> Run {
    run_from(&still_scene(), gains, 0.0, true)
}

/// How far a stance hinge may drift in quiet standing from 1 s on (item 2) [E].
pub const DRIFT_DEG: f32 = 5.0;
/// How far the substep-mean loads' sum may sit from body weight (item 4), BW.
pub const LOAD_SUM_BW: f32 = 0.01;

/// The row of `rows` whose loads sum furthest from body weight: (t, sum in BW).
pub fn worst_load_sum(rows: &[&Trace]) -> (f32, f32) {
    rows.iter()
        .map(|t| (t.t, t.load.iter().sum::<f32>()))
        .max_by(|a, b| (a.1 - 1.0).abs().total_cmp(&(b.1 - 1.0).abs()))
        .unwrap_or((0.0, 1.0))
}

/// The shipped gains: `GAINS_PATH`, or the optimiser's starting point before its first run.
pub fn gains() -> Gains {
    match std::fs::read_to_string(GAINS_PATH) {
        Ok(text) => ron::from_str(&text).unwrap_or_else(|e| panic!("{GAINS_PATH}: {e}")),
        Err(_) => Gains::default(),
    }
}

/// What the objective sums, accumulated over a run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cost {
    pub speed_sq: f32,
    pub heading_sq: f32,
    pub head_rate_sq: f32,
    pub slip_m: f32,
    pub work_per_weight: f32,
    pub steps: usize,
}

impl Cost {
    /// The objective (design §7), with `fell_at` the time of a fall and `seconds` the scene's length.
    pub fn total(&self, fell_at: Option<f32>, seconds: f32) -> f32 {
        let n = self.steps.max(1) as f32;
        let mut j = weights::SPEED * self.speed_sq / n
            + weights::HEADING * self.heading_sq / n
            + weights::HEAD * self.head_rate_sq / n
            + weights::SLIP * self.slip_m
            + weights::WORK * self.work_per_weight / seconds;
        if let Some(t) = fell_at {
            j += weights::FALL + (seconds - t).max(0.0);
        }
        j
    }
}

/// A finished run. The optimiser reads only the objective; the gate reads the rest.
#[derive(Debug, Clone)]
#[cfg_attr(not(test), expect(dead_code, reason = "read by the gate"))]
pub struct Run {
    pub telemetry: Option<Telemetry>,
    /// When the whole trunk first tipped past `UPRIGHT_DEG` (`trunk_tilted`), or left the world, s.
    pub fell_at: Option<f32>,
    /// The objective.
    pub objective: f32,
    /// Largest hinge gap seen, m.
    pub max_joint_gap: f32,
    /// The deepest any shape sank into the world, m, where the plant measures it.
    pub max_penetration: Option<f32>,
    /// Wall time per physics step, s: the whole step, and the plant's step alone.
    pub step_seconds: f64,
    pub solver_seconds: f64,
    pub engine: Engine,
    /// With `record`, the controller's side of every step.
    pub trace: Vec<Trace>,
    /// Which paws spawned on the ground.
    pub spawned_in_contact: [bool; 4],
}

/// The controller's side of one step, for measurement: what it sensed, its legs and balance state, and
/// each hinge's commanded torque against its strength cap (by segment; zero for the rear half).
#[derive(Debug, Clone, Default)]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "read by the gate's measurements")
)]
pub struct Trace {
    pub t: f32,
    pub load: [f32; 4],
    /// Each leg in the scheduler's stance (planted or touched down).
    pub stance: [bool; 4],
    pub balance: Balance,
    /// The trunk halves' (rear, front) dorsal axes, and the centre of mass.
    pub up: [Vec3; 2],
    pub com: Vec3,
    /// Each paw's lowest point.
    pub paws: [Vec3; 4],
    /// Each leg's ab/adduction hinge (shoulder or hip).
    pub girdles: [Vec3; 4],
    /// Each hinge's angle from rest, rad.
    pub angles: Vec<f32>,
    /// (τ commanded, cap), N·m.
    pub hinges: Vec<(f32, f32)>,
    /// Each hinge's commanded stiffness k, N·m/rad (zero for the rear half).
    pub stiffness: Vec<f32>,
    /// The ground's force on each paw, the mean over the substeps of the step before, world, N.
    pub grf: [Vec3; 4],
    /// The effort QP's solution this step.
    pub qp: qp::Solution,
    /// Each paw's debounced contact state (contact Stance), this step.
    pub contact: [bool; 4],
    /// The drive's speed-error integral, m.
    pub drive_integral: f32,
    /// A QP hinge's limb needed more than its cap this step.
    pub gravity_limited: bool,
    /// Per segment: (Jᵀ F + g, the cap that way) for the QP's hinges, N·m.
    pub held: Vec<(f32, f32)>,
    /// Each paw's filtered load n̂, BW (design §3.2).
    pub filtered: [f64; 4],
    /// The start's last release: its shift, n̂ at it and s (coupling amendment §4.2).
    pub released: Option<(control::Start, f64, f32)>,
    /// The scheduler's events this step, each leg's placement target (its contact in stance), the
    /// extrapolated centre of mass (x–z) and F_x* (BW).
    pub events: Vec<gait::Logged>,
    pub planned: [Vec3; 4],
    pub xcom: Vec2,
    pub drive: f32,
    /// What the controller sensed of the segments, and the commands it gave.
    pub segments: Vec<SegmentState>,
    pub commands: Vec<Option<Command>>,
}

/// The harness: the controller and the scene's script on a plant, one physics step per `advance`.
struct Harness {
    scene: Scene,
    controller: Controller,
    plant: Box<dyn Plant>,
    /// The height the paws started over: below it by half a metre is off the world.
    floor: f32,
    step: usize,
    /// The plant's paw loads and forces over the last step (the controller's and the trace's).
    load: [f32; 4],
    grf: [Vec3; 4],
    commands: Vec<Option<Command>>,
    record: Option<(Telemetry, LastPaws)>,
    trace: Option<Vec<Trace>>,
    fell_at: Option<f32>,
    cost: Cost,
    max_joint_gap: f32,
    max_penetration: Option<f32>,
    /// Wall time in the plant's steps, s.
    solver_seconds: f64,
    spawned_in_contact: [bool; 4],
    /// Present on 31-body `Live::on31` harnesses so `Harness::control` yields the plant while get-up owns it.
    getup: Option<clips::GetupHandle>,
}

/// Runs `scene` with `gains` on this process's engine (`Engine::current`); with `record`, keeps a record
/// of every physics step.
pub fn run(scene: &Scene, gains: Gains, record: bool) -> Run {
    run_from(scene, gains, DROP_M, record)
}

/// `run`, the lowest paw spawned `drop_m` above the ground (0: in contact).
pub fn run_from(scene: &Scene, gains: Gains, drop_m: f32, record: bool) -> Run {
    run_on(
        Engine::current(),
        scene,
        gains,
        drop_m,
        &Layout::default(),
        record,
    )
}

/// `run_from` on `engine` and `layout`.
pub fn run_on(
    engine: Engine,
    scene: &Scene,
    gains: Gains,
    drop_m: f32,
    layout: &Layout,
    record: bool,
) -> Run {
    let mut h = Harness::new(engine, scene, gains, drop_m, layout, record);
    let steps = (f64::from(scene.seconds) * PHYSICS_HZ).round() as usize;
    let start = Instant::now();
    while h.step < steps {
        h.advance();
    }
    let step_seconds = start.elapsed().as_secs_f64() / steps as f64;
    let infeasible = !gains.feasible();
    Run {
        objective: h.cost.total(h.fell_at, scene.seconds)
            + if infeasible { weights::INFEASIBLE } else { 0.0 },
        telemetry: h.record.map(|(t, _)| t),
        trace: h.trace.unwrap_or_default(),
        fell_at: h.fell_at,
        max_joint_gap: h.max_joint_gap,
        max_penetration: h.max_penetration,
        step_seconds,
        solver_seconds: h.solver_seconds / steps as f64,
        spawned_in_contact: h.spawned_in_contact,
        engine,
    }
}

/// The harness stepped by its caller, one physics step per `step`, for the game's physcat view: `run`'s
/// harness on its own ground, standing at yaw 0, with the intent and pushes given from outside and no record.
pub struct Live(Harness);

impl Live {
    pub fn new(gains: Gains) -> Self {
        let scene = Scene {
            name: "live",
            seconds: f32::INFINITY,
            perturbations: Vec::new(),
            speed: Vec::new(),
            yaw: 0.0,
        };
        Self(Harness::new(
            Engine::current(),
            &scene,
            gains,
            DROP_M,
            &Layout::default(),
            false,
        ))
    }

    /// One physics step towards `intent`.
    pub fn step(&mut self, intent: Intent) {
        self.0.scene.speed = vec![(0.0, intent.speed)];
        self.0.scene.yaw = intent.heading;
        self.0.plant.set_intent(intent.speed, intent.heading);
        self.0.advance();
    }

    /// A velocity change given to both trunk halves at once, as `Perturbation::Push`.
    pub fn push(&mut self, dv: Vec3) {
        self.0.plant.push(&[REAR, FRONT], dv);
    }

    /// Every segment's state, by segment index.
    pub fn segments(&mut self) -> Vec<SegmentState> {
        self.0.plant.states()
    }

    /// When the whole trunk first tipped past `UPRIGHT_DEG`, s.
    pub fn fell_at(&self) -> Option<f32> {
        self.0.fell_at
    }
}

/// physcat's cat standing as the harness spawns it.
pub struct Standing {
    /// Each segment's origin and rotation.
    pub pose: Vec<(Vec3, Quat)>,
    /// Each hinge's angle, by segment.
    pub angles: Vec<f32>,
    /// Which paws start on the ground.
    pub in_contact: [bool; 4],
    /// The standing height of the centre of mass over the paws.
    pub height: f32,
}

/// The cat in its standing posture facing `yaw`, its paws' lowest points on y = `floor`, then lifted so the
/// lowest is `drop_m` above it, and moved by `offset`.
pub fn standing(yaw: f32, drop_m: f32, floor: f32, offset: Vec3) -> Standing {
    let body = &*BODY;
    let turn = Quat::from_rotation_y(yaw);
    let angles = body.standing_angles();
    let bottoms: Vec<f32> = body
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
    let lowest = bottoms.iter().copied().fold(f32::INFINITY, f32::min);
    let mean_lowest = bottoms.iter().sum::<f32>() / bottoms.len() as f32;
    let lift = Vec3::Y * (floor + drop_m - lowest) + offset;
    // A paw whose lowest point spawns within this of the ground starts on it, m.
    const ON_GROUND_M: f32 = 1e-4;
    Standing {
        pose: body
            .pose(&angles)
            .into_iter()
            .map(|(at, rot)| (turn * at + lift, turn * rot))
            .collect(),
        angles,
        in_contact: std::array::from_fn(|leg| bottoms[leg] - lowest + drop_m <= ON_GROUND_M),
        height: body.com().y - mean_lowest,
    }
}

/// physcat's cat on `engine`, standing on `layout` facing `yaw`, its lowest paw `drop_m` above the floor.
pub fn spawn(engine: Engine, yaw: f32, drop_m: f32, layout: &Layout) -> (Box<dyn Plant>, Standing) {
    let st = standing(yaw, drop_m, layout.floor, layout.offset);
    let plant: Box<dyn Plant> = match engine {
        Engine::Avian => Box::new(AvianCat::new(
            &BODY,
            &st.pose,
            None,
            &layout.boxes,
            Rig::default(),
        )),
        Engine::Aba => Box::new(AbaCat::cat(
            aba::solver::Settings::default(),
            st.pose[REAR],
            &st.angles,
            layout.boxes.clone(),
        )),
    };
    (plant, st)
}

/// Radius of the trunk halves' capsules, m [E]: inside the trunk's skin.
pub const TRUNK_RADIUS_M: f32 = 0.035;

/// The span of a trunk half's capsule, rest root space: pelvis to thoracolumbar, thoracolumbar to chest.
pub fn trunk_span(seg: usize) -> (Vec3, Vec3) {
    let rest = rest_root_space();
    let at = |b: &str| rest[b].translation - Vec3::Y * TRUNK_RADIUS_M;
    if seg == REAR {
        (at("pelvis"), at("thoracolumbar"))
    } else {
        (at("thoracolumbar"), at("chest"))
    }
}

/// The ground's velocity at `t`: each platform translation's trapezoid, peaking at `PLATFORM_PEAK_MPS`
/// and covering its displacement in `PLATFORM_S` (the ramps take the rest of the time).
pub fn platform_velocity(scene: &Scene, t: f32) -> Vec3 {
    let mut v = Vec3::ZERO;
    for (at, p) in &scene.perturbations {
        let Perturbation::Platform(d) = p else {
            continue;
        };
        let u = t - at;
        if !(0.0..PLATFORM_S).contains(&u) {
            continue;
        }
        let ramp = PLATFORM_S - d.length() / PLATFORM_PEAK_MPS;
        let share = (u / ramp).min((PLATFORM_S - u) / ramp).min(1.0);
        v += d.normalize_or_zero() * PLATFORM_PEAK_MPS * share;
    }
    v
}

impl Harness {
    fn new(
        engine: Engine,
        scene: &Scene,
        gains: Gains,
        drop_m: f32,
        layout: &Layout,
        record: bool,
    ) -> Self {
        let (plant, st) = spawn(engine, scene.yaw, drop_m, layout);
        let telemetry = record.then(|| {
            (
                Telemetry {
                    version: SCHEMA_VERSION,
                    scene: match engine {
                        Engine::Avian => scene.name.into(),
                        Engine::Aba => format!("{}-aba", scene.name),
                    },
                    course: "physcat".into(),
                    render_hz: PHYSICS_HZ as f32,
                    fixed_hz: PHYSICS_HZ as f32,
                    records: Vec::new(),
                },
                None,
            )
        });
        Self {
            scene: scene.clone(),
            controller: Controller::new(gains, st.height).spawned(st.in_contact),
            plant,
            floor: layout.floor,
            step: 0,
            load: [0.0; 4],
            grf: [Vec3::ZERO; 4],
            commands: Vec::new(),
            record: telemetry,
            trace: record.then(Vec::new),
            fell_at: None,
            cost: Cost::default(),
            max_joint_gap: 0.0,
            max_penetration: None,
            solver_seconds: 0.0,
            spawned_in_contact: st.in_contact,
            getup: None,
        }
    }

    /// One physics step: the scene's perturbations, the controller, the plant's step, and the measures.
    fn advance(&mut self) {
        self.perturb();
        self.control();
        let tick = Instant::now();
        self.plant.step();
        self.solver_seconds += tick.elapsed().as_secs_f64();
        self.measure();
    }

    /// The scene's perturbations: the platform's velocity, tows, and pushes as velocity changes to both trunk
    /// halves.
    fn perturb(&mut self) {
        let t = self.step as f32 / PHYSICS_HZ as f32;
        let dt = 1.0 / PHYSICS_HZ as f32;
        self.plant
            .set_platform_velocity(platform_velocity(&self.scene, t));
        // Tows, shared between the trunk halves by mass, so the force acts at the trunk's centre of mass.
        let body = &*BODY;
        let tow: Vec3 = self
            .scene
            .perturbations
            .iter()
            .filter_map(|(at, p)| match p {
                Perturbation::Tow(f) if (0.0..p.seconds()).contains(&(t - at)) => Some(*f),
                _ => None,
            })
            .sum::<Vec3>()
            * body.total_mass
            * 9.81;
        let trunk = body.segments[REAR].mass + body.segments[FRONT].mass;
        for half in [REAR, FRONT] {
            self.plant
                .set_force(half, tow * body.segments[half].mass / trunk);
        }
        for (at, p) in &self.scene.perturbations {
            let Perturbation::Push(dv) = p else {
                continue;
            };
            if t <= *at && *at < t + dt {
                self.plant.push(&[REAR, FRONT], *dv);
            }
        }
    }

    /// The controller, and the plant's hinge laws set from its commands.
    fn control(&mut self) {
        if self.getup.as_ref().is_some_and(|g| g.get().active) {
            // One owner of the plant at a time: while get-up is active, do not step the stance
            // controller. On hand-off, reset it to a fresh stance state from the current pose.
            self.plant.drive(&[]);
            if !self.getup.as_ref().is_some_and(|g| g.get().active) {
                let segments = self.plant.states();
                self.controller.reset(&Sensed {
                    segments,
                    load: self.load,
                });
            }
            return;
        }
        let t = self.step as f32 / PHYSICS_HZ as f32;
        let segments = self.plant.states();
        let intent = self.scene.intent(t);
        let active = |p: &Perturbation, at: f32| (0.0..p.seconds()).contains(&(t - at));
        self.controller.probe = self
            .scene
            .perturbations
            .iter()
            .filter_map(|(at, p)| match p {
                Perturbation::Bias(f) if active(p, *at) => Some(*f),
                _ => None,
            })
            .sum::<Vec3>()
            * BODY.total_mass
            * 9.81;
        self.controller.undamped = self
            .scene
            .perturbations
            .iter()
            .any(|(at, p)| matches!(p, Perturbation::Undamped) && active(p, *at));
        self.commands = self.controller.step(
            &Sensed {
                segments: segments.clone(),
                load: self.load,
            },
            intent,
        );
        self.plant.drive(&self.commands);
        let Some(trace) = self.trace.as_mut() else {
            return;
        };
        let body = &*BODY;
        let mut hinges = vec![(0.0, 0.0); body.segments.len()];
        for (i, cmd) in self.commands.iter().enumerate() {
            let (Some(cmd), Some(hinge), Some(_)) =
                (cmd, body.segments[i].hinge, body.segments[i].parent)
            else {
                continue;
            };
            let (theta, rate) = control::hinge_angle(body, &segments, i);
            let tau = muscle::torque(*cmd, theta, rate);
            hinges[i] = (tau, muscle::cap(hinge.group, tau, theta, rate));
        }
        let c = &self.controller;
        trace.push(Trace {
            t,
            load: self.load,
            stance: std::array::from_fn(|leg| c.in_stance(leg)),
            balance: c.balance,
            up: [REAR, FRONT].map(|i| segments[i].rot * Vec3::Y),
            com: control::centre_of_mass(body, &segments).0,
            paws: std::array::from_fn(|leg| {
                let (c, r) = control::paw_centre(body, &segments, leg);
                c - Vec3::Y * r
            }),
            girdles: std::array::from_fn(|leg| {
                let carrier = body.legs[leg]
                    .iter()
                    .copied()
                    .find(|i| {
                        matches!(
                            body.segments[*i].hinge.map(|h| h.group),
                            Some(muscle::Group::ForeAbduction | muscle::Group::HindAbduction)
                        )
                    })
                    .expect("an ab/adduction hinge");
                segments[carrier].pos
            }),
            angles: (0..body.segments.len())
                .map(|i| control::hinge_angle(body, &segments, i).0)
                .collect(),
            hinges,
            stiffness: self
                .commands
                .iter()
                .map(|c| c.map_or(0.0, |c| c.k))
                .collect(),
            grf: self.grf,
            qp: c.forces,
            contact: c.contact,
            drive_integral: c.drive_integral,
            gravity_limited: c.gravity_limited,
            held: c.held.clone(),
            filtered: c.filtered,
            released: c.released,
            events: c.gait.events().to_vec(),
            planned: c.planned,
            xcom: c.xcom,
            drive: c.drive,
            commands: self.commands.clone(),
            segments,
        });
    }

    /// After the step: paw loads for the next step, the run's measures, and the record.
    fn measure(&mut self) {
        let body = &*BODY;
        let dt = 1.0 / PHYSICS_HZ as f32;
        let weight = body.total_mass * 9.81;
        let s = self.plant.states();
        (self.load, self.grf) = self.plant.paws();
        self.step += 1;
        let t = self.step as f32 / PHYSICS_HZ as f32;

        // Fall: the whole trunk tipped past `UPRIGHT_DEG`, or off the world.
        let tipped = trunk_tilted(&s);
        let off = s[REAR].pos.z.abs() > GROUND_WIDTH_M / 2.0
            || !(GROUND_X.0..GROUND_X.1).contains(&s[REAR].pos.x)
            || s[REAR].pos.y < self.floor - 0.5;
        if (tipped || off) && self.fell_at.is_none() {
            self.fell_at = Some(t);
        }

        // The objective's terms.
        let intent = self.scene.intent(t);
        let (_, com_vel) = control::centre_of_mass(body, &s);
        let heading = Vec3::new(-intent.heading.sin(), 0.0, -intent.heading.cos());
        let cost = &mut self.cost;
        cost.speed_sq += (com_vel.with_y(0.0) - heading * intent.speed).length_squared();
        let f = s[REAR].rot * Vec3::NEG_Z;
        let yaw = (-f.x).atan2(-f.z);
        cost.heading_sq += (yaw - intent.heading).powi(2);
        cost.head_rate_sq += s[FRONT].ang.length_squared();
        for leg in 0..4 {
            if self.load[leg] > LOADED {
                let i = *body.legs[leg].last().expect("leg");
                let (c, r) = control::paw_centre(body, &s, leg);
                // The contact point's speed: the body's velocity there.
                let com = s[i].pos + s[i].rot * (body.segments[i].com - body.segments[i].origin);
                let contact = c - Vec3::Y * r;
                let v =
                    s[i].vel + s[i].ang.cross(contact - com) - platform_velocity(&self.scene, t);
                cost.slip_m += v.with_y(0.0).length() * dt;
            }
        }
        let mut power = 0.0;
        for (i, cmd) in self.commands.iter().enumerate() {
            let (Some(cmd), Some(hinge)) = (cmd, body.segments[i].hinge) else {
                continue;
            };
            let (theta, rate) = control::hinge_angle(body, &s, i);
            let tau = muscle::torque(*cmd, theta, rate);
            let tau =
                tau.clamp(-1.0, 1.0) * muscle::cap(hinge.group, tau, theta, rate).min(tau.abs());
            power += (tau * rate).max(0.0);
        }
        cost.work_per_weight += power * dt / weight;
        cost.steps += 1;

        // Hinge gaps, and how deep the plant lets a shape sink.
        for (i, seg) in body.segments.iter().enumerate() {
            if let Some(p) = seg.parent {
                let from_parent = s[p].pos + s[p].rot * (seg.origin - body.segments[p].origin);
                self.max_joint_gap = self.max_joint_gap.max(from_parent.distance(s[i].pos));
            }
        }
        if let Some(pen) = self.plant.max_penetration() {
            self.max_penetration = Some(self.max_penetration.map_or(pen, |m| m.max(pen)));
        }

        let Some((telemetry, last)) = self.record.as_mut() else {
            return;
        };
        let (bones, root) = bones(&s);
        let mut record = None;
        self.plant.ground(&mut |ground| {
            record = Some(Record::from_bones(
                RecordKind::Fixed,
                t,
                &bones,
                root,
                Some(BodyRecord {
                    position: s[REAR].pos,
                    rotation: s[REAR].rot,
                    velocity: s[REAR].vel,
                }),
                &Probe(ground),
                last,
            ));
        });
        let mut record = record.expect("the plant probes the ground");
        record.state = "Physcat".into();
        record.gait = gait_record(&self.controller, intent.speed);
        for (leg, (name, ..)) in LEGS.iter().enumerate() {
            if let Some(paw) = record.paws.get_mut(*name) {
                paw.in_contact = Some(self.load[leg] > LOADED);
            }
        }
        telemetry.records.push(record);
    }
}

/// The skeleton's bones on the segments (each at its rest offset in its segment's frame, the toe tips at
/// their paw sphere's lowest point), and the root: the ground point under the rear half, with its yaw.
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
            let name = crate::telemetry::joints::bone_of(
                match limb {
                    crate::telemetry::joints::Limb::Fore => "fore_contact",
                    crate::telemetry::joints::Limb::Hind => "hind_contact",
                },
                *side,
            )
            .expect("contact bone")
            .0;
            (name, leg)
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

/// Design §9.1 item 2: no stance hinge nearer a joint limit than this, deg [E].
pub const LIMIT_MARGIN_DEG: f32 = 5.0;

/// One leg hinge's angles over its leg's stance rows, rad.
pub struct StanceRange {
    #[cfg_attr(not(test), expect(dead_code, reason = "item 2's gate reads the range"))]
    pub seg: usize,
    pub lo: f32,
    pub hi: f32,
    /// To the nearer joint limit (infinite with no stance row).
    pub margin: f32,
}

/// Each leg hinge's angle range over the rows where the scheduler has its leg in stance.
pub fn stance_ranges(rows: &[&Trace]) -> Vec<StanceRange> {
    let body = &*body::BODY;
    let mut out = Vec::new();
    for (leg, segs) in body.legs.iter().enumerate() {
        let stance: Vec<&&Trace> = rows.iter().filter(|t| t.stance[leg]).collect();
        for &seg in segs {
            let h = body.segments[seg].hinge.expect("leg hinge");
            let (lo, hi) = stance
                .iter()
                .map(|t| t.angles[seg])
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| {
                    (a.min(x), b.max(x))
                });
            out.push(StanceRange {
                seg,
                lo,
                hi,
                margin: (lo - h.lo).min(h.hi - hi),
            });
        }
    }
    out
}

/// How far the standing paw track may sit from the reference stance track, m: the pin (coupling amendment
/// §5.2 step 5).
pub const TRACK_PIN_M: f32 = 0.005;

/// The mean distance across between a girdle's two paws (`legs`, left and right) over `rows`, m.
pub fn paw_track(rows: &[&Trace], legs: [usize; 2]) -> f32 {
    rows.iter()
        .map(|t| (t.paws[legs[0]].x - t.paws[legs[1]].x).abs())
        .sum::<f32>()
        / rows.len().max(1) as f32
}

/// How far the fore pair's share of the ground's vertical force may sit from the standing share (design
/// §9.1 item 8).
pub const SPLIT_BAND: f32 = 0.05;

/// The fore pair's share of the ground's vertical force in each whole second of `rows`.
pub fn fore_shares(rows: &[&Trace]) -> Vec<f32> {
    rows.as_chunks::<{ PHYSICS_HZ as usize }>()
        .0
        .iter()
        .map(|second| {
            let (fore, all) = second.iter().fold((0.0, 0.0), |(f, a), tr| {
                (
                    f + tr.grf[0].y + tr.grf[1].y,
                    a + tr.grf.iter().map(|g| g.y).sum::<f32>(),
                )
            });
            fore / all
        })
        .collect()
}

/// The hip joints' mean height, m: the femurs' heads, the reference's `stance_hip_height` measure.
pub fn hip_height(r: &Record) -> f32 {
    (r.bones["femur_l"].at.y + r.bones["femur_r"].at.y) / 2.0
}

/// The fall rule on a recording (design §8, Fall): the whole trunk's dorsal axis, the mass-weighted mean
/// of its halves', more than `UPRIGHT_DEG` from vertical. A bent spine is not a fall.
#[cfg(test)]
pub fn fell(records: &[Record]) -> bool {
    use crate::analysis::metrics::trunk_upright;
    use crate::telemetry::joints::Skeleton;
    records.iter().any(|r| {
        let map: BTreeMap<String, Transform> = r
            .bones
            .iter()
            .map(|(k, p)| {
                (
                    k.clone(),
                    Transform::from_translation(p.at).with_rotation(p.rotation),
                )
            })
            .collect();
        let sk = Skeleton(&map);
        trunk_upright(&sk) != Some(true)
    })
}

/// The harness's fall rule (design §8, Fall): the mass-weighted mean of the trunk halves' dorsal axes more
/// than `UPRIGHT_DEG` from vertical.
pub fn trunk_tilted(s: &[SegmentState]) -> bool {
    let body = &*BODY;
    let up = [REAR, FRONT]
        .iter()
        .map(|&i| s[i].rot * Vec3::Y * body.segments[i].mass)
        .sum::<Vec3>()
        .normalize_or_zero();
    up.y < UPRIGHT_DEG.to_radians().cos()
}

/// What the scheduler commands now, for the record (design §8): the graph's touchdown phases (lead's
/// offset and mirror included), each girdle's duty, the stride frequency, v*, and each leg's load-gate
/// wait so far. `None` while idle.
pub fn gait_record(c: &Controller, v_star: f32) -> Option<GaitRecord> {
    if c.gait.idle() {
        return None;
    }
    let timing = c.gait.timing();
    Some(GaitRecord {
        touchdown_phase: std::array::from_fn(|leg| c.gait.target(leg)),
        duty: [timing.duty(0), timing.duty(2)],
        frequency_hz: 1.0 / timing.period_s,
        speed_mps: f64::from(v_star),
        graph: format!("{:?}", c.gait.graph()).to_lowercase(),
        load_wait_s: std::array::from_fn(|leg| match c.gait.leg(leg) {
            gait::Leg::Stance { t_st, s_st } if t_st.is_finite() => {
                ((s_st - 1.0) * t_st).max(0.0) as f32
            }
            _ => 0.0,
        }),
    })
}
