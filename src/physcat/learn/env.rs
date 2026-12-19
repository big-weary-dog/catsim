//! physcat-learn-env: many headless ABA cats stepped in parallel for a learned walk, served to a Python PPO
//! trainer (`tools/learn`) over stdin/stdout as raw little-endian f32 arrays. The cat is the 18-body
//! (`Tree::cat`) or, with `--body 31`, the 31-body (`Tree::anatomy31_tissue`: a three-axis spine, neck, head and
//! tail, on the game's compliant paw pads); its observation and action are sized from its tree.
//!
//! The policy acts only through muscle-limited joint drives: each hinge gets a PD law (`Command`) whose
//! equilibrium the policy sets each control step and whose stiffness it scales, and the engine caps the
//! torque by the hinge group's Hill caps (`Caps::Hill`, the engine's default). Nothing pushes or forces the
//! root, and the engine is used as it ships. Every step checks the delivered torques against the caps.
//!
//! Protocol (after a JSON header line on stdout giving the sizes and names):
//! - `R`: reset every env; answers obs (N×O).
//! - `S` + actions (N×A): steps every env one control step, resetting the ones that end; answers obs
//!   (N×O, the new episode's for an env that ended), reward terms (N×K) and flags (N×2: terminated,
//!   truncated).
//! - `C`: answers the self-check since the last `C`: [worst torque over cap ratio, hinge-steps over cap,
//!   hinge-substeps checked, steps, hinge-substeps over cap while not boxed at it, bodies with an outside force
//!   applied, substeps whose solve hit its sweep limit, substeps whose muscle re-linearisation hit its limit,
//!   the largest solve residual (m/s or rad/s), control steps with a body other than a paw on the floor, the lowest a link without a paw came to it (m)].
//! - `P`: answers every env's bodies (N × links × [x y z qx qy qz qw]) for drawing and gait measures.
//! - `G`: answers every env's asked goal (N × [x z index reached]; x, z NaN with none).
//! - `K`: answers every env's course (N × max(course, 1) × [x z]).
//! - `F` + f32 speed: sets the asked forward speed (m/s) of every env from the next reset.
//! - `V` + f32 speed: sets every env's asked speed now (a scripted speed change within an episode).
//! - `W`: answers the gait each env's clock asks for (N × [stride Hz, touchdown phase × 4, duty × 4], legs
//!   LF, RF, LH, RH), from `gait`.

use std::io::{BufWriter, Read, Write};

use avian3d::prelude::{Collider, Friction, SimpleCollider};
use bevy::math::{DQuat, DVec2, DVec3};
use bevy::prelude::*;
use catsim::bench::{
    AbaCat, BODY, Command, DROP_M, PHYSICS_HZ, Pad, Plant, Settings, Stance, Tree, ground, link_cap,
};

/// Physics steps per control step: the policy acts at 60 Hz.
const DECIMATION: usize = 4;
/// Episode length, control steps (10 s), unless `--episode` sets another.
const EPISODE: usize = 600;
/// How far the policy may move a hinge's equilibrium from its standing angle, rad.
const RANGE_RAD: f64 = 0.8;
/// The stance hold's stiffness per N·m of the hinge's mean cap (`link_cap`) (the scale bench's `HOLD_STIFFNESS`),
/// and damping time.
const HOLD_STIFFNESS: f64 = 7.9;
const HOLD_DAMPING_S: f64 = 0.03;
/// The walk's stride frequency at speed v, Hz: `gaits.walk.stride_frequency_hz` (1.85·v^0.59, Halbertsma
/// 1983, 1.08 Hz at 0.4 m/s).
fn stride_hz(v: f64) -> f64 {
    1.85 * v.max(0.05).powf(0.59)
}

/// The gait the clock asks for at speed v (m/s), from `gaits` in the reference table: its stride frequency
/// (Hz), each leg's touchdown phase (LEGS order: LF, RF, LH, RH; LH = 0) and duty. Switches at the table's
/// transition speeds: walk below the walk-trot transition (1.0-1.1 m/s), trot to 2.0 (inside both the trot's
/// 1.0-2.2 and the half-bound's 1.8-3.5 m/s), half-bound to the typical trot-gallop transition, 2.5 m/s, then
/// the rotary gallop. Each joins the last in frequency and duty at the switch.
fn gait(v: f64) -> (f64, [f64; 4], [f64; 4]) {
    if v < 1.05 {
        // `gaits.walk`: lateral sequence a quarter stride apart; duty 0.943 − 0.172·f fore, 0.888 − 0.173·f
        // hind (Halbertsma 1983).
        let f = stride_hz(v);
        let (fore, hind) = (0.943 - 0.172 * f, 0.888 - 0.173 * f);
        return (f, [0.25, 0.75, 0.0, 0.5], [fore, fore, hind, hind]);
    }
    if v < 2.0 {
        // `gaits.trot`: diagonal pairs, the fore 2 % behind; stride 0.64 m at 1.5 m/s and 0.72 at 2.0;
        // duty 0.54 fore, 0.49 hind at 1.5 m/s, falling within the table's 0.34–0.56.
        let f = v / (0.64 + 0.16 * (v - 1.5));
        let (fore, hind) = (0.54 - 0.15 * (v - 1.5), 0.49 - 0.15 * (v - 1.5));
        return (f, [0.52, 0.02, 0.0, 0.5], [fore, fore, hind, hind]);
    }
    // Asymmetric gaits [E, the table's phases are a secondary summary]: 2.8 Hz at 2 m/s rising to the
    // table's 4 Hz (stride 1.18 m at 4 m/s, inside its 1.0–1.4); duty from 0.42 falling to 0.25.
    let f = (2.8 + 0.3 * (v - 2.0)).min(4.0);
    let duty = (0.42 - 0.08 * (v - 2.0)).max(0.25);
    let phase = if v < 2.5 {
        // `gaits.half_bound`: hinds together, then the fores a quarter stride apart.
        [0.5, 0.75, 0.0, 0.0]
    } else {
        // `gaits.gallop_rotary`: LH, RH, RF, LF.
        [0.75, 0.5, 0.0, 0.11]
    };
    (f, phase, [duty; 4])
}

/// Reward terms the trainer weights.
const TERMS: [&str; 18] = [
    "vx",           // speed along the asked heading (to the goal, else the start's), m/s
    "vz",           // speed across it, m/s
    "height",       // trunk height over its standing height
    "up",           // trunk up · world up
    "power",        // Σ |τ·θ̇| over hinges, W
    "act_rate",     // Σ (aₜ − aₜ₋₁)²
    "yaw_rate",     // trunk yaw rate, rad/s
    "saturated",    // share of hinges held at their cap
    "contact_ok",   // share of paws whose contact matches the walk's phase (a soft style prior)
    "speed_ask",    // the asked speed, m/s
    "slip",         // Σ over loaded paws of the paw's horizontal speed, m/s
    "air", // Σ over paws touching down this step of (its swing time, at most the walk's, − `SWING_S`), s
    "heading", // cos of the trunk's yaw from the asked heading
    "stance_speed", // Σ over paws in the clock's stance window of the paw's horizontal speed, m/s
    "swing_load", // Σ over paws in the clock's swing window of their load, body weights (each ≤ 1)
    "reached", // goals reached this step (within `REACH_M`)
    "body_touch", // 1 when a body other than a paw touches the floor this step
    "over_cap", // Σ over the step's substeps and hinges of how far the delivered torque passes its cap (ratio − 1)
];

/// A goal counts as reached within this distance of the trunk's centre, m (on the floor plane).
const REACH_M: f64 = 0.15;

/// The floor: a square this wide, m, centred on the start. A 30 s exam walks about 12 m and a course of 6
/// goals 5 m apart ends within 30 m, so both stay well inside its ±50 m.
const FLOOR_M: f64 = 100.0;
/// Goals are drawn at least this far inside the floor's edge, m.
const GOAL_INSET_M: f64 = 2.0;

/// The swing a touchdown is rewarded beyond. The reward stops at the walk's own swing ((1 − duty)/f: 0.22 s
/// fore, 0.28 s hind at 0.4 m/s), so a longer swing (a trot's, a held paw) earns no more than the walk's.
const SWING_S: f64 = 0.15;
/// A paw is down when it carries more than this share of body weight.
const DOWN: f32 = 0.05;

#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn sym(&mut self) -> f64 {
        2.0 * self.next() - 1.0
    }
}

/// What every env shares: the standing cat and its hinges.
struct Setup {
    proto: AbaCat,
    /// The engine's substeps per physics step, and their length, s. The env runs them one at a time (the
    /// proto's `settings.substeps` is 1, stepped `substeps` times by `h`: the same integration as one
    /// `step(1/PHYSICS_HZ)`) so the self-check sees every substep.
    substeps: u32,
    h: f64,
    stand: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    k: Vec<f64>,
    /// Hinged links (all but the root), in action order, and their names.
    hinges: Vec<usize>,
    names: Vec<String>,
    /// Each hinge's sign under the left-right mirror: a midline hinge turning about a yaw or roll axis turns
    /// the other way (−1); a pitch hinge and a sided limb hinge (its side's axes mirror the other's) don't.
    mirror: Vec<f64>,
    /// The trunk's rear and front links (18-body: its halves; 31-body: pelvis and thorax_2, where `AbaCat31`
    /// maps the 18-body's halves).
    rear: usize,
    front: usize,
    stand_height: f64,
    /// Episode length, control steps.
    episode: usize,
    /// Each hinge starts this far (rad, uniform ±) from its stand angle; `--noise` in mrad, 30 by default.
    noise: f64,
    /// Activation time constant, s (`--tau-ms`; 0, the default, is none): the drive commands follow the
    /// policy's through a first-order lag each substep, as muscle activation follows excitation (10–40 ms),
    /// so a torque cannot flip from one cap to the other within a substep.
    tau: f64,
    /// Floor friction drawn per episode, uniform in this range (`--friction lo hi`, in thousandths; the
    /// default is the shipped 1.0 alone).
    friction: (f64, f64),
    /// Asked speed drawn per episode, uniform in this range (`--speeds lo hi`, mm/s), else `F`'s.
    speeds: Option<(f64, f64)>,
    /// With `speeds`: the asked speed is drawn again after a hold drawn uniform in this range (`--speed-hold
    /// lo hi`, ms), so episodes change gait (walk to gallop and back). None holds it all episode.
    speed_hold: Option<(f64, f64)>,
    /// Goals (`--goals lo hi`, mm): the asked heading is the way to a goal on the floor, each drawn this
    /// far (uniform) in any direction from the last (the first from the start). None asks the start's
    /// heading (−Z) throughout.
    goals: Option<(f64, f64)>,
    /// With goals: a course of this many (`--course n`), then the last is held; 0 draws a new goal each time
    /// one is reached.
    course: usize,
    /// With goals: each drawn within this arc (rad, centred) of the cat's facing when it is drawn
    /// (`--goal-arc`, degrees; 360, any direction, by default). A turning curriculum.
    goal_arc: f64,
    /// Each leg's paw link, its paw centre and centre of mass from its origin (rest root space).
    paws: [(usize, DVec3, DVec3); 4],
}

impl Setup {
    /// The cat standing on the floor: `body31` the 31-body, else the 18-body.
    fn new(body31: bool) -> Self {
        let body = &*BODY;
        // The 31-body stands at the quiet stance (Stapley et al. 2002), the 18-body at the tilt track it
        // was tuned on (`Stance`).
        let stance = if body31 { Stance::Quiet } else { Stance::Tilt };
        let angles18 = body.standing_angles_at(stance);
        let bottoms: Vec<f32> = body
            .standing_paws_at(stance)
            .iter()
            .zip(&body.legs)
            .map(|(c, segs)| c.y - body.segments[*segs.last().unwrap()].paw.unwrap().1)
            .collect();
        let lowest = bottoms.iter().copied().fold(f32::INFINITY, f32::min);
        let pose = body.pose(&angles18);
        let root = (pose[0].0 + Vec3::Y * (DROP_M - lowest), pose[0].1);
        let segment = |name: &str| body.segments.iter().position(|s| s.name == name);
        let mut proto = if body31 {
            // As `AbaCat31` builds it for the game, but at the quiet stance: the limbs at `BODY`'s standing
            // angles by name (each limb link sits where `BODY`'s does), the axial hinges at
            // rest, on the game's paw pads.
            let tree = Tree::anatomy31_tissue();
            let angles: Vec<f32> = tree
                .links
                .iter()
                .map(|l| segment(&l.name).map_or(0.0, |i| angles18[i]))
                .collect();
            let groups = (0..tree.links.len())
                .map(|i| tree.muscle_group(i))
                .collect();
            let settings = Settings {
                pad: Some(Pad::cat()),
                ..Settings::default()
            };
            AbaCat::new(tree, settings, root, &angles, groups, vec![ground()])
        } else {
            AbaCat::cat(Settings::default(), root, &angles18, vec![ground()])
        };
        // The bench's ground is a 500 m × 20 m strip; a cat steering to goals walks off its side. Make it a
        // `FLOOR_M` square about the start, as deep and with the same friction.
        // Check every substep: run them one by one (see `Setup::substeps`).
        let substeps = proto.aba.settings.substeps;
        proto.aba.settings.substeps = 1;
        let floor = &mut proto.aba.obstacles[0];
        let depth = -2.0 * floor.at.y;
        floor.collider = Collider::cuboid(FLOOR_M as f32, depth as f32, FLOOR_M as f32);
        floor.at = DVec3::new(0.0, floor.at.y, 0.0);
        floor.rot = DQuat::IDENTITY;
        let tree = &proto.aba.tree;
        let n = tree.links.len();
        let hinges: Vec<usize> = (0..n)
            .filter(|&i| tree.links[i].parent.is_some() && !tree.links[i].slide)
            .collect();
        let (mut lo, mut hi, mut k) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for &i in &hinges {
            lo[i] = tree.links[i].lo;
            hi[i] = tree.links[i].hi;
            // Its muscles' caps (`link_cap`: the group's, held to what it carries on the tissue tree's axial
            // joints, so a tail tip's hold isn't a 2.3 N·m group's).
            let [down, up] = link_cap(tree, i).expect("every hinge has a group");
            k[i] = HOLD_STIFFNESS * 0.5 * (down + up);
        }
        let names: Vec<String> = hinges.iter().map(|&i| tree.links[i].name.clone()).collect();
        let mirror = hinges
            .iter()
            .map(|&i| {
                let l = &tree.links[i];
                let sided = l.name.ends_with("_l") || l.name.ends_with("_r");
                if sided || l.axis.x.abs() >= 0.5 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        let link = |name: &str| tree.index(name).unwrap_or_else(|| panic!("no link {name}"));
        let (rear, front) = if body31 {
            (link("pelvis"), link("thorax_2"))
        } else {
            (0, 1)
        };
        let paws = std::array::from_fn(|l| {
            let s = &body.segments[*body.legs[l].last().unwrap()];
            let i = link(s.name);
            let com = if body31 {
                tree.links[i].com - tree.links[i].origin
            } else {
                (s.com - s.origin).as_dvec3()
            };
            (i, (s.paw.unwrap().0 - s.origin).as_dvec3(), com)
        });
        let stand = proto.aba.q.clone();
        let mut me = Self {
            proto,
            substeps,
            h: 1.0 / PHYSICS_HZ / f64::from(substeps),
            stand,
            lo,
            hi,
            k,
            hinges,
            names,
            mirror,
            rear,
            front,
            stand_height: 0.0,
            episode: EPISODE,
            noise: 0.03,
            tau: 0.0,
            friction: (1.0, 1.0),
            speeds: None,
            speed_hold: None,
            goals: None,
            course: 0,
            goal_arc: std::f64::consts::TAU,
            paws,
        };
        let mut cat = me.proto.clone();
        me.stand_height = me.trunk(&mut cat).0.y;
        me
    }

    /// Observation and action sizes.
    fn obs_len(&self) -> usize {
        19 + 4 * self.hinges.len()
    }
    fn act_len(&self) -> usize {
        2 * self.hinges.len()
    }

    /// The trunk's mean centre of mass and its front's rotation.
    fn trunk(&self, cat: &mut AbaCat) -> (DVec3, DQuat) {
        let s = cat.aba.states();
        ((s[self.rear].0 + s[self.front].0) * 0.5, s[self.front].1)
    }
}

struct Env {
    cat: AbaCat,
    rng: Rng,
    t: usize,
    last: Vec<f64>,
    /// The commands' activation: the action as the lag (`Setup::tau`) has passed it so far.
    active: Vec<f64>,
    /// The goals drawn so far (x, z) and the one asked (its index); how many reached.
    goals: Vec<DVec2>,
    goal: usize,
    reached: usize,
    phase: f64,
    speed: f64,
    /// The control step the asked speed is drawn again at (`speed_hold`).
    speed_until: usize,
    /// Each paw's time off the ground, s, and whether it was down last step.
    air: [f64; 4],
    was_down: [bool; 4],
    /// Self-check: worst torque over cap, hinge-steps over cap, checked.
    worst: f64,
    /// This step's Σ of (delivered torque / cap − 1) where above 1, for the `over_cap` term.
    excess: f64,
    over: u64,
    over_law: u64,
    checked: u64,
    /// Bodies found with a force applied from outside before a physics step (should stay 0).
    external: u64,
    /// Substeps whose solve stopped at its sweep limit, or its re-linearisation limit; its worst residual.
    sweep_limit: u64,
    relin_limit: u64,
    residual: f64,
    /// Control steps with a body other than a paw on the floor.
    touch_steps: u64,
    /// The lowest a link without a paw came to the floor, m.
    clearance: f64,
}

impl Env {
    fn reset(&mut self, setup: &Setup, speed: f64) {
        self.cat = setup.proto.clone();
        for &i in &setup.hinges {
            self.cat.aba.q[i] =
                (setup.stand[i] + setup.noise * self.rng.sym()).clamp(setup.lo[i], setup.hi[i]);
        }
        self.t = 0;
        self.last = vec![0.0; setup.act_len()];
        self.active = vec![0.0; setup.act_len()];
        self.phase = self.rng.next();
        self.speed = match setup.speeds {
            Some((lo, hi)) => lo + (hi - lo) * self.rng.next(),
            None => speed,
        };
        self.speed_until = self.hold(setup);
        let (lo, hi) = setup.friction;
        self.cat.aba.obstacles[0].friction =
            Friction::new((lo + (hi - lo) * self.rng.next()) as f32);
        self.air = [0.0; 4];
        self.was_down = [true; 4];
        self.goals.clear();
        (self.goal, self.reached) = (0, 0);
        if let Some(range) = setup.goals {
            let s = self.cat.aba.states();
            let at = (s[0].0 + s[1].0) * 0.5;
            let mut from = DVec2::new(at.x, at.z);
            // The cat faces −Z at the start (bearing 0); a course's later goals bear from the last leg,
            // the way the cat faces on reaching it.
            let mut bearing = 0.0;
            for _ in 0..setup.course.max(1) {
                let to = self.draw_goal(from, range, bearing, setup.goal_arc);
                bearing = (to.x - from.x).atan2(-(to.y - from.y));
                from = to;
            }
        }
    }

    /// The control step to draw the asked speed again at: a hold drawn in `speed_hold` from now, or never.
    fn hold(&mut self, setup: &Setup) -> usize {
        setup.speed_hold.map_or(usize::MAX, |(lo, hi)| {
            let s = lo + (hi - lo) * self.rng.next();
            self.t + (s * PHYSICS_HZ / DECIMATION as f64).round().max(1.0) as usize
        })
    }

    /// A goal `range` (m, uniform) from `from`, its bearing uniform within `arc` of `facing` (bearings
    /// from −Z towards +X, rad), appended to the course. Drawn again while it lies within `GOAL_INSET_M`
    /// of the floor's edge (or past it).
    fn draw_goal(&mut self, from: DVec2, range: (f64, f64), facing: f64, arc: f64) -> DVec2 {
        let inside = FLOOR_M / 2.0 - GOAL_INSET_M;
        for tries in 0.. {
            // Facing the edge with a narrow arc, every bearing may leave the floor: widen it to all.
            let arc = if tries < 64 {
                arc
            } else {
                std::f64::consts::TAU
            };
            let d = range.0 + (range.1 - range.0) * self.rng.next();
            let a = facing + arc * (self.rng.next() - 0.5);
            let g = from + DVec2::new(a.sin(), -a.cos()) * d;
            if g.abs().max_element() <= inside {
                self.goals.push(g);
                return g;
            }
        }
        unreachable!("an endless range")
    }

    /// The asked heading on the floor (unit x, z): to the asked goal, else the start's (−Z).
    fn asked(&self, at: DVec3) -> DVec2 {
        match self.goals.get(self.goal) {
            Some(g) => (*g - DVec2::new(at.x, at.z)).normalize_or(DVec2::NEG_Y),
            None => DVec2::NEG_Y,
        }
    }

    /// Moves to the next goal if the asked one is reached; whether it was.
    fn reach(&mut self, setup: &Setup, at: DVec3, fwd: DVec3) -> bool {
        let Some(g) = self.goals.get(self.goal).copied() else {
            return false;
        };
        if DVec2::new(at.x, at.z).distance(g) > REACH_M {
            return false;
        }
        self.reached += 1;
        if setup.course == 0 {
            let range = setup.goals.expect("goals");
            let facing = fwd.x.atan2(-fwd.z);
            self.draw_goal(g, range, facing, setup.goal_arc);
        }
        // Past the course's last goal none is asked (the start's heading, −Z).
        self.goal += 1;
        true
    }

    fn obs(&mut self, setup: &Setup, out: &mut [f32]) {
        let s = self.cat.aba.states();
        let (rear, front) = (setup.rear, setup.front);
        let (at, rot) = ((s[rear].0 + s[front].0) * 0.5, s[front].1);
        let inv = rot.inverse();
        let g = inv * DVec3::NEG_Y;
        let v = inv * ((s[rear].2 + s[front].2) * 0.5);
        let w = inv * s[front].3;
        let nh = setup.hinges.len();
        let mut o = Vec::with_capacity(setup.obs_len());
        o.extend([
            g.x,
            g.y,
            g.z,
            v.x,
            v.y,
            v.z,
            w.x * 0.3,
            w.y * 0.3,
            w.z * 0.3,
        ]);
        o.push((at.y - setup.stand_height) * 10.0);
        for &i in &setup.hinges {
            o.push(self.cat.aba.q[i] - setup.stand[i]);
        }
        for &i in &setup.hinges {
            o.push(self.cat.aba.qd[i] * 0.1);
        }
        let (loads, _) = self.cat.paws();
        o.extend(loads.iter().map(|l| f64::from(*l).min(2.0)));
        let p = self.phase * std::f64::consts::TAU;
        o.extend([p.sin(), p.cos()]);
        o.extend(self.last.iter().take(nh));
        o.push(self.speed);
        // The asked heading (−Z, the start's) from the trunk's: sin and cos of the turn back to it, the
        // steering command, so the policy can see a drift it has to undo.
        let fwd = s[front].0 - s[rear].0;
        let len = fwd.x.hypot(fwd.z).max(1e-9);
        let d = self.asked(at);
        o.extend([
            (d.x * fwd.z - d.y * fwd.x) / len,
            (d.x * fwd.x + d.y * fwd.z) / len,
        ]);
        // The last action's stiffness half (its equilibrium half is above): `act_rate` and the activation lag
        // act on all of it, so the policy must see it (the audit of 18 Dec).
        o.extend(self.last.iter().skip(nh));
        debug_assert_eq!(o.len(), setup.obs_len());
        for (d, x) in out.iter_mut().zip(o) {
            *d = x as f32;
        }
    }

    /// One control step; returns the reward terms and (terminated, truncated).
    fn step(&mut self, setup: &Setup, act: &[f32], terms: &mut [f32]) -> (bool, bool) {
        let a: Vec<f64> = act.iter().map(|x| f64::from(*x).clamp(-1.0, 1.0)).collect();
        let mut power = 0.0;
        self.excess = 0.0;
        let mut saturated = 0.0;
        for _ in 0..DECIMATION {
            // No force from outside the cat: nothing may be applied to any body (the env never sets one).
            self.external += self
                .cat
                .aba
                .applied
                .iter()
                .filter(|f| f.n.length() + f.f.length() > 0.0)
                .count() as u64;
            // The bench's `step` less its platform move (this floor is still).
            for _ in 0..setup.substeps {
                self.activate(setup, &a);
                self.cat.aba.step(setup.h);
                self.check(setup);
                for &i in &setup.hinges {
                    power += (self.cat.aba.drive_torque[i] * self.cat.aba.qd[i]).abs();
                    saturated += f64::from(u8::from(self.cat.aba.capped[i]));
                }
            }
        }
        let subs = (DECIMATION * setup.substeps as usize) as f64;
        power /= subs;
        saturated /= subs * setup.hinges.len() as f64;
        // A body other than a paw on the floor (a hock, an elbow, the belly): a cat leaning on one would not
        // count as fallen and its paws would not be loaded.
        let (touch, clear) = self.body_touch();
        self.touch_steps += u64::from(touch > 0);
        self.clearance = self.clearance.min(clear);
        let rate: f64 = a.iter().zip(&self.last).map(|(x, y)| (x - y).powi(2)).sum();
        self.last = a;
        self.t += 1;
        if self.t >= self.speed_until
            && let Some((lo, hi)) = setup.speeds
        {
            self.speed = lo + (hi - lo) * self.rng.next();
            self.speed_until = self.hold(setup);
        }
        let (freq, offsets, duties) = gait(self.speed);
        self.phase = (self.phase + freq * DECIMATION as f64 / PHYSICS_HZ).fract();

        let s = self.cat.aba.states();
        let (rear, front) = (setup.rear, setup.front);
        let at = (s[rear].0 + s[front].0) * 0.5;
        let rot = s[front].1;
        let up = (rot * DVec3::Y).y;
        let vel = (s[rear].2 + s[front].2) * 0.5;
        // Along and across the asked heading (at the start, and with no goals, −Z: vx = −v.z, vz = v.x).
        let d = self.asked(at);
        let (vx, vz) = (d.x * vel.x + d.y * vel.z, d.x * vel.z - d.y * vel.x);
        let height = at.y / setup.stand_height;
        // The gait's contact pattern (`gait`): each leg's stance window by phase.
        let (loads, _) = self.cat.paws();
        let mut ok = 0.0;
        let mut stance_phase = [false; 4];
        let mut swing_max = [0.0; 4];
        for (leg, off) in offsets.iter().enumerate() {
            let ph = (self.phase - off + 1.0).fract();
            let duty = duties[leg];
            let stance = ph < duty;
            stance_phase[leg] = stance;
            swing_max[leg] = (1.0 - duty) / freq;
            let down = loads[leg] > DOWN;
            ok += f64::from(u8::from(stance == down)) * 0.25;
        }
        // Paw slip while loaded, and swing time rewarded at touchdown (Rudin 2021's feet air time).
        // And the periodic terms of Siekmann et al. 2021 (*Sim-to-real learning of all common bipedal gaits
        // via periodic reward composition*), on the same clock: paw speed in the stance window and paw load
        // in the swing window.
        let (mut slip, mut air, mut stance_speed, mut swing_load) = (0.0, 0.0, 0.0, 0.0);
        let dt = DECIMATION as f64 / PHYSICS_HZ;
        for (leg, &(i, paw, com)) in setup.paws.iter().enumerate() {
            let (_, r, v, w) = s[i];
            let v_paw = v + w.cross(r * (paw - com));
            let down = loads[leg] > DOWN;
            if stance_phase[leg] {
                stance_speed += v_paw.x.hypot(v_paw.z);
            } else {
                swing_load += f64::from(loads[leg]).min(1.0);
            }
            if down {
                slip += v_paw.x.hypot(v_paw.z);
                if !self.was_down[leg] {
                    air += self.air[leg].min(swing_max[leg]) - SWING_S;
                }
                self.air[leg] = 0.0;
            } else {
                self.air[leg] += dt;
            }
            self.was_down[leg] = down;
        }
        let fwd = s[front].0 - s[rear].0;
        let heading = (d.x * fwd.x + d.y * fwd.z) / fwd.x.hypot(fwd.z).max(1e-9);
        let reached = f64::from(u8::from(self.reach(setup, at, fwd)));
        for (d, x) in terms.iter_mut().zip([
            vx,
            vz,
            height,
            up,
            power,
            rate,
            s[front].3.y,
            saturated,
            ok,
            self.speed,
            slip,
            air,
            heading,
            stance_speed,
            swing_load,
            reached,
            f64::from(u8::from(touch > 0)),
            self.excess,
        ]) {
            *d = x as f32;
        }
        let fallen = height < 0.6 || up < 0.6 || !at.is_finite();
        (fallen, !fallen && self.t >= setup.episode)
    }

    /// Drives every hinge from the action through the activation lag: per hinge a PD law whose equilibrium
    /// is the stand angle ± `RANGE_RAD` and whose stiffness is 0.25–1.75 of the hold's.
    fn activate(&mut self, setup: &Setup, a: &[f64]) {
        let follow = if setup.tau > 0.0 {
            1.0 - (-setup.h / setup.tau).exp()
        } else {
            1.0
        };
        for (x, &y) in self.active.iter_mut().zip(a) {
            *x += (y - *x) * follow;
        }
        let a = &self.active;
        let mut cmds: Vec<Option<Command>> = vec![None; self.cat.aba.n()];
        for (j, &i) in setup.hinges.iter().enumerate() {
            let eq = (setup.stand[i] + RANGE_RAD * a[j]).clamp(setup.lo[i], setup.hi[i]);
            let k = setup.k[i] * (1.0 + 0.75 * a[setup.hinges.len() + j]);
            cmds[i] = Some(Command {
                k: k as f32,
                c: (k * HOLD_DAMPING_S) as f32,
                theta_eq: eq as f32,
                theta_dot_ref: 0.0,
            });
        }
        self.cat.drive(&cmds);
    }

    /// The shapes other than paws within 0.5 mm of the floor (top at y = 0), by their bounds; and the
    /// lowest of the shapes on links that carry no paw (hocks, elbows, trunk, head, tail), m. A paw
    /// link's own limb capsule ends just above its paw sphere (1.7–2.2 mm with the paw down), so it only
    /// counts when it reaches the floor itself.
    fn body_touch(&mut self) -> (usize, f64) {
        let s = self.cat.aba.states();
        let tree = &self.cat.aba.tree;
        let (mut touch, mut clear) = (0, f64::INFINITY);
        for (i, link) in tree.links.iter().enumerate() {
            let carries_paw = link.shapes.iter().any(|sh| sh.paw.is_some());
            for sh in link.shapes.iter().filter(|sh| sh.paw.is_none()) {
                let at = s[i].0 + s[i].1 * sh.offset;
                let y = f64::from(sh.collider.aabb(at.as_vec3(), s[i].1.as_quat(), 0.0).min.y);
                touch += usize::from(y < 0.0005);
                if !carries_paw {
                    clear = clear.min(y);
                }
            }
        }
        (touch, clear)
    }

    /// The torques the engine delivered over the step's last substep against the Hill caps where the
    /// engine reads them: at the substep's starting angle (the end angle less h·θ̇, its integration) and
    /// its end rate, the other hinges at their starting rates.
    fn check(&mut self, setup: &Setup) {
        let aba = &self.cat.aba;
        let h = setup.h;
        // The solve's convergence: its sweep limit, its re-linearisation limit (`RELINEARISE_MAX`, 3).
        self.sweep_limit += u64::from(aba.sweeps >= aba.settings.iterations);
        self.relin_limit += u64::from(aba.relinearised >= 3);
        self.residual = self.residual.max(aba.residual);
        for i in 1..aba.n() {
            let Some(group) = self.cat.groups[i] else {
                continue;
            };
            let start = aba.q[i] - h * aba.qd[i];
            let [down, up] = aba
                .caps
                .caps_moving(i, group, start, aba.qd[i], 1.0, aba.cap_rates());
            let tau = aba.drive_torque[i];
            let cap = if tau >= 0.0 { up } else { down };
            let ratio = tau.abs() / cap.max(1e-9);
            self.checked += 1;
            if tau.abs() > cap * 1.02 + 1e-3 {
                self.over += 1;
                // Over the cap with the hinge not boxed at it: the law's own torque, which the engine
                // should have boxed.
                if !aba.capped[i] {
                    self.over_law += 1;
                }
            }
            if tau.abs() > 1e-3 {
                self.worst = self.worst.max(ratio);
                self.excess += (ratio - 1.0).max(0.0);
            }
        }
    }
}

fn arg(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map_or(default, |v| v.parse().expect("a number"))
}

fn write_f32(out: &mut impl Write, xs: &[f32]) {
    let bytes: Vec<u8> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
    out.write_all(&bytes).expect("stdout");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n = arg(&args, "--envs", 64);
    let threads = arg(&args, "--threads", 8).max(1);
    let seed = arg(&args, "--seed", 1) as u64;
    // The caps are the engine's Hill model (`PHYSCAT_CAPS` unset or `hill`), nothing weaker or stronger.
    assert!(
        std::env::var("PHYSCAT_CAPS").map_or(true, |c| c == "hill"),
        "physcat-learn-env trains against the Hill caps: unset PHYSCAT_CAPS"
    );
    let body31 = match arg(&args, "--body", 18) {
        18 => false,
        31 => true,
        b => panic!("--body is 18 or 31, not {b}"),
    };
    let mut setup = Setup::new(body31);
    setup.episode = arg(&args, "--episode", EPISODE);
    setup.noise = arg(&args, "--noise", 30) as f64 / 1000.0;
    setup.tau = arg(&args, "--tau-ms", 0) as f64 / 1000.0;
    let pair = |name: &str| {
        args.iter().position(|a| a == name).map(|i| {
            let v = |k: usize| args[i + k].parse::<f64>().expect("a number") / 1000.0;
            (v(1), v(2))
        })
    };
    setup.friction = pair("--friction").unwrap_or(setup.friction);
    setup.speeds = pair("--speeds");
    setup.speed_hold = pair("--speed-hold");
    setup.goals = pair("--goals");
    setup.course = arg(&args, "--course", 0);
    setup.goal_arc = (arg(&args, "--goal-arc", 360) as f64).to_radians();
    // The solve's sweeps (`Settings::iterations`, the shipped 30 unless `--sweeps` asks more), to test whether
    // a policy depends on the solve stopping short of convergence.
    let sweeps = arg(&args, "--sweeps", setup.proto.aba.settings.iterations);
    setup.proto.aba.settings.iterations = sweeps;
    if !body31 {
        assert_eq!(setup.hinges.len(), 17, "the 18-body cat has 17 hinges");
    }
    let (obs_len, act_len) = (setup.obs_len(), setup.act_len());
    let mut speed = 0.4;
    let mut envs: Vec<Env> = (0..n)
        .map(|e| Env {
            cat: setup.proto.clone(),
            rng: Rng(0x9E37_79B9_7F4A_7C15 ^ (seed * 1_000_003 + e as u64 + 1)),
            t: 0,
            last: vec![0.0; act_len],
            active: vec![0.0; act_len],
            goals: Vec::new(),
            goal: 0,
            reached: 0,
            phase: 0.0,
            speed_until: usize::MAX,
            speed,
            air: [0.0; 4],
            was_down: [true; 4],
            worst: 0.0,
            excess: 0.0,
            over: 0,
            over_law: 0,
            checked: 0,
            external: 0,
            sweep_limit: 0,
            relin_limit: 0,
            residual: 0.0,
            touch_steps: 0,
            clearance: f64::INFINITY,
        })
        .collect();
    let mut steps = 0u64;
    let k = TERMS.len();
    let mut obs = vec![0f32; n * obs_len];
    let mut terms = vec![0f32; n * k];
    let mut flags = vec![0f32; n * 2];

    if args.iter().any(|a| a == "--bench") {
        let t0 = std::time::Instant::now();
        let reps = arg(&args, "--reps", 200);
        let zero = vec![0f32; n * act_len];
        envs.iter_mut().for_each(|e| e.reset(&setup, speed));
        for _ in 0..reps {
            par_step(
                &setup, &mut envs, &zero, &mut obs, &mut terms, &mut flags, threads, speed,
            );
        }
        let dt = t0.elapsed().as_secs_f64();
        let falls: f32 = flags.chunks(2).map(|f| f[0]).sum();
        let (worst, over) = envs
            .iter()
            .fold((0f64, 0u64), |a, e| (a.0.max(e.worst), a.1 + e.over));
        println!(
            "envs {n} threads {threads}: {:.0} control steps/s ({:.0} physics steps/s); zero action: mean height {:.3}, falls at end {falls}, worst τ/cap {worst:.3}, over cap {over}",
            (n * reps) as f64 / dt,
            (n * reps * DECIMATION) as f64 / dt,
            terms.chunks(k).map(|t| t[2]).sum::<f32>() / n as f32,
        );
        return;
    }

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    // For drawing: each link's parent, its centre of mass and paw sphere from its origin (rest root space,
    // turned by its rotation); the paws are `BODY`'s, whose limb links both trees share.
    let tree = &setup.proto.aba.tree;
    let parents: Vec<i64> = tree
        .links
        .iter()
        .map(|l| l.parent.map_or(-1, |p| p as i64))
        .collect();
    let coms: Vec<[f32; 3]> = tree
        .links
        .iter()
        .map(|l| (l.com - l.origin).as_vec3().to_array())
        .collect();
    let paws: Vec<Option<[f32; 4]>> = tree
        .links
        .iter()
        .map(|l| {
            let s = &BODY.segments[BODY.segments.iter().position(|s| s.name == l.name)?];
            s.paw.map(|(c, r)| {
                let d = c - s.origin;
                [d.x, d.y, d.z, r]
            })
        })
        .collect();
    writeln!(
        out,
        "{}",
        serde_json::json!({"obs": obs_len, "act": act_len, "terms": TERMS, "envs": n,
            "hinges": setup.names, "mirror": setup.mirror, "body": if body31 { 31 } else { 18 },
            "dt": DECIMATION as f64 / PHYSICS_HZ, "episode": setup.episode, "bodies": tree.links.len(),
            "parents": parents, "coms": coms, "paws": paws,
            "trunk": [setup.rear, setup.front], "paw_links": setup.paws.map(|p| p.0),
            "names": tree.links.iter().map(|l| l.name.as_str()).collect::<Vec<_>>()})
    )
    .unwrap();
    out.flush().unwrap();
    let mut input = std::io::stdin().lock();
    let mut cmd = [0u8; 1];
    let mut buf = vec![0u8; n * act_len * 4];
    let mut acts = vec![0f32; n * act_len];
    while input.read_exact(&mut cmd).is_ok() {
        match cmd[0] {
            b'R' => {
                for (e, o) in envs.iter_mut().zip(obs.chunks_mut(obs_len)) {
                    e.reset(&setup, speed);
                    e.obs(&setup, o);
                }
                write_f32(&mut out, &obs);
            }
            b'S' => {
                input.read_exact(&mut buf).expect("actions");
                for (a, b) in acts.iter_mut().zip(buf.chunks(4)) {
                    *a = f32::from_le_bytes(b.try_into().unwrap());
                }
                par_step(
                    &setup, &mut envs, &acts, &mut obs, &mut terms, &mut flags, threads, speed,
                );
                steps += 1;
                write_f32(&mut out, &obs);
                write_f32(&mut out, &terms);
                write_f32(&mut out, &flags);
            }
            b'C' => {
                let worst = envs.iter().map(|e| e.worst).fold(0.0, f64::max);
                let over: u64 = envs.iter().map(|e| e.over).sum();
                let checked: u64 = envs.iter().map(|e| e.checked).sum();
                let over_law: u64 = envs.iter().map(|e| e.over_law).sum();
                let external: u64 = envs.iter().map(|e| e.external).sum();
                let sweep_limit: u64 = envs.iter().map(|e| e.sweep_limit).sum();
                let relin_limit: u64 = envs.iter().map(|e| e.relin_limit).sum();
                let residual = envs.iter().map(|e| e.residual).fold(0.0, f64::max);
                let touch_steps: u64 = envs.iter().map(|e| e.touch_steps).sum();
                let clearance = envs
                    .iter()
                    .map(|e| e.clearance)
                    .fold(f64::INFINITY, f64::min);
                for e in &mut envs {
                    (e.worst, e.over, e.over_law, e.checked, e.external) = (0.0, 0, 0, 0, 0);
                    (e.sweep_limit, e.relin_limit, e.residual, e.touch_steps) = (0, 0, 0.0, 0);
                    e.clearance = f64::INFINITY;
                }
                let counts = [
                    worst as f32,
                    over as f32,
                    checked as f32,
                    steps as f32,
                    over_law as f32,
                    external as f32,
                    sweep_limit as f32,
                    relin_limit as f32,
                    residual as f32,
                    touch_steps as f32,
                    clearance as f32,
                ];
                write_f32(&mut out, &counts);
            }
            b'P' => {
                let flat: Vec<f32> = envs
                    .iter_mut()
                    .flat_map(|e| e.cat.aba.states())
                    .flat_map(|(p, r, ..)| [p.x, p.y, p.z, r.x, r.y, r.z, r.w].map(|x| x as f32))
                    .collect();
                write_f32(&mut out, &flat);
            }
            b'G' => {
                // Each env's asked goal (x, z; NaN with none), its index and the goals reached.
                let flat: Vec<f32> = envs
                    .iter()
                    .flat_map(|e| {
                        let g = e.goals.get(e.goal).copied().unwrap_or(DVec2::NAN);
                        [g.x, g.y, e.goal as f64, e.reached as f64].map(|x| x as f32)
                    })
                    .collect();
                write_f32(&mut out, &flat);
            }
            b'K' => {
                // Each env's course: its first `--course` goals (x, z), NaN where not drawn.
                let len = setup.course.max(1);
                let flat: Vec<f32> = envs
                    .iter()
                    .flat_map(|e| {
                        (0..len).flat_map(|i| {
                            let g = e.goals.get(i).copied().unwrap_or(DVec2::NAN);
                            [g.x as f32, g.y as f32]
                        })
                    })
                    .collect();
                write_f32(&mut out, &flat);
            }
            b'F' => {
                let mut b = [0u8; 4];
                input.read_exact(&mut b).expect("speed");
                speed = f64::from(f32::from_le_bytes(b));
            }
            b'V' => {
                let mut b = [0u8; 4];
                input.read_exact(&mut b).expect("speed");
                for e in &mut envs {
                    e.speed = f64::from(f32::from_le_bytes(b));
                }
            }
            b'W' => {
                let flat: Vec<f32> = envs
                    .iter()
                    .flat_map(|e| {
                        let (f, phase, duty) = gait(e.speed);
                        std::iter::once(f)
                            .chain(phase)
                            .chain(duty)
                            .map(|x| x as f32)
                    })
                    .collect();
                write_f32(&mut out, &flat);
            }
            other => panic!("unknown command {other}"),
        }
        out.flush().unwrap();
    }
}

#[allow(clippy::too_many_arguments)]
fn par_step(
    setup: &Setup,
    envs: &mut [Env],
    acts: &[f32],
    obs: &mut [f32],
    terms: &mut [f32],
    flags: &mut [f32],
    threads: usize,
    speed: f64,
) {
    let k = TERMS.len();
    let (no, na) = (setup.obs_len(), setup.act_len());
    let per = envs.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for ((((e, a), o), t), f) in envs
            .chunks_mut(per)
            .zip(acts.chunks(per * na))
            .zip(obs.chunks_mut(per * no))
            .zip(terms.chunks_mut(per * k))
            .zip(flags.chunks_mut(per * 2))
        {
            scope.spawn(move || {
                for ((((env, a), o), t), f) in e
                    .iter_mut()
                    .zip(a.chunks(na))
                    .zip(o.chunks_mut(no))
                    .zip(t.chunks_mut(k))
                    .zip(f.chunks_mut(2))
                {
                    let (term, trunc) = env.step(setup, a, t);
                    f[0] = f32::from(u8::from(term));
                    f[1] = f32::from(u8::from(trunc));
                    if term || trunc {
                        env.reset(setup, speed);
                    }
                    env.obs(setup, o);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{FLOOR_M, Setup, gait};
    use bevy::math::DVec3;

    /// The floor is a `FLOOR_M` square about the start, its top at y = 0 out to its edge in every direction.
    #[test]
    fn floor_is_a_square_about_the_start() {
        let floor = &Setup::new(true).proto.aba.obstacles[0];
        let h = FLOOR_M / 2.0;
        for (x, z) in [
            (1.0, 0.0),
            (0.0, 1.0),
            (-1.0, 0.0),
            (0.0, -1.0),
            (1.0, 1.0),
            (-1.0, -1.0),
        ] {
            let top = floor.top_below(DVec3::new(x * (h - 1.0), 0.0, z * (h - 1.0)), 1.0);
            assert!(top.is_some_and(|y| y.abs() < 1e-3), "({x}, {z}): {top:?}");
            assert_eq!(
                floor.top_below(DVec3::new(x * (h + 1.0), 0.0, z * (h + 1.0)), 1.0),
                None
            );
        }
    }

    /// The 31-body's env drives every hinge of its tree (the 16 limb hinges and the 42 spine, neck, head
    /// and tail ones), finds its trunk and its four paws in leg order, and mirrors only the midline yaw and
    /// roll hinges; the 18-body's is as it was (17 hinges, its halves the trunk, nothing mirrored).
    #[test]
    fn both_bodies_set_up_from_their_trees() {
        let s18 = Setup::new(false);
        assert_eq!(
            (s18.hinges.len(), s18.obs_len(), s18.act_len()),
            (17, 87, 34)
        );
        assert_eq!((s18.rear, s18.front), (0, 1));
        assert!(s18.mirror.iter().all(|m| *m == 1.0));
        let s31 = Setup::new(true);
        let tree = &s31.proto.aba.tree;
        assert_eq!(s31.hinges.len(), 58);
        assert_eq!((s31.obs_len(), s31.act_len()), (251, 116));
        assert_eq!(tree.links[s31.rear].name, "pelvis");
        assert_eq!(tree.links[s31.front].name, "thorax_2");
        let paws = s31.paws.map(|p| tree.links[p.0].name.as_str());
        assert_eq!(paws, ["forearm_l", "forearm_r", "tarsus_l", "tarsus_r"]);
        for (name, m) in s31.names.iter().zip(&s31.mirror) {
            let flips = name.ends_with(".yaw")
                || !(name.contains('.') || name.ends_with("_l") || name.ends_with("_r"));
            assert_eq!(*m == -1.0, flips, "{name}");
        }
    }

    /// The walk hands over to the trot without a jump in stride frequency or duty, and every gait's
    /// frequency and duty stay inside the table's ranges for it.
    #[test]
    fn gaits_join_and_stay_in_the_table() {
        let (fw, _, dw) = gait(1.05 - 1e-9);
        let (ft, _, dt) = gait(1.05);
        assert!((fw - ft).abs() < 0.1, "walk {fw:.2} Hz, trot {ft:.2} Hz");
        for leg in 0..4 {
            assert!(
                (dw[leg] - dt[leg]).abs() < 0.03,
                "leg {leg}: {:.2} vs {:.2}",
                dw[leg],
                dt[leg]
            );
        }
        for v in [1.5, 2.0 - 1e-9] {
            let (f, _, d) = gait(v);
            assert!((1.8..=2.9).contains(&f), "trot at {v}: {f:.2} Hz");
            assert!(
                d.iter().all(|x| (0.34..=0.56).contains(x)),
                "trot at {v}: {d:?}"
            );
        }
        for v in [2.5, 3.0, 4.0, 6.0] {
            let (f, _, d) = gait(v);
            assert!((2.5..=4.0).contains(&f), "gallop at {v}: {f:.2} Hz");
            assert!(
                d.iter().all(|x| (0.25..=0.44).contains(x)),
                "gallop at {v}: {d:?}"
            );
        }
    }
}
