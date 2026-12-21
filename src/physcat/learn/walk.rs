//! The learned walk (`tools/learn`): the policy's cat set-up, observation and drive, shared by the trainer's env
//! server (`env.rs`) and the game, and the game's plant that steps the same 31-body cat on the level under
//! the policy's mean action.
//!
//! The policy acts only through muscle-limited joint drives (`activate`); nothing pushes the root.

use std::io::Read;
use std::path::Path;

use avian3d::prelude::Collider;
use bevy::math::{DQuat, DVec2, DVec3};
use bevy::prelude::*;

use crate::physcat::aba::caps::link_cap;
use crate::physcat::aba::harness::{AbaCat, tree_bones};
use crate::physcat::aba::model::Tree;
use crate::physcat::aba::solver::{Pad, Settings};
use crate::physcat::aba::world::{Obstacle, shape_bounds};
use crate::physcat::body::SegmentState;
use crate::physcat::body::{BODY, Stance};
use crate::physcat::muscle::Command;
use crate::physcat::plant::NextLevel;
use crate::physcat::plant::{BoxGround, Plant, ground};
use crate::physcat::{DROP_M, PHYSICS_HZ};
use crate::telemetry::record::GroundProbe;

/// Physics steps per control step: the policy acts at 60 Hz.
pub const DECIMATION: usize = 4;
/// Episode length, control steps (10 s), unless `--episode` sets another.
pub const EPISODE: usize = 600;
/// How far the policy may move a hinge's equilibrium from its standing angle, rad.
pub const RANGE_RAD: f64 = 0.8;
/// The tarsus's range, rad: wide enough for the reference walk's hock at its joint limit (-0.91 rad, stand 0.02;
/// tools/gpu-learn's `TARSUS_RANGE_RAD`).
pub const TARSUS_RANGE_RAD: f64 = 0.95;

/// How far the policy may move hinge `name`'s equilibrium from its standing angle, rad.
pub fn range_rad(name: &str) -> f64 {
    if name.starts_with("tarsus") {
        TARSUS_RANGE_RAD
    } else {
        RANGE_RAD
    }
}
/// The stance hold's stiffness per N·m of the hinge's mean cap (`link_cap`) (the scale bench's `HOLD_STIFFNESS`),
/// and damping time.
pub const HOLD_STIFFNESS: f64 = 7.9;
pub const HOLD_DAMPING_S: f64 = 0.03;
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
pub fn gait(v: f64) -> (f64, [f64; 4], [f64; 4]) {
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

/// The floor: a square this wide, m, centred on the start. A 30 s exam walks about 12 m and a course of 6
/// goals 5 m apart ends within 30 m, so both stay well inside its ±50 m.
pub const FLOOR_M: f64 = 100.0;

/// What every env shares: the standing cat and its hinges.
pub struct Setup {
    pub proto: AbaCat,
    /// The engine's substeps per physics step, and their length, s. The env runs them one at a time (the
    /// proto's `settings.substeps` is 1, stepped `substeps` times by `h`: the same integration as one
    /// `step(1/PHYSICS_HZ)`) so the self-check sees every substep.
    pub substeps: u32,
    pub h: f64,
    pub stand: Vec<f64>,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub k: Vec<f64>,
    /// Hinged links (all but the root), in action order, and their names.
    pub hinges: Vec<usize>,
    pub names: Vec<String>,
    /// Each hinge's sign under the left-right mirror: a midline hinge turning about a yaw or roll axis turns
    /// the other way (−1); a pitch hinge and a sided limb hinge (its side's axes mirror the other's) don't.
    pub mirror: Vec<f64>,
    /// The trunk's rear and front links (18-body: its halves; 31-body: pelvis and thorax_2, where `AbaCat31`
    /// maps the 18-body's halves).
    pub rear: usize,
    pub front: usize,
    pub stand_height: f64,
    /// Episode length, control steps.
    pub episode: usize,
    /// Each hinge starts this far (rad, uniform ±) from its stand angle; `--noise` in mrad, 30 by default.
    pub noise: f64,
    /// Activation time constant, s (`--tau-ms`; 0, the default, is none): the drive commands follow the
    /// policy's through a first-order lag each substep, as muscle activation follows excitation (10–40 ms),
    /// so a torque cannot flip from one cap to the other within a substep.
    pub tau: f64,
    /// Floor friction drawn per episode, uniform in this range (`--friction lo hi`, in thousandths; the
    /// default is the shipped 1.0 alone).
    pub friction: (f64, f64),
    /// Asked speed drawn per episode, uniform in this range (`--speeds lo hi`, mm/s), else `F`'s.
    pub speeds: Option<(f64, f64)>,
    /// With `speeds`: the asked speed is drawn again after a hold drawn uniform in this range (`--speed-hold
    /// lo hi`, ms), so episodes change gait (walk to gallop and back). None holds it all episode.
    pub speed_hold: Option<(f64, f64)>,
    /// Goals (`--goals lo hi`, mm): the asked heading is the way to a goal on the floor, each drawn this
    /// far (uniform) in any direction from the last (the first from the start). None asks the start's
    /// heading (−Z) throughout.
    pub goals: Option<(f64, f64)>,
    /// With goals: a course of this many (`--course n`), then the last is held; 0 draws a new goal each time
    /// one is reached.
    pub course: usize,
    /// With goals: each drawn within this arc (rad, centred) of the cat's facing when it is drawn
    /// (`--goal-arc`, degrees; 360, any direction, by default). A turning curriculum.
    pub goal_arc: f64,
    /// Each leg's paw link, its paw centre and centre of mass from its origin (rest root space).
    pub paws: [(usize, DVec3, DVec3); 4],
}

impl Setup {
    /// The cat standing on the floor: `body31` the 31-body, else the 18-body.
    pub fn new(body31: bool) -> Self {
        // The 31-body stands at the quiet stance (Stapley et al. 2002), the 18-body at the tilt track it
        // was tuned on (`Stance`).
        Self::at_stance(body31, if body31 { Stance::Quiet } else { Stance::Tilt })
    }

    /// `new` at a given stance: a policy is trained on one (its stand angles are in what it observes).
    pub fn at_stance(body31: bool, stance: Stance) -> Self {
        let body = &*BODY;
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
    pub fn obs_len(&self) -> usize {
        19 + 4 * self.hinges.len()
    }
    pub fn act_len(&self) -> usize {
        2 * self.hinges.len()
    }

    /// The trunk's mean centre of mass and its front's rotation.
    pub fn trunk(&self, cat: &mut AbaCat) -> (DVec3, DQuat) {
        let s = cat.aba.states();
        ((s[self.rear].0 + s[self.front].0) * 0.5, s[self.front].1)
    }
}

pub fn observe(
    setup: &Setup,
    cat: &mut AbaCat,
    phase: f64,
    last: &[f64],
    speed: f64,
    asked: impl Fn(DVec3) -> DVec2,
    out: &mut [f32],
) {
    let s = cat.aba.states();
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
    // The trunk's height over the ground under it (the highest box top below it), not over y = 0, so a step
    // or a raised floor reads as level ground.
    let over = BoxGround(&cat.aba.obstacles)
        .height_above(at.as_vec3())
        .map_or(at.y, f64::from);
    o.push((over - setup.stand_height) * 10.0);
    for &i in &setup.hinges {
        o.push(cat.aba.q[i] - setup.stand[i]);
    }
    for &i in &setup.hinges {
        o.push(cat.aba.qd[i] * 0.1);
    }
    let (loads, _) = cat.paws();
    o.extend(loads.iter().map(|l| f64::from(*l).min(2.0)));
    let p = phase * std::f64::consts::TAU;
    o.extend([p.sin(), p.cos()]);
    o.extend(last.iter().take(nh));
    o.push(speed);
    // The asked heading (−Z, the start's) from the trunk's: sin and cos of the turn back to it, the
    // steering command, so the policy can see a drift it has to undo.
    let fwd = s[front].0 - s[rear].0;
    let len = fwd.x.hypot(fwd.z).max(1e-9);
    let d = asked(at);
    o.extend([
        (d.x * fwd.z - d.y * fwd.x) / len,
        (d.x * fwd.x + d.y * fwd.z) / len,
    ]);
    // The last action's stiffness half (its equilibrium half is above): `act_rate` and the activation lag
    // act on all of it, so the policy must see it (the audit of 18 Dec).
    o.extend(last.iter().skip(nh));
    debug_assert_eq!(o.len(), setup.obs_len());
    for (d, x) in out.iter_mut().zip(o) {
        *d = x as f32;
    }
}

/// Drives every hinge from the action through the activation lag: per hinge a PD law whose equilibrium
/// is the stand angle ± `range_rad` and whose stiffness is 0.25–1.75 of the hold's.
pub fn activate(setup: &Setup, cat: &mut AbaCat, active: &mut [f64], a: &[f64]) {
    let follow = if setup.tau > 0.0 {
        1.0 - (-setup.h / setup.tau).exp()
    } else {
        1.0
    };
    for (x, &y) in active.iter_mut().zip(a) {
        *x += (y - *x) * follow;
    }
    let a = &*active;
    let mut cmds: Vec<Option<Command>> = vec![None; cat.aba.n()];
    for (j, &i) in setup.hinges.iter().enumerate() {
        let eq =
            (setup.stand[i] + range_rad(&setup.names[j]) * a[j]).clamp(setup.lo[i], setup.hi[i]);
        let k = setup.k[i] * (1.0 + 0.75 * a[setup.hinges.len() + j]);
        cmds[i] = Some(Command {
            k: k as f32,
            c: (k * HOLD_DAMPING_S) as f32,
            theta_eq: eq as f32,
            theta_dot_ref: 0.0,
        });
    }
    cat.drive(&cmds);
}

/// The trained actor: normalise (clamped to ±5), three ELU layers, a linear output. Its weights are a flat
/// file (`tools/learn/export_walk.py`), so any checkpoint's actor can be dropped in by path.
pub struct Policy {
    mean: Vec<f32>,
    std: Vec<f32>,
    /// The stance the cat stood at in training.
    pub stance: Stance,
    /// The activation lag it trained with (`--tau-ms`), s.
    pub tau_s: f64,
    /// Each layer: inputs, outputs, weights (output-major), biases.
    layers: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
}

impl Policy {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| format!("walk policy {}: {e}", path.display()))?;
        let bad = || format!("walk policy {}: not a CATWALK1 file", path.display());
        let mut at = 8;
        if bytes.get(..8) != Some(b"CATWALK1") {
            return Err(bad());
        }
        let u32s = |at: &mut usize| -> Result<usize, String> {
            let b = bytes.get(*at..*at + 4).ok_or_else(bad)?;
            *at += 4;
            Ok(u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
        };
        let (obs, _act) = (u32s(&mut at)?, u32s(&mut at)?);
        let floats = |at: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let b = bytes.get(*at..*at + 4 * n).ok_or_else(bad)?;
            *at += 4 * n;
            Ok(b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        };
        let mean = floats(&mut at, obs)?;
        let std = floats(&mut at, obs)?;
        let stance = match u32s(&mut at)? {
            0 => Stance::Tilt,
            1 => Stance::Quiet,
            _ => return Err(bad()),
        };
        let tau_ms = u32s(&mut at)?;
        let n = u32s(&mut at)?;
        let mut layers = Vec::new();
        for _ in 0..n {
            let (i, o) = (u32s(&mut at)?, u32s(&mut at)?);
            let w = floats(&mut at, i * o)?;
            let b = floats(&mut at, o)?;
            layers.push((i, o, w, b));
        }
        Ok(Self {
            mean,
            std,
            stance,
            tau_s: tau_ms as f64 / 1000.0,
            layers,
        })
    }

    pub fn obs_len(&self) -> usize {
        self.mean.len()
    }

    pub fn act_len(&self) -> usize {
        self.layers.last().map_or(0, |l| l.1)
    }

    /// The mean action for `obs`.
    pub fn act(&self, obs: &[f32]) -> Vec<f32> {
        let mut x: Vec<f32> = obs
            .iter()
            .zip(self.mean.iter().zip(&self.std))
            .map(|(o, (m, s))| ((o - m) / s).clamp(-5.0, 5.0))
            .collect();
        let last = self.layers.len() - 1;
        for (k, (i, o, w, b)) in self.layers.iter().enumerate() {
            let mut y: Vec<f32> = (0..*o)
                .map(|r| {
                    b[r] + w[r * i..(r + 1) * i]
                        .iter()
                        .zip(&x)
                        .map(|(a, c)| a * c)
                        .sum::<f32>()
                })
                .collect();
            if k < last {
                for v in &mut y {
                    if *v < 0.0 {
                        *v = v.exp() - 1.0;
                    }
                }
            }
            x = y;
        }
        x
    }
}

/// The asked walking speeds the policy was trained over, m/s: it walks 0.2–0.4, and stands at 0.
pub const WALK_SPEEDS: (f64, f64) = (0.2, 0.4);

/// The get-up policy (`tools/getup`) the plant loads beside the walk when the file is there: same body,
/// observation and action as the walk, trained to stand up from falls.
pub const GETUP_POLICY: &str = "assets/walk/getup.bin";
/// The fall limits (the walk tests' and the battery's): the trunk under this share of its standing height over
/// the ground beneath it, or its up vector's height under this. Past them the get-up policy takes over.
pub const FALL_HEIGHT: f64 = 0.6;
pub const FALL_UP: f64 = 0.6;
/// Standing again (`tools/getup/getup_env.py`'s test, less its body-touch check): up vector over `STAND_UP`,
/// trunk over `STAND_HEIGHT` of its standing height, every paw carrying over `STAND_LOAD` body weights and the
/// trunk under `STAND_SPEED` m/s, for `STAND_HOLD` control steps (0.5 s); then the walk takes over again.
const STAND_UP: f64 = 0.9;
const STAND_HEIGHT: f64 = 0.85;
const STAND_LOAD: f32 = 0.05;
const STAND_SPEED: f64 = 0.25;
const STAND_HOLD: usize = 30;

/// The learned walk's cat as the game's plant: the 31-body tissue cat the policy trained on, on the level's
/// colliders, its hinges driven only by the policy at 60 Hz (`DECIMATION` physics steps per action). The
/// `Plant` seam's commands are ignored; `set_intent` is the asked speed and heading.
pub struct LearnedCat {
    setup: Setup,
    cat: AbaCat,
    policy: Policy,
    next: NextLevel,
    active: Vec<f64>,
    last: Vec<f64>,
    action: Vec<f64>,
    phase: f64,
    speed: f64,
    /// The asked heading on the floor (unit x, z) in the body's frame.
    asked: DVec2,
    tick: usize,
    /// Segment (by `BODY`) to link, and the trunk halves' offsets from their links' origins.
    body_to_link: Vec<usize>,
    rear_offset: DVec3,
    front_offset: DVec3,
    weight: f64,
    /// The get-up policy, and while it drives, how many control steps the cat has stood (`None` while the
    /// walk drives).
    getup: Option<Policy>,
    getting_up: Option<usize>,
}

impl LearnedCat {
    /// The cat standing on `obstacles` (`floor` the height of the ground under its paws), facing -Z.
    pub fn new(
        policy: Policy,
        floor: f32,
        obstacles: Vec<Obstacle>,
        next: NextLevel,
    ) -> Result<Self, String> {
        let mut setup = Setup::at_stance(true, policy.stance);
        setup.tau = policy.tau_s;
        if (policy.obs_len(), policy.act_len()) != (setup.obs_len(), setup.act_len()) {
            return Err(format!(
                "the walk policy is {} in, {} out; the 31-body cat needs {} in, {} out",
                policy.obs_len(),
                policy.act_len(),
                setup.obs_len(),
                setup.act_len()
            ));
        }
        let mut cat = setup.proto.clone();
        cat.aba.obstacles = obstacles;
        cat.aba.root_at.y += f64::from(floor);
        let tree = &cat.aba.tree;
        let body = &*BODY;
        let mut body_to_link = vec![0usize; body.segments.len()];
        body_to_link[crate::physcat::body::REAR] = setup.rear;
        body_to_link[crate::physcat::body::FRONT] = setup.front;
        for (seg, s) in body.segments.iter().enumerate().skip(2) {
            body_to_link[seg] = tree
                .index(s.name)
                .ok_or_else(|| format!("no 31-body link {}", s.name))?;
        }
        let d3 = |v: Vec3| v.as_dvec3();
        let rear_offset =
            d3(body.segments[crate::physcat::body::REAR].origin) - tree.links[setup.rear].origin;
        let front_offset =
            d3(body.segments[crate::physcat::body::FRONT].origin) - tree.links[setup.front].origin;
        let weight = tree.links.iter().map(|l| l.mass).sum::<f64>() * cat.aba.settings.gravity;
        let n = setup.act_len();
        // No get-up file is no get-up; a file that doesn't load is an error, not silently none.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(GETUP_POLICY);
        let getup = if path.exists() {
            Some(Policy::load(&path)?)
        } else {
            None
        };
        Ok(Self {
            setup,
            cat,
            policy,
            next,
            active: vec![0.0; n],
            last: vec![0.0; n],
            action: vec![0.0; n],
            phase: 0.0,
            speed: 0.0,
            asked: DVec2::NEG_Y,
            tick: 0,
            body_to_link,
            rear_offset,
            front_offset,
            weight,
            getup: None,
            getting_up: None,
        }
        .with_getup(getup))
    }

    /// The cat with `getup` (or none) to stand it up after a fall. A policy that doesn't fit the cat or the
    /// walk's activation lag is left out.
    pub fn with_getup(mut self, getup: Option<Policy>) -> Self {
        self.getup = getup.filter(|p| {
            (p.obs_len(), p.act_len()) == (self.setup.obs_len(), self.setup.act_len())
                && p.tau_s == self.setup.tau
        });
        self.getting_up = None;
        self
    }

    /// Whether the plant has a get-up policy.
    pub fn can_get_up(&self) -> bool {
        self.getup.is_some()
    }

    /// Whether the get-up policy is driving (the cat fell and hasn't stood since).
    pub fn recovering(&self) -> bool {
        self.getting_up.is_some()
    }

    /// Each hinge's (lower limit, standing angle, upper limit), rad, in action order.
    pub fn hinge_ranges(&self) -> Vec<(f64, f64, f64)> {
        let s = &self.setup;
        s.hinges
            .iter()
            .map(|&i| (s.lo[i], s.stand[i], s.hi[i]))
            .collect()
    }

    /// Puts the cat at rest in the air: its root turned by `rot`, each hinge at `angles` (action order), its
    /// lowest shape `lift` m above the ground under it. The get-up policy (if any) drives from here.
    pub fn drop_from(&mut self, rot: DQuat, angles: &[f64], lift: f64) {
        let aba = &mut self.cat.aba;
        for (&i, &a) in self.setup.hinges.iter().zip(angles) {
            aba.q[i] = a.clamp(self.setup.lo[i], self.setup.hi[i]);
        }
        aba.qd.iter_mut().for_each(|v| *v = 0.0);
        aba.root_rot = rot;
        aba.root_vel = Default::default();
        let states = aba.states();
        let mut low = f64::INFINITY;
        for (i, (at, r, ..)) in states.iter().enumerate() {
            for shape in &aba.tree.links[i].shapes {
                let b = shape_bounds(&shape.collider, *at + *r * shape.offset, *r, 0.0);
                low = low.min(f64::from(b.min.y));
            }
        }
        let p = (states[self.setup.rear].0 + states[self.setup.front].0) * 0.5;
        let ground = BoxGround(&aba.obstacles)
            .height_above(p.as_vec3())
            .map_or(0.0, |h| p.y - f64::from(h));
        aba.root_at.y += ground + lift - low;
        self.active.iter_mut().for_each(|a| *a = 0.0);
        self.tick = 0;
        self.getting_up = self.getup.as_ref().map(|_| 0);
    }

    /// The trunk's height over the ground under it as a share of standing, its up vector's height, and its
    /// speed, m/s.
    fn posture(&mut self) -> (f64, f64, f64) {
        let s = self.cat.aba.states();
        let (rear, front) = (s[self.setup.rear], s[self.setup.front]);
        let at = (rear.0 + front.0) * 0.5;
        let h = BoxGround(&self.cat.aba.obstacles)
            .height_above(at.as_vec3())
            .map_or(at.y, f64::from);
        let speed = ((rear.2 + front.2) * 0.5).length();
        (h / self.setup.stand_height, (front.1 * DVec3::Y).y, speed)
    }

    /// Hands the cat to the get-up policy past the fall limits, and back to the walk once it has stood
    /// `STAND_HOLD` control steps.
    fn switch(&mut self) {
        if self.getup.is_none() {
            return;
        }
        let (h, up, speed) = self.posture();
        match self.getting_up {
            None if h < FALL_HEIGHT || up < FALL_UP => self.getting_up = Some(0),
            None => {}
            Some(stood) => {
                let loaded = self.paws().0.iter().all(|l| *l > STAND_LOAD);
                let standing = up > STAND_UP && h > STAND_HEIGHT && loaded && speed < STAND_SPEED;
                let stood = if standing { stood + 1 } else { 0 };
                self.getting_up = (stood < STAND_HOLD).then_some(stood);
            }
        }
    }

    /// The policy's action for the control step starting now.
    fn decide(&mut self) {
        let asked = self.asked;
        let mut obs = vec![0.0f32; self.setup.obs_len()];
        observe(
            &self.setup,
            &mut self.cat,
            self.phase,
            &self.last,
            self.speed,
            |_| asked,
            &mut obs,
        );
        let policy = match (&self.getup, self.getting_up) {
            (Some(getup), Some(_)) => getup,
            _ => &self.policy,
        };
        self.action = policy
            .act(&obs)
            .iter()
            .map(|a| f64::from(*a).clamp(-1.0, 1.0))
            .collect();
    }
}

impl Plant for LearnedCat {
    fn states(&mut self) -> Vec<SegmentState> {
        use crate::physcat::body::{FRONT, REAR};
        let st = self.cat.aba.states();
        self.body_to_link
            .iter()
            .enumerate()
            .map(|(seg, &link)| {
                let (p, r, v, w) = st[link];
                let pos = match seg {
                    REAR => p + r * self.rear_offset,
                    FRONT => p + r * self.front_offset,
                    _ => p,
                };
                SegmentState {
                    pos: pos.as_vec3(),
                    rot: r.as_quat(),
                    vel: v.as_vec3(),
                    ang: w.as_vec3(),
                }
            })
            .collect()
    }

    fn drive(&mut self, _commands: &[Option<Command>]) {}

    fn set_intent(&mut self, speed: f32, heading: f32) {
        // No input: stand (speed 0, the policy's stand). Input: its speed, held in the trained walking range.
        self.speed = if speed > 0.0 {
            f64::from(speed).clamp(WALK_SPEEDS.0, WALK_SPEEDS.1)
        } else {
            0.0
        };
        let h = f64::from(heading);
        self.asked = DVec2::new(-h.sin(), -h.cos());
    }

    fn push(&mut self, _bodies: &[usize], dv: Vec3) {
        let links: Vec<usize> = (0..self.cat.aba.n()).collect();
        self.cat.aba.push(&links, dv.as_dvec3());
    }

    fn set_force(&mut self, _body: usize, _force: Vec3) {}

    fn bones(&mut self) -> Option<crate::telemetry::record::Bones> {
        Some(tree_bones(&mut self.cat.aba).0)
    }

    fn set_platform_velocity(&mut self, _v: Vec3) {}

    fn step(&mut self) {
        if let Some(obstacles) = self.next.take() {
            self.cat.aba.obstacles = obstacles;
        }
        if self.tick == 0 {
            self.switch();
            self.decide();
        }
        for _ in 0..self.setup.substeps {
            activate(&self.setup, &mut self.cat, &mut self.active, &self.action);
            self.cat.aba.step(self.setup.h);
        }
        self.tick += 1;
        if self.tick == DECIMATION {
            self.tick = 0;
            self.last = self.action.clone();
            let (freq, ..) = gait(self.speed);
            self.phase = (self.phase + freq * DECIMATION as f64 / PHYSICS_HZ).fract();
        }
    }

    fn paws(&self) -> ([f32; 4], [Vec3; 4]) {
        let f = self.cat.aba.paw_forces;
        (
            std::array::from_fn(|leg| (f[leg].y.max(0.0) / self.weight) as f32),
            f.map(|f| f.as_vec3()),
        )
    }

    fn ground(&mut self, f: &mut dyn FnMut(&dyn GroundProbe)) {
        f(&BoxGround(&self.cat.aba.obstacles));
    }

    fn max_penetration(&self) -> Option<f32> {
        Some(self.cat.aba.max_penetration as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The trunk-height input is over the ground under the trunk: a cat standing on a floor raised 0.1 m
    /// reads the same height as one on the training floor.
    #[test]
    fn height_input_is_over_the_ground() {
        let setup = Setup::new(true);
        let input = |raise: f64| {
            let mut cat = setup.proto.clone();
            cat.aba.obstacles = vec![Obstacle::cuboid(
                DVec3::new(0.0, raise - 0.5, 0.0),
                DVec3::new(FLOOR_M, 1.0, FLOOR_M),
                DQuat::IDENTITY,
            )];
            cat.aba.root_at.y += raise;
            let mut o = vec![0.0f32; setup.obs_len()];
            let last = vec![0.0; setup.act_len()];
            observe(&setup, &mut cat, 0.0, &last, 0.3, |_| DVec2::NEG_Y, &mut o);
            o[9]
        };
        let (flat, raised) = (input(0.0), input(0.1));
        assert!(
            (flat - raised).abs() < 1e-4,
            "{flat} on the floor, {raised} raised"
        );
    }

    /// The shipped policy, on the game's plant over the training floor, walks the asked 0.4 m/s the length of
    /// a 60 s run without falling.
    #[test]
    fn shipped_policy_walks_on_the_game_plant() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/walk/policy.bin");
        let policy = Policy::load(&path).expect("the shipped policy");
        let floor = Setup::at_stance(true, policy.stance)
            .proto
            .aba
            .obstacles
            .clone();
        let mut cat = LearnedCat::new(policy, 0.0, floor, NextLevel::default()).expect("a cat");
        let rear = |cat: &mut LearnedCat| cat.states()[crate::physcat::body::REAR].pos;
        let start = rear(&mut cat);
        cat.set_intent(0.4, 0.0);
        let seconds = std::env::var("WALK_TEST_S")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(60.0);
        let mut fell_at = None;
        for step in 0..(seconds * PHYSICS_HZ) as usize {
            cat.step();
            if step % 4 == 0 {
                let (at, rot) = cat.setup.trunk(&mut cat.cat);
                if (at.y < 0.6 * cat.setup.stand_height || (rot * DVec3::Y).y < 0.6)
                    && fell_at.is_none()
                {
                    fell_at = Some(step as f64 / PHYSICS_HZ);
                }
            }
        }
        let end = rear(&mut cat);
        let along = f64::from(start.z - end.z);
        eprintln!(
            "walked {along:.2} m in {seconds} s, fell at {fell_at:?}, sideways {:.2}",
            end.x - start.x
        );
        assert!(fell_at.is_none(), "fell at {fell_at:?} s");
        assert!(along > 0.25 * seconds, "walked {along} m");
    }

    /// The shipped policy on the game's plant stands still when no speed is asked and starts and stops on
    /// cue: it stands 5 s from the spawn, then ten times walks 4 s at 0.3 m/s and stops for 5 s. Its trunk
    /// moves under 5 cm over the first stand and over each stop once 1 s has passed (the halt), and it never
    /// falls. Run it with `--ignored`; it prints each stop's halt and drift.
    #[test]
    #[ignore = "slow: 95 s of walking and standing"]
    fn shipped_policy_starts_and_stops() {
        let path = std::env::var("WALK_POLICY").map_or_else(
            |_| Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/walk/policy.bin"),
            Into::into,
        );
        let policy = Policy::load(&path).expect("the shipped policy");
        let floor = Setup::at_stance(true, policy.stance)
            .proto
            .aba
            .obstacles
            .clone();
        let mut cat = LearnedCat::new(policy, 0.0, floor, NextLevel::default()).expect("a cat");
        let mut fell_at = None;
        let mut t = 0usize;
        // Runs `seconds` at `speed`; the trunk's floor point at each control step.
        let mut run = |cat: &mut LearnedCat, seconds: f64, speed: f32| -> Vec<DVec2> {
            cat.set_intent(speed, 0.0);
            let mut xs = Vec::new();
            for _ in 0..(seconds * PHYSICS_HZ) as usize {
                cat.step();
                t += 1;
                if t.is_multiple_of(DECIMATION) {
                    let (p, rot) = cat.setup.trunk(&mut cat.cat);
                    if (p.y < 0.6 * cat.setup.stand_height || (rot * DVec3::Y).y < 0.6)
                        && fell_at.is_none()
                    {
                        fell_at = Some(t as f64 / PHYSICS_HZ);
                    }
                    xs.push(DVec2::new(p.x, p.z));
                }
            }
            xs
        };
        // The worst excursion from the first point.
        let drift = |xs: &[DVec2]| xs.iter().map(|x| x.distance(xs[0])).fold(0.0, f64::max);
        let settle = (PHYSICS_HZ / DECIMATION as f64) as usize;
        let stand = drift(&run(&mut cat, 5.0, 0.0));
        eprintln!("stand: drift {:.1} cm", stand * 100.0);
        let mut worst: f64 = stand;
        for cycle in 0..10 {
            let walk = run(&mut cat, 4.0, 0.3);
            let stop = run(&mut cat, 5.0, 0.0);
            let d = drift(&stop[settle..]);
            eprintln!(
                "stop {cycle}: walked {:.2} m, halt {:.1} cm, drift {:.1} cm",
                walk[walk.len() - 1].distance(walk[0]),
                stop[stop.len() - 1].distance(walk[walk.len() - 1]) * 100.0,
                d * 100.0
            );
            worst = worst.max(d);
        }
        assert!(fell_at.is_none(), "fell at {fell_at:?} s");
        assert!(worst < 0.05, "drifted {:.1} cm standing", worst * 100.0);
    }

    /// Twenty courses of 4–6 goals, each 0.5–5 m from the last in any direction, asked at 0.2–0.4 m/s as a
    /// player steering to each goal would (the asked heading is the way to it; a goal counts within 0.15 m
    /// of the trunk; 90 s a course). Slow, so run it with `--ignored`; it prints each course's goals and
    /// falls. It asserts what the shipped policy meets: at most one fall and 95 of the 99 goals (course 6's
    /// first goal is behind the start, a known gap).
    #[test]
    #[ignore = "slow: twenty courses of up to 90 s"]
    fn shipped_policy_finishes_twenty_courses() {
        let path = std::env::var("WALK_POLICY").map_or_else(
            |_| Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/walk/policy.bin"),
            Into::into,
        );
        let mut seed = 202_u64;
        let mut rand = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1_u64 << 53) as f64
        };
        let (mut reached, mut total, mut falls) = (0, 0, 0);
        for course in 0..20 {
            let policy = Policy::load(&path).expect("the shipped policy");
            let floor = Setup::at_stance(true, policy.stance)
                .proto
                .aba
                .obstacles
                .clone();
            let mut cat = LearnedCat::new(policy, 0.0, floor, NextLevel::default()).expect("a cat");
            let speed = 0.2 + 0.1 * (course % 3) as f32;
            let mut at = DVec2::ZERO;
            let goals: Vec<DVec2> = (0..4 + course % 3)
                .map(|_| {
                    let (r, a) = (0.5 + 4.5 * rand(), std::f64::consts::TAU * rand());
                    at += DVec2::new(a.cos(), a.sin()) * r;
                    at
                })
                .collect();
            let (mut next, mut fell_at, mut done_at) = (0, None, None);
            for step in 0..(90.0 * PHYSICS_HZ) as usize {
                if step % 4 == 0 {
                    let (p, rot) = cat.setup.trunk(&mut cat.cat);
                    let here = DVec2::new(p.x, p.z);
                    if (p.y < 0.6 * cat.setup.stand_height || (rot * DVec3::Y).y < 0.6)
                        && fell_at.is_none()
                    {
                        fell_at = Some(step as f64 / PHYSICS_HZ);
                    }
                    while next < goals.len() && here.distance(goals[next]) < 0.15 {
                        next += 1;
                    }
                    if next == goals.len() {
                        done_at = Some(step as f64 / PHYSICS_HZ);
                        break;
                    }
                    let d = goals[next] - here;
                    // Yaw 0 faces -Z; the heading is the turn from it, as the game's stick gives it.
                    cat.set_intent(speed, (-d.x).atan2(-d.y) as f32);
                }
                cat.step();
            }
            if fell_at.is_some() {
                let d = goals[0];
                eprintln!(
                    "  first goal at ({:.2}, {:.2}) m from the start, facing -Z",
                    d.x, d.y
                );
            }
            eprintln!(
                "course {course}: {speed:.1} m/s, {next}/{} goals, done {done_at:?}, fell {fell_at:?}",
                goals.len()
            );
            reached += next;
            total += goals.len();
            falls += usize::from(fell_at.is_some());
        }
        eprintln!("courses: {reached}/{total} goals, {falls} falls");
        assert!(
            reached >= 95 && falls <= 1,
            "{reached}/{total}, {falls} falls"
        );
    }
}
