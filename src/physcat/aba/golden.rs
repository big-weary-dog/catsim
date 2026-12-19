//! Golden trajectories: a trained policy depends on the engine's output to the bit, so the same seeds must
//! give byte-identical trajectories whatever is done to the solver for speed. Each scene steps a cat under
//! seeded random drive targets, as the learned-walk env drives it (a PD law per hinge, its equilibrium the
//! standing angle ± 0.8 rad and its stiffness 0.25–1.75 of the hold's, new targets every 60 Hz control
//! step, capped by the Hill caps), and hashes its whole state after every substep.
//!
//! `bench` (ignored) times the same scenes: single-thread ns per 240 Hz step and the 16-thread aggregate
//! (`cargo test --release aba::golden::bench -- --ignored --nocapture`).

use bevy::math::{DQuat, DVec3, Vec3};

use super::caps::{Caps, link_cap};
use super::harness::{AbaCat, HOLD_DAMPING_S, HOLD_STIFFNESS, stance};
use super::model::Tree;
use super::solver::{Aba, Drive, Settings};
use crate::physcat::PHYSICS_HZ;
use crate::physcat::body::{BODY, REAR};
use crate::physcat::muscle::{Command, strength};
use crate::physcat::plant::{Plant, ground};

/// Substeps per control step: the env's 4 physics steps of 2 substeps.
const PER_ACTION: usize = 8;
/// How far an action moves a hinge's equilibrium from its standing angle, rad (the env's `RANGE_RAD`).
const RANGE_RAD: f64 = 0.8;

/// The env's xorshift.
#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// FNV-1a over the bytes of a state, every substep.
struct Fnv(u64);
impl Fnv {
    fn bytes(&mut self, b: &[u8]) {
        for x in b {
            self.0 = (self.0 ^ u64::from(*x)).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn f(&mut self, x: f64) {
        self.bytes(&x.to_bits().to_le_bytes());
    }
    fn v(&mut self, v: DVec3) {
        for x in [v.x, v.y, v.z] {
            self.f(x);
        }
    }
}

/// Everything a substep leaves that a caller reads.
fn hash_state(aba: &Aba, h: &mut Fnv) {
    h.v(aba.root_at);
    let r = aba.root_rot;
    for x in [r.x, r.y, r.z, r.w] {
        h.f(x);
    }
    h.v(aba.root_vel.w);
    h.v(aba.root_vel.v);
    aba.q
        .iter()
        .chain(&aba.qd)
        .chain(&aba.drive_torque)
        .chain(&aba.spring_tension)
        .for_each(|x| h.f(*x));
    aba.capped.iter().for_each(|c| h.bytes(&[u8::from(*c)]));
    aba.paw_forces.iter().for_each(|f| h.v(*f));
    for x in [aba.max_penetration, aba.max_pad, aba.residual] {
        h.f(x);
    }
    for x in [aba.rows, aba.sweeps, aba.solves, aba.relinearised] {
        h.bytes(&x.to_le_bytes());
    }
}

/// A scene: a cat and how its drives are set each control step.
#[derive(Clone)]
pub(super) struct Scene {
    cat: AbaCat,
    rng: Rng,
    /// The env's per-hinge stand angle, limits and hold stiffness (by link; hinges only).
    hinges: Vec<(usize, f64, f64, f64, f64)>,
    /// Whether the targets move (a walk or a kicking fall) or stay at the stand (standing).
    act: bool,
    h: f64,
    substep: usize,
}

impl Scene {
    /// The 18-body cat as the env builds it: dropped standing onto the 500 m floor turned to run along −z,
    /// stepped one substep at a time. `caps` picks the Hill caps or the muscled ankles; `turn` rolls it
    /// onto its side (a fall).
    fn cat18(seed: u64, caps: Caps, turn_deg: f64, act: bool) -> Self {
        let standing = crate::physcat::standing(0.0, crate::physcat::DROP_M, 0.0, Vec3::ZERO);
        let angles = BODY.standing_angles();
        let settings = Settings {
            caps,
            ..Settings::default()
        };
        let mut floor = ground();
        let half = floor.at.x;
        floor.rot = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
        floor.at = DVec3::new(0.0, floor.at.y, -half);
        let groups = BODY
            .segments
            .iter()
            .map(|s| s.hinge.map(|h| h.group))
            .collect();
        let mut cat = AbaCat::new(
            Tree::cat(),
            settings,
            standing.pose[REAR],
            &angles,
            groups,
            vec![floor],
        );
        let substeps = cat.aba.settings.substeps;
        cat.aba.settings.substeps = 1;
        if turn_deg != 0.0 {
            let q = DQuat::from_rotation_z(turn_deg.to_radians());
            cat.aba.root_rot = (q * cat.aba.root_rot).normalize();
            cat.aba.root_at.y = 0.12;
        }
        let hinges = (0..BODY.segments.len())
            .filter_map(|i| {
                let h = BODY.segments[i].hinge?;
                let s = strength(h.group);
                let k = HOLD_STIFFNESS * 0.5 * f64::from(s.plus.tau_max + s.minus.tau_max);
                Some((i, f64::from(angles[i]), f64::from(h.lo), f64::from(h.hi), k))
            })
            .collect();
        Self {
            cat,
            rng: Rng(0x9E37_79B9_7F4A_7C15 ^ (seed * 1_000_003 + 1)),
            hinges,
            act,
            h: 1.0 / PHYSICS_HZ / f64::from(substeps),
            substep: 0,
        }
    }

    /// The tissue 31-body cat (`Tree::anatomy31_tissue`, `harness::stance`) rolled onto its side, its limb
    /// hinges capped by their groups, kicking under seeded targets.
    fn fall31(seed: u64) -> Self {
        let mut aba = stance(
            Tree::anatomy31_tissue(),
            Settings::default(),
            vec![ground()],
            Vec3::ZERO,
        );
        let mut hinges = Vec::new();
        for i in 1..aba.n() {
            let seg = BODY
                .segments
                .iter()
                .find(|s| s.name == aba.tree.links[i].name);
            if let (Some(hg), Drive::Law { k, theta_eq, .. }) =
                (seg.and_then(|s| s.hinge), aba.drives[i])
            {
                hinges.push((i, theta_eq, f64::from(hg.lo), f64::from(hg.hi), k));
                aba.drives[i] = Drive::Law {
                    k,
                    c: k * HOLD_DAMPING_S,
                    theta_eq,
                    group: Some(hg.group),
                };
            }
        }
        let substeps = aba.settings.substeps;
        aba.settings.substeps = 1;
        let q = DQuat::from_rotation_z(90f64.to_radians());
        aba.root_rot = (q * aba.root_rot).normalize();
        aba.root_at.y = 0.12;
        let groups = vec![None; aba.n()];
        let mut cat = AbaCat::new(
            Tree::cat(),
            Settings::default(),
            (Vec3::ZERO, bevy::math::Quat::IDENTITY),
            &vec![0.0; BODY.segments.len()],
            groups,
            Vec::new(),
        );
        cat.aba = aba;
        Self {
            cat,
            rng: Rng(0x9E37_79B9_7F4A_7C15 ^ (seed * 1_000_003 + 1)),
            hinges,
            act: true,
            h: 1.0 / PHYSICS_HZ / f64::from(substeps),
            substep: 0,
        }
    }

    /// The tissue 31-body cat (`Tree::anatomy31_tissue`) standing (`harness::stance`) on the floor, every
    /// hinge, the spine's, neck's, head's and tail's with the limbs', capped by its muscle group
    /// (`Tree::muscle_group`), under seeded targets about its stance angle, as the learned env drives it: its
    /// hold's stiffness by the hinge's own caps (`caps::link_cap`).
    fn walk31(seed: u64, act: bool) -> Self {
        let mut aba = stance(
            Tree::anatomy31_tissue(),
            Settings {
                pad: Some(super::solver::Pad::cat()),
                ..Settings::default()
            },
            vec![ground()],
            Vec3::ZERO,
        );
        let mut hinges = Vec::new();
        for i in 1..aba.n() {
            let (Some(g), Drive::Law { theta_eq, .. }) = (aba.tree.muscle_group(i), aba.drives[i])
            else {
                continue;
            };
            let [down, up] = link_cap(&aba.tree, i).expect("a hinge with a group has caps");
            let k = HOLD_STIFFNESS * 0.5 * (down + up);
            let l = &aba.tree.links[i];
            hinges.push((i, theta_eq, l.lo, l.hi, k));
            aba.drives[i] = Drive::Law {
                k,
                c: k * HOLD_DAMPING_S,
                theta_eq,
                group: Some(g),
            };
        }
        let substeps = aba.settings.substeps;
        aba.settings.substeps = 1;
        let groups = vec![None; aba.n()];
        let mut cat = AbaCat::new(
            Tree::cat(),
            Settings::default(),
            (Vec3::ZERO, bevy::math::Quat::IDENTITY),
            &vec![0.0; BODY.segments.len()],
            groups,
            Vec::new(),
        );
        cat.aba = aba;
        Self {
            cat,
            rng: Rng(0x9E37_79B9_7F4A_7C15 ^ (seed * 1_000_003 + 1)),
            hinges,
            act,
            h: 1.0 / PHYSICS_HZ / f64::from(substeps),
            substep: 0,
        }
    }

    /// New drive targets, as the env's `activate` sets them from an action in [−1, 1]².
    fn act(&mut self) {
        let n = self.cat.aba.n();
        let is18 = self.cat.groups.iter().any(Option::is_some);
        let mut cmds: Vec<Option<Command>> = vec![None; n];
        let mut drives = Vec::new();
        for &(i, stand, lo, hi, k0) in &self.hinges {
            let (a, b) = if self.act {
                (self.rng.next(), self.rng.next())
            } else {
                (0.0, 0.0)
            };
            let eq = (stand + RANGE_RAD * a).clamp(lo, hi);
            let k = k0 * (1.0 + 0.75 * b);
            cmds[i] = Some(Command {
                k: k as f32,
                c: (k * HOLD_DAMPING_S) as f32,
                theta_eq: eq as f32,
                theta_dot_ref: 0.0,
            });
            drives.push((i, k, eq));
        }
        if is18 {
            self.cat.drive(&cmds);
        } else {
            for (i, k, eq) in drives {
                if let Drive::Law { group, .. } = self.cat.aba.drives[i] {
                    self.cat.aba.drives[i] = Drive::Law {
                        k,
                        c: k * HOLD_DAMPING_S,
                        theta_eq: eq,
                        group,
                    };
                }
            }
        }
    }

    /// One substep (new targets at each control step's first).
    fn substep(&mut self) {
        if self.substep.is_multiple_of(PER_ACTION) {
            self.act();
        }
        self.cat.aba.step(self.h);
        self.substep += 1;
    }
}

/// The golden scenes, by name, and their substeps.
pub(super) fn scenes() -> Vec<(&'static str, Scene, usize)> {
    vec![
        ("stand18", Scene::cat18(1, Caps::Hill, 0.0, false), 960),
        ("walk18", Scene::cat18(2, Caps::Hill, 0.0, true), 2400),
        ("walk18b", Scene::cat18(7, Caps::Hill, 0.0, true), 2400),
        ("fall18", Scene::cat18(3, Caps::Hill, 90.0, true), 1440),
        ("back18", Scene::cat18(4, Caps::Hill, 175.0, true), 960),
        ("ankles18", Scene::cat18(5, Caps::Ankles, 0.0, true), 960),
        ("fall31", Scene::fall31(6), 480),
    ]
}

/// A scene's hash after every `EVERY` substeps, and at its end.
const EVERY: usize = 240;

fn run(mut scene: Scene, substeps: usize) -> Vec<u64> {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    let mut marks = Vec::new();
    for k in 1..=substeps {
        scene.substep();
        hash_state(&scene.cat.aba, &mut h);
        if k % EVERY == 0 || k == substeps {
            marks.push(h.0);
        }
    }
    marks
}

/// The hashes by scene: the engine's before its speed work (main at c170a17), re-recorded when the capped
/// motors' boxing became repeated until none is left over its cap (the 18-body cat's trajectories moved
/// wherever one had been); `fall31`'s again when it moved to the tissue tree (`Tree::anatomy31_tissue`).
const GOLDEN: &[(&str, &[u64])] = &[
    (
        "stand18",
        &[
            0x34b58f3995e7ef53,
            0x4fc7c91247561a,
            0xb0315c0f0cffbc59,
            0x88a0e572184c5c28,
        ],
    ),
    (
        "walk18",
        &[
            0xb85d44dadbd79f41,
            0x79fda927cec7d43c,
            0x55a70c0e3675ae03,
            0x58052264734758ee,
            0x46ab388f972471c3,
            0x420db69a1510613c,
            0x9ed9e36424ae2b81,
            0x28ec11c787f3c3c3,
            0xf51aa481d360a1d8,
            0x2dfe7b43830fc2a4,
        ],
    ),
    (
        "walk18b",
        &[
            0x3bcf9fc00c468269,
            0x101507e7cb11fa99,
            0x62e12b09f10493c2,
            0xa62d914ce71b4abf,
            0x97d6690286a6a343,
            0xbd11d12740e49014,
            0x7c6d22e2148f8921,
            0x77683e21dda3916b,
            0x4547539eb2ecb22b,
            0xe9288cb5def96b6,
        ],
    ),
    (
        "fall18",
        &[
            0x5adb4f81f36dec80,
            0xa09de718d10e0c5d,
            0xbdc254bcc6c8ddb4,
            0xff837218ce93b30f,
            0x84eccd8e3ade049f,
            0xfd3a295590ebf6e3,
        ],
    ),
    (
        "back18",
        &[
            0x8b162c3f4dcbeada,
            0xa2538f985e307054,
            0x22ef2b294cda2be8,
            0x8238294a5f40b584,
        ],
    ),
    (
        "ankles18",
        &[
            0x1eadc6e7c036dfad,
            0xda9a74d54a52254e,
            0x1a30583efc06ebef,
            0x5d29bed51c96e32d,
        ],
    ),
    ("fall31", &[0x78c8a2174e06b85d, 0x79ab06677e7a52d0]),
];

/// Every golden scene's trajectory is the recorded one to the bit. With `PHYSCAT_GOLDEN_PRINT` set it
/// prints the hashes instead, to record them.
#[test]
fn trajectories_are_golden() {
    super::caps::fill_now();
    let print = std::env::var_os("PHYSCAT_GOLDEN_PRINT").is_some();
    let mut bad = Vec::new();
    for (name, scene, substeps) in scenes() {
        let got = run(scene, substeps);
        if print {
            println!("    (\"{name}\", &{got:#x?}),");
            continue;
        }
        let want = GOLDEN.iter().find(|(n, _)| *n == name).map(|(_, w)| *w);
        match want {
            Some(w) if w == got.as_slice() => {}
            Some(w) => {
                let at = w.iter().zip(&got).position(|(a, b)| a != b).unwrap_or(0);
                bad.push(format!(
                    "{name}: first differs by substep {}",
                    (at + 1) * EVERY
                ));
            }
            None => bad.push(format!("{name}: no golden hashes")),
        }
    }
    assert!(bad.is_empty(), "trajectories moved: {bad:?}");
}

/// Single-thread ns per 240 Hz step and the 16-thread aggregate steps/s, standing and walking.
#[test]
#[ignore]
fn bench() {
    super::caps::fill_now();
    let reps: usize = std::env::var("PHYSCAT_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let cases = [
        ("stand18", Scene::cat18(1, Caps::Hill, 0.0, false)),
        ("walk18", Scene::cat18(2, Caps::Hill, 0.0, true)),
        ("fall18", Scene::cat18(3, Caps::Hill, 90.0, true)),
    ];
    let substeps = 1920;
    for (name, scene) in cases {
        // Single thread: the best of `reps` runs.
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let mut s = scene.clone();
            let t0 = std::time::Instant::now();
            for _ in 0..substeps {
                s.substep();
            }
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let ns_step = best / (substeps / 2) as f64 * 1e9;
        // 16 threads, each its own cat.
        let threads = 16;
        let mut best16 = f64::INFINITY;
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            std::thread::scope(|sc| {
                for t in 0..threads {
                    let mut s = scene.clone();
                    s.rng = Rng(s.rng.0 ^ (t as u64 + 1));
                    sc.spawn(move || {
                        for _ in 0..substeps {
                            s.substep();
                        }
                    });
                }
            });
            best16 = best16.min(t0.elapsed().as_secs_f64());
        }
        let agg = (threads * substeps / 2) as f64 / best16;
        println!("bench {name}: 1 thread {ns_step:.0} ns/step; 16 threads {agg:.0} steps/s");
    }
}

/// Every capped hinge's applied torque within its muscles' cap that way (to 1%), at the substep's starting
/// angle and the rate it ends the substep with, on the tissue 31-body cat with its axial hinges driven
/// (`Scene::walk31`): the learned env found tail and spine hinges boxed at the cap delivering more than the
/// cap at their end rate. `PROBE_SEEDS` and `PROBE_STEPS` lengthen it; it prints the cost a substep.
#[test]
fn walk31_stays_within_its_caps() {
    super::caps::fill_now();
    let mut over = Vec::new();
    let mut capped = 0;
    let seeds: u64 = std::env::var("PROBE_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let steps: usize = std::env::var("PROBE_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1440);
    let mut fastest = 0.0f64;
    let mut worst = 0.0f64;
    let (mut limit, mut resid, mut subs) = (0usize, 0.0f64, 0usize);
    let t0 = std::time::Instant::now();
    for seed in 8..8 + seeds {
        let mut scene = Scene::walk31(seed, true);
        for step in 0..steps {
            let q = scene.cat.aba.q.clone();
            scene.substep();
            let aba = &scene.cat.aba;
            subs += 1;
            limit += usize::from(aba.sweeps >= aba.settings.iterations);
            resid = resid.max(aba.residual);
            assert!(aba.qd.iter().all(|w| w.is_finite()), "NaN at {seed}/{step}");
            for &(i, ..) in &scene.hinges {
                let Drive::Law { group: Some(g), .. } = aba.drives[i] else {
                    continue;
                };
                let tau = aba.drive_torque[i];
                let [down, up] = aba
                    .caps
                    .caps_moving(i, g, q[i], aba.qd[i], 1.0, aba.cap_rates());
                let cap = if tau >= 0.0 { up } else { down };
                capped += usize::from(aba.capped[i]);
                fastest = fastest.max(aba.qd[i].abs());
                if tau.abs() > 1e-6 {
                    worst = worst.max(tau.abs() / cap.max(1e-9));
                }
                if tau.abs() > cap * 1.01 + 1e-6 {
                    over.push(format!(
                        "{seed}/{step} {}: {tau:.4} on {cap:.4} at {:.2} rad/s",
                        aba.tree.links[i].name, aba.qd[i]
                    ));
                }
            }
        }
    }
    eprintln!(
        "probe: capped {capped} fastest {fastest:.1} worst {worst:.3} over {} sweep-limit {:.3} resid {resid:.2e} us/substep {:.1}",
        over.len(),
        limit as f64 / subs as f64,
        t0.elapsed().as_secs_f64() / subs as f64 * 1e6
    );
    assert!(capped > 0, "no hinge reached its cap");
    assert!(
        over.is_empty(),
        "{} over the cap: {:?}",
        over.len(),
        &over[..over.len().min(12)]
    );
}
