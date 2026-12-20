//! The capability battery: scores an exported walk policy (`CATWALK1` file) on the game's plant (`LearnedCat`,
//! the 31-body cat driven at 60 Hz) over a fixed list of tests, and prints one table: a pass rate over seeds and
//! one key number per row. See `docs/battery.md` for what each row asks and passes.
//!
//!     cargo run --release --bin battery -- assets/walk/policy.bin [more.bin ...] [--stand stand.bin] [--seeds 10] [--jobs 6]
//!                                          [--only <row-name substring>]
//!
//! Headless and CPU only. Seeds vary the start (a random warm-up walk of 0.3-1.2 s, so the gait clock and the
//! cat's pose differ at the test's start), the push direction and the terrain's roughness; the plant itself is
//! deterministic.

use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use avian3d::prelude::{CoefficientCombine, Collider, Friction};
use bevy::math::{DQuat, DVec2, DVec3, Vec3};
use catsim::bench::walk::{LearnedCat, Policy, Setup};
use catsim::bench::{NextLevel, Obstacle, PHYSICS_HZ, Plant};

/// Physics steps per control step (the policy acts at 60 Hz).
const STEPS: usize = 4;
const REAR: usize = 0;
const FRONT: usize = 1;
/// The plant clamps the asked speed to this (`WALK_SPEEDS`), m/s.
const MAX_ASKED: f32 = 0.4;
/// Walking speed for the tests that don't vary it, m/s.
const CRUISE: f32 = 0.3;

#[derive(Clone, Copy)]
struct Outcome {
    pass: bool,
    fell: bool,
    val: f64,
    aux: f64,
}

#[derive(Clone, Copy)]
enum Terrain {
    Flat,
    /// Floor friction coefficient.
    Friction(f32),
    /// Grade (rise over run) and direction.
    Slope(f64, bool),
    /// Height, m, and direction.
    Step(f64, bool),
    /// Random tile heights up to this, m.
    Rough(f64),
}

#[derive(Clone, Copy)]
enum Kind {
    Stand,
    StartStop,
    Walk(f32),
    Top,
    Turn(f64),
    Courses,
    Push { lateral: bool, v: f64 },
    Ground(Terrain),
    GetUp,
}

struct Row {
    name: String,
    kind: Kind,
    /// What the key number is.
    key: &'static str,
}

fn rows() -> Vec<Row> {
    let mut r = Vec::new();
    let mut add = |name: String, kind, key| r.push(Row { name, kind, key });
    add("stand still (speed 0)".into(), Kind::Stand, "speed m/s");
    add("start/stop x10".into(), Kind::StartStop, "cycles ok");
    for v in [0.2, 0.3, 0.4] {
        add(format!("walk {v:.1} m/s"), Kind::Walk(v), "speed m/s");
    }
    add("top speed (asked 1.0)".into(), Kind::Top, "speed m/s");
    for d in [90.0, 180.0] {
        add(format!("turn in place {d:.0} deg"), Kind::Turn(d), "turn s");
    }
    add("20-course run".into(), Kind::Courses, "goals");
    for (axis, lateral) in [("lateral", true), ("fore-aft", false)] {
        for v in [0.3, 0.5, 1.0] {
            add(
                format!("push {axis} {v:.1} m/s"),
                Kind::Push { lateral, v },
                "min height",
            );
        }
    }
    for mu in [0.3, 1.2] {
        add(
            format!("friction {mu:.1}"),
            Kind::Ground(Terrain::Friction(mu)),
            "speed m/s",
        );
    }
    for (pct, g) in [(5, 0.05), (10, 0.10)] {
        for (dir, up) in [("up", true), ("down", false)] {
            add(
                format!("slope {pct}% {dir}"),
                Kind::Ground(Terrain::Slope(g, up)),
                "speed m/s",
            );
        }
    }
    for cm in [3, 6] {
        for (dir, up) in [("up", true), ("down", false)] {
            add(
                format!("step {cm} cm {dir}"),
                Kind::Ground(Terrain::Step(cm as f64 / 100.0, up)),
                "speed m/s",
            );
        }
    }
    add(
        "rough ground 2 cm".into(),
        Kind::Ground(Terrain::Rough(0.02)),
        "speed m/s",
    );
    add("get up after a fall".into(), Kind::GetUp, "-");
    r
}

/// Small deterministic generator (the one the course test uses).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// What a policy's runs share.
struct Ctx {
    path: PathBuf,
    /// The stop-and-stand policy (`--stand`), if any.
    stand: Option<PathBuf>,
    /// The trunk's standing height above the ground while walking, m.
    base: f64,
}

/// One cat on one world, with a fall detector.
struct Run<'a> {
    cat: LearnedCat,
    ctx: &'a Ctx,
    t: f64,
    fell: Option<f64>,
    /// The lowest trunk height over its standing height since `reset_min`.
    min_ratio: f64,
    /// The world's far goal: the trunk's z to reach, for the terrain rows.
    goal_z: f64,
}

impl<'a> Run<'a> {
    fn new(ctx: &'a Ctx, terrain: Terrain, seed: u64) -> Self {
        let policy = Policy::load(&ctx.path).expect("policy loads");
        let stance = policy.stance;
        let tpl = Setup::at_stance(true, stance).proto.aba.obstacles[0].clone();
        let (start, obstacles, goal_z) = world(&tpl, terrain, seed);
        let mut cat = LearnedCat::new(policy, start, obstacles, NextLevel::default())
            .expect("cat fits the policy");
        if let Some(stand) = &ctx.stand {
            let stand = Policy::load(stand).expect("stand policy loads");
            cat = cat.with_stand(stand).expect("stand policy fits");
        }
        Self {
            cat,
            ctx,
            t: 0.0,
            fell: None,
            min_ratio: f64::INFINITY,
            goal_z,
        }
    }

    /// The trunk's centre (xz as a point, y as height), its up vector's y, and its height above the ground.
    fn trunk(&mut self) -> (Vec3, f64, f64) {
        let s = self.cat.states();
        let p = (s[REAR].pos + s[FRONT].pos) * 0.5;
        let up = f64::from((s[FRONT].rot * Vec3::Y).y);
        let mut h = f64::from(p.y);
        self.cat.ground(&mut |g| {
            if let Some(d) = g.height_above(p) {
                h = f64::from(d);
            }
        });
        (p, up, h)
    }

    /// Heading the cat faces, as `set_intent` takes it (0 faces -Z, positive turns towards -X).
    fn yaw(&mut self) -> f64 {
        let s = self.cat.states();
        let f = s[FRONT].pos - s[REAR].pos;
        f64::from(-f.x).atan2(f64::from(-f.z))
    }

    /// One control step with the given ask.
    fn tick(&mut self, speed: f32, heading: f64) {
        self.cat.set_intent(speed, heading as f32);
        for _ in 0..STEPS {
            self.cat.step();
        }
        self.t += STEPS as f64 / PHYSICS_HZ;
        let (_, up, h) = self.trunk();
        let ratio = h / self.ctx.base;
        self.min_ratio = self.min_ratio.min(ratio);
        if (ratio < 0.6 || up < 0.6) && self.fell.is_none() {
            self.fell = Some(self.t);
        }
    }

    /// Ask `speed` and `heading` for `secs`, stopping early on a fall.
    fn hold(&mut self, secs: f64, speed: f32, heading: f64) {
        let end = self.t + secs;
        while self.t < end && self.fell.is_none() {
            self.tick(speed, heading);
        }
    }

    fn xz(&mut self) -> DVec2 {
        let (p, ..) = self.trunk();
        DVec2::new(f64::from(p.x), f64::from(p.z))
    }

    /// A random-length walk from rest, so the test starts at a different gait phase and pose.
    fn warm(&mut self, rng: &mut Rng, speed: f32) {
        let secs = 0.3 + 0.9 * rng.next();
        let v = if speed == 0.0 {
            0.0
        } else {
            0.2 + 0.2 * rng.next() as f32
        };
        self.hold(secs, v, 0.0);
    }

    fn out(&self, pass: bool, val: f64, aux: f64) -> Outcome {
        Outcome {
            pass: pass && self.fell.is_none(),
            fell: self.fell.is_some(),
            val,
            aux,
        }
    }
}

/// The ground as obstacles cloned from `tpl` (the training floor: top at y = 0, 100 m square): the height the
/// cat starts at, the obstacles, and the z the terrain rows end at.
fn world(tpl: &Obstacle, terrain: Terrain, seed: u64) -> (f32, Vec<Obstacle>, f64) {
    let cuboid = |centre: DVec3, size: DVec3, rot: DQuat| {
        let mut o = tpl.clone();
        o.collider = Collider::cuboid(size.x as f32, size.y as f32, size.z as f32);
        o.at = centre;
        o.rot = rot;
        o
    };
    // A slab 1 m thick whose top runs over z in [z_far, z_near] at height `top`.
    let slab = |top: f64, z_near: f64, z_far: f64| {
        cuboid(
            DVec3::new(0.0, top - 0.5, (z_near + z_far) / 2.0),
            DVec3::new(20.0, 1.0, z_near - z_far),
            DQuat::IDENTITY,
        )
    };
    let mut floor = tpl.clone();
    let mut start = 0.0;
    let mut extra = Vec::new();
    let mut goal = f64::NEG_INFINITY;
    const Z0: f64 = -1.0;
    match terrain {
        Terrain::Flat => {}
        // The paws' friction is 1.0 and the default rule averages; multiplying makes the contact's exactly `mu`.
        Terrain::Friction(mu) => {
            floor.friction = Friction::new(mu).with_combine_rule(CoefficientCombine::Multiply);
        }
        Terrain::Slope(grade, up) => {
            // A ramp 5 m long in plan from z0, then level ground (the plateau when up, the floor when down).
            let run = 5.0;
            let (rise, theta) = (run * grade, grade.atan());
            let len = run / theta.cos();
            let sign = if up { 1.0 } else { -1.0 };
            let top = if up { 0.0 } else { rise };
            let along = DVec3::new(0.0, sign * theta.sin(), -theta.cos());
            let normal = DVec3::new(0.0, theta.cos(), sign * theta.sin());
            let at = DVec3::new(0.0, top, Z0) + along * len / 2.0 - normal * 0.5;
            extra.push(cuboid(
                at,
                DVec3::new(20.0, 1.0, len),
                DQuat::from_rotation_x(sign * theta),
            ));
            if up {
                extra.push(slab(rise, Z0 - run, -60.0));
            } else {
                extra.push(slab(rise, 50.0, Z0));
                start = rise;
            }
            goal = Z0 - run - 1.0;
        }
        Terrain::Step(h, up) => {
            if up {
                extra.push(slab(h, Z0, -60.0));
            } else {
                extra.push(slab(h, 50.0, Z0));
                start = h;
            }
            goal = Z0 - 2.0;
        }
        Terrain::Rough(max) => {
            let mut rng = Rng(seed.wrapping_mul(7919) + 11);
            for row in 0..40 {
                for col in 0..8 {
                    let h = 0.002 + (max - 0.002) * rng.next();
                    let (x, z) = (-1.75 + 0.5 * col as f64, Z0 - 0.1 - 0.2 * row as f64);
                    extra.push(cuboid(
                        DVec3::new(x, h / 2.0, z),
                        DVec3::new(0.5, h, 0.2),
                        DQuat::IDENTITY,
                    ));
                }
            }
            goal = Z0 - 8.5;
        }
    }
    let mut all = vec![floor];
    all.extend(extra);
    (start as f32, all, goal)
}

fn wrap(a: f64) -> f64 {
    (a + PI).rem_euclid(TAU) - PI
}

/// The goals of the 20 courses of #174's test: 4-6 each, 0.5-5 m from the last, one stream of draws.
fn courses() -> Vec<Vec<DVec2>> {
    let mut rng = Rng(202);
    (0..20)
        .map(|course| {
            let mut at = DVec2::ZERO;
            (0..4 + course % 3)
                .map(|_| {
                    let (r, a) = (0.5 + 4.5 * rng.next(), TAU * rng.next());
                    at += DVec2::new(a.cos(), a.sin()) * r;
                    at
                })
                .collect()
        })
        .collect()
}

fn run_job(ctx: &Ctx, kind: Kind, seed: u64) -> Outcome {
    let mut rng = Rng(seed.wrapping_mul(2654435761) + 1);
    match kind {
        Kind::GetUp => Outcome {
            pass: false,
            fell: false,
            val: f64::NAN,
            aux: 0.0,
        },
        Kind::Stand => {
            let mut r = Run::new(ctx, Terrain::Flat, seed);
            r.warm(&mut rng, 0.0);
            r.hold(5.0, 0.0, 0.0);
            let a = r.xz();
            r.hold(5.0, 0.0, 0.0);
            let speed = (r.xz() - a).length() / 5.0;
            r.out(speed < 0.05, speed, 0.0)
        }
        Kind::StartStop => {
            let mut r = Run::new(ctx, Terrain::Flat, seed);
            let mut ok = 0;
            for _ in 0..10 {
                r.hold(1.0, CRUISE, 0.0);
                let a = r.xz();
                r.hold(2.0, CRUISE, 0.0);
                let going = (r.xz() - a).length() / 2.0;
                r.hold(1.5, 0.0, 0.0);
                let a = r.xz();
                r.hold(1.5, 0.0, 0.0);
                let stopped = (r.xz() - a).length() / 1.5;
                if going > 0.15 && stopped < 0.05 {
                    ok += 1;
                }
                if r.fell.is_some() {
                    break;
                }
            }
            r.out(ok == 10, ok as f64, 0.0)
        }
        Kind::Walk(v) => walk_on(ctx, Terrain::Flat, seed, &mut rng, v, 0.7..=1.3),
        Kind::Top => {
            let mut r = Run::new(ctx, Terrain::Flat, seed);
            r.warm(&mut rng, 1.0);
            r.hold(5.0, 1.0, 0.0);
            let a = r.xz();
            r.hold(5.0, 1.0, 0.0);
            let speed = (r.xz() - a).length() / 5.0;
            r.out(speed >= 0.9 * f64::from(MAX_ASKED), speed, 0.0)
        }
        Kind::Turn(deg) => {
            let mut r = Run::new(ctx, Terrain::Flat, seed);
            r.warm(&mut rng, 1.0);
            let target = deg.to_radians() * if seed.is_multiple_of(2) { 1.0 } else { -1.0 };
            let (start, t0) = (r.xz(), r.t);
            let mut reached = None;
            while r.t < t0 + 15.0 && r.fell.is_none() && reached.is_none() {
                r.tick(0.2, target);
                if wrap(target - r.yaw()).abs() < 20f64.to_radians() {
                    reached = Some((r.t - t0, (r.xz() - start).length()));
                }
            }
            let (t, exc) = reached.unwrap_or((f64::NAN, f64::NAN));
            r.out(reached.is_some() && exc <= 0.75, t, exc)
        }
        Kind::Courses => unreachable!("courses run through `run_course`"),
        Kind::Push { lateral, v } => {
            let mut r = Run::new(ctx, Terrain::Flat, seed);
            r.hold(3.0 + 0.5 * rng.next(), CRUISE, 0.0);
            let sign = if seed.is_multiple_of(2) { 1.0 } else { -1.0 };
            let dv = if lateral {
                Vec3::new((sign * v) as f32, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 0.0, (-sign * v) as f32)
            };
            r.cat.push(&[], dv);
            r.min_ratio = f64::INFINITY;
            r.hold(5.0, CRUISE, 0.0);
            let a = r.xz();
            r.hold(3.0, CRUISE, 0.0);
            let speed = (r.xz() - a).length() / 3.0;
            let yaw = r.yaw().abs();
            let ratio = r.min_ratio;
            r.out(speed > 0.15 && yaw < 45f64.to_radians(), ratio, 0.0)
        }
        Kind::Ground(Terrain::Friction(mu)) => walk_on(
            ctx,
            Terrain::Friction(mu),
            seed,
            &mut rng,
            CRUISE,
            0.5..=1.5,
        ),
        Kind::Ground(t) => {
            let mut r = Run::new(ctx, t, seed);
            r.warm(&mut rng, 1.0);
            let (z0, t0) = (r.xz().y, r.t);
            while r.t < t0 + 60.0 && r.fell.is_none() && r.xz().y > r.goal_z {
                r.tick(CRUISE, 0.0);
            }
            let reached = r.xz().y <= r.goal_z;
            let speed = (z0 - r.xz().y) / (r.t - t0);
            r.out(reached, speed, 0.0)
        }
    }
}

/// Walk `v` m/s straight for 15 s on `terrain`; pass with the speed over the last 10 s inside `within` times
/// the asked, no fall, heading kept.
fn walk_on(
    ctx: &Ctx,
    terrain: Terrain,
    seed: u64,
    rng: &mut Rng,
    v: f32,
    within: std::ops::RangeInclusive<f64>,
) -> Outcome {
    let mut r = Run::new(ctx, terrain, seed);
    r.warm(rng, 1.0);
    r.hold(5.0, v, 0.0);
    let a = r.xz();
    r.hold(10.0, v, 0.0);
    let speed = (r.xz() - a).length() / 10.0;
    let yaw = r.yaw().abs();
    let want = f64::from(v);
    r.out(
        (within.start() * want..=within.end() * want).contains(&speed) && yaw < 30f64.to_radians(),
        speed,
        0.0,
    )
}

/// One of #174's courses: a player steering to each goal at 0.2-0.4 m/s; 90 s; pass with every goal and no fall.
fn run_course(ctx: &Ctx, course: usize, goals: &[DVec2]) -> Outcome {
    let mut r = Run::new(ctx, Terrain::Flat, course as u64);
    let speed = 0.2 + 0.1 * (course % 3) as f32;
    let mut next = 0;
    while r.t < 90.0 && r.fell.is_none() {
        let here = r.xz();
        while next < goals.len() && here.distance(goals[next]) < 0.15 {
            next += 1;
        }
        if next == goals.len() {
            break;
        }
        let d = goals[next] - here;
        r.tick(speed, (-d.x).atan2(-d.y));
    }
    r.out(next == goals.len(), next as f64, goals.len() as f64)
}

fn fmt_row(row: &Row, outs: &[Outcome]) -> [String; 4] {
    let n = outs.len();
    let passed = outs.iter().filter(|o| o.pass).count();
    let falls = outs.iter().filter(|o| o.fell).count();
    let finite: Vec<f64> = outs
        .iter()
        .map(|o| o.val)
        .filter(|v| v.is_finite())
        .collect();
    let mean = finite.iter().sum::<f64>() / finite.len().max(1) as f64;
    let key = match row.kind {
        Kind::GetUp => "no get-up skill".to_string(),
        _ if finite.is_empty() => "-".to_string(),
        Kind::Courses => format!(
            "{:.0}/{:.0} goals",
            outs.iter().map(|o| o.val).sum::<f64>(),
            outs.iter().map(|o| o.aux).sum::<f64>()
        ),
        Kind::StartStop => format!("{mean:.1} of 10 {}", row.key),
        Kind::Turn(_) => {
            let exc = outs.iter().map(|o| o.aux).filter(|v| v.is_finite());
            let exc = exc.sum::<f64>() / finite.len() as f64;
            format!("{mean:.1} s, drifts {exc:.2} m")
        }
        Kind::Push { .. } => format!(
            "{:.0}% of stand height (worst {:.0}%)",
            100.0 * mean,
            100.0 * finite.iter().cloned().fold(f64::INFINITY, f64::min)
        ),
        _ => format!("{mean:.2} m/s"),
    };
    [
        row.name.clone(),
        format!("{passed}/{n}"),
        format!("{falls}"),
        key,
    ]
}

fn main() {
    let mut paths = Vec::new();
    let (mut seeds, mut jobs, mut only) = (10usize, 6usize, String::new());
    let mut stand = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seeds" => seeds = args.next().and_then(|s| s.parse().ok()).expect("--seeds N"),
            "--jobs" => jobs = args.next().and_then(|s| s.parse().ok()).expect("--jobs N"),
            "--only" => only = args.next().expect("--only text"),
            "--stand" => stand = Some(PathBuf::from(args.next().expect("--stand file"))),
            p => paths.push(PathBuf::from(p)),
        }
    }
    assert!(
        !paths.is_empty(),
        "usage: battery <policy.bin>... [--stand stand.bin] [--seeds N] [--jobs N] [--only text]"
    );
    for path in paths {
        println!("\n### {}\n", path.display());
        score(&path, stand.as_deref(), seeds, jobs, &only);
    }
}

fn calibrate(path: &Path, stand: Option<&Path>) -> f64 {
    let ctx = Ctx {
        path: path.to_path_buf(),
        stand: stand.map(Path::to_path_buf),
        base: 1e-6,
    };
    let mut r = Run::new(&ctx, Terrain::Flat, 0);
    r.hold(2.0, CRUISE, 0.0);
    let mut sum = 0.0;
    for _ in 0..60 {
        r.tick(CRUISE, 0.0);
        sum += r.trunk().2;
    }
    sum / 60.0
}

fn score(path: &Path, stand: Option<&Path>, seeds: usize, jobs: usize, only: &str) {
    let base = calibrate(path, stand);
    let ctx = Ctx {
        path: path.to_path_buf(),
        stand: stand.map(Path::to_path_buf),
        base,
    };
    let goals = courses();
    let rows: Vec<Row> = rows()
        .into_iter()
        .filter(|r| r.name.contains(only))
        .collect();
    let mut work: Vec<(usize, usize)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let n = match row.kind {
            Kind::Courses => goals.len(),
            _ => seeds,
        };
        work.extend((0..n).map(|s| (i, s)));
    }
    // The long ones first, so the threads finish together.
    work.sort_by_key(|&(i, _)| match rows[i].kind {
        Kind::Courses => 0,
        Kind::StartStop => 1,
        _ => 2,
    });
    let results: Mutex<Vec<Vec<Option<Outcome>>>> = Mutex::new(
        rows.iter()
            .map(|r| {
                vec![
                    None;
                    match r.kind {
                        Kind::Courses => goals.len(),
                        _ => seeds,
                    }
                ]
            })
            .collect(),
    );
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(i, seed)) = work.get(k) else { break };
                    let out = match rows[i].kind {
                        Kind::Courses => run_course(&ctx, seed, &goals[seed]),
                        kind => run_job(&ctx, kind, seed as u64),
                    };
                    results.lock().expect("lock")[i][seed] = Some(out);
                    eprintln!("[{}/{}] {} #{seed}", k + 1, work.len(), rows[i].name);
                }
            });
        }
    });
    let results = results.into_inner().expect("lock");
    println!(
        "trunk standing height {:.3} m; {seeds} seeds a row (the course row: 20 courses)\n",
        base
    );
    println!("| test | pass | falls | key number |\n|---|---|---|---|");
    let mut total = (0, 0);
    for (row, outs) in rows.iter().zip(&results) {
        let outs: Vec<Outcome> = outs.iter().flatten().copied().collect();
        let cells = fmt_row(row, &outs);
        println!("| {} |", cells.join(" | "));
        total.0 += outs.iter().filter(|o| o.pass).count();
        total.1 += outs.len();
    }
    println!(
        "\nrows fully passed: {}/{}; runs passed: {}/{}",
        results
            .iter()
            .filter(|o| o.iter().flatten().all(|o| o.pass))
            .count(),
        results.len(),
        total.0,
        total.1
    );
}
