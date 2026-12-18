use super::measure::{Landing, Launch, paws};
use super::*;
use crate::physcat::cma::{Cma, Score};

/// The ledge's near face: this far ahead of the standing fore paws, m [E].
const LEDGE_GAP_M: f64 = 0.10;

/// The jump's engine settings: per-hinge Hill caps (#88's units).
fn settings() -> Settings {
    Settings {
        caps: crate::physcat::aba::caps::Caps::Hill,
        ..Settings::default()
    }
}

/// The standing fore paws' z and the paws' radii.
fn stance_paws() -> (f64, [f64; 4]) {
    let mut aba = spawn(Settings::default(), vec![ground()], 0.0, 0.0, 0.0);
    let p = paws(&mut aba);
    (p[0].0.z.min(p[1].0.z), p.map(|x| x.1))
}

/// A run's seconds: the plan's launch and 4 s after, time for the stance hold to stand the cat and settle.
fn seconds(plan: &Plan) -> f64 {
    plan.settle_s + plan.crouch_s + plan.hold_s + 4.0
}

/// The ballistic height the centre of mass reaches over standing from the launch on: its height plus
/// v²/2g of its rise rate, at best.
fn reach(log: &measure::Log, plan: &Plan) -> f64 {
    let stand = log
        .samples
        .iter()
        .find(|x| x.t >= plan.settle_s)
        .map_or(0.0, |x| x.com.y);
    log.samples
        .iter()
        .filter(|x| matches!(x.phase, Phase::Launch | Phase::Flight))
        .map(|x| x.com.y + x.vel.y.max(0.0).powi(2) / (2.0 * 9.81))
        .fold(stand, f64::max)
        - stand
}

/// One jump onto a ledge `height` tall (none at 0), with the pushes' strength scaled by `strength`.
struct Jump {
    ctl: Controller,
    launch: Option<Launch>,
    landing: Option<Landing>,
    reach: f64,
}

fn jump(plan: Plan, height: f64, strength: Option<f64>) -> Option<Jump> {
    let (front, radii) = stance_paws();
    let face = front - LEDGE_GAP_M;
    let mut world = vec![ground()];
    if height > 0.0 {
        world.push(ledge(height, face));
    }
    // A blown-up step (a NaN pose) panics in the narrowphase: it scores as the worst.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_with(
            plan,
            settings(),
            world,
            (height > 0.0).then_some((height, face)),
            seconds(&plan),
            strength,
        )
    }))
    .ok()?;
    let (ctl, log, _) = r;
    let launch = Launch::read(&log, &ctl, 9.81);
    let landing = (height > 0.0).then(|| Landing::read(&log, height, face, radii));
    let reach = reach(&log, &plan);
    Some(Jump {
        ctl,
        launch,
        landing,
        reach,
    })
}

/// CMA-ES over a plan, minimising `objective`, in parallel.
fn search(
    start: Plan,
    generations: usize,
    seed: u64,
    objective: impl Fn(Plan) -> Score + Sync,
) -> (Plan, Score) {
    let mean0 = start.as_vec();
    let scale: Vec<f64> = mean0
        .iter()
        .map(|x| if x.abs() > 2.0 { 15.0 } else { 0.05 })
        .collect();
    let to_plan = |z: &[f64]| {
        let v: Vec<f64> = z
            .iter()
            .zip(&mean0)
            .zip(&scale)
            .map(|((z, m), s)| m + z * s)
            .collect();
        start.with_vec(&v)
    };
    let mut cma = Cma::new(vec![0.0; mean0.len()], 1.0, 16, seed);
    let (mut best, mut best_score) = (start, objective(start));
    for g in 0..generations {
        let pop = cma.ask().to_vec();
        let scores: Vec<Score> = std::thread::scope(|s| {
            let handles: Vec<_> = pop
                .iter()
                .map(|z| {
                    let plan = to_plan(z);
                    let objective = &objective;
                    s.spawn(move || objective(plan))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a run"))
                .collect()
        });
        for (z, sc) in pop.iter().zip(&scores) {
            if sc.cmp(&best_score).is_lt() {
                best_score = *sc;
                best = to_plan(z);
            }
        }
        if g % 10 == 0 {
            eprintln!("gen {g} best {best_score:?}");
        }
        cma.tell(&scores);
    }
    (best, best_score)
}

const WORST: Score = Score {
    violation: f64::INFINITY,
    effort: f64::INFINITY,
};

/// Max effort: the fastest rise at take-off; without a flight, the highest ballistic reach.
fn max_effort(strength: Option<f64>, generations: usize) -> (Plan, Jump) {
    let objective = |p: Plan| {
        jump(p, 0.0, strength).map_or(WORST, |j| Score {
            violation: 0.0,
            effort: match &j.launch {
                Some(l) if l.rise > 0.0 => -l.velocity.y,
                _ => 1.0 - j.reach,
            },
        })
    };
    let (plan, _) = search(start_plan(), generations, seed(), objective);
    (plan, jump(plan, 0.0, strength).expect("the best run"))
}

/// Onto a ledge: on it first, then the least take-off speed.
fn onto(height: f64, strength: Option<f64>, start: Plan, generations: usize) -> (Plan, Jump) {
    let objective = |p: Plan| {
        jump(p, height, strength).map_or(WORST, |j| Score {
            violation: j.landing.map_or(1.0, |l| l.violation()),
            effort: j.launch.as_ref().map_or(10.0, |l| l.speed()),
        })
    };
    let (plan, _) = search(start, generations, seed(), objective);
    (plan, jump(plan, height, strength).expect("the best run"))
}

fn seed() -> u64 {
    std::env::var("JUMP_SEED").map_or(7, |s| s.parse().expect("a seed"))
}

/// The search's start: `JUMP_START`'s vector (`Plan::as_vec`, comma-separated), or the default plan.
fn start_plan() -> Plan {
    std::env::var("JUMP_START").map_or(Plan::default(), |s| {
        let v: Vec<f64> = s
            .split(',')
            .map(|x| x.trim().parse().expect("a number"))
            .collect();
        Plan::default().with_vec(&v)
    })
}

fn summary(tag: &str, plan: &Plan, j: &Jump) {
    let v: Vec<String> = plan.as_vec().iter().map(|x| format!("{x:.4}")).collect();
    eprintln!("== {tag}\nVEC {}\nreach {:.3}", v.join(","), j.reach);
    if let Some(l) = &j.launch {
        eprintln!(
            "worst link {}; launch {:.3}-{:.3} s; com {:.3} m crouched, {:.3} at take-off; least {:?}; fore off {:.3}; \
             the reference's speed for this rise {:.2}",
            j.ctl.cat.names[l.worst_link],
            l.start,
            l.takeoff,
            l.crouch_height,
            l.takeoff_height,
            l.least.map(|x| x.round()),
            l.fore_off,
            measure::reference_speed(l.rise)
        );
    }
    if let Some(l) = &j.launch {
        eprintln!(
            "speed {:.2} vy {:.2} angle {:.0} dur {:.3} accel {:.1} grf {:.2}/{:.2} power {:.1} rise {:.3} crouch {:?} takeoff {:?} onset {:?} peak {:?} p2d {} over_cap {:.3} @{}",
            l.speed(),
            l.velocity.y,
            l.angle(),
            l.duration,
            l.mean_accel,
            l.mean_hind_grf,
            l.peak_hind_grf,
            l.power,
            l.rise,
            l.crouch.map(|x| x.round()),
            l.at_takeoff.map(|x| x.round()),
            l.onset.map(|x| (x * 1000.0).round()),
            l.peak.map(|x| (x * 1000.0).round()),
            l.proximal_to_distal(),
            l.worst_over_cap,
            l.worst_link
        );
    }
    if let Some(l) = &j.landing {
        eprintln!("landing {l:?} on {}", l.on_ledge());
    }
}

#[test]
#[ignore = "a search"]
fn explore() {
    let which = std::env::var("JUMP_EXPLORE").unwrap_or_default();
    let strength = std::env::var("JUMP_STRENGTH")
        .ok()
        .map(|s| s.parse().expect("a number"));
    let gens: usize = std::env::var("JUMP_GENS").map_or(100, |s| s.parse().expect("a number"));
    if which == "max" {
        let (plan, j) = max_effort(strength, gens);
        summary("max", &plan, &j);
    } else {
        let h: f64 = which.parse().expect("a height");
        let (plan, j) = onto(h, strength, start_plan(), gens);
        summary(&format!("ledge {h}"), &plan, &j);
    }
}

/// Writes a run's side view as `<dir>/<name>/NNNN.png` (every `EVERY` steps: 48 fps of physics, shown at
/// 12 fps, a quarter speed) and `<dir>/<name>.gif` through ImageMagick's `convert`.
fn clip(dir: &std::path::Path, name: &str, plan: Plan, height: f64, strength: Option<f64>) {
    const EVERY: usize = 5;
    let (front, _) = stance_paws();
    let face = front - LEDGE_GAP_M;
    let mut world = vec![ground()];
    let mut boxes = Vec::new();
    if height > 0.0 {
        world.push(ledge(height, face));
        boxes.push((face, face - 0.6, height));
    }
    let frames = dir.join(name);
    let _ = std::fs::remove_dir_all(&frames);
    std::fs::create_dir_all(&frames).expect("frames dir");
    let mut k = 0usize;
    let mut n = 0usize;
    run_each(
        plan,
        settings(),
        world,
        (height > 0.0).then_some((height, face)),
        seconds(&plan),
        strength,
        |aba, ctl, t| {
            k += 1;
            if !k.is_multiple_of(EVERY) {
                return;
            }
            let (c, _) = measure::com(aba);
            let label = format!(
                "{name} · {t:.3} s · {:?}{}",
                ctl.phase,
                strength.map_or(String::new(), |s| format!(" · strength ×{s}"))
            );
            let pose = view::Pose::of(aba, c, label);
            view::save(
                &pose,
                &boxes,
                (-0.1, 0.25),
                &frames.join(format!("{n:04}.png")),
            )
            .expect("a frame");
            n += 1;
        },
    );
    let status = std::process::Command::new("convert")
        .args(["-delay", "8", "-loop", "0"])
        .arg(frames.join("*.png"))
        .arg(dir.join(format!("{name}.gif")))
        .status()
        .expect("ImageMagick convert");
    assert!(status.success(), "convert failed");
}

/// The hind extensors' cap against the Hill model's, per leg, at the reference's crouch, the standing pose
/// and the reference's take-off, isometric and opening at 5 and 10 rad/s.
#[test]
#[ignore = "a measurement"]
fn caps_against_hill() {
    let cat = Cat::new(&crate::physcat::aba::model::Tree::anatomy31());
    let stand: [f64; 3] = [Joint::Hip, Joint::Knee, Joint::Ankle].map(|j| {
        let i = cat.joint(j, "l");
        cat.included(i, cat.standing[i])
    });
    for (name, deg) in [
        ("crouch", [90.0, 45.0, 80.0]),
        ("stand", stand),
        ("mid", [130.0, 100.0, 110.0]),
        ("takeoff", [164.0, 160.0, 150.0]),
    ] {
        for rate in [0.0, 5.0, 10.0] {
            let t = measure::extensor_torques(&cat, deg, [rate; 3]);
            eprintln!(
                "HILL {name} {deg:?} rate {rate}: hip {:.2}/{:.2} knee {:.2}/{:.2} ankle {:.2}/{:.2}",
                t[0].0, t[0].1, t[1].0, t[1].1, t[2].0, t[2].1
            );
        }
    }
}

/// The hind limbs' work budget on the Hill model: both legs' MTU work, tendon recoil included, along the
/// reference's extension (crouch to take-off angles, linear in time over `T`), against the energy a 3.43 m/s
/// take-off needs. Every hind unit whose MTU shortens over the path is fully excited, the rest are off.
/// Starts: `iso` (equilibrium at zero speed: the force–velocity loss taken out, a ceiling), `quasi` (equilibrium, no tendon storage), `preload` (held isometric at the crouch for 0.3 s, so
/// the tendons start stretched), `counter` (lowered from standing into the crouch in 0.2 s at full excitation:
/// a countermovement). Joint work splits each unit's force by its moment arms, so a biarticular unit's work
/// shows at both joints.
#[test]
#[ignore = "a measurement"]
fn hill_work_budget() {
    let cat = Cat::new(&crate::physcat::aba::model::Tree::anatomy31());
    let v = 3.43;
    let needed = |t: f64| 0.5 * cat.mass * v * v + cat.mass * 9.81 * 0.5 * v * t;
    eprintln!(
        "BUDGET mass {:.2} kg; needed ½mv² {:.1} J",
        cat.mass,
        0.5 * cat.mass * v * v
    );
    for t in [0.10, 0.15, 0.25, 0.40] {
        for start in [Start::Iso, Start::Quasi, Start::Preload, Start::Counter] {
            let w = unit_work(&cat, t, start);
            eprintln!(
                "BUDGET T {t:.2} {:7}: two legs {:.1} J (hip {:.1} knee {:.1} ankle {:.1}; tendon stored at start {:.2} J) against {:.1} J: {:.0}%",
                format!("{start:?}").to_lowercase(),
                w.total,
                w.joints[0],
                w.joints[1],
                w.joints[2],
                w.stored,
                needed(t),
                100.0 * w.total / needed(t)
            );
        }
    }
}

/// How a budget's hind units start the extension: `Iso` at isometric force all the way (no
/// force–velocity loss: the ceiling); `Quasi` at their equilibrium at the extension's rate; `Preload` held
/// in the crouch for 0.3 s first; `Counter` from standing down to the crouch in 0.2 s first.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Start {
    Iso,
    Quasi,
    Preload,
    Counter,
}

/// Both hind legs' muscle–tendon work, J, along the reference's extension (crouch 90°, 45°, 80° to
/// take-off 175°, 160°, 150°) over `t` s, every unit whose MTU shortens fully excited: in all, and at the
/// hip, knee and ankle; and the tendons' energy at the start.
struct Work {
    total: f64,
    joints: [f64; 3],
    stored: f64,
}

fn unit_work(cat: &Cat, t: f64, start: Start) -> Work {
    use crate::physcat::hill::{self, geometry::Joint as HJ, mtu::MtuState};
    let model = hill::model();
    let stand: [f64; 3] = [Joint::Hip, Joint::Knee, Joint::Ankle].map(|j| {
        let i = cat.joint(j, "l");
        cat.included(i, cat.standing[i])
    });
    let pose = |d: [f64; 3]| {
        [
            d[0].to_radians(),
            d[1].to_radians(),
            d[2].to_radians(),
            105f64.to_radians(),
            127f64.to_radians(),
        ]
    };
    let lerp = |a: [f64; 3], b: [f64; 3], s: f64| {
        std::array::from_fn::<f64, 3, _>(|k| a[k] + (b[k] - a[k]) * s)
    };
    let (crouch, take_off) = ([90.0, 45.0, 80.0], [175.0, 160.0, 150.0]);
    let n = 2000;
    let mut joint_work = [0.0; 3];
    let mut stored = 0.0;
    let mut total = 0.0;
    for m in model.muscles.iter().filter(|m| m.hind) {
        let (l0, l1) = (m.length(&pose(crouch)), m.length(&pose(take_off)));
        let u = if l1 < l0 { 1.0 } else { 0.0 };
        let mut st = MtuState::settled(model, m, l0, u);
        match start {
            Start::Preload => st.step(model, m, l0, l0, u, 0.3),
            Start::Counter => {
                let ls = m.length(&pose(stand));
                st = MtuState::settled(model, m, ls, u);
                let k = 400;
                for i in 0..k {
                    let (a, b) = (i as f64 / k as f64, (i + 1) as f64 / k as f64);
                    st.step(
                        model,
                        m,
                        m.length(&pose(lerp(stand, crouch, a))),
                        m.length(&pose(lerp(stand, crouch, b))),
                        u,
                        0.2 / k as f64,
                    );
                }
            }
            Start::Iso | Start::Quasi => {}
        }
        let tendon = |st: &MtuState, l: f64| {
            // Elastic energy: ∫ F dℓ over the tendon's stretch, by the trapezoid rule.
            let lt = l - st.x;
            let k = 200;
            (0..k)
                .map(|i| {
                    let a = m.tendon_slack + (lt - m.tendon_slack) * i as f64 / k as f64;
                    let b = m.tendon_slack + (lt - m.tendon_slack) * (i + 1) as f64 / k as f64;
                    0.5 * (m.tendon_force(&model.passive, a) + m.tendon_force(&model.passive, b))
                        * (b - a)
                })
                .sum::<f64>()
                .max(0.0)
        };
        stored += tendon(&st, l0);
        for i in 0..n {
            let (a, b) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
            let (qa, qb) = (
                pose(lerp(crouch, take_off, a)),
                pose(lerp(crouch, take_off, b)),
            );
            let (la, lb) = (m.length(&qa), m.length(&qb));
            let quasi = matches!(start, Start::Quasi | Start::Iso);
            let f0 = if quasi {
                let rate = if start == Start::Iso {
                    0.0
                } else {
                    n as f64 / t
                };
                let qd = std::array::from_fn::<f64, 5, _>(|j| (qb[j] - qa[j]) * rate);
                m.equilibrium(&model.passive, la, m.speed(&qa, &qd), u)
                    .force
            } else {
                st.force(model, m, la)
            };
            if !quasi {
                st.step(model, m, la, lb, u, t / n as f64);
            }
            let f1 = if quasi { f0 } else { st.force(model, m, lb) };
            let f = 0.5 * (f0 + f1);
            total += f * (la - lb);
            for (k, hj) in [HJ::Hip, HJ::Knee, HJ::Ankle].into_iter().enumerate() {
                joint_work[k] += f * m.arm(hj, &qa) * (qb[k] - qa[k]);
            }
        }
    }
    Work {
        total: 2.0 * total,
        joints: joint_work.map(|w| 2.0 * w),
        stored: 2.0 * stored,
    }
}

/// J0 (design `catsim-physcat-jump.md` §8): the take-off the Hill caps allow, read with both joints' rates
/// (`CapModel::caps_moving`): a max-effort search of the QP push (`launch::Push`) from standing on flat
/// ground. Prints the best take-off, its rise, and the push's efficiency: the energy
/// the centre of mass gained from the crouch's lowest to take-off (½mv² + m·g·Δy) over the hind units'
/// work ceiling (`unit_work`, isometric). `JUMP_GENS` generations each (default 100); `JUMP_TAG` labels
/// the printed rows, so runs on other cap data (the sensitivity table) read side by side.
#[test]
#[ignore = "a measurement"]
fn capability() {
    let gens: usize = std::env::var("JUMP_GENS").map_or(100, |s| s.parse().expect("a number"));
    let tag = std::env::var("JUMP_TAG").unwrap_or_else(|_| "baseline".into());
    let cat = Cat::new(&crate::physcat::aba::model::Tree::anatomy31());
    let ceiling = unit_work(&cat, 0.15, Start::Iso).total;
    let at_015 = unit_work(&cat, 0.15, Start::Quasi).total;
    {
        let mode = "qp";
        let (plan, j) = max_effort(None, gens);
        summary(&format!("{tag} {mode}"), &plan, &j);
        let Some(l) = &j.launch else {
            eprintln!("CAPABILITY {tag} {mode}: no take-off");
            return;
        };
        let gained = 0.5 * cat.mass * l.speed().powi(2)
            + cat.mass * 9.81 * (l.takeoff_height - l.crouch_height);
        eprintln!(
            "CAPABILITY {tag} {mode}: speed {:.2} m/s (vy {:.2}, angle {:.0}°), rise {:.3} m, launch {:.3} s, \
             peak hind GRF {:.2} BW; energy {:.1} J of a {:.1} J ceiling ({:.0}%; {:.1} J at 0.15 s)",
            l.speed(),
            l.velocity.y,
            l.angle(),
            l.rise,
            l.duration,
            l.peak_hind_grf,
            gained,
            ceiling,
            100.0 * gained / ceiling,
            at_015
        );
    }
}

/// Writes `JUMP_CLIP`'s GIF (`clip`) of `JUMP_START`'s plan onto `JUMP_HEIGHT`'s ledge (0: none) at
/// `JUMP_STRENGTH`, into `JUMP_DIR`.
#[test]
#[ignore = "writes pictures"]
fn clip_one() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let height: f64 = env("JUMP_HEIGHT").parse().expect("a height");
    let strength = std::env::var("JUMP_STRENGTH")
        .ok()
        .map(|s| s.parse().expect("a number"));
    clip(
        std::path::Path::new(&env("JUMP_DIR")),
        &env("JUMP_CLIP"),
        start_plan(),
        height,
        strength,
    );
}

/// The fore limbs' work ceiling on the Hill model: both legs' MTU work over a shoulder and elbow path across
/// their ranges (`hill.rom`), every fore unit whose MTU shortens fully excited; at zero speed (no
/// force–velocity loss) and at equilibrium over `T`. Fore units are Rahmati et al.'s equivalents.
#[test]
#[ignore = "a measurement"]
fn hill_fore_work_budget() {
    use crate::physcat::hill;
    let model = hill::model();
    let (sh, el) = (model.rom[3], model.rom[4]);
    eprintln!(
        "FORE rom shoulder {:.0}-{:.0} elbow {:.0}-{:.0} deg",
        sh.0.to_degrees(),
        sh.1.to_degrees(),
        el.0.to_degrees(),
        el.1.to_degrees()
    );
    let hind = [90f64.to_radians(), 100f64.to_radians(), 110f64.to_radians()];
    let mid = 0.5 * (sh.0 + sh.1);
    for (name, from, to) in [
        ("elbow extension", [mid, el.0], [mid, el.1]),
        (
            "elbow ext + shoulder retraction",
            [sh.1, el.0],
            [sh.0, el.1],
        ),
        (
            "elbow ext + shoulder protraction",
            [sh.0, el.0],
            [sh.1, el.1],
        ),
        // A push's range [E]: the elbow 70° to 160°, the shoulder opening 90° to 125°.
        (
            "push: elbow 70-160, shoulder 90-125",
            [90f64.to_radians(), 70f64.to_radians()],
            [125f64.to_radians(), 160f64.to_radians()],
        ),
    ] {
        let pose = |s: f64| {
            [
                hind[0],
                hind[1],
                hind[2],
                from[0] + (to[0] - from[0]) * s,
                from[1] + (to[1] - from[1]) * s,
            ]
        };
        for t in [f64::INFINITY, 0.15, 0.10] {
            let n = 2000;
            let mut total = 0.0;
            for m in model.muscles.iter().filter(|m| !m.hind) {
                let (l0, l1) = (m.length(&pose(0.0)), m.length(&pose(1.0)));
                let u = if l1 < l0 { 1.0 } else { 0.0 };
                for i in 0..n {
                    let (qa, qb) = (pose(i as f64 / n as f64), pose((i + 1) as f64 / n as f64));
                    let rate = if t.is_finite() { n as f64 / t } else { 0.0 };
                    let qd = std::array::from_fn::<f64, 5, _>(|j| (qb[j] - qa[j]) * rate);
                    let (la, lb) = (m.length(&qa), m.length(&qb));
                    let f = m
                        .equilibrium(&model.passive, la, m.speed(&qa, &qd), u)
                        .force;
                    total += f * (la - lb);
                }
            }
            eprintln!("FORE {name}, T {t}: two legs {:.2} J", 2.0 * total);
        }
    }
}

/// Hip pivot to hind paw, m, with the left hind leg set to `deg` (hip, knee, ankle included angles).
fn leg_length(aba: &mut Aba, cat: &Cat, deg: Option<[f64; 3]>) -> f64 {
    let joints = [Joint::Hip, Joint::Knee, Joint::Ankle].map(|j| cat.joint(j, "l"));
    if let Some(deg) = deg {
        for (i, d) in joints.into_iter().zip(deg) {
            aba.q[i] = cat.theta(i, d);
        }
    }
    let hip = aba.states()[joints[0]].0;
    measure::paws(aba)[2].0.distance(hip)
}

/// Measurement, not a gate: the hop's push stroke against the reference's, and which joints make it.
#[test]
#[ignore = "measurement; run with --ignored --nocapture"]
fn hop_stroke() {
    let plan = Plan::default();
    let mut low: Option<(f64, f64, [f64; 4], f64)> = None;
    let mut off: Option<(f64, f64, [f64; 4], f64, f64)> = None;
    let lumbar = |aba: &Aba| [1, 4, 7].iter().map(|&i| aba.q[i]).sum::<f64>();
    run_each(
        plan,
        settings(),
        vec![ground()],
        None,
        seconds(&plan).min(2.0),
        None,
        |aba, ctl, _| {
            let joints = [Joint::Hip, Joint::Knee, Joint::Ankle].map(|j| ctl.cat.joint(j, "l"));
            let deg = joints.map(|i| ctl.cat.included(i, aba.q[i]));
            let (c, v) = measure::com(aba);
            let leg = leg_length(aba, &ctl.cat, None);
            let row = [deg[0], deg[1], deg[2], lumbar(aba).to_degrees()];
            match ctl.phase {
                Phase::Crouch | Phase::Launch if low.is_none_or(|l| c.y < l.0) => {
                    low = Some((c.y, leg, row, 0.0))
                }
                Phase::Flight if off.is_none() => off = Some((c.y, leg, row, v.length(), v.y)),
                _ => {}
            }
        },
    );
    let (low, off) = (low.expect("a crouch"), off.expect("a take-off"));
    let aba = &mut spawn(settings(), vec![ground()], 0.0, 0.0, 0.0);
    let cat = Cat::new(&aba.tree);
    let ref_crouch = leg_length(aba, &cat, Some([90.0, 45.0, 80.0]));
    let ref_off = leg_length(aba, &cat, Some([175.0, 160.0, 150.0]));
    eprintln!(
        "STROKE hop: com {:.3} -> {:.3} m (stroke {:.3}), hip-paw {:.3} -> {:.3} m, speed {:.2} m/s (vy {:.2})",
        low.0,
        off.0,
        off.0 - low.0,
        low.1,
        off.1,
        off.3,
        off.4
    );
    eprintln!(
        "STROKE hop: deg hip {:.0}->{:.0}, knee {:.0}->{:.0}, ankle {:.0}->{:.0}, lumbar pitch {:.0}->{:.0}",
        low.2[0], off.2[0], low.2[1], off.2[1], low.2[2], off.2[2], low.2[3], off.2[3]
    );
    eprintln!(
        "STROKE reference angles on this leg: hip-paw {ref_crouch:.3} -> {ref_off:.3} m ({:.3})",
        ref_off - ref_crouch
    );
    eprintln!(
        "STROKE reference kinematics: 23 m/s^2 for 0.15 s from rest = {:.3} m",
        0.5 * 23.0 * 0.15 * 0.15
    );
}

/// J1's first ledge (design `catsim-physcat-jump.md` §8): `Plan::ledge_25` jumps onto a 0.25 m ledge and
/// stays on it, every drive within its muscles' cap. With it, the invariants this run can read: the rise
/// matches the take-off's v_y²/2g within 3% (G1c), the hind ground force's peak over mean is a single push's
/// 1.3–2.0 (G2a), and the fore paws leave before the hind (G3d).
#[test]
fn onto_ledge_25() {
    let j = jump(Plan::ledge_25(), 0.25, None).expect("a run");
    let l = j.launch.expect("a take-off");
    let landing = j.landing.expect("a ledge");
    assert_eq!(landing.violation(), 0.0, "not on the ledge: {landing:?}");
    // The known gap: it stands hunched, its paws bunched near the edge (REPORT.md).
    assert!(landing.hunched(), "no longer hunched: tighten this test");
    assert!(
        l.worst_over_cap < 1e-6,
        "{} is {} N·m over its cap",
        j.ctl.cat.names[l.worst_link],
        l.worst_over_cap
    );
    let ballistic = l.velocity.y.powi(2) / (2.0 * 9.81);
    assert!(
        (l.rise - ballistic).abs() <= 0.03 * ballistic,
        "rise {} against v_y²/2g {ballistic}",
        l.rise
    );
    let shape = l.peak_hind_grf / l.mean_hind_grf;
    assert!((1.3..=2.0).contains(&shape), "peak / mean hind GRF {shape}");
    assert!(
        l.fore_off < l.duration,
        "fore paws off at {} s, take-off at {} s",
        l.fore_off,
        l.duration
    );
}
