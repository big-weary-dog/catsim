//! The solver's scene tests: the 31-body cat standing on penalty-free contacts, physcat's controller on a
//! ledge and on a turned, tilted platform, a limp cat falling across an edge, and a bounce.

use avian3d::prelude::{Collider, Friction, Restitution};
use bevy::math::{DQuat, DVec3};
use bevy::prelude::*;

use super::harness;
use super::model::{Link, Passive, Shape, Tree};
use super::solver::{Aba, Drive, Pad, Settings};
use super::world::Obstacle;
use crate::physcat::body::BODY;
use crate::physcat::plant::{Engine, Layout, ground};
use crate::physcat::{self, DROP_M, FRICTION, Perturbation, Run, Scene, gains, run_on};

const HZ: f64 = 240.0;

/// `scene` on the ABA with physcat's controller and gains, recorded.
fn aba_run(scene: &Scene, layout: &Layout) -> Run {
    run_on(Engine::Aba, scene, gains(), DROP_M, layout, true)
}

/// The cat's weight, N.
fn weight(aba: &Aba) -> f64 {
    aba.tree.links.iter().map(|l| l.mass).sum::<f64>() * aba.settings.gravity
}

/// Each paw's centre, world.
fn paws(aba: &mut Aba) -> Vec<DVec3> {
    let states = aba.states();
    let mut out = Vec::new();
    for (i, l) in aba.tree.links.iter().enumerate() {
        for s in l.shapes.iter().filter(|s| s.paw.is_some()) {
            out.push(states[i].0 + states[i].1 * s.offset);
        }
    }
    out
}

/// What a standing run measured.
struct Stood {
    up: f64,
    sag: f64,
    slip: f64,
    deepest: f64,
    pad: f64,
    /// The paws' share of the ground's push on the cat over the last second (1 when only paws touch).
    on_paws: f64,
    /// The farthest a slung scapula's slide sits from its zero at the end, m (0 with no sling).
    sling: f64,
}

fn stand(tree: Tree, settings: Settings, seconds: f64) -> Stood {
    let mut aba = harness::stance(tree, settings, vec![ground()], Vec3::ZERO);
    let steps = (seconds * HZ) as usize;
    let (mut deepest, mut pad, mut on_paws, mut n) = (0.0f64, 0.0f64, 0.0, 0);
    let mut settled = None;
    let mut y1 = 0.0;
    for s in 0..steps {
        aba.step(1.0 / HZ);
        deepest = deepest.max(aba.max_penetration);
        pad = pad.max(aba.max_pad);
        if s == HZ as usize {
            settled = Some((paws(&mut aba), aba.root_at.y));
        }
        if s + HZ as usize >= steps {
            on_paws += aba.paw_forces.iter().map(|f| f.y).sum::<f64>() / weight(&aba);
            n += 1;
        }
        y1 = aba.root_at.y;
    }
    let (at1, y_settled) = settled.expect("ran past a second");
    let slip = paws(&mut aba)
        .iter()
        .zip(&at1)
        .map(|(a, b)| (*a - *b).with_y(0.0).length())
        .fold(0.0, f64::max);
    let sling = (1..aba.n())
        .filter(|&i| aba.tree.is_sling(i) && aba.tree.links[i].slide)
        .map(|i| aba.q[i].abs())
        .fold(0.0, f64::max);
    Stood {
        sling,
        up: (aba.root_rot * DVec3::Y).y,
        sag: y_settled - y1,
        slip,
        deepest,
        pad,
        on_paws: on_paws / f64::from(n),
    }
}

/// The 31-body cat of `anatomy31`, its hinges held by the stance law, stands on hard (penalty-free)
/// contacts: upright, still after its first second, paws fixed, nothing sunk past the solver's slop, and
/// the ground carrying it through its paws alone (head, tail, limbs and trunk clear). With the compliant
/// pad its paws sink under a millimetre.
#[test]
fn the_31_body_cat_stands() {
    let rigid = stand(Tree::anatomy31(), Settings::default(), 4.0);
    assert!(rigid.up > 0.98, "tipped: up {}", rigid.up);
    assert!(
        rigid.sag.abs() < 0.002,
        "pelvis moved {} m after 1 s",
        rigid.sag
    );
    assert!(rigid.slip < 0.001, "paws slipped {} m", rigid.slip);
    assert!(rigid.deepest < 0.0005, "sunk {} m", rigid.deepest);
    assert!(
        (rigid.on_paws - 1.0).abs() < 0.02,
        "paws carry {}",
        rigid.on_paws
    );
    let padded = stand(
        Tree::anatomy31(),
        Settings {
            pad: Some(Pad::cat()),
            ..Settings::default()
        },
        4.0,
    );
    assert!(
        padded.up > 0.98 && padded.slip < 0.001,
        "{} {}",
        padded.up,
        padded.slip
    );
    assert!(
        padded.pad > 0.0 && padded.pad < 0.001,
        "pad compressed {} m",
        padded.pad
    );
    assert!(
        (padded.on_paws - 1.0).abs() < 0.02,
        "paws carry {}",
        padded.on_paws
    );
}

/// The slung 31-body cat stands as the hinged one, its scapulae hung in their passive sling (pretensioned
/// for the standing load): upright, still, paws fixed, on its paws alone, each slide within 5 mm of its
/// zero.
#[test]
fn the_slung_cat_stands_in_its_sling() {
    let stood = stand(Tree::anatomy31_slung(), Settings::default(), 4.0);
    assert!(stood.up > 0.98, "tipped: up {}", stood.up);
    assert!(
        stood.sag.abs() < 0.002,
        "pelvis moved {} m after 1 s",
        stood.sag
    );
    assert!(stood.slip < 0.001, "paws slipped {} m", stood.slip);
    assert!(
        (stood.on_paws - 1.0).abs() < 0.02,
        "paws carry {}",
        stood.on_paws
    );
    assert!(
        stood.sling < 0.005,
        "a slide sits {} m off its zero",
        stood.sling
    );
}

/// A scene of `seconds` standing, with a push at `push_at`.
fn standing_scene(seconds: f32, push: Option<(f32, Vec3)>) -> Scene {
    Scene {
        name: "aba-test",
        seconds,
        perturbations: push
            .map(|(t, v)| vec![(t, Perturbation::Push(v))])
            .unwrap_or_default(),
        speed: Vec::new(),
        yaw: 0.0,
    }
}

/// physcat's controller holds the cat on a 0.1 m ledge with its fore paws' centres at or just past the edge,
/// through a push towards it, with nothing sinking into the ledge's edge: at every edge offset and seed.
///
/// One run on one ledge is chaotic (main fell off it with the height force scaled by 1 ± 1e-7, the gait
/// wiring's evidence `shots/m5-1-physcat-gait-wire/ledge-recovery-probe.md`), so passing once says
/// nothing. The gate is every combination of three overhangs of the fore paw centres past the edge (0, 3
/// and 6 mm [E]: up to half the fore paw's radius, so the paw still bears on the edge) and three seeds,
/// each moving the ledge by a sub-millimetre amount across and in height [E], far below anything a cat
/// could see.
#[test]
fn stands_on_a_ledge() {
    const OFFSETS_M: [f64; 3] = [0.0, 0.003, 0.006];
    /// Per seed: the ledge's shift across (x) and of its top, m.
    const SEEDS: [(f64, f64); 3] = [(0.0, 0.0), (0.0007, 0.0002), (-0.0011, -0.0003)];
    let mut failed = Vec::new();
    for offset in OFFSETS_M {
        for (seed, (across, rise)) in SEEDS.iter().enumerate() {
            let top = 0.10 + rise;
            let edge = f64::from(BODY.standing_paws()[0].z) + offset;
            let ledge = Obstacle::cuboid(
                DVec3::new(*across, top / 2.0, edge + 1.0),
                DVec3::new(1.0, top, 2.0),
                DQuat::IDENTITY,
            )
            .with_friction(Friction::new(FRICTION));
            let layout = Layout {
                boxes: vec![ground(), ledge],
                offset: Vec3::Y * top as f32,
                floor: top as f32,
            };
            let scene = standing_scene(5.0, Some((3.0, Vec3::NEG_Z * 0.15)));
            let run = aba_run(&scene, &layout);
            let sunk = run.max_penetration.expect("the ABA measures it");
            println!(
                "ledge offset {:.0} mm seed {seed}: fell {:?}, sunk {:.2} mm",
                offset * 1e3,
                run.fell_at,
                sunk * 1e3
            );
            if run.fell_at.is_some() || sunk >= 0.0005 {
                failed.push((offset, seed, run.fell_at, sunk));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "failed (offset, seed, fell, sunk): {failed:?}"
    );
}

/// The ground under the cat as a platform turned 35° about y and tilted 6° about its x axis: the controller
/// stands on it, the paws meet its sloped top (their contact normals are its normal, and no paw sinks).
#[test]
fn stands_on_a_turned_tilted_box() {
    let rot =
        DQuat::from_rotation_y(35f64.to_radians()) * DQuat::from_rotation_x(6f64.to_radians());
    let platform = Obstacle::cuboid(DVec3::new(0.0, -0.5, 0.0), DVec3::new(2.0, 1.0, 2.0), rot)
        .with_friction(Friction::new(FRICTION));
    let normal = rot * DVec3::Y;
    let layout = Layout {
        boxes: vec![platform.clone()],
        offset: Vec3::Y * 0.03,
        floor: 0.0,
    };
    let scene = standing_scene(4.0, None);
    let run = aba_run(&scene, &layout);
    assert_eq!(run.fell_at, None);
    let sunk = run.max_penetration.expect("the ABA measures it");
    assert!(sunk < 0.0005, "sunk {sunk}");
    // The paw forces lean with the slope's normal, not the world's up.
    let last = run.trace.last().expect("steps");
    let total: Vec3 = last.grf.iter().sum();
    let along = f64::from(total.normalize().dot(normal.as_vec3()));
    assert!(
        along > 0.99,
        "ground force {total} off the slope normal {normal}"
    );
}

/// A limp cat (its joints only damped, limits on) dropped 0.3 m across a box's edge comes to rest on it and
/// the ground, with no shape sunk past 2 mm and no body below the surfaces: head, limbs, tail and trunk all
/// collide. Rest is the sweeps' chatter floor: from 12 J at impact to under 2 mJ in the sixth second (the
/// 18-body cat's floor is 0.5–1.7 mJ, the 31-body cat's 0.2–0.6 mJ, out to 8 s).
#[test]
fn a_limp_cat_falls_across_an_edge() {
    for tree in [Tree::cat(), Tree::anatomy31()] {
        let mut aba = harness::stance(
            tree,
            Settings::default(),
            vec![
                ground(),
                Obstacle::cuboid(
                    DVec3::new(0.0, 0.05, -0.6),
                    DVec3::new(1.0, 0.1, 1.0),
                    DQuat::from_rotation_y(0.4),
                ),
            ],
            Vec3::Y * 0.3,
        );
        // A loose joint's own damping [E: 0.005 N·m·s/rad]; with none, a light free paw chatters on the edge.
        for drive in aba.drives.iter_mut().skip(1) {
            *drive = Drive::Law {
                k: 0.0,
                c: 0.005,
                theta_eq: 0.0,
                group: None,
            };
        }
        let (mut deepest, mut lowest, mut moving) = (0.0f64, f64::INFINITY, 0.0f64);
        for s in 0..(6.0 * HZ) as usize {
            aba.step(1.0 / HZ);
            deepest = deepest.max(aba.max_penetration);
            let states = aba.states();
            lowest = states.iter().map(|s| s.0.y).fold(lowest, f64::min);
            if s >= (5.0 * HZ) as usize {
                moving = moving.max(aba.energy().0);
            }
        }
        assert!(deepest < 0.002, "sunk {deepest}");
        assert!(lowest > -0.002, "a body at {lowest}");
        assert!(moving < 2e-3, "still moving: {moving} J");
    }
}

/// A ball with restitution 0.5 dropped on a box with the default (0) bounces at their average, 0.25 of
/// its impact speed (avian's average combine rule).
#[test]
fn a_ball_bounces_by_its_restitution() {
    let ball = Link {
        name: "ball".into(),
        parent: None,
        origin: DVec3::ZERO,
        mass: 1.0,
        com: DVec3::ZERO,
        inertia: bevy::math::DMat3::IDENTITY * 0.004,
        axis: DVec3::X,
        lo: 0.0,
        hi: 0.0,
        slide: false,
        passive: Passive::NONE,
        carry_cap: false,
        shapes: vec![Shape {
            collider: Collider::sphere(0.1),
            offset: DVec3::ZERO,
            friction: Friction::default(),
            restitution: Restitution::new(0.5),
            paw: None,
        }],
    };
    let mut aba = Aba::new(
        Tree { links: vec![ball] },
        Settings::default(),
        DVec3::Y * 0.6,
        DQuat::IDENTITY,
        &[0.0],
    );
    aba.obstacles = vec![Obstacle::cuboid(
        DVec3::NEG_Y * 0.5,
        DVec3::ONE,
        DQuat::IDENTITY,
    )];
    let mut down = 0.0f64;
    let mut up = 0.0f64;
    for _ in 0..(1.0 * HZ) as usize {
        aba.step(1.0 / HZ);
        let v = aba.root_vel.at(aba.root_at).y;
        if up == 0.0 {
            down = down.min(v);
        }
        if v > 0.0 && down < 0.0 {
            up = up.max(v);
        }
    }
    let e = up / -down;
    assert!((e - 0.25).abs() < 0.03, "bounced at {e} of {down} m/s");
}

/// The 18-body cat's p-stand on the harness still stands and holds G1's joint gap (a smoke run of the
/// compare tests' ABA side).
#[test]
fn p_stand_still_stands() {
    let mut scene = physcat::scene("p-stand");
    scene.seconds = 4.0;
    let run = aba_run(&scene, &Layout::default());
    assert_eq!(run.fell_at, None);
    assert!(run.max_joint_gap < 1e-6);
}
