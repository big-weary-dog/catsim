//! `catsim --physcat-clips <p-scene> --out <dir>` (design §9; `scripts/clips.sh` runs it and makes the
//! GIFs): runs the scene with a record, picks its clips, and draws them with `analysis::sheet::clips`.
//!
//! A clip is the longest run of strides with one gait label (`metrics::label_gaits`, `label_windows`), at
//! most `MAX_STRIDES` of it, one per label seen; a scene with no labelled stride (standing) is one clip
//! of the whole run. Writes `<out>/<scene>-clips.png`, and each clip's frames, `FPS` a second, as
//! `<out>/<scene>-<clip>/NNNN.png`; prints `clip <dir> <delay>` per clip, the delay in GIF centiseconds.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use bevy::math::DVec3;
use bevy::prelude::Vec3;

use super::aba::caps::{CapModel, Caps, HillCaps};
#[cfg(test)]
use super::aba::harness::AbaCat;
use super::aba::harness::tree_bones;
use super::aba::model::{Tree, d3};
use super::aba::solver::{Aba, Drive, Pad, Settings};
use super::aba::spatial::Force;
use super::aba::world::Obstacle;
use super::anatomy31::Table;
use super::axial::{self, Axial};
use super::body::{BODY, FRONT, REAR};
use super::control::SegmentState;
use super::getup::{self, DownState, Getup, Phase, Status};
use super::muscle::{Command, Group};
use super::plant::{BoxGround, Plant};
use super::{PHYSICS_HZ, gains, run, scene};
use crate::analysis::metrics::{self, Gait};
use crate::analysis::sheet::clips::{self as draw, Clip, FRAME_H, FRAME_W};
use crate::telemetry::record::{Bones, GroundProbe, Record, Telemetry};

/// Frames per second of clip: a divisor of 100 (GIF delays are centiseconds) and of the physics rate.
pub const FPS: u32 = 20;
/// The most strides a labelled clip shows.
pub const MAX_STRIDES: usize = 4;

pub fn main(args: &[String]) -> Result<(), String> {
    let usage = "usage: catsim --physcat-clips <p-scene> --out <dir>";
    let [name, flag, out] = args else {
        return Err(usage.into());
    };
    if flag != "--out" {
        return Err(usage.into());
    }
    let scene = scene(name);
    let telemetry = run(&scene, gains(), true)
        .telemetry
        .ok_or("the run kept no record")?;
    let out = Path::new(out);
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for (dir, delay) in write(&telemetry, out)? {
        println!("clip {} {delay}", dir.display());
    }
    Ok(())
}

/// Writes the page and every clip's frames under `out`; returns each clip's frame folder and GIF delay.
pub fn write(telemetry: &Telemetry, out: &Path) -> Result<Vec<(PathBuf, u32)>, String> {
    let records: Vec<&Record> = telemetry.records.iter().collect();
    let clips = clips(&records);
    let scene = &telemetry.scene;
    let page = out.join(format!("{scene}-clips.png"));
    draw::write_page(&page, telemetry, &clips)?;
    let every = (telemetry.fixed_hz / FPS as f32).round().max(1.0) as usize;
    let mut dirs = Vec::new();
    for clip in &clips {
        let dir = out.join(format!("{scene}-{}", clip.name));
        // Frames of an earlier, longer run would join this clip's GIF.
        if dir.exists() {
            std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let ff = metrics::footfalls(&clip.records);
        for (n, i) in (0..clip.records.len()).step_by(every).enumerate() {
            let frame = draw::frame(scene, clip, &ff, i, FRAME_W, FRAME_H)?;
            draw::save_frame(&dir.join(format!("{n:04}.png")), &frame)?;
        }
        dirs.push((dir, 100 / FPS));
    }
    Ok(dirs)
}

/// The clips of `records`: per gait label, in order of first appearance, its longest run of strides cut
/// to `MAX_STRIDES`; the whole run when no stride has a label.
pub fn clips<'a>(records: &[&'a Record]) -> Vec<Clip<'a>> {
    let labels = metrics::label_gaits(records);
    let mut gaits: Vec<Gait> = Vec::new();
    for gait in labels.iter().filter_map(|l| l.gait) {
        if !gaits.contains(&gait) {
            gaits.push(gait);
        }
    }
    if gaits.is_empty() {
        return vec![Clip {
            name: "all".into(),
            gait: None,
            records: records.to_vec(),
        }];
    }
    gaits
        .into_iter()
        .filter_map(|gait| {
            let window = metrics::label_windows(records, &labels, gait)
                .into_iter()
                .max_by_key(Vec::len)?;
            let ff = metrics::footfalls(&window);
            let end = ff
                .strides
                .get(MAX_STRIDES - 1)
                .map_or(window.len(), |s| s.i1 + 1);
            Some(Clip {
                name: name(gait).into(),
                gait: Some(gait),
                records: window[..end].to_vec(),
            })
        })
        .collect()
}

fn name(gait: Gait) -> &'static str {
    match gait {
        Gait::Walk => "walk",
        Gait::Trot => "trot",
        Gait::Pace => "pace",
        Gait::HalfBound => "half-bound",
        Gait::Gallop => "gallop",
        Gait::Prowl => "prowl",
    }
}

// Belongs in mod.rs, next to `Live::new`: it sits here only while physcat-aba-retune and the gait work own
// mod.rs, and moves there once the retune lands. Then `Live::new`, and the game's avian fallback that is its
// only caller (`physview`'s `--physcat-engine avian`, avian on its own flat ground), can go.
impl super::Live {
    /// `Live::new` on the reduced-coordinate solver, on `layout`: the 18-body cat on the game level's
    /// colliders. The returned `NextLevel` swaps the solver's obstacles for another list before its next
    /// step, so the game can give it only the colliders near the cat.
    #[cfg(test)]
    pub fn on(gains: super::Gains, layout: &super::plant::Layout) -> (Self, NextLevel) {
        let scene = super::Scene {
            name: "live",
            seconds: f32::INFINITY,
            perturbations: Vec::new(),
            speed: Vec::new(),
            yaw: 0.0,
        };
        // The harness spawns as `spawn` does; its plant is then replaced by the same cat behind a swap.
        let bare = super::plant::Layout {
            boxes: Vec::new(),
            ..layout.clone()
        };
        let mut harness = super::Harness::new(
            super::plant::Engine::Aba,
            &scene,
            gains,
            super::DROP_M,
            &bare,
            false,
        );
        let st = super::standing(scene.yaw, super::DROP_M, layout.floor, layout.offset);
        let next = NextLevel::default();
        harness.plant = Box::new(Swapped {
            cat: AbaCat::cat(
                Settings::default(),
                st.pose[super::REAR],
                &st.angles,
                layout.boxes.clone(),
            ),
            next: next.clone(),
        });
        (Self(harness), next)
    }

    /// `Live::on` on the 31-body cat (`Tree::anatomy31`), with cached `HillCaps`, compliant paw pads
    /// (`Pad::cat`), the `NextLevel` cull swap, and `physcat::getup` hand-off.
    pub fn on31(
        gains: super::Gains,
        layout: &super::plant::Layout,
    ) -> (Self, NextLevel, GetupHandle) {
        let scene = super::Scene {
            name: "live",
            seconds: f32::INFINITY,
            perturbations: Vec::new(),
            speed: Vec::new(),
            yaw: 0.0,
        };
        let (live, next, report) = Self::on31_scene(gains, layout, &scene, None);
        (live, next, report)
    }

    /// `Live::on31` running `scene`'s perturbations (its intent is `Live::step`'s), its axial hinges logged
    /// to `axial_log`.
    pub(crate) fn on31_scene(
        gains: super::Gains,
        layout: &super::plant::Layout,
        scene: &super::Scene,
        axial_log: Option<axial::Log>,
    ) -> (Self, NextLevel, GetupHandle) {
        let bare = super::plant::Layout {
            boxes: Vec::new(),
            ..layout.clone()
        };
        let mut harness = super::Harness::new(
            super::plant::Engine::Aba,
            scene,
            gains,
            super::DROP_M,
            &bare,
            false,
        );
        let st = super::standing(scene.yaw, super::DROP_M, layout.floor, layout.offset);
        let next = NextLevel::default();
        let report = GetupHandle::default();
        harness.getup = Some(report.clone());
        harness.plant = Box::new(AbaCat31::new(
            Settings {
                pad: Some(Pad::cat()),
                caps: Caps::Hill,
                ..Settings::default()
            },
            st.pose[REAR],
            &st.angles,
            layout.boxes.clone(),
            next.clone(),
            Some(report.clone()),
            axial_log,
        ));
        (Self(harness), next, report)
    }

    /// The learned walk on the level (`learn::walk::LearnedCat`): the policy drives the 31-body cat, the
    /// player's intent is its asked speed and heading.
    pub fn learned(
        policy: super::learn::walk::Policy,
        layout: &super::plant::Layout,
    ) -> Result<(Self, NextLevel), String> {
        let scene = super::Scene {
            name: "live",
            seconds: f32::INFINITY,
            perturbations: Vec::new(),
            speed: Vec::new(),
            yaw: 0.0,
        };
        let bare = super::plant::Layout {
            boxes: Vec::new(),
            ..layout.clone()
        };
        let mut harness = super::Harness::new(
            super::plant::Engine::Aba,
            &scene,
            super::gains(),
            super::DROP_M,
            &bare,
            false,
        );
        let next = NextLevel::default();
        harness.plant = Box::new(super::learn::walk::LearnedCat::new(
            policy,
            layout.floor,
            layout.boxes.clone(),
            next.clone(),
        )?);
        Ok((Self(harness), next))
    }

    /// Test-only `Live::on31` initialized to an explicit `Aba` state (e.g. a seeded fallen pose from
    /// `getup::scenes`) so scene-vs-`Live` parity tests run the exact same starting state through the
    /// live game's `Harness` + `AbaCat31` + `Getup` stack.
    #[cfg(test)]
    pub(crate) fn on31_from_aba(gains: super::Gains, aba: Aba) -> (Self, GetupHandle) {
        let layout = super::plant::Layout {
            floor: 0.0,
            offset: Vec3::ZERO,
            boxes: aba.obstacles.clone(),
        };
        let scene = super::Scene {
            name: "live-parity",
            seconds: f32::INFINITY,
            perturbations: Vec::new(),
            speed: Vec::new(),
            yaw: 0.0,
        };
        let bare = super::plant::Layout {
            boxes: Vec::new(),
            ..layout.clone()
        };
        let mut harness = super::Harness::new(
            super::plant::Engine::Aba,
            &scene,
            gains,
            super::DROP_M,
            &bare,
            false,
        );
        let st = super::standing(scene.yaw, super::DROP_M, layout.floor, layout.offset);
        let next = NextLevel::default();
        let report = GetupHandle::default();
        let mut cat = AbaCat31::new(
            aba.settings,
            st.pose[REAR],
            &st.angles,
            aba.obstacles.clone(),
            next,
            Some(report.clone()),
            None,
        );
        cat.aba = aba;
        harness.getup = Some(report.clone());
        harness.plant = Box::new(cat);
        (Self(harness), report)
    }

    /// A pure torque impulse (N·m·s, body world) applied across the trunk over the next physics step,
    /// through the plant's external-force path.
    pub fn torque_impulse(&mut self, impulse: Vec3) {
        self.0.plant.torque_impulse(&[REAR, FRONT], impulse);
    }

    /// The skeleton's bone transforms in body world space when the plant has more links than `BODY`.
    pub fn bones(&mut self) -> Option<Bones> {
        self.0.plant.bones()
    }
}

/// Snapshot of get-up's state for game logging and scene measurements.
#[derive(Debug, Clone, Copy)]
pub struct GetupReport {
    pub active: bool,
    pub phase: Phase,
    pub standing: bool,
    pub down: Option<DownState>,
    pub engaged_count: u32,
    pub handed_off_count: u32,
    pub solver_rows: usize,
}

impl Default for GetupReport {
    fn default() -> Self {
        Self {
            active: false,
            phase: Phase::Standing,
            standing: false,
            down: None,
            engaged_count: 0,
            handed_off_count: 0,
            solver_rows: 0,
        }
    }
}

/// Shared handle to a `Live::on31` body's latest `GetupReport`.
#[derive(Clone, Default)]
pub struct GetupHandle(Rc<RefCell<GetupReport>>);

impl GetupHandle {
    pub fn get(&self) -> GetupReport {
        *self.0.borrow()
    }
}

/// Cached Hill muscle cap model for `Tree::anatomy31()` so spawning doesn't rebuild bilinear tables.
fn hill_caps31(tree: &Tree) -> Arc<dyn CapModel> {
    static CAPS: OnceLock<Arc<dyn CapModel>> = OnceLock::new();
    Arc::clone(CAPS.get_or_init(|| Arc::new(HillCaps::new(tree))))
}

/// Duration over which a `torque_impulse` is spread across `aba.applied`, s (smooth enough to tip the
/// cat cleanly onto its side or back without shocking individual spine/limb joints).
const TORQUE_PULSE_STEPS: u32 = 29; // ~0.12 s at 240 Hz

/// The 31-body cat (`Tree::anatomy31`) behind the 18-segment `Plant` seam, with `NextLevel` obstacle
/// swapping and optional `physcat::getup` hand-off. Limb segments map 1-to-1 by name; `REAR` maps to
/// `pelvis` and `FRONT` to `thorax_2` (where the forelimbs attach), offset-corrected to `BODY`'s trunk
/// origins. `control::Controller` drives the limbs; its one axial command (`FRONT`, the 18-body cat's
/// lumbar pitch) goes to `axial::Axial`, which drives the 42 spine, neck, head and tail hinges.
pub(crate) struct AbaCat31 {
    aba: Aba,
    body_to_link: Vec<usize>,
    rear_offset: DVec3,
    front_offset: DVec3,
    rear_lump: Vec<(usize, f64)>,
    front_lump: Vec<(usize, f64)>,
    trunk_core: Vec<(usize, f64)>,
    limb_groups: Vec<Option<Group>>,
    axial: Axial,
    weight: f64,
    next: NextLevel,
    pending_torque: Vec<(usize, DVec3, u32)>,
    getup: Option<Getup>,
    getup_active: bool,
    report: Option<GetupHandle>,
}

impl AbaCat31 {
    pub(crate) fn new(
        settings: Settings,
        root: (Vec3, bevy::prelude::Quat),
        angles18: &[f32],
        obstacles: Vec<Obstacle>,
        next: NextLevel,
        report: Option<GetupHandle>,
        axial_log: Option<axial::Log>,
    ) -> Self {
        let tree = Tree::anatomy31();
        let caps = hill_caps31(&tree);
        let body = &*BODY;
        let pelvis = tree.index("pelvis").expect("pelvis");
        let thorax = tree.index("thorax_2").expect("thorax_2");
        let mut body_to_link = vec![0usize; body.segments.len()];
        body_to_link[REAR] = pelvis;
        body_to_link[FRONT] = thorax;
        let mut limb_groups = vec![None; tree.links.len()];
        let mut angles = vec![0.0f64; tree.links.len()];
        for (seg, s) in body.segments.iter().enumerate().skip(2) {
            let link = tree
                .index(s.name)
                .unwrap_or_else(|| panic!("no anatomy31 link {}", s.name));
            body_to_link[seg] = link;
            limb_groups[link] = s.hinge.map(|h| h.group);
            angles[link] = f64::from(angles18[seg]);
        }
        let table = Table::get();
        let lump_of = |key: &str| -> Vec<(usize, f64)> {
            let ids = &table.lumps[key];
            let links: Vec<(usize, f64)> = ids
                .iter()
                .map(|&id| {
                    let link = tree
                        .index(&table.segments[id].id)
                        .unwrap_or_else(|| panic!("no lump link {}", table.segments[id].id));
                    (link, tree.links[link].mass)
                })
                .collect();
            let total: f64 = links.iter().map(|(_, m)| *m).sum();
            links.into_iter().map(|(l, m)| (l, m / total)).collect()
        };
        let rear_lump = lump_of("rear");
        let front_lump = lump_of("front");
        let core_links: Vec<(usize, f64)> = [
            "pelvis", "lumbar_1", "lumbar_2", "lumbar_3", "thorax_1", "thorax_2",
        ]
        .iter()
        .map(|name| {
            let link = tree
                .index(name)
                .unwrap_or_else(|| panic!("no core link {name}"));
            (link, tree.links[link].mass)
        })
        .collect();
        let core_mass: f64 = core_links.iter().map(|(_, m)| *m).sum();
        let trunk_core: Vec<(usize, f64)> = core_links
            .into_iter()
            .map(|(l, m)| (l, m / core_mass))
            .collect();
        let rear_offset = d3(body.segments[REAR].origin) - tree.links[pelvis].origin;
        let front_offset = d3(body.segments[FRONT].origin) - tree.links[thorax].origin;
        let weight = tree.links.iter().map(|l| l.mass).sum::<f64>() * settings.gravity;
        let mut aba = Aba::new(
            tree,
            settings,
            d3(root.0),
            root.1.as_dquat().normalize(),
            &angles,
        );
        aba.caps = caps;
        aba.obstacles = obstacles;
        let axial = Axial::new(&mut aba, axial_log);
        let getup = report.as_ref().map(|_| {
            let mut standing_ref = aba.clone();
            Getup::new(&aba, &mut standing_ref, getup::Tuning::default())
        });
        Self {
            aba,
            body_to_link,
            rear_offset,
            front_offset,
            rear_lump,
            front_lump,
            trunk_core,
            limb_groups,
            axial,
            weight,
            next,
            pending_torque: Vec::new(),
            getup,
            getup_active: false,
            report,
        }
    }

    fn update_report(&mut self) {
        let (Some(getup), Some(handle)) = (self.getup.as_ref(), self.report.as_ref()) else {
            return;
        };
        let states = self.aba.states();
        let down = getup.sense_down(&self.aba, &states);
        let standing = getup.is_standing(&self.aba, &states);
        let mut r = handle.0.borrow_mut();
        r.active = self.getup_active;
        r.phase = if self.getup_active {
            getup.phase()
        } else {
            Phase::Standing
        };
        r.standing = standing;
        r.down = Some(down);
        r.solver_rows = self.aba.rows;
    }
}

impl Plant for AbaCat31 {
    fn states(&mut self) -> Vec<SegmentState> {
        let st = self.aba.states();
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

    fn drive(&mut self, commands: &[Option<Command>]) {
        if let Some(getup) = self.getup.as_mut() {
            if !self.getup_active && getup.is_down(&mut self.aba) {
                getup.engage(&mut self.aba);
                self.getup_active = true;
                if let Some(handle) = self.report.as_ref() {
                    handle.0.borrow_mut().engaged_count += 1;
                }
            }
            if self.getup_active {
                let status = getup.step(&mut self.aba, 1.0 / PHYSICS_HZ);
                if status == Status::HandOffToStance {
                    self.getup_active = false;
                    if let Some(handle) = self.report.as_ref() {
                        handle.0.borrow_mut().handed_off_count += 1;
                    }
                }
                self.axial.pause();
                self.update_report();
                return;
            }
        }
        for (seg, cmd) in commands.iter().enumerate().skip(2) {
            let link = self.body_to_link[seg];
            self.aba.drives[link] = match cmd {
                Some(c) => Drive::Law {
                    k: f64::from(c.k),
                    c: f64::from(c.c),
                    theta_eq: f64::from(c.theta_eq),
                    group: self.limb_groups[link],
                },
                None => Drive::Free,
            };
        }
        self.axial.drive(&mut self.aba, commands[FRONT]);
        self.update_report();
    }

    fn push(&mut self, bodies: &[usize], dv: Vec3) {
        let mut links = Vec::new();
        for &b in bodies {
            match b {
                REAR => links.extend(self.rear_lump.iter().map(|&(l, _)| l)),
                FRONT => links.extend(self.front_lump.iter().map(|&(l, _)| l)),
                other => links.push(self.body_to_link[other]),
            }
        }
        self.aba.push(&links, d3(dv));
    }

    fn torque_impulse(&mut self, bodies: &[usize], impulse: Vec3) {
        let tau = d3(impulse) * (PHYSICS_HZ / f64::from(TORQUE_PULSE_STEPS));
        if bodies.contains(&REAR) && bodies.contains(&FRONT) {
            for &(link, share) in &self.trunk_core {
                self.pending_torque
                    .push((link, tau * share, TORQUE_PULSE_STEPS));
            }
            return;
        }
        let mut links = Vec::new();
        for &b in bodies {
            match b {
                REAR => links.extend(self.rear_lump.iter().map(|&(l, _)| l)),
                FRONT => links.extend(self.front_lump.iter().map(|&(l, _)| l)),
                other => links.push(self.body_to_link[other]),
            }
        }
        let total_mass: f64 = links.iter().map(|&l| self.aba.tree.links[l].mass).sum();
        if total_mass <= 0.0 {
            return;
        }
        for link in links {
            let share = self.aba.tree.links[link].mass / total_mass;
            self.pending_torque
                .push((link, tau * share, TORQUE_PULSE_STEPS));
        }
    }

    fn set_force(&mut self, body: usize, force: Vec3) {
        let st = self.aba.states();
        let f = d3(force);
        let apply = |aba: &mut Aba, lump: &[(usize, f64)]| {
            for &(link, share) in lump {
                let (at, rot, ..) = st[link];
                let l = &aba.tree.links[link];
                aba.applied[link] = Force::at(at + rot * (l.com - l.origin), f * share);
            }
        };
        match body {
            REAR => apply(&mut self.aba, &self.rear_lump),
            FRONT => apply(&mut self.aba, &self.front_lump),
            other => {
                let link = self.body_to_link[other];
                let (at, rot, ..) = st[link];
                let l = &self.aba.tree.links[link];
                self.aba.applied[link] = Force::at(at + rot * (l.com - l.origin), f);
            }
        }
    }

    fn bones(&mut self) -> Option<Bones> {
        Some(tree_bones(&mut self.aba).0)
    }

    fn set_platform_velocity(&mut self, v: Vec3) {
        if let Some(platform) = self.aba.obstacles.first_mut() {
            platform.vel = d3(v);
        }
    }

    fn step(&mut self) {
        if let Some(obstacles) = self.next.0.borrow_mut().take() {
            self.aba.obstacles = obstacles;
        }
        for entry in &mut self.pending_torque {
            self.aba.applied[entry.0].n += entry.1;
            entry.2 -= 1;
        }
        self.pending_torque.retain(|entry| entry.2 > 0);
        self.aba.step(1.0 / PHYSICS_HZ);
        if let Some(platform) = self.aba.obstacles.first_mut() {
            platform.at += platform.vel / PHYSICS_HZ;
        }
    }

    fn paws(&self) -> ([f32; 4], [Vec3; 4]) {
        let f = self.aba.paw_forces;
        (
            std::array::from_fn(|leg| (f[leg].y.max(0.0) / self.weight) as f32),
            f.map(|f| f.as_vec3()),
        )
    }

    fn ground(&mut self, f: &mut dyn FnMut(&dyn GroundProbe)) {
        f(&BoxGround(&self.aba.obstacles));
    }

    fn max_penetration(&self) -> Option<f32> {
        Some(self.aba.max_penetration as f32)
    }
}

/// An obstacle list waiting to replace a `Live::on` body's, before its next step.
#[derive(Clone, Default)]
pub struct NextLevel(Rc<RefCell<Option<Vec<Obstacle>>>>);

impl NextLevel {
    pub fn take(&self) -> Option<Vec<Obstacle>> {
        self.0.borrow_mut().take()
    }

    pub fn set(&self, obstacles: Vec<Obstacle>) {
        *self.0.borrow_mut() = Some(obstacles);
    }
}

/// The ABA's cat, its obstacles swapped by a `NextLevel`.
#[cfg(test)]
struct Swapped {
    cat: AbaCat,
    next: NextLevel,
}

#[cfg(test)]
impl Plant for Swapped {
    fn states(&mut self) -> Vec<SegmentState> {
        self.cat.states()
    }
    fn drive(&mut self, commands: &[Option<Command>]) {
        self.cat.drive(commands);
    }
    fn push(&mut self, bodies: &[usize], dv: Vec3) {
        self.cat.push(bodies, dv);
    }
    fn set_force(&mut self, body: usize, force: Vec3) {
        self.cat.set_force(body, force);
    }
    fn set_platform_velocity(&mut self, v: Vec3) {
        self.cat.set_platform_velocity(v);
    }
    fn step(&mut self) {
        if let Some(obstacles) = self.next.0.borrow_mut().take() {
            self.cat.aba.obstacles = obstacles;
        }
        self.cat.step();
    }
    fn paws(&self) -> ([f32; 4], [Vec3; 4]) {
        self.cat.paws()
    }
    fn ground(&mut self, f: &mut dyn FnMut(&dyn GroundProbe)) {
        self.cat.ground(f);
    }
    fn max_penetration(&self) -> Option<f32> {
        self.cat.max_penetration()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physcat::Scene;

    /// A short standing run draws its page and one clip of the whole run, every frame `FRAME_W` ×
    /// `FRAME_H`, `FPS` a second.
    #[test]
    fn clips_render() {
        let scene = Scene {
            name: "p-stand",
            seconds: 1.0,
            perturbations: Vec::new(),
            speed: Vec::new(),
            yaw: 0.0,
        };
        let telemetry = run(&scene, gains(), true).telemetry.expect("record");
        let out = std::env::temp_dir().join(format!("catsim-clips-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).expect("out");
        let dirs = write(&telemetry, &out).expect("clips");
        // The run's scene name: `p-stand`, with `-aba` on the ABA.
        let name = telemetry.scene.clone();
        let page = draw::png_size(&out.join(format!("{name}-clips.png"))).expect("page");
        assert!(page.0 > FRAME_W && page.1 > 0, "{page:?}");
        assert_eq!(dirs.len(), 1, "{dirs:?}");
        let (dir, delay) = &dirs[0];
        assert!(dir.ends_with(format!("{name}-all")), "{dir:?}");
        assert_eq!(*delay, 5);
        let frames = std::fs::read_dir(dir).expect("frames").count();
        assert_eq!(frames, FPS as usize, "one second of frames");
        let first = draw::png_size(&dir.join("0000.png")).expect("frame");
        assert_eq!(first, (FRAME_W, FRAME_H));
        std::fs::remove_dir_all(&out).expect("clean up");
    }

    /// `Live::on31` stands cleanly on the 31-body tree, exposes `tree_bones`, and engages `Getup`
    /// when tipped by `torque_impulse`.
    #[test]
    fn live31_stands_tips_and_engages_getup() {
        use crate::cat::skeleton::BONES;
        use crate::physcat::Live;
        use crate::physcat::control::Intent;
        use crate::physcat::plant::Layout;

        let (mut live, _next, getup) = Live::on31(gains(), &Layout::default());
        for _ in 0..(0.6 * PHYSICS_HZ) as usize {
            live.step(Intent::default());
        }
        assert!(live.fell_at().is_none(), "fell while standing");
        let r = getup.get();
        assert_eq!(r.engaged_count, 0, "getup engaged during quiet stand");
        let bones = live.bones().expect("31-body bones");
        assert_eq!(bones.world.len(), BONES.len());

        // A roll torque impulse tips the cat over and engages get-up through its down detector.
        live.torque_impulse(Vec3::Z * 0.62);
        for _ in 0..(1.2 * PHYSICS_HZ) as usize {
            live.step(Intent::default());
        }
        let r = getup.get();
        assert!(
            r.engaged_count >= 1,
            "getup did not engage after tip: {r:?}"
        );
    }
}
