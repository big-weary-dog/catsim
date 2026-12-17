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

use bevy::prelude::Vec3;

use super::aba::harness::AbaCat;
use super::aba::solver::Settings;
use super::aba::world::Obstacle;
use super::control::SegmentState;
use super::muscle::Command;
use super::plant::Plant;
use super::{gains, run, scene};
use crate::analysis::metrics::{self, Gait};
use crate::analysis::sheet::clips::{self as draw, Clip, FRAME_H, FRAME_W};
use crate::telemetry::record::{GroundProbe, Record, Telemetry};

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
    /// `Live::new` on the reduced-coordinate solver, on `layout`: the game's physcat body on the game level's
    /// colliders. The returned `NextLevel` swaps the solver's obstacles for another list before its next
    /// step, so the game can give it only the colliders near the cat.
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
}

/// An obstacle list waiting to replace a `Live::on` body's, before its next step.
#[derive(Clone, Default)]
pub struct NextLevel(Rc<RefCell<Option<Vec<Obstacle>>>>);

impl NextLevel {
    pub fn set(&self, obstacles: Vec<Obstacle>) {
        *self.0.borrow_mut() = Some(obstacles);
    }
}

/// The ABA's cat, its obstacles swapped by a `NextLevel`.
struct Swapped {
    cat: AbaCat,
    next: NextLevel,
}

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
}
