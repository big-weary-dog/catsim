//! Courses: one RON file per course in `assets/courses/<stem>.ron` (a `CourseFile`), loaded one at a time.
//!
//! A box is written as its centre x, underside y and centre z (`BlockDef::at`) plus its size, in metres;
//! marks are flat floor stripes with no collision. Every course follows these rules, which the tests below
//! check for every file:
//!
//! - the area within 2 m of `start` (a square of side 4 m around it, on x and z) stays clear of boxes;
//! - every box sits on or above y = 0 and inside the ground slab (|x|, |z| < 59 m);
//! - no two boxes overlap;
//! - ids, where given, are unique.

use std::path::{Path, PathBuf};

use bevy::asset::io::file::FileAssetReader;
use bevy::prelude::*;
use serde::Deserialize;

/// Half the side of the ground slab (its top face is at y = 0).
pub const GROUND_HALF: f32 = 60.0;
/// Thickness of the ground slab.
pub const GROUND_THICKNESS: f32 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Tone {
    Main,
    Accent,
}

/// Where the cat starts on a course: `heading` is radians about +Y, 0 facing -Z, positive turning left.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Start {
    pub at: Vec3,
    pub heading: f32,
}

/// A box as written in a course file.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct BlockDef {
    /// A short name for the boxes routes refer to.
    #[serde(default)]
    pub id: Option<String>,
    /// Centre x, underside y, centre z.
    pub at: Vec3,
    pub size: Vec3,
    pub tone: Tone,
}

/// A flat floor stripe: centre `(x, z)`, size `(w, d)` and its colour (sRGB).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct MarkDef {
    pub at: Vec2,
    pub size: Vec2,
    pub tint: (f32, f32, f32),
}

/// One course file.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CourseFile {
    pub name: String,
    pub start: Start,
    pub blocks: Vec<BlockDef>,
    #[serde(default)]
    pub marks: Vec<MarkDef>,
    /// Ids of the boxes along the course's route, in order, from the ground at `start`; the reach check
    /// (`reach.rs`) proves the cat can follow it.
    #[serde(default)]
    pub route: Vec<String>,
}

/// A box at runtime: centre and size.
#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub center: Vec3,
    pub size: Vec3,
    pub tone: Tone,
}

impl Block {
    #[cfg(test)]
    pub fn min(&self) -> Vec3 {
        self.center - self.size / 2.0
    }

    #[cfg(test)]
    pub fn max(&self) -> Vec3 {
        self.center + self.size / 2.0
    }
}

impl BlockDef {
    pub fn block(&self) -> Block {
        Block {
            center: Vec3::new(self.at.x, self.at.y + self.size.y / 2.0, self.at.z),
            size: self.size,
            tone: self.tone,
        }
    }
}

/// Where course files live: `assets/courses` under Bevy's asset root.
pub fn courses_dir() -> PathBuf {
    FileAssetReader::get_base_path()
        .join("assets")
        .join("courses")
}

/// Reads and parses one course file.
pub(crate) fn load_course(path: &Path) -> Result<CourseFile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    ron::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The stems of the `.ron` files in `dir`, sorted.
#[allow(dead_code, reason = "used by the course picker")]
pub(crate) fn list_courses(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut stems: Vec<String> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "ron"))
        .filter_map(|p| p.file_stem()?.to_str().map(String::from))
        .collect();
    stems.sort();
    stems
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;
    /// Half the side of the square of open ground around the start that no box may touch.
    const START_CLEAR_HALF: f32 = 2.0;
    /// How far from the centre a box may reach, so it stays on the ground slab.
    const SLAB_LIMIT: f32 = 59.0;

    fn dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/courses")
    }

    /// Every course file, by stem.
    fn courses() -> Vec<(String, CourseFile)> {
        let stems = list_courses(&dir());
        assert!(stems.contains(&"home".to_string()), "no home course");
        stems
            .into_iter()
            .map(|stem| {
                let course = load_course(&dir().join(format!("{stem}.ron")))
                    .unwrap_or_else(|e| panic!("{e}"));
                (stem, course)
            })
            .collect()
    }

    fn label(def: &BlockDef, i: usize) -> String {
        def.id.clone().unwrap_or_else(|| format!("box {i}"))
    }

    #[test]
    fn every_course_parses_with_unique_ids() {
        for (stem, course) in courses() {
            let mut ids: Vec<&str> = course
                .blocks
                .iter()
                .filter_map(|b| b.id.as_deref())
                .collect();
            ids.sort_unstable();
            if let Some(w) = ids.windows(2).find(|w| w[0] == w[1]) {
                panic!("{stem}: id `{}` is used twice", w[0]);
            }
        }
    }

    #[test]
    fn no_boxes_overlap() {
        for (stem, course) in courses() {
            let blocks: Vec<Block> = course.blocks.iter().map(BlockDef::block).collect();
            for (i, a) in blocks.iter().enumerate() {
                let na = label(&course.blocks[i], i);
                assert!(a.min().y >= -EPS, "{stem}: {na} is below the ground");
                assert!(
                    a.min().x > -SLAB_LIMIT
                        && a.max().x < SLAB_LIMIT
                        && a.min().z > -SLAB_LIMIT
                        && a.max().z < SLAB_LIMIT,
                    "{stem}: {na} is off the slab"
                );
                for (j, b) in blocks.iter().enumerate().skip(i + 1) {
                    let overlap = (a.min() + Vec3::splat(EPS)).cmplt(b.max()).all()
                        && (b.min() + Vec3::splat(EPS)).cmplt(a.max()).all();
                    let nb = label(&course.blocks[j], j);
                    assert!(!overlap, "{stem}: {na} and {nb} overlap");
                }
            }
        }
    }

    #[test]
    fn spawn_is_clear() {
        for (stem, course) in courses() {
            let at = course.start.at;
            for (i, def) in course.blocks.iter().enumerate() {
                let b = def.block();
                let hit = b.min().x < at.x + START_CLEAR_HALF
                    && b.max().x > at.x - START_CLEAR_HALF
                    && b.min().z < at.z + START_CLEAR_HALF
                    && b.max().z > at.z - START_CLEAR_HALF;
                assert!(
                    !hit,
                    "{stem}: {} is within the start clearing",
                    label(def, i)
                );
            }
        }
    }
}
