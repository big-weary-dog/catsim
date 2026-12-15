//! Layout data for the course: every box as a centre and size, in metres. Retune here.
//!
//! The cat starts at `CAT_SPAWN` facing -Z. Routes run away from it: a staircase straight ahead (-Z) that
//! leads to towers and a beam, gap-jump platforms to the left (-X), a ledge run to the right (+X), and
//! a few low obstacles on open ground nearby.

use bevy::prelude::*;

/// Half the side of the ground slab (its top face is at y = 0).
pub const GROUND_HALF: f32 = 60.0;
/// Thickness of the ground slab.
pub const GROUND_THICKNESS: f32 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Main,
    Accent,
}

#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub center: Vec3,
    pub size: Vec3,
    pub tone: Tone,
}

#[cfg(test)]
impl Block {
    pub fn min(&self) -> Vec3 {
        self.center - self.size / 2.0
    }

    pub fn max(&self) -> Vec3 {
        self.center + self.size / 2.0
    }
}

/// A box standing on the ground: centre `(x, z)`, size `(w, h, d)`.
const fn ground(x: f32, z: f32, w: f32, h: f32, d: f32, tone: Tone) -> Block {
    Block {
        center: Vec3::new(x, h / 2.0, z),
        size: Vec3::new(w, h, d),
        tone,
    }
}

/// A raised box (a beam, say) whose underside is at height `y0`.
const fn raised(x: f32, y0: f32, z: f32, w: f32, h: f32, d: f32, tone: Tone) -> Block {
    Block {
        center: Vec3::new(x, y0 + h / 2.0, z),
        size: Vec3::new(w, h, d),
        tone,
    }
}

use Tone::{Accent, Main};

pub const COURSE: &[Block] = &[
    // Low obstacles on open ground near the spawn.
    ground(4.0, 2.0, 1.0, 0.3, 1.0, Main),
    ground(-4.5, 3.0, 1.5, 0.45, 1.5, Main),
    ground(3.5, -1.0, 1.0, 0.25, 1.0, Accent),
    // Staircase ahead, steps of 0.3 m.
    ground(0.0, -4.0, 2.0, 0.3, 1.0, Main),
    ground(0.0, -5.2, 2.0, 0.6, 1.2, Main),
    ground(0.0, -6.6, 2.0, 0.9, 1.2, Main),
    ground(0.0, -8.2, 2.0, 1.2, 1.4, Main),
    ground(0.0, -10.2, 2.0, 1.5, 1.4, Accent),
    // Side step up to a higher platform, then the tower.
    ground(2.5, -11.5, 1.5, 2.2, 1.5, Main),
    ground(0.0, -14.0, 3.0, 3.0, 3.0, Main),
    // Beam from the tower to a tall tower.
    raised(0.0, 2.8, -18.5, 0.4, 0.2, 6.0, Accent),
    ground(0.0, -23.0, 3.0, 4.5, 3.0, Main),
    // Gap jumps to the left: gaps of 1.0, 1.5 and 0.5 m.
    ground(-6.0, -3.0, 2.0, 0.6, 2.0, Main),
    ground(-6.0, -6.0, 2.0, 0.6, 2.0, Main),
    ground(-6.0, -9.5, 2.0, 0.8, 2.0, Accent),
    raised(-6.0, 1.0, -14.0, 0.4, 0.2, 6.0, Main),
    ground(-6.0, -19.0, 3.0, 1.4, 3.0, Main),
    // Ledge run to the right, climbing from 1.0 to 2.6 m.
    ground(8.0, -4.0, 6.0, 1.0, 1.5, Main),
    ground(8.0, -7.5, 6.0, 1.5, 1.5, Accent),
    ground(8.0, -11.0, 6.0, 2.0, 1.5, Main),
    ground(8.0, -14.0, 3.0, 2.6, 2.0, Main),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cat::CAT_SPAWN;

    const EPS: f32 = 1e-4;
    /// Half the side of the square of open ground around the spawn that no box may touch.
    const SPAWN_CLEAR_HALF: f32 = 2.0;

    #[test]
    fn no_boxes_overlap() {
        for (i, a) in COURSE.iter().enumerate() {
            assert!(a.min().y >= 0.0, "box {i} is below the ground");
            for (j, b) in COURSE.iter().enumerate().skip(i + 1) {
                let overlap = (a.min() + Vec3::splat(EPS)).cmplt(b.max()).all()
                    && (b.min() + Vec3::splat(EPS)).cmplt(a.max()).all();
                assert!(!overlap, "boxes {i} and {j} overlap");
            }
        }
    }

    #[test]
    fn spawn_is_clear() {
        for (i, b) in COURSE.iter().enumerate() {
            let hit = b.min().x < CAT_SPAWN.x + SPAWN_CLEAR_HALF
                && b.max().x > CAT_SPAWN.x - SPAWN_CLEAR_HALF
                && b.min().z < CAT_SPAWN.z + SPAWN_CLEAR_HALF
                && b.max().z > CAT_SPAWN.z - SPAWN_CLEAR_HALF;
            assert!(!hit, "box {i} is within the spawn clearing");
        }
    }
}
