//! The test playground: boxes, ledges and gaps laid out to exercise every move, south (+Z) of the spawn.
//!
//! Sizes follow docs/design/cat-motion.md: the cat is 0.25 m tall and reaches ledges up to about 1.25 m.
//! Rows run along X, each at its own Z, so "row C, box 4" names one thing. Every item has a tally of
//! tinted floor stripes in front of it (one stripe for box 1, four for box 4), and each row has its own
//! tint. Layout data is `const`-style and unit-tested; retune it here.

use avian3d::prelude::*;
use bevy::prelude::*;

use crate::shots::{AddShotScene, Step};

/// Which row an item belongs to; sets the tint of its floor stripes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Row {
    /// A: long straight, with a mark every 5 m.
    Straight,
    /// B: boxes of rising height to find jump and climb limits.
    Heights,
    /// C: platforms with growing gaps.
    Gaps,
    /// D: low boxes to vault.
    Vault,
    /// E: tall walls with ledges.
    Walls,
    /// F: towers to drop from, with landing pads and stairs up.
    Drops,
    /// G: the narrow beam.
    Beam,
}

impl Row {
    fn letter(self) -> char {
        match self {
            Row::Straight => 'A',
            Row::Heights => 'B',
            Row::Gaps => 'C',
            Row::Vault => 'D',
            Row::Walls => 'E',
            Row::Drops => 'F',
            Row::Beam => 'G',
        }
    }

    fn tint(self) -> Color {
        match self {
            Row::Straight => Color::srgb(0.72, 0.80, 0.92),
            Row::Heights => Color::srgb(0.92, 0.76, 0.72),
            Row::Gaps => Color::srgb(0.74, 0.88, 0.76),
            Row::Vault => Color::srgb(0.92, 0.86, 0.70),
            Row::Walls => Color::srgb(0.84, 0.76, 0.92),
            Row::Drops => Color::srgb(0.70, 0.88, 0.88),
            Row::Beam => Color::srgb(0.92, 0.74, 0.84),
        }
    }
}

/// A solid box: centre and size in metres.
#[derive(Debug, Clone, Copy)]
struct Solid {
    center: Vec3,
    size: Vec3,
}

impl Solid {
    /// A box standing on the ground at `(x, z)`, size `(w, h, d)`.
    fn ground(x: f32, z: f32, w: f32, h: f32, d: f32) -> Self {
        Self::raised(x, 0.0, z, w, h, d)
    }

    /// A box whose underside is at `y0`.
    fn raised(x: f32, y0: f32, z: f32, w: f32, h: f32, d: f32) -> Self {
        Self {
            center: Vec3::new(x, y0 + h / 2.0, z),
            size: Vec3::new(w, h, d),
        }
    }

    #[cfg(test)]
    fn min(&self) -> Vec3 {
        self.center - self.size / 2.0
    }

    #[cfg(test)]
    fn max(&self) -> Vec3 {
        self.center + self.size / 2.0
    }
}

/// A numbered item: its collider boxes and the floor point where its tally stripes start.
struct Item {
    row: Row,
    number: usize,
    solids: Vec<Solid>,
    /// Centre of the tally on the floor, in front of the item (towards the spawn side, -Z).
    tally_at: Vec2,
}

/// Floor decoration with no collision: centre `(x, z)`, size `(w, d)`.
struct Mark {
    row: Row,
    center: Vec2,
    size: Vec2,
}

const Z_STRAIGHT: f32 = 10.0;
const Z_HEIGHTS: f32 = 17.0;
const Z_GAPS: f32 = 23.0;
const Z_VAULT: f32 = 29.0;
const Z_WALLS: f32 = 35.0;
const Z_DROPS: f32 = 44.0;
const X_BEAM: f32 = 26.0;

/// Heights of the row-B boxes, in metres.
const BOX_HEIGHTS: [f32; 6] = [0.2, 0.4, 0.6, 0.9, 1.2, 1.5];
/// Gaps between row-C platforms, in metres.
const GAPS: [f32; 5] = [0.5, 1.0, 1.5, 2.0, 2.5];
/// Heights of the row-D vault boxes.
const VAULT_HEIGHTS: [f32; 4] = [0.3, 0.45, 0.6, 0.8];
/// Heights of the row-E walls.
const WALL_HEIGHTS: [f32; 4] = [1.2, 2.0, 3.0, 4.5];
/// Drop heights of the row-F towers.
const DROPS: [f32; 4] = [1.0, 2.0, 4.0, 8.0];

fn items() -> Vec<Item> {
    let mut items = Vec::new();

    // B: boxes 1.2 m wide, 1.5 m deep, 1.8 m apart; the cat runs at them along -Z.
    for (i, &h) in BOX_HEIGHTS.iter().enumerate() {
        let x = -9.0 + i as f32 * 1.8;
        items.push(Item {
            row: Row::Heights,
            number: i + 1,
            solids: vec![Solid::ground(x, Z_HEIGHTS, 1.2, h, 1.5)],
            tally_at: Vec2::new(x, Z_HEIGHTS - 1.6),
        });
    }

    // C: 2 m platforms at 0.6 m, side by side along +X with growing gaps. Platform n is the far side of gap n.
    let mut x = -14.0;
    items.push(Item {
        row: Row::Gaps,
        number: 0,
        solids: vec![Solid::ground(x, Z_GAPS, 2.0, 0.6, 2.0)],
        tally_at: Vec2::new(x, Z_GAPS - 1.6),
    });
    for (i, &gap) in GAPS.iter().enumerate() {
        x += 2.0 + gap;
        items.push(Item {
            row: Row::Gaps,
            number: i + 1,
            solids: vec![Solid::ground(x, Z_GAPS, 2.0, 0.6, 2.0)],
            tally_at: Vec2::new(x, Z_GAPS - 1.6),
        });
    }

    // D: low boxes, 2 m wide and 0.4 m thick, 2.5 m apart.
    for (i, &h) in VAULT_HEIGHTS.iter().enumerate() {
        let x = -6.0 + i as f32 * 2.5;
        items.push(Item {
            row: Row::Vault,
            number: i + 1,
            solids: vec![Solid::ground(x, Z_VAULT, 2.0, h, 0.4)],
            tally_at: Vec2::new(x, Z_VAULT - 1.0),
        });
    }

    // E: walls 3 m wide and 0.8 m thick, each with a 1 m deep ledge sticking out of the front face at 55 % of
    // its height.
    for (i, &h) in WALL_HEIGHTS.iter().enumerate() {
        let x = -9.0 + i as f32 * 5.0;
        let ledge_h = 0.15;
        items.push(Item {
            row: Row::Walls,
            number: i + 1,
            solids: vec![
                Solid::ground(x, Z_WALLS, 3.0, h, 0.8),
                Solid::raised(x, h * 0.55, Z_WALLS - 0.4 - 0.5, 3.0, ledge_h, 1.0),
            ],
            tally_at: Vec2::new(x, Z_WALLS - 2.4),
        });
    }

    // F: towers 4 m square with a stair of 1 m steps up the back (+Z side); landing pad in front (-Z).
    for (i, &h) in DROPS.iter().enumerate() {
        let x = -9.0 + i as f32 * 6.0;
        let mut solids = vec![Solid::ground(x, Z_DROPS, 4.0, h, 4.0)];
        let steps = h as usize - 1;
        for s in 0..steps {
            // Step `s` is 1 m deep; the highest sits against the tower.
            let step_h = h - 1.0 - s as f32;
            solids.push(Solid::ground(x, Z_DROPS + 2.5 + s as f32, 2.0, step_h, 1.0));
        }
        items.push(Item {
            row: Row::Drops,
            number: i + 1,
            solids,
            tally_at: Vec2::new(x, Z_DROPS - 7.2),
        });
    }

    // G: a 0.12 m wide beam, 8 m long, 0.5 m up on two posts, running along Z.
    items.push(Item {
        row: Row::Beam,
        number: 1,
        solids: vec![
            Solid::raised(X_BEAM, 0.5, Z_STRAIGHT + 4.0, 0.12, 0.1, 8.0),
            Solid::ground(X_BEAM, Z_STRAIGHT - 0.4, 0.5, 0.5, 0.5),
            Solid::ground(X_BEAM, Z_STRAIGHT + 8.4, 0.5, 0.5, 0.5),
        ],
        tally_at: Vec2::new(X_BEAM, Z_STRAIGHT - 1.6),
    });

    items
}

/// Floor decoration: the long straight's marks every 5 m, and the landing pads below each tower.
fn marks() -> Vec<Mark> {
    let mut marks = Vec::new();
    // A: a 40 m runway, 3 m wide, with a cross mark every 5 m.
    marks.push(Mark {
        row: Row::Straight,
        center: Vec2::new(0.0, Z_STRAIGHT),
        size: Vec2::new(40.0, 0.12),
    });
    for k in 0..=8 {
        marks.push(Mark {
            row: Row::Straight,
            center: Vec2::new(-20.0 + k as f32 * 5.0, Z_STRAIGHT),
            size: Vec2::new(0.12, 3.0),
        });
    }
    // F: pads, 4 m square and flush with the ground, 1 m in front of each tower.
    for (i, _) in DROPS.iter().enumerate() {
        marks.push(Mark {
            row: Row::Drops,
            center: Vec2::new(-9.0 + i as f32 * 6.0, Z_DROPS - 4.5),
            size: Vec2::new(4.0, 4.0),
        });
    }
    marks
}

/// Tally stripes for an item: `number` stripes, 0.12 m wide and 0.5 m long, 0.25 m apart.
fn tally(item: &Item) -> Vec<Mark> {
    (0..item.number)
        .map(|k| {
            let offset = (k as f32 - (item.number as f32 - 1.0) / 2.0) * 0.25;
            Mark {
                row: item.row,
                center: Vec2::new(item.tally_at.x + offset, item.tally_at.y),
                size: Vec2::new(0.12, 0.5),
            }
        })
        .collect()
}

pub struct PlaygroundPlugin;

impl Plugin for PlaygroundPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_playground)
            .add_shot_scene("playground-overview", overview_steps());
    }
}

fn overview_steps() -> Vec<Step> {
    let view = |eye: Vec3, target: Vec3, name: &str| {
        [
            Step::camera(eye, target),
            Step::wait(0.5),
            Step::capture(name),
        ]
    };
    [
        view(
            Vec3::new(0.0, 45.0, 75.0),
            Vec3::new(0.0, 0.0, 28.0),
            "playground-overview-high",
        ),
        view(
            Vec3::new(-32.0, 12.0, 12.0),
            Vec3::new(2.0, 1.0, 30.0),
            "playground-overview-west",
        ),
        view(
            Vec3::new(30.0, 14.0, 55.0),
            Vec3::new(-4.0, 1.0, 30.0),
            "playground-overview-southeast",
        ),
        view(
            Vec3::new(-14.0, 7.0, 62.0),
            Vec3::new(-2.0, 3.0, 40.0),
            "playground-overview-drops",
        ),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn spawn_playground(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let matte = |color: Color| StandardMaterial {
        base_color: color,
        perceptual_roughness: 0.95,
        reflectance: 0.2,
        ..default()
    };
    let white = materials.add(matte(Color::srgb(0.96, 0.96, 0.95)));

    let items = items();
    for item in &items {
        for (k, solid) in item.solids.iter().enumerate() {
            commands.spawn((
                Name::new(format!(
                    "Playground {}{} part {k}",
                    item.row.letter(),
                    item.number
                )),
                Mesh3d(meshes.add(Cuboid::from_size(solid.size))),
                MeshMaterial3d(white.clone()),
                Transform::from_translation(solid.center),
                RigidBody::Static,
                Collider::cuboid(solid.size.x, solid.size.y, solid.size.z),
            ));
        }
    }

    let mut tints = std::collections::HashMap::new();
    let all_marks = marks().into_iter().chain(items.iter().flat_map(tally));
    for mark in all_marks {
        let material = tints
            .entry(mark.row as u8)
            .or_insert_with(|| materials.add(matte(mark.row.tint())))
            .clone();
        commands.spawn((
            Name::new(format!("Playground mark {}", mark.row.letter())),
            Mesh3d(meshes.add(Cuboid::new(mark.size.x, 0.01, mark.size.y))),
            MeshMaterial3d(material),
            Transform::from_xyz(mark.center.x, 0.005, mark.center.y),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cat::CAT_SPAWN;

    const EPS: f32 = 1e-4;

    #[test]
    fn solids_stay_on_the_ground_slab_and_off_each_other() {
        let solids: Vec<(String, Solid)> = items()
            .iter()
            .flat_map(|it| {
                it.solids
                    .iter()
                    .enumerate()
                    .map(move |(k, s)| (format!("{}{} part {k}", it.row.letter(), it.number), *s))
            })
            .collect();
        for (i, (na, a)) in solids.iter().enumerate() {
            assert!(a.min().y >= -EPS, "{na} is below the ground");
            assert!(
                a.min().x > -59.0 && a.max().x < 59.0,
                "{na} is off the slab"
            );
            assert!(
                a.min().z > -59.0 && a.max().z < 59.0,
                "{na} is off the slab"
            );
            for (nb, b) in solids.iter().skip(i + 1) {
                let overlap = (a.min() + Vec3::splat(EPS)).cmplt(b.max()).all()
                    && (b.min() + Vec3::splat(EPS)).cmplt(a.max()).all();
                assert!(!overlap, "{na} and {nb} overlap");
            }
        }
    }

    #[test]
    fn spawn_and_the_existing_course_are_clear() {
        // The existing course spans z <= 3.75; the playground must stay behind it.
        for it in items() {
            for s in &it.solids {
                assert!(
                    s.min().z > CAT_SPAWN.z + 5.0,
                    "{}{} is too near the spawn",
                    it.row.letter(),
                    it.number
                );
            }
        }
    }

    #[test]
    fn boxes_rise_in_the_asked_order() {
        assert_eq!(BOX_HEIGHTS, [0.2, 0.4, 0.6, 0.9, 1.2, 1.5]);
        assert_eq!(DROPS, [1.0, 2.0, 4.0, 8.0]);
    }

    #[test]
    fn gaps_between_platforms_match_the_list() {
        let platforms: Vec<Solid> = items()
            .iter()
            .filter(|it| it.row == Row::Gaps)
            .map(|it| it.solids[0])
            .collect();
        for (pair, gap) in platforms.windows(2).zip(GAPS) {
            let measured = pair[1].min().x - pair[0].max().x;
            assert!((measured - gap).abs() < EPS, "gap {measured} != {gap}");
        }
    }

    #[test]
    fn every_stair_step_is_climbable() {
        for it in items().iter().filter(|it| it.row == Row::Drops) {
            let mut tops: Vec<f32> = it.solids.iter().map(|s| s.max().y).collect();
            tops.insert(0, 0.0);
            tops.sort_by(f32::total_cmp);
            for w in tops.windows(2) {
                assert!(w[1] - w[0] <= 1.25, "F{} has a step over 1.25 m", it.number);
            }
        }
    }
}
