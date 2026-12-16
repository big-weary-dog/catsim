//! Reach check: proves the cat can follow a course's `route`, from its real jump and climb numbers.
//!
//! **For course authors.** Give the course file a `route`: the ids of the boxes the cat goes along, in
//! order, starting from the ground at `start` (the id `ground` stands for the floor, top y = 0, and may
//! appear anywhere in the route). The test `every_course_route_is_reachable` runs `check_route` over every
//! file in `assets/courses` and lists every hop that fails, naming the course, the hop, the rule and the
//! numbers. For each hop from box A to box B it measures the rise between their tops and the gap between
//! their footprints seen from above (0 where they touch or overlap), and checks that:
//!
//! - a rise is no more than the cat climbs (`ReachLimits::climb_m`);
//! - a gap is no longer than a standing or running jump covers at that rise (`ReachLimits::max_gap`);
//! - a drop is no more than the cat lands without a stumble (`ReachLimits::safe_drop_m`);
//! - B's top is at least `ReachLimits::min_top_m` across both ways;
//! - no other box hangs lower than `ReachLimits::headroom_m` over B's top (a shelf, or a box resting on it).
//!
//! The limits come from the movement tuning in `assets/tuning` (`ReachLimits::load`), with
//! `SAFETY_MARGIN` taken off so routes are comfortable, so retuning a move moves the check with it. A
//! hop that fails can be fixed by moving the boxes or by routing through a box in between.

use std::path::Path;

use avian3d::prelude::Gravity;
use bevy::prelude::*;

use super::course::{BlockDef, CourseFile};
use crate::movement::{CatBody, ClimbTuning, JumpKind, JumpTuning, LandingTuning, ROOM, RunTuning};
use crate::tuning::load_or_default;

pub(crate) struct ReachPlugin;

impl Plugin for ReachPlugin {
    fn build(&self, _app: &mut App) {}
}

/// Share of each move's real limit a route may use: gaps, climbs and drops are 85 % of what the cat just
/// manages; the smallest top and the headroom are the cat's own size divided by it.
pub(crate) const SAFETY_MARGIN: f32 = 0.85;

/// The id a route uses for the floor.
pub(crate) const GROUND_ID: &str = "ground";

/// Tops this close count as level, and boxes this close count as touching, m.
const EPS: f32 = 1e-3;

/// What the cat can comfortably reach, from the movement tuning with `SAFETY_MARGIN` taken off.
///
/// Heights are of tops, measured from the top the cat stands on. With the shipped tuning (`g` = 9.81
/// m/s², the physics default) they come to roughly: climb 1.79 m, standing level gap 1.45 m, running
/// level gap 2.5 m, safe drop 4.1 m, smallest top 0.24 m and headroom 0.47 m; the test
/// `shipped_limits` pins these, so a retune that moves them shows up there.
#[derive(Debug, Clone)]
#[allow(
    dead_code,
    reason = "read by the course tests and, later, the course picker"
)]
pub(crate) struct ReachLimits {
    /// Highest top above the cat's own the cat climbs onto, m. The best of four moves, from standing
    /// with the body's centre `stand` = `CatBody::float_m` (the hips' height, 0.2 m) up:
    /// a mantle reaches `stand + ledge_reach_up_m` (0.2 + 0.55 = 0.75), a vault `vault_max_height_m`
    /// (0.45), a full jump then a ledge grab `stand + max_height_m + grab_high_m` (0.2 + 0.86 + 0.3 =
    /// 1.36) and a wall scramble then a grab `stand + scramble_max_height_m + grab_high_m` (0.2 + 1.6 +
    /// 0.3 = 2.1). Times the margin: 2.1 × 0.85 ≈ 1.79 m. The scramble needs a run-up at
    /// `scramble_min_speed_mps`, which the check does not measure.
    pub climb_m: f32,
    /// Longest gap between level tops from a full standing jump, m: `max_reach_m` × margin (1.7 × 0.85
    /// ≈ 1.45). `max_gap` gives it at other rises.
    pub standing_gap_m: f32,
    /// Longest gap between level tops from a running leap, m: `max_gap(0)` when the leap wins.
    pub running_gap_m: f32,
    /// Deepest drop the cat lands without a stumble, m. Falling from rest under the jump code's shaped
    /// gravity, the body speeds up to `apex_speed_threshold_mps` (`b`) at `apex_gravity_mult` and on at
    /// `gravity_fall_mult` until it hits `stumble_impact_mps` (`v`), so the drop is
    /// `b² / (2 g apex) + (v² - b²) / (2 g fall)` = 0.36 / 11.77 + 224.64 / 47.09 ≈ 4.80 m; times the
    /// margin ≈ 4.08 m. If `max_fall_speed_mps` is below `v` no fall stumbles, and any drop is safe.
    pub safe_drop_m: f32,
    /// Narrowest top, either way across, the cat lands on, m: the crouched cat's width on a ledge
    /// (`ROOM.x`, 0.2) divided by the margin ≈ 0.24.
    pub min_top_m: f32,
    /// Room the cat needs over a top to stand on it, m: the standing body's top, `CatBody::float_m +
    /// radius_m` (0.2 + 0.12 = 0.32, the radius leaving `step_height_m` under the capsule), divided by the
    /// margin ≈ 0.38.
    pub headroom_m: f32,
    /// The jump tuning, for the arcs `max_gap` traces.
    jump: JumpTuning,
    /// Base gravity, m/s².
    g: f32,
    /// Horizontal speed of a running leap: `gallop_speed_mps × run_carry`, m/s.
    run_speed_mps: f32,
    /// How far above the body's centre a ledge is grabbed, m: an up-jump only has to bring the body
    /// within this of the top.
    grab_high_m: f32,
}

#[allow(
    dead_code,
    reason = "read by the course tests and, later, the course picker"
)]
impl ReachLimits {
    /// The limits from the tuning files in `dir` (normally `crate::tuning::tuning_dir()`), loaded the way
    /// the game loads them (each file's defaults if it is missing), under the physics' default gravity.
    pub fn load(dir: &Path) -> Self {
        Self::from_tuning(
            &load_or_default::<JumpTuning>(dir, "jump"),
            &load_or_default::<ClimbTuning>(dir, "climb"),
            &load_or_default::<RunTuning>(dir, "run"),
            &load_or_default::<LandingTuning>(dir, "landing"),
            Gravity::default().0.length(),
        )
    }

    /// The limits from the movement tuning, under base gravity `g` (m/s²). See the fields for the sums.
    pub fn from_tuning(
        jump: &JumpTuning,
        climb: &ClimbTuning,
        run: &RunTuning,
        landing: &LandingTuning,
        g: f32,
    ) -> Self {
        let body = CatBody::new(run.step_height_m);
        let stand = body.float_m;
        let climb_m = [
            stand + climb.ledge_reach_up_m,
            climb.vault_max_height_m,
            stand + jump.max_height_m + climb.grab_high_m,
            stand + climb.scramble_max_height_m + climb.grab_high_m,
        ]
        .into_iter()
        .fold(0.0, f32::max)
            * SAFETY_MARGIN;

        let v = landing.stumble_impact_mps;
        let safe_drop_m = if jump.max_fall_speed_mps < v {
            f32::INFINITY
        } else {
            let b = jump.apex_speed_threshold_mps.min(v);
            let apex = b * b / (2.0 * g * jump.apex_gravity_mult);
            apex + (v * v - b * b) / (2.0 * g * jump.gravity_fall_mult)
        } * SAFETY_MARGIN;

        let mut limits = Self {
            climb_m,
            standing_gap_m: jump.max_reach_m * SAFETY_MARGIN,
            running_gap_m: 0.0,
            safe_drop_m,
            min_top_m: ROOM.x / SAFETY_MARGIN,
            headroom_m: (body.float_m + body.radius_m) / SAFETY_MARGIN,
            jump: jump.clone(),
            g,
            run_speed_mps: run.gallop_speed_mps * jump.run_carry,
            grab_high_m: climb.grab_high_m,
        };
        limits.running_gap_m = limits.running_gap(0.0).unwrap_or(0.0) * SAFETY_MARGIN;
        limits
    }

    /// Where the body must come down to for a top `rise` m above the take-off (negative: below): the
    /// top itself, or, going up, `grab_high_m` under it, where a ledge grab catches the cat.
    fn arc_target(&self, rise: f32) -> f32 {
        if rise > 0.0 {
            (rise - self.grab_high_m).max(0.0)
        } else {
            rise
        }
    }

    /// Full gap of a full standing jump to a top `rise` m up (no margin), m: the take-off's horizontal
    /// speed, `max_reach_m` over the level flight time, times the flight time down to the arc's target.
    /// `None` if the arc never gets that high.
    fn standing_gap(&self, rise: f32) -> Option<f32> {
        let j = &self.jump;
        let vy = j.launch_speed(j.max_height_m, self.g);
        let level = j.flight_time(vy, 0.0, self.g)?;
        let time = j.flight_time(vy, -self.arc_target(rise), self.g)?;
        Some(j.max_reach_m / level * time)
    }

    /// Full gap of a running leap to a top `rise` m up (no margin), m: the gallop's carried speed times
    /// the leap's flight time down to the arc's target. `None` if the arc never gets that high.
    fn running_gap(&self, rise: f32) -> Option<f32> {
        let j = &self.jump;
        let vy = j.launch_speed(j.height(JumpKind::Leap), self.g);
        let time = j.flight_time(vy, -self.arc_target(rise), self.g)?;
        Some(self.run_speed_mps * time)
    }

    /// Longest gap the cat comfortably jumps to a top `rise` m above the take-off (negative: below), m:
    /// the longer of a full standing jump and a running leap, times the margin. 0 if neither gets there.
    pub fn max_gap(&self, rise: f32) -> f32 {
        let best = self
            .standing_gap(rise)
            .into_iter()
            .chain(self.running_gap(rise))
            .fold(0.0, f32::max);
        best * SAFETY_MARGIN
    }
}

/// A place on a route: a box, or the floor (no footprint, so every gap to it is 0).
struct Spot<'a> {
    name: &'a str,
    top: f32,
    /// Footprint seen from above, min and max (x, z); `None` for the floor.
    plan: Option<(Vec2, Vec2)>,
}

impl<'a> Spot<'a> {
    fn ground() -> Self {
        Self {
            name: GROUND_ID,
            top: 0.0,
            plan: None,
        }
    }

    fn of(name: &'a str, def: &BlockDef) -> Self {
        let half = def.size.xz() / 2.0;
        Self {
            name,
            top: def.at.y + def.size.y,
            plan: Some((def.at.xz() - half, def.at.xz() + half)),
        }
    }
}

/// Distance between two footprints seen from above: 0 where they touch or overlap.
fn plan_gap(a: (Vec2, Vec2), b: (Vec2, Vec2)) -> f32 {
    let apart = (b.0 - a.1).max(a.0 - b.1).max(Vec2::ZERO);
    apart.length()
}

/// Checks that the cat can follow `course.route` from the ground at its start, hop by hop, within
/// `limits`. Returns every broken rule (see the module docs), each naming the course, hop, rule and
/// numbers.
#[allow(
    dead_code,
    reason = "called by the course tests and, later, the course picker"
)]
pub(crate) fn check_route(course: &CourseFile, limits: &ReachLimits) -> Result<(), Vec<String>> {
    let course_name = &course.name;
    if course.route.is_empty() {
        return Err(vec![format!("{course_name}: the route is empty")]);
    }
    let mut errors = Vec::new();
    let find = |id: &str| course.blocks.iter().find(|b| b.id.as_deref() == Some(id));

    let mut from = Some(Spot::ground());
    for (i, id) in course.route.iter().enumerate() {
        let to = if id == GROUND_ID {
            Some(Spot::ground())
        } else if let Some(def) = find(id) {
            Some(Spot::of(id, def))
        } else {
            errors.push(format!(
                "{course_name}: route stop {} `{id}`: no box has this id",
                i + 1
            ));
            None
        };
        if let (Some(a), Some(b)) = (&from, &to) {
            let hop = format!("{course_name}: hop {} `{}` -> `{}`", i + 1, a.name, b.name);
            errors.extend(
                check_hop(course, limits, a, b)
                    .into_iter()
                    .map(|e| format!("{hop}: {e}")),
            );
        }
        from = to;
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// The rules one hop from `a` to `b` breaks.
fn check_hop(course: &CourseFile, limits: &ReachLimits, a: &Spot, b: &Spot) -> Vec<String> {
    let mut errors = Vec::new();
    let rise = b.top - a.top;
    let gap = match (a.plan, b.plan) {
        (Some(pa), Some(pb)) => plan_gap(pa, pb),
        _ => 0.0,
    };
    if rise > limits.climb_m + EPS {
        errors.push(format!(
            "climb too high: {rise:.2} m up, most {:.2} m",
            limits.climb_m
        ));
    }
    if -rise > limits.safe_drop_m + EPS {
        errors.push(format!(
            "drop too big: {:.2} m down, most {:.2} m",
            -rise, limits.safe_drop_m
        ));
    }
    let max_gap = limits.max_gap(rise);
    if gap > EPS && gap > max_gap + EPS {
        errors.push(format!(
            "gap too long: {gap:.2} m across at {rise:+.2} m, most {max_gap:.2} m"
        ));
    }
    let Some((min, max)) = b.plan else {
        return errors;
    };
    let across = (max - min).min_element();
    if across + EPS < limits.min_top_m {
        errors.push(format!(
            "top too small: {across:.2} m across, least {:.2} m",
            limits.min_top_m
        ));
    }
    // Boxes over B's top (other than B itself) whose underside is too close above it.
    for (i, other) in course.blocks.iter().enumerate() {
        if other.id.as_deref() == Some(b.name) {
            continue;
        }
        let Spot { plan: Some(o), .. } = Spot::of("", other) else {
            continue;
        };
        let overlaps = (o.0 + EPS).cmplt(max).all() && (min + EPS).cmplt(o.1).all();
        let room = other.at.y - b.top;
        if overlaps && room > -EPS && room < limits.headroom_m - EPS {
            let name = other.id.clone().unwrap_or_else(|| format!("box {i}"));
            errors.push(format!(
                "too little headroom: `{name}` hangs {room:.2} m over the top, least {:.2} m",
                limits.headroom_m
            ));
        }
    }
    errors
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::world::course::{Start, Tone, list_courses, load_course};

    fn repo(dir: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(dir)
    }

    fn shipped() -> ReachLimits {
        ReachLimits::load(&repo("assets/tuning"))
    }

    fn defaults() -> ReachLimits {
        ReachLimits::from_tuning(
            &JumpTuning::default(),
            &ClimbTuning::default(),
            &RunTuning::default(),
            &LandingTuning::default(),
            9.81,
        )
    }

    #[test]
    fn every_course_route_is_reachable() {
        let limits = shipped();
        let dir = repo("assets/courses");
        let mut errors = Vec::new();
        for stem in list_courses(&dir) {
            let course =
                load_course(&dir.join(format!("{stem}.ron"))).unwrap_or_else(|e| panic!("{e}"));
            if let Err(e) = check_route(&course, &limits) {
                errors.extend(e);
            }
        }
        assert!(errors.is_empty(), "\n{}", errors.join("\n"));
    }

    #[test]
    fn shipped_limits() {
        let l = shipped();
        let near = |got: f32, want: f32, what: &str| {
            assert!(
                (got - want).abs() < 0.05,
                "{what}: {got:.3}, expected about {want}"
            );
        };
        near(l.climb_m, 1.79, "climb");
        near(l.standing_gap_m, 1.45, "standing gap");
        near(l.running_gap_m, 2.48, "running gap");
        near(l.safe_drop_m, 4.08, "safe drop");
        near(l.min_top_m, 0.24, "smallest top");
        near(l.headroom_m, 0.47, "headroom");
        // A drop lengthens the flight, so the reach.
        assert!(l.max_gap(-1.0) > l.max_gap(0.0));
        assert!(l.max_gap(0.0) >= l.max_gap(0.5));
    }

    #[test]
    fn limits_follow_the_tuning() {
        let base = defaults();
        let jump = JumpTuning {
            max_reach_m: 2.5,
            ..default()
        };
        let climb = ClimbTuning {
            scramble_max_height_m: 2.5,
            ..default()
        };
        let landing = LandingTuning {
            stumble_impact_mps: 10.0,
            ..default()
        };
        let run = RunTuning {
            gallop_speed_mps: 7.0,
            ..default()
        };
        let tuned = ReachLimits::from_tuning(&jump, &climb, &run, &landing, 9.81);
        assert!(tuned.standing_gap_m > base.standing_gap_m);
        assert!(tuned.climb_m > base.climb_m);
        assert!(tuned.safe_drop_m < base.safe_drop_m);
        assert!(tuned.running_gap_m > base.running_gap_m);
    }

    fn block(id: &str, at: (f32, f32, f32), size: (f32, f32, f32)) -> BlockDef {
        BlockDef {
            id: Some(id.into()),
            at: at.into(),
            size: size.into(),
            tone: Tone::Main,
        }
    }

    fn course(blocks: Vec<BlockDef>, route: &[&str]) -> CourseFile {
        CourseFile {
            name: "Test".into(),
            start: Start {
                at: Vec3::new(0.0, 0.5, 0.0),
                heading: 0.0,
            },
            blocks,
            marks: Vec::new(),
            route: route.iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Checks `c` with the default tuning, expecting exactly one error that mentions `rule`.
    fn fails_with(c: &CourseFile, rule: &str) {
        let errors = check_route(c, &defaults()).expect_err("route should fail");
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains(rule), "{errors:?}");
        assert!(errors[0].starts_with("Test: "), "{errors:?}");
    }

    #[test]
    fn a_fair_route_passes() {
        let c = course(
            vec![
                block("low", (0.0, 0.0, -4.0), (2.0, 0.5, 2.0)),
                block("high", (0.0, 0.0, -6.0), (2.0, 1.0, 2.0)),
            ],
            &["low", "high", "low", "ground"],
        );
        assert_eq!(check_route(&c, &defaults()), Ok(()));
    }

    #[test]
    fn empty_route_fails() {
        fails_with(&course(vec![], &[]), "empty");
    }

    #[test]
    fn unknown_id_fails() {
        fails_with(&course(vec![], &["nowhere"]), "no box has this id");
    }

    #[test]
    fn climb_too_high_fails() {
        let h = defaults().climb_m + 0.2;
        let c = course(
            vec![block("wall", (0.0, 0.0, -4.0), (2.0, h, 2.0))],
            &["wall"],
        );
        fails_with(&c, "climb too high");
    }

    #[test]
    fn gap_too_long_fails() {
        let gap = defaults().max_gap(0.0) + 0.3;
        let c = course(
            vec![
                block("a", (0.0, 0.0, -4.0), (2.0, 0.5, 2.0)),
                block("b", (0.0, 0.0, -6.0 - gap), (2.0, 0.5, 2.0)),
            ],
            &["a", "b"],
        );
        fails_with(&c, "gap too long");
    }

    #[test]
    fn drop_too_big_fails() {
        let h = defaults().safe_drop_m + 0.5;
        // Steps up, each within the climb, then one drop to the ground.
        let steps = (h / 1.5).ceil() as usize;
        let mut blocks = Vec::new();
        let mut route = Vec::new();
        for i in 0..steps {
            let top = h * (i + 1) as f32 / steps as f32;
            blocks.push(block(
                &format!("s{i}"),
                (0.0, 0.0, -4.0 - 2.0 * i as f32),
                (2.0, top, 2.0),
            ));
            route.push(format!("s{i}"));
        }
        route.push(GROUND_ID.into());
        let route: Vec<&str> = route.iter().map(String::as_str).collect();
        fails_with(&course(blocks, &route), "drop too big");
    }

    #[test]
    fn top_too_small_fails() {
        let c = course(
            vec![block("post", (0.0, 0.0, -4.0), (0.12, 0.5, 2.0))],
            &["post"],
        );
        fails_with(&c, "top too small");
    }

    #[test]
    fn low_shelf_fails() {
        let c = course(
            vec![
                block("floor", (0.0, 0.0, -4.0), (2.0, 0.5, 2.0)),
                block("shelf", (0.0, 0.7, -4.0), (2.0, 0.1, 2.0)),
            ],
            &["floor"],
        );
        fails_with(&c, "too little headroom");
    }
}
