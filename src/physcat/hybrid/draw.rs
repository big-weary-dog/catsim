//! The hybrid walk's clips: a run's rows drawn from the cat's right with the jump's side view (`jump::view`),
//! the camera following the COM. Each body is a line from its hinge to its child's, or at a chain's end through
//! twice its centre of mass. The frame label carries the clock's stance (S down, . swing) and whether a lift waits.

use std::path::Path;

use bevy::math::DVec3;
use bevy::prelude::*;

use super::{Run, heading};
use crate::physcat::body::BODY;
use crate::physcat::control::{centre_of_mass, paw_centre};
use crate::physcat::jump::view::{Pose, save};

/// Frames per second of clip: a divisor of 100 (GIF delays are centiseconds).
pub const FPS: f32 = 25.0;

/// Draws `run` from `from` to `to` s as PNG frames in `dir/<name>/`, then `dir/<name>.gif` with ImageMagick.
pub fn clip(run: &Run, from: f32, to: f32, name: &str, dir: &Path) -> Result<(), String> {
    let body = &*BODY;
    let fwd = heading(&run.scene);
    let start = run.rows.first().ok_or("no rows")?;
    let origin = centre_of_mass(body, &start.segments).0;
    // The side view's frame: forward is −z (to the right), up is y.
    let side = |p: Vec3| DVec3::new(0.0, f64::from(p.y), -f64::from((p - origin).dot(fwd)));
    let frames = dir.join(name);
    if frames.exists() {
        std::fs::remove_dir_all(&frames).map_err(|e| e.to_string())?;
    }
    std::fs::create_dir_all(&frames).map_err(|e| e.to_string())?;
    let mut next = from;
    let mut n = 0;
    for row in run.rows.iter().filter(|r| r.t >= from && r.t <= to) {
        if row.t < next {
            continue;
        }
        next += 1.0 / FPS;
        let s = &row.segments;
        let at = |i: usize, rest: Vec3| s[i].pos + s[i].rot * (rest - body.segments[i].origin);
        // A line from each body's hinge to each child's, or through twice its centre of mass at a chain's end.
        let mut bones = Vec::new();
        for (i, seg) in body.segments.iter().enumerate() {
            let far = seg.name.ends_with("_l");
            let children: Vec<usize> = (0..body.segments.len())
                .filter(|&c| body.segments[c].parent == Some(i))
                .collect();
            if children.is_empty() {
                let end = at(i, seg.origin + 2.0 * (seg.com - seg.origin));
                bones.push((side(s[i].pos), side(end), far));
            }
            for c in children {
                bones.push((side(s[i].pos), side(s[c].pos), far));
            }
        }
        let paws = (0..4)
            .map(|leg| {
                let (c, r) = paw_centre(body, s, leg);
                (side(c), f64::from(r), leg % 2 == 0)
            })
            .collect();
        let com = side(centre_of_mass(body, s).0);
        let stance: String = row
            .decision
            .stance
            .iter()
            .map(|d| if *d { 'S' } else { '.' })
            .collect();
        let label = format!(
            "{name} · {:.2} s · {stance}{}{}",
            row.t,
            if row.decision.held {
                " · lift waits"
            } else {
                ""
            },
            match run.fell_at {
                Some(f) if row.t >= f => " · fallen",
                _ => "",
            }
        );
        let pose = Pose {
            bones,
            paws,
            com,
            label,
        };
        save(
            &pose,
            &[],
            (com.z, 0.15),
            &frames.join(format!("{n:04}.png")),
        )?;
        n += 1;
    }
    let status = std::process::Command::new("convert")
        .args([
            "-delay",
            &format!("{}", (100.0 / FPS).round()),
            "-loop",
            "0",
        ])
        .arg(frames.join("*.png"))
        .arg(dir.join(format!("{name}.gif")))
        .status()
        .map_err(|e| format!("ImageMagick convert: {e}"))?;
    if !status.success() {
        return Err("convert failed".into());
    }
    Ok(())
}
