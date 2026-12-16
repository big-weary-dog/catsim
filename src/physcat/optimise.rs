//! `catsim --physcat-optimise <objective> [--generations <n>]` (design §7): CMA-ES over the gains, each
//! candidate scored by `run(…, record: false)` on the objective's scenes, at most `Slot`'s number at once.
//! The best gains go to `GAINS_PATH`, which nothing else writes.
//!
//! The search is in log space about the start: gain i is start_i · exp(x_i), so every gain stays positive
//! and one step size suits them all.

use cmaes::{CMAESOptions, DVector, ParallelObjectiveFunction};

use super::control::Gains;
use super::{GAINS_PATH, gains, run, scene};
use crate::analysis::run::Slot;

/// Population and the default generation cap (design §7).
const POPULATION: usize = 15;
const GENERATIONS: usize = 100;
/// Initial step, in log units: a factor of about 1.5 either way.
const STEP: f64 = 0.4;

/// The objectives by name: their scenes.
fn objective(name: &str) -> Result<Vec<&'static str>, String> {
    match name {
        "p0" => Ok(vec!["p-stand"]),
        "p1" => Ok(vec!["p-stand", "p-walk"]),
        other => Err(format!("no physcat objective `{other}` (have: p0, p1)")),
    }
}

fn to_array(g: &Gains) -> [f32; 20] {
    [
        g.sigma,
        g.omega_min,
        g.omega_drive,
        g.drive_p,
        g.drive_i,
        g.stance_stiffness,
        g.swing_stiffness,
        g.stance_damping_s,
        g.swing_damping_s,
        g.height_hz,
        g.height_zeta,
        g.pitch_hz,
        g.pitch_zeta,
        g.roll_hz,
        g.roll_zeta,
        g.lateral_hz,
        g.lateral_zeta,
        g.capture,
        g.heading,
        g.clearance_m,
    ]
}

fn from_array(a: [f32; 20]) -> Gains {
    Gains {
        sigma: a[0],
        omega_min: a[1],
        omega_drive: a[2],
        drive_p: a[3],
        drive_i: a[4],
        stance_stiffness: a[5],
        swing_stiffness: a[6],
        stance_damping_s: a[7],
        swing_damping_s: a[8],
        height_hz: a[9],
        height_zeta: a[10],
        pitch_hz: a[11],
        pitch_zeta: a[12],
        roll_hz: a[13],
        roll_zeta: a[14],
        lateral_hz: a[15],
        lateral_zeta: a[16],
        capture: a[17],
        heading: a[18],
        clearance_m: a[19],
    }
}

fn decode(start: &Gains, x: &DVector<f64>) -> Gains {
    let s = to_array(start);
    from_array(std::array::from_fn(|i| s[i] * (x[i] as f32).exp()))
}

struct Objective {
    start: Gains,
    scenes: Vec<&'static str>,
}

impl ParallelObjectiveFunction for Objective {
    fn evaluate_parallel(&self, x: &DVector<f64>) -> f64 {
        let gains = decode(&self.start, x);
        let _slot = Slot::take();
        self.scenes
            .iter()
            .map(|name| {
                // A hinge too stiff for the substep panics in `motor_setting`: infeasible, not fatal.
                std::panic::catch_unwind(|| run(&scene(name), gains, false).objective)
                    .map_or(f64::from(super::weights::INFEASIBLE) * 2.0, f64::from)
            })
            .sum()
    }
}

/// Runs the optimiser from the command line's arguments after `--physcat-optimise`.
pub fn main(args: &[String]) -> Result<(), String> {
    let name = args
        .first()
        .ok_or("usage: catsim --physcat-optimise <p0|p1> [--generations <n>]")?;
    let scenes = objective(name)?;
    let generations = match args.get(1).map(String::as_str) {
        Some("--generations") => args
            .get(2)
            .and_then(|n| n.parse().ok())
            .ok_or("`--generations` needs a count")?,
        None => GENERATIONS,
        Some(other) => return Err(format!("unknown argument `{other}`")),
    };
    let start = gains();
    // Quiet the panic hook: infeasible candidates are expected.
    std::panic::set_hook(Box::new(|_| {}));
    let mut cmaes = CMAESOptions::new(vec![0.0; 20], STEP)
        .population_size(POPULATION)
        .max_generations(generations)
        .seed(1)
        .build(Objective {
            start,
            scenes: scenes.clone(),
        })
        .map_err(|e| format!("{e:?}"))?;
    let mut best = (f64::INFINITY, start);
    while cmaes.next_parallel().is_none() {
        if let Some(b) = cmaes.overall_best_individual()
            && b.value < best.0
        {
            best = (b.value, decode(&start, &b.point));
            write(&best.1)?;
        }
        eprintln!(
            "generation {}: best {:.4}, σ {:.3}",
            cmaes.generation(),
            best.0,
            cmaes.sigma()
        );
    }
    let _ = std::panic::take_hook();
    eprintln!("best {:.4}: {:?}", best.0, best.1);
    Ok(())
}

fn write(g: &Gains) -> Result<(), String> {
    let text = ron::ser::to_string_pretty(g, ron::ser::PrettyConfig::default())
        .map_err(|e| e.to_string())?;
    std::fs::write(GAINS_PATH, text + "\n").map_err(|e| format!("{GAINS_PATH}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gains_round_trip() {
        let g = Gains::default();
        assert_eq!(from_array(to_array(&g)), g);
        assert_eq!(decode(&g, &DVector::from_element(20, 0.0)), g);
    }
}
