# Capability battery

One headless command scores exported walk policies (`CATWALK1` files) on the game's plant (`LearnedCat`: the
31-body cat, the policy at 60 Hz, as in `walk.rs`'s tests) and prints one table per policy. It is how we see
breadth and robustness on every export, not a training signal.

    HEAVY_NOBROWSER=1 heavy cargo build --release --bin battery
    /var/tmp/dog/catsim-target/release/battery assets/walk/policy.bin other.bin [--seeds 10] [--jobs 6] [--only text] [--getup <file|none>]

CPU only, no window. A full table takes about a minute with 8 jobs (`--jobs`; each job is one cat on one thread).
`--only` runs the rows whose name contains the text. `--gap <dir>` runs each seed on
the game's solver and on MuJoCo and writes when they part (`tools/battery/gap.rs`); it needs `CATSIM_MUJOCO=<folder>`,
made by `tools/engine-gap/build.sh`. With `CATSIM_MUJOCO` alone the cat runs on MuJoCo. `CATSIM_MJ_OPTS` and
`CATSIM_ABA_OPTS` move one parameter of either engine towards the other (`src/physcat/mj.rs`). All are off by default. Source: `tools/battery/main.rs`.

## What a row is

Each row is a pass rate over 10 seeds, the number of those runs that fell, and one key number (a mean over the
runs where it exists). A seed changes the start: a random 0.3–1.2 s warm-up walk before the test (a different gait
phase and pose), the push's sign, the rough ground's tile heights. The plant itself is deterministic. A **fall** is
the trunk under 0.6 of its standing height above the ground beneath it, or its up vector under 0.6 from vertical
(the tests in `walk.rs` use the same limits). The standing height is measured per policy, walking on flat ground.

**Fall then recover.** The plant runs the get-up policy (`assets/walk/getup.bin` when there is one, trained
in `tools/getup`; none ships yet, so falls fail as before; `--getup <file>` for another, `--getup none` for none) from the moment the trunk crosses those limits until the
cat has stood 0.5 s, then hands back to the walk. A fall counts as recovered when, within 5 s, the walk drives
again and the trunk is over 0.85 of its standing height with its up vector over 0.9. A recovered fall doesn't
fail the run: the test carries on and is judged by its own pass rule (the time spent down counts against it). A
fall not recovered within 5 s fails the run and stops it; without a get-up policy a fall fails at once, as before.
The table's `falls` is how many runs fell at least once, and `recovered in 5 s` how many of those recovered from
every fall.

Where the policy has no input for a row, the row fails by measurement rather than being skipped.

| row | what is run | pass |
|---|---|---|
| stand still | speed 0 for 10 s | no fall, under 0.05 m/s over the last 5 s |
| start/stop x10 | 10 × (1–4 s at 0.3, drawn each cycle, then 3 s at 0) | every cycle goes over 0.15 m/s (over the walk's second half) and stops under 0.05 m/s; no fall |
| walk 0.2 / 0.3 / 0.4 | 15 s straight | no fall, speed over the last 10 s within ±30 % of asked, yaw within 30° |
| top speed | asked 1.0 m/s for 10 s | no fall, speed over the last 5 s ≥ 0.36 m/s |
| turn in place 90 / 180 | asked heading ±90° / ±180° at 0.2 m/s | within 20° of it in 15 s, trunk within 0.75 m of where it began turning, no fall |
| 20-course run | #174's twenty courses of 4–6 goals (seed 202), 90 s each | every goal reached, no fall (20 runs, not 10) |
| push, lateral / fore-aft, 0.3 / 0.5 / 1.0 m/s | walking at 0.3 for 3–3.5 s, then a velocity change of every link | no fall, 0.15 m/s forward 5 s later, yaw within 45° |
| friction 0.3 / 1.2 | 15 s at 0.3 on a floor of that coefficient | no fall, speed within 0.5–1.5× asked |
| slope 5 % / 10 % up / down | a 5 m (plan) ramp, then level; asked 0.3 | reach 1 m past its end in 60 s, no fall |
| step 3 / 6 cm up / down | a step 1 m ahead; asked 0.3 | reach 2 m past it in 60 s, no fall |
| rough ground 2 cm | 8 m of 0.5 × 0.2 m tiles, heights random 2–20 mm; asked 0.3 | reach its end in 60 s, no fall |
| get up after a fall | dropped at rest from 0–0.5 m, uniformly random orientation, each hinge a random blend from standing towards a uniform draw in its range | the get-up policy stands it and hands back to the walk within 5 s |

Key numbers: stand/walk/top/friction/slope/step/rough, the mean speed (m/s); start/stop, cycles passed; turn, mean
time to turn and how far the trunk drifted meanwhile; course, goals reached of 99; push, the lowest trunk height
after the push over its standing height (mean, and the worst run); get up, the mean time from the drop to the walk
taking over again.

## Caveats of the plant, which the table inherits

- `LearnedCat::set_intent` clamps the asked speed to 0.2–0.4 m/s (`WALK_SPEEDS`). So "speed 0" is asked as 0.2,
  and "top speed" cannot exceed what the plant asks for, 0.4; a policy trained faster is not seen above it. Turning
  "in place" is therefore a turn at the slowest walk, judged by how little the trunk drifts.
- Friction: the paws' coefficient is 1.0 and avian averages it with the floor's, so the battery gives the test floor
  the multiply rule: the contact's coefficient is the row's number exactly. (Training's `--friction` range uses the
  averaging, so its 0.3 is a contact of 0.65.)
- Slopes and steps lift or lower the cat's start with the terrain (`LearnedCat::new`'s `floor`). The policy's
  height input is the trunk's height over the ground under it (`observe`, the highest box top below the trunk), so
  a raised start or a climb reads as level ground. Policies trained before that change saw the same number on
  their flat training floor, so they need no retraining for it.
- Terrain is cuboids cloned from the training floor (a slope is a rotated box).
