# catsim, for coding agents

A 3D cat simulator in Rust: you control a cat that runs, prowls, jumps and falls with believable,
physics-driven motion, in a plain white, Mirror's Edge-like world of boxes and platforms. The cat is a
low-poly model generated in code, with a detailed skeleton.

## Stack (decided; raise before changing)

- Rust stable, **Bevy 0.20** (default features) for rendering, input, windows and animation.
- **avian3d 0.8** for physics and collision.
- The cat's mesh and skeleton are built in code. No external model files.

## Use what exists

Prefer maintained crates and Bevy's built-in features over hand-written ones: character controllers,
inverse kinematics, camera rigs, debug inspectors and Bevy's screenshot API. Check that a crate supports
Bevy 0.20 before adding it, and say in the PR why you chose it. Write your own only when nothing fits,
and say why.

## Building

- Every checkout shares one build folder (see `.cargo/config.toml`), so only catsim's own code recompiles.
- Run cargo through `heavy`, for example `HEAVY_NOBROWSER=1 heavy cargo build`. A cold Bevy build takes
  several GB of memory, and heavy queues jobs so the machine doesn't run out.
- Gate (the merge train runs this): `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.

## Pictures

The machine has a GPU and a display. Take pictures with a scripted scene, then save the PNGs where your
brief says:

    HEAVY_NOBROWSER=1 heavy cargo run -- --shot <scene> --out <dir>

This runs the scene's steps, saves each capture as `<dir>/<name>.png` and exits with status 0 (2 for bad
arguments or an unknown scene). Runs repeat exactly: one 1/60 s game frame and one physics step per frame,
the keyboard and gamepad are ignored, and the scene starts once shaders are compiled. `overview` captures
the starting view.

Register scenes from your own module's plugin (never edit `src/shots.rs` to add one):

    use crate::shots::{AddShotScene, InputField, Step};
    app.add_shot_scene("jump", vec![
        Step::camera(eye, target),          // camera pose, kept for the rest of the scene
        Step::Move(Vec2::Y),                // CatInput::move_dir, camera-relative
        Step::Hold(InputField::Jump),       // or Release; fields: Prowl, Jump
        Step::wait(0.2),                    // seconds of game time
        Step::capture("jump-takeoff"),      // saves jump-takeoff.png
    ]);

Game code reads the `CatInput` resource (`src/input.rs`), never raw keys, so scenes drive the cat.
