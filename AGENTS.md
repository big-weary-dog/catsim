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

The machine has a GPU and a display. For screenshots, give the game a way to run a scripted scene,
save a PNG and exit, then save the PNGs where your brief says.
