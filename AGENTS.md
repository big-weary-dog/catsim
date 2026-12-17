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
- Sharing is safe: cargo would name catsim's binaries, test binaries and fingerprints the same in every checkout
  (so one checkout could build or test another's code), so `.cargo/config.toml` points
  `rustc-workspace-wrapper` at `scripts/rustc-ws.sh`, a pass-through whose per-checkout path gives each checkout
  its own catsim artifacts. Clippy replaces that wrapper, so `build.rs` reruns it when cargo's working
  directory (`PWD`) changes. Don't remove either, and run cargo from the checkout root. Each checkout adds
  about 320 MB per profile to the shared folder; Bevy and the other dependencies stay shared.
- Run cargo through `heavy`, for example `HEAVY_NOBROWSER=1 heavy cargo build`. A cold Bevy build takes
  several GB of memory, and heavy queues jobs so the machine doesn't run out.
- Gate (the merge train runs this): `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.

## Pictures and running the game: headless only

This machine is the owner's desktop and they are using it. Agents must never put a window on their screen
or take focus.

- Never run the game interactively (`cargo run` with no `--scene`).
- `cargo run -- --scene <name|all> --out <dir>` renders off screen: no window at all (the camera renders to an
  image target), saves the scene's PNGs and contact sheet, and exits. If you touch `src/capture.rs` or
  `src/main.rs`, keep it that way.
- Save shots where your brief says and upload them with `fleetx put-shots`; `shots/` is git-ignored.
