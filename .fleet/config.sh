# Fleet settings for catsim (Rust + Bevy). Run by Helm, not a coordinator.
FLEET_BASE=main
# Format, lint and tests, through heavy: a cold Bevy build takes ~3 min and several GB.
FLEET_GATE="HEAVY_NOBROWSER=1 HEAVY_MEM_MAX=7G heavy sh -c 'cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test'"
# Workers run on emperor: it has the Rust toolchain and the GPU (RTX 4070) the game renders on.
FLEET_NEEDS=gpu
