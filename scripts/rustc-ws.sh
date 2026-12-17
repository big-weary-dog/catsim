#!/bin/sh
# Pass-through rustc wrapper for catsim's own crate (build.rustc-workspace-wrapper in .cargo/config.toml).
# It does nothing itself: cargo resolves its path from the checkout, and hashes it into catsim's artifact
# names, so every checkout gets its own catsim binary, test binaries and fingerprints in the shared target dir.
exec "$@"
