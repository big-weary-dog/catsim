# Playing catsim

The owner's play command, from any catsim checkout:

```sh
scripts/play.sh
```

It builds that checkout's code and opens the game in a window on emperor's desktop, detached, so the
terminal is free straight away. Arguments go to the game. The game's log is `/tmp/catsim-play.log`, and
tuning saved in game goes to that checkout's `assets/tuning`.

Agents never run this: they stay headless (`--scene`, see AGENTS.md).

## The physics cat

`scripts/play.sh` starts with the learned walk on (`assets/walk/policy.bin`; `--physcat --physcat-policy <file>`
names another). The 31-body physics cat (`src/physcat/`, `docs/design/physcat-prototype.md`) replaces the
animated cat and walks under the policy: the cat mesh follows its segments, and the hidden animated cat is
carried under it for the camera. It steps on the reduced-coordinate solver (`src/physcat/aba/`) against the
level's real colliders. P again brings the animated cat back; without a policy file P does nothing. Move input
becomes its asked speed and heading, and O shoves it from the camera's right (0.5 m/s). The log reports its
physics time per frame every 5 s.

## The open floor

`scripts/play.sh --open-floor` starts on a large flat ground (120 m square) with no boxes, stairs, marks or
goals, and the same physics cat and learned walk as above; WASD walks it. The flag loads
`assets/courses/open-floor.ron` instead of the home course. `shipped_policy_walks_on_the_open_floor`
(`src/physview.rs`) checks that the shipped policy walks 10 s on it without falling.

## Why it is fast

After a one-line change in `src/` the rebuild takes about 1.5 s and the window is up about 1 s later; with
nothing changed the build check takes a quarter of a second. Most of the rebuild is compiling catsim
itself (about 0.75 s) and linking it (about 0.5 s).

- It builds the `play` profile (`cargo play`, an alias in `.cargo/config.toml`). It turns on the `dev`
  feature, which links Bevy as one shared library (`bevy/dynamic_linking`), so a change relinks a small
  binary instead of all of Bevy, and it drops debug info from catsim's own code.
- The `play` profile builds into its own folder of the shared target dir, so worker trees' and the gate's
  debug builds never overwrite it, and Cargo's per-crate locks mean it doesn't wait for theirs.
- Rust links with `rust-lld` by default on x86-64 Linux since rustc 1.90 (this machine has 1.100), the
  fastest linker available without installing one.
- Release builds, `cargo build`, `cargo test` and the gate never use the `dev` feature or the `play`
  profile.

The first play build in a fresh target dir compiles all of Bevy again (about 4 minutes at 4 jobs),
because shared-library Bevy is built differently from the debug builds.
