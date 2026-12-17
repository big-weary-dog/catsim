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

`scripts/play.sh --physcat`, or P in game, swaps the animated cat for the 31-body physics cat (`src/physcat/`,
`docs/design/physcat-prototype.md`): its body stands where the animated cat stood, and the cat mesh follows its
segments. It steps on the reduced-coordinate solver (`src/physcat/aba/`) against the level's real colliders, so
it stands on ledges, steps and slopes. P again brings the animated cat back. O shoves it from the camera's right
(0.5 m/s, `p-push-strong`'s push); I tips it onto its left side and U tips it onto its back (pure torque impulses
through the plant's external-force path). When `src/physcat/getup/`'s down detector fires, the get-up controller
takes over and hands back to stance once the cat is standing again. Move input becomes its commanded speed and
heading, which it ignores until it can walk. The log reports its physics time per frame every 5 s. Add
`--physcat-engine avian` to bring back the 18-body avian cat, which stands on its own flat ground.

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
