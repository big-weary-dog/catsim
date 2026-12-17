// Makes `cargo clippy` in one checkout recheck catsim when the last clippy run in the shared target dir was
// from another checkout (clippy replaces the rustc wrapper in .cargo/config.toml, so its artifacts are
// shared between checkouts). Cargo's own working directory differs per checkout; running cargo from a
// subdirectory only costs an extra recheck.
fn main() {
    println!("cargo::rerun-if-env-changed=PWD");
}
