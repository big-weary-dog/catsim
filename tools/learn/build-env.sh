#!/bin/sh
# Builds the learning env and keeps this checkout's own copy (.scratch/bin), which train.py, eval.py,
# play.py and course.py use first: the shared build folder's release binary is one file for every
# checkout, so another checkout's build would replace it.
set -e
cd "$(dirname "$0")/../.."
nice cargo build --release --bin physcat-learn-env "$@"
target=$(cargo metadata --format-version 1 --no-deps | python3 -c "import json,sys; print(json.load(sys.stdin)['target_directory'])")
mkdir -p .scratch/bin
cp "$target/release/physcat-learn-env" .scratch/bin/physcat-learn-env.new
mv .scratch/bin/physcat-learn-env.new .scratch/bin/physcat-learn-env
