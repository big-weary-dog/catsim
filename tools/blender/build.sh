#!/bin/sh
# Rebuilds assets/cat/cat.glb: rewrites assets/cat/skeleton.json from the game's BONES, then runs
# tools/blender/cat_body.py in a headless Blender (BLENDER, default ~/.local/bin/blender; the script pins
# its version). Run from the checkout root.
set -eu
BLENDER=${BLENDER:-$HOME/.local/bin/blender}
HEAVY_NOBROWSER=1 CATSIM_WRITE_SKELETON=1 heavy cargo test -q --lib cat::glb::tests::skeleton_json_is_current
"$BLENDER" -b --factory-startup --python-exit-code 1 --python tools/blender/cat_body.py
