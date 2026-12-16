#!/bin/sh
# Clips of a physcat scene (`p-*`, see src/physcat/clips.rs), headless and without a renderer: runs the
# scene once with a record, writes <out>/<scene>-clips.png (a still and the stride footfalls against the
# reference per gait label, with their gait metrics) and each clip's frames, a side-view stick figure over
# its footfall strip, then makes one GIF per clip, <out>/<scene>-<clip>.gif, with ImageMagick `convert`.
#
# Usage: scripts/clips.sh <p-scene> [<out>]    (out defaults to shots/clips)
#
# Builds through `heavy`, then runs a copy of the binary (another checkout's build may replace the one in
# the shared target folder meanwhile), with assets from this checkout.
set -eu

[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: $0 <p-scene> [<out>]" >&2; exit 2; }
scene=$1
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "${2:-$repo/shots/clips}"
out=$(cd "${2:-$repo/shots/clips}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cd "$repo"
# heavy passes cargo's messages and its own lines on one stream: keep the JSON ones.
HEAVY_NOBROWSER=1 heavy cargo build -j 4 --message-format=json-render-diagnostics >"$work/build.out"
exe=$(grep '^{' "$work/build.out" | jq -r 'select(.reason == "compiler-artifact"
    and .target.name == "catsim" and .executable != null) | .executable' | tail -n 1)
cp "$exe" "$work/catsim"

# The binary prints `clip <frames dir> <delay, centiseconds>` per clip.
HEAVY_NOBROWSER=1 BEVY_ASSET_ROOT="$repo" heavy "$work/catsim" --physcat-clips "$scene" --out "$out" \
    >"$work/clips.out"
grep -v '^clip ' "$work/clips.out" || true
echo "wrote $out/$scene-clips.png"
grep '^clip ' "$work/clips.out" | while read -r _ dir delay; do
    gif="$dir.gif"
    # Frames spill to disk past the memory limit, so a long clip cannot exhaust the machine.
    convert -limit memory 512MiB -delay "$delay" -loop 0 "$dir"/*.png -layers Optimize "$gif"
    rm -r "$dir"
    echo "wrote $gif"
done
