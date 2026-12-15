#!/bin/sh
# Analysis sheets for every lab scene (`a-*`, see src/analysis/sheet), headless: each scene runs with
# `--telemetry` once as captured (one physics step per frame) into <out>/capture/ and once with
# `--fixed-hz 64` into <out>/fixed-64/, then <out>/index.md lists the sheets with their pass counts.
#
# Usage: scripts/sheets.sh <out>
#
# Builds through `heavy`, then runs a copy of the binary (another checkout's build may replace the one in
# the shared target folder meanwhile), with assets from this checkout.
set -eu

[ $# -eq 1 ] || { echo "usage: $0 <out>" >&2; exit 2; }
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cd "$repo"
# heavy passes cargo's messages and its own lines on one stream: keep the JSON ones.
HEAVY_NOBROWSER=1 heavy cargo build -j 4 --message-format=json-render-diagnostics >"$work/build.out"
exe=$(grep '^{' "$work/build.out" | jq -r 'select(.reason == "compiler-artifact"
    and .target.name == "catsim" and .executable != null) | .executable' | tail -n 1)
cp "$exe" "$work/catsim"

game() {
    HEAVY_NOBROWSER=1 BEVY_ASSET_ROOT="$repo" heavy "$work/catsim" "$@"
}

# An unknown scene makes the game list the known ones.
scenes=$(game --scene '?' --out "$work/list" 2>&1 | sed -n 's/.*known scenes: //p' \
    | tr ',' '\n' | tr -d ' ' | grep '^a-' || true)
[ -n "$scenes" ] || { echo "no a-* scenes found" >&2; exit 1; }

failed=0
for run in capture fixed-64; do
    mkdir -p "$out/$run"
    for scene in $scenes; do
        set -- --scene "$scene" --out "$out/$run" --telemetry
        [ "$run" = fixed-64 ] && set -- "$@" --fixed-hz 64
        echo "== $run $scene"
        game "$@" >"$out/$run/$scene.log" 2>&1 || {
            echo "   failed; see $out/$run/$scene.log" >&2
            failed=$((failed + 1))
        }
    done
done

# One row per scene: passed / scored for each run, linked to its sheet.
cell() {
    json="$out/$1/$2-analysis.json"
    if [ -f "$json" ]; then
        jq -r --arg png "$1/$2-analysis.png" \
            '"[\(map(select(.pass)) | length) / \(length)](\($png))"' "$json"
    else
        echo "missing"
    fi
}
total() {
    cat "$out/$1"/*-analysis.json 2>/dev/null | jq -s -r 'add // [] | "\(map(select(.pass)) | length) / \(length)"'
}
{
    echo "# Analysis sheets"
    echo
    echo "Metrics passing per scene, as captured (one physics step per frame) and at 64 Hz physics."
    echo "Each cell links to the scene's sheet."
    echo
    echo "| scene | as captured | 64 Hz physics |"
    echo "|---|---|---|"
    for scene in $scenes; do
        echo "| $scene | $(cell capture "$scene") | $(cell fixed-64 "$scene") |"
    done
    echo "| **all** | $(total capture) | $(total fixed-64) |"
} >"$out/index.md"
echo "wrote $out/index.md"
[ "$failed" -eq 0 ] || { echo "$failed runs failed" >&2; exit 1; }
