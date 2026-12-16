#!/bin/sh
# A physcat optimisation (src/physcat/optimise.rs) in resumable heavy chunks (coupling amendment §6.3):
# each chunk resumes target/physcat/<objective>.cma.ron, runs for a 1500 s budget inside a 1800 s heavy
# limit, saves and exits; the loop starts the next chunk until the generation cap. A chunk prints every
# generation, so heavy never reaps it as idle. A killed chunk loses at most its unsaved generation.
#
# Usage: scripts/physcat-optimise.sh <p0|p1> [--fresh] [--generations <n>]
#   --fresh drops the saved search first; otherwise the loop carries on from it (or starts, if none).
#
# Builds through `heavy` once, then runs a copy of the binary (another checkout's build may replace the
# one in the shared target folder meanwhile), with assets and state in this checkout.
set -eu

usage() { echo "usage: $0 <p0|p1> [--fresh] [--generations <n>]" >&2; exit 2; }
[ $# -ge 1 ] || usage
objective=$1
shift
generations=""
while [ $# -gt 0 ]; do
    case $1 in
        --fresh) fresh=1 ;;
        --generations) [ $# -ge 2 ] || usage; generations="--generations $2"; shift ;;
        *) usage ;;
    esac
    shift
done
repo=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$repo"
if [ "${fresh:-0}" = 1 ]; then
    rm -f "target/physcat/$objective.cma.ron"
fi

# heavy passes cargo's messages and its own lines on one stream: keep the JSON ones.
HEAVY_NOBROWSER=1 heavy cargo build --release -j 4 --message-format=json-render-diagnostics \
    >"$work/build.out"
exe=$(grep '^{' "$work/build.out" | jq -r 'select(.reason == "compiler-artifact"
    and .target.name == "catsim" and .executable != null) | .executable' | tail -n 1)
cp "$exe" "$work/catsim"

chunk=1
while :; do
    echo "chunk $chunk"
    # shellcheck disable=SC2086 # $generations is a flag and its value, or nothing.
    HEAVY_NOBROWSER=1 BEVY_ASSET_ROOT="$repo" heavy --timeout 1800 "$work/catsim" \
        --physcat-optimise "$objective" --resume --budget-s 1500 $generations | tee "$work/chunk.out"
    if grep -q '^DONE' "$work/chunk.out"; then
        break
    fi
    grep -q '^RESUME_NEEDED' "$work/chunk.out" || { echo "chunk $chunk failed" >&2; exit 1; }
    chunk=$((chunk + 1))
done
