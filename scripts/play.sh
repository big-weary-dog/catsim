#!/bin/sh
# The owner's play command (docs/play.md): build the play binary from the checkout this script is in,
# then open the game windowed on emperor's desktop, detached from the terminal. Arguments go to the game.
set -eu

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"

# Build. Errors print as usual; the JSON on stdout names the binary and the shared libraries it needs.
msgs=$(cargo play --message-format=json-render-diagnostics)
exe=$(printf '%s\n' "$msgs" | jq -r 'select(.reason == "compiler-artifact" and .target.name == "catsim"
    and .executable != null) | .executable' | tail -n 1)
# Bevy is a shared library in the play build, and it links Rust's std dynamically too.
libs=$(printf '%s\n' "$msgs" | jq -r 'select(.reason == "compiler-artifact" and (.target.kind | index("dylib"))) | .filenames[]
    | select(endswith(".so"))' | xargs -r -n 1 dirname | sort -u | paste -sd:)
libs="$libs:$(rustc --print target-libdir)"

# The learned walk (docs/play.md): the cat walks under the policy unless an engine or policy is named.
case " $* " in
    *" --physcat-policy "*|*" --physcat-engine "*) ;;
    *) [ -f "$repo/assets/walk/policy.bin" ] && set -- --physcat --physcat-policy "$repo/assets/walk/policy.bin" "$@" ;;
esac

log="${TMPDIR:-/tmp}/catsim-play.log"
WAYLAND_DISPLAY=wayland-0 XDG_RUNTIME_DIR=/run/user/1000 BEVY_ASSET_ROOT="$repo" \
    LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    setsid -f "$exe" "$@" >"$log" 2>&1 </dev/null
echo "catsim is starting; its log is $log"
