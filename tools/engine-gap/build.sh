#!/bin/sh
# Builds the MuJoCo folder the probe loads (CATSIM_MUJOCO=<out>): the shim, MuJoCo's own library and the cat's
# MJCF, which is the trainer's (tools/gpu-learn/mjcf.py on the exporter's model.json).
#     tools/engine-gap/build.sh <python with mujoco> <model.json> <out dir>
set -eu
here=$(cd "$(dirname "$0")" && pwd)
py=$1 model=$2 out=$3
mj=$("$py" -c 'import mujoco; print(mujoco.__path__[0])' 2>/dev/null)
mkdir -p "$out"
cp "$mj"/libmujoco.so.* "$out"/
lib=$(basename "$out"/libmujoco.so.*)
gcc -O2 -shared -fPIC -I"$mj/include" -o "$out/libmjcat.so" "$here/mjcat.c" -L"$out" -l:"$lib" -Wl,-rpath,'$ORIGIN'
"$py" "$here/../gpu-learn/mjcf.py" "$model" > "$out/cat31.xml"
