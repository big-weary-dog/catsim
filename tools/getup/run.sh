#!/bin/sh
# One get-up training run as a systemd user unit, with an exam of a snapshot every EVERY s (default 1800).
#   tools/getup/run.sh <name> [extra train_getup args...]
# Needs PY (a python with torch, mujoco_warp) and GPU_CAT_MODEL31 (catsim-gpu-export --body 31 model), and
# POOL (fall_pool.py's npz). Snapshots and exams go to .scratch/runs/<name>; BASE copies snapshots there too.
set -e
cd "$(dirname "$0")/../.."
N=$1; shift
R=$PWD/.scratch/runs/$N
mkdir -p $R
ENV="--body 31 --tau-ms 20 --friction 300 1200 --speeds 0 400 --dr --dr-mass 0.1 --dr-latency 2 --pool $POOL --pool-p 0.4 --upright-p 0.3 --getup-log $R/getup.jsonl"
$PY tools/getup/train_getup.py --out $R --envs ${ENVS:-4096} --episode 5 --hours ${HOURS:-4} \
  --skip touch,load_,stance_,swing_,height,pitch,roll,clearance,head_,neck_ --env-args "$ENV" "$@" > $R/stdout.log 2>&1 &
TP=$!
k=0
while kill -0 $TP 2>/dev/null; do
  sleep ${EVERY:-1800} & wait $!
  [ -f $R/last.pt ] || continue
  k=$((k + 1))
  cp $R/last.pt $R/exam$k.pt
  [ -n "$BASE" ] && cp $R/last.pt $BASE/getup-$N-exam$k.pt
  $PY tools/getup/exam.py $R/exam$k.pt --pool $POOL 2>/dev/null | grep '^{' >> $R/exams.jsonl || true
done
