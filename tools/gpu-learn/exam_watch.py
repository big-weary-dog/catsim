"""Judge a training run on the Rust engine while it trains, and stop it by the exam.

At start, every `--every` seconds after, and once when the trainer exits, the run's `last.pt` is copied to `snap-it<N>.pt` and
learned-walk's exam (their `eval.py` on the Rust env: 20 cats × 30 s, start noise `--noise` mrad, its 7 pass
items and the 2 gait items) runs on it. Each verdict goes to `<run>/exam.jsonl` and a line in `--log`. The
snapshot passing the most items, ties broken by the lower gait error (the worst leg's footfall-phase error
plus the worst leg's duty error against the gait table, strides), is kept as `exam-best.pt`.

The stop rule: the trainer (`<run>/pid`) is stopped when a snapshot passes every item, or when `--plateau`
snapshots in a row do not beat `exam-best`; otherwise it runs to its own hours cap.

    LEARN_DIR=<tools/learn> PHYSCAT_LEARN_ENV=<binary> python exam_watch.py <run> --env-args "..." --log hourly.md

Run it niced on a few cores (the exam's env uses 4 threads).
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def circ(x):
    x = x % 1.0
    return min(x, 1.0 - x)


def verdict(s):
    """(items passed, gait error, every item passed, the failed items) of eval.py's summary."""
    items = {**s["pass"], **{f"gait_{k}": v for k, v in s["gait"].items()}}
    ph = [
        circ(s["touchdown_phase"][l] - s["table_touchdown_phase"][l]) if s["touchdown_phase"][l] is not None else 0.5
        for l in s["duty"]
    ]
    du = [abs(s["duty"][l] - s["table_duty"][l]) for l in s["duty"]]
    failed = [k for k, v in items.items() if not v]
    return sum(items.values()), max(ph) + max(du), not failed, failed


def exam(ckpt, a):
    cmd = [sys.executable, os.path.join(os.environ["LEARN_DIR"], "eval.py"), ckpt, "--noise", str(a.noise),
           "--env-args", a.env_args]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    i, j = out.find("{"), out.rfind("}")
    return json.loads(out[i:j + 1]) if i >= 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=float, default=1200.0, help="seconds between snapshots")
    ap.add_argument("--noise", type=int, default=100)
    ap.add_argument("--env-args", default="")
    ap.add_argument("--plateau", type=int, default=3)
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    pid = int(open(os.path.join(a.run, "pid")).read())
    best, stale, last_it = None, 0, None
    first = True
    while True:
        t0 = time.time()
        while not first and alive(pid) and time.time() - t0 < a.every:
            time.sleep(5)
        first = False
        ended = not alive(pid)
        src = os.path.join(a.run, "last.pt")
        snap = None
        for _ in range(3):  # the trainer may be writing last.pt
            try:
                import torch

                ck = torch.load(src, map_location="cpu", weights_only=False)
                snap = os.path.join(a.run, f"snap-it{ck.get('it')}.pt")
                shutil.copyfile(src, snap)
                break
            except Exception:
                time.sleep(10)
        if snap is not None and ck.get("it") != last_it:
            last_it = ck.get("it")
            s = exam(snap, a)
            if s is None:
                rec = {"it": last_it, "error": "exam printed no summary"}
            else:
                n, err, full, failed = verdict(s)
                rec = {"it": last_it, "items": n, "gait_error": round(err, 3), "passes": full, "failed": failed,
                       "falls": s["falls"], "speed": s["mean_speed"], "duty": s["duty"],
                       "touchdown_phase": s["touchdown_phase"]}
                if best is None or (n, -err) > (best[0], -best[1]):
                    best, stale = (n, err), 0
                    shutil.copyfile(snap, os.path.join(a.run, "exam-best.pt"))
                    rec["exam_best"] = True
                else:
                    stale += 1
                stop = "passes" if full else "plateau" if stale >= a.plateau else None
                if stop and alive(pid):
                    os.kill(pid, signal.SIGTERM)
                    rec["stopped"] = stop
                    ended = True
            with open(os.path.join(a.run, "exam.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            if a.log:
                with open(a.log, "a") as f:
                    if "items" in rec:
                        f.write(f"- exam {os.path.basename(os.path.normpath(a.run))} it {rec['it']}: {rec['items']}/9 "
                                f"items, gait error {rec['gait_error']}, falls {rec['falls']}, {rec['speed']} m/s, duty "
                                f"{' '.join(f'{l} {v:.2f}' for l, v in rec['duty'].items())}"
                                f"{', failed ' + ' '.join(rec['failed']) if rec['failed'] else ''}"
                                f"{' (exam-best)' if rec.get('exam_best') else ''}"
                                f"{' (stopped: ' + rec['stopped'] + ')' if rec.get('stopped') else ''}\n")
                    else:
                        f.write(f"- exam it {rec['it']}: {rec['error']}\n")
        if ended:
            break


if __name__ == "__main__":
    main()
