"""Judge a training run on the Rust engine while it trains, and stop it by the exam.

At start, every `--every` seconds after, and once when the trainer exits, the run's `last.pt` is copied to `snap-it<N>.pt` and
learned-walk's exam (their `eval.py` on the Rust env: 20 cats × 30 s, start noise `--noise` mrad, its 7 pass
items and the 2 gait items) runs on it. Each verdict goes to `<run>/exam.jsonl` and a line in `--log`. The
snapshot passing the most items, ties broken by the lower gait error (the worst leg's footfall-phase error
plus the worst leg's duty error against the gait table, strides), is kept as `exam-best.pt`. Each exam also
runs `exam_measures.py` on the same snapshot (head rate and carriage, step width, swing clearance, share at the
cap); its numbers go into the record and the line, with the exam's mean final heading and sideways offset. A watcher restarted on a run picks up `exam-best` from
`exam.jsonl`.

With `--nose LO HI` the head's median nose-down carriage in space (`exam_measures`, degrees) counts as one more
item: it ranks snapshots and a pass needs it too.

With `--prior-rank` (the walk prior's runs) the gait table's two items are left out: snapshots rank by the
7 pass items, then by how many of `exam_measures`' literature checks are in band, and a run stops on the
plateau only (no clock asks for the table's gait, so passing every item is no reason to stop).

With `--stop-exam` each snapshot also takes `stop_exam.py` (stand, then 10 walk/stop cycles on the same env);
its record goes in as `stop` and its numbers into the line. It does not rank snapshots.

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


def measures(ckpt, a):
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "exam_measures.py"), ckpt,
           "--noise", str(a.noise), "--env-args", a.env_args]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()
    try:
        return json.loads(out[-1])
    except (IndexError, ValueError):
        return None


def stop_exam(ckpt, a):
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "stop_exam.py"), ckpt,
           "--env-args", a.env_args]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()
    try:
        return json.loads(out[-1])
    except (IndexError, ValueError):
        return None


def stop_line(s):
    if not s:
        return ""
    return (f"; start/stop {'PASS' if s['pass'] else 'fail'}: falls {s['falls']}, stand drift max "
            f"{s['stand_drift_cm']['max']} cm, stop drift max {s['stop_drift_cm']['max']} cm, halt median "
            f"{s['stop_dist_cm']['median']} cm, walk {s['walk_speed']} m/s")


def nose_ok(m, a):
    """1 when the median nose-down carriage is inside `--nose` (0 without the option)."""
    if not a.nose:
        return 0
    c = (m or {}).get("head_nose_down_deg", {}).get("median")
    return int(c is not None and a.nose[0] <= c <= a.nose[1])


def measures_line(m):
    if not m:
        return ""
    r, c, w, k = m["head_rate_deg_s"], m["head_nose_down_deg"], m["step_width_mm"], m["swing_clearance_mm"]
    return (f"; head rate p90 pitch/yaw/roll {r['pitch']['p90']}/{r['yaw']['p90']}/{r['roll']['p90']} °/s, "
            f"nose-down {c['median']}° ({c['p10']}..{c['p90']}), step width fore/hind {w['fore']}/{w['hind']} mm, "
            f"swing clearance fore/hind {k['fore']['median']}/{k['hind']['median']} mm, at cap {m['share_at_cap']}")


def rank(r, a):
    """A snapshot's rank: its items, plus the nose band's with --nose, plus its literature checks in band with
    --prior-rank (a pair: items first)."""
    m = r.get("measures")
    if a.prior_rank:
        return r["items"] + ((m or {}).get("literature_in_band") or 0) / 10.0
    return r["items"] + nose_ok(m, a)


def literature_line(m):
    if not m or "literature" not in m:
        return ""
    lit, b = m["literature"], m["back_deg"]
    return (f"; literature {m['literature_in_band']}/3: order LF/RH/RF {lit['footfall_order']['phase_LF_RH_RF']}, "
            f"pelvis bob {lit['pelvis_bob_mm']['value']} mm; back trunk/spine 1-5 mean "
            f"{'/'.join(str(v['mean']) for v in b.values())}°")


def ckpt_std(ck):
    """Mean and max action std over dims from a checkpoint's log_std (rounded to 4 decimals)."""
    ls = (ck or {}).get("net", {}).get("log_std")
    if ls is None:
        return None, None
    s = ls.detach().float().exp()
    return round(float(s.mean()), 4), round(float(s.max()), 4)


def train_metrics(run_dir, target_it=None):
    """Latest ep_ret, imit_pose, imit_paw from <run_dir>/train.jsonl at or before target_it."""
    path = os.path.join(run_dir, "train.jsonl")
    out = {"ep_ret": None, "imit_pose": None, "imit_paw": None}
    if not os.path.exists(path):
        return out
    chosen = None
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "ep_ret" not in r:
                    continue
                if target_it is None or r.get("it", -1) <= target_it:
                    chosen = r
    except OSError:
        return out
    if chosen is not None:
        out["ep_ret"] = round(float(chosen["ep_ret"]), 3)
        tr = chosen.get("track") or {}
        if "imit_pose" in tr and tr["imit_pose"] is not None:
            out["imit_pose"] = round(float(tr["imit_pose"]), 4)
        if "imit_paw" in tr and tr["imit_paw"] is not None:
            out["imit_paw"] = round(float(tr["imit_paw"]), 4)
    return out


def train_metrics_line(rec):
    """Format std mean/max, ep_ret and imit_pose/imit_paw for hourly.md exam lines."""
    sm, sx = rec.get("std_mean"), rec.get("std_max")
    std_s = f"{sm:.4f}/{sx:.4f}" if sm is not None and sx is not None else "-/-"
    ret_s = f"{rec['ep_ret']:.2f}" if rec.get("ep_ret") is not None else "-"
    ip = f"{rec['imit_pose']:.4f}" if rec.get("imit_pose") is not None else "-"
    iw = f"{rec['imit_paw']:.4f}" if rec.get("imit_paw") is not None else "-"
    return f"; std {std_s}, ep_ret {ret_s}, imit pose/paw {ip}/{iw}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=float, default=1200.0, help="seconds between snapshots")
    ap.add_argument("--noise", type=int, default=100)
    ap.add_argument("--env-args", default="")
    ap.add_argument("--plateau", type=int, default=3)
    ap.add_argument("--log", default="")
    ap.add_argument("--prior-rank", action="store_true",
                    help="rank by the 7 pass items, then the literature checks; stop on the plateau only")
    ap.add_argument("--nose", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="the median nose-down carriage band, degrees, as one more item")
    ap.add_argument("--stop-exam", action="store_true", help="also run stop_exam.py on each snapshot")
    a = ap.parse_args()
    pid = int(open(os.path.join(a.run, "pid")).read())
    best, stale, last_it = None, 0, None
    log = os.path.join(a.run, "exam.jsonl")
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line)
            if "items" in r:
                last_it = r["it"]
                n = rank(r, a)
                if best is None or (n, -r["gait_error"]) > (best[0], -best[1]):
                    best, stale = (n, r["gait_error"]), 0
                else:
                    stale += 1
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
            std_mean, std_max = ckpt_std(ck)
            tm = train_metrics(a.run, target_it=last_it)
            extra = {"std_mean": std_mean, "std_max": std_max, **tm}
            s = exam(snap, a)
            if s is None:
                rec = {"it": last_it, "error": "exam printed no summary", **extra}
            else:
                items, err, full, failed = verdict(s)
                m = measures(snap, a)
                if a.prior_rank:
                    items, err = sum(s["pass"].values()), 0.0
                    failed = [k for k, v in s["pass"].items() if not v]
                    full = False
                n = rank({"items": items, "measures": m}, a)
                if a.nose and not nose_ok(m, a):
                    full, failed = False, failed + ["nose"]
                rec = {"it": last_it, "items": items, "gait_error": round(err, 3), "passes": full, "failed": failed,
                       "falls": s["falls"], "speed": s["mean_speed"], "duty": s["duty"],
                       "touchdown_phase": s["touchdown_phase"], "measures": m,
                       "heading_deg": s.get("mean_final_heading_deg"), "sideways_m": s.get("mean_abs_sideways_m"),
                       "literature_in_band": (m or {}).get("literature_in_band"), **extra}
                if a.stop_exam:
                    rec["stop"] = stop_exam(snap, a)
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
                        f.write(f"- {time.strftime('%H:%M')} exam {os.path.basename(os.path.normpath(a.run))} it {rec['it']}: "
                                f"{rec['items']}/{7 if a.prior_rank else 9} "
                                f"items, gait error {rec['gait_error']}, falls {rec['falls']}, {rec['speed']} m/s, duty "
                                f"{' '.join(f'{l} {v:.2f}' for l, v in rec['duty'].items())}"
                                f"{', failed ' + ' '.join(rec['failed']) if rec['failed'] else ''}"
                                f"{(', nose in band' if nose_ok(m, a) else '') if a.nose else ''}"
                                f"{measures_line(rec['measures'])}"
                                f"{literature_line(rec['measures'])}"
                                f", final heading {rec['heading_deg']}°, sideways {rec['sideways_m']} m"
                                f"{stop_line(rec.get('stop'))}"
                                f"{train_metrics_line(rec)}"
                                f"{' (exam-best)' if rec.get('exam_best') else ''}"
                                f"{' (stopped: ' + rec['stopped'] + ')' if rec.get('stopped') else ''}\n")
                    else:
                        f.write(f"- exam it {rec['it']}: {rec['error']}{train_metrics_line(rec)}\n")
        if ended:
            break


if __name__ == "__main__":
    main()
