"""Screen web videos for side-on cat segments before the (slow) keypoint tracker runs.

usage: screen.py LIST.tsv OUTDIR [--max-s 300] [--threads 4]
LIST.tsv rows: url-or-id, duration s, title, gait hint (more columns are ignored). A bare id is a Dailymotion id.

Per video: yt-dlp downloads at most --max-s seconds at <= 480p; ffmpeg samples it at 4 fps, 320 px wide; torchvision's
COCO Faster R-CNN (MobileNet-v3, 320 px) finds the cat. A sample is side-on when there is exactly one cat box
(score >= 0.6), at least 18 % of the frame wide, at least 1.25 times as wide as it is tall, and not touching the left or
right edge. A segment is a run of side-on samples at least 2 s long (gaps of one sample allowed). The video is kept
(OUTDIR/keep/ID.mp4) only if it has a segment; OUTDIR/screen.jsonl gets one row per video either way, with the segments
(start, end s, median box width over frame width, box centre travel over the segment in box widths).
A segment that is a cat sitting side-on still passes here: the tracker and the gait checks decide what moves.
"""
import argparse, time, json, os, subprocess, sys, glob
import numpy as np

SR = 4.0  # samples per second


def frames(ff, path, max_s):
    p = subprocess.run([ff, "-v", "error", "-t", str(max_s), "-i", path, "-vf", f"fps={SR},scale=320:-2",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    probe = subprocess.run([ff, "-v", "error", "-t", "0.01", "-i", path, "-vf", "scale=320:-2", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-frames:v", "1", "-"], capture_output=True, check=True)
    h = len(probe.stdout) // (320 * 3)
    n = len(p.stdout) // (320 * h * 3)
    return np.frombuffer(p.stdout[:n * 320 * h * 3], np.uint8).reshape(n, h, 320, 3)


def segments(boxes, W):
    ok = []
    for b in boxes:
        if len(b) != 1:
            ok.append(False); continue
        x0, y0, x1, y1 = b[0]
        w, h = x1 - x0, y1 - y0
        ok.append(w >= 0.18 * W and w >= 1.25 * h and x0 > 2 and x1 < W - 2)
    ok = np.array(ok + [False])
    for i in range(1, len(ok) - 1):  # bridge single-sample gaps
        if not ok[i] and ok[i - 1] and ok[i + 1]:
            ok[i] = True
    out, s = [], None
    for i, v in enumerate(ok):
        if v and s is None:
            s = i
        if not v and s is not None:
            if (i - s) / SR >= 2.0:
                bs = [boxes[j][0] for j in range(s, i) if len(boxes[j]) == 1]
                ws = np.array([b[2] - b[0] for b in bs]); cx = np.array([(b[0] + b[2]) / 2 for b in bs])
                out.append({"t0": round(s / SR, 2), "t1": round(i / SR, 2), "w": round(float(np.median(ws)) / W, 3),
                            "travel": round(float(abs(cx[-1] - cx[0]) / np.median(ws)), 2)})
            s = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list"); ap.add_argument("out")
    ap.add_argument("--max-s", type=float, default=300); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pace", type=float, default=0, help="least seconds between downloads (YouTube: 30)")
    a = ap.parse_args()
    import torch, torchvision, imageio_ffmpeg
    torch.set_num_threads(a.threads)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    m = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT").eval()
    CAT = 17  # COCO category id
    os.makedirs(f"{a.out}/keep", exist_ok=True); os.makedirs(f"{a.out}/tmp", exist_ok=True)
    log = f"{a.out}/screen.jsonl"
    done = {json.loads(l)["id"] for l in open(log)} if os.path.exists(log) else set()
    last = 0.0
    for line in open(a.list):
        c = line.rstrip("\n").split("\t")
        vid = c[0]
        url = vid if "://" in vid else f"https://www.dailymotion.com/video/{vid}"
        key = vid.split("v=", 1)[1].split("&")[0] if "v=" in vid else vid.rsplit("/", 1)[-1]
        if key in done:
            continue
        row = {"id": key, "url": url, "title": c[2] if len(c) > 2 else "", "hint": c[3] if len(c) > 3 else ""}
        for f in glob.glob(f"{a.out}/tmp/*"):
            os.remove(f)
        wait = last + a.pace - time.time()
        if wait > 0:
            time.sleep(wait)
        last = time.time()
        r = subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f",
                            "best[height<=480]/bv*[height<=480]/best", "--download-sections", f"*0-{int(a.max_s)}",
                            "--ffmpeg-location", ff, "-o", f"{a.out}/tmp/{key}.%(ext)s", url],
                           capture_output=True, text=True)
        got = glob.glob(f"{a.out}/tmp/{key}.*")
        if r.returncode or not got:
            row["error"] = (r.stderr.strip().splitlines() or ["no file"])[-1][:200]
        else:
            try:
                F = frames(ff, got[0], a.max_s)
                boxes = []
                with torch.no_grad():
                    for i in range(0, len(F), 16):
                        x = torch.from_numpy(F[i:i + 16].copy()).permute(0, 3, 1, 2).float() / 255
                        for o in m(list(x)):
                            k = (o["labels"] == CAT) & (o["scores"] >= 0.6)
                            boxes.append(o["boxes"][k].tolist())
                row["seconds"] = round(len(F) / SR, 1)
                row["cat_share"] = round(sum(1 for b in boxes if b) / max(1, len(boxes)), 3)
                row["segments"] = segments(boxes, F.shape[2])
                if row["segments"]:
                    os.replace(got[0], f"{a.out}/keep/{key}{os.path.splitext(got[0])[1]}")
            except subprocess.CalledProcessError as e:
                row["error"] = str(e)[:200]
        with open(log, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(key, row.get("error") or f"{len(row['segments'])} seg", flush=True)


if __name__ == "__main__":
    main()
