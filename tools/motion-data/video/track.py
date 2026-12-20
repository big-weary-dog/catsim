"""Cut a segment of a downloaded clip and run SuperAnimal-Quadruped (DeepLabCut 3, CPU) on it.

usage: track.py NAME SRC START_S DUR_S [OUT_FPS] [WIDTH]
Writes seg/NAME.mp4 and tracks/NAME.h5 (DLC output) under $WORK (default: cwd).
Needs: deeplabcut 3.0.3 in the running python, ffmpeg path in $FFMPEG.
"""
import os, subprocess, sys, shutil, glob

name, src, t0, dur = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
fps = sys.argv[5] if len(sys.argv) > 5 else "0"
width = sys.argv[6] if len(sys.argv) > 6 else "960"
ff = os.environ["FFMPEG"]
os.makedirs("seg", exist_ok=True); os.makedirs("tracks", exist_ok=True)
vf = f"scale='min({width},iw)':-2" + (f",fps={fps}" if fps != "0" else "")
seg = f"seg/{name}.mp4"
subprocess.run([ff, "-y", "-v", "error", "-ss", t0, "-t", dur, "-i", src, "-vf", vf, "-an", "-crf", "14", seg], check=True)
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
import deeplabcut
tmp = f"tracks/_{name}"
deeplabcut.video_inference_superanimal([seg], "superanimal_quadruped", model_name="hrnet_w32",
    detector_name="fasterrcnn_resnet50_fpn_v2", video_adapt=False, dest_folder=tmp,
    max_individuals=1, device="cpu", pcutoff=0.1)
h5 = [f for f in glob.glob(f"{tmp}/*.h5") if "_before_adapt" in f or True][0]
shutil.copy(h5, f"tracks/{name}.h5"); shutil.rmtree(tmp, ignore_errors=True)
print("done", name)
