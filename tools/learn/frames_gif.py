"""Turns a capture scene's numbered frames (<dir>/<scene>-<n>.png) into a GIF and an 8-frame sheet
(<dir>/<scene>.gif, <dir>/<scene>-sheet8.png), for the tape scenes' clips (no ffmpeg on this machine).

    tools/learn/.venv/bin/python tools/learn/frames_gif.py <dir> tape-side tape-34 [--fps 20 --width 640]
"""

import argparse
import glob
import os
import re

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--width", type=int, default=640)
    a = ap.parse_args()
    for sc in a.scenes:
        fs = [f for f in glob.glob(f"{a.dir}/{sc}-*.png") if re.fullmatch(rf"{re.escape(sc)}-\d+\.png", os.path.basename(f))]
        fs.sort(key=lambda f: int(re.findall(r"(\d+)\.png$", f)[0]))
        first = Image.open(fs[0])
        size = (a.width, round(first.height * a.width / first.width))
        ims = [Image.open(f).convert("RGB").resize(size) for f in fs]
        ims[0].save(f"{a.dir}/{sc}.gif", save_all=True, append_images=ims[1:], duration=round(1000 / a.fps), loop=0)
        picks = ims[:: max(1, len(ims) // 8)][:8]
        sheet = Image.new("RGB", (size[0] * 2, size[1] * 4), (255, 255, 255))
        for k, im in enumerate(picks):
            sheet.paste(im, ((k % 2) * size[0], (k // 2) * size[1]))
        sheet.save(f"{a.dir}/{sc}-sheet8.png")
        print(sc, len(fs), "frames", os.path.getsize(f"{a.dir}/{sc}.gif") // 1024, "KB")


if __name__ == "__main__":
    main()
