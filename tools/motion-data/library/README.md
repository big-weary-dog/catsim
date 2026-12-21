# Motion library: clips the cat imitates

One JSON per clip in `tools/track/walk-ref.json`'s per-frame format, labelled by skill and speed. Only the
index and the replay check live in git; the clips and their contact sheets (about 150 MB) are in the fleet's
baselines, `~/.fleet/catsim/baselines/motion-library/` (`<skill>/<name>.json`, `sheets/<name>.png`,
`exam/<name>.json`).

- `index.json`: every clip (name, skill, path under the library, seconds, speed, net speed, turn rate, strides,
  stride frequency, duty, footfall phases, source file) and the seconds of each label over the whole source.
- `exam.json`, `exam.md`: the replay check per clip (rows in band, the verdict, the rows out of band).

## Batch 1: MANN dog motion capture, retargeted

Source: Zhang, Starke, Komura, Saito 2018, "Mode-adaptive neural networks for quadruped motion control"
(`https://starke-consult.de/AI4Animation/SIGGRAPH_2018/MotionCapture.zip`, 51 BVH files, 41 min at 60 Hz,
CC BY-NC 4.0; the owner's call: use as-is). The method is in `tools/motion-data/mann/retarget.py`'s docstring:
limb-length scaling (fore and hind ratios), Froude time scaling, the step width set to the cat's, planted paws
held on the floor through whole-body IK on the 31-body cat.

Rebuild (CPU, about 1 min, then about 1 min for the check and 10 for the sheets):

    python tools/motion-data/mann/retarget.py <unzipped MotionCapture dir> --out <library> \
        --skills walk,trot,canter,gallop,pace,stand --jobs 8
    python tools/motion-data/mann/exam.py <library>
    python tools/motion-data/mann/sheet.py <library>/<skill>/*.json --out <library>/sheets

The model is the exporter's (`catsim-gpu-export --body 31 model`, `GPU_CAT_MODEL31`); the scripts need
`mujoco`, `numpy`, `matplotlib` and CPU `torch`.

| skill | clips | minutes | rows in band | clips in band |
|---|---|---|---|---|
| walk | 24 | 0.82 | 211/456 | 0 |
| pace | 46 | 2.25 | 33/138 | 0 |
| trot | 6 | 0.21 | 17/30 | 0 |
| canter, gallop | 14 | 0.31 | 62/98 | 1 |
| stand | 112 | 6.82 | 342/672 | 0 |

A clip is in band when every row of its skill's check is (bands from `assets/reference/cat-reference.json`;
pace has no published cat band, so only its slip and step width count). What fails is mostly the dog: walks
pitch the head (median 19 deg peak to peak, band 1-5) and back (14 deg, band 0-5) while sniffing and turning,
and step faster than the cat's cadence law at their speed; fore paws slip in stance (walk median 4 mm, band 0-3) where the cat's scapula and forearm limits cannot follow the dog's head-down reach; the stand's hock is more open (128 deg, band
108-122); the gallop's duty is low (0.25, band 0.29-0.44). This dog paces at moderate speed and trots for only
16 s of the 41 min. Sit (3.3 min) and lie (3.6 min) are labelled but not yet cut.

Labels come from the footfall pattern per LH stride (walk, trot, pace, canter, gallop) and from the girdle
heights while the dog stays put (stand, sit, lie); a stride with a paw above 0.20 m, the root 0.08 m over its
running median or 0.2 s with no paw down is a jump, not a gait (one jump had been labelled gallop); see `retarget.py`.

Fit per clip (`mann/fit.py`, report `~/.fleet/catsim/reports/motion-data/dog-fit.md`): replayed on the plant, with the
reference walk as the yardstick, 0 of 24 dog walks, 2 of 6 trots and 7 of 14 gallops both follow (paw reach, skate,
penetration) and stay within one band width of every cat band. Use dog clips only where that table says they fit.
