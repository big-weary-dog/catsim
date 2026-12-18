# Cat joint angles over the stride: walk and trot

`assets/reference/cat-gait-angles.json` gives, for walk and trot, the mean and a band (mean ± SD, as
`lo`/`hi`) of every joint the cat's gait drives, at 51 phase points (every 2 % of the limb's stride,
0 = that limb's touchdown). Each curve carries a confidence (`M` measured, `D` combined from several
digitised or measured sources, `E` estimate), its sources and a sentence on how it was made. A
controller or a check can compare the cat's joints against these bands phase by phase.

Plots of every source against the combined band: `plots/walk.svg` and `plots/trot.svg`.

## Files

| file | what |
|---|---|
| `extract.py` | fetches the sources (pinned URLs, sha256-checked), reads the data files, digitises the Halbertsma figures, writes `sources.json`. Needs network, python3 and poppler's `pdftoppm`; no numpy |
| `mat5.py` | minimal MATLAB v5 `.mat` reader (python stdlib) used by `extract.py` |
| `sources.json` | every source's curves, re-phased and converted to the catsim convention (checked in, so nothing below needs the network) |
| `gait-angles-gen.py` | combines `sources.json` into the reference file and the plots; stdlib only |

Rebuild:

```sh
python3 -I docs/reference/gait-angles/extract.py .scratch/cache        # only if a source changes
python3 -I docs/reference/gait-angles/gait-angles-gen.py assets/reference/cat-gait-angles.json docs/reference/gait-angles/plots
```

`tests/gait_angles.rs` checks the file's shape and that the generator reproduces it byte for byte.

## Conventions

Same as `cat-reference.json` `rest_pose`: included angle in degrees, 180 = straight, smaller = more
flexed. Carpus, MCP and MTP read above 180 when dorsiflexed (the paw flat on the ground with the
toes bent up), so the sources' "360 − x" dorsal angles are flipped into that. Scapula is the
shoulder-joint → dorsal-scapula line's tilt from vertical (+ = dorsal border behind the joint), as
`scapula_spine_from_vertical`. Hip is the angle between the pelvis line (iliac crest → hip) and the
femur. Trunk pitch is the pelvis's pitch about its stride mean (+ nose-up); head pitch is from
horizontal (− nose-down). The JSON's `conventions` block repeats this.

## Sources

| source | gives | how read |
|---|---|---|
| Rahmati et al. 2025, J Physiol 603:447 (data: GitHub smarahmati/CatForelimbNeuromechanics, BSD-3) | walk forelimb: scapula, shoulder, elbow, carpus, MCP; mean and SD over 211 cycles of 7 cats | numeric `.mat` file |
| Prilutsky lab trial Ted_046 (data: GitHub smarahmati/Cat-FullBody-Neuromechanics, MIT) | walk hindlimb hip, knee, ankle, MTP and pelvis pitch; one stride at 0.64 m/s | numeric `.npz` file |
| Halbertsma 1983, Acta Physiol Scand Suppl 521 (TU Delft repository scan) | walk hip/knee/ankle: Fig. 10D (0.86 m/s, mean ± SD of 8 cycles), 11D (0.81 m/s, 15 cycles), 3B (0.57 m/s, one stride). Trot: Fig. 4D (treadmill 2.1 m/s, ~10 strides: scapula, elbow, hip, knee), 3D (overground 2.4 m/s, one stride: hip, knee, ankle) | figures digitised at 600 dpi |
| Lecomte et al. 2021, Front Neuroinform 15:712623 | hip, knee, ankle at touchdown and lift-off (mean ± SD, 4 cats) | table; drawn as comparison squares, not used in the curves |
| Day and Jayne 2007 (values as in `cat-reference.json`) | elbow, carpus, knee, ankle at footfall and midstance | comparison squares only |
| Zubair 2016 (via `cat-reference.json`), Rivers et al. 2014 | head carried 10–30° nose-down; head pitch oscillates with the steps (figure only) | head pitch estimate |

## Method

1. Every curve is cut at that limb's touchdown and resampled to 51 points. Rahmati's cycles already
   start at touchdown. Prilutsky's stride is re-phased at its own touchdown event. For the Halbertsma
   figures, touchdown is the author's marked event (dashed lines, toe trace), or for Fig. 4D the knee
   minimum and the elbow peak before the stance yield (half a stride apart in a trot).
2. Halbertsma panels: the dark pixels in each column inside the panel's band give the trace, and the
   panel's own calibration bracket (two ticks, e.g. 150° and 50°) gives the angle. On the averaged
   curves the trace's thickness beyond the line width is the drawn ± SD. On Fig. 4D the middle of the
   bundle of strides is the mean, and half its height ÷ 1.5 is the SD. Accuracy is about ±2°.
3. Combining: the mean of the curves, and sd = √(mean of the sources' own SD² + the spread between
   sources). The band therefore covers cats, speeds and marker sets, not only one cat's
   cycle-to-cycle scatter.
4. Halbertsma's cat ZW (Fig. 3B and 3D) reads 20–48° away from the other cats at every joint: hip
   higher, knee and ankle lower, in both its walk and its trot. That points to that cat's marker
   placement or figure scale, not to its gait, so its curves contribute shape only. Each is shifted to
   the other sources' stride mean, and the shift is printed in the curve's `method`.
5. Trot joints with no open recording (shoulder, carpus, MCP, MTP) are the walk curve time-warped so
   that stance becomes a duty of 0.50 (the middle of the reference trot's 0.34–0.56), with the band
   widened ×1.5. These are marked `E`.

## Known gaps and judgement calls

- **Speeds.** Walk sources span 0.57–0.86 m/s. Rahmati's speed is not stated: its 0.69 s cycle gives
  about 0.65 m/s by Halbertsma's stride-frequency relation. Halbertsma found excursions grow with
  speed, so a slow walk (0.4 m/s) should sit inside the bands but with smaller swings. The open trot
  data are fast trots (2.1 and 2.4 m/s), at the top of the reference trot range.
- **Trot forelimb and trunk.** No open trot recording was found for shoulder, carpus, MCP, MTP, trunk
  or head. The trot scapula takes the shape of Fig. 4D, but Halbertsma's scapula angle is on another
  marker basis, so its stride mean is set to Rahmati's walk mean (`E`). Trunk pitch, roll and head
  pitch reuse the walk entries.
- **Trunk roll.** No measured cat trunk-roll curve was found in any open source, so it is a flat 0
  ± 3° placeholder (`E`).
- **Trunk pitch.** Prilutsky's single stride shows ±8° of pelvis pitch once per stride, which a
  symmetric gait cannot produce, so it is taken as one-sided marker motion. Only the part that
  repeats every step (about ±2.5°) is kept.
- **Hindlimb MTP SD.** None was found, so it borrows the forelimb MCP's SD at the same phase (`E`).
- **Lecomte hip.** Lecomte's hip is ~25° above these curves because their pelvis marker differs; the
  knee and ankle points agree within their SD.
- **Not read.** Halbertsma Fig. 4B (treadmill walk) was skipped because its superimposed strides
  diverge too much to give one bundle. Lecomte 2021's supplementary files could not be downloaded.
  Goslow et al. 1973 is paywalled; its values are in the Medina-González 2026 Zenodo dataset
  (record 18164309), which could be added as further comparison points.
- **MCP convention.** `cat-reference.json` `rest_pose` gives MCP 107° (Day and Jayne), which reads
  as a flexion angle, not as the dorsal angle used here (> 180 = toes bent up). These curves don't
  change `cat-reference.json`, but the two conventions should be reconciled before a check compares
  them.
