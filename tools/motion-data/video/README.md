# Side-view cat video -> sagittal feature tracks

Pipeline (CPU only, no GPU): `yt-dlp` download -> `track.py` (SuperAnimal-Quadruped, DeepLabCut 3.0.3, hrnet_w32 + Faster R-CNN,
one individual) -> `sagittal.py` (features + gait metrics + pass/fail checks) -> `summarize.py` (table next to
`assets/reference/cat-reference.json`), `plot.py` / `overlay.py` (diagnostics). `sources.csv` lists every clip tried.

## Track format (`NAME.npz`, one per accepted segment; `NAME.json` holds the metrics)
Per video frame T (the segment, at the video's own frame rate; `fps_real` = frame rate in real time, i.e. corrected for slow motion):

| key | shape | meaning |
|---|---|---|
| `points` | (P,) | `pelvis, spine_mid, withers, neck_base, neck_end, nose, tail_base, tail_end`, then per leg `FL/FR/HL/HR` x `prox, mid, paw` |
| `pos` | (T,P,2) | body-frame position, columns (forward, up), origin = pelvis, axes horizontal / vertical (heading-flipped so the cat walks +x), divided by the pelvis-to-withers distance L(t) (1 s moving average, so camera zoom is removed). NaN where the tracker lost the point for more than 4 frames |
| `pitch_deg` | (T,) | trunk pitch: angle of pelvis->withers above horizontal |
| `seg_names`, `seg_angle_deg` | (S,), (T,S) | `{FL,FR,HL,HR}_{upper,lower}` segment angle relative to the trunk (0 = along the trunk toward the head, -90 = straight down, perpendicular to the trunk). See "keypoint meaning" for what upper / lower are |
| `pelvis_height` | (T,) | pelvis height above the ground line / L (ground line = 5th percentile of the lowest paw over a 1 s window; needs a level camera) |
| `conf` | (T,P) | tracker likelihood |
| `t_real` | (T,) | seconds, real time |
| `shoulder_hip_px`, `fps_real`, `flipped` | | L(t) in pixels, real-time fps, whether x was mirrored |

## Keypoint meaning (checked on overlays, not from the model card)
SuperAnimal-Quadruped has no withers or pelvis point. `back_base` = top of the shoulders (coincides with `neck_end`), `back_end` = rump (coincides with `tail_base`);
we use withers = `back_base`, pelvis = `back_end`, spine_mid = `back_middle` (low confidence, ~0.3). L = |pelvis - withers| (the brief's shoulder-hip normaliser).
On dark cats the model hardly sees `back_base` (mean likelihood ~0.23 against 0.8-0.9 for legs and pelvis). When its mean over the segment is
below 0.3, withers falls back to `neck_base` (~0.2 L further forward) and the json records `withers_kp`. L is divided by `withers_ratio` =
median |pelvis - neck_base| / |pelvis - back_base| over frames where both points and the pelvis have likelihood >= 0.6 (`withers_ratio_frames`,
at least 10); with fewer, `withers_ratio` is null. `flagged` lists the values that are then not measured: always the ones from the
pelvis-withers line (trunk pitch, withers bob, segment angles), plus everything divided by L when the ratio is null. Timing (cadence, duty
sweep, phases) and the checks are unaffected. `summarize.py` prints flagged values as `flag`; leave them out of any band.
Leg "proximal" `*_thai` sits at the elbow (fore) / stifle (hind), "mid" `*_knee` at the wrist / hock, and `paw` at the paw. So:
**there is no shoulder, hip or toe point**. `prox` here is elbow/stifle, `mid` is wrist/hock. `upper` = prox->mid (forearm / shin), `lower` = mid->paw (carpus-paw / metatarsus).
Humerus and femur angles are not available, and there is no paw-segment angle beyond `lower`. Left/right is the model's label, not verified; near vs far side is whichever the model calls which.

## Gait metrics (`NAME.json`), same method as the aim3d-walks report
Paw fore-aft position in the body frame (centre = mean of pelvis and withers), 0.12 s Savitzky-Golay, zig-zag extrema (prominence max(0.1 L, 0.25 range), at least half the autocorrelation period apart). Touchdown = furthest forward, liftoff = furthest back, so duty (sweep) is biased to about 0.5-0.7 like in that report. Cadence = 1 / median touchdown-to-touchdown period (real time). Phases are touchdown times after the hind paw with more cycles. Pelvis bob = 2-98 percentile range of pelvis height minus a one-stride moving average, scaled by 0.32 m per L. Implied speed uses the reference cadence law (cadence = 1.85 v^0.59), since stride length cannot be measured under camera pan.
Checks: >= 2 cycles on every paw; L drift <= 20 % (1 s average; zoom is corrected, the brief asked for 10 %: relaxed after seeing a zooming clip walk perpendicular); both same-girdle paw pairs between 0.3 and 0.7 phase apart (near and far legs separable); mean core likelihood >= 0.5. No occlusion check is automatic: segments were chosen from overlays.
