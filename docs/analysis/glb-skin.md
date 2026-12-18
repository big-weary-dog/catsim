# The glb body's skin under the scenes' poses

Date: 2026-12-18. Produced by the two ignored `analysis::shape` checks on the glb body
(`cargo test --release glb_skin -- --ignored`). Both still fail, so the glb stays behind
`CATSIM_BODY=glb` and the lofted body stays the default. The gates are unchanged: a triangle edge
may stretch to 0.70–1.40 of its rest length, and a face's normal must stay within 90° of where its
bones carry it (cosine 0–1), in every frame of every `a-*` scene.

The glb is skinned exactly as the lofted body is, by the same CPU dual-quaternion blend, in the game
and in these checks.

## How the body is built for skinning

- The trunk (with the neck, the tail and the head), each side's legs, and each side's paws are separate
  closed pieces of skin. Each piece sinks into the one above it with no fillet, as the lofted body's
  tubes do: skin joining a leg to the trunk tears as the leg swings, and skin joining a paw to its leg
  folds as the foot bends.
- Leg and paw skin is weighted along its chain, as the lofted body's limb tubes are. Each vertex goes to
  the bone between the two joint planes it lies between (each plane bisects its joint's two bones). It
  is shared across a plane within 0.35 of each bone's length, half and half on the plane. A leg's foot
  bone ends the leg without bending into the paw.
- Trunk skin is shared softly between neighbouring regions of the skin graph.

The proportion measures (`analysis::shape`) count only the glb's outer surface, what a camera sees.
They drop the triangles whose three corners all lie inside another piece. A test checks that the side
and front silhouettes of the outer surface match those of every triangle pixel for pixel. The lofted
body is measured whole, as before.

## Where it fails

Worst value per scene, with the section of the analysis tube it lies in and how many frames fail.

### Edge stretch (gate 0.70–1.40)

| scene | worst | where | frames failing |
|---|---|---|---|
| a-walk | 1.638 | hind_leg_l section 2 | 217 of 420 |
| a-trot | 1.638 | hind_leg_l section 2 | 176 of 300 |
| a-gallop | 1.787 | foreleg_r section 5 | 236 of 300 |
| a-prowl | 1.819 | torso section 6 | 358 of 420 |
| a-charge | 0.294 | torso section 6 | 108 of 195 |
| a-jump-ledge | 0.294 | torso section 6 | 102 of 204 |
| a-jump-long | 1.852 | foreleg_r section 5 | 209 of 273 |
| a-drop-05 | 1.749 | torso section 6 | 115 of 171 |
| a-drop-10 | 1.769 | foreleg_r section 5 | 115 of 171 |
| a-righting | 1.806 | foreleg_l section 5 | 31 of 105 |
| a-strafe | 1.764 | torso section 2 | 154 of 294 |
| a-turn-walk | 1.638 | hind_leg_l section 2 | 349 of 615 |
| a-turn-trot | 0.450 | hind_leg_l section 4 | 270 of 375 |
| a-turn-gallop | 1.892 | torso section 2 | 356 of 420 |

### Face normal (gate cosine 0–1)

| scene | worst | where | frames failing |
|---|---|---|---|
| a-walk | passes | | |
| a-trot | passes | | |
| a-gallop | -0.943 | foreleg_r section 3 | 61 of 300 |
| a-prowl | -0.870 | foreleg_r section 3 | 128 of 420 |
| a-charge | -0.884 | foreleg_r section 3 | 63 of 195 |
| a-jump-ledge | -0.843 | foreleg_r section 3 | 21 of 204 |
| a-jump-long | -0.952 | foreleg_r section 3 | 54 of 273 |
| a-drop-05 | -0.897 | foreleg_r section 3 | 7 of 171 |
| a-drop-10 | -0.943 | foreleg_r section 3 | 7 of 171 |
| a-righting | -0.959 | foreleg_r section 3 | 9 of 105 |
| a-strafe | passes | | |
| a-turn-walk | passes | | |
| a-turn-trot | passes | | |
| a-turn-gallop | -0.939 | foreleg_r section 3 | 46 of 420 |

## Why

On main the glb's weights came from Blender's bone heat. Its worst stretch was 17–44 and its normals
turned fully over (−1.000) in every scene, at the hip, shoulder and neck seams. Separate pieces and
chain weights remove those seams. What is left:

- **Elbow and wrist (foreleg sections 3 and 5).** The forelimb folds tightly here. The skin on the
  inside of the bend is pressed through itself whenever the limb's thickness times the bend angle is
  more than the length its weight ramps over. A longer ramp (0.5 of each bone) moved the fault to the
  hock without clearing it.
- **The trunk behind the shoulders and over the loin (torso sections 2 and 6).** The spine's twist and
  arch in a gallop, a turn or a charge stretch the soft border between the trunk's regions. A softer
  border eases the squash (0.095 at the hardest border tried, 0.294 now). It also blurs which skin
  counts as head, and the proportion bands see that, which sets how soft it can be.
- **The upper thigh (hind leg section 2).** The thigh's skin swings with the femur at its buried root.

The fix is more bones, not other weights: helper (twist) bones at the elbow, wrist, hock and shoulder,
driven by their joints' angles, or corrective shapes baked per joint angle. That is the next step.
