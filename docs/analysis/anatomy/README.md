# Anatomy: the skin against the reference

Where the cat's skin stands after the skeleton and skin were rebuilt to the anatomy reference
(`docs/reference/cat-reference.json`, `body_shape`). Bands are estimates (E) unless the reference marks
them otherwise; each has a test in `src/analysis/shape.rs`. Pictures: `cat-proportions.png` (rest pose
against the reference), `cat-turntable.png` (gallery views before and after, with the silhouettes) and
`<scene>-skin.png` (a scene's posed skin), all written by `scripts/sheets.sh` and a `cat-gallery` run.

## Rest shape

Measured on `mesh::build()` at the rest pose. All 39 pass.

| measure | range | today | |
|---|---|---|---|
| `back_dip_at_withers_m` | 0.002 .. 0.015 | 0.0117  pass |
| `back_rise_over_loin_m` | 0.004 .. 0.03 | 0.0064  pass |
| `chest_depth_over_withers_height` | 0.45 .. 0.6 | 0.5466  pass |
| `chest_width_over_chest_depth` | 0.65 .. 0.95 | 0.6981  pass |
| `cranium_roundness` | 0.72 .. 0.88 | 0.8042  pass |
| `ear_base_along_head` | 0.18 .. 0.45 | 0.3119  pass |
| `ear_base_lateral` | 0.4 .. 0.85 | 0.6049  pass |
| `femur_girth_bottom_m` | 0.026 .. 0.042 | 0.0384  pass |
| `femur_girth_top_m` | 0.05 .. 0.08 | 0.0689  pass |
| `fore_paw_height_m` | 0.012 .. 0.022 | 0.0163  pass |
| `fore_paw_length_m` | 0.032 .. 0.048 | 0.0430  pass |
| `fore_paw_roundness` | 0.68 .. 0.92 | 0.8151  pass |
| `fore_paw_width_m` | 0.024 .. 0.036 | 0.0300  pass |
| `haunch_width_over_waist_width` | 1.1 .. 1.5 | 1.3742  pass |
| `head_width_over_chest_width` | 0.65 .. 0.85 | 0.7769  pass |
| `hind_paw_height_m` | 0.011 .. 0.021 | 0.0186  pass |
| `hind_paw_length_m` | 0.034 .. 0.052 | 0.0476  pass |
| `hind_paw_roundness` | 0.68 .. 0.92 | 0.7588  pass |
| `hind_paw_width_m` | 0.021 .. 0.033 | 0.0280  pass |
| `humerus_girth_bottom_m` | 0.022 .. 0.035 | 0.0315  pass |
| `humerus_girth_top_m` | 0.04 .. 0.065 | 0.0473  pass |
| `limb_taper_step_max` | 0 .. 0.3 | 0.1771  pass |
| `metacarpus_girth_bottom_m` | 0.014 .. 0.024 | 0.0225  pass |
| `metacarpus_girth_top_m` | 0.013 .. 0.021 | 0.0183  pass |
| `metatarsus_girth_bottom_m` | 0.012 .. 0.021 | 0.0186  pass |
| `metatarsus_girth_top_m` | 0.011 .. 0.019 | 0.0171  pass |
| `muzzle_length_over_head_length` | 0.15 .. 0.33 | 0.1900  pass |
| `neck_angle_deg` | 25 .. 55 | 44.6498  pass |
| `neck_length_over_head_length` | 0.5 .. 0.95 | 0.6415  pass |
| `neck_width_over_head_width` | 0.8 .. 1.15 | 0.8794  pass |
| `radius_girth_bottom_m` | 0.013 .. 0.021 | 0.0188  pass |
| `radius_girth_top_m` | 0.019 .. 0.03 | 0.0272  pass |
| `tail_base_diameter_m` | 0.02 .. 0.032 | 0.0294  pass |
| `tail_length_over_head_body` | 0.5 .. 0.75 | 0.6329  pass |
| `tail_section_aspect` | 0.85 .. 1.18 | 1.0295  pass |
| `tail_tip_diameter_m` | 0.008 .. 0.016 | 0.0129  pass |
| `tibia_girth_bottom_m` | 0.012 .. 0.021 | 0.0208  pass |
| `tibia_girth_top_m` | 0.023 .. 0.038 | 0.0316  pass |
| `waist_depth_over_chest_depth` | 0.6 .. 0.82 | 0.6317  pass |

## Posed skin integrity

`mesh::build()` dual-quaternion skinned (Kavan et al. 2008) on the CPU with every telemetry frame's bones,
over the gait, turn and jump lab scenes (`a-*` except `a-camera-walls`). A section is one ring of a tube.
Bounds are in `body_shape.skin_integrity`; "today" is the worst frame of any scene. Edges shorter than
2 mm at rest are left out of the stretch, normals are compared against their bone-rotated rest normals,
and crossings that the rest pose has are not counted.

| measure | bound | today | |
|---|---|---|---|
| `skin_stretch_ratio` (every ring edge and edge between rings, posed / rest) | 0.7 .. 1.4 | 0.62 (`a-righting` `torso` s1) .. 2.41 (`a-righting` `torso` s5) | miss |
| `skin_normal_cosine` (face or ring normal against bone-rotated rest) | 0 .. 1 | +0.19 (`a-jump-long` `foreleg_l` s2) | pass |
| `skin_ring_crossings` (rings crossing themselves or a neighbour) | 0 | 0 | pass |
| `skin_ring_area_ratio` (smallest ring, posed / rest) | 0.3 .. 3 | 1.00 | pass |

`skin_ring_crossings`, `skin_ring_area_ratio`, and `skin_normal_cosine` pass across all 14 scenes and are
active gates. Every limb, digit tube (including `hind_digits`), head, and tail also passes
`skin_stretch_ratio` (0.70 .. 1.37 across all 14 scenes), and 9 of 14 scenes (`a-walk`, `a-trot`,
`a-gallop`, `a-charge`, `a-jump-ledge`, `a-jump-long`, `a-drop-05`, `a-turn-walk`, `a-turn-trot`) pass all
four bounds. The only remaining `skin_stretch_ratio` misses are on `torso`, dominated by `a-righting`
(torso s5 2.41 from 53.5 deg thoracic torsion about the dorsal spine line above the deep ribcage; torso s7
1.99 from 161.6 deg roll concentrated in the two neck bones, where a continuous cylinder of cat neck
proportions is geometrically lower-bounded at >= 1.81, and >= 1.50 even at the narrowest legal rest-pose
neck bounds; torso s1 0.62) plus minor torso stretch in `a-strafe` (1.53), `a-turn-gallop` (1.50),
`a-prowl` (0.66), and `a-drop-10` (0.69). `skin_stretch_ratio` stays `#[ignore]`d with this baseline
without widening its `[E]` target.
