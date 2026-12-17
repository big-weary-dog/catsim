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
| `skin_stretch_ratio` (every ring edge and edge between rings, posed / rest) | 0.7 .. 1.4 | 0.70 (`a-turn-gallop` `hind_leg_l` s3) .. 1.38 (`a-turn-gallop` `hind_leg_l` s1); `torso` max 1.37 (`a-righting` s5) | pass |
| `skin_normal_cosine` (face or ring normal against bone-rotated rest) | 0 .. 1 | +0.19 (`a-jump-long` `foreleg_l` s2) | pass |
| `skin_ring_crossings` (rings crossing themselves or a neighbour) | 0 | 0 | pass |
| `skin_ring_area_ratio` (smallest ring, posed / rest) | 0.3 .. 3 | 1.00 | pass |

All four posed skin integrity bounds (`skin_stretch_ratio`, `skin_normal_cosine`, `skin_ring_crossings`,
and `skin_ring_area_ratio`) pass across all 14 scenes and are active gates.

### Spine torsion and citation audit

The pose solver distributes axial roll, lateral yaw, and sagittal pitch across the spine, neck, and head
using the per-segment ranges in `assets/reference/cat-reference.json` (`anatomy31` and `joint_rom`):

- **Macpherson & Ye 1998** (*Exp Brain Res* 119:324–332, verified `[M]`): thoracic torsion 180° total
  (±90° each way) across T4–T11 (`thoracic_1`..`thoracic_4`) and lateral flexion ≤ 5° per intervertebral
  joint. Per-joint sagittal ranges (10–20°) were read from figures (`[E]`).
- **Graf et al. 1995** (*J Anat* 186:55–74, partially verified): atlanto-occipital (`head`, C0–C1) pitch
  90–105° and cervicothoracic pitch 6–80° are `[M]`. Atlanto-axial (C1–C2) roll was **not read** in the
  reference (`cat-reference.json` notes `"atlanto-axial roll not read"`), so cervical roll ranges
  (`neck_1` ±45°, `neck_2` ±60° including C1–C2) and head roll/yaw (±10°) are tagged `[E]` (correcting
  PR #70's PR-body citation of Graf et al. 1995 as `[M]` for C1–C2 roll).
- **Marey 1894** (verified `[M]`, read in full in PR #65): righting sequence — head first, tucked
  low-inertia forepart before extended higher-inertia hindpart.
- **Higurashi et al. 2026** (*Anat Rec*, primary paper **not read**): `cat-reference.json` records the
  primary text under `righting.not_read` (timings came from secondary press coverage). Its front-before-rear
  lag (72–94 ms) and lumbar-vs-thoracic torsion stiffness ratios cannot be verified as `[M]` from the
  primary text and are treated as `[E]`; lumbar roll (±12° total), transitional thoracolumbar/chest roll,
  and passive stiffness remain `[E]`.
