# Baseline: the before set

Date: 2026-12-15. Commit: `bde7aee` (main, after #37). Produced by `scripts/sheets.sh` on every `a-*` scene, once as captured and once with `--fixed-hz 64`. Raw list: `metrics/baseline.json` (940 rows: `run`, `scene`, then the metric). Later rounds diff against it.

**As captured: 233 / 470 pass. At 64 Hz physics: 215 / 470.**

| scene | as captured | 64 Hz |
|---|---|---|
| a-camera-walls | 17 / 30 | 15 / 30 |
| a-charge | 13 / 32 | 12 / 32 |
| a-drop-05 | 8 / 21 | 7 / 21 |
| a-drop-10 | 8 / 21 | 7 / 21 |
| a-gallop | 19 / 36 | 17 / 36 |
| a-jump-ledge | 14 / 32 | 13 / 32 |
| a-jump-long | 15 / 35 | 14 / 35 |
| a-prowl | 19 / 33 | 18 / 33 |
| a-righting | 13 / 21 | 13 / 21 |
| a-strafe | 15 / 30 | 13 / 30 |
| a-trot | 19 / 33 | 17 / 33 |
| a-turn-gallop | 15 / 31 | 13 / 31 |
| a-turn-trot | 16 / 31 | 14 / 31 |
| a-turn-walk | 17 / 31 | 17 / 31 |
| a-walk | 25 / 53 | 25 / 53 |

The 64 Hz run is judged on the same ranges; it passes fewer, mostly the continuity and camera checks (root cause 4).

## Every metric (as captured)

Value, accepted range, pass. Distance column is how far outside the range, relative to the range width (or the bound when one-sided); blank when passing.

### Proportions (45 / 75)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-camera-walls | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-charge | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-drop-05 | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-drop-10 | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-gallop | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-jump-ledge | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-jump-long | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-prowl | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-righting | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-strafe | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-trot | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-turn-gallop | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-turn-trot | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-turn-walk | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-walk | bone_ratio_brachial | 0.8792 ratio | 0.9 to 1 | **no** |
| a-camera-walls | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-charge | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-drop-05 | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-drop-10 | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-gallop | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-jump-ledge | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-jump-long | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-prowl | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-righting | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-strafe | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-trot | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-turn-gallop | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-turn-trot | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-turn-walk | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-walk | bone_ratio_crural | 1.161 ratio | 1 to 1.1 | **no** |
| a-camera-walls | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-charge | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-drop-05 | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-drop-10 | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-gallop | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-jump-ledge | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-jump-long | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-prowl | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-righting | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-strafe | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-trot | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-turn-gallop | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-turn-trot | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-turn-walk | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-walk | bone_ratio_hind_fore | 1.333 ratio | 1.3 to 1.45 | yes |
| a-camera-walls | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-charge | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-drop-05 | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-drop-10 | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-gallop | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-jump-ledge | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-jump-long | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-prowl | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-righting | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-strafe | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-trot | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-turn-gallop | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-turn-trot | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-turn-walk | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-walk | femur_over_shoulder_hip | 0.2967 ratio | 0.29 to 0.35 | yes |
| a-camera-walls | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-charge | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-drop-05 | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-drop-10 | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-gallop | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-jump-ledge | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-jump-long | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-prowl | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-righting | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-strafe | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-trot | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-turn-gallop | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-turn-trot | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-turn-walk | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |
| a-walk | humerus_over_shoulder_hip | 0.2776 ratio | 0.27 to 0.33 | yes |

### Stance posture (36 / 120)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-camera-walls | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-charge | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-gallop | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-jump-ledge | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-jump-long | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-prowl | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-strafe | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-trot | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-turn-gallop | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-turn-trot | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-turn-walk | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-walk | stance_carpus_deg | 220.7 deg | 170 to 195 | **no** |
| a-camera-walls | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-charge | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-gallop | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-jump-ledge | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-jump-long | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-prowl | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-strafe | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-trot | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-turn-gallop | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-turn-trot | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-turn-walk | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-walk | stance_elbow_deg | 141.9 deg | 120 to 135 | **no** |
| a-camera-walls | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-charge | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-gallop | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-jump-ledge | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-jump-long | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-prowl | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-strafe | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-trot | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-turn-gallop | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-turn-trot | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-turn-walk | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-walk | stance_femur_seg_deg | 35.54 deg | 5 to 25 | **no** |
| a-camera-walls | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-charge | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-gallop | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-jump-ledge | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-jump-long | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-prowl | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-strafe | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-trot | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-turn-gallop | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-turn-trot | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-turn-walk | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-walk | stance_hip_height | 0.2 m | 0.22 to 0.25 | **no** |
| a-camera-walls | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-charge | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-gallop | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-jump-ledge | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-jump-long | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-prowl | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-strafe | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-trot | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-turn-gallop | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-turn-trot | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-turn-walk | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-walk | stance_hock_deg | 107.8 deg | 108 to 122 | **no** |
| a-camera-walls | stance_humerus_seg_deg | -29.74 deg | -50 to -35 | **no** |
| a-charge | stance_humerus_seg_deg | -29.74 deg | -50 to -35 | **no** |
| a-gallop | stance_humerus_seg_deg | -29.75 deg | -50 to -35 | **no** |
| a-jump-ledge | stance_humerus_seg_deg | -29.74 deg | -50 to -35 | **no** |
| a-jump-long | stance_humerus_seg_deg | -29.75 deg | -50 to -35 | **no** |
| a-prowl | stance_humerus_seg_deg | -29.75 deg | -50 to -35 | **no** |
| a-strafe | stance_humerus_seg_deg | -29.74 deg | -50 to -35 | **no** |
| a-trot | stance_humerus_seg_deg | -29.75 deg | -50 to -35 | **no** |
| a-turn-gallop | stance_humerus_seg_deg | -29.74 deg | -50 to -35 | **no** |
| a-turn-trot | stance_humerus_seg_deg | -29.74 deg | -50 to -35 | **no** |
| a-turn-walk | stance_humerus_seg_deg | -29.74 deg | -50 to -35 | **no** |
| a-walk | stance_humerus_seg_deg | -29.75 deg | -50 to -35 | **no** |
| a-camera-walls | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-charge | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-gallop | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-jump-ledge | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-jump-long | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-prowl | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-strafe | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-trot | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-turn-gallop | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-turn-trot | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-turn-walk | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-walk | stance_scapula_tilt_deg | 20.56 deg | 15 to 30 | yes |
| a-camera-walls | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-charge | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-gallop | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-jump-ledge | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-jump-long | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-prowl | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-strafe | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-trot | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-turn-gallop | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-turn-trot | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-turn-walk | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-walk | stance_shoulder_joint_height | 0.17 m | 0.17 to 0.2 | yes |
| a-camera-walls | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-charge | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-gallop | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-jump-ledge | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-jump-long | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-prowl | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-strafe | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-trot | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-turn-gallop | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-turn-trot | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-turn-walk | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-walk | stance_stifle_deg | 91.33 deg | 108 to 130 | **no** |
| a-camera-walls | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-charge | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-gallop | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-jump-ledge | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-jump-long | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-prowl | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-strafe | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-trot | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-turn-gallop | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-turn-trot | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-turn-walk | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |
| a-walk | stance_withers_height | 0.25 m | 0.234 to 0.285 | yes |

### Joint range of motion (0 / 15)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-camera-walls | rom_all_joints | 195.9 deg | 0 to 0 | **no** |
| a-charge | rom_all_joints | 46.22 deg | 0 to 0 | **no** |
| a-drop-05 | rom_all_joints | 193.1 deg | 0 to 0 | **no** |
| a-drop-10 | rom_all_joints | 193.1 deg | 0 to 0 | **no** |
| a-gallop | rom_all_joints | 189.9 deg | 0 to 0 | **no** |
| a-jump-ledge | rom_all_joints | 52.57 deg | 0 to 0 | **no** |
| a-jump-long | rom_all_joints | 189.9 deg | 0 to 0 | **no** |
| a-prowl | rom_all_joints | 194 deg | 0 to 0 | **no** |
| a-righting | rom_all_joints | 185.1 deg | 0 to 0 | **no** |
| a-strafe | rom_all_joints | 195.2 deg | 0 to 0 | **no** |
| a-trot | rom_all_joints | 195.2 deg | 0 to 0 | **no** |
| a-turn-gallop | rom_all_joints | 184.3 deg | 0 to 0 | **no** |
| a-turn-trot | rom_all_joints | 193 deg | 0 to 0 | **no** |
| a-turn-walk | rom_all_joints | 194.8 deg | 0 to 0 | **no** |
| a-walk | rom_all_joints | 194.8 deg | 0 to 0 | **no** |

### Invariants (audit section 5) (135 / 202)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-camera-walls | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-charge | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-drop-05 | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-drop-10 | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-gallop | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-jump-ledge | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-jump-long | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-prowl | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-righting | inv_bend | 6.607 deg | 0 to 5 | **no** |
| a-strafe | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-trot | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-turn-gallop | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-turn-trot | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-turn-walk | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-walk | inv_bend | 6.667 deg | 0 to 5 | **no** |
| a-camera-walls | inv_camera_eye | 0.2752 m/s | <= 1.5 | yes |
| a-charge | inv_camera_eye | -0.002299 m/s | <= 1.5 | yes |
| a-drop-05 | inv_camera_eye | -0.1529 m/s | <= 1.5 | yes |
| a-drop-10 | inv_camera_eye | -0.1529 m/s | <= 1.5 | yes |
| a-gallop | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-jump-ledge | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-jump-long | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-prowl | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-righting | inv_camera_eye | -0.1613 m/s | <= 1.5 | yes |
| a-strafe | inv_camera_eye | 0.2766 m/s | <= 1.5 | yes |
| a-trot | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-turn-gallop | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-turn-trot | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-turn-walk | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-walk | inv_camera_eye | -0.03773 m/s | <= 1.5 | yes |
| a-camera-walls | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-charge | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-drop-05 | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-drop-10 | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-gallop | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-jump-ledge | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-jump-long | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-prowl | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-righting | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-strafe | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-trot | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-turn-gallop | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-turn-trot | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-turn-walk | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-walk | inv_camera_turn | 0 deg/s | 0 to 180 | yes |
| a-camera-walls | inv_lean | 0.002812 deg | 0 to 25 | yes |
| a-charge | inv_lean | 1.447e-05 deg | 0 to 25 | yes |
| a-drop-05 | inv_lean | 0.4173 deg | 0 to 25 | yes |
| a-drop-10 | inv_lean | 0.4173 deg | 0 to 25 | yes |
| a-gallop | inv_lean | 0.002812 deg | 0 to 25 | yes |
| a-jump-ledge | inv_lean | 0.002152 deg | 0 to 25 | yes |
| a-jump-long | inv_lean | 0.002812 deg | 0 to 25 | yes |
| a-prowl | inv_lean | 0.001666 deg | 0 to 25 | yes |
| a-righting | inv_lean | 1.393e-05 deg | 0 to 25 | yes |
| a-strafe | inv_lean | 40.02 deg | 0 to 25 | **no** |
| a-trot | inv_lean | 0.002812 deg | 0 to 25 | yes |
| a-turn-gallop | inv_lean | 42.15 deg | 0 to 25 | **no** |
| a-turn-trot | inv_lean | 24.3 deg | 0 to 25 | yes |
| a-turn-walk | inv_lean | 3.303 deg | 0 to 25 | yes |
| a-walk | inv_lean | 0.001669 deg | 0 to 25 | yes |
| a-camera-walls | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-charge | inv_no_hover | 0.2029 m | <= 0.01 | **no** |
| a-drop-05 | inv_no_hover | 0.1561 m | <= 0.01 | **no** |
| a-drop-10 | inv_no_hover | 0.164 m | <= 0.01 | **no** |
| a-gallop | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-jump-ledge | inv_no_hover | 0.2029 m | <= 0.01 | **no** |
| a-jump-long | inv_no_hover | 0.158 m | <= 0.01 | **no** |
| a-prowl | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-righting | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-strafe | inv_no_hover | 0.008018 m | <= 0.01 | yes |
| a-trot | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-turn-gallop | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-turn-trot | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-turn-walk | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-walk | inv_no_hover | 0.008 m | <= 0.01 | yes |
| a-camera-walls | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-charge | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-drop-05 | inv_paw_below | 0.1945 m | 0 to 0.005 | **no** |
| a-drop-10 | inv_paw_below | 0.25 m | 0 to 0.005 | **no** |
| a-gallop | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-jump-ledge | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-jump-long | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-prowl | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-righting | inv_paw_below | 0.02395 m | 0 to 0.005 | **no** |
| a-strafe | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-trot | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-turn-gallop | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-turn-trot | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-turn-walk | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-walk | inv_paw_below | 0 m | 0 to 0.005 | yes |
| a-camera-walls | inv_paw_planted | 0.008812 m | -0.005 to 0.01 | yes |
| a-charge | inv_paw_planted | 0.2094 m | -0.005 to 0.01 | **no** |
| a-drop-05 | inv_paw_planted | 0.508 m | -0.005 to 0.01 | **no** |
| a-drop-10 | inv_paw_planted | 1.008 m | -0.005 to 0.01 | **no** |
| a-gallop | inv_paw_planted | 0.008726 m | -0.005 to 0.01 | yes |
| a-jump-ledge | inv_paw_planted | 0.00805 m | -0.005 to 0.01 | yes |
| a-jump-long | inv_paw_planted | 0.008726 m | -0.005 to 0.01 | yes |
| a-prowl | inv_paw_planted | 0.008818 m | -0.005 to 0.01 | yes |
| a-righting | inv_paw_planted | 0.008 m | -0.005 to 0.01 | yes |
| a-strafe | inv_paw_planted | 0.008649 m | -0.005 to 0.01 | yes |
| a-trot | inv_paw_planted | 0.008651 m | -0.005 to 0.01 | yes |
| a-turn-gallop | inv_paw_planted | 0.008382 m | -0.005 to 0.01 | yes |
| a-turn-trot | inv_paw_planted | 0.008766 m | -0.005 to 0.01 | yes |
| a-turn-walk | inv_paw_planted | 0.008823 m | -0.005 to 0.01 | yes |
| a-walk | inv_paw_planted | 0.008603 m | -0.005 to 0.01 | yes |
| a-camera-walls | inv_pelvis_body_offset | 0.05123 m | 0 to 0.03 | **no** |
| a-charge | inv_pelvis_body_offset | 0.1809 m | 0 to 0.03 | **no** |
| a-drop-05 | inv_pelvis_body_offset | 0.5374 m | 0 to 0.03 | **no** |
| a-drop-10 | inv_pelvis_body_offset | 0.5374 m | 0 to 0.03 | **no** |
| a-gallop | inv_pelvis_body_offset | 0.06213 m | 0 to 0.03 | **no** |
| a-jump-ledge | inv_pelvis_body_offset | 0.2465 m | 0 to 0.03 | **no** |
| a-jump-long | inv_pelvis_body_offset | 0.2465 m | 0 to 0.03 | **no** |
| a-prowl | inv_pelvis_body_offset | 0.09044 m | 0 to 0.03 | **no** |
| a-righting | inv_pelvis_body_offset | 0.054 m | 0 to 0.03 | **no** |
| a-strafe | inv_pelvis_body_offset | 0.1429 m | 0 to 0.03 | **no** |
| a-trot | inv_pelvis_body_offset | 0.05123 m | 0 to 0.03 | **no** |
| a-turn-gallop | inv_pelvis_body_offset | 0.1385 m | 0 to 0.03 | **no** |
| a-turn-trot | inv_pelvis_body_offset | 0.09044 m | 0 to 0.03 | **no** |
| a-turn-walk | inv_pelvis_body_offset | 0.05123 m | 0 to 0.03 | **no** |
| a-walk | inv_pelvis_body_offset | 0.05123 m | 0 to 0.03 | **no** |
| a-camera-walls | inv_pelvis_continuity | 0.001214 m | <= 0.01 | yes |
| a-charge | inv_pelvis_continuity | 0.0143 m | <= 0.01 | **no** |
| a-drop-05 | inv_pelvis_continuity | 0.05325 m | <= 0.01 | **no** |
| a-drop-10 | inv_pelvis_continuity | 0.08621 m | <= 0.01 | **no** |
| a-gallop | inv_pelvis_continuity | 0.00062 m | <= 0.01 | yes |
| a-jump-ledge | inv_pelvis_continuity | 0.0138 m | <= 0.01 | **no** |
| a-jump-long | inv_pelvis_continuity | 0.06717 m | <= 0.01 | **no** |
| a-prowl | inv_pelvis_continuity | 0.003664 m | <= 0.01 | yes |
| a-righting | inv_pelvis_continuity | 0.01412 m | <= 0.01 | **no** |
| a-strafe | inv_pelvis_continuity | 0.009913 m | <= 0.01 | yes |
| a-trot | inv_pelvis_continuity | 0.001213 m | <= 0.01 | yes |
| a-turn-gallop | inv_pelvis_continuity | 0.001833 m | <= 0.01 | yes |
| a-turn-trot | inv_pelvis_continuity | 0.001359 m | <= 0.01 | yes |
| a-turn-walk | inv_pelvis_continuity | 0.00137 m | <= 0.01 | yes |
| a-walk | inv_pelvis_continuity | 0.00137 m | <= 0.01 | yes |
| a-camera-walls | inv_pose_continuity | 2499 deg/s | 0 to 1200 | **no** |
| a-charge | inv_pose_continuity | 4291 deg/s | 0 to 1200 | **no** |
| a-drop-05 | inv_pose_continuity | 1.877e+04 deg/s | 0 to 1200 | **no** |
| a-drop-10 | inv_pose_continuity | 1.522e+04 deg/s | 0 to 1200 | **no** |
| a-gallop | inv_pose_continuity | 5348 deg/s | 0 to 1200 | **no** |
| a-jump-ledge | inv_pose_continuity | 4291 deg/s | 0 to 1200 | **no** |
| a-jump-long | inv_pose_continuity | 1.524e+04 deg/s | 0 to 1200 | **no** |
| a-prowl | inv_pose_continuity | 2499 deg/s | 0 to 1200 | **no** |
| a-righting | inv_pose_continuity | 2.053e+04 deg/s | 0 to 1200 | **no** |
| a-strafe | inv_pose_continuity | 9970 deg/s | 0 to 1200 | **no** |
| a-trot | inv_pose_continuity | 2499 deg/s | 0 to 1200 | **no** |
| a-turn-gallop | inv_pose_continuity | 5348 deg/s | 0 to 1200 | **no** |
| a-turn-trot | inv_pose_continuity | 2499 deg/s | 0 to 1200 | **no** |
| a-turn-walk | inv_pose_continuity | 2499 deg/s | 0 to 1200 | **no** |
| a-walk | inv_pose_continuity | 2499 deg/s | 0 to 1200 | **no** |
| a-camera-walls | inv_root_continuity | 9.499e-07 m | <= 0.01 | yes |
| a-charge | inv_root_continuity | 0.001817 m | <= 0.01 | yes |
| a-drop-05 | inv_root_continuity | 5.215e-08 m | <= 0.01 | yes |
| a-drop-10 | inv_root_continuity | -3.055e-07 m | <= 0.01 | yes |
| a-gallop | inv_root_continuity | 7.004e-07 m | <= 0.01 | yes |
| a-jump-ledge | inv_root_continuity | 0.001584 m | <= 0.01 | yes |
| a-jump-long | inv_root_continuity | 0.001077 m | <= 0.01 | yes |
| a-prowl | inv_root_continuity | 3.809e-07 m | <= 0.01 | yes |
| a-righting | inv_root_continuity | -0.001289 m | <= 0.01 | yes |
| a-strafe | inv_root_continuity | 1.304e-06 m | <= 0.01 | yes |
| a-trot | inv_root_continuity | -5.998e-07 m | <= 0.01 | yes |
| a-turn-gallop | inv_root_continuity | 1.825e-06 m | <= 0.01 | yes |
| a-turn-trot | inv_root_continuity | 9.537e-07 m | <= 0.01 | yes |
| a-turn-walk | inv_root_continuity | 6.342e-07 m | <= 0.01 | yes |
| a-walk | inv_root_continuity | 3.809e-07 m | <= 0.01 | yes |
| a-camera-walls | inv_slip | 0.004945 m | 0 to 0.01 | yes |
| a-charge | inv_slip | 0.001063 m | 0 to 0.01 | yes |
| a-drop-05 | inv_slip | 0.004085 m | 0 to 0.01 | yes |
| a-drop-10 | inv_slip | 0.004085 m | 0 to 0.01 | yes |
| a-gallop | inv_slip | 0.004489 m | 0 to 0.01 | yes |
| a-jump-ledge | inv_slip | 0.004214 m | 0 to 0.01 | yes |
| a-jump-long | inv_slip | 0.004295 m | 0 to 0.01 | yes |
| a-prowl | inv_slip | 0.006052 m | 0 to 0.01 | yes |
| a-righting | inv_slip | 3.932e-06 m | 0 to 0.01 | yes |
| a-strafe | inv_slip | 0.004211 m | 0 to 0.01 | yes |
| a-trot | inv_slip | 0.004295 m | 0 to 0.01 | yes |
| a-turn-gallop | inv_slip | 0.0043 m | 0 to 0.01 | yes |
| a-turn-trot | inv_slip | 0.006626 m | 0 to 0.01 | yes |
| a-turn-walk | inv_slip | 0.00885 m | 0 to 0.01 | yes |
| a-walk | inv_slip | 0.006052 m | 0 to 0.01 | yes |
| a-camera-walls | inv_strafe_drift | 0 deg | 0 to 5 | yes |
| a-gallop | inv_strafe_drift | 0 deg | 0 to 5 | yes |
| a-jump-long | inv_strafe_drift | 0 deg | 0 to 5 | yes |
| a-prowl | inv_strafe_drift | 0 deg | 0 to 5 | yes |
| a-strafe | inv_strafe_drift | 0 deg | 0 to 5 | yes |
| a-trot | inv_strafe_drift | 0 deg | 0 to 5 | yes |
| a-walk | inv_strafe_drift | 0 deg | 0 to 5 | yes |
| a-camera-walls | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-charge | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-drop-05 | inv_trunk_below | 0.1008 m | 0 to 0 | **no** |
| a-drop-10 | inv_trunk_below | 0.25 m | 0 to 0 | **no** |
| a-gallop | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-jump-ledge | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-jump-long | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-prowl | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-righting | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-strafe | inv_trunk_below | 0.003516 m | 0 to 0 | **no** |
| a-trot | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-turn-gallop | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-turn-trot | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-turn-walk | inv_trunk_below | 0 m | 0 to 0 | yes |
| a-walk | inv_trunk_below | 0 m | 0 to 0 | yes |

### Jump and landing (2 / 17)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-prowl | crouch_hip_height_ratio | 0.5186 ratio | 0.5 to 0.75 | yes |
| a-prowl | crouch_stride_scale | 0.9231 ratio | 0.85 to 1.05 | yes |
| a-charge | jump_gravity | 15.7 m/s^2 | 9.3 to 10.3 | **no** |
| a-jump-ledge | jump_gravity | 12.89 m/s^2 | 9.3 to 10.3 | **no** |
| a-jump-long | jump_gravity | 12.5 m/s^2 | 9.3 to 10.3 | **no** |
| a-charge | jump_launch_duration | 0 s | 0.1 to 0.2 | **no** |
| a-jump-ledge | jump_launch_duration | 0 s | 0.1 to 0.2 | **no** |
| a-jump-long | jump_launch_duration | 0.03333 s | 0.1 to 0.2 | **no** |
| a-charge | jump_takeoff_speed | 4.876 m/s | 2.9 to 4.1 | **no** |
| a-jump-ledge | jump_takeoff_speed | 5.609 m/s | 2.9 to 4.1 | **no** |
| a-jump-long | jump_takeoff_speed | 6.175 m/s | 2.9 to 4.1 | **no** |
| a-drop-05 | landing_fore_buffer | 0 s | 0.035 to 0.06 | **no** |
| a-drop-10 | landing_fore_buffer | no value | 0.035 to 0.06 | **no** |
| a-jump-long | landing_fore_buffer | 0.3 s | 0.035 to 0.06 | **no** |
| a-drop-05 | landing_fore_first | 0 s | 0.015 to 0.08 | **no** |
| a-drop-10 | landing_fore_first | no value | 0.015 to 0.08 | **no** |
| a-jump-long | landing_fore_first | -0.1167 s | 0.015 to 0.08 | **no** |

### Gait timing (gallop) (2 / 6)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-gallop | gallop_com_bob_pp | 0.03974 m | 0.04 to 0.08 | **no** |
| a-gallop | gallop_duty | 0.2409 fraction | 0.2 to 0.35 | yes |
| a-gallop | gallop_fore_sep | 0.08017 phase | 0.18 to 0.3 | **no** |
| a-gallop | gallop_frequency | 4.348 Hz | 2.5 to 4 | **no** |
| a-gallop | gallop_hind_sep | 0.07951 phase | 0.06 to 0.16 | yes |
| a-gallop | gallop_spine_pitch_pp | 49.68 deg | 20 to 45 | **no** |

### Prowl (0 / 1)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-prowl | stalk_speed | 0.6 m/s | 0.05 to 0.3 | **no** |

### Righting (2 / 2)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-righting | righting_front_before_rear | 0.06667 s | 0.06 to 0.1 | yes |
| a-righting | righting_total | 0.2167 s | 0.2 to 0.33 | yes |

### Gait timing (trot) (2 / 3)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-trot | trot_diagonal_sync | 0.03442 phase | 0 to 0.06 | yes |
| a-trot | trot_duty | 0.4264 fraction | 0.38 to 0.55 | yes |
| a-trot | trot_frequency | 3.288 Hz | 2.2 to 2.9 | **no** |

### Turning (1 / 6)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-turn-gallop | spine_lateral_per_joint | 6.667 deg | 0 to 5 | **no** |
| a-turn-trot | spine_lateral_per_joint | 6.667 deg | 0 to 5 | **no** |
| a-turn-walk | spine_lateral_per_joint | 6.667 deg | 0 to 5 | **no** |
| a-turn-gallop | turn_lean | 15.29 deg | 0 to 5 | **no** |
| a-turn-trot | turn_lean | 9.047 deg | 0 to 5 | **no** |
| a-turn-walk | turn_lean | 1.184 deg | 0 to 5 | yes |

### Gait timing (walk) (7 / 15)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-walk | walk_LF_phase | 0.2274 phase | 0.15 to 0.27 | yes |
| a-walk | walk_RH_phase | 0.4875 phase | 0.45 to 0.55 | yes |
| a-walk | walk_com_bob_pp | 0.01196 m | 0.008 to 0.025 | yes |
| a-walk | walk_duty_fore_minus_hind | -0.01241 fraction | 0 to 0.08 | **no** |
| a-walk | walk_duty_hind | 0.6933 fraction | 0.55 to 0.7 | yes |
| a-walk | walk_frequency_at_0.6 | 1.915 Hz | 1.2 to 1.6 | **no** |
| a-walk | walk_head_pitch_pp | 7.882e-07 deg | 1 to 5 | **no** |
| a-walk | walk_head_vertical_pp | 0.01253 m | 0.005 to 0.02 | yes |
| a-walk | walk_paw_clearance | 0.02959 m | 0.01 to 0.04 | yes |
| a-walk | walk_register | -0.1586 fraction | -0.05 to 0.15 | **no** |
| a-walk | walk_shoulder_bob_pp | 0.01508 m | 0.015 to 0.03 | yes |
| a-walk | walk_spine_pitch_pp | 9.985 deg | 0 to 5 | **no** |
| a-walk | walk_step_width | 0.075 m | 0.02 to 0.05 | **no** |
| a-walk | walk_stride_length_at_0.6 | 0.3133 m | 0.4 to 0.49 | **no** |
| a-walk | walk_swing_s | 0.1634 s | 0.2 to 0.4 | **no** |

### Foot contact (0 / 1)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-walk | foot_slip_stance | 0.004982 m | 0 to 0.003 | **no** |

### Joint curves (1 / 7)

| scene | metric | value | range | pass |
|---|---|---|---|---|
| a-walk | curve_walk_carpus | 29.09 deg | 0 to 10 | **no** |
| a-walk | curve_walk_elbow | 25.71 deg | 0 to 10 | **no** |
| a-walk | curve_walk_hip | 54.56 deg | 0 to 10 | **no** |
| a-walk | curve_walk_hock | 33.81 deg | 0 to 10 | **no** |
| a-walk | curve_walk_mtp | 76.71 deg | 0 to 10 | **no** |
| a-walk | curve_walk_shoulder | 8.052 deg | 0 to 10 | yes |
| a-walk | curve_walk_stifle | 49.23 deg | 0 to 10 | **no** |

## 10 worst misses

Ranked by distance outside the range relative to the range width (units differ, so raw distances do not compare). Each metric appears once, at its worst scene. `rom_all_joints` has a zero-width range (total degrees beyond the limits must be 0), so it is measured against 1.

| # | scene | metric | value | range | outside by | relative |
|---|---|---|---|---|---|---|
| 1 | a-camera-walls | rom_all_joints | 195.9 deg | 0 to 0 | 195.9 | 195.86x |
| 2 | a-drop-10 | inv_paw_planted | 1.008 m | -0.005 to 0.01 | 0.998 | 66.53x |
| 3 | a-drop-10 | inv_paw_below | 0.25 m | 0 to 0.005 | 0.245 | 49.00x |
| 4 | a-charge | inv_no_hover | 0.2029 m | <= 0.01 | 0.1929 | 19.29x |
| 5 | a-drop-05 | inv_pelvis_body_offset | 0.5374 m | 0 to 0.03 | 0.5074 | 16.91x |
| 6 | a-righting | inv_pose_continuity | 2.053e+04 deg/s | 0 to 1200 | 1.933e+04 | 16.10x |
| 7 | a-jump-long | landing_fore_buffer | 0.3 s | 0.035 to 0.06 | 0.24 | 9.60x |
| 8 | a-drop-10 | inv_pelvis_continuity | 0.08621 m | <= 0.01 | 0.07621 | 7.62x |
| 9 | a-walk | curve_walk_mtp | 76.71 deg | 0 to 10 | 66.71 | 6.67x |
| 10 | a-charge | jump_gravity | 15.7 m/s^2 | 9.3 to 10.3 | 5.396 | 5.40x |

Two `a-drop-10` landing metrics (`landing_fore_first`, `landing_fore_buffer`) have no value in either run (null in the JSON; no landing was measured), so they fail and are left out of this ranking.


## Failures and root causes

One line per failing metric; "root cause" numbers are the ranked list in `docs/reference/catsim-feel-audit.md` section 3. The mapping is by metric family, not a per-case diagnosis.

- `bone_ratio_brachial` (15 scenes: camera-walls, charge, drop-05, drop-10, gallop, jump-ledge, jump-long, prowl, righting, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 3, proportions of the skeleton do not follow the reference.
- `bone_ratio_crural` (15 scenes: camera-walls, charge, drop-05, drop-10, gallop, jump-ledge, jump-long, prowl, righting, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 3, proportions of the skeleton do not follow the reference.
- `curve_walk_carpus` (1 scenes: walk): root cause 3, joint curves are heuristic (cosine flex, k*omega bend), not the reference curves.
- `curve_walk_elbow` (1 scenes: walk): root cause 3, joint curves are heuristic (cosine flex, k*omega bend), not the reference curves.
- `curve_walk_hip` (1 scenes: walk): root cause 3, joint curves are heuristic (cosine flex, k*omega bend), not the reference curves.
- `curve_walk_hock` (1 scenes: walk): root cause 3, joint curves are heuristic (cosine flex, k*omega bend), not the reference curves.
- `curve_walk_mtp` (1 scenes: walk): root cause 3, joint curves are heuristic (cosine flex, k*omega bend), not the reference curves.
- `curve_walk_stifle` (1 scenes: walk): root cause 3, joint curves are heuristic (cosine flex, k*omega bend), not the reference curves.
- `foot_slip_stance` (1 scenes: walk): root cause 2, IK runs only in some moves, so stance paws are not locked.
- `gallop_com_bob_pp` (1 scenes: gallop): root cause 3, gallop is heuristic (stiff), not the reference rotary footfall pattern.
- `gallop_fore_sep` (1 scenes: gallop): root cause 3, gallop is heuristic (stiff), not the reference rotary footfall pattern.
- `gallop_frequency` (1 scenes: gallop): root cause 3, gallop is heuristic (stiff), not the reference rotary footfall pattern.
- `gallop_spine_pitch_pp` (1 scenes: gallop): root cause 3, gallop is heuristic (stiff), not the reference rotary footfall pattern.
- `inv_bend` (15 scenes: camera-walls, charge, drop-05, drop-10, gallop, jump-ledge, jump-long, prowl, righting, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 3, 4, bend = k*omega heuristic saturating on turns.
- `inv_lean` (2 scenes: strafe, turn-gallop): root cause 3, 4, lean = atan heuristic on a noisy stepped root.
- `inv_no_hover` (5 scenes: charge, drop-05, drop-10, jump-ledge, jump-long): root cause 1, 2, physics origin is the capsule centre while the mesh origin is ground.
- `inv_paw_below` (3 scenes: drop-05, drop-10, righting): root cause 1, 2, no single body model and no final pass that guarantees paws on the ground.
- `inv_paw_planted` (3 scenes: charge, drop-05, drop-10): root cause 1, 2, no single body model and no final pass that guarantees paws on the ground.
- `inv_pelvis_body_offset` (15 scenes: camera-walls, charge, drop-05, drop-10, gallop, jump-ledge, jump-long, prowl, righting, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 1, pelvis offset is copied per layer instead of one body model.
- `inv_pelvis_continuity` (6 scenes: charge, drop-05, drop-10, jump-ledge, jump-long, righting): root cause 4, 2, pose differentiates the stepped root; hand-overs are guessed per bone.
- `inv_pose_continuity` (15 scenes: camera-walls, charge, drop-05, drop-10, gallop, jump-ledge, jump-long, prowl, righting, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 2, 4, overwriting pose layers pop at hand-over; stepped root.
- `inv_trunk_below` (3 scenes: drop-05, drop-10, strafe): root cause 1, 2, body origin offset and layered poses let the trunk sink.
- `jump_gravity` (3 scenes: charge, jump-ledge, jump-long): root cause 3, jump and landing phases have no reference to aim at.
- `jump_launch_duration` (3 scenes: charge, jump-ledge, jump-long): root cause 3, jump and landing phases have no reference to aim at.
- `jump_takeoff_speed` (3 scenes: charge, jump-ledge, jump-long): root cause 3, jump and landing phases have no reference to aim at.
- `landing_fore_buffer` (3 scenes: drop-05, drop-10, jump-long): root cause 3, 2, landing absorb is not driven by reference curves.
- `landing_fore_first` (3 scenes: drop-05, drop-10, jump-long): root cause 3, 2, landing absorb is not driven by reference curves.
- `rom_all_joints` (15 scenes: camera-walls, charge, drop-05, drop-10, gallop, jump-ledge, jump-long, prowl, righting, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 3, 2, joint angles are whatever the clamped heuristic and two-bone solution produce; no range limits enforced.
- `spine_lateral_per_joint` (3 scenes: turn-gallop, turn-trot, turn-walk): root cause 3, 4, spine bend heuristic saturates on turns.
- `stalk_speed` (1 scenes: prowl): root cause 3, prowl is heuristic, not reference driven.
- `stance_carpus_deg` (12 scenes: camera-walls, charge, gallop, jump-ledge, jump-long, prowl, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 1, 3, stance heights and joint angles come from an unmeasured body model with no shared origin.
- `stance_elbow_deg` (12 scenes: camera-walls, charge, gallop, jump-ledge, jump-long, prowl, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 1, 3, stance heights and joint angles come from an unmeasured body model with no shared origin.
- `stance_femur_seg_deg` (12 scenes: camera-walls, charge, gallop, jump-ledge, jump-long, prowl, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 1, 3, stance heights and joint angles come from an unmeasured body model with no shared origin.
- `stance_hip_height` (12 scenes: camera-walls, charge, gallop, jump-ledge, jump-long, prowl, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 1, 3, stance heights and joint angles come from an unmeasured body model with no shared origin.
- `stance_hock_deg` (12 scenes: camera-walls, charge, gallop, jump-ledge, jump-long, prowl, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 1, 3, stance heights and joint angles come from an unmeasured body model with no shared origin.
- `stance_humerus_seg_deg` (12 scenes: camera-walls, charge, gallop, jump-ledge, jump-long, prowl, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 1, 3, stance heights and joint angles come from an unmeasured body model with no shared origin.
- `stance_stifle_deg` (12 scenes: camera-walls, charge, gallop, jump-ledge, jump-long, prowl, strafe, trot, turn-gallop, turn-trot, turn-walk, walk): root cause 1, 3, stance heights and joint angles come from an unmeasured body model with no shared origin.
- `trot_frequency` (1 scenes: trot): root cause 3, trot gait is heuristic, not driven by reference footfalls and timings.
- `turn_lean` (2 scenes: turn-gallop, turn-trot): root cause 3, turn lean is a heuristic with saturating clamps.
- `walk_duty_fore_minus_hind` (1 scenes: walk): root cause 3, walk gait is heuristic, not driven by reference footfalls and timings.
- `walk_frequency_at_0.6` (1 scenes: walk): root cause 3, walk gait is heuristic, not driven by reference footfalls and timings.
- `walk_head_pitch_pp` (1 scenes: walk): root cause 3, walk gait is heuristic, not driven by reference footfalls and timings.
- `walk_register` (1 scenes: walk): root cause 3, walk gait is heuristic, not driven by reference footfalls and timings.
- `walk_spine_pitch_pp` (1 scenes: walk): root cause 3, walk gait is heuristic, not driven by reference footfalls and timings.
- `walk_step_width` (1 scenes: walk): root cause 3, walk gait is heuristic, not driven by reference footfalls and timings.
- `walk_stride_length_at_0.6` (1 scenes: walk): root cause 3, walk gait is heuristic, not driven by reference footfalls and timings.
- `walk_swing_s` (1 scenes: walk): root cause 3, walk gait is heuristic, not driven by reference footfalls and timings.
