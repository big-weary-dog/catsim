# Feel feedback: try each move, tell us how it feels

Every move below has a contact sheet (a strip of frames from a scripted run), a spot in the playground to try
it, and the panel sliders that change it. The sheets live in the gallery folder `shots/m2-1-feel-review/`
(made with `cargo run -- --scene all --out shots/m2-1-feel-review`; each scene also saves its single frames as
`<scene>-NN.png`). Fill in the table at the end.

## How to tune

1. Run the game and press **F1**. The tuning panel opens, with a readout of the cat's state and speed. Each
   section (run, gait, jump, climb, ...) is one file under `assets/tuning/`. Drag a value and the cat changes at once.
2. Press **F2** to slow time: 1x, then 0.5x, then 0.25x, then back. Use it to watch a jump arc, a grab or a roll.
3. Each section has **Save** (writes that file in `assets/tuning/`) and **Reset to defaults**. Unsaved edits are lost on exit.
4. To keep a whole set of values: open **Presets**, type a name (letters, digits, `-`, `_`), press **Save preset**.
   Load it later from the same list. A loaded preset is not written to `assets/tuning/` until you press Save on a section.
5. When you find values you like, save a preset and put its name in the notes column.

Playground rows run along X, each at its own Z, south of the spawn: A straight run, B boxes of rising height
(0.2 to 1.5 m), C platforms with growing gaps (0.5 to 2.5 m), D low boxes, E tall walls with ledges, F towers to
drop from (1, 2, 4, 8 m), G the narrow beam. Floor stripes in front of each item count its number.

## The moves

Panel sections are named in brackets, then the slider.

### Run
- What: start, gallop and stop on flat ground. Walk, trot and gallop follow how far you push the stick.
- Sheets: `run-sheet.png`, `run-start-stop-sheet.png`, `run-reverse-sheet.png`, plus gait sheets `gait-walk-sheet.png`, `gait-trot-sheet.png`, `gait-gallop-sheet.png`.
- Try it: row A, the long straight.
- Sliders: [run] `gallop_speed_mps`, `trot_speed_mps`, `accel_start_mps2`, `accel_gallop_mps2`, `decel_release_mps2`, `decel_brake_mps2`; looks: [gait] `stride_coeff`, `gallop_lift_m`, `gallop_flex_deg`, `lean_max_deg`; [tail] `lift_base_deg`.
- Hints: feels slow to get going? Raise `accel_start_mps2`. Never reaches full speed? Raise `accel_gallop_mps2`. Slides too far when you let go? Raise `decel_release_mps2`. Legs look too quick or too slow for the speed? Change `stride_coeff`.

### Turn
- What: steering at speed, the pivot on the spot, and the skid on a sharp reverse.
- Sheets: `run-turn-sheet.png`, `run-reverse-sheet.png`.
- Try it: row A, run and swing the stick.
- Sliders: [run] `turn_rate_walk_degps`, `turn_rate_gallop_degps`, `pivot_rate_degps`, `skid_angle_deg`, `skid_min_speed_mps`, `skid_time_s`; looks: [gait] `turn_smooth_s`, `bend_deg_per_radps`, `bend_max_deg`; [tail] `turn_swing_deg_per_radps`.
- Hints: turns like a car? Raise `turn_rate_gallop_degps`. Too twitchy at a gallop? Lower it. Skids too often? Raise `skid_angle_deg`. Body bends too much in turns? Lower `bend_max_deg`.

### Prowl
- What: slow, low stalking walk with the head down.
- Sheets: `prowl-sheet.png`, `gait-prowl-sheet.png`.
- Try it: row G, the narrow beam, or row A.
- Sliders: [run] `prowl_speed_mps`, `crouch_time_s`; [gait] `prowl_height_ratio`, `prowl_neck_deg`, `prowl_stride_scale`, `prowl_duty`; [tail] `prowl_base_deg`.
- Hints: too fast to feel sneaky? Lower `prowl_speed_mps`. Not low enough? Lower `prowl_height_ratio`. Takes too long to crouch? Lower `crouch_time_s`.

### Jump
- What: tap for a hop, hold to charge a higher jump, run for a gallop leap. Coyote time and a short buffer forgive late and early presses. You can steer a little in the air.
- Sheets: `jump-tap-sheet.png`, `jump-charged-sheet.png`, `jump-gap-sheet.png`, `air-crouch-sheet.png`, `air-arc-sheet.png`.
- Try it: row B boxes 1 to 4 (0.2 to 0.9 m), and row C gaps 1 to 5 (0.5 to 2.5 m).
- Sliders: [jump] `hop_height_m`, `max_height_m`, `max_reach_m`, `run_leap_height_m`, `charge_time_s`, `tap_time_s`, `gravity_rise_mult`, `gravity_fall_mult`, `apex_gravity_mult`, `coyote_time_s`, `buffer_time_s`, `air_accel_mps2`, `aim_assist_strength`; pose: [air_pose] `stretch_full_mps`, `reach_per_speed_deg`.
- Hints: feels floaty? Raise `gravity_fall_mult`. Snappy but too heavy on the way up? Lower `gravity_rise_mult`. Hangs at the top? Raise `apex_gravity_mult`. Can't clear a gap? Raise `max_reach_m`. Jump fires when you tap? Lower `tap_time_s`. Falls off an edge before the jump registers? Raise `coyote_time_s`. Hard to land on a box? Raise `aim_assist_strength`. Too much steering in the air? Lower `air_max_steer_mps`.

### Ledge grab
- What: a jump that ends near a ledge catches it, hangs by the paws, and can drop again.
- Sheets: `ledge-grab-sheet.png`, `camera-ledge-sheet.png`.
- Try it: row B box 5 (1.2 m), or the ledges on row E walls 1 and 2.
- Sliders: [climb] `ledge_reach_forward_m`, `ledge_reach_up_m`, `intent_cone_deg`, `grab_low_m`, `grab_high_m`, `magnet_time_s`, `hang_grace_s`, `regrab_delay_s`, `drop_push_mps`; look: `hang` pose group.
- Hints: misses ledges you reached? Raise `ledge_reach_up_m` or `ledge_reach_forward_m`. Grabs ledges you did not want? Narrow `intent_cone_deg`. Falls too soon from the hang? Raise `hang_grace_s`. Grabs again right after you let go? Raise `regrab_delay_s`.

### Climb
- What: pull up from the hang onto the top, then walk off.
- Sheets: `climb-up-sheet.png`.
- Try it: row B boxes 5 and 6 (1.2 and 1.5 m).
- Sliders: [climb] `pull_up_time_s`, `pull_up_exit_speed_mps`, `pose_in_s`, `pose_out_s`; look: `pull` pose group.
- Hints: pull-up too slow? Lower `pull_up_time_s`. Stops dead at the top? Raise `pull_up_exit_speed_mps`.

### Vault
- What: run at a low box and hop over it without stopping.
- Sheets: `vault-sheet.png`.
- Try it: row D boxes 1 and 2 (0.3 and 0.45 m), at a trot or gallop. Boxes 3 and 4 are too tall for a vault by design.
- Sliders: [climb] `vault_max_height_m`, `vault_min_speed_mps`, `vault_trigger_m`, `vault_speed_keep`, `vault_clearance_m`, `vault_max_depth_m`, `vault_land_m`; looks: `vault_rise`, `vault_fall` pose groups.
- Hints: won't vault when you run at it? Lower `vault_min_speed_mps` or raise `vault_trigger_m`. Loses speed over the box? Raise `vault_speed_keep`. Skims the box? Raise `vault_clearance_m`.

### Wall scramble
- What: run into a wall, scrabble up it with the hind legs, and kick off at the top if there is no ledge.
- Sheets: `wall-scramble-sheet.png`.
- Try it: row E wall 1 (1.2 m) at speed; the scramble reaches up to 1.6 m.
- Sliders: [climb] `scramble_min_speed_mps`, `scramble_reach_m`, `scramble_speed_mps`, `scramble_time_s`, `scramble_max_height_m`, `wall_kick_speed_mps`, `wall_kick_up_mps`, `scrabble_hz`, `scrabble_deg`; look: `scramble` pose group.
- Hints: wall stops you dead? Raise `scramble_reach_m` or lower `scramble_min_speed_mps`. Climbs too high or too low? Change `scramble_max_height_m`. Legs flap too fast? Lower `scrabble_hz`. Kick-off too weak? Raise `wall_kick_up_mps`.

### Landing
- What: a short compression and slow-down on touch-down; harder falls give a deeper crouch, and the hardest give a stumble.
- Sheets: `land-soft-sheet.png`, `drop-1m-sheet.png`, `camera-drop-sheet.png`.
- Try it: row F towers 1 and 2 (1 and 2 m). Walk off the edge or jump.
- Sliders: [landing] `land_min_impact_mps`, `land_time_s`, `land_slow`, `stumble_impact_mps`, `stumble_time_s`, `stumble_speed_keep`, `max_fall_speed_mps` in [jump]; look: [landing_pose] `compress_min`, `compress_max`, `compress_stumble`, `absorb_s`, `release_s`.
- Hints: feels floaty? Raise [jump] `gravity_fall_mult`. Landings feel heavy and sticky? Lower `land_time_s` or raise `land_slow`. Lands too stiff? Raise `compress_max`. Stumbles too early? Raise `stumble_impact_mps`.

### Roll
- What: a hard fall while moving turns into a tucked roll that keeps most of your speed.
- Sheets: `land-roll-sheet.png`, `drop-4m-roll-sheet.png`.
- Try it: row F tower 3 (4 m), jump off while holding forward.
- Sliders: [landing] `roll_min_impact_mps`, `roll_angle_deg`, `roll_min_speed_mps`, `roll_time_s`, `roll_speed_keep`; look: [landing_pose] `roll_absorb`, `roll_end`, `roll_radius_m`, `roll_legs`, `roll_spine_deg`.
- Hints: never rolls? Lower `roll_min_impact_mps` or `roll_min_speed_mps`. Rolls on small drops? Raise `roll_min_impact_mps`. Roll feels slow? Lower `roll_time_s`. Loses speed after it? Raise `roll_speed_keep`.

### Righting
- What: in a long fall the cat turns head first, then front, then rear, so it lands on its paws.
- Sheets: `righting-drop-sheet.png`, `drop-8m-sheet.png`.
- Try it: row F tower 4 (8 m); step off the edge.
- Sliders: [landing_pose] `righting_min_tilt_deg`, `head_turn`, `front_turn`, `rear_turn` (start and end seconds), `front_turn_legs`, `rear_turn_legs`.
- Hints: turns too late and lands on its back? Lower the start and end times. Turns too fast to read? Raise them. Twists on small tilts? Raise `righting_min_tilt_deg`.

### Camera
- What: third-person orbit camera that trails the cat, looks ahead, widens its view with speed, lifts at ledges and lowers on long falls, and glides in past walls.
- Sheets: `camera-run-sheet.png`, `camera-ledge-sheet.png`, `camera-drop-sheet.png`.
- Try it: gallop row A, grab a ledge on row B box 5, step off tower 2 in row F.
- Sliders: [camera] `distance_m`, `follow_s`, `aim_s`, `look_ahead_m`, `fov_base_deg`, `fov_max_deg`, `fov_full_speed_mps`, `ledge_raise_m`, `drop_lower_m`, `look_sensitivity_rad`, `pitch_start_deg`, `collision_speed_mps`, `distance_min_m`.
- Hints: cat feels glued to the screen? Raise `follow_s`. Camera snaps past walls? Lower `collision_speed_mps`. Can't see where you are going? Raise `look_ahead_m`. No sense of speed? Raise `fov_max_deg`. Camera too close or far? Change `distance_m`. Mouse too fast? Lower `look_sensitivity_rad`.

## Other sheets in the gallery

`idle-sheet.png` (standing with tail sway; [tail] `idle_sway_deg`) and `tuning-panel-sheet.png` (the panel open).

## Your verdict

| Move | Feels good / feels off | Notes |
| --- | --- | --- |
| Run | | |
| Turn | | |
| Prowl | | |
| Jump | | |
| Ledge grab | | |
| Climb | | |
| Vault | | |
| Wall scramble | | |
| Landing | | |
| Roll | | |
| Righting | | |
| Camera | | |
