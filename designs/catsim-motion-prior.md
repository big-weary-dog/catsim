# physcat motion prior: a learned style reward for a cat-like 31-body cat (design and research, 19 Dec)

Question from the owner: the learned 31-body cat (`tools/gpu-learn`, PPO + CaT soft constraints) walks, but it
looks un-catlike, and each fault gets its own patch: trot-like duty, the head used as a counterweight, the belly
touching the floor. Is this the right way to get accurate cat behaviour, including running and jumping, for a
game where the player steers the cat through obstacle courses (M6, "Obstacle-course moves")?

Short answer: **hybrid.** Keep the physics limits as CaT constraints and keep the task rewards. Replace the
hand-written *style* terms (gait clock, `air`, periodic windows, head and posture patches) with an adversarial
motion prior (AMP) trained on real cat footage, **after** one walk proof on the GPU says it beats w31b on
measures the prior never sees. A full switch is not possible: no public cat motion data exists, and half of the
move list (wall kick, jump-grab-scramble, climbing, get-up) has no cat data of any kind. Staying where we are
means one term per tell, and the dossier lists about twenty tells (§1.3).

Owner rules this design keeps:
- **Physics drives every motion.** No joint-angle playback, no kinematic blending. The prior is a reward: a
  discriminator scores short windows of the *simulated* cat's own state. The policy never sees a clip, a phase or
  a target pose.
- **Tracked walks are dead.** This design also rules out time-indexed tracking rewards (DeepMimic-style,
  §1.1): they are playback in reward form. If the owner reads that rule more narrowly, §1.1 says what that
  would buy.
- **GPU env trains, the Rust ABA judges** (skills plan, `designs/catsim-skills-tasks.md`). The prior lives only on
  the GPU side; no verdict reads it (§3.4).

Read for this: `designs/catsim-skills-tasks.md` (rev. 2); the training facts dossier
(`reports/training-explainer/facts.md`, hub); the hub's `shots/sources/` (critics, the CaT source check);
`docs/reference/cat-anatomy-dossier.md` and `assets/reference/cat-reference.json`; M6.md.

Marks: **[V]** read in the paper or page itself; **[S]** from an abstract, a search snippet or a news report;
**[U]** not verified. Cat-data tags [M]/[D]/[E] are the reference file's own.

## 0. Why the current path keeps patching

The current reward (facts §5) has 18 terms plus CaT. Its style comes from an exogenous gait clock
(`gait(v)`): reward for each paw's contact matching the clock, windows on stance speed and swing load, an
`air` bonus, and a mirror loss. Three things follow.

1. **Rules say what is wrong, not what a cat does.** Each term removes one fault, and terms trade against each
   other. The best-known case: unbounded `air` paid for short stance while `contact_ok` asked for long stance, and
   the policy settled on a trot-like duty of 0.51–0.54 (learned-walk critic §2). Capping `air` helped the 18-body
   cat, then w31a showed the same trot-like pattern again on the 31-body cat (duty .42–.62 against .76/.70, facts
   §8). The 31-body cat has a neck, a head and a tail that no term mentions, so the optimiser uses them for
   whatever helps the return, such as a counterweight.
2. **The rhythm is given, so the exam is circular.** The clock dictates the footfall order that the gait
   criterion then checks (skills-plan critic, item 2). The skills plan answers this with commanded gaits; the
   order is then correct by construction and says nothing about whether the cat looks like a cat.
3. **The patches do not carry over to running and jumping.** CaT's own authors limit style constraints to flat
   ground ("style constraints are hard to define off flat ground", CaT source check). The gallop's spine wave,
   the half-bound's paired hinds, a fore-first landing and a jump's head-first gaze each need new terms with no
   measured recipe.

The cat dossier (§7) lists the tells that make motion read as cat: silent near-vertical paw placement, a head
steadier than the withers, rolling shoulder blades, a long slow stride, a Z-shaped crouched limb, a quiet spine at
walk and a huge one at gallop, tail behaviour by gait, an upright neck. It also lists twelve common mistakes.
That is roughly twenty terms for locomotion alone, each with weights to tune, before any jump.

## 1. How the field gets natural animal motion from physics-based RL

### 1.1 The methods

| method | what drives style | data used | extra reward terms | cost reported | skills | failure modes reported |
|---|---|---|---|---|---|---|
| **DeepMimic** (Peng, Abbeel, Levine, van de Panne 2018, [arXiv 1804.02717](https://arxiv.org/abs/1804.02717)) [V] | Time-indexed tracking of one clip: pose, velocity, end-effector, COM | 1 clip per skill; human mocap; T-Rex and dragon from artist keyframes (2.0 s, 1.5 s). No real animal | Task goal only | 41–191 M samples per skill (T-Rex walk 140 M), "about 2 days on an 8-core machine" | Walk, run, flips, jumps; one policy per clip | Without reference-state init and early termination nothing is learned; landings and flips score low (0.59, 0.49) |
| **Peng et al. 2020**, *Learning Agile Robotic Locomotion Skills by Imitating Animals* ([arXiv 2004.00784](https://arxiv.org/abs/2004.00784)) [V] | DeepMimic tracking of a dog clip retargeted to Laikago by keypoint IK | Dog mocap from the MANN set (below) plus artist clips | 5 tracking terms | About 200 M samples, then about 50 real trials for adaptation | Pace, trot, backward trot, side-step, turn, hop-turn | "We have not been able to learn more dynamic behaviors such as large jumps and runs"; one policy per skill |
| **AMP** (Peng, Ma, Abbeel, Levine, Kanazawa 2021, [arXiv 2104.02180](https://arxiv.org/abs/2104.02180)) [V] | A discriminator on state transitions (s, s′) scores how much the motion looks like the dataset; LSGAN loss, gradient penalty w_gp = 10, replay buffer, style reward bounded in [0, 1] | Humanoid: 434 s in 56 clips. A 64-DoF simulated dog on MANN clips (single clips 0.45–0.73 s) | Task reward only (heading, location, obstacles), weighted 0.5/0.5 against style | 100–300 M samples, 30–140 h on 16 CPU cores | Trot, pace, canter on the simulated dog; locomotion with tasks | Mode collapse on large diverse sets (imitates a subset); gradient penalty and velocity features are "vital" (Fig. 8); weaker pose match than tracking on single clips (dog trot error 0.026 vs 0.019 m) |
| **ASE** (Peng et al. 2022, [arXiv 2205.01906](https://arxiv.org/abs/2205.01906)) [V] | AMP plus a latent skill code with a mutual-information term | 187 human clips | Per task, on a high-level policy that outputs the latent | "Over 10 billion samples … about 10 days on a single GPU" | Human skills | AMP-style imitation "prone to mode-collapse"; the MI and diversity terms are the fix |
| **CALM** (Tessler et al. 2023, [arXiv 2305.02195](https://arxiv.org/abs/2305.02195)) [V] | Conditional discriminator plus a motion encoder; latents steerable | 160 clips, over 30 min (human) | Heading and speed by a high-level policy; a state machine composes tasks | 4 096 envs, one A100, 5 billion steps | Human skills | Addresses ASE's imprecise encoder and its mode collapse |
| **PULSE** (Luo et al. 2024, [arXiv 2310.04582](https://arxiv.org/abs/2310.04582)) [S] | Distils a tracker into a latent space; no adversary | 40 h of AMASS | – | About 1 billion samples to distil | Human | Needs a full tracker first |
| **MaskedMimic** (Tessler et al. 2024, [arXiv 2409.14393](https://arxiv.org/abs/2409.14393)) [V] | Masked-goal tracking distilled into one policy; joystick, path, text and keyframes are partial constraints | Large human mocap | – | 16 384 envs, 4 A100, about 2 weeks | Human | Needs a full-body tracking expert first |
| **MANN** (Zhang, Starke, Komura, Saito 2018, [DOI](https://doi.org/10.1145/3197517.3201366), [AI4Animation](https://github.com/sebastianstarke/AI4Animation)) [V] | Kinematic (no physics): mixture-of-experts motion network | 30 min of one dog, mirrored: locomotion 1 829 s, jump 30 s, sit 498, lie 397, idle 1 614 (with mirror) | – | – | Walk, pace, trot, canter, jump, sit, lie | Kinematic only; the source of almost every later quadruped prior |
| **CARL** (Luo et al. 2020, [arXiv 2005.03288](https://arxiv.org/abs/2005.03288)) [V] | Tracking MANN output, a GAN adapter on the control latent, then RL fine-tuning | 1 min of MANN output per control | Speed or heading | About 250 h for the low level, 25–40 h fine-tuning | Physics dog: pace, trot, canter; switches trot to canter with speed | Tracking stage; locomotion only |
| **Escontrela et al. 2022**, *AMP make good substitutes for complex reward functions* ([arXiv 2203.15103](https://arxiv.org/abs/2203.15103)) [V] | AMP (LSGAN, w_gp 10, style 0.65, task 0.35) | **4.5 s** of German Shepherd (pace, trot, canter) from MANN, IK-retargeted | 2 task terms (linear and angular velocity) against a 13-term hand style reward | 5 280 envs, 16 h on one V100 | Pace at 1 m/s, canter with flight at 2 m/s; real A1 | Cost of transport 0.93–1.12 (AMP) against 1.37–1.54 (13 terms); no style at all gives "violent and jittery" motion. Whether the AMP run also kept safety terms is **[U]** |
| **Multi-AMP** (Vollenweider et al. 2023, [arXiv 2203.14912](https://arxiv.org/abs/2203.14912)) [V/S] | One discriminator per style; a one-hot style command to the policy | Several small style sets | Task per style; "data-free" skills run with style weight 0 | [U] | Walk, duck, stand-up switches on a wheeled-legged robot | Data sizes not extracted |
| **Han et al. 2024**, *Lifelike agility and play in quadrupedal robots* (Nat. Mach. Intell., [arXiv 2308.15143](https://arxiv.org/abs/2308.15143)) [V] | Tracking into a VQ-VAE primitive library, then distilled environment policies; adversarial reward only on the high level | About 30 min of a Labrador at 120 fps plus 9 min of stairs ([Code Ocean](https://doi.org/10.24433/CO.8441152.v3); licence [U]) | Heading command; chase-tag by self-play | Up to 4 V100 × 4 days; traversal tasks under 6 h | Hurdles, free-running over blocks, stairs, chase tag | Mostly tracking; the closest published "dog-like obstacle course" |
| **Barkour** (Caluwaerts et al. 2023, [arXiv 2305.14654](https://arxiv.org/abs/2305.14654)) [V] | **No prior**: hand-written multi-term rewards; specialists distilled into a Transformer | – | Many | – | Weave poles, A-frame, broad jump | The hand-reward baseline for courses; robot-like style |
| **Luo et al. 2025**, quadruped jumping through constrained space (Adv. Robotics Research, DOI 10.1002/adrr.202500032) [S, news report only] | Adversarial imitation on dog mocap (pace, canter, steer, jump); a high-level policy outputs only speed and turn rate | Dog mocap | – | About 6 h | Jumps through tight spaces | Unread; the closest precedent for steering an AMP skill set with jumps |
| **CAMP** (Huang, Xie, Li 2025, [arXiv 2509.21810](https://arxiv.org/abs/2509.21810)) [S] | A conditional skill discriminator; one policy, many skills | [U] | [U] | [U] | Multi-skill quadruped | Abstract only |
| **ADD** (Zhang, Peng et al. 2025, [arXiv 2505.04961](https://arxiv.org/abs/2505.04961)) [V] | A discriminator over tracking-error vectors | Per-clip tracking | – | – | – | A weight-free tracking aggregator, not a style prior; not for us |
| **SLoMo** (Zhang et al. 2023, [arXiv 2304.14389](https://arxiv.org/abs/2304.14389)) [S] | Video → reconstructed animal motion (cats included) → optimised trajectory → MPC tracking | Casual monocular video | – | About 8 h to process 1 min of video | – | No RL; shows cat motion can be lifted from casual video |

No peer-reviewed physics-based cat locomotion paper with a motion prior was found. Every quadruped prior above is a
**dog**, almost always the same MANN dog. Every paper judges naturalness by video, pose error or cost of transport;
**none ran a user study.**

### 1.2 Against our path: hand rewards plus CaT

| | hand rewards + CaT (today) | AMP prior + task + CaT (proposed) | tracking (DeepMimic) |
|---|---|---|---|
| allowed by the owner rules | yes | yes: a reward on the cat's own state | no, by this design's reading (playback in reward form) |
| naturalness | bounded by what is written; the 31-body walk shows trot-like duty, head counterweighting and belly contacts | bounded by the data and by what the plant can express (§4); on a dog, Escontrela's AMP gaits beat 13 hand terms in cost of transport, judged by video | closest to the clip, but only on the clip |
| number of terms | 18 reward terms + clock + mirror loss + CaT; grows per tell and per skill | task 2–3 + style 1 + CaT safety constraints (about 6); grows per skill only by a data set | 4–5 per clip |
| transfer to run and jump | each gait and jump needs new style terms with no measured recipe; CaT style constraints stop at flat ground | needs data per skill; transitions emerge when the data spans them (Escontrela: pace → canter with speed) | one clip, one policy; Peng 2020 could not do large jumps or runs |
| command interface | commands are inputs; style is fixed | commands are inputs; style per skill by a one-hot (Multi-AMP) or a conditional discriminator (CALM, CAMP) | none; time-locked to the clip |
| failure modes | reward conflicts (air vs contact), exploits of an unmentioned body part, circular gait exam | mode collapse onto a subset of the data; discriminator overfitting (fixed by gradient penalty, replay buffer, velocity features); **a discriminator that asks for motion the plant cannot make**; quality capped by the data's noise | brittle off the clip; RSI needs full states |

### 1.3 What this says for the cat

- An adversarial prior is the standard way to get animal style without per-trait terms, and it works with
  seconds to minutes of data (4.5 s in Escontrela, 0.5 s single clips on AMP's dog).
- It has never been shown on a cat, never on a body with a 6-link tail and 2-link neck, and never from video
  alone. Those are this design's three unknowns, and the first proof (§3.5) is built to answer them cheaply.
- Latent skill spaces (ASE, CALM, PULSE, MaskedMimic) need tens of minutes to hours of data and days to weeks of
  multi-GPU compute. Not for us now; the command pattern (a skill code plus speed and heading) is what we borrow.

## 2. Cat motion data: what exists and is readable

Searched 19 Dec; licence lines are as found, and **[U]** means the licence file itself was not opened.

### 2.1 Cat 3D kinematics and mocap

| source | what is public | licence | gaits, skills | retarget to the 31 bodies |
|---|---|---|---|---|
| Any public whole-body cat mocap | **None found.** No XROMM/XMA Portal cat set, no commercial cat mocap (the Unity, Reallusion and Truebones cat packs are keyframed) | – | – | – |
| Frigon lab, [Dryad doi:10.5061/dryad.bk3j9kdp4](https://datadryad.org/dataset/doi:10.5061/dryad.bk3j9kdp4) (2025) | A 20 KB CSV of cycle, stance and swing durations; the source video (60 fps, two side cameras, DeepLabCut) is not deposited | Dryad terms [U] | Treadmill walk, tied and split belts | No trajectories. Useful as an **exam** check, not as prior data |
| Harnie 2022, Prilutsky lab (slopes, ladders), Beloozerova lab (narrow beams, obstacles), Trank 1996 (crouched walk), Halbertsma 1983, Goslow 1973 | Plots and tables only; no deposit found | Publisher copyright | Walk, trot, gallop timing and joint curves; slopes; ladders; narrow paths; crouch | Raw data **only by request** to the labs. Digitised curves are exam material |
| Harris & Steudel 2002 (jump), Zajac 1981 | Scalars (take-off speed, launch time) | Publisher | Standing jump | Exam scalars |
| Landing: Wu 2019, Wang 2019 ([PMC6721424](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6721424/), [PeerJ 8007](https://peerj.com/articles/8007)) | Scalars (joint excursion and work, peak force per limb); a PeerJ supplement may hold more [U] | Paper CC-BY; data [U] | Drop landings 0.3–2.0 m | Exam scalars |
| Cat righting | Classic film studies only | – | Righting | Exam timings (already in the reference) |

So everything measured about cats that we can read is **already in `cat-reference.json` and the dossier**, and it is
timing, scalars and a few curves. That is exam material (§3.3), not prior data.

### 2.2 Video we could pose-estimate

| source | licence | size | keypoints | fit |
|---|---|---|---|---|
| [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) code; Anipose for multi-camera triangulation | LGPL-3 (DLC) | – | Whatever we label | **The clean route**: our own labels, our own model, our own footage |
| [SuperAnimal-Quadruped](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped) (Ye et al. 2024) | "Modified MIT", academic and **non-commercial**; trained on CC BY-NC images | Quadruped-80K, 45+ species | About 39, side-view 2D; tail and spine points [U] | Fast start for a research proof; a licence risk for a shipped game |
| [Cat Royale](https://arxiv.org/abs/2611.15601) (2026), Zenodo 10.5281/zenodo.19498943 | Not stated [U] | 500 h of video of cats in a room, 5 k pose images, 800+ labelled action clips | [U] | Possibly jumps, climbs and landings of real cats indoors; licence first |
| APT-36K, AP-10K, Animal3D | CC-BY (AP-10K); others [U] | Images or short clips, cats among 30–54 species | 15–26, no spine or tail | Not for motion |
| BANMo / RAC / PPR (Gengshan Yang) | CC BY-NC [U for the videos] | A few cat videos; PPR an iPad RGBD cat set | Neural mesh + skeleton | Proof of concept only |
| SLoMo | – | – | – | Shows casual cat video can be lifted to 3D (§1.1) |
| Public video (YouTube cat jumps, climbs, zoomies) | Uploaders' copyright | Plentiful | – | The only source showing jump-grab-scramble, wall kicks and tree climbing. Usable as private reference only; extracting training data from it is a legal question for the owner |

Monocular 3D animal pose is poor out of the image plane: joint angles off by several to tens of degrees, spine,
neck and tail worst, contacts and forces absent. Side-view 2D is the regime these tools are validated in.

### 2.3 Dog mocap as a fallback

| source | licence | size, content | retarget |
|---|---|---|---|
| MANN dog ([AI4Animation](https://github.com/sebastianstarke/AI4Animation), raw `MotionCapture.zip`) [V] | **CC BY-NC 4.0**, research or education only | One dog, 30 min: about 15 min locomotion (walk, pace, trot, canter), about 15 s of jumps, sit, lie, idle; flat ground; 27 bones incl. spine and tail | Feasible by keypoints; but a dog |
| [RGBD-Dog](https://github.com/CAMERA-Bath/RGBD-Dog) (Kearney 2020) | Academic only, signed release form | 5 dogs; walk, trot, jumps over poles, step on and off a 30 cm table | Feasible; access by form |
| Han 2024 Labrador ([Code Ocean](https://doi.org/10.24433/CO.8441152.v3)) | [U] | 30 min at 120 fps + 9 min stairs; walk, run, jump, sit | Feasible; licence first |
| google-research/motion_imitation clips | Code Apache-2.0; clips derived from MANN, so likely NC [U] | Laikago-retargeted | No (robot skeleton) |
| PFERD horse | [U] | Walk to gallop | Body too different |

A dog prior teaches a dog. The dossier's mistakes list starts with "strides too short and cadence too high (reads
as a small dog)". Cats walk lateral-sequence at high duty with crouched limbs, trot over a narrow speed band, and
gallop with far more spine. Dog data is a fallback for gallop *structure* only (§3.6).

### 2.4 Coverage of the M6 obstacle-course moves

| move | cat data we can get | status |
|---|---|---|
| walk, trot, gallop, half-bound, transitions | own footage; public video (2D) | **data by capture** |
| quick stop, pivot turn, sidestep, backing up | own footage (turns, stops); backing up and sidestep rare in cats | partial; backing and sidestep **none** |
| slopes, stairs | own footage on household stairs | by capture |
| crouch-walk, stalk | own footage (stalking a toy); Trank 1996 numbers for the exam | by capture |
| narrow beam, rail | own footage on a plank or a sofa back; GalvezLopez numbers for the exam | by capture |
| standing jump onto a ledge, jump down and land | own footage (furniture); Cat Royale [U] | by capture, but see the plant ceiling (§4) |
| running long jump, precision jump onto posts | own footage (between furniture, cat-tree posts) | by capture, hard to film |
| jump-grab-scramble | public video only | **none we may use** |
| wall kick | public video only | **none we may use** |
| climbing posts and trees | cat tree / scratching post footage; no claw model in the plant | by capture; plant gap (§4) |
| stumble recovery, get-up, mid-air righting | – | **none** |
| sit, lie, stand, stretch | own footage, plentiful | by capture |

## 3. Proposal for our stack

### 3.1 The data: a small capture of real cats, in 3D keypoints

**Recommended source: our own multi-camera footage of one to three real cats**, tracked with a DeepLabCut model
trained on our own labels and triangulated with Anipose. The whole chain is open code with a clean licence, and
the footage covers most of the move list (§2.4). It needs the owner's decision (§6): a cat, a room, and 3–4
phones at 120–240 fps (slow motion is common on phones) filmed in sync, plus about 200 labelled frames per camera
view to train the tracker.

- **Session plan (one afternoon per cat, [E]):** a 3–4 m runway on the floor (walk, trot, a toy for dashes and
  stalking), a plank at sofa height (beam), household stairs, a cat tree and two pieces of furniture 0.4–1.0 m
  apart (jumps up, down and across), a rope toy for pounces, idle time for sit, lie and stretch.
- **Keypoints, chosen so the plant can match them** (§3.2): nose, skull centre, withers (neck base), mid-back,
  last rib, rump (tail base), tail mid, tail tip; per fore leg the scapula top, elbow and paw; per hind leg the
  hip, knee, hock and paw. 22 points. No digits or carpus, because the plant has none.
- **Per clip, before it is used:** contacts from paw speed and height; stride frequency, duty and footfall
  phases; head bob; paw slip. Printed against the reference's bands as a **data-sanity table**. A clip whose cat
  is off the measured bands (a treadmill-like walk, a stressed crouch) is not dropped silently: it is labelled and
  reported, and the owner sees the table.
- **Size needed** [E, from §1.1]: 60–120 s of walking from at least two cats at 0.3–0.8 m/s for the first proof
  (AMP's humanoid walk used 230 s; Escontrela's dog 4.5 s). Then about 30–60 s per further skill.
- **Fallback for the first proof only**, if no capture is possible soon: side-view public or Cat Royale clips
  through SuperAnimal-Quadruped (non-commercial, research proof only), used in a **2D side-view discriminator**
  (§3.2). A shipped policy is retrained on clean data.
- **Ask the labs** (Frigon, Prilutsky, Beloozerova; Wu and Wang for landings) for raw kinematics: cheap, and
  treadmill and beam data from them would be gold for the exam. Emailing them is outward-facing, so it is the
  owner's call (§6).

### 3.2 The AMP reward on the GPU env

- **Discriminator input.** The 22 keypoints of §3.1, computed on the GPU from body poses (the env already reads
  every body's position and attitude for `pose()`), expressed in the trunk's heading frame (yaw removed, height
  above the ground kept), scaled by the shoulder–hip length so a 3.5 kg and a 5 kg cat compare. Plus their
  velocities. A window of 2 frames at 30 Hz (AMP's s, s′), widened to 4 frames if the walk proof shows rhythm is
  not captured. The sim is resampled to the data's rate.
  - **The keypoint map is task content**: which body and offset each keypoint is. Rust owns it in the spec
    (skills plan §1, one writer), so the game, the judge and the torch mirror agree.
  - **Only what the plant can express.** A feature the plant cannot make (a carpus bend, a 3.4 m/s take-off)
    lets the discriminator win for free; the policy's style reward then collapses to noise. Keypoints are chosen
    to exist on both sides.
  - **2D variant** (fallback data only): project both sides onto the sagittal plane (forward, up). Lateral
    traits (track width, lean) are then left to the exam and to the existing constraints. This variant is this
    design's own idea, not a published method; the walk proof tests it if it is used.
- **Loss and stabilisers (AMP's, unchanged):** LSGAN, gradient penalty 10, replay buffer of past policy windows,
  style reward max(0, 1 − ¼(D − 1)²) in [0, 1]. Discriminator MLP 1024-512, updated with each PPO epoch. Cost
  [E]: under 10 % of a training iteration next to the 31-body physics.
- **Reward:** r = w_task · r_task + w_style · r_style, both ≥ 0 (CaT needs non-negative rewards), with Escontrela's
  0.35/0.65 as the start. **r_task** for the walk: speed and yaw-rate tracking (two terms). **No reference-state
  init:** keypoints are not full states, so episodes start from the settled stand, as today.
- **Mode collapse guard:** per-skill discriminators (Multi-AMP) rather than one over everything, and the data
  labelled by skill. Watch: the discriminator's accuracy on held-out clips (overfitting shows as train ≫ held-out)
  and the spread of stride frequency and duty across speeds in training (a collapsed policy uses one gait at every
  speed).

### 3.3 What stays as CaT constraints, what the prior replaces

| today (facts §5) | with the prior |
|---|---|
| speed tracking, yaw/heading, goal reach | **kept** as the task reward |
| alive bonus, height target, upright | dropped; falls end the episode as today; height and posture become style |
| gait clock in the obs; `contact_ok`, `stance_speed`, `swing_load` (periodic), `air`, mirror loss, the gait table in `gait(v)` | **replaced** by the prior. Mirror loss: kept only if the data is mirrored and the policy still veers |
| head, neck and posture patches (counterweight, belly) | **replaced** by the prior for style; the belly stays a hard constraint (below) |
| power, action rate | kept, as soft CaT constraints (safety, not style) |
| over-cap torque | needs nothing: the physics boxes torque at the Hill caps on both engines |
| non-paw body on the floor (belly, head, elbows, hocks; tail allowed) | **hard CaT constraint**, as CaT's knee and base contacts |
| paw slip while loaded, paw force above a limit, joint-limit margin, joint speed | soft CaT constraints (CaT's own safety list) |
| CaT style constraints (base orientation, air time, contact count) | **dropped**: these were the flat-ground style terms |

About 3 reward terms and 7 constraints, against 18 terms + clock + mirror today.

### 3.4 The exam stays independent of the prior

The prior's data and the exam must never share a source, or the exam measures how well the cat copies its own
training set.

1. **The verdict is the ABA judge's, as today** (`eval.py`, skills plan §1). Nothing from the discriminator (its
   score, its accuracy, the style return) appears in `pass.json` or any gate.
2. **The style gates come from the measured literature**: the walk, trot, gallop, crouch, jump and landing bands
   in `cat-reference.json` → `checks`, scored by the existing metrics scorer (`analysis::metrics::score`) on ABA
   telemetry of the policy. Those numbers come from papers (Halbertsma, Galvez-López, Zubair, Trank, Wu, Wang,
   Harris & Steudel), not from our clips.
3. **The clips are never authored from those numbers.** No keyframed, synthesised or literature-shaped clip
   enters the prior. That rules out building a "reference walk" from the dossier's [E] joint-curve template: it
   would make every walk check circular. A clip from a real cat may disagree with the literature; that shows in the
   data-sanity table (§3.1), and the exam still gates against the literature.
4. **Footfall order and duty are now outcomes**, not commands. The skills plan's circularity (the clock dictates
   what the criterion checks) goes away for the walk and the free gaits.
5. **The owner's eye, blind.** For each passed skill, 10 pairs of off-screen clips (prior policy against the
   best hand-reward policy, same commands, random order, no labels) go to the owner. The owner's choice is
   reported next to the gates. It is not a gate; the literature bands are.

### 3.5 The smallest first proof: the walk

- **Setup.** The 31-body cat on the GPU env (tissue tree once row T lands, else `anatomy31` as w31a), from scratch
  (stand stage as w31a, then the walk with the prior), commands: speed 0.3–0.8 m/s and yaw rate ±0.5 rad/s, held
  2–6 s. Reward and constraints as §3.3. One discriminator, walk data only (§3.1).
- **Control arm.** The same run with w_style = 0 (task + CaT only), so the prior's effect is measured, not assumed
  (Escontrela's "no style" baseline). w31b is the third reference: today's best hand-reward walk.
- **Pass (all on the 31-body ABA, 20 cats × 30 s, deterministic, starts ±0.1 rad):**
  - the walk criterion of the skills plan (§2e): 0 falls, speed ≥ 0.75 × asked, heading within 20°, every leg
    stepping, no body but paws and tail on the floor, torque ≤ 1.02 × cap, same verdict at 120 sweeps;
  - the reference's walk checks at 0.6 m/s asked: hind duty 0.55–0.70, fore − hind duty 0 to +0.08, LF phase
    0.15–0.27, RH phase 0.45–0.55, stride frequency 1.2–1.6 Hz, step width 2–5 cm, register −0.05 to +0.15
    stride, paw slip ≤ 3 mm, pelvis bob 8–25 mm, head vertical 5–20 mm, head pitch 1–5°, spine pitch 0–5°;
  - **at least 9 of those 12 in band, and at least 4 more in band than w31b**, with no non-paw floor contact.
- **Kill rule.** If the prior arm has not stood and walked by 1 G, or ends no better than the control arm on the 12
  checks, stop: the prior is not worth its data, and the plan stays on hand rewards (§5).
- **Budget [E].** 1 G per arm at the planned 60 k steps/s (skills plan §4), about 4.6 h each with the
  discriminator's overhead: **about 10 GPU-h for both arms**, plus about 1 h of ABA judging through `heavy`.
  For scale: w31a walked at 0.4 m/s after about 0.02 G (iteration 160 × 131 k samples) and its whole 1.5 h run was 0.35 G, and Escontrela's AMP dog trained 16 h on a V100.
- **Code (owners per the skills plan, raised, not edited by this worker):** the keypoint map and its spec entry
  (task-core, Rust); the discriminator, replay buffer and reward mix in the trainer (task-core, `tools/gpu-learn`);
  a walk-prior stage file (walk31); the capture-to-keypoints pipeline in a new `tools/motion-data` (a new
  worker). No ABA change.

### 3.6 The path to trot, gallop, jumps and the course

Each step adds a skill's data and discriminator to the locomotion family (Multi-AMP), keeps every earlier gate
(the skills plan's family regression rule), and is judged against the literature bands.

| step | data | discriminator | extra task terms | exam (from `checks` and the skills plan) |
|---|---|---|---|---|
| trot | runway footage at 1–2 m/s (cats trot briefly; may be scarce) | locomotion, or one shared with walk if transitions are wanted | – | trot duty 0.38–0.55, diagonal sync ≤ 0.06, 2.2–2.9 Hz; transitions 0.9–1.2 m/s |
| half-bound, gallop | dashes after a toy at 240 fps; dog canter (MANN) only if cat dashes are too few, and then the gate says so | locomotion (gallop) | – | 2.5–4 Hz, duty 0.29–0.44, pelvis bob 40–80 mm, spine excursion 20–45° [E]; top speed is a plant question first (skills plan §2a) |
| crouch-walk, beam | stalking a toy; the plank | one each, selected by command (§3.7) | beam: lateral position on the beam | crouch hip-height ratio 0.5–0.75, stride scale 0.85–1.05; beam speed ~0.42 m/s and constant swing (GalvezLopez) |
| jumps up, down, across | furniture jumps **no higher than the plant can reach** (skills plan §0.7: about 0.2 m COM rise; ledges up to about 0.25–0.5 m) | jump | target point, landing on target (skills plan §2c) | take-off launch 0.10–0.20 s; landing fore-first 15–80 ms, fore cushioning 35–60 ms; the skills plan's absolute bars |
| precision jump onto posts | cat-tree posts | jump (shared) | landing within the post's top | as jumps |
| jump-grab-scramble, wall kick, climbing | **none usable** | style weight 0 (Multi-AMP's data-free skills), or the jump discriminator for the flight part only | the skills plan's hand terms (§2c, §2d) | the skills plan's absolute bars; climbing needs a claw-grip model first |
| get-up, righting, stumble recovery | none | style weight 0 | skills plan §2b, warm-started from the hand-built controllers if the owner allows (its decision 2) | the hand-built gates |
| sit, lie, stand, stretch (later) | idle footage | idle | pose command | owner's eye only (no measured bands) |

### 3.7 How player commands reach the policy

One command vector, built by the game each control step and shared by every locomotion skill:
- **Motion:** forward speed, lateral speed (sidestep), yaw rate; from the stick and the run button.
- **Skill code:** one-hot {walk-family, crouch, beam, jump, climb, …}. It picks the discriminator during training
  (Multi-AMP) and is an input to the policy, so one locomotion policy holds several styles. Speed alone selects
  walk, trot or gallop inside the walk-family: the gait is the policy's, learned from data that spans speeds, not
  commanded (unlike the skills plan's §2a). If the owner wants a stalking walk at trot speed, the crouch code asks
  for it.
- **Target:** for jumps and climbs, the target point (and wall normal) in the trunk's yaw frame, as the skills plan's
  §1 target block; plus the height map.

The game's **selector** (skills plan §3) maps player input to the skill code and target: the jump button with a
ledge in front sets `jump` and the ledge edge; walking onto a beam sets `beam`; crouch under a bar sets `crouch`.
It hands over to the fall and get-up policies on the skills plan's envelope rule, unchanged. This replaces the
skills plan's commanded gait parameters (frequency, phase offsets, duty) for locomotion; the rest of its task
interface is unchanged.

## 4. Risks

| risk | why it matters | what limits it |
|---|---|---|
| **No cat data unless we capture it** | The proof and every later skill wait on footage | Owner decision 1 (§6); the 2D fallback for the proof only |
| **The plant cannot do what the cat in the clip does** | Jump take-off is about 2.0 m/s against a real cat's 3.43 (skills plan §0.7); paws are spheres with no carpus; no claws. A discriminator shown higher jumps or digit motion wins for free and its reward turns to noise | Keypoints only the plant has; jump clips limited to the plant's reach; data-free style for moves past it |
| **Mode collapse / overfitting** | With minutes of data, the policy may use one gait at every speed, or the discriminator may memorise clips | Per-skill discriminators, gradient penalty, replay buffer (AMP); the held-out-clip monitor; the speed-spread monitor |
| **Noisy keypoints teach noise** | Monocular 3D is poor; 2D lacks lateral motion; triangulated 3D still jitters on tail and spine | Multi-view capture; low-pass filtering of clips; the data-sanity table; a 4-frame window if needed |
| **The head counterweight may be the plant's, not the reward's** | If the neck's strength or the missing tissue make a counterweight the only way to balance, the prior can only fight it | The control arm (§3.5) separates reward from plant; run on the tissue tree once row T lands |
| **GPU–ABA transfer** | A style found on MuJoCo may not survive on the ABA | Unchanged from the skills plan: the transfer check every 30 min and the ABA verdict |
| **Licences** | MANN, SuperAnimal and BANMo are non-commercial; public video is the uploaders'. A shipped policy trained on them may inherit a restriction | Own capture for anything shipped; owner decision 2 (§6) |
| **The style weight** | Too high and the cat ignores commands; too low and the style fades | Escontrela's 0.65/0.35 as start; speed and heading tracking are gated |
| **Data-free moves stay hand-written** | Wall kick, scramble, climbing, get-up look like today's patches | Accepted; they are rare, short and fast, and the skills plan already budgets them |

## 5. Recommendation: hybrid, gated on the walk proof

- **Do not switch wholesale.** There is no public cat data, half the move list has no cat data at all, and the
  plant cannot reach what a real cat does in jumps.
- **Do not stay.** Each un-catlike trait costs a term, the terms fight (the trot-like duty came back on the
  31-body cat), the 31-body neck, head and tail open new faults no term names, and the gait exam is circular.
- **Hybrid.** Physics limits and safety stay CaT constraints (they are what CaT is good at). Task rewards stay.
  Style comes from per-skill AMP discriminators on real cat footage where it exists, and from the skills plan's
  hand terms only where no data can exist. The exam stays the ABA judge plus the literature bands, which the prior
  never sees.
- **Order.** (1) Owner decisions (§6). (2) Capture and the keypoint pipeline (no GPU). (3) The walk proof, both arms,
  about 10 GPU-h, judged on the ABA. (4) If it passes: the trot and gallop rows of the skills plan train with the
  prior in place of the commanded-gait clock; the jump rows add the jump discriminator. If it fails by the kill rule:
  stay on the skills plan as written, and report why.
- **The skills plan changes only in §2a (gaits) and §3 (commands)** if the proof passes; its task interface, judge,
  schedule, transfer check and ownership stand.

## 6. Owner decisions this needs

1. **Capture real cats?** One to three cats, an afternoon each, 3–4 phones in slow motion, in a home with stairs,
   a plank and a cat tree. Without it, the prior rests on non-commercial or third-party data.
2. **Licences.** May research-only data (SuperAnimal weights, MANN dog, Cat Royale if non-commercial) be used for
   the walk proof only, with every shipped policy retrained on own footage?
3. **Email the labs** (Frigon, Prilutsky, Beloozerova; the landing authors) asking for raw kinematics for the exam?
4. **GPU time:** about 10 GPU-h for the walk proof, inside the skills plan's schedule.
5. **Tracking rewards:** this design reads "tracked walks are dead" as excluding DeepMimic-style tracking rewards
   too. Confirm.

## 7. Sources

Methods: Peng et al. 2018 (DeepMimic) arXiv 1804.02717; Peng et al. 2020 arXiv 2004.00784,
github.com/google-research/motion_imitation; Peng et al. 2021 (AMP) arXiv 2104.02180; Peng et al. 2022 (ASE)
arXiv 2205.01906; Tessler et al. 2023 (CALM) arXiv 2305.02195; Luo et al. 2024 (PULSE) arXiv 2310.04582; Tessler et
al. 2024 (MaskedMimic) arXiv 2409.14393; Zhang, Starke, Komura, Saito 2018 (MANN) doi 10.1145/3197517.3201366;
Luo et al. 2020 (CARL) arXiv 2005.03288; Escontrela et al. 2022 arXiv 2203.15103; Vollenweider et al. 2023
(Multi-AMP) arXiv 2203.14912; Han et al. 2024 arXiv 2308.15143; Caluwaerts et al. 2023 (Barkour) arXiv 2305.14654;
Luo et al. 2025 doi 10.1002/adrr.202500032 (news report only); Huang, Xie, Li 2025 (CAMP) arXiv 2509.21810;
Zhang, Peng et al. 2025 (ADD) arXiv 2505.04961; Zhang et al. 2023 (SLoMo) arXiv 2304.14389; Chane-Sane et al. 2024
(CaT) arXiv 2403.18765.

Data: AI4Animation (MANN dog, CC BY-NC 4.0); RGBD-Dog (github.com/CAMERA-Bath/RGBD-Dog); Han 2024 Code Ocean
doi 10.24433/CO.8441152.v3; DeepLabCut and SuperAnimal-Quadruped (huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped);
Anipose (Karashchuk et al. 2021); AP-10K; APT-36K; Animal3D arXiv 2308.11737; BANMo/RAC/PPR (Gengshan Yang);
Cat Royale arXiv 2611.15601; Frigon lab Dryad doi 10.5061/dryad.bk3j9kdp4; Wu 2019 PMC6721424; Wang 2019 PeerJ 8007.
Cat numbers: `assets/reference/cat-reference.json` and `docs/reference/cat-anatomy-dossier.md`, with their sources.

Not verified: Wu et al. 2023 RA-L (AMP legged locomotion; no paper found); the Luo 2025 jump paper beyond a news
report; CAMP beyond its abstract; SuperAnimal's tail and spine keypoints; the licences marked [U].
