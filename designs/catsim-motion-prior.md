# physcat motion prior: a learned style reward for a cat-like 31-body cat (design and research, rev. 2, 19 Dec)

Question from the owner: the learned 31-body cat (`tools/gpu-learn`, PPO + CaT soft constraints) walks, but it
looks un-catlike, and each fault gets its own patch: trot-like duty, the head used as a counterweight, the belly
touching the floor. Is this the right way to get accurate cat behaviour, including running and jumping, for a
game where the player steers the cat through obstacle courses (M6, "Obstacle-course moves")?

Short answer: **hybrid.** Keep the physics limits as CaT constraints, and keep the task rewards and a constant
alive term. Replace the hand-written *style* terms (gait clock, `air`, periodic windows, head and posture patches)
with an adversarial motion prior (AMP) trained on real cat footage retargeted onto the 31-body cat. Do this only
**after** one walk proof on the GPU shows it beats today's hand reward, retrained on the same plant, on checks whose
*numbers* come from papers, not from the prior's data. (The prior does see duty, phase, bob and head motion, since
they are in any trajectory; what it never sees is the bands' source.) A full switch is not possible: no public cat
motion data exists, and half of the move list (wall kick, jump-grab-scramble, climbing, get-up) has no cat data of
any kind. Staying where we are means one term per tell, and the dossier lists about twenty tells (§1.3).

Owner rules this design keeps:
- **Physics drives every motion.** No joint-angle playback, no kinematic blending. The prior is a reward: a
  discriminator scores short windows of the *simulated* cat's own state. The policy never sees a clip, a phase or
  a target pose. Retargeted clips are used for three things, none of them playback in the game: the
  discriminator's "real" side, start states in training (reference-state init, §3.2), and an offline measurement
  of what the plant can reach (§3.5).
- **Tracked walks are dead.** This design also rules out time-indexed tracking rewards (DeepMimic-style,
  §1.1): they are playback in reward form. If the owner reads that rule more narrowly, §1.1 says what that
  would buy.
- **GPU env trains, the Rust ABA judges** (skills plan, `designs/catsim-skills-tasks.md`). The prior lives only on
  the GPU side; no verdict reads it (§3.4).

Read for this: `designs/catsim-skills-tasks.md` (rev. 2); the training facts dossier
(`reports/training-explainer/facts.md`, hub); the reward audit (`reports/reward-audit/reward-audit.md`, hub);
the hub's `shots/sources/` (critics, the CaT source check, and `critic-motion-prior.md`, the review this revision
answers); `docs/reference/cat-anatomy-dossier.md` and `assets/reference/cat-reference.json`; M6.md.

Marks: **[V]** read in the paper or page itself; **[S]** from an abstract, a search snippet or a news report;
**[U]** not verified. Cat-data tags [M]/[D]/[E] are the reference file's own.

### What changed in rev. 2

Prompted by the independent critic (`shots/sources/critic-motion-prior.md`). Where this revision disagrees with it,
§8 says why.
- **Retargeting:** every clip is fitted onto the 31-body tree by IK before use. The discriminator sees plant
  features (joint angles and FK end effectors) on both sides, never raw camera keypoints (§3.1, §3.2).
- **Reference-state init is back**, mixed with stand starts so the judge's stand start is still trained (§3.2).
- **A constant alive term (1.5, the audit's merge) stays in every arm**, so a CaT cut still costs something while
  the style reward is near 0 (§3.3).
- **Plant ceiling before training:** the walk checks are measured on the retargeted clips replayed kinematically on
  the plant. Only checks the cat's own motion can reach on the plant count in the pass bar (§3.5).
- **The comparison arm is today's hand reward retrained on the same plant, budget and start**, with 2 seeds per
  main arm, checks at 0.4 and 0.6 m/s, and a pass judged on the worse seed (§3.5).
- **Budget:** about 25–45 GPU-h with early stops, not 10 (§3.5, §6).
- **Data:** Cat Royale is CC BY-NC-ND and 2D at 60 fps, so it leaves the fallback. Added: AcinoSet (felid 3D),
  CoP3D, RLWAV (video-classifier reward from the CaT group), Kirin/AiM3D and DogMo. The SuperAnimal keypoint set is
  corrected, and the 2D fallback is marked as not carrying over (§1.1, §2).
- **Features and data hygiene:** ear bases for head roll; no tail in the walk discriminator; the knee derived in
  IK; the same low-pass on the sim side; inclusion rules written before capture; whole-cat hold-out (§3.1, §3.2).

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
| **AMP** (Peng, Ma, Abbeel, Levine, Kanazawa 2021, [arXiv 2104.02180](https://arxiv.org/abs/2104.02180)) [V] | A discriminator on state transitions (s, s′) scores how much the motion looks like the dataset; LSGAN loss, gradient penalty w_gp = 10, replay buffer, style reward bounded in [0, 1] | Humanoid: 434 s in 56 clips. A 64-DoF simulated dog on MANN clips (single clips 0.45–0.73 s), retargeted to the character | Task reward only (heading, location, obstacles), weighted 0.5/0.5 against style | 100–300 M samples, 30–140 h on 16 CPU cores | Trot, pace, canter on the simulated dog; locomotion with tasks | Mode collapse on large diverse sets (imitates a subset); gradient penalty and velocity features are "vital" (Fig. 8); weaker pose match than tracking on single clips (dog trot error 0.026 vs 0.019 m) |
| **ASE** (Peng et al. 2022, [arXiv 2205.01906](https://arxiv.org/abs/2205.01906)) [V] | AMP plus a latent skill code with a mutual-information term | 187 human clips | Per task, on a high-level policy that outputs the latent | "Over 10 billion samples … about 10 days on a single GPU" | Human skills | AMP-style imitation "prone to mode-collapse"; the MI and diversity terms are the fix |
| **CALM** (Tessler et al. 2023, [arXiv 2305.02195](https://arxiv.org/abs/2305.02195)) [V] | Conditional discriminator plus a motion encoder; latents steerable | 160 clips, over 30 min (human) | Heading and speed by a high-level policy; a state machine composes tasks | 4 096 envs, one A100, 5 billion steps | Human skills | Addresses ASE's imprecise encoder and its mode collapse |
| **PULSE** (Luo et al. 2024, [arXiv 2310.04582](https://arxiv.org/abs/2310.04582)) [S] | Distils a tracker into a latent space; no adversary | 40 h of AMASS | – | About 1 billion samples to distil | Human | Needs a full tracker first |
| **MaskedMimic** (Tessler et al. 2024, [arXiv 2409.14393](https://arxiv.org/abs/2409.14393)) [V] | Masked-goal tracking distilled into one policy; joystick, path, text and keyframes are partial constraints | Large human mocap | – | 16 384 envs, 4 A100, about 2 weeks | Human | Needs a full-body tracking expert first |
| **MANN** (Zhang, Starke, Komura, Saito 2018, [DOI](https://doi.org/10.1145/3197517.3201366), [AI4Animation](https://github.com/sebastianstarke/AI4Animation)) [V] | Kinematic (no physics): mixture-of-experts motion network | 30 min of one dog, mirrored: locomotion 1 829 s, jump 30 s, sit 498, lie 397, idle 1 614 (with mirror) | – | – | Walk, pace, trot, canter, jump, sit, lie | Kinematic only; the source of almost every later quadruped prior |
| **CARL** (Luo et al. 2020, [arXiv 2005.03288](https://arxiv.org/abs/2005.03288)) [V] | Tracking MANN output, a GAN adapter on the control latent, then RL fine-tuning | 1 min of MANN output per control | Speed or heading | About 250 h for the low level, 25–40 h fine-tuning | Physics dog: pace, trot, canter; switches trot to canter with speed | Tracking stage; locomotion only |
| **Escontrela et al. 2022**, *AMP make good substitutes for complex reward functions* ([arXiv 2203.15103](https://arxiv.org/abs/2203.15103)) [V] | AMP (LSGAN, w_gp 10, style 0.65, task 0.35) on **joint-space states**: joint angles, FK end effectors, finite-difference velocities | **4.5 s** of German Shepherd (pace, trot, canter **and turning in place**) from MANN, **IK-retargeted onto the robot** | **Only 2 task terms** (exp linear and yaw velocity) against a 13-term hand style reward | **4 billion steps**, 5 280 envs, 16 h on one V100, policy at 30 Hz; **with reference-state init** | Pace at 1 m/s, canter with flight at 2 m/s; real A1 | Cost of transport 0.93–1.12 (AMP) against 1.37–1.54 (13 terms); no style at all gives "violent and jittery" motion, "too violent to deploy". Retargeting, RSI and 4 G steps are what made 4.5 s of data enough |
| **Multi-AMP** (Vollenweider et al. 2023, [arXiv 2203.14912](https://arxiv.org/abs/2203.14912)) [V/S] | One discriminator per style; a one-hot style command to the policy | Several small style sets | Task per style; "data-free" skills run with style weight 0 | [U] | Walk, duck, stand-up switches on a wheeled-legged robot | Data sizes not extracted |
| **Han et al. 2024**, *Lifelike agility and play in quadrupedal robots* (Nat. Mach. Intell., [arXiv 2308.15143](https://arxiv.org/abs/2308.15143)) [V] | Tracking into a VQ-VAE primitive library, then distilled environment policies; adversarial reward only on the high level | About 30 min of a Labrador at 120 fps plus 9 min of stairs ([Code Ocean](https://doi.org/10.24433/CO.8441152.v3); licence [U]) | Heading command; chase-tag by self-play | Up to 4 V100 × 4 days; traversal tasks under 6 h | Hurdles, free-running over blocks, stairs, chase tag | Mostly tracking; the closest published "dog-like obstacle course" |
| **Barkour** (Caluwaerts et al. 2023, [arXiv 2305.14654](https://arxiv.org/abs/2305.14654)) [V] | **No prior**: hand-written multi-term rewards; specialists distilled into a Transformer | – | Many | – | Weave poles, A-frame, broad jump | The hand-reward baseline for courses; robot-like style |
| **RLWAV** (Chane-Sane, Roux, Stasse, Mansard 2024, [arXiv 2412.04273](https://arxiv.org/abs/2412.04273)) [S, abstract] — **the CaT group** | A video classifier trained on wild-animal footage gives the reward: "does this look like walking / jumping / keeping still" | Wild-animal video only; **no keypoints, no reference trajectories** | No skill-specific rewards, per the abstract | [U] | Solo quadruped: walk, jump, keep still | Coarse: it rewards the action class, and whether it can tell a cat's walk from a dog's is not shown [I]. The only precedent for style from video alone, and it already sits next to CaT |
| **Luo et al. 2025**, quadruped jumping through constrained space (Adv. Robotics Research, DOI 10.1002/adrr.202500032) [S, news report only] | Adversarial imitation on dog mocap (pace, canter, steer, jump); a high-level policy outputs only speed and turn rate | Dog mocap | – | About 6 h | Jumps through tight spaces | Unread; the closest precedent for steering an AMP skill set with jumps |
| **CAMP** (Huang, Xie, Li 2025, [arXiv 2509.21810](https://arxiv.org/abs/2509.21810)) [S] | A conditional skill discriminator; one policy, many skills | [U] | [U] | [U] | Multi-skill quadruped | Abstract only |
| **ADD** (Zhang, Peng et al. 2025, [arXiv 2505.04961](https://arxiv.org/abs/2505.04961)) [V] | A discriminator over tracking-error vectors | Per-clip tracking | – | – | – | A weight-free tracking aggregator, not a style prior; not for us |
| **SLoMo** (Zhang et al. 2023, [arXiv 2304.14389](https://arxiv.org/abs/2304.14389)) [S] | Video → reconstructed animal motion (cats included) → optimised trajectory → MPC tracking | Casual monocular video | – | About 8 h to process 1 min of video | – | No RL; shows cat motion can be lifted from casual video |
| **Kirin / AiM3D** (Zhao et al. 2026, [arXiv 2609.01823](https://arxiv.org/abs/2609.01823)) [S, abstract] | Not a controller: reconstructs 3D quadruped motion at scale from in-the-wild video | In-the-wild video | – | – | – | May hold reconstructed cat motion; licence and cat coverage **[U]**. Check before filming (§6, decision 1) |

No peer-reviewed physics-based cat locomotion paper with a motion prior was found. Every quadruped AMP prior above
is a **dog**, almost always the same MANN dog, and **every one retargets the data onto the robot first** (Peng
2020, AMP, Escontrela). Every paper judges naturalness by video, pose error or cost of transport; **none ran a user
study.** No paper was found that combines CaT's termination scaling with a non-stationary adversarial reward;
RLWAV, from the same group, is the nearest [S].

### 1.2 Against our path: hand rewards plus CaT

| | hand rewards + CaT (today) | AMP prior + task + CaT (proposed) | tracking (DeepMimic) |
|---|---|---|---|
| allowed by the owner rules | yes | yes: a reward on the cat's own state | no, by this design's reading (playback in reward form) |
| naturalness | bounded by what is written; the 31-body walk shows trot-like duty, head counterweighting and belly contacts | bounded by the data and by what the plant can express (§4); on a dog, Escontrela's AMP gaits beat 13 hand terms in cost of transport, judged by video | closest to the clip, but only on the clip |
| number of terms | 18 reward terms + clock + mirror loss + CaT; grows per tell and per skill | task 2 + alive + style 1 + CaT safety constraints (about 8); grows per skill only by a data set | 4–5 per clip |
| transfer to run and jump | each gait and jump needs new style terms with no measured recipe; CaT style constraints stop at flat ground | needs data per skill; transitions emerge when the data spans them (Escontrela: pace → canter with speed) | one clip, one policy; Peng 2020 could not do large jumps or runs |
| command interface | commands are inputs; style is fixed | commands are inputs; style per skill by a one-hot (Multi-AMP) or a conditional discriminator (CALM, CAMP) | none; time-locked to the clip |
| failure modes | reward conflicts (air vs contact), exploits of an unmentioned body part, circular gait exam | mode collapse onto a subset of the data; discriminator shortcuts (skeleton geometry, label noise) and overfitting (fixed by retargeting, matched filtering, gradient penalty, replay buffer); **a discriminator that asks for motion the plant cannot make**; quality capped by the data's noise | brittle off the clip; RSI needs full states |

### 1.3 What this says for the cat

- An adversarial prior is the standard way to get animal style without per-trait terms, and it works with
  seconds to minutes of data (4.5 s in Escontrela, 0.5 s single clips on AMP's dog), **provided the data are
  retargeted to the robot, starts are drawn from the data, and the budget is billions of steps** (Escontrela).
- It has never been shown on a cat, and never on a body with a 6-link tail and a 2-link neck. Style from video
  alone has one precedent, RLWAV, but as a coarse action classifier rather than a pose prior. Those are this
  design's unknowns, and the first proof (§3.5) is built to answer them cheaply.
- Latent skill spaces (ASE, CALM, PULSE, MaskedMimic) need tens of minutes to hours of data and days to weeks of
  multi-GPU compute. Not for us now; the command pattern (a skill code plus speed and heading) is what we borrow.

## 2. Cat motion data: what exists and is readable

Searched 19 Dec, rechecked by the critic the same day; licence lines are as found, and **[U]** means the licence
file itself was not opened. **Which data to use is the owner's choice (§6, decisions 1 and 2).** This section only
says what each source can and cannot do.

### 2.1 Cat and felid 3D kinematics and mocap

| source | what is public | licence | gaits, skills | retarget to the 31 bodies |
|---|---|---|---|---|
| Any public whole-body domestic-cat mocap | **None found**, and no XROMM/XMA Portal cat set either. The Unity and Reallusion cat packs are keyframed; Truebones Zoo is now sold ($100, royalty-free) and whether its cat is keyframed or mocap is **[U]** | – | – | – |
| **AcinoSet** (Joska et al. 2021, [arXiv 2103.13282](https://arxiv.org/abs/2103.13282), [repo](https://github.com/African-Robotics-Unit/AcinoSet)) [V] | Running **cheetahs**, six synced GoPros at 90/120 fps; 119 490 frames, 7 588 hand-labelled; 3D trajectories; the model has spine, tail base and tail mid | **No licence file** (all rights reserved by default); ask the authors | Gallop at speed, spine flexion, tail use | Feasible by IK, with the caveat that a cheetah is not a house cat (longer legs, rotary gallop). The **first fallback for gallop structure**, ahead of the MANN dog (§3.6) |
| Frigon lab, [Dryad doi:10.5061/dryad.bk3j9kdp4](https://datadryad.org/dataset/doi:10.5061/dryad.bk3j9kdp4) (2025) | A 20 KB CSV of cycle, stance and swing durations; the source video (60 fps, two side cameras, DeepLabCut) is not deposited | Dryad terms [U] | Treadmill walk, tied and split belts | No trajectories. Useful as an **exam** check, not as prior data |
| Harnie 2022, Prilutsky lab (slopes, ladders), Beloozerova lab (narrow beams, obstacles), Trank 1996 (crouched walk), Halbertsma 1983, Goslow 1973 | Plots and tables only; no deposit found | Publisher copyright | Walk, trot, gallop timing and joint curves; slopes; ladders; narrow paths; crouch | Raw data **only by request** to the labs. Digitised curves are exam material |
| Harris & Steudel 2002 (jump), Zajac 1981 | Scalars (take-off speed, launch time) | Publisher | Standing jump | Exam scalars |
| Landing: Wu 2019, Wang 2019 ([PMC6721424](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6721424/), [PeerJ 8007](https://peerj.com/articles/8007)) | Scalars (joint excursion and work, peak force per limb); a PeerJ supplement may hold more [U] | Paper CC-BY; data [U] | Drop landings 0.3–2.0 m | Exam scalars |
| Cat righting | Classic film studies only | – | Righting | Exam timings (already in the reference) |

So everything measured about domestic cats that we can read is **already in `cat-reference.json` and the dossier**,
and it is timing, scalars and a few curves. That is exam material (§3.4), not prior data.

### 2.2 Video we could pose-estimate, and video-level rewards

| source | licence | size | keypoints | fit |
|---|---|---|---|---|
| [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) code; Anipose for multi-camera triangulation | LGPL-3 (DLC) | – | Whatever we label | **The clean route**: our own labels, our own model, our own footage |
| [SuperAnimal-Quadruped](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped) (Ye et al. 2024) [V] | "Modified MIT", academic and **non-commercial**; trained on CC BY-NC images | Quadruped-80K, 45+ species | 39, side-view 2D: spine `back_base/back_middle/back_end`; tail **`tail_base`, `tail_end` only**; per leg only thigh, knee and paw; ears. **No scapula top, no hock, no tail mid** | Fast start for a research proof, a licence risk for a shipped game. It **cannot produce the label set of §3.1** (no hock, no scapula), so a proof run on it tests a different discriminator from the one that would ship (§3.1, fallback) |
| [Cat Royale](https://arxiv.org/abs/2611.15601) (Hartley et al. 2026), Zenodo 10.5281/zenodo.19498943 [V] | **CC BY-NC-ND 4.0** | 500 h, three cats over 12 days, fixed room cameras, **1080p at 60 fps**; 5 k pose images; 800+ labelled action clips ("locomotor play", "predatory", "hunting"; none of the first 17 classes is a jump or climb) | **18 2D points, visible ones only**: paws, elbows, knees, hips, shoulders, eyes, nose, neck, tail root, tail tip. No spine, no tail mid | **Not used.** No Derivatives most likely rules out training on keypoints extracted from it, even for research (a legal call for the owner), and 60 fps is too slow for landings (fore-first touchdown in 15–80 ms is 1–5 frames) |
| **CoP3D** (Sinha et al. CVPR 2023, [repo](https://github.com/facebookresearch/cop3d), [arXiv 2211.03889](https://arxiv.org/abs/2211.03889)) [S] | **CC BY-NC 4.0** | 4 200 smartphone videos of cats and dogs, with camera intrinsics, extrinsics and masks | None (masks and cameras) | Built for new-view synthesis, so most pets are probably fairly still [I]. Not walk data; a licensed cat video set for testing a pose estimator or the IK fit |
| RLWAV-style video classifier ([arXiv 2412.04273](https://arxiv.org/abs/2412.04273)) [S] | Depends on the footage | Wild-animal video | None | A reward route that needs **no keypoints and no capture** (§3.1, route C) |
| Kirin / AiM3D ([arXiv 2609.01823](https://arxiv.org/abs/2609.01823)) [S] | [U] | At scale, in-the-wild | Reconstructed 3D | Possibly reconstructed cat motion; check licence and cat coverage **before** filming |
| APT-36K, AP-10K, Animal3D | CC-BY (AP-10K); others [U] | Images or short clips, cats among 30–54 species | 15–26, no spine or tail | Not for motion |
| BANMo / RAC / PPR (Gengshan Yang) | CC BY-NC [U for the videos] | A few cat videos; PPR an iPad RGBD cat set | Neural mesh + skeleton | Proof of concept only |
| SLoMo | – | – | – | Shows casual cat video can be lifted to 3D (§1.1) |
| Public video (YouTube cat jumps, climbs, zoomies) | Uploaders' copyright | Plentiful | – | The only source showing jump-grab-scramble, wall kicks and tree climbing. Usable as private reference only; extracting training data from it is a legal question for the owner |

Monocular 3D animal pose is poor out of the image plane: joint angles off by several to tens of degrees, spine,
neck and tail worst, contacts and forces absent. Side-view 2D is the regime these tools are validated in.

### 2.3 Dog mocap as a fallback

| source | licence | size, content | retarget |
|---|---|---|---|
| MANN dog ([AI4Animation](https://github.com/sebastianstarke/AI4Animation), raw `MotionCapture.zip`) [V] | **CC BY-NC 4.0**; the README says the project is "only for research or education purposes" | One dog, 30 min: about 15 min locomotion (walk, pace, trot, canter), about 15 s of jumps, sit, lie, idle; flat ground; 27 bones incl. spine and tail | Feasible by IK; but a dog |
| [RGBD-Dog](https://github.com/CAMERA-Bath/RGBD-Dog) (Kearney 2020) | Academic only, signed release form | 5 dogs; walk, trot, jumps over poles, step on and off a 30 cm table | Feasible; access by form |
| Han 2024 Labrador ([Code Ocean](https://doi.org/10.24433/CO.8441152.v3)) | [U] | 30 min at 120 fps + 9 min stairs; walk, run, jump, sit | Feasible; licence first |
| google-research/motion_imitation clips | Code Apache-2.0; clips derived from MANN, so likely NC [U] | Laikago-retargeted | No (robot skeleton) |
| DogMo ([arXiv 2510.24117](https://arxiv.org/abs/2510.24117)) [S] | Not found | 10 dogs, ~1.2 k sequences, 220 min, 5 RGB-D views at **15 fps** | 15 fps is too slow for gait timing. Not useful |
| PFERD horse | [U] | Walk to gallop | Body too different |

A dog prior teaches a dog. The dossier's mistakes list starts with "strides too short and cadence too high (reads
as a small dog)". Cats walk lateral-sequence at high duty with crouched limbs, trot over a narrow speed band, and
gallop with far more spine. For gallop *structure* the order of fallbacks is AcinoSet (a felid), then the MANN dog
(§3.6).

### 2.4 Coverage of the M6 obstacle-course moves

| move | cat data we can get | status |
|---|---|---|
| walk, trot, gallop, half-bound, transitions | own footage; public video (2D); AcinoSet for fast gallop | **data by capture** |
| quick stop, pivot turn, sidestep, backing up | own footage (turns, stops); backing up and sidestep rare in cats | partial; backing and sidestep **none** |
| slopes, stairs | own footage on household stairs | by capture |
| crouch-walk, stalk | own footage (stalking a toy); Trank 1996 numbers for the exam | by capture |
| narrow beam, rail | own footage on a plank or a sofa back; GalvezLopez numbers for the exam | by capture |
| standing jump onto a ledge, jump down and land | own footage (furniture) | by capture, but see the plant ceiling (§4) |
| running long jump, precision jump onto posts | own footage (between furniture, cat-tree posts) | by capture, hard to film |
| jump-grab-scramble | public video only | **none we may use** (an RLWAV-style classifier could still reward "jump" coarsely) |
| wall kick | public video only | **none we may use** |
| climbing posts and trees | cat tree / scratching post footage; no claw model in the plant | by capture; plant gap (§4) |
| stumble recovery, get-up, mid-air righting | – | **none** |
| sit, lie, stand, stretch | own footage, plentiful | by capture |

## 3. Proposal for our stack

### 3.1 The data: a small capture of real cats, retargeted onto the plant

The data routes stay **open for the owner** (§6). In order of preference:

- **Route A, recommended: our own multi-camera footage of one to three real cats**, tracked with a DeepLabCut
  model trained on our own labels and triangulated with Anipose. The whole chain is open code with a clean
  licence, and the footage covers most of the move list (§2.4). It needs a cat, a room, and 3–4 phones at
  120–240 fps (slow motion is common on phones) filmed in sync, plus about 200 labelled frames per camera view to
  train the tracker. Before filming, check Kirin/AiM3D for reconstructed cat motion (§2.2).
- **Route B, research proof only: third-party research data** under non-commercial terms (SuperAnimal weights on
  public side-view clips; the MANN dog or AcinoSet, the latter only with the authors' permission), if the owner
  allows it for the proof, with every shipped policy retrained on own footage. **Caveat:** SuperAnimal cannot
  label the hock or the scapula top, so a route-B walk proof uses only the points both sets share (nose, ears, the
  back points, tail base, and per leg its thigh, knee and paw points) and a 2D side-view discriminator. Its result **does not carry over** to the route-A discriminator: a route-B pass says
  "a video prior can help", not "this prior works"; a route-B fail can kill only the 2D variant.
- **Route C, no keypoints: an RLWAV-style video-classifier reward** (§1.1). No capture, no labels, no retargeting.
  It is coarse (it pays "walking", which the task reward and the walk criterion already demand) and not a pose
  prior, so it is a route if the owner rules out both A and B, not a fourth arm of the first proof (§8).

For routes A and B:

- **Session plan (one afternoon per cat, [E]):** a 3–4 m runway on the floor (walk at a spread of speeds, **turns
  on purpose** — a toy pulled round a corner, turns in place — trot, a toy for dashes and stalking), a plank at
  sofa height (beam), household stairs, a cat tree and two pieces of furniture 0.4–1.0 m apart (jumps up, down
  and across), a rope toy for pounces, idle time for sit, lie and stretch.
- **Label set: 24 points**: nose, skull centre, **left and right ear base** (head roll is unobservable from nose
  and skull alone, and the audit measured head roll at a 456 °/s median), withers (neck base), mid-back, last rib,
  rump (tail base), tail mid, tail tip; per fore leg the scapula top, elbow and paw; per hind leg the hip, knee,
  hock and paw. No digits or carpus, because the plant has none. These are *labels*, used to fit the plant; the
  discriminator never sees them directly (§3.2).
- **Retargeting onto the 31-body tree (new, required).** Each clip is fitted by IK onto `anatomy31` (or the tissue
  tree): per frame, joint angles that put the plant's matching points on the labelled ones, with the plant's joint
  limits, a temporal smoothness term and the root pose free. Segment lengths are the plant's, so the fitted
  motion has the plant's geometry by construction. The **knee is not fitted to its label**: in cats it sits under
  a skin fold, and skin-marker knee angles reach 39° error against X-ray in rats ([PMC2814909](https://pmc.ncbi.nlm.nih.gov/articles/PMC2814909/)) [S].
  It is derived from hip, hock and the plant's segment lengths; the scapula-top label gets a low IK weight for the
  same reason. The output per clip: full plant states (root pose, 58 hinge angles, their velocities), the **IK
  residual per point** (where the plant cannot follow the cat, measured before any GPU time), and a mirrored copy.
- **Inclusion rule, written before capture and never taken from the exam bands:** a clip enters the walk set if
  the cat walks (no trot or gallop by eye), trunk speed stays within 0.2–1.0 m/s, no pause is longer than 0.3 s
  (pauses and sniffing are trimmed by trunk speed before labelling), the mean IK residual is under a threshold set
  on the first clip (e.g. 15 mm) and no label set is missing for more than 3 frames in a row. That is the whole
  rule.
- **Per clip, reported, never acted on:** contacts from paw speed and height; stride frequency, duty and footfall
  phases; head bob; paw slip; printed against the reference's bands as a **data-sanity table**, plus a **speed
  and turn-rate histogram** next to the command range. The bands are not used to drop or down-weight a clip: that
  would choose the data by the exam (§3.4).
- **Size needed** [E, from §1.1]: 60–120 s of walking from at least two cats at 0.3–0.8 m/s for the first proof
  (AMP's humanoid walk used 230 s; Escontrela's dog 4.5 s, retargeted, with RSI). Then about 30–60 s per further
  skill. **Hold out a whole cat** if two or more are filmed (a whole session if only one).
- **Ask the labs** (Frigon, Prilutsky, Beloozerova; Wu and Wang for landings) for raw kinematics: cheap, and
  treadmill and beam data from them would be gold for the exam. Emailing them is outward-facing, so it is the
  owner's call (§6).

### 3.2 The AMP reward on the GPU env

- **Discriminator input: plant features, computed the same way on both sides.** On the real side from the
  retargeted states by forward kinematics; on the sim side from the policy's own state. Per frame: trunk height
  and attitude in the trunk's heading frame (yaw removed), the joint angles of the limbs, neck and head and the
  spine's pitch and yaw hinges, and FK positions of the four paws, the head and the two ear points in the
  heading frame; plus their finite-difference velocities (Escontrela's joint-space state). A window of 2 frames at
  30 Hz (AMP's s, s′), widened to 4 if the walk proof shows rhythm is not captured. Because both sides come from
  the same skeleton, the discriminator cannot win on geometry, only on motion.
  - **The feature map is task content**: which hinges and which body points. Rust owns it in the spec (skills plan
    §1, one writer), so the game, the judge, the IK fitter and the torch mirror agree.
  - **Tail out at walk.** The tail's 6 links (~80 g) are the noisiest labels and would give the discriminator a
    jitter shortcut. At walk the tail is held by the tissue tree's passive axial springs (#150; on the GPU once row
    T lands); tail points join the gallop and jump discriminators, where the tail does work.
  - **Spine roll is not in the features** (four dorsal labels cannot fix per-segment roll). It stays bounded by the
    trunk-roll CaT limit, plus a new soft per-segment axial-roll limit (the cat's spine barely rolls at walk).
  - **Matched filtering:** the low-pass used on the clips is run on the sim features too, so label jitter is not
    a "real" tell. Before training, check the discriminator's accuracy on filtered real against filtered sim from
    the frozen stand policy (it should only separate standing from walking).
  - **2D variant** (route B only): project both sides onto the sagittal plane (forward, up), on the shared points
    of §3.1. Lateral traits (track width, lean) are left to the exam and the constraints. This variant is this
    design's own idea, not a published method.
- **Loss and stabilisers (AMP's, unchanged):** LSGAN, gradient penalty 10, replay buffer of past policy windows,
  style reward max(0, 1 − ¼(D − 1)²) in [0, 1]. Discriminator MLP 1024-512, updated with each PPO epoch. Cost
  [E]: under 10 % of a training iteration next to the 31-body physics.
- **Reward:** r = w_task · r_task + w_style · r_style + alive, all ≥ 0 (CaT needs non-negative rewards), with
  Escontrela's 0.35/0.65 as the start. **r_task** for the walk: speed and yaw-rate tracking (two terms).
  **alive = 1.5 per step**, the audit's merge of alive, upright and height: a constant that does not trade
  against style or speed, and the floor that makes a CaT cut or a fall cost something while r_style sits near 0
  (the audit's §1; without it, early training and every shortcut of §3.2 leave falls almost free).
- **Reference-state init (restored).** Retargeted clips are full plant states, so episodes start from a random
  frame of a random (mirrored) clip, as in DeepMimic, AMP and Escontrela. **Half the episodes still start from the
  settled stand**, because the ABA judge starts there and a policy that only knows mid-stride starts must not fail
  the judge's first second. RSI sets the start state only; physics runs from there.
- **Mode collapse and memorisation guards:** per-skill discriminators (Multi-AMP) rather than one over
  everything, and the data labelled by skill. Monitors with thresholds set now: (1) the discriminator's score on
  the held-out cat; if it drops more than 0.2 below the training clips' score, raise the gradient penalty or stop
  and report; (2) the spread of stride frequency and duty across commanded speeds (one gait at every speed is
  collapse); (3) **mean style reward**: under 0.1 after the stand stage means a shortcut, and the run stops there.
- **Speed and turn coverage.** The commands follow the data's histogram (§3.1): if the clips cover 0.4–0.7 m/s
  and few turns, the proof's commands are narrowed to that range rather than letting an unconditional
  discriminator fight the task reward. A speed-band conditional discriminator (CALM/CAMP style) is the fix if
  narrowing is not enough.

### 3.3 What stays as CaT constraints, what the prior replaces

| today (facts §5) | with the prior |
|---|---|
| speed tracking, yaw/heading, goal reach | **kept** as the task reward |
| alive bonus, height target, upright | **merged into a constant alive 1.5** (the audit's change), kept in every arm; falls end the episode as today; height and posture become style |
| gait clock in the obs; `contact_ok`, `stance_speed`, `swing_load` (periodic), `air`, mirror loss, the gait table in `gait(v)` | **replaced** by the prior. Mirror loss: kept only if the data is mirrored and the policy still veers |
| head, neck and posture patches (counterweight, belly) | **replaced** by the prior for style; the belly stays a hard constraint (below) |
| power, action rate | kept, as soft CaT constraints (safety, not style) |
| over-cap torque | needs nothing: the physics boxes torque at the Hill caps on both engines |
| non-paw body on the floor (belly, head, elbows, hocks; tail allowed) | **hard CaT constraint**, as CaT's knee and base contacts |
| paw slip while loaded, paw force above a limit, joint-limit margin, joint speed | soft CaT constraints (CaT's own safety list) |
| trunk roll limit | **kept**, plus a soft per-segment axial-roll limit (§3.2) |
| CaT style constraints (base orientation, air time, contact count) | **dropped**: these were the flat-ground style terms |

About 4 reward terms and 8 constraints, against 18 terms + clock + mirror today.

### 3.4 The exam stays independent of the prior

The prior's data and the exam must never share a source, or the exam measures how well the cat copies its own
training set.

1. **The verdict is the ABA judge's, as today** (`eval.py`, skills plan §1). Nothing from the discriminator (its
   score, its accuracy, the style return) appears in `pass.json` or any gate.
2. **The style gates come from the measured literature**: the walk, trot, gallop, crouch, jump and landing bands
   in `cat-reference.json` → `checks`, scored by the existing metrics scorer (`analysis::metrics::score`) on ABA
   telemetry of the policy. Those numbers come from papers (Halbertsma, Galvez-López, Zubair, Trank, Wu, Wang,
   Harris & Steudel), not from our clips. The prior sees the same *kinds* of motion (duty, bob, head motion are
   in any trajectory); the independence is in where the bands' numbers come from.
3. **The clips are never authored from those numbers, and never selected by them.** No keyframed, synthesised or
   literature-shaped clip enters the prior. That rules out building a "reference walk" from the dossier's [E]
   joint-curve template. Clip inclusion follows the pre-written rule of §3.1 only; the data-sanity table is
   reported, not used to drop clips.
4. **Treadmill bias is named.** Several walk bands come wholly or partly from treadmill cats (Halbertsma 1983;
   the 2025 pressure-treadmill study), and our footage is overground. A cat-like overground prior can miss them,
   which pushes towards false negatives. Treadmill-sourced checks are marked in the proof's table (§3.5).
5. **Footfall order and duty are now outcomes**, not commands. The skills plan's circularity (the clock dictates
   what the criterion checks) goes away for the walk and the free gaits.
6. **The owner's eye, blind.** For each passed skill, 10 pairs of off-screen clips (prior policy against the
   retrained hand-reward policy, same commands, random order, no labels) go to the owner. The owner's choice is
   reported next to the gates. It is not a gate; the literature bands are.

### 3.5 The smallest first proof: the walk

**Step 0, no GPU: the plant ceiling.** Replay the retargeted walk clips kinematically on the plant (a measurement
in the analysis code, not a controller) and score the walk checks on them with the same scorer. A check the cat's
own motion, fitted to the plant, cannot reach is **removed from the count before any training**, and the table is
published with the proof's plan. Kinematic replay ignores torque caps and has no self-contact (the GPU env has none
either, facts §2), so the ceiling is optimistic: it removes checks that are geometrically out of reach, not ones
that are dynamically out of reach. The relative bar against the hand arm (below) covers the rest. The likeliest
removal is step width (2–5 cm against a plant that stands at 80/151 mm and walked at 95/104 mm, audit gaps table).
If fewer than 8 checks survive, the proof is not informative enough to run as planned; report to the owner first.

The twelve candidate checks at the asked speed (T = treadmill-sourced, wholly or in part):

| check | band | source | T |
|---|---|---|---|
| hind duty | 0.55–0.70 | Halbertsma, Verdugo, Maas | part |
| fore − hind duty | 0 to +0.08 | Halbertsma, pressure treadmill 2025 | yes |
| LF phase | 0.15–0.27 | Galvez-López | – |
| RH phase | 0.45–0.55 | Galvez-López | – |
| stride frequency | 1.2–1.6 Hz | Halbertsma, Galvez-López | part |
| step width | 2–5 cm | pressure treadmill 2025 | yes |
| register | −0.05 to +0.15 stride | Galvez-López | – |
| paw slip | ≤ 3 mm | reference | – |
| pelvis bob | 8–25 mm | Halbertsma | yes |
| head vertical | 5–20 mm | Zubair | [U] |
| head pitch | 1–5° | Zubair | [U] |
| spine pitch | 0–5° | English | [U] |

The bands are written for 0.6 m/s; at 0.4 m/s only the speed-free checks (duty difference, phases, width,
register, slip, head and spine) are scored, and the speed-dependent ones (hind duty, stride frequency, bob) are
reported without counting.

- **Setup.** The 31-body cat on the GPU env (tissue tree once row T lands, else `anatomy31` as w31a), from scratch
  (stand stage as w31a, then the walk), commands: speed and yaw rate within the data's coverage (at most 0.3–0.8
  m/s and ±0.5 rad/s), held 2–6 s. Reward and constraints as §3.3, RSI as §3.2. One discriminator, walk data only.
- **Arms**, all on the same plant, start, stand stage, constraints, alive term and step budget:
  - **prior**: task + alive + style; **2 seeds**;
  - **hand**: today's hand reward (the audit's c6 set) retrained on this plant; **2 seeds**. This is the real
    comparison. w31b (different plant, budget and start) is reported for context only;
  - **floor**: w_style = 0 (task + alive + CaT only); **1 seed**. A sanity floor: Escontrela report that no style
    at all is "too violent to deploy", so beating it proves little.
- **Pass (31-body ABA, 20 cats × 30 s, deterministic, starts ±0.1 rad, at 0.4 and 0.6 m/s asked), on the prior
  arm's *worse* seed:**
  - the walk criterion of the skills plan (§2e) at both speeds: 0 falls, speed ≥ 0.75 × asked, heading within
    20°, every leg stepping, no body but paws and tail on the floor, torque ≤ 1.02 × cap, same verdict at 120
    sweeps;
  - of the N checks that survive the ceiling and are counted at that speed, at least ⌈0.75 N⌉ in band, **and** at
    least 3 more in band than the hand arm's *better* seed, at each speed.
- **Kill rule.** Stop, and stay on hand rewards (§5), if: the prior arm has not stood and walked by 1 G; or mean
  style reward is under 0.1 after the stand stage and the tuning runs did not fix it; or at the end the prior's
  better seed is not ahead of the hand arm's worse seed on the counted checks. One seed alone can kill, never
  confirm.
- **Early stops and smoke test.** The first 0.1 G of the first prior run is a smoke test of AMP under CaT (no paper
  combines them): log each constraint's δ next to the mean style reward and the discriminator's accuracy. The
  ceiling (step 0) and the style-reward check cost little or no GPU and catch the bad cases before 1 G.
- **Budget [E].** At the planned 60 k steps/s (skills plan §4), 1 G is about 4.6 h before the discriminator's
  overhead (≤ 10 %). That rate is the 31-body **without tissue**; the tissue tree's GPU throughput is unmeasured,
  so the hours below scale with it.

  | item | steps | GPU-h |
  |---|---|---|
  | 2–3 tuning runs (style weight, D size and GP, filter or window), 0.2 G each | 0.4–0.6 G | 2–3 |
  | prior, 2 seeds × 1–2 G | 2–4 G | 9–19 |
  | hand, 2 seeds × 1–2 G (same budget as prior) | 2–4 G | 9–19 |
  | floor, 1 seed × 1 G | 1 G | 4.6 |
  | **total** | 5.4–9.6 G | **about 25–45**, plus ~2 h of ABA judging through `heavy` |

  For scale: Escontrela trained 4 G with RSI on a 12-DoF robot; the cat has 58 hinges. w31a walked at 0.4 m/s
  after about 0.02 G, but with a clock and style terms that pay from the first step, so it is not comparable. A
  prior arm still improving at 2 G is reported, not killed. This fits inside the skills plan's ~160 h
  contingency.
- **Code (owners per the skills plan, raised, not edited by this worker):** the feature map and its spec entry
  (task-core, Rust); the discriminator, replay buffer, RSI start pool and reward mix in the trainer (task-core,
  `tools/gpu-learn`); a walk-prior stage file (walk31); the capture-to-keypoints pipeline, the IK retargeter and
  the kinematic ceiling report in a new `tools/motion-data` (a new worker). No ABA change.

### 3.6 The path to trot, gallop, jumps and the course

Each step adds a skill's data and discriminator to the locomotion family (Multi-AMP), keeps every earlier gate
(the skills plan's family regression rule), runs its own plant-ceiling step, and is judged against the literature
bands.

| step | data | discriminator | extra task terms | exam (from `checks` and the skills plan) |
|---|---|---|---|---|
| trot | runway footage at 1–2 m/s (cats trot briefly; may be scarce) | locomotion, or one shared with walk if transitions are wanted | – | trot duty 0.38–0.55, diagonal sync ≤ 0.06, 2.2–2.9 Hz; transitions 0.9–1.2 m/s |
| half-bound, gallop | dashes after a toy at 240 fps; then AcinoSet (felid, if the authors allow), then MANN dog canter, only if cat dashes are too few, and the gate says so | locomotion (gallop), tail points included | – | 2.5–4 Hz, duty 0.29–0.44, pelvis bob 40–80 mm, spine excursion 20–45° [E]; top speed is a plant question first (skills plan §2a) |
| crouch-walk, beam | stalking a toy; the plank | one each, selected by command (§3.7) | beam: lateral position on the beam | crouch hip-height ratio 0.5–0.75, stride scale 0.85–1.05; beam speed ~0.42 m/s and constant swing (GalvezLopez) |
| jumps up, down, across | furniture jumps **no higher than the plant can reach** (skills plan §0.7: about 0.2 m COM rise; ledges up to about 0.25–0.5 m); filmed at 120–240 fps, since landings last 1–5 frames at 60 | jump, tail points included | target point, landing on target (skills plan §2c) | take-off launch 0.10–0.20 s; landing fore-first 15–80 ms, fore cushioning 35–60 ms; the skills plan's absolute bars |
| precision jump onto posts | cat-tree posts | jump (shared) | landing within the post's top | as jumps |
| jump-grab-scramble, wall kick, climbing | **none usable** | style weight 0 (Multi-AMP's data-free skills), the jump discriminator for the flight part only, or an RLWAV-style "jump" classifier | the skills plan's hand terms (§2c, §2d) | the skills plan's absolute bars; climbing needs a claw-grip model first |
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
| **No cat data unless we capture it** | The proof and every later skill wait on footage | Owner decision 1 (§6); route B for the proof only, with its carry-over caveat; route C if neither |
| **Skeleton mismatch lets the discriminator win on geometry** | Plant and cat differ in limb ratios, stance width and paw height; an MLP separates fixed geometries from one frame, the style reward pins near 0, and the prior arm becomes the floor arm under another name | IK retargeting; features from plant FK on both sides (§3.1, §3.2); the style-reward < 0.1 stop |
| **The plant cannot do what the cat in the clip does** | Jump take-off is about 2.0 m/s against a real cat's 3.43 (skills plan §0.7); paws are spheres with no carpus; no claws; the walk stance is about 3× the cat's width | IK residuals show it per point before training; the kinematic ceiling removes unreachable checks from the bar; jump clips limited to the plant's reach; data-free style for moves past it |
| **Mode collapse / overfitting** | With minutes of data, the policy may use one gait at every speed, or the discriminator may memorise clips (≈3 600 frames against a 1024-512 MLP) | Per-skill discriminators, gradient penalty, replay buffer (AMP); held-out-cat threshold; the speed-spread monitor |
| **Noisy keypoints teach noise** | Triangulated 3D still jitters on tail, knee and scapula; real jitter vs clean sim is a free tell | Multi-view capture; knee derived in IK; tail out at walk; the same low-pass on both sides; a 4-frame window if needed |
| **AMP under CaT is untested** | CaT scales by termination probability with an EMA'd c_max (the audit found it dilutes constraints); the style reward is non-stationary | The 0.1 G smoke test logging δ next to style reward (§3.5); alive floor in every arm |
| **One seed's luck decides** | RL outcomes vary across seeds as much as the effect measured | 2 seeds per main arm; pass on the worse seed; one seed can only kill |
| **The head counterweight may be the plant's, not the reward's** | If the neck's strength or the missing tissue make a counterweight the only way to balance, the prior can only fight it | The hand and floor arms separate reward from plant; run on the tissue tree once row T lands |
| **GPU–ABA transfer** | A style found on MuJoCo may not survive on the ABA | Unchanged from the skills plan: the transfer check every 30 min and the ABA verdict |
| **Licences** | MANN, SuperAnimal, CoP3D and BANMo are non-commercial; Cat Royale is No Derivatives; AcinoSet has no licence; public video is the uploaders'. A shipped policy trained on them may inherit a restriction | Own capture for anything shipped; owner decision 2 (§6) |
| **The style weight** | Too high and the cat ignores commands; too low and the style fades | Escontrela's 0.65/0.35 as start; tuning runs; speed and heading tracking are gated |
| **Data-free moves stay hand-written** | Wall kick, scramble, climbing, get-up look like today's patches | Accepted; they are rare, short and fast, and the skills plan already budgets them |

## 5. Recommendation: hybrid, gated on the walk proof

- **Do not switch wholesale.** There is no public cat data, half the move list has no cat data at all, and the
  plant cannot reach what a real cat does in jumps.
- **Do not stay.** Each un-catlike trait costs a term, the terms fight (the trot-like duty came back on the
  31-body cat), the 31-body neck, head and tail open new faults no term names, and the gait exam is circular.
- **Hybrid.** Physics limits and safety stay CaT constraints (they are what CaT is good at), with a constant alive
  floor. Task rewards stay. Style comes from per-skill AMP discriminators on real cat footage retargeted onto the
  plant where it exists, and from the skills plan's hand terms only where no data can exist. The exam stays the
  ABA judge plus the literature bands, whose numbers the prior never sees.
- **Order.** (1) Owner decisions (§6). (2) Capture, labels, IK retargeting and the kinematic plant ceiling (no GPU).
  (3) The walk proof, three arms, about 25–45 GPU-h with early stops, judged on the ABA. (4) If it passes: the trot
  and gallop rows of the skills plan train with the prior in place of the commanded-gait clock; the jump rows add
  the jump discriminator. If it fails by the kill rule: stay on the skills plan as written, and report why.
- **The skills plan changes only in §2a (gaits) and §3 (commands)** if the proof passes; its task interface, judge,
  schedule, transfer check and ownership stand.

## 6. Owner decisions this needs

1. **Data route (open).** (A) Film own cats: one to three cats, an afternoon each, 3–4 phones in slow motion, in a
   home with stairs, a plank and a cat tree, tracked with DeepLabCut and Anipose. (B) Research-only third-party
   data for the walk proof only (below). (C) Neither: an RLWAV-style video classifier, coarse. This design
   recommends A, with Kirin/AiM3D checked first.
2. **Licences (open).** May research-only data (SuperAnimal weights, the MANN dog; AcinoSet if its authors agree)
   be used for the walk proof only, with every shipped policy retrained on own footage? Cat Royale is left out
   because it is No Derivatives; using it would need its authors' permission.
3. **Email the labs** (Frigon, Prilutsky, Beloozerova; the landing authors; the AcinoSet authors) asking for raw
   kinematics or permission?
4. **GPU time:** about **25–45 GPU-h** for the walk proof (tuning runs, prior and hand arms at 2 seeds each, a
   1-seed floor), inside the skills plan's ~160 h contingency; the early stops end failing runs well before that.
5. **Tracking rewards:** this design reads "tracked walks are dead" as excluding DeepMimic-style tracking rewards
   too. Confirm. It also uses retargeted clips for training start states (RSI) and an offline plant-ceiling
   measurement, neither of which plays motion back; confirm that reading too.

## 7. Sources

Methods: Peng et al. 2018 (DeepMimic) arXiv 1804.02717; Peng et al. 2020 arXiv 2004.00784,
github.com/google-research/motion_imitation; Peng et al. 2021 (AMP) arXiv 2104.02180; Peng et al. 2022 (ASE)
arXiv 2205.01906; Tessler et al. 2023 (CALM) arXiv 2305.02195; Luo et al. 2024 (PULSE) arXiv 2310.04582; Tessler et
al. 2024 (MaskedMimic) arXiv 2409.14393; Zhang, Starke, Komura, Saito 2018 (MANN) doi 10.1145/3197517.3201366;
Luo et al. 2020 (CARL) arXiv 2005.03288; Escontrela et al. 2022 arXiv 2203.15103 (§III-B to III-F, §IV);
Vollenweider et al. 2023 (Multi-AMP) arXiv 2203.14912; Han et al. 2024 arXiv 2308.15143; Caluwaerts et al. 2023
(Barkour) arXiv 2305.14654; Chane-Sane et al. 2024 (RLWAV) arXiv 2412.04273; Luo et al. 2025 doi
10.1002/adrr.202500032 (news report only); Huang, Xie, Li 2025 (CAMP) arXiv 2509.21810; Zhang, Peng et al. 2025
(ADD) arXiv 2505.04961; Zhang et al. 2023 (SLoMo) arXiv 2304.14389; Zhao et al. 2026 (Kirin/AiM3D) arXiv
2609.01823; Chane-Sane et al. 2024 (CaT) arXiv 2403.18765.

Data: AI4Animation (MANN dog, CC BY-NC 4.0, research or education only); AcinoSet arXiv 2103.13282,
github.com/African-Robotics-Unit/AcinoSet (no licence file); CoP3D arXiv 2211.03889, github.com/facebookresearch/cop3d
(CC BY-NC 4.0); RGBD-Dog (github.com/CAMERA-Bath/RGBD-Dog); Han 2024 Code Ocean doi 10.24433/CO.8441152.v3; DogMo
arXiv 2510.24117; DeepLabCut and SuperAnimal-Quadruped (huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped;
keypoints from DeepLabCut's `superanimal_quadruped.yaml`); Anipose (Karashchuk et al. 2021); AP-10K; APT-36K;
Animal3D arXiv 2308.11737; BANMo/RAC/PPR (Gengshan Yang); Cat Royale arXiv 2611.15601 (CC BY-NC-ND 4.0); Frigon lab
Dryad doi 10.5061/dryad.bk3j9kdp4; Wu 2019 PMC6721424; Wang 2019 PeerJ 8007; skin-marker knee error PMC2814909.
Cat numbers: `assets/reference/cat-reference.json` and `docs/reference/cat-anatomy-dossier.md`, with their sources.
Hub: `reports/reward-audit/reward-audit.md` (reward floor, gaps table, CaT c_max); `reports/training-explainer/facts.md`
(no self-contact on the GPU, throughput, tissue judge); `shots/sources/critic-motion-prior.md`.

Not verified: Wu et al. 2023 RA-L (AMP legged locomotion; no paper found); the Luo 2025 jump paper beyond a news
report; CAMP, RLWAV, CoP3D, Kirin and DogMo beyond their abstracts or repos; whether Truebones' cat is mocap; the
licences marked [U]; the tissue tree's GPU throughput.

## 8. Where this revision departs from the critic

Every required change is in. These points differ in degree, with reasons:

- **RLWAV is a route, not a fourth proof arm.** The critic suggests it as "a cheaper alternative arm". Its reward
  is an action classifier ("is this walking"), and the walk criterion plus the task reward already demand walking;
  the question the proof asks is whether the walk looks like a *cat's*, and whether a coarse classifier can tell
  a cat's walk from a dog's or a robot's is not shown [I]. Adding it to the first proof would cost another 2 seeds'
  GPU for an arm that answers a different question. It stays as route C (§3.1) and as a coarse style source for
  data-free jumps (§3.6).
- **The plant ceiling is optimistic, so it is not the only guard.** The critic's kinematic replay ignores torque
  caps and contact. A check that passes the ceiling can still be dynamically out of reach for both learned arms.
  That is why the pass bar keeps a *relative* condition (≥ 3 more than the hand arm's better seed), not only the
  absolute ⌈0.75 N⌉.
- **The tail is held by passive tissue, not by a new posture constraint.** The critic offers either. The tissue
  tree's axial springs (#150) already exist; a posture constraint would be another style patch of the kind this
  design removes. One is added only if the judge shows a whipping tail.
- **RSI is mixed with stand starts (50/50).** The critic restores RSI as in the precedents; the precedents are not
  judged from a stand, and the ABA judge is.
- **The relative bar is 3, not 4.** The original "w31b + 4" was against a weaker, different-plant reference. Against
  a retrained hand arm on the same plant, and with the check count possibly cut by the ceiling, 3 of N is the
  stricter-in-practice bar. The owner can raise it before the run; it must not move after.
