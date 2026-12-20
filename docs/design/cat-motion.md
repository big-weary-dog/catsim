# Cat motion study

How real domestic cats move, written down so that the gait, jump, in-air, landing and tail tasks in this
milestone share one set of numbers. Every number is scaled to catsim's cat: **body length ≈ 0.45 m**
(nose to rump, without tail) and **height ≈ 0.25 m** (ground to shoulder/hip, which we treat as the leg
length `h` in the scaling formulas below).

## How to read the numbers

Each number carries a tag in square brackets that points to the reference list at the end.

- **[S#]**: the number is taken from, or directly stated by, that source.
- **[S# → scaled]**: the source gives a rule or a number for another size or setup, and we applied it to
  our 0.25 m tall cat. The arithmetic is shown or obvious.
- **[est. from S#]**: an estimate. Usually physics (projectile motion, `v = √(2gh)`) applied to a source's
  number, or a reading of slow-motion footage. Treat these as starting points to tune, not facts.

`g = 9.81 m/s²` throughout.

Two scaling tools do most of the work:

- **Froude number** `Fr = v² / (g·h)`. Animals of different size switch gait at about the same `Fr`
  [S1]. With `h = 0.25 m`, `g·h = 2.45 m²/s²`.
- **Stride length** `λ ≈ 2.3 · h · Fr^0.3` (Alexander's empirical fit across mammals) [S2].

## 1. Gaits

A *stride* is one full cycle of all four legs. *Duty factor* is the fraction of a stride each foot is on
the ground: above 0.5 means walking (some foot is always down), below 0.5 means there are airborne
phases [S3].

| Gait | Speed range | Typical speed | Stride length at typical speed | Stride frequency | Duty factor |
|---|---|---|---|---|---|
| Walk | 0.2 – 1.0 m/s | 0.6 m/s | 0.32 m [S2 → scaled] | 1.9 Hz [S2 → scaled] | ≈ 0.6–0.7 [S3] |
| Trot | 1.0 – 2.5 m/s | 1.5 m/s | 0.56 m [S2 → scaled] | 2.7 Hz [S2 → scaled] | ≈ 0.5 [S3] |
| Half-bound | 2.0 – 3.5 m/s | 2.5 m/s | 0.76 m [S2 → scaled] | 3.3 Hz [S2 → scaled] | < 0.5 [S3] |
| Gallop (rotary) | 2.5 m/s and up | 3.5 m/s | 0.93 m [S2 → scaled] | 3.8 Hz [S2 → scaled] | ≈ 0.3–0.4 [S3] |

Where the speed bands come from:

- **Walk → trot at ≈ 1.0–1.1 m/s.** Quadrupeds leave the walk at `Fr ≈ 0.5` [S1], which for our cat is
  `√(0.5 · 2.45) = 1.1 m/s` [S1 → scaled]. Treadmill studies of real cats put the walk/trot transition
  at about 1 m/s [S5], so the scaled value and the measured one agree.
- **Trot → gallop at ≈ 2.5 m/s.** Quadrupeds switch from trot to gallop at `Fr ≈ 2–3` [S1];
  `Fr = 2.5` gives `√(2.5 · 2.45) = 2.5 m/s` [S1 → scaled]. Cat treadmill work also reports the
  trot/gallop transition near 2.5 m/s [S5].
- **Slowest walk ≈ 0.2 m/s** is the speed where a stroll becomes a stalk (section 3) [est. from S6].
- **Top speed.** Domestic cats are often quoted at about 13 m/s (30 mph) in short sprints. We found no
  primary measurement behind that figure, so it is **unsourced** and should be treated as an upper
  bound only. A gallop at `Fr ≈ 10` gives **5 m/s** with a 1.15 m stride at 4.3 Hz [S2 → scaled], which
  is a fast but readable sprint for a game camera.

Footfall order (LH = left hind, LF = left fore, RH, RF):

- **Walk: lateral sequence**, LH → LF → RH → RF. After a hind foot lands, the fore foot on the same side
  follows [S3]. At the slowest speeds cats often walk with same-side legs nearly in phase (a "pace-like"
  walk) [S5].
- **Trot:** diagonal pairs move together, (LH + RF) then (RH + LF), with a short float at fast trots
  [S3].
- **Half-bound:** both hind feet land almost together, then the two fore feet one after the other, then a
  float with the spine flexed [S3, S7]. Cats use it to accelerate and over short dashes.
- **Gallop: rotary**, e.g. LH → RH → RF → LF, so the footfalls go round the body in a circle. It has two
  floats per stride in fast cats: one with legs extended and one with legs gathered under the body [S3,
  S7]. The cheetah's gallop is the classic description; the domestic cat uses the same pattern [S7].

Swing time stays nearly constant across speed, and the cat goes faster mainly by shortening the stance
(foot on ground) time [S5, S4]. For animation: keep the swing duration roughly fixed and let the stance
duration shrink as speed rises.

## 2. Acceleration and turning

No source we trust gives domestic-cat acceleration or turn numbers directly, so this section is mostly
physics plus footage.

- **Acceleration.** Traction caps horizontal acceleration at about `μ·g`. With a paw-on-floor friction
  coefficient near 1 that is **≈ 10 m/s²**, so 0 → 3.5 m/s takes ≈ 0.35 s at best [est. from physics].
  Cats start a sprint from a crouch with a half-bound: both hind legs push together [S7, S8].
- **Lean.** To turn at speed `v` on radius `r` the body leans in by `atan(v² / (r·g))` [physics]:
  - trot 1.5 m/s on a 0.5 m radius: **25°**
  - half-bound 2.5 m/s on a 1.0 m radius: **33°**
  - gallop 3.5 m/s on a 1.5 m radius: **40°**

  With `μ ≈ 1` the limit is about 45°, past which the paws slip [est. from physics].
- **Plant and pivot.** For sharp turns from a run, cats plant the fore feet, swing the hindquarters
  round them, and push off in the new direction with the hind legs. The head and eyes turn first, then
  the shoulders, then the hips, and the spine bends sideways into a C [est. from S8 footage]. A tight
  pivot from a standstill turns about 90° in roughly 0.2–0.3 s (one or two quick steps of the
  fore feet) [est. from S8 footage].
- **Head leads.** In every turn and jump the head points at the new goal before the body follows [est.
  from S8 footage].

## 3. Prowl / stalk

The stalking cat walks in a **crouched gait**: belly low, shoulder blades standing up above the line of
the back, the head level and low and pointing forward, and the eyes fixed on the target. The hind legs
move through much more flexed joint angles than in a normal walk [S6].

- **Body height drops** from 0.25 m to about **0.12–0.15 m** (50–60 % of normal) [est. from S6].
- **Speed ≈ 0.1–0.4 m/s**, with long pauses where the cat freezes mid-step [est. from S6, S8].
- The gait is still a lateral-sequence walk, but with a longer duty factor, so three feet are down most
  of the time [est. from S6, S3].
- Each fore paw is placed close to, or in, the print the hind paw on the same side will use
  ("direct registering") [est. from S8 footage].
- **Pounce wind-up:** the hind feet tread up and down and the rump wiggles side to side for about
  0.5–1.5 s before the leap [est. from S8 footage].
- The tail is held low and still, often with only the tip twitching [est. from S8 footage].

## 4. The jump

### Phases

1. **Target with the eyes.** The cat looks at the landing spot first, often with small head bobs that
   help it judge depth by parallax, and holds the gaze through the crouch [est. from S8 footage].
2. **Crouch.** The hind legs fold deeply, the body sinks toward the floor, and the fore legs stay more
   upright, so the spine tilts nose-up toward the target [S9, S10].
3. **Rear-leg drive.** The hip, knee and ankle extend almost together, and the ankle (with its long
   foot) finishes last [S9]. For a vertical jump the fore paws leave the ground before the hind paws,
   with the body already rotating nose-up [S9].
4. **Reach.** As it clears the ledge the cat stretches the fore legs over the edge and hooks on with the
   fore paws. The hind legs then tuck and scramble up [est. from S8 footage].

### Numbers

- **Takeoff velocity:** the maximum takeoff velocity in Harris & Steudel's 18 cats is often quoted as
  **≈ 4.1 m/s** [S10, via a secondary quote: we could not read the full text, so check it before
  relying on it]. Zajac et al. measured jumps to maximum height in the same range [S9].
- **Centre-of-mass rise** at 4.1 m/s straight up: `v² / 2g` = **0.86 m** [est. from S10].
- **Ledge a cat can reach** is the centre-of-mass rise, plus the standing centre-of-mass height (≈ 0.15
  m), plus the fore legs reaching up over the edge (≈ 0.2–0.3 m). That gives **≈ 1.2–1.3 m, about 5×
  shoulder height**, which matches the brief's "≈ 5× body height" [est. from S10].
- **Push-off time:** the legs extend about 0.2 m at an average speed of about `v/2 ≈ 2 m/s`, which takes
  **≈ 0.1 s** [est. from S9, S10]. The crouch before it takes 0.2–0.5 s for a considered jump and
  almost nothing for a reflex hop [est. from S8 footage].
- **Horizontal reach:** at 4.1 m/s and a 45° launch, flat-ground range is `v²/g` = **1.7 m**, about 4
  body lengths [est. from S10]. Running jumps add the run speed on top.
- **Takeoff angle:** near vertical (70–85°) for a high ledge and 30–45° for a long jump [est. from
  physics and S8 footage].
- **Accuracy:** cats seldom overshoot. They pick the takeoff speed for the target rather than always
  jumping as hard as they can [est. from S8 footage].

## 5. In-air posture and the righting reflex

A cat dropped upside down with no spin turns feet-down without pushing off anything. Marey filmed it
in 1894 [S11]. Kane & Scher (1969) explained it by modelling the cat as two cylinders, front and rear,
joined at a flexible waist. The cat bends at the waist and counter-rotates the two halves, so its total
angular momentum stays zero throughout [S12]. Gbur's book gives a modern account that also covers the
"tuck and turn" part of the motion [S13].

**Order of rotation**

1. **Head:** the vestibular system and the eyes find "down", and the head turns toward it first [S11, S13].
2. **Front body:** the cat tucks its fore legs in (small inertia) and extends its hind legs (large
   inertia), then turns the front half about 180°. The rear half turns back only a little [S12, S13].
3. **Rear body:** the cat switches, extending the fore legs and tucking the hind legs, and turns the
   rear half to match [S12, S13].
4. **Prepare to land:** the back arches, all four legs reach toward the ground with the fore legs a
   little ahead, and the tail can fine-tune the last few degrees [S11, S13].

**Timing**

- The minimum drop for a reliable full turn is usually given as **≈ 0.3 m** (about 1 ft) [S14]. A free
  fall of 0.3 m lasts `√(2·0.3/g)` = **0.25 s**, so the full turn takes about a quarter of a second
  [est. from S14].
- An estimated split of that 0.25 s, read from S11 and S15: head 0–0.06 s, front body 0.04–0.14 s,
  rear body 0.10–0.20 s, legs reaching and back arching 0.18–0.25 s. The phases overlap [est. from
  S11, S15 footage].
- **Long falls:** past about 0.5 s of falling the cat is fully upright. Whitney & Mehlhaff saw 132
  high-rise falls at one New York clinic, and 90 % of the cats they treated survived [S16]. Analyses of
  their data note fewer injuries from falls above about 7 storeys. The proposed reason is that once the
  cat stops speeding up (at terminal velocity, roughly 27 m/s / 60 mph), it relaxes and spreads its
  legs out like a parachute [S17]. That is far outside the heights catsim uses. The point for the game
  is: **in a long fall, spread the legs and flatten the body**.

## 6. Landing

- **Fore paws first.** The fore legs touch down first and take the larger peak vertical force. The hind
  legs come down just after, typically a few tens of milliseconds later [S18].
- **Impact speed** from a 1 m drop is `√(2g·1)` = **4.4 m/s** [physics].
- **Compression.** To stop 4.4 m/s at a few g, the cat has to absorb over roughly 0.1–0.2 m. On our 0.25
  m cat that means the chest drops to about **40–60 % of standing height** (the elbows bend, the
  shoulder blades slide up, the hind legs fold), and the cat recovers to standing in **≈ 0.15–0.3 s**
  [est. from S18 and physics]. Small drops (≤ 0.5 m) need only a light dip of ≈ 15–25 % [est. from S18].
- **The joints absorb in order:** wrists and elbows first (fore), then hips, knees and ankles (hind). The
  spine flexes so the hind feet land close behind the fore feet [S18, est. from S15 footage].
- **Stick vs roll.** Cats very rarely shoulder-roll like a parkour runner. They **stick** a landing
  that has little horizontal speed. With a lot of horizontal speed they **run it out**, turning the
  landing straight into the next gallop or half-bound stride instead of stopping [est. from S8 footage].
  A sideways stumble or skid only happens when the feet land off-balance or on a slippery surface.

## 7. Spine flex and the tail

**Spine**

- At a gallop and half-bound the spine flexes and extends once per stride. It curls up when the hind
  feet reach forward under the chest and straightens when the legs stretch out. This adds to stride
  length beyond what the legs alone give [S7].
- Flexion range at a full gallop is on the order of **±20–30°** of pitch between pelvis and shoulders
  [est. from S7, scaled from cheetah to domestic cat]. At a walk or trot the spine stays almost rigid,
  ≈ ±5° [est. from S5].
- Sideways bending (in turns) is up to about **30–45°** between head and hips in a tight pivot [est.
  from S8 footage].
- Twist about the long axis is what makes the righting reflex possible (section 5) [S12].

**Tail**

- Length for our cat: about **0.25–0.30 m** (a domestic cat's tail is roughly 55–65 % of body length)
  [est.: common anatomical proportion, no primary source].
- Cats use the tail to keep their balance on narrow beams. Cutting the nerves to the tail makes them
  worse at it [S19].
- The tail swings **opposite to a body sway** to shift the centre of mass back over the paws. It
  counter-swings toward the outside of a tight turn, and it flicks sideways during jumps to correct
  roll [S19; est. from S8 footage].
- The tail is not needed for righting: tailless (Manx) cats still right themselves [S14]. In catsim the
  tail should help, not drive, the in-air turn.
- Posture by gait: held up in a curve at a relaxed walk, horizontal or low at a trot or gallop and
  following the spine wave, low and still in a stalk [est. from S8 footage].

## What this means for catsim

These are the default tuning values for the gait, jump, in-air, landing and tail tasks. Each one cites
the section above it came from. Change a value here, in the same PR, whenever a later task tunes it.

**Body**

- Body length 0.45 m. Shoulder/hip height 0.25 m. Tail 0.28 m. (§ intro, § 7)

**Gaits** (§ 1)

- Walk: 0.2–1.0 m/s, default 0.6 m/s. Stride 0.32 m at 1.9 Hz. Lateral sequence LH → LF → RH → RF.
  Duty factor 0.65.
- Trot: 1.0–2.5 m/s, default 1.5 m/s. Stride 0.56 m at 2.7 Hz. Diagonal pairs. Duty factor 0.5.
- Half-bound: 2.0–3.5 m/s, default 2.5 m/s. Stride 0.76 m at 3.3 Hz. Hind feet together, then fore feet
  staggered. Used for starts and short dashes.
- Gallop (rotary): 2.5–5.0 m/s, default 3.5 m/s. Stride 0.93 m at 3.8 Hz. Duty factor 0.35.
- Max sprint: 5.0 m/s.
- The body runs lower than standing: 4 cm at a walk, 4.5 cm at a trot, 5 cm at a gallop. catsim's legs need
  this to reach the ends of these strides without the planted paws sliding.
- Gait transitions: walk → trot at 1.0 m/s, trot → gallop at 2.5 m/s. Add about 0.1 m/s of hysteresis
  so the gait doesn't flicker at the boundary.
- Stride frequency formula: `λ = 2.3·h·(v²/gh)^0.3`, frequency = `v / λ`. Keep swing time roughly
  fixed and shrink stance time as speed rises.

**Acceleration and turning** (§ 2)

- Max horizontal acceleration 10 m/s². Max deceleration 10 m/s².
- Body lean `atan(v²/(r·g))`, capped at 40°.
- Standing pivot: 90° in 0.25 s. The head leads the shoulders by about 0.05 s, and the shoulders lead
  the hips by about 0.05 s.

**Prowl** (§ 3)

- Speed 0.1–0.4 m/s, default 0.25 m/s.
- Body height 0.14 m (56 % of standing).
- Duty factor 0.8.
- Pounce wind-up 0.8 s.
- Tail low and still.

**Jump** (§ 4)

- Max takeoff speed 4.1 m/s.
- Max reachable ledge 1.25 m (5 × height), with a fore-paw hook and scramble.
- Max standing long jump 1.7 m.
- Crouch 0.3 s for an aimed jump, 0.05 s for a quick hop. Push-off 0.1 s.
- Takeoff angle 75° for a high jump, 40° for a long jump.
- Pick the takeoff speed to reach the target instead of always jumping at full power.
- The head looks at the target at least 0.2 s before takeoff.

**In-air and righting** (§ 5)

- Full righting in 0.25 s with the order head → front → rear. Phase windows: head 0–0.06 s, front
  0.04–0.14 s, rear 0.10–0.20 s, reach for the ground 0.18–0.25 s.
- Front half turns with the fore legs tucked and the hind legs extended. Rear half turns with the legs
  the other way round.
- Below 0.3 m of fall, a partial turn is allowed.
- For falls longer than about 0.5 s, spread the legs.

**Landing** (§ 6)

- Fore paws first, hind paws 0.04 s later.
- Body compression: 50 % of standing height at 4.4 m/s impact (1 m drop), 20 % for drops of 0.5 m or
  less. Scale linearly with impact speed in between. In catsim the scale runs on the landing's
  strength (0 to 1 over the shaped fall's impact speeds): 20 % at 0, 50 % at 1, 55 % for a stumble.
- Recovery to standing in 0.2 s.
- With horizontal speed above 1.5 m/s on landing, run it out in the current gait. Otherwise stick the
  landing. No rolls.

**Spine and tail** (§ 7)

- Gallop and half-bound spine pitch ±25° per stride. Walk and trot ±5°.
- Lateral bend up to 40° in pivots.
- Tail counter-swings opposite to body roll and yaw rate. Tail up at a walk, level at speed, low in a
  prowl.

## References

- **[S1]** Alexander, R. McN. & Jayes, A. S. (1983). A dynamic similarity hypothesis for the gaits of
  quadrupedal mammals. *Journal of Zoology* 201, 135–152.
- **[S2]** Alexander, R. McN. (1976). Estimates of speeds of dinosaurs. *Nature* 261, 129–130. This is
  the source of the stride-length fit `λ/h ≈ 2.3·Fr^0.3`.
- **[S3]** Hildebrand, M. (1965). Symmetrical gaits of horses. *Science* 150, 701–708; and Hildebrand,
  M. (1977). Analysis of asymmetrical gaits. *Journal of Mammalogy* 58, 131–156. These give the
  definitions of duty factor, lateral-sequence walk, trot, bound and rotary gallop.
- **[S4]** Goslow, G. E., Reinking, R. M. & Stuart, D. G. (1973). The cat step cycle: hind limb joint
  angles and muscle lengths during unrestrained locomotion. *Journal of Morphology* 141, 1–41.
- **[S5]** Wetzel, M. C. & Stuart, D. G. (1976). Ensemble characteristics of cat locomotion and its
  neural control. *Progress in Neurobiology* 7, 1–98. Also the cat treadmill literature it reviews,
  which reports the walk/trot transition near 1 m/s and trot/gallop near 2.5 m/s, a near-constant
  swing time, and pace-like slow walking.
- **[S6]** Trank, T. V., Chen, C. & Smith, J. L. (1996). Forms of forward quadrupedal locomotion. I. A
  comparison of posture, hindlimb kinematics, and motor patterns for normal and crouched walking.
  *Journal of Neurophysiology* 76, 2316–2326.
- **[S7]** Hildebrand, M. (1959). Motions of the running cheetah and horse. *Journal of Mammalogy* 40,
  481–495. Covers spine flexion in the rotary gallop of felids.
- **[S8]** Slow-motion footage of domestic cats walking, stalking, pouncing, jumping and landing. The
  "est. from S8 footage" values are readings from this kind of clip, not measurements. Check them
  against reference video when tuning.
- **[S9]** Zajac, F. E., Zomlefer, M. R. & Levine, W. S. (1981). Hindlimb muscular activity, kinetics
  and kinematics of cats jumping to their maximum achievable heights. *Journal of Experimental
  Biology* 91, 73–86.
- **[S10]** Harris, M. A. & Steudel, K. (2002). The relationship between maximum jumping performance
  and hind limb morphology/physiology in domestic cats (*Felis silvestris catus*). *Journal of
  Experimental Biology* 205, 3877–3889.
- **[S11]** Marey, É.-J. (1894). Des mouvements que certains animaux exécutent pour retomber sur leurs
  pieds lorsqu'ils sont précipités d'un lieu élevé. *Comptes Rendus de l'Académie des Sciences* 119,
  714–717. Includes the chronophotographs of a falling cat.
- **[S12]** Kane, T. R. & Scher, M. P. (1969). A dynamical explanation of the falling cat phenomenon.
  *International Journal of Solids and Structures* 5, 663–670.
- **[S13]** Gbur, G. J. (2019). *Falling Felines and Fundamental Physics*. Yale University Press.
- **[S14]** "Cat righting reflex", Wikipedia (secondary). Gives the ≈ 0.3 m minimum height and notes that
  tailless cats still right themselves.
- **[S15]** Smarter Every Day, episode 58: "Falling Cat (in slow motion)", Destin Sandlin, YouTube,
  2012.
- **[S16]** Whitney, W. O. & Mehlhaff, C. J. (1987). High-rise syndrome in cats. *Journal of the
  American Veterinary Medical Association* 191(11), 1399–1403.
- **[S17]** Diamond, J. M. (1988). Why cats have nine lives. *Nature* 332, 586–587. A commentary on
  S16 that discusses terminal velocity and the spread posture.
- **[S18]** Wu, X., Pei, B., Pei, Y., Wu, N., Zhou, K., Hao, Y. & Wang, W. (2019). Kinetic analysis of
  felines landing from different heights. *PeerJ* 7, e8007.
- **[S19]** Walker, C., Vierck, C. J. & Ritz, L. A. (1998). Balance in the cat: role of the tail and
  effects of sacrocaudal transection. *Behavioural Brain Research* 91, 41–47.
