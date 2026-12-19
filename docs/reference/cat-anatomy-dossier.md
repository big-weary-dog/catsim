# Domestic cat anatomy and locomotion: a reference dossier for catsim

Subject: an adult domestic cat (*Felis catus*) of about 4 kg. Written 15 Dec 2026 to drive catsim's procedural cat (Rust/Bevy: `src/cat/skeleton.rs`, `src/pose/`, `src/movement/`).

The machine-readable twin of this document is `cat-reference.json`, in the same folder. It holds every number in the tables below, the source keys, and the 60 checks of § 8. Its generator is `cat-reference-gen.py`, also in this folder (`python3 cat-reference-gen.py out.json`).

**Confidence tags.**

- **[M]** The value was measured in the cited study.
- **[D]** I derived it from measured data; the arithmetic or regression is shown.
- **[E]** An estimate, from one of: physics, reading a figure, footage, or a secondary source I could not check against the primary.

About 65 sources were consulted, listed in § 10 under short keys such as *DayJayne2007*.

**Sources I could not read.** These were paywalled, so I worked from their abstracts or from secondary tables. The numbers that depend on them carry an **[E]** tag or a note.

- Goslow et al. 1973 (hindlimb angles, step cycle)
- Fung & Macpherson 1995 (stance angles)
- Boczek-Funcke 1996 (scapula X-ray)
- English 1978 and 1980 (shoulder girdle and lumbar spine)
- Wetzel 1977 series: Norgren, Seelhorst & Wetzel 1977 (*Behav Biol* 21, doi:10.1016/S0091-6773(77)92279-9) and Eisenstein, Postillion, Norgren & Wetzel 1977 (*Behav Biol* 21, doi:10.1016/S0091-6773(77)92295-7) (gallop and half-bound phases)
- Wetzel & Stuart 1976 (locomotion review)
- Hildebrand (asymmetrical gaits / footfall classification)
- Zomlefer 1977 (jump angles)

---

## 0. The ten things that matter most

1. **The cat's limbs are long and its trunk is short.**
   - Humerus ≈ 10 cm, radius ≈ 9.7 cm, femur ≈ 10.8 cm, tibia ≈ 11.4 cm (bone greatest length) [M, Poradowski2024].
   - The shoulder joint and the hip joint are ≈ 32 cm apart [M, DayJayne2007].
   - Counting the scapula, the fore and hind limbs are the same length (≈ 33 cm), and the scapula's pivot sits level with the hip [D, Rahmati2024, Fischer2002].
2. **Standing posture is crouched and Z-shaped** [M, DayJayne2007]. Angles from vertical, where + means the distal end is forward:
   - The humerus slopes 45° back from vertical and the radius is near vertical (+8°).
   - The femur slopes 13° forward and the tibia 51° back.
   - The metatarsus is nearly vertical (+13°).
   - Included joint angles: elbow 127°, carpus 176°, stifle 115°, hock 114°.
3. **The neck is a near-vertical column**, and the head hangs forward from it [M, MacphersonYe1998, Graf1995]. The backbone is not one arch:
   - it is ventroflexed at T10–T13, up to 17° per joint;
   - mildly dorsiflexed at L4–L7;
   - dorsiflexed about 8° per joint from T9 to C6.
4. **The scapula is the forelimb's main segment.** It produces more than half the forward motion at symmetrical gaits [M, Fischer2002].
   - It rotates about a fulcrum near its dorsal border.
   - It is highest at mid-stance and lowest at mid-swing.
   - It sinks against the trunk after paw contact [M qualitative, BoczekFuncke1996].
   - Its top sits about 23% of its length above the spinous processes [M, MacphersonYe1998].
5. **Walking is slow and long-strided** [M, Halbertsma1983, GalvezLopez2011].
   - At 0.6 m/s the stride is about **0.44 m** at about **1.37 Hz**, and swing lasts about **0.22–0.35 s**.
   - Duty factor is about 0.65 for the hind limbs and about 0.71 for the fore limbs.
   - Footfalls are lateral-sequence: LH 0, LF ≈ 0.20, RH 0.50, RF ≈ 0.70.
6. **The paws land in almost a single line**, with a step width of only **2.5–3.5 cm** [M, TreadmillPressure2025]. The hind paw lands in or slightly ahead of the fore paw's print [M, GalvezLopez2011].
7. **The head is actively stabilised** [M, Zubair2016].
   - It moves about 15 mm vertically and about 3° in pitch per stride, against 22–29 mm at the withers.
   - It is carried 10–30° nose-down.
   - The eyes fix on ground about 0.75–0.8 m ahead [M, Rivers2014].
8. **The spine barely flexes at a walk or trot** [M, English1980]. It does flex and extend once per stride in the half-bound and gallop, where the hindquarters rise and fall about **6 cm** [M, Halbertsma1983].
   - Lateral bending is under 5° per joint.
   - Twisting reaches nearly 180° in total, concentrated at T4–T11 [M, MacphersonYe1998].
   - So a cat turns mainly by twisting the mid-thorax, not by bending sideways.
9. **Jumping** [M, HarrisSteudel2002, Zajac1981]:
   - Take-off speed is **3.4 ± 0.3 m/s** (range 2.9–4.1 m/s), which raises the centre of mass about 0.6 m.
   - The launch lasts about 150 ms and extends the hip, then the knee, then the ankle.
10. **Landing** [M, Wu2019]:
    - The fore paws land first, 17–60 ms ahead of the hind paws.
    - The forelimbs cushion for about 47 ms.
    - The elbow absorbs most of the energy.
    - When righting in a fall, the front half finishes turning **72–94 ms** before the rear half [M, Higurashi2026].

---

## 1. Skeleton

### 1.1 Body dimensions (4 kg adult)

| Quantity | Value | Range | Tag | Source |
|---|---|---|---|---|
| Withers height (top of scapula) | **26.0 cm** | 23.4–28.5 (F 24.7, M 27.1) | M | Poradowski2024 (radiographs of live cats, n = 37) |
| Shoulder-joint height, walking mid-stance | 18 cm | 17–20 | D | DayJayne2007: 74% of forelimb length |
| Hip-joint height | 24 cm | 22–25 | D/M | DayJayne2007: 75% of hindlimb length. Maas2010: 22.2 cm at contact |
| Shoulder joint to hip joint | **32 cm** | 31–33 (domestic) | M | DayJayne2007 |
| Fore paw to hind paw, quiet stance | 27 cm | 25–30 | M | MacphersonYe1998, TingMacpherson2004 |
| Paw spacing, quiet stance (left to right) | fore 8 cm, hind 8 cm | – | M | Stapley2002 (n = 2, force plates at each cat's preferred stance) |
| Paw spacing under ±15° roll tilts | fore 8 cm, hind 15 cm | – | M | Deliagina2006 ("during tilting": widened against the tilt, not quiet stance) |
| Head–body length (snout to tail base) | 46 cm | 43–56 | E/M | 55.8 ± 1.5 cm measured stretched on 4.5 kg toms [MadrigalValverde2025]; 46 cm standing is the usual reference |
| Tail | 28 cm | 25–30 | E | Cd1–Cd15 measures 27.4 ± 4.6 cm [MadrigalValverde2025], so the whole tail is about 0.55–0.65 × head–body length |
| Skull length | **8.9 cm** | 8.5–9.4 | M | Ramos2021 (CT, n = 37); width 4.3 cm |
| Fore:hind load split | 58 : 42 | 52 : 48 – 62 : 38 | D | Lascelles2007, Verdugo2013, SchnablFeichter2018 (peak force and impulse) |

### 1.2 Vertebral column

- **Formula: C7 T13 L7 S3 Cd20–24** [M, Pollard2015]. One cat in seven has 6 lumbar vertebrae [M, MacphersonYe1998].
- The anticlinal vertebra is T10–T11.
- Region lengths:

| Region | Length | Tag | Source and note |
|---|---|---|---|
| Thoracic | **15.4 ± 1.3 cm** | M | Higurashi2026, cadavers |
| Lumbar | **13.2 ± 1.6 cm** | M | Higurashi2026, Shkorbatova2019. Longest bodies at L5–L6 |
| Cervical | 7–9 cm | E | |
| Sacrum | 2.5–3.7 cm | E | |
| Tail | 25–30 cm | E | |

- **Curvature in stance** [M, MacphersonYe1998, radiographs]:
  - L7–S1: 7° ventroflexion.
  - L4–L7: mild dorsiflexion, near the limit.
  - T10–T13: at maximum ventroflexion, 17° at T12–T13.
  - T9 to C6: about 8° dorsiflexion per joint, peaking at the cervicothoracic junction.
  - The curvature reverses at L6–7, L3–4 and T9–10.
  - The cervical column itself stands **nearly vertical**.
  - Stretching the head forward flattens every curve.
  - Stance width does not change the curvature.

### 1.3 Bone table

- **Rig length** is the joint-centre (functional) length, which is what a skeleton's bone length should be.
- The **ratio column** is rig length divided by the shoulder-to-hip distance, 0.32 m.
- **Angle** is the segment's sagittal angle from vertical at walking mid-stance, used as the standing pose. A + angle means the distal end is in front [M, DayJayne2007 Table 6].

| Bone | Rig length (cm) | Range | Ratio | Angle | Tag / source and note |
|---|---|---|---|---|---|
| Skull | 8.9 | 8.5–9.4 | 0.28 | – | M, Ramos2021 |
| Cervical spine | 8 | 7–9 | 0.25 | near vertical | E |
| Thoracic spine | 15.4 | 14.1–16.7 | 0.48 | – | M, Higurashi2026 |
| Lumbar spine | 13.2 | 11.6–14.8 | 0.41 | – | M |
| Pelvis (os coxae) | 8.5 | 7.4–9.6 | 0.27 | ilium ~30–40° to spine | E |
| Clavicle | ~2.3 | 1.6–2.5 | – | – | M for *Leopardus* spp. of similar size [deSouza2020]. **It floats in the cleidobrachialis muscle and articulates with no bone.** |
| **Scapula** | **7.1** | 5.8–7.4 | 0.22 | spine **20° back** (≈ 70° to horizontal) | M, Rahmati2024 (dissected 7.13 ± 0.25; 5.77 as a motion-capture segment); MacphersonYe1998 |
| **Humerus** | **9.5** | 8.8–10.4 | 0.30 | **−45°** (−7° at footfall) | M. Greatest length 10.06 ± 0.70 [Poradowski2024]; joint-centre 8.8 [DayJayne2007] |
| **Radius/ulna** | **9.2** | 8.2–10.1 | 0.29 | +8° (+42° at footfall) | M. Functional 9.17 ± 0.22 [Rahmati2024]; radius greatest length 9.74, ulna 11.43 including the olecranon [Poradowski2024] |
| Carpus + metacarpus | 3.3 | 3.1–3.5 | 0.10 | +11° (+38° at footfall) | M, Rahmati2024. Metacarpal III alone ≈ 2.2–2.6 [E] |
| Fore digits (MCP to tip) | 3.4 | 3.0–3.6 | 0.11 | near flat (MCP 107°) | D, DayJayne2007 (14.1% of forelimb). P1 / P2 / P3 ≈ 1.3 / 0.9 / 0.9 [E] |
| **Femur** | **10.0** | 9.3–11.5 | 0.31 | **+13°** (+33° at footfall) | M. Greatest length 10.81 ± 0.83 [Poradowski2024]; thigh 9.66 ± 0.27 in 3.3 kg cats [Prilutsky2022] |
| **Tibia/fibula** | **10.8** | 9.9–11.4 | 0.34 | **−51°** (−15° at footfall) | M. Greatest length 11.38 ± 0.65; shank 10.55 ± 0.79. The fibula is ≈ 0.5 cm shorter [E] |
| Tarsus + metatarsus (hock to MTP) | **6.7** | 6.0–7.3 | 0.21 | +13° (+46° at footfall) | M, Prilutsky2022 (6.65 ± 0.66). Calcaneus greatest length 2.87 ± 0.19 [M, Poradowski2024]; tuber lever 1.5–1.9 [E]; metatarsal III 3.5–4.2 [E] |
| Hind digits | 3.1 | 2.9–3.5 | 0.10 | MTP 112° | M, Prilutsky2022 |
| Tail | 28 | 25–30 | 0.88 | – | E |

**Ratios to check against:**

| Ratio | Value | Tag | Source and note |
|---|---|---|---|
| Brachial index (radius / humerus) | 0.95 (0.92–0.97) | M | |
| Crural index (tibia / femur) | 1.06 (1.03–1.09) | M | Joint-centre video gives 0.93, which underestimates |
| Metatarsus / femur | 0.67 | M | |
| Hindlimb / forelimb, femur–toe over humerus–toe | **1.38** | M | Forelimb 24 cm, hindlimb 33 cm [DayJayne2007] |
| Forelimb including scapula / hindlimb | ≈ 1.0 | D | |

Segment fractions [M, DayJayne2007]:
- Forelimb: humerus 36.8%, radius 34.2%, metacarpus 14.6%, digits 14.1%.
- Hindlimb: femur 34.7%, tibia 32.4%, metatarsus 22.1%, digits 10.5%.

**Consistency check [D].** I chained the rig lengths at the mid-stance angles. This gives:
- shoulder joint 19.6 cm;
- withers (scapula top) **26.2 cm**, against 26.0 measured;
- hip **23.6 cm**, against 22–25 measured;
- stifle 13.8 cm, hock 7.0 cm, carpus 3.7 cm, elbow 12.9 cm.

So the table is self-consistent with the measured heights.

### 1.4 Stance (digitigrade), resting joint angles

These are included angles, where 180° means straight.

| Joint | Standing / mid-stance | At footfall | Tag | Source |
|---|---|---|---|---|
| Scapular spine from vertical | 20° (top behind glenoid) | – | M | MacphersonYe1998 |
| Shoulder (scapula–humerus) | ≈ 105° | ≈ 120° | E | Within Rahmati2024's walking range of 87–124° |
| Elbow | **127 ± 2°** | 129 ± 2° | M | DayJayne2007 |
| Carpus | **176 ± 3°** (loaded up to 190–198°) | 184 ± 2° | M | DayJayne2007, Jaeger2007 |
| MCP | 107 ± 2° | 133 ± 3° | M | DayJayne2007 |
| Hip (femur to pelvic line) | ≈ 100° | – | E | |
| Stifle | **115 ± 3°** | 130 ± 3° | M | DayJayne2007 |
| Hock | **114 ± 3°** | 118 ± 3° | M | DayJayne2007 |
| MTP | 112 ± 2° | 140 ± 2° | M | DayJayne2007 |
| Head | 10–30° nose-down; horizontal canal within 5–15° of level | – | M | Zubair2016, Graf1995 |

Fung & Macpherson (1995) found that cats keep this within-limb geometry across different stance widths: they rotate the whole limb at the girdles instead [M, abstract].

### 1.5 Body shape (the skin)

The skeleton fixes where the outline is anchored; the outline itself is soft tissue. `body_shape` in the reference holds what catsim's skin is checked against at the standing rest pose (`src/analysis/shape.rs`, one test per measure). No paper we hold measures these. They are E, read off scaled side, front and top photographs of standing domestic shorthairs (withers ≈ 26 cm) and cross-checked against § 1.1 and the skull length (8.9 cm [M, Ramos2021]; its 4.3 cm width is the braincase, the cheekbones span about 0.7 of the length). The tail length ratio is D, from § 1.1.

| What | Target (range) | Why |
|---|---|---|
| Chest depth / withers height | 0.52 (0.45–0.60) | A deep chest; the brisket hangs to about the elbow |
| Waist depth / chest depth | 0.72 (0.60–0.82) | A tucked waist behind the last rib |
| Haunch width / waist width | 1.25 (1.10–1.50) | Thigh muscle widens the hindquarters |
| Chest width / chest depth | 0.80 (0.65–0.95) | A cat's chest is deeper than wide |
| Back dip behind the withers | 6 mm (2–15) | The back line falls behind the shoulder blades... |
| Back rise over the loin | 12 mm (4–30) | ...and rises over the lumbar spine to the hips |
| Head width / chest width | 0.75 (0.65–0.85) | Cheekbones about 6.3 cm apart, plus cheek and skin |
| Muzzle / head length | 0.25 (0.15–0.33) | A short muzzle in front of a round cranium |
| Cranium roundness (side area / box) | 0.80 (0.72–0.88) | Near an ellipse (0.785), not a box |
| Ear base from midline / half head width | 0.60 (0.40–0.85) | Ears at the sides of the top of the head |
| Ear base along the head / head length | 0.32 (0.18–0.45) | Over the back of the cranium |
| Neck length / head length | 0.70 (0.50–0.95) | Withers top to the back of the cranium: a short neck |
| Neck width / head width | 0.95 (0.80–1.15) | As thick as the head |
| Neck angle from level | 40° (25–55°) | The head is carried low and forward |
| Tail length / head–body length | 0.61 (0.50–0.75) | § 1.1 |
| Tail diameter at 10% / 90% | 2.6 cm / 1.2 cm | Round (width / height 0.85–1.18), tapering |
| Limb girths, top / bottom of each segment | upper arm 5.0 / 2.8 cm, forearm 2.4 / 1.7, thigh 6.2 / 3.4, shank 3.0 / 1.6, pasterns 1.5–1.9 | Muscle sits high on the limb; the lower limb is tendon and bone |
| Largest girth step 10% of a segment apart | ≤ 30% | Each limb tapers smoothly |
| Fore paw length × width × height | 4.0 × 3.0 × 1.7 cm | Rounded from above (hull / box ≈ 0.8) |
| Hind paw | 4.2 × 2.7 × 1.6 cm | Longer and narrower than the fore paw |

**Dorsal line and vertebral column.** § 1.2 says the cervical column stands nearly vertical. That is the vertebral bodies, which rise from low in the chest, near the shoulder joints, to the skull. The visible neck is the dorsal line above them: from the withers forward and up to the back of the skull, sloping about 40° (25–55°) as above. Catsim's spine bones follow the dorsal line (the shoulder blade's top is placed against them, § 2.2), so its neck bones run along the visible neck, about 50° from level, not along the column.

---

## 2. Joint ranges of motion

### 2.1 Limbs

Passive goniometry on 20 healthy cats; awake and sedated results were the same [M, Jaeger2007, via the Grierson 2012 and Royal Canin tables].

| Joint | Flexion | Extension | Total |
|---|---|---|---|
| Shoulder | 32° (± 3) | 165° (± 6) | 133° |
| Elbow | 22° (± 1) | 163° (± 4) | 141° |
| Carpus | 22° | **198°** (hyperextends 18° past straight) | 176° |
| Hip | 33° (± 2) | 164° (± 3) | 131° |
| Stifle | 24° (± 2) | 164° (± 4) | 140° |
| Tarsus | 21° (± 1) | 168° (± 4) | 147° |
| MTP (dorsal angle) | – | ≈ 270° at the end of stance | E, KuhtzBuschbeck1994 |

In a mixed population that includes arthritic cats, total ranges run 10–20° lower [M, Lascelles2012].

**End-point landmarks** are useful as IK limits:
- In full carpal flexion the pads touch the forearm.
- In full elbow flexion the carpus touches the shoulder.
- In full stifle flexion the tuber calcanei touches the ischial tuber.
- In full hip extension the femur is almost parallel to the spine.
- In full thoracolumbar flexion the knees reach the elbows.

### 2.2 Scapula, which has no clavicular strut

- The scapula is held to the trunk only by muscle: serratus ventralis, trapezius, rhomboideus, pectorals and the brachiocephalic group. The clavicle is a free sliver of bone in that muscle sling.
- Motion relative to the T4 spinous process has four components [M qualitative, BoczekFuncke1996]:
  1. flexion and extension (sagittal rotation), about a fulcrum near the dorsal border;
  2. rise and fall;
  3. abduction and adduction;
  4. small rotation about the scapular spine.
- The scapula is **highest at mid-stance and lowest at mid-swing**, and it **yields (drops) relative to the trunk after paw contact**.
- Its centre moves forward in swing and back in stance [English1978].
- Magnitudes [E]: 25–35° of sagittal rotation and 1–2 cm of vertical travel per stride.
  - For scale, ±15° platform tilts move the shoulder joint 0.7 cm peak-to-peak [M, Deliagina2006].

### 2.3 Spine, neck and tail

Spine [M, MacphersonYe1998, 4 cats under anaesthesia, radiographs]:
- **Sagittal plane:**
  - Range is largest at C7–T3, reduced at T9–T11, and smallest at L6–L7.
  - L7–sacrum adds 6.5° of ventroflexion.
  - Peak ventroflexion is at T11–L4 and C2–C5; peak dorsiflexion at C6–T7.
  - Per-joint sagittal range is about 10–20° [E, read from figures].
- **Lateral flexion: under 5° at every joint.**
- **Torsion: nearly 180° in total, almost all at T4–T11.** The lumbar spine barely twists.

Neck [M, Graf1995]:
- The atlanto-occipital joint has 90–105° of total range.
- The cervicothoracic junction ranges 6–80° across species.
- Raising and lowering the head happens at those two junctions, not along the mid-neck.

Tail:
- About 15–25° per proximal caudal joint in each plane [E].
- It is moved by six paired muscles. The lateral pairs work through long tendons, which allows fast flicks [M, Wada1994].

---

## 3. Muscles and their function, translated into animation rules

| Function | Muscles | Activity in the stride | Animation rule |
|---|---|---|---|
| **Fore protraction** | Brachiocephalicus, omotransversarius, trapezius (cervical part), supraspinatus | Late stance into swing | In swing, the scapula's ventral end swings forward. Rotate the scapula 25–35° over the stride, with the glenoid most forward at the end of swing [E magnitude; M direction, English1978]. |
| **Fore retraction and propulsion** | Latissimus dorsi, deep pectoral, triceps long head, teres major | Late swing (brake), then mid-to-late stance | During stance the humerus sweeps from −7° to about −60° from vertical. The elbow stays nearly constant through stance (≈ 127°) and opens only at push-off [M, DayJayne2007]. |
| **Trunk sling and stance support** | Serratus ventralis, pectorals | Whole of stance | The thorax hangs between the scapulae. On paw contact the **trunk sinks 0.5–1 cm between the blades**: the scapula rises relative to the spine and peaks at mid-stance. That is the "rolling shoulder blades" a viewer reads [M qualitative, BoczekFuncke1996]. |
| **Elbow extension** | Triceps (long and lateral heads fire together), anconeus | Late swing to the end of stance | Elbow excursion is 79–114° over the stride [M, Rahmati2024]. |
| **Fore swing flexion** | Biceps, brachialis, carpal and digital flexors | Stance-to-swing transition, swing | At lift-off the carpus palmar-flexes fast. The paw curls up to about 50° in early swing, then flicks flat just before contact [M, English1978]. |
| **Hip flexion (swing)** | Iliopsoas (onset 0–75 ms before lift-off), sartorius, rectus femoris | Swing | Iliopsoas tracks swing duration [M, Halbertsma1983]. |
| **Hip extension (stance)** | Gluteals, biceps femoris anterior, semimembranosus | Late swing (~20 ms before contact) to late stance | Hip extension **starts before the paw lands** [M, Halbertsma1983]. The femur sweeps from +33° to about −10° from vertical. |
| **Knee extension and yield** | Vastus group (onset before contact) | Stance | The knee **yields about 12° just after contact**, then re-extends [M, Maas2010]. Swing knee flexion is driven by semitendinosus's first burst. |
| **Ankle extension** | Gastrocnemius (onset 60–80 ms before contact), soleus, plantaris | Stance | The hock yields with the knee, then extends hard at push-off [M, Halbertsma1983]. |
| **Elastic storage** | Achilles, plantaris and gastrocnemius tendons | Stance | Tendon recoil supplies 50→21% of soleus positive work, 30→14% of gastrocnemius, and 25→18% of plantaris, falling with speed [M, Prilutsky1996]. Gastrocnemius and plantaris shuttle 3–67 mJ between knee and ankle [M]. Animate the ankle as a spring: it should yield on contact and rebound with no visible pause at mid-stance. |
| **Spinal extension (gallop)** | Longissimus, iliocostalis, multifidus (epaxials) | Walk/trot: **two** bursts per stride of ~170 ms each, starting ~25 ms before vastus lateralis (stabilising). Gallop: **one** burst of ~200 ms, ~75 ms before vastus lateralis (propulsive) [M, Zomlefer1984] | At a walk or trot, keep spine pitch at about 0–4° peak-to-peak. In the gallop or half-bound, extend the spine at hind push-off and flex it as the hind paws swing forward under the chest. |
| **Spinal flexion (gallop)** | Rectus abdominis, obliques, psoas | Fires reciprocally with the epaxials [M, English1980] | Flex during the gathered phase. |
| **Tail** | Six paired sacrocaudal and coccygeal muscles | – | Counter-swing against trunk roll and yaw, lagging slightly; see § 6–7. |
| **Righting** | Neck rotators, then thoracic rotators, then lumbar and pelvic | Head first; thorax twists, then pelvis ~80 ms later [M, Higurashi2026] | Drive the twist from T4–T11. |

**Muscle-tendon model (`cat-reference.json` → `hill`, used by `src/physcat/hill`).** Hill-type units for one side: hip, knee and ankle muscles (iliopsoas, rectus femoris, vastus lateralis, medialis and intermedius, biceps femoris anterior, hamstrings (semitendinosus and biceps femoris posterior), adductor magnus, semimembranosus anterior and posterior, medial and lateral gastrocnemius, plantaris, soleus, flexor hallucis longus and flexor digitorum longus, tibialis anterior) and Rahmati's six fore limb equivalent units (shoulder protractors and retractors, biceps, triceps long head, elbow extensors and flexors).
- Curves are the Brown-Cheng-Loeb set, read in full from Cheng 2000 Table 1. Those columns are extrapolated to human fibres. Each muscle's force-velocity curve is rescaled to its own Vmax: soleus 4.8 and medial gastrocnemius 12.8 L0/s, Spector 1980 as quoted by Cheng [M]. The tendon strains 3.7% at F0 [D].
- The medial gastrocnemius, plantaris, soleus and tibialis anterior take architecture from Cui 2008's measured specimens [M], and the medial gastrocnemius and tibialis anterior their Po too. Pennation is from Sacks & Roy via Cui. Cui was read through a summarising fetch.
- Soleus F0 25.8 ± 5.1 N and L0 3.8 ± 0.6 cm are Scott, Brown & Loeb 1996 Table 1, the mean of five cats [M] (Cui's one specimen: 24.4 N; MacFadden 2010: 20.93 N).
- Plantaris F0 is MacFadden 2010 Table 4.2's 78.43 N [M]. Cui's 46.2 N Po is low against Cui's own plantaris mass, about 68 N at 22.5 N/cm², while the same estimate matches Cui's medial gastrocnemius.
- The knee and ankle moment arms at stance are from Burkholder & Nichols 2004 Table 6 [M], read verbatim. That table has no hip moment arms.
- The thigh muscles, the lateral gastrocnemius and the flexors hallucis and digitorum longus take F0, optimal fibre length and pennation from MacFadden 2010 (Utah dissertation) Table 4.2 [M], the model whose values Karabulut 2020 Table 2 tabulates, rounded. MacFadden builds that table from Sacks & Roy 1982, Roy et al., Chanaud et al. and Korkmaz. The hamstrings unit sums the semitendinosus and biceps femoris posterior. Tendon slack is [E]. The hip moment arms reuse physcat's own [E]. The iliopsoas is still [E]: its F0 is fitted so that the hip flexors' stance torque equals physcat's `STRENGTH`.
- Fore limb architecture, PCSA × 22.5 N/cm² and path geometry come from Rahmati 2025 Tables 5 and 7 [M/D]. The biarticular moment arms are read from their Fig. 5C [D].
- Not read: Sacks & Roy 1982, Spector 1980, Brown, Scott & Loeb 1996 (part II), Zajac 1989, Rack & Westbury 1969 (abstract only), MacFadden & Brown 2010 (the paper; its dissertation's table is used). Gluteus is not modelled.
- The cited F0 × stance moment arm of soleus, medial gastrocnemius and plantaris sums to 3.1 N·m of ankle extension.

**Rules a procedural animator can implement directly:**

1. **Scapula.** The angle follows the paw's fore–aft position, with about 30° of total sweep. Then add a vertical offset of the blade relative to the spine, `+0.5…1 cm × sin(π·stance_progress)` during stance (blade high at mid-stance) and −0.5 cm at mid-swing. Add a small 1–2 cm forward translation of the blade in swing.
2. **Hindlimb yield.** In the first 10–15% of stance, flex the knee and hock by about 10–12° and recover by mid-stance. Do this as a damped spring, not as a keyframe.
3. **Pre-contact extension.** The hip starts extending about 20 ms before touchdown. The paw decelerates and then **descends almost vertically for the last 1–2 cm**: semitendinosus's second burst brakes the shank. That is the "silent placement".
4. **Carpal flick.** Fold the fore paw back by about 50° from lift-off to early swing, and unfold it in the last 30% of swing.
5. **MTP roll.** Through stance the toes stay down and the metatarsus rotates over them: the MTP dorsal angle goes from about 140° at contact to about 260° at lift-off. The heel rises before the toes leave the ground.

---

## 4. Gaits, quantified

Footfall phase is the touchdown time as a fraction of the stride, with LH = 0. Legs are LH, LF, RH, RF.

### 4.1 Speed and timing relations, measured

Halbertsma1983 (six cats, 0.1–3 m/s):

| Relation | Formula | Note |
|---|---|---|
| Cycle duration | Tc = 0.54 · v^−0.59 | a = 0.50–0.61, b = 0.54–0.65 across cats |
| Stride length | L = **0.54 · v^0.41** | |
| Stride frequency | f = 1.85 · v^0.59 | |
| Hind stance | Tst = 0.888·Tc − 0.173 s | cat SN left hind, 0.1–1.0 m/s (right hind c = 0.932 gives ~0.03 s longer stance) |
| Fore stance | Tst = 0.943·Tc − 0.172 s | cat SN left fore, 0.1–1.0 m/s |
| Hind duty | DF = 0.888 − 0.173·f | |
| Fore duty | DF = 0.943 − 0.172·f | |

Overground walking at 0.21–0.72 m/s (n = 425 sequences) [M, GalvezLopez2011]:
- f = 1.898·v^0.628
- swing = 0.183·v^−0.391 s
- stride = 0.258 + 0.296·v m

| v (m/s) | Tc (s) | f (Hz) | Stride (m) | Hind DF | Fore DF | Hind swing (s) |
|---|---|---|---|---|---|---|
| 0.3 | 1.10 | 0.91 | 0.33 | 0.74 | 0.78 | 0.29 |
| 0.5 | 0.82 | 1.22 | 0.41 | 0.68 | 0.73 | 0.26 |
| 0.6 | 0.73 | 1.37 | 0.44 | 0.65 | 0.71 | 0.25 |
| 0.8 | 0.62 | 1.61 | 0.50 | 0.62 | 0.66 | 0.24 |
| 1.0 | 0.54 | 1.85 | 0.54 | 0.57 | 0.62 | 0.23 |
| 1.5 | 0.43 | 2.35 | 0.64 | 0.49 | 0.54 | 0.22 |
| 2.0 | 0.36 | 2.8 | 0.72 | 0.42 | 0.46 | 0.21 |

The stance regressions were fitted up to 1 m/s, so the rows above that are extrapolated [D].

Point measurements agree with the table:
- 0.61–0.63 m/s: stride 0.45–0.49 m, fore stance 0.46–0.48 s, swing 0.33–0.40 s [M, Verdugo2013].
- 0.58 m/s: cycle 0.79 s, hind stance 60.6% [M, Maas2010].
- Overground forelimb: cycle 0.69 ± 0.09 s, DF 0.64 [M, Rahmati2024].

Treadmill walking gives longer stance and shorter strides than overground walking, so prefer the overground values.

### 4.2 Walk (lateral sequence)

- **Speed:** 0.2–1.1 m/s; cats choose 0.5–0.8 m/s.
- **Duty factor:** 0.55–0.75 at **0.6 m/s** (where walk duty checks apply; fore 0.03–0.06 above hind). Across the full walk range, Halbertsma's cat SN law gives hind/fore 0.764/0.820 at 0.2 m/s, 0.651/0.707 at 0.6 m/s, and 0.549/0.606 at 1.1 m/s (10% extrapolation past its 1.0 m/s fit).
- **Footfalls:** LH 0 → **LF 0.20** (0.17–0.25) → RH 0.50 → RF 0.70 [D from GalvezLopez2011: pair lag 80 ± 5%, fore pair 49.5 ± 3.3%, hind pair 51.1 ± 6.4%].
- **Support pattern:** 3-2-3-2. The slowest walks go 4-3-2-3 [M, AfeltKasicki1975].
- **Hind vs fore swing:** in slow walks (cycle above 550 ms) the hind swing is longer than the fore swing [M, AfeltKasicki1975]:
  - fore swing ≈ 0.2·stance + 160 ms;
  - hind swing ≈ 0.4·stance + 120 ms.
- **Paw placement:**
  - The paw lands 10 cm ahead of the hip and lifts off 15 cm behind it [M, Maas2010].
  - Step width (lateral distance between left and right prints) is 3.2–3.5 cm fore and 2.5–2.8 cm hind [M].
  - The hind print lands +6.8 ± 7.3% of a stride ahead of the fore print, about 2–3 cm [M, GalvezLopez2011].
- **Vertical motion:**
  - Hindquarters 10–20 mm peak-to-peak, withers 22–29 mm, two cycles per stride [M, Halbertsma1983, Zubair2016].
  - Lateral sway: 5–10 mm [E].
- **Head** [M, Zubair2016]:
  - 15 mm vertical, 10 mm lateral, 3° pitch and 1.5–3° roll peak-to-peak; yaw is negligible.
  - The vertical peak lags the shoulder peak by 20–90° of phase. The head pitches nose-up at the end of fore swing.
- **Spine:** 0–4° peak-to-peak [M qualitative, English1980].
- **Ground forces:**
  - Peak vertical force is 48–58% of body weight for the fore limbs and 38–43% for the hind limbs.
  - The fore peak comes at 58% of stance, the hind peak at 39–48%.
  - The forelimb brakes, the hindlimb propels [M].

**Joint-angle curves, walk at about 0.6 m/s** [E template]. These are included angles at 10% steps of each limb's own stride, starting at its paw contact.
- The curves are synthesised to pass through the measured anchors and excursions, and are not digitised from a single paper.
- Measured anchors:
  - contact and mid-stance values [DayJayne2007];
  - shoulder and elbow extremes [Rahmati2024];
  - knee yield of 12° [Maas2010];
  - excursions: hip 38–54°, knee 25–36°, ankle 31–48°, MTP 68–86° [Frigon2017ladder].
- Stance ends at about 62% for the hind limbs and about 65% for the fore limbs.

| % | Hip | Stifle | Hock | MTP | Shoulder | Elbow | Carpus |
|---|---|---|---|---|---|---|---|
| 0 | 100 | 130 | 118 | 140 | 122 | 112 | 184 |
| 10 | 104 | 119 | 110 | 125 | 118 | 105 | 188 |
| 20 | 109 | 116 | 109 | 112 | 114 | 106 | 186 |
| 30 | 115 | 118 | 114 | 118 | 110 | 108 | 182 |
| 40 | 121 | 123 | 124 | 150 | 106 | 110 | 180 |
| 50 | 127 | 129 | 135 | 210 | 101 | 108 | 176 |
| 60 | 133 | 132 | 140 | 260 | 96 | 100 | 160 |
| 70 | 120 | 98 | 100 | 200 | 88 | 80 | 130 |
| 80 | 103 | 96 | 96 | 160 | 95 | 90 | 140 |
| 90 | 96 | 115 | 110 | 145 | 115 | 108 | 170 |
| 100 | 100 | 130 | 118 | 140 | 122 | 112 | 184 |

Notes on the table:
- The elbow column uses Rahmati's convention, with a range of 78–114°. DayJayne's joint-centre convention reads about 15° higher in stance.
- The table's knee swing minimum of about 96° falls between the 25–36° treadmill excursion and the larger overground excursions (one informal source gives 67–108°).
- Before using these curves as keyframes, digitise Goslow1973 Fig. 3 or Harnie2022 Fig. 3 to confirm them.

**Joint timing (Philippson phases F, E1, E2, E3)** [M, Halbertsma1983]:
- The knee and ankle begin E1 (extension in late swing) 13–130 ms apart.
- E2 is the yield after contact; E3 is the push-off.
- Ankle flexion follows knee flexion by about 20 ms at lift-off.
- The knee and ankle move as a unit; the hip runs out of phase with them in early swing.
- The toe's touchdown position, relative to the hip, stays nearly constant across speeds. Lift-off moves further back as speed rises.

### 4.3 Crouched walk and stalk

**Laboratory crouched walk** [M, Trank1996; treadmill at 0.5–0.6 m/s under a 17–20 cm ceiling]:
- Hip height falls 30%, from 23 to 16 cm. The trunk stays horizontal and the head sits in line with the back.
- **Cycle time is unchanged** (766 ± 30 ms) and **duty factor is 0.70**, the same as in the normal walk.
- **Knee and ankle are 41–45° more flexed throughout stance.**
- Hip and MTP start more flexed at contact but reach about normal extension by lift-off.
- The paw lands **less far forward** of the hip, so the stride is not longer.
- In swing, the turn from flexion to extension comes later, and peak flexion is larger.

**Stalk, from field behaviour** [E]:
- Speed 0.05–0.3 m/s, cycle 1.5–3 s, duty factor 0.8–0.9.
- The cat freezes with a paw held mid-swing.
- The head is low, level and locked on the target; the shoulder blades stand above the back line.
- The tail is low with the tip twitching.
- The hind paw lands in the fore print (near-direct register). Overground, the hind paw lands +2–3 cm ahead of the fore print; on narrow supports it lands behind [M, GalvezLopez2011]. The "direct register" claim itself comes from tracking guides.

**Narrow supports** [M, GalvezLopez2011]: cats slow to 0.42 m/s, keep swing time constant (0.2 s), and crouch to reduce sway.

### 4.4 Pace

Cats pace mainly on treadmills, below 1.0–1.4 m/s; they rarely pace overground [M, BlaszczykLoeb1993, vanderMeche1976]. The phases are LH 0, LF 0.0–0.1, RH 0.5, RF 0.5–0.6, with a duty factor of 0.55–0.65. Catsim does not need a pace, except as variety at slow walks.

### 4.5 Trot

- **Speed:** 1.0–2.2 m/s. Below about 1.0–1.1 m/s it is indistinguishable from a walk [M, AfeltKasicki1975].
- **Timing:**
  - 2.2–2.9 Hz.
  - Swing: fore 200–240 ms, hind 180–250 ms. Stance: 130–230 ms.
  - Duty factor **0.34–0.56** [D, AfeltKasicki1975], recomputed from stance 130–230 ms and swing 180–250 ms (`130/380 = 0.342` to `230/410 = 0.561`). At 1.5 m/s, extrapolating Halbertsma's 0.1–1.0 m/s SN stance law gives about 0.49 hind and 0.54 fore [D].
- **Footfalls:** diagonal pairs are near-synchronous; the fore paw of a pair may trail by 0–5%. Phases: LH 0, RF 0.02, RH 0.5, LF 0.52.
- **Support:** 2-1-0-1 or 2-0-2-0, with a short float in fast trots.
- **Stride:** about 0.64 m at 1.5 m/s and 0.72 m at 2 m/s [D].
- **Vertical motion:** hindquarters 10–20 mm, two cycles per stride [M].
- **Knee at lift-off:** 128–133° [M].
- **Spine:** effectively rigid.

### 4.6 Half-bound

- **Speed:** 1.8–3.5 m/s. Used to accelerate from rest and for short dashes [M qualitative].
- **Footfalls:**
  - Hind limbs land **together** (0–3% apart).
  - The fore limbs land **about 25% apart** [E, unverified secondary summary of Wetzel1977; Norgren/Eisenstein 1977 not read]: LH 0, RH 0–0.03, LF about 0.5, RF about 0.75.
- **Duty factor:** 0.25–0.4 [E, unverified secondary summary of Wetzel1977; primary not read].
- **Spine:** one epaxial burst per stride. The lumbar spine flexes in the gathered phase and extends at hind push-off [M, English1980].

### 4.7 Gallop (rotary; transverse at lead changes)

- **Speed and timing:**
  - 2.5–6 m/s on a treadmill [M, vanderMeche1976]; the transition from trot is at 1.8–3.5 m/s, typically about 2.5.
  - Cycle 0.25–0.40 s (2.5–4 Hz); Halbertsma Table 4 measured **308 ms** (cat FR, 7 strides, belt ≤ 3.0 m/s, speed unknown; regular gallops at different speeds could not be recorded).
  - Stride about 1.0–1.4 m at 4 m/s [D].
  - Duty factor **0.29–0.44** at **2.0–2.6 m/s** [D, AfeltKasicki1975], recomputed from stance 120–140 ms and swing 180–300 ms at ~8 km/h (~2.2 m/s, 1–2 springing strides: `120/420 = 0.286` to `140/320 = 0.438`). No read primary covers higher speeds (with van der Meché's 250–400 ms period the ratio would be 0.30–0.56).
  - The widely repeated 13 m/s top speed is **unverified** [E].
- **Rotary footfalls:** LH 0, RH 0.11, RF 0.50, LF 0.75. **The hind paws are about 11% apart and the fore paws about 25% apart** [E, unverified secondary summary of Wetzel1977; Norgren/Eisenstein 1977 not read]. Rotary is the most common gallop [M, vanderMeche1976].
- **Transverse footfalls:** LH 0, RH 0.11, LF 0.5, RF 0.75 [E, unverified secondary summary of Wetzel1977; primary not read]. Rotary is the cat's usual gallop.
- **Primary gallop sources audit:** All five primary gallop references remain **[not read]** (paywalled): Norgren, Seelhorst & Wetzel 1977 (*Behav Biol* 21, doi:10.1016/S0091-6773(77)92279-9), Eisenstein, Postillion, Norgren & Wetzel 1977 (*Behav Biol* 21, doi:10.1016/S0091-6773(77)92295-7), Wetzel & Stuart 1976, Goslow et al. 1973, and Hildebrand. No primary numbers were extracted from them; secondary phase values carry `[E]`.
- **Lead and trailing limbs:**
  - The leading limb has a longer flexion phase and a shorter extension phase.
  - The leading forelimb lifts the rib cage, so the trailing forelimb retracts further back.
- **Flexion durations:** scapula 152 ms, elbow 109, hip 110, knee 71 [M, Halbertsma1983].
- **Vertical motion:** the hindquarters move **about 60 mm**, three times as much as at a walk or trot, once per stride [M].
- **Spine:**
  - The lumbar spine "contributes substantially to step length" [M, English1980].
  - The total sagittal excursion between pelvis and chest is about 20–40° [E].
  - One epaxial burst of about 200 ms per stride.
- **Breathing:** locked 1:1 to the stride.
- **Ground forces:** about 150–250% of body weight per hind limb [E].

**Joint angles in trot and gallop.** No accessible source tabulates them.
- In the trot, joint excursions are similar to the walk; only the timings compress [M, Wisleder1990].
- In the gallop, hip excursion in swing *decreases* and knee range *increases* compared with the trot [M, Wisleder1990, Smith1993].

**Gallop key poses** [E]:
- **Gathered phase:** spine flexed; hind paws land ahead of where the fore paws lifted.
- **Extended phase:** spine extended; fore limbs reach about 40° in front of vertical and hind limbs about 50° behind.

---

## 5. Jumps and landings

### 5.1 Take-off

- **Take-off velocity: 3.43 ± 0.33 m/s** (range 2.86–4.11), from 18 cats at maximal effort [M, HarrisSteudel2002 raw data].
  - That raises the centre of mass **0.61 m** on average (0.42–0.86 m).
  - Take-off velocity is predicted by hindlimb length (longer is faster) and fat fraction (fatter is slower).
  - A reachable ledge is about 1.2–1.5 m, counting centre-of-mass height and the fore limbs hooking over the edge [E].
- **Launch** [M, Zajac1981]:
  - The launch phase lasts about **150 ms** and has a stereotyped force profile. The preparatory crouch before it varies.
  - Mean acceleration is about 23 m/s², or about 3.3 body weights; the peak is likely 5–6 body weights [D].
  - Power is about 50 W/kg on average [D].
- **Sequence** [M, Zajac1981, Zajac1993]:
  - Hip, then knee, then ankle.
  - Proximal extensors activate first. Single-joint extensors reach maximum after heel-off.
  - The two hind limbs push together.
  - The fore limbs leave first, and the trunk pitches nose-up.
- **Joint angles** [E, secondary summary]:
  - Crouch: hip ≈ 90°, knee ≈ 45°, ankle ≈ 80°.
  - Launch: hip ≈ 175°, knee ≈ 160°.
  - The ankle dips about 20° early in the launch, then extends.
- **Take-off angle** [E]: 70–85° for a high ledge, 30–45° for a long jump.
- **Before jumping** [E unless marked]:
  - The cat fixes its gaze on the target. The head moves before the eyes: the eyes start 45–58 ms after the head, and the head supplies about 78% of the gaze shift [M, Ruhland2013].
  - Small vertical and lateral head bobs are consistent with judging depth by motion parallax. This rests on mouse data plus footage.
  - Before a pounce, the hind paws tread alternately and the rump sways for 0.5–2 s. No controlled study exists. Sources suggest it improves traction and primes the muscles.
  - A considered crouch takes 0.2–1.5 s.

### 5.2 Landing

- **Contact order** [M, Wu2019]: fore paws first at drop heights up to 1.8 m. The gap to the hind paws is 60 ms at 1.0 m, 30 at 1.2, 23 at 1.6 and 17 at 1.8. At 2.0 m the hind paws can land first.
- **Cushioning time:** the fore limbs take a constant **47 ms**; the hind limbs take 34 → 59 ms as height rises.
- **Peak vertical force per limb, % body weight** [M, Wang2019]:

| Drop height | Fore | Hind |
|---|---|---|
| 30 cm | 76 | 61 |
| 50 cm | 100 | 83 |
| 70 cm | 112 | 101 |
| 90 cm | 138 | 119 |

- **Joint excursion during landing** [M, Wu2019]:

| Drop height | Elbow | Wrist | Knee | Ankle |
|---|---|---|---|---|
| 1.0 m | 68° | 50° | 37° | 31° |
| 2.0 m | 98° | 46° | 120° | 71° |

- **Energy absorbed:** the elbow takes 7.8–11.4 J/kg, the largest share of any joint. The hindlimb share of total energy rises from 8% at 1 m to 47% at 2 m.
- **Paw angle at contact:** fore paw 52° to the ground at 1 m, 36° at 2 m.
- **Back:** the spine flexes and stores energy elastically [M qualitative, Zhang2014].
- **Muscle timing:** extensors activate before contact. In ordinary stepping they start about 50–80 ms before contact [M]. The ankle stretch reflex arrives 16–19 ms after contact [D, Prochazka1977].
- **Style:** a landing with little horizontal speed is stuck in place; a fast one runs straight into the next stride. Cats do not shoulder-roll like parkour runners.

### 5.3 Righting reflex

- **Sequence** [M, KaneScher1969, Jusufi2011]:
  1. The head turns first, guided by the vestibular system.
  2. The front half rotates with the fore limbs tucked and the hind limbs extended. The front turns up to about 90° while the rear turns back about 10°.
  3. The pattern swaps and the rear half rotates.
  4. The back arches and the limbs reach for the ground, fore limbs a little ahead.
- **Timing** [M, Higurashi2026, via press coverage]:
  - Drops from 1 m landed in 324–342 ms.
  - The **front half finished rotating 72–94 ms before the rear half**. The thoracic spine has about 3× the range of the lumbar spine and is about a third less stiff.
  - So righting completes within about 0.25–0.3 s [D].
- **Minimum height:** quoted as 0.3 m, but unverified [E].
- **The tail is not needed:** tailless and tailed cats right equally well.
- **High falls:** above about 5 storeys the cat spreads its limbs horizontally like a parachute [Whitney & Mehlhaff 1987; Vnuk 2004]. 90–96.5% of the cats brought in for treatment survived.

---

## 6. Turning and banking

- **Lean:** tan θ = v²/(r·g) = v·ω/g, capped near 45° by friction (μ ≈ 1) [D, physics].
  - Fast animals slow down before tight turns. A cheetah's combined fore–aft and lateral force stays about constant [M, WilsonJW2013].
  - Peak limb force rises by more than 50% in bends [M, UsherwoodWilson2005].
- **Spine:** lateral flexion is under 5° per joint [M, MacphersonYe1998]. The visible "C" of a cat's turn comes from three things:
  - mid-thoracic torsion (T4–T11);
  - the outside scapula protracting and the inside one retracting;
  - the neck yawing at the cervicothoracic and atlanto-occipital junctions.
- **Head leads:**
  - Head yaw leads trunk yaw by about 0.05–0.2 s [E, transferred from human data and footage].
  - The eyes lead the head [M, Ruhland2013 timing].
  - The head turns to the new heading **before** the first paw plants for the turn.
- **Tail:**
  - It counter-swings to the outside of the turn and against roll [M qualitative, Walker1998].
  - Cheetah tail flicks reach about 17 rad/s [M, Patel2016]; a domestic cat's are smaller, about 5–10 rad/s [E].

---

## 7. What makes motion read as "cat", and common game-cat mistakes

**Tells to get right:**

1. **Silent placement.**
   - The paw decelerates and drops nearly vertically for the last 1–2 cm.
   - Zero slip in stance.
   - The hind paw lands in or just ahead of the fore print.
   - The prints fall almost in one line, 2.5–3.5 cm wide.
2. **A steady head.**
   - 15 mm and 3° per stride, which is *less* than the withers.
   - Nose 10–30° down, gaze 0.75 m ahead.
   - The head leads every turn and jump.
3. **Shoulder blades that roll.**
   - The blades stand above the spine line (23% of their length above it).
   - They rise relative to the spine at mid-stance (the trunk sinks between them).
   - They sweep about 30° per stride.
   - In the stalk they point up like fins.
4. **A long, slow stride.**
   - At 0.6 m/s: 0.44 m at 1.37 Hz, with a quarter-second swing.
   - Hurried cadence reads as a small dog.
5. **A Z-shaped crouched limb.**
   - The humerus slopes 45° back, the tibia 51° back.
   - The knee sits forward under the belly.
   - The hock is high (7 cm) with a near-vertical metatarsus.
6. **A quiet spine at walk and trot; a huge spine wave in the half-bound and gallop.**
   - About 6 cm of hindquarter rise and fall.
   - The rear limbs land in front of the fore paws' lift-off points.
7. **The tail.**
   - Up and curved at a relaxed walk.
   - Horizontal and following the spine wave at a run.
   - Low and still with a twitching tip in the stalk.
   - A lagging counter-swing in turns and on beams.
8. **The neck.** The neck is a vertical post with the head cantilevered forward, not a horizontal giraffe neck.

**Common mistakes in game cats:**

- Strides too short and cadence too high (the "scurrying" look).
- A gallop in which the spine stays stiff.
- A walk in which the spine pumps.
- Legs that are columnar (straight under the body).
- Hind paws planted wide apart.
- Paws that slide during stance.
- A head that bobs with the body.
- Shoulder blades glued to the ribcage.
- Floaty, low-gravity jumps.
- Hind paws landing first from small drops.
- Shoulder rolls after a landing.
- A metronomic tail that ignores body motion.

---

## 8. Measurable checks (all in `cat-reference.json` → `checks`)

Each check gives a metric, a target range and a source. "Measure" means sampling the posed skeleton over one settled stride (the catsim capture scenes already settle each gait).

| Group | Checks | Target ranges |
|---|---|---|
| Bones | radius/humerus; tibia/femur; hind/fore limb; humerus/(shoulder–hip); femur/(shoulder–hip) | 0.90–1.0; 1.0–1.10; 1.30–1.45; 0.27–0.33; 0.29–0.35 |
| Stance heights | withers; hip joint; shoulder joint | 0.234–0.285 m; 0.22–0.25 m; 0.17–0.20 m |
| Stance angles | elbow; carpus; stifle; hock; humerus from vertical; femur from vertical; scapular tilt | 120–135°; 170–195°; 108–130°; 108–122°; −50 to −35°; +5 to +25°; 15–30° |
| Range of motion | any sampled joint outside Jaeger's ranges | 0 violations |
| Walk at 0.6 m/s | stride; frequency; swing; hind duty; fore − hind duty; LF phase; RH phase; step width; register | 0.40–0.49 m; 1.2–1.6 Hz; 0.20–0.40 s; 0.55–0.70; 0 to +0.08; 0.15–0.27; 0.45–0.55; 2–5 cm; −0.05 to +0.15 stride |
| All gaits | foot slip in stance; paw clearance at walk | ≤ 3 mm; 1–4 cm [E] |
| Bob and head (walk) | pelvis peak-to-peak; withers peak-to-peak; head vertical; head pitch; spine pitch | 8–25 mm; 15–30 mm; 5–20 mm; 1–5°; 0–5° |
| Transitions | walk → trot; trot → gallop | 0.9–1.2 m/s; 1.8–3.5 m/s |
| Trot | duty at 1.5 m/s; diagonal sync; frequency | 0.38–0.55; ≤ 0.06; 2.2–2.9 Hz |
| Gallop | frequency; duty (2.0–2.6 m/s); hind separation; fore separation; half-bound hind separation; pelvis bob; spine excursion | 2.5–4 Hz; 0.29–0.44 (2.0–2.6 m/s); 0.06–0.16 [E]; 0.18–0.30 [E]; 0–0.04 [E]; 40–80 mm; 20–45° [E] |
| Crouch / stalk | hip-height ratio; stride scale; stalk speed | 0.5–0.75; 0.85–1.05; 0.05–0.3 m/s [E] |
| Jump | take-off speed; launch duration; flight acceleration | 2.9–4.1 m/s; 0.10–0.20 s; 9.3–10.3 m/s² |
| Landing | fore before hind; fore cushioning time | 15–80 ms; 35–60 ms |
| Righting | front before rear; total | 60–100 ms; 0.20–0.33 s |
| Turning | lean error against atan(vω/g); lateral bend per spine joint | ≤ 5°; ≤ 5° |
| Muscle model (NOT_SCORED) | soleus Vmax; MG Vmax; tendon strain at F0; ankle extensor peak torque; soleus best ankle angle [E]; stretch-shorten tendon return [E] | 4.3–5.3 L0/s; 11.5–14.1 L0/s; 3–4.5%; 2.07–3.10 N·m; 60–105°; 0.9–1.01 |

---

## 9. catsim compared with the reference

I read the following files at catsim HEAD 66b89ed:
- `src/cat/skeleton.rs`, `src/pose/gait.rs`, `src/pose/tail.rs`, `src/pose/air.rs`
- `assets/tuning/{gait,run,jump,landing,landing_pose,air_pose,tail}.ron`
- `docs/design/cat-motion.md`

Rest positions were computed by chaining `BONES` offsets; all rest rotations are zero on the legs. Gait numbers come from `GaitTuning` at the default tuning.

### 9.1 Bone by bone

catsim places a bone's entity at its proximal joint, so a segment's length is the distance to its child's joint.

| Segment (catsim from → to) | catsim | Reference | Error |
|---|---|---|---|
| Scapula (`scapula_l` → `humerus_l`) | 8.6 cm | 7.1 (5.8–7.4) | **+21%, too long** |
| Humerus (`humerus_l` → `radius_l`) | 8.1 cm | 9.5 (8.8–10.4) | **−15%** |
| Radius (`radius_l` → `front_paw_l`) | 7.1 cm | 9.2 (8.2–10.1) | **−23%, the worst** |
| Carpus to toe contact (`front_paw_l` → `front_toes_l`) | 3.3 cm | 3.3 metacarpus + 3.4 digits | Digits missing (see note) |
| Femur (`femur_l` → `tibia_l`) | 8.6 cm | 10.0 (9.3–11.5) | **−14%** |
| Tibia (`tibia_l` → `tarsus_l`) | 10.0 cm | 10.8 (9.9–11.4) | −7% |
| Tarsus + metatarsus (`tarsus_l` → `hind_paw_l`) | 6.2 cm | 6.7 (6.0–7.3) | −8%, within range |
| Hind digits (`hind_paw_l` → `hind_toes_l`) | 2.5 cm | 3.1 (2.9–3.5) | −19% |
| Brachial index | **0.88** | 0.92–0.97 | Forearm too short |
| Crural index | **1.16** | 1.03–1.09 | Femur too short for the tibia |
| Hind/fore limb length (no girdles) | **1.48** | 1.30–1.45 | Forelimb too short |
| Shoulder joint to hip joint | 29 cm | 32 (31–33) | −9% |
| Head joint to nose | 7.3 cm | skull 8.9 | −18% |
| Neck (`neck_1` → `head`) | 7.5 cm, rising 53° from horizontal | 7–9 cm, column near vertical | Length OK; the neck is too horizontal |
| Tail | 8 × 3.5 = 28 cm | 25–30 cm (20–24 vertebrae) | OK |

Note on the carpus-to-toe segment: the reference is fine only if `front_toes_l` is taken as the contact point under the pads rather than the toe tip.

**Standing posture, from rest positions:**

| Measure | catsim | Reference | Comment |
|---|---|---|---|
| Withers (`scapula_l` y) | 25.0 cm | 26.0 (23.4–28.5) | OK, but reached through a long, vertical scapula on short limbs |
| Shoulder joint | 17.0 cm | 18–19.6 | Slightly low |
| Elbow | 10.0 cm | 12.9 | **3 cm low** (short humerus) |
| **Hip joint (`femur_l` y)** | **20.0 cm** | **23.6 (22–25)** | **3.6 cm low.** The pelvis root is at 22 cm, but the femur joint hangs 2 cm below it |
| Stifle | 13.0 cm | 13.8 | |
| Hock | 7.0 cm | 7.0 | OK |
| Humerus from vertical | **−30°** | **−45 ± 2°** | Too upright; the elbow sits too far forward under the shoulder |
| Radius from vertical | +8° | +8° | OK |
| Femur from vertical | **+35.5°** | **+13 ± 2°** | **Knee thrust far forward**, a frog-leg crouch |
| Tibia from vertical | −53° | −51° | OK |
| Metatarsus from vertical | +19° | +13° | OK |
| Elbow angle | **142°** | **127 ± 2°** | 15° too open |
| Stifle angle | **91°** | **115 ± 3°** | **24° too flexed**, which is the femur-angle error |
| Hock angle | 108° | 114 ± 3° | OK-ish |
| Carpus → contact segment angle | 139° | carpus 176° + MCP 107° | The fore "paw" is one bent segment |
| Scapular spine tilt | 21° from vertical | 20° | OK |

Further problems with the rest pose:
- The fore paws (contact z −0.125) sit 26 cm ahead of the hind paws (z +0.145), against 25–30 cm measured. That is OK.
- The **trunk spans only 29 cm** between the joints, so with the shorter forearm the cat reads as stubby-limbed in front.
- The backbone in `BONES` is a single dorsal arch peaking at `spine_3`/`spine_4`. The measured stance curvature is a flat-to-slight lumbar dorsiflexion with a ventroflexed thoracolumbar junction, then a cervicothoracic rise.
- **No spine torsion joint exists.** Bends go into yaw on 6 bones, up to 40° in total, which is **6.7° per joint**. The measured lateral limit is under 5° per joint, and real cats carry the visible bend as T4–T11 torsion.

**Fixes** [D, rig lengths from § 1.3]:
- Lengthen humerus to 9.5, radius to 9.2, femur to 10.0 and tibia to 10.8 cm. Shorten the scapula to 7.1 cm.
- Raise the hip joint to about 23.5 cm.
- Pose the femur at +13° and the humerus at −45° from vertical.
- Add a separate fore-digit segment of about 3.4 cm, MCP at 107°.
- `cat_proportions` in `skeleton.rs` should assert the ratio checks of § 8, not only the totals.

### 9.2 Gait by gait

Values are computed from catsim's `stride_length`, `stride_frequency` and `duty` at the default `gait.ron`. The formulas are:
- stride λ = 2.3·0.25·Fr^0.3;
- swing fixed at 0.18 s;
- duty clamped to 0.25–0.85.

| Gait / speed | catsim | Reference | Error |
|---|---|---|---|
| Walk 0.594 m/s (scene) | stride **0.32 m**, **1.85 Hz**, duty 0.67, swing **0.18 s** | stride 0.44 m (0.40–0.49), 1.37 Hz (1.2–1.6), hind DF 0.65 / fore 0.71, swing 0.22–0.35 s | **Stride 27% short and cadence 35% fast. Swing too short.** Alexander's cross-mammal formula underpredicts for cats; use Halbertsma's L = 0.54·v^0.41 |
| Walk 0.9 m/s | 0.41 m, 2.18 Hz, duty 0.61 | 0.52 m, 1.73 Hz, hind 0.59 / fore 0.64 | Stride 21% short |
| Walk, fore vs hind duty | identical | fore 0.03–0.06 higher | Missing |
| Walk footfalls | LH 0, LF **0.25**, RH 0.5, RF 0.75 | LF 0.20 (0.17–0.25), RF 0.70 | Edge of range; use 0.20 |
| Walk spine flex | ±5° pitch, once per stride (10° p-p) | 0–4° p-p, unpatterned | **Too much; drop to about ±1°.** It reads as a pumping back |
| Walk bob | 0.6 cm amplitude (1.2 cm p-p), 2× per stride, applied to the pelvis root (so the whole body) | hindquarters 1–2 cm p-p, withers 2.2–2.9 cm p-p, head 1.5 cm | Amplitude OK at the hips. Shoulders need their own larger bob (scapula sling), and the head must move less than the withers |
| Walk drop | body 4 cm lower than standing | stance hip height ≈ walking hip height (22.2 cm contact, 21.5 min) | A 4 cm crouch to let short legs reach is a symptom of the short limbs. With the reference lengths it should be ≤ 1 cm |
| Trot 1.5 m/s | 0.56 m, 2.68 Hz, duty 0.52 | 0.64 m, 2.35 Hz, duty 0.49 / 0.54 | Stride 12% short; duty OK |
| Trot scene speed | 2.5 m/s | trot 1.0–2.2 m/s; 2.5 m/s is gallop territory | Scene speed sits past the trot range. `run.ron` puts trot→gallop at 2.55, inside the 1.8–3.5 measured range, but 2.5 is a fast trot |
| Trot footfalls | LH 0, LF 0.5, RH 0.5, RF 1.0 (≡ 0) | OK | OK |
| Half-bound footfalls | LH 0, RH 0.04, LF 0.50, **RF 0.62** | hind 0–0.03 apart, **fore ≈ 0.25 apart** (LF 0.5, RF 0.75) | Fore pair too close: 0.12 vs 0.25 |
| Rotary gallop footfalls | LH 0, RH 0.08, RF 0.50, **LF 0.58** | RH 0.11, RF 0.5, **LF 0.75** | **Fore separation 0.08 vs 0.25**; fores land almost as a pair |
| Gallop 5 m/s (scene) | 1.15 m, **4.33 Hz**, duty **0.25** (at the clamp), stance 58 ms | 2.5–4 Hz (cycle 0.25–0.40 s), duty 0.29–0.44 at 2.0–2.6 m/s (no read primary at 5 m/s), stride about 1.2–1.6 m at 5 m/s | Cadence above the measured ceiling; stride too short; duty outside sourced speed span |
| Gallop spine | ±25° (50° p-p) | 20–40° p-p [E] | On the high side; ±12–18° is safer |
| Gallop bob | 2 cm amplitude (4 cm p-p) | 6 cm p-p | Too small by about 1/3 |
| Prowl 0.6 m/s (scene) | stride ×**1.3** (0.42 m), 1.43 Hz, duty 0.80, swing **0.14 s**, height ×0.56 | lab crouch: stride ×1.0, duty 0.70, cycle unchanged. Stalk: 0.05–0.3 m/s, duty 0.8–0.9, swing slow (≥ 0.3 s) | **Wrong direction:** crouched cats take shorter or equal strides. Swing at 0.14 s is a fast flick where a stalk needs a slow, deliberate lift. Scene speed is 2–10× a real stalk |
| Prowl joint posture | body lowered by IK only | knee and ankle 41–45° more flexed, scapulae up, head in line with back | `prowl_scapula_rise_m` 0.02 is OK; check the IK gives the knee/ankle offset |
| Paw lift | walk 3 cm, trot 4.5, gallop 7, prowl 2.5 | walk 1–4 cm [E] | Plausible. The swing arc is a `sin` hump with lift-off and touch-down moving through `smoothstep`, so the final approach is not vertical (see § 3, rule 3) |
| Paw slip | a planted paw slides when more than `max_plant_reach_m` = 0.25 m from neutral | 0 | 25 cm is larger than the leg; this only guards against pops, but measure slip in tests |
| Scapula | rotation only, ±25° (±45° prowl), proportional to the paw's fore–aft offset | 25–35° p-p plus 1–2 cm rise and fall, highest at mid-stance, yielding at contact | **No vertical sling motion, no forward translation.** catsim's ±25° is 50° p-p, which is high |
| Lean | atan(v·ω/g), cap 40° | physics, cap about 45° | OK |
| Lateral bend | 10°/(rad/s), cap 40°, split as yaw over 6 bones | ≤ 5°/joint; torsion at T4–T11 carries the look | Over the per-joint limit; no torsion |
| Head | stays level, yaws `bend` into the turn | 10–30° nose-down, 15 mm/3° residual bob, leads turns by 0.05–0.2 s | Make it lead in time, not just follow `turn_rate` (it is driven by the already-smoothed yaw rate, so it lags) |
| Gait transitions | walk→trot 1.0, trot→gallop 2.55 m/s | 1.0–1.1; 1.8–3.5 | OK |
| Swing model | swing fixed at 0.18 s for all gaits | walk 0.22–0.35 s; trot 0.18–0.25; gallop 0.18–0.30 | Use `swing = 0.11·Tc + 0.173` (Halbertsma) for walk/trot |

### 9.3 Jump, landing, righting and tail

| Item | catsim | Reference | Comment |
|---|---|---|---|
| Max jump height | `max_height_m` 0.86 | centre-of-mass rise 0.61 typical (0.42–0.86) | 0.86 is the single best cat in 18. A typical cat is 0.6 |
| Gravity | rise ×1.6, fall ×2.4, apex ×0.6 | ballistic, 1 g | **The biggest "not a cat" tell in the air.** Real cat arcs are parabolic. Flight time at 3.4 m/s is 0.69 s; catsim's ×1.6–2.4 g makes jumps snappy and short. A design choice for game feel, but it changes the read |
| Charge | 0.45 s | considered crouch 0.2–1.5 s; launch 0.15 s | OK. Make sure hip → knee → ankle extension is staggered over about 150 ms |
| Crouch pose (`air_pose.ron`) | femur +25°, tibia −56°, tarsus +18° offsets | crouch hip ≈ 90°, knee ≈ 45°, ankle ≈ 80° [E] | Check that the resulting included knee angle reaches about 45–60° |
| Landing fore→hind delay | `hind_delay_s` 0.04 | 17–60 ms (1.0–1.8 m drops) | OK |
| Absorb | `absorb_s` 0.05 | fore cushioning 47 ms | OK |
| Compression | 0.2–0.5 of standing height | elbow 68–98° excursion; small drops 15–25% [E] | OK |
| Righting | head 0–0.06, front 0.04–0.14, rear 0.10–0.20 s | front finishes 72–94 ms before rear; total about 0.25–0.3 s | Front-to-rear gap is 60 ms against 72–94; total is slightly fast. Shift rear to 0.12–0.23 |
| Tail | spring chain driven by acceleration, turn and roll; lifted 38° at speed, low in prowl | matches the qualitative evidence | OK. Add a raised "tail-up" curve for a relaxed walk and a tip twitch in the stalk |
| Tail length / segments | 28 cm / 8 | 25–30 cm / 20–24 vertebrae | OK for animation |

### 9.4 Priority fixes, in order

1. **Stride model.** Replace `λ = 2.3·h·Fr^0.3` and the fixed 0.18 s swing with Halbertsma's relations, L = 0.54·v^0.41 and swing = 0.11·Tc + 0.173 s, used up to about 2 m/s. Give fore limbs a higher duty factor than hind limbs.
2. **Limb proportions and stance.** Lengthen the forearm, humerus and femur. Raise the hip to about 23.5 cm. Pose the femur at +13° and the humerus at −45°. Remove the 4–5 cm gait "drop".
3. **Scapula.** Add sling translation: rise relative to the spine through stance, a small drop at contact, and forward travel in swing.
4. **Gallop.** Fore footfalls 0.25 apart (LF 0.75 in the rotary gallop); cadence ≤ 4 Hz; pelvis bob about 6 cm p-p.
5. **Prowl.** Stride ×0.9–1.0, not ×1.3. Slow swing. A slower stalk speed (≤ 0.3 m/s) with mid-swing freezes.
6. **Spine.** Walk/trot pitch to about ±1°. Move bending into thoracic torsion bones and cap lateral bend at about 5° per joint.
7. **Head.** 10–30° nose-down; a residual bob of about 15 mm and 3°; lead turns rather than follow them.
8. **Jump gravity.** Decide deliberately. If the game keeps the multipliers, keep them small during the visible arc and say so in the design doc.

---

## 10. Sources

Short keys match `cat-reference.json` → `sources`, which holds the full citation strings and URLs.

**Skeleton and morphometrics**
- Poradowski D et al. 2024, *Vet Sci* 11:522. Withers height and long bones from radiographs of living cats.
- Day LM, Jayne BC 2007, *J Exp Biol* 210:642. Felid limb proportions and posture during locomotion.
- Rahmati SM et al. 2024/2025, bioRxiv / *J Physiol*, PMC11275737. Forelimb morphology and kinematics.
- Prilutsky BI et al. 2022, *Front Integr Neurosci* 16:810139. Hindlimb segment parameters.
- Macpherson JM, Ye Y 1998, *Exp Brain Res* 119:324. Vertebral column in stance and its range of motion.
- Ramos J et al. 2021, *Vet Sci* 8:161. Skull CT.
- Madrigal-Valverde M et al. 2025, *Animals* 15:2191. Live body measurements.
- Shkorbatova PY et al. 2019, *Anat Rec* 302:1628. Spinal segment lengths.
- Pollard RE et al. 2015, *JFMS* 17:719. Vertebral formula.
- de Souza Junior P et al. 2020, *Anat Rec* 303:1831. Clavicle.
- Higurashi Y et al. 2025/26, *Anat Rec*, doi 10.1002/ar.70165. Thoracic torsion and righting.
- Fischer MS et al. 2002, *J Exp Biol* 205:1315. Small-mammal limb kinematics and the scapula.

**Posture, range of motion, scapula**
- Jaeger GH et al. 2007, *Am J Vet Res* 68:822. Goniometry.
- Lascelles BDX et al. 2012, *BMC Vet Res* 8:10.
- Graf W et al. 1995, *J Anat* 186:55. Head–neck.
- Deliagina TG et al. 2006, *J Physiol* 573:211.
- Stapley PJ, Ting LH, Hulliger M, Macpherson JM 2002, *J Neurosci* 22:5803 (PMC6757909).
- Ting LH, Macpherson JM 2004, *J Neurophysiol* 92:808.
- Boczek-Funcke A et al. 1996, *Eur J Neurosci* 8:261. Scapula, X-ray.
- English AW 1978, *J Morphol* 156:279 and *J Exp Biol* 76:105.
- English AW 1980, *J Morphol* 165:55. Lumbar spine.

**Gait**
- Halbertsma JM 1983, *Acta Physiol Scand Suppl* 521.
- Gálvez-López E et al. 2011, *Zoology* 114:224.
- Verdugo MR et al. 2013, *BMC Vet Res* 9:129.
- Schnabl-Feichter E et al. 2018, *PLoS One* 13:e0208085.
- Maas H et al. 2010, PMC2712217.
- Pressure-treadmill studies: *Front Vet Sci* 2025 (10.3389/fvets.2025.1707477) and Mille et al. 2026, *Front Vet Sci* 13:1816089.
- Zubair HN et al. 2016, *Neuroscience* 332:101. Head movement while walking.
- Rivers TJ et al. 2014, *Neuroscience* 275:477. Gaze while walking.
- Afelt Z, Kasicki S 1975, *Acta Neurobiol Exp* 35:369.
- Blaszczyk J, Loeb GE 1993, *Physiol Behav* 53:501.
- Miller S et al. 1975, *Brain Res* 91:217.
- van der Meché FGA 1976, PhD thesis, Rotterdam.
- Smith JL et al. 1993, *Exp Brain Res* 94:308.
- Wisleder D et al. 1990, *Exp Brain Res* 79:651.
- Wetzel MC et al. 1977, *Behav Biol* 21:66–106 [not read] — Norgren, Seelhorst & Wetzel 1977 (doi:10.1016/S0091-6773(77)92279-9) and Eisenstein, Postillion, Norgren & Wetzel 1977 (doi:10.1016/S0091-6773(77)92295-7).
- Wetzel & Stuart 1976 [not read].
- Hildebrand (asymmetrical gaits) [not read].
- Trank TV et al. 1996, *J Neurophysiol* 76:2316. Crouched walking.
- Kuhtz-Buschbeck JP et al. 1994, *Eur J Neurosci* 6:1187.
- Harnie J et al. 2022, *Front Syst Neurosci* 16:814028.
- Goslow GE et al. 1973, *J Morphol* 141:1.
- Lascelles BDX et al. 2007, *Vet Rec* 160:512.
- Corbee RJ et al. 2014, *Vet J* 202:116.
- Zomlefer MR et al. 1984, *Brain Res* 290:249. Back muscles.
- Prilutsky BI et al. 1996, *J Exp Biol* 199:801 and *J Biomech* 29:391.
- Cheng EJ, Brown IE, Loeb GE 2000, *J Neurosci Methods* 101:117. Virtual Muscle's curves (Table 1).
- Cui L et al. 2008, *J Biomech* 41:1945. Measured architecture and Po of soleus, MG, plantaris and TA.
- Burkholder TJ, Nichols TR 2004, *J Morphol* 261:118. Hindlimb moment arms at stance.
- Millard M et al. 2013, *J Biomech Eng* 135:021005. Activation time constants (human defaults).
- Scott SH, Brown IE, Loeb GE 1996, *J Muscle Res Cell Motil* 17:207. Soleus F0 and L0 (Table 1).
- MacFadden LN 2010, PhD dissertation, University of Utah. Hindlimb muscle architecture (Table 4.2).
- Not read (paywalled or captcha-blocked): Sacks & Roy 1982; Spector et al. 1980; Brown, Scott & Loeb 1996 (part II); Zajac 1989; Rack & Westbury 1969 (abstract only).
- Kaya M et al. 2003, *J Exp Biol* 206:3645.

**Jump, landing, righting, tail**
- Harris MA, Steudel K 2002, *J Exp Biol* 205:3877.
- Zajac FE et al. 1981, *J Exp Biol* 91:73.
- Zajac FE 1993, *J Biomech* 26 Suppl 1:109.
- Wu X et al. 2019, *Appl Bionics Biomech* 3815612.
- Wang M et al. 2019, *PeerJ* 7:e8007.
- Zhang Z et al. 2014, *J Bionic Eng* 11:506.
- Prochazka A et al. 1977, *J Physiol* 272:705.
- McKinley PA et al. 1983, *Exp Brain Res* 49:218.
- Kane TR, Scher MP 1969, *Int J Solids Struct* 5:663.
- Jusufi A et al. 2011, *Integr Comp Biol* 51:937.
- Whitney WO, Mehlhaff CJ 1987, *JAVMA* 191:1399.
- Vnuk D et al. 2004, *JFMS* 6:305.
- Ruhland JL et al. 2013, *JARO* 14:731.
- Walker C et al. 1998, *Behav Brain Res* 91:41.
- Wada N et al. 1994, *J Vet Med Sci* 56:1107.
- Patel A et al. 2016, *Biol Open* 5:1072.
- Usherwood JR, Wilson AM 2005, *Nature* 438:753.
- Wilson JW et al. 2013, *Biol Lett* 9:20130620.
- Cafazzo S, Natoli E 2009, *Behav Processes* 80:60.

**Open gaps.** Closing them would mean digitising figures or getting the paywalled papers:
- absolute hip, knee and ankle curves (Goslow 1973 Fig., Harnie 2022 Fig. 3);
- lumbar degrees in the gallop (English 1980);
- gallop phases (Wetzel 1977 full text);
- scapular cm and degrees (Boczek-Funcke 1996);
- stance angles (Fung & Macpherson 1995);
- metacarpal and metatarsal lengths (VCOT 2021 skeletal reference);
- tail kinematics in gait (none published).
