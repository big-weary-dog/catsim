"""Builds cat-reference.json. Confidence: M measured, D derived from measured, E estimate."""
import json, math, sys

def q(value, lo=None, hi=None, conf="M", src=(), note=None):
    d = {"value": value}
    if lo is not None: d["range"] = [lo, hi]
    d["conf"] = conf; d["src"] = list(src)
    if note: d["note"] = note
    return d

SOURCES = {
 "Poradowski2024": "Poradowski D et al. (2024) Estimation of height at withers based on long bone measurements of living cats. Vet Sci 11:522. https://www.mdpi.com/2306-7381/11/11/522",
 "DayJayne2007": "Day LM, Jayne BC (2007) Interspecific scaling of the morphology and posture of the limbs during the locomotion of cats (Felidae). J Exp Biol 210:642-654. doi:10.1242/jeb.02703",
 "MacphersonYe1998": "Macpherson JM, Ye Y (1998) The cat vertebral column: stance configuration and range of motion. Exp Brain Res 119:324-332. doi:10.1007/s002210050348",
 "Rahmati2024": "Rahmati SM et al. (2024/2025) Role of forelimb morphology in muscle sensorimotor functions during locomotion in the cat. bioRxiv 10.1101/2024.07.11.603106 / J Physiol. https://pmc.ncbi.nlm.nih.gov/articles/PMC11275737",
 "Prilutsky2022": "Prilutsky BI et al. (2022) Emergence of extreme paw accelerations during cat paw shaking. Front Integr Neurosci 16:810139",
 "Jaeger2007": "Jaeger GH, Marcellin-Little DJ, DePuy V, Lascelles BDX (2007) Validity of goniometric joint measurements in cats. Am J Vet Res 68:822-826 (values via Grierson 2012 JFMS 14:23 Table 1, PMC11148919, and Royal Canin Academy table)",
 "Lascelles2012": "Lascelles BDX et al. (2012) Relationship of orthopedic examination, goniometric measurements, and radiographic signs of DJD in cats. BMC Vet Res 8:10. PMC3293090",
 "Ramos2021": "Ramos J et al. (2021) Morphometrical study of the European Shorthair cat skull using CT. Vet Sci 8:161. PMC8402625",
 "MadrigalValverde2025": "Madrigal-Valverde M et al. (2025) Feline testicular biometry and gonadosomatic index. Animals 15:2191",
 "Shkorbatova2019": "Shkorbatova PY et al. (2019) Prediction algorithm of the cat spinal segments lengths and positions in relation to the vertebrae. Anat Rec 302:1628. PMC6561844",
 "Pollard2015": "Pollard RE et al. (2015) Japanese Bobtail: vertebral morphology. J Feline Med Surg 17:719-726",
 "deSouza2020": "de Souza Junior P et al. (2020) Clavicle in carnivorans: a forgotten bone. Anat Rec 303:1831",
 "Graf1995": "Graf W, de Waele C, Vidal PP (1995) Functional anatomy of the head-neck movement system of quadrupedal and bipedal mammals. J Anat 186:55-74",
 "Stapley2002": "Stapley PJ, Ting LH, Hulliger M, Macpherson JM (2002) Automatic postural responses are delayed by pyridoxine-induced somatosensory loss. J Neurosci 22:5803. PMC6757909",
 "Deliagina2006": "Deliagina TG et al. (2006) Interlimb postural coordination in the standing cat. J Physiol 573:211. PMC1779703",
 "TingMacpherson2004": "Ting LH, Macpherson JM (2004) Ratio of shear to load ground-reaction force may underlie the directional tuning of the automatic postural response to rotation and translation. J Neurophysiol 92:808",
 "BoczekFuncke1996": "Boczek-Funcke A, Kuhtz-Buschbeck JP, Illert M (1996) Kinematic analysis of the cat shoulder girdle during treadmill locomotion: an X-ray study. Eur J Neurosci 8:261-272",
 "English1978": "English AW (1978) Functional analysis of the shoulder girdle of cats during locomotion. J Morphol 156:279; and An electromyographic analysis of forelimb muscles during overground stepping in the cat. J Exp Biol 76:105-122",
 "English1980": "English AW (1980) The functions of the lumbar spine during stepping in the cat. J Morphol 165:55-66",
 "Fischer2002": "Fischer MS, Schilling N, Schmidt M, Haarhaus D, Witte H (2002) Basic limb kinematics of small therian mammals. J Exp Biol 205:1315-1338",
 "Halbertsma1983": "Halbertsma JM (1983) The stride cycle of the cat. Acta Physiol Scand Suppl 521:1-75. https://repository.tudelft.nl/file/File_ccd28bb0-3eaa-4fed-b37d-98d758c1aa56",
 "GalvezLopez2011": "Galvez-Lopez E, Maes LD, Abourachid A (2011) The search for stability on narrow supports: an experimental study in cats and dogs. Zoology 114:224-232",
 "Verdugo2013": "Verdugo MR et al. (2013) Kinetic and temporospatial parameters in male and female cats walking over a pressure sensing walkway. BMC Vet Res 9:129. PMC3701551",
 "SchnablFeichter2018": "Schnabl-Feichter E et al. (2018) Comparison of ground reaction force measurements in a population of Domestic Shorthair and Maine Coon cats. PLoS One 13:e0208085",
 "Maas2010": "Maas H et al. (2010) feline medial gastrocnemius length and EMG during overground walking, Exp Brain Res. PMC2712217",
 "TreadmillPressure2025": "Pressure-sensitive treadmill gait analysis in healthy cats, Front Vet Sci 2025 (10.3389/fvets.2025.1707477) and Mille MA et al. 2026 Front Vet Sci 13:1816089",
 "Zubair2016": "Zubair HN, Beloozerova IN, Sun H, Marlinski V (2016) Head movement during walking in the cat. Neuroscience 332:101. PMC4986613",
 "AfeltKasicki1975": "Afelt Z, Kasicki S (1975) Limb coordinations during locomotion in cats and dogs. Acta Neurobiol Exp 35:369-378",
 "BlaszczykLoeb1993": "Blaszczyk J, Loeb GE (1993) Why cats pace on the treadmill. Physiol Behav 53:501-507",
 "Miller1975": "Miller S, van der Burg J, van der Meche F (1975) Coordination of movements of the hindlimbs and forelimbs in different forms of locomotion in normal and decerebrate cats. Brain Res 91:217-237",
 "vanderMeche1976": "van der Meche FGA (1976) Locomotion in the cat: a behavioural and neurophysiological study of interlimb coordination. PhD thesis, Erasmus University Rotterdam. https://repub.eur.nl/pub/26836/",
 "Smith1993": "Smith JL, Chung SH, Zernicke RF (1993) Gait-related motor patterns and hindlimb kinetics for the cat trot and gallop. Exp Brain Res 94:308-322",
 "Wisleder1990": "Wisleder D, Zernicke RF, Smith JL (1990) Speed-related changes in hindlimb intersegmental dynamics during the swing phase of cat locomotion. Exp Brain Res 79:651-660",
 "Wetzel1977": "Wetzel MC et al. (1977) Kinematics of treadmill galloping by cats. Behav Biol 21:66-106 [not read; paywalled] — primary series is Norgren1977 and Eisenstein1977; phase values here come from an unverified secondary summary (tagged [E])",
 "Norgren1977": "Norgren, Seelhorst & Wetzel (1977) Behav Biol 21, doi:10.1016/S0091-6773(77)92279-9 [not read; paywalled]",
 "Eisenstein1977": "Eisenstein, Postillion, Norgren & Wetzel (1977) Behav Biol 21, doi:10.1016/S0091-6773(77)92295-7 [not read; paywalled]",
 "WetzelStuart1976": "Wetzel & Stuart (1976) [not read; paywalled]",
 "Hildebrand": "Hildebrand (asymmetrical gait classification and footfall diagrams) [not read; paywalled]",
 "Trank1996": "Trank TV, Chen C, Smith JL (1996) Forms of forward quadrupedal locomotion. I. A comparison of posture, hindlimb kinematics, and motor patterns for normal and crouched walking. J Neurophysiol 76:2316-2326",
 "KuhtzBuschbeck1994": "Kuhtz-Buschbeck JP et al. (1994) X-ray study of the cat hindlimb during treadmill locomotion. Eur J Neurosci 6:1187-1198",
 "Harnie2022": "Harnie J et al. (2022) State- and condition-dependent modulation of the hindlimb locomotor pattern in intact and spinal cats across speeds. Front Syst Neurosci 16:814028. PMC8863752",
 "Frigon2017ladder": "Frigon-lab ladder treadmill study (2017), J Neurosci methods paper. PMC6596526",
 "Goslow1973": "Goslow GE, Reinking RM, Stuart DG (1973) The cat step cycle: hind limb joint angles and muscle lengths during unrestrained locomotion. J Morphol 141:1-41 [not read; paywalled]",
 "Lascelles2007": "Lascelles BDX et al. (2007) Kinetic evaluation of normal walking and jumping in cats, using a pressure-sensitive walkway. Vet Rec 160:512-516",
 "Corbee2014": "Corbee RJ et al. (2014) Forelimb and hindlimb ground reaction forces of walking cats: assessment and comparison with walking dogs. Vet J 202:116-127",
 "Zomlefer1984": "Zomlefer MR et al. (1984) Electromyographic study of lumbar back muscles during locomotion in acute high decerebrate and in low spinal cats. Brain Res 290:249-260",
 "Prilutsky1996": "Prilutsky BI, Herzog W, Allinger TL (1996) Mechanical power and work of cat soleus, gastrocnemius and plantaris muscles during locomotion. J Exp Biol 199:801; and Prilutsky BI, Herzog W, Leonard T (1996) Transfer of mechanical energy between ankle and knee joints by gastrocnemius and plantaris. J Biomech 29:391-403",
 "Kaya2003": "Kaya M, Leonard T, Herzog W (2003) Coordination of medial gastrocnemius and soleus forces during cat locomotion. J Exp Biol 206:3645-3655",
 "HarrisSteudel2002": "Harris MA, Steudel K (2002) The relationship between maximum jumping performance and hind limb morphology/physiology in domestic cats. J Exp Biol 205:3877-3889 (raw data: ISIwithR CatJumping.txt)",
 "Zajac1981": "Zajac FE, Zomlefer MR, Levine WS (1981) Hindlimb muscular activity, kinetics and kinematics of cats jumping to their maximum achievable heights. J Exp Biol 91:73-86",
 "Zajac1993": "Zajac FE (1993) Muscle coordination of movement: a perspective. J Biomech 26 Suppl 1:109-124",
 "Wu2019": "Wu X, Pei B, Pei Y et al. (2019) Contributions of limb joints to energy absorption during landing in cats. Appl Bionics Biomech 2019:3815612. PMC6721424",
 "Wang2019": "Wang M, Song Y, Valentin S, Baker JS, Gu Y (2019) Kinetic analysis of felines landing from different heights. PeerJ 7:e8007. PMC6857581",
 "Zhang2014": "Zhang Z, Yang J, Yu H (2014) Effect of flexible back on energy absorption during landing in cats. J Bionic Eng 11:506-516",
 "Prochazka1977": "Prochazka A, Schofield P, Westerman RA, Ziccone SP (1977) Reflexes in cat ankle muscles after landing from falls. J Physiol 272:705-719",
 "McKinley1983": "McKinley PA, Smith JL, Gregor RJ (1983) Responses of elbow extensors to landing forces during jump downs in cats. Exp Brain Res 49:218-228",
 "KaneScher1969": "Kane TR, Scher MP (1969) A dynamical explanation of the falling cat phenomenon. Int J Solids Struct 5:663-670",
 "Jusufi2011": "Jusufi A, Zeng Y, Full RJ, Dudley R (2011) Aerial righting reflexes in flightless animals. Integr Comp Biol 51:937",
 "Marey1894": "Marey EJ (1894) Des mouvements que certains animaux exécutent pour retomber sur leurs pieds, lorsqu'ils sont précipités d'un lieu élevé. Comptes Rendus Acad Sci 119:714-717 (read in full, Internet Archive OCR of vol. 119)",
 "Vnuk2004": "Vnuk D, Pirkić B et al. (2004) Feline high-rise syndrome: 119 cases. J Feline Med Surg 6:305-312. PMC10822212 (read in full; clinical, not a righting study)",
 "Maxwell1894": "Maxwell JC, letter quoted by Campbell & Garnett (1999) p.499, via en.wikipedia.org/wiki/Falling_cat_problem (secondary; anecdote)",
 "Higurashi2026": "Higurashi Y et al. (2025/2026) torsional flexibility of the cat thoracic spine and falling-cat righting, Anat Rec doi:10.1002/ar.70165 (timings via press coverage)",
 "WhitneyMehlhaff1987": "Whitney WO, Mehlhaff CJ (1987) High-rise syndrome in cats. JAVMA 191:1399-1403",
 "Rivers2014": "Rivers TJ et al. (2014) Gaze shifts and fixations dominate gaze behavior of walking cats. Neuroscience 275:477. PMC4169884",
 "Ruhland2013": "Ruhland JL, Yin TCT, Tollin DJ (2013) Gaze shifts to auditory and visual stimuli in cats. JARO 14:731. PMC3767881",
 "Walker1998": "Walker C, Vierck CJ, Ritz LA (1998) Balance in the cat: role of the tail and effects of sacrocaudal transection. Behav Brain Res 91:41-47",
 "Wada1994": "Wada N et al. (1994) Anatomical structure and action of the tail muscles in the cat. J Vet Med Sci 56:1107",
 "Patel2016": "Patel A et al. (2016) Quasi-steady state aerodynamics of the cheetah tail. Biol Open 5:1072. PMC5004610",
 "UsherwoodWilson2005": "Usherwood JR, Wilson AM (2005) No force limit on greyhound sprint speed. Nature 438:753",
 "WilsonJW2013": "Wilson JW et al. (2013) Cheetahs, Acinonyx jubatus, balance turn capacity with pace when chasing prey. Biol Lett 9:20130620",
 "CafazzoNatoli2009": "Cafazzo S, Natoli E (2009) The social function of tail up in the domestic cat. Behav Processes 80:60-66",
 "physics": "Newtonian mechanics (projectile, centripetal lean tan(theta)=v^2/(r g), free fall)",
}

g = 9.81
# ---------------- body ----------------
body = {
 "mass_kg": q(4.0, 3.0, 5.5, "M", ["HarrisSteudel2002", "Poradowski2024"]),
 "withers_height_m": q(0.26, 0.234, 0.285, "M", ["Poradowski2024"], "top of scapula; F 0.247, M 0.271"),
 "shoulder_joint_height_m": q(0.18, 0.17, 0.20, "D", ["DayJayne2007"], "74% of forelimb length at midstance walking"),
 "hip_joint_height_m": q(0.24, 0.22, 0.25, "D", ["DayJayne2007", "Maas2010"], "75% of hindlimb length at footfall; Maas: 0.222 at contact, 0.215 min"),
 "shoulder_to_hip_joint_m": q(0.32, 0.26, 0.44, "M", ["DayJayne2007"], "distance between shoulder and hip joints during walking (range across all felids sampled; domestic 0.31-0.33)"),
 "fore_to_hind_paw_stance_m": q(0.27, 0.25, 0.30, "M", ["MacphersonYe1998", "TingMacpherson2004"]),
 "paw_track_width_stance_m": {"fore": q(0.08, conf="M", src=["Stapley2002"], note="quiet stance at each cat's preferred stance distance on four force plates, n = 2; Deliagina2006 found the same 8 cm for the forelimbs during roll tilts"), "hind": q(0.08, conf="M", src=["Stapley2002"], note="quiet stance: 8 cm mediolateral for both girdles (n = 2). Deliagina2006's 15 cm hind is the tilt stance (paw_track_width_tilt_m), not quiet stance; walking track is narrower still, see gaits.walk.step_width_m")},
 "paw_track_width_tilt_m": {"fore": q(0.08, conf="M", src=["Deliagina2006"]), "hind": q(0.15, conf="M", src=["Deliagina2006"], note="during +-15 deg, 1 s roll tilts of the platform: 'during tilting the cat positioned its limbs so that the distance between the feet was about 8 cm for the forelimbs and about 15 cm for the hindlimbs'. A stance widened against the tilt, not quiet stance (paw_track_width_stance_m); the 18-body physcat stands on it, as tuned")},
 "head_body_length_m": q(0.46, 0.43, 0.56, "E", ["MadrigalValverde2025"], "snout to tail base; 0.558+-0.015 measured stretched in recumbency on 4.5 kg toms; 0.46 is the common standing reference"),
 "tail_length_m": q(0.28, 0.25, 0.30, "E", ["MadrigalValverde2025"], "Cd1-Cd15 measured 0.274+-0.046; full tail est 0.25-0.30, ~0.55-0.65 x head-body"),
 "skull_length_m": q(0.0894, 0.0849, 0.0939, "M", ["Ramos2021"], "CT, n=37; width 0.0428"),
 "head_length_live_m": q(0.126, 0.11, 0.15, "M", ["MadrigalValverde2025"], "snout tip to C1 incl. soft tissue"),
 "fore_hind_load_split": q([0.58, 0.42], conf="D", src=["Lascelles2007", "Verdugo2013", "SchnablFeichter2018"], note="WALKING, not standing: by peak vertical force / impulse while walking. No measured standing fore/hind share is cited (Song et al. 2019, PeerJ 7:e8186, gives standing peak pressures only); the standing share is the body's centre of mass between its girdles"),
}
vertebrae = {
 "formula": {"cervical": 7, "thoracic": 13, "lumbar": 7, "sacral": 3, "caudal": [20, 24], "conf": "M", "src": ["Pollard2015", "MacphersonYe1998"], "note": "1 of 7 cats in Macpherson had 6 lumbar; anticlinal vertebra T10-T11"},
 "region_length_m": {
   "cervical": q(0.08, 0.07, 0.09, "E", ["Shkorbatova2019"]),
   "thoracic": q(0.154, 0.141, 0.167, "M", ["Higurashi2026"], "cadaver"),
   "lumbar": q(0.132, 0.116, 0.148, "M", ["Higurashi2026", "Shkorbatova2019"], "longest bodies at L5-L6"),
   "sacrum": q(0.03, 0.025, 0.037, "E", []),
   "tail": q(0.28, 0.25, 0.30, "E", ["MadrigalValverde2025"]),
 },
 "stance_curvature_deg_per_joint": {
   "L7_S1": q(-7, conf="M", src=["MacphersonYe1998"], note="negative = ventroflexion"),
   "L4_L7": q(3, 0, 6, "E", ["MacphersonYe1998"], "mild dorsiflexion near the limit"),
   "T10_T13": q(-12, -17, -8, "M", ["MacphersonYe1998"], "peak -17 at T12-T13, at max ventroflexion"),
   "T9_C6": q(8, conf="M", src=["MacphersonYe1998"], note="~8 deg dorsiflexion per joint, peak at cervicothoracic junction"),
   "cervical_column_orientation": "near vertical in stance (Vidal 1986 via MacphersonYe1998, Graf1995); the visible neck slope comes from soft tissue",
 },
}

# ---------------- bones ----------------
# rig lengths: joint-centre (functional) lengths, m. seg angle: sagittal angle from vertical at standing/midstance,
# + = distal end in front of (towards -Z in catsim) the proximal end.  Source DayJayne2007 Table 6.
SL = 0.32  # shoulder-hip reference for ratios
bones = [
 # name, parent, catsim_from, catsim_to, length, lo, hi, conf, src, seg_angle, note
 ("skull", "neck", "head", "nose", 0.089, 0.085, 0.094, "M", ["Ramos2021"], None, "condylobasal length; catsim head joint is not at the occipital condyle"),
 ("cervical_spine", "thorax", "neck_1", "head", 0.08, 0.07, 0.09, "E", [], None, "C1-C7 along the curve; column held near vertical in stance"),
 ("thoracic_spine", "lumbar_spine", "chest", "neck_1", 0.154, 0.141, 0.167, "M", ["Higurashi2026"], None, "T1-T13; catsim splits thorax/lumbar differently, compare totals"),
 ("lumbar_spine", "pelvis", "spine_1", "chest", 0.132, 0.116, 0.148, "M", ["Higurashi2026", "Shkorbatova2019"], None, None),
 ("pelvis", None, "pelvis", None, 0.085, 0.074, 0.096, "E", [], None, "os coxae greatest length; ilium inclined ~30-40 deg to the spine (E)"),
 ("clavicle", "free", None, None, 0.023, 0.016, 0.025, "M", ["deSouza2020"], None, "free-floating in the cleidobrachialis intersection, no bony joints; values are similar-sized Leopardus spp."),
 ("scapula", "thorax", "scapula_l", "humerus_l", 0.071, 0.058, 0.074, "M", ["Rahmati2024"], -20, "dorsal border to glenoid 7.13+-0.25 dissected; 5.77 motion-capture segment; spine tilted ~20 deg back from vertical, i.e. glenoid in front of top"),
 ("humerus", "scapula", "humerus_l", "radius_l", 0.095, 0.088, 0.104, "M", ["Poradowski2024", "Rahmati2024", "DayJayne2007"], -45, "GL 10.06+-0.70; joint-centre 8.8 (DayJayne); rig 9.5"),
 ("radius_ulna", "humerus", "radius_l", "front_paw_l", 0.092, 0.082, 0.101, "M", ["Rahmati2024", "Poradowski2024"], 8, "functional forearm 9.17+-0.22; radius GL 9.74, ulna GL 11.43 incl. olecranon"),
 ("carpus_metacarpus", "radius_ulna", "front_paw_l", "front_toes_l", 0.033, 0.031, 0.035, "M", ["Rahmati2024"], 11, "carpus + metacarpal III; metacarpal III alone ~2.2-2.6 (E)"),
 ("fore_digits", "carpus_metacarpus", None, None, 0.034, 0.030, 0.036, "D", ["DayJayne2007"], 84, "MCP to toe tip, 14.1% of forelimb; P1 1.2-1.5, P2 0.8-1.0, P3 0.8-1.0 cm (E); digits lie near-flat, MCP 107 deg at midstance"),
 ("femur", "pelvis", "femur_l", "tibia_l", 0.100, 0.093, 0.115, "M", ["Poradowski2024", "Prilutsky2022", "DayJayne2007"], 13, "GL 10.81+-0.83; thigh segment 9.66+-0.27 (3.3 kg); rig 10.0"),
 ("tibia_fibula", "femur", "tibia_l", "tarsus_l", 0.108, 0.099, 0.114, "M", ["Poradowski2024", "Prilutsky2022"], -51, "tibia GL 11.38+-0.65; shank 10.55+-0.79; fibula ~0.5 cm shorter (E)"),
 ("tarsus_metatarsus", "tibia_fibula", "tarsus_l", "hind_paw_l", 0.067, 0.060, 0.073, "M", ["Prilutsky2022", "DayJayne2007"], 13, "ankle to MTP 6.65+-0.66; calcaneus GL 2.87+-0.19, tuber lever 1.5-1.9 (E); metatarsal III ~3.5-4.2 (E)"),
 ("hind_digits", "tarsus_metatarsus", "hind_paw_l", "hind_toes_l", 0.031, 0.029, 0.035, "M", ["Prilutsky2022"], 70, "MTP to toe tip 3.14+-0.26; MTP 112 deg at midstance"),
 ("tail", "pelvis", "tail_1", "tail_tip", 0.28, 0.25, 0.30, "E", ["MadrigalValverde2025"], None, "20-24 caudal vertebrae, longest mid-proximal, tapering"),
]
bone_list = []
for (n, p, cf, ct, L, lo, hi, conf, src, ang, note) in bones:
    b = {"name": n, "parent": p, "catsim_from": cf, "catsim_to": ct, "length_m": L, "range_m": [lo, hi],
         "ratio_to_shoulder_hip": round(L / SL, 3), "conf": conf, "src": src}
    if ang is not None: b["stance_segment_angle_from_vertical_deg"] = ang
    if note: b["note"] = note
    bone_list.append(b)

ratios = {
 "brachial_index_radius_over_humerus": q(0.95, 0.92, 0.97, "M", ["Poradowski2024", "Rahmati2024", "DayJayne2007"]),
 "crural_index_tibia_over_femur": q(1.06, 1.03, 1.09, "M", ["Poradowski2024", "Prilutsky2022"], "DayJayne joint-centre video gives 0.93 (underestimates)"),
 "metatarsus_over_femur": q(0.67, 0.64, 0.69, "M", ["Prilutsky2022", "DayJayne2007"]),
 "hindlimb_over_forelimb_excl_girdles": q(1.38, 1.36, 1.40, "M", ["DayJayne2007"], "humerus..toe vs femur..toe"),
 "forelimb_incl_scapula_over_hindlimb": q(1.0, 0.95, 1.05, "D", ["Rahmati2024", "Poradowski2024", "Fischer2002"], "with the scapula the limbs are equal and the scapular pivot sits level with the hip"),
 "forelimb_length_m": q(0.24, 0.23, 0.25, "M", ["DayJayne2007"], "humerus to toe tip"),
 "hindlimb_length_m": q(0.33, 0.32, 0.34, "M", ["DayJayne2007"], "femur to toe tip"),
 "segment_fraction_forelimb": {"humerus": 0.368, "radius": 0.342, "metacarpus": 0.146, "digits": 0.141, "conf": "M", "src": ["DayJayne2007"]},
 "segment_fraction_hindlimb": {"femur": 0.347, "tibia": 0.324, "metatarsus": 0.221, "digits": 0.105, "conf": "M", "src": ["DayJayne2007"]},
 "scapula_above_spinous_tips_fraction": q(0.23, 0.11, 0.38, "M", ["MacphersonYe1998"]),
}

# ---------------- body shape (skin) ----------------
# Shape of the living cat's outline at the standing rest pose, measured on catsim's skin (src/analysis/shape.rs).
# No paper we hold gives these; they are E unless noted: read off scaled side, front and top photographs and
# drawings of standing domestic shorthairs (withers ~26 cm), rounded to the spread seen between cats, then
# cross-checked against the M values above (skull length 8.9 cm, withers 26 cm, head-body 46 cm, tail 25-30 cm).
SHAPE_E = "E from scaled side/front/top photos of standing domestic shorthairs; checked against body.* and Ramos2021 skull length"
def sq(value, lo, hi, metric, conf="E", src=(), note=SHAPE_E):
    d = q(value, lo, hi, conf, src, note)
    d["metric"] = metric
    return d
def girth(value, lo, hi, seg, end, why=""):
    return sq(value, lo, hi, f"mean of width and depth of the {seg} skin cross-section, perpendicular to the bone, {end} of its length{why}, m")
body_shape = {
 "definition": "measured on the skin at the standing rest pose; trunk sections are vertical slices across the body axis; 'width' is left-right, 'depth' top to bottom",
 "measures": {
  "chest_depth_over_withers_height": sq(0.52, 0.45, 0.60, "deepest trunk depth between the shoulder joint and the last rib / skin height at the withers"),
  "waist_depth_over_chest_depth": sq(0.72, 0.60, 0.82, "least trunk depth between the last rib and the hip joint / chest depth"),
  "haunch_width_over_waist_width": sq(1.25, 1.10, 1.50, "width across trunk and thighs at the hip joint / trunk width at the waist"),
  "chest_width_over_chest_depth": sq(0.80, 0.65, 0.95, "trunk width / trunk depth at the chest; a cat's chest is deeper than wide"),
  "back_dip_at_withers_m": sq(0.006, 0.002, 0.015, "deepest point of the back line below the straight line from withers to sacrum (hip joint), front 40% of it, m"),
  "back_rise_over_loin_m": sq(0.012, 0.004, 0.030, "highest point of the back line above that line, rear 60% of it, m"),
  "head_width_over_chest_width": sq(0.75, 0.65, 0.85, "widest head (cheeks, eyes) / chest width; the zygomatic arches span about 0.7 of skull length (about 6.3 cm; Ramos2021's 4.3 cm width is the braincase), plus about 1 cm of cheek and skin"),
  "muzzle_length_over_head_length": sq(0.25, 0.15, 0.33, "length of the head in front of where it narrows below 60% of its widest / head length (back of cranium to nose tip)"),
  "cranium_roundness": sq(0.80, 0.72, 0.88, "side outline of the head behind the muzzle: area / (length x height); an ellipse is 0.785, a box 1"),
  "ear_base_lateral": sq(0.60, 0.40, 0.85, "ear base centre's distance from the midline / half the head width; the ears sit at the sides of the top"),
  "ear_base_along_head": sq(0.32, 0.18, 0.45, "ear base centre along the head from the back of the cranium / head length"),
  "neck_length_over_head_length": sq(0.70, 0.50, 0.95, "straight distance from the withers skin top to the back of the cranium / head length"),
  "neck_width_over_head_width": sq(0.95, 0.80, 1.15, "neck width halfway from withers to cranium / head width; the neck is as thick as the head"),
  "neck_angle_deg": sq(40, 25, 55, "rise of the line from withers skin top to the back of the cranium, deg from horizontal; the head is carried low and forward"),
  "tail_length_over_head_body": sq(0.61, 0.50, 0.75, "tail skin length along its bones (base to tip) / head-body length (nose tip to tail base)", "D", ["MadrigalValverde2025"], "body.tail_length_m over body.head_body_length_m; widened for the spread between cats"),
  "tail_base_diameter_m": sq(0.026, 0.020, 0.032, "mean of width and height of the tail cross-section at 10% of its length, m"),
  "tail_tip_diameter_m": sq(0.012, 0.008, 0.016, "the same at 90% of its length, m"),
  "tail_section_aspect": sq(1.0, 0.85, 1.18, "width / height of the tail cross-section at half its length; round, not a ribbon"),
  "humerus_girth_top_m": girth(0.050, 0.040, 0.065, "upper arm", "15%"),
  "humerus_girth_bottom_m": girth(0.028, 0.022, 0.035, "upper arm", "85%"),
  "radius_girth_top_m": girth(0.024, 0.019, 0.030, "forearm", "15%"),
  "radius_girth_bottom_m": girth(0.017, 0.013, 0.021, "forearm", "85%"),
  "metacarpus_girth_top_m": girth(0.017, 0.013, 0.021, "fore pastern", "15%"),
  "metacarpus_girth_bottom_m": girth(0.019, 0.014, 0.024, "fore pastern", "60%", " (lower down, the section is the paw)"),
  "femur_girth_top_m": girth(0.062, 0.050, 0.080, "thigh", "15%"),
  "femur_girth_bottom_m": girth(0.034, 0.026, 0.042, "thigh", "85%"),
  "tibia_girth_top_m": girth(0.030, 0.023, 0.038, "shank", "15%"),
  "tibia_girth_bottom_m": girth(0.016, 0.012, 0.021, "shank", "85%"),
  "metatarsus_girth_top_m": girth(0.015, 0.011, 0.019, "hind pastern", "15%"),
  "metatarsus_girth_bottom_m": girth(0.016, 0.012, 0.021, "hind pastern", "60%", " (lower down, the section is the paw)"),
  "limb_taper_step_max": sq(0.18, 0.0, 0.30, "largest change in girth between neighbouring cross-sections 10% of a segment apart, shoulder or haunch to paw, as a fraction; smooth tapering"),
  "fore_paw_length_m": sq(0.040, 0.032, 0.048, "fore-aft length of the fore paw's skin below 2.5 cm, m"),
  "fore_paw_width_m": sq(0.030, 0.024, 0.036, "its width, m"),
  "fore_paw_height_m": sq(0.017, 0.012, 0.022, "skin top halfway between the knuckle (MCP) and the toe tip, m"),
  "fore_paw_roundness": sq(0.80, 0.68, 0.92, "top outline: convex hull area / (length x width); an ellipse is 0.785, a wedge 0.5"),
  "hind_paw_length_m": sq(0.042, 0.034, 0.052, "fore-aft length of the hind paw's skin below 2.5 cm, m"),
  "hind_paw_width_m": sq(0.027, 0.021, 0.033, "its width, m"),
  "hind_paw_height_m": sq(0.016, 0.011, 0.021, "skin top halfway between the MTP joint and the toe tip, m"),
  "hind_paw_roundness": sq(0.80, 0.68, 0.92, "top outline: convex hull area / (length x width)"),
 },
}
# What the skin must not do while posed (analysis::shape, per telemetry frame): bounds, not typical values.
INTEGRITY_E = "E: no cat measurement exists for a low-poly skin; set from what linear blend skinning can carry without a visible artefact"
def si(value, lo, hi, metric, note):
    d = q(value, lo, hi, "E", (), INTEGRITY_E + ". " + note)
    d["metric"] = metric
    return d
body_shape["skin_integrity"] = {
 "definition": "measured on the posed skin of every telemetry frame: mesh::build() skinned by the bone transforms as the GPU does; a section is one ring of a tube, its own edges and the edges to the next ring belong to it",
 "measures": {
  "skin_stretch_ratio": si(1.0, 0.7, 1.4, "length of every ring edge and every edge between rings, posed / rest",
      "skin stretches about as far as it compresses, 1/0.7 = 1.43; past 1.4 flat shading shows long slivers, below 0.7 the skin bunches"),
  "skin_normal_cosine": si(1.0, 0.0, 1.0, "cosine between a triangle's (or ring's) posed normal and its rest normal, lowest over the skin",
      "below 0 the face points the other way: it is inside out"),
  "skin_ring_crossings": si(0, 0, 0, "count of rings that cross themselves, and of rings that a neighbouring ring of the same tube pierces, beyond those at rest",
      "a crossing is a fold through the skin; none is allowed"),
  "skin_ring_area_ratio": si(1.0, 0.3, 3.0, "area of every ring, posed / rest, lowest over the skin",
      "below 0.3 the section pinches shut (a joint's two bones weigh on it from opposite sides); 3 is above 1.4 squared, a ring stretched in both directions"),
 },
}
# Reference outlines for display: schematic polygons drawn from the measures above and body.* (not traced
# from one photo). side and top: x from nose tip (0) to tail base (1) along the body, y up (side) or to the
# left (top), both over head-body length; front: x left, y up, over withers height.
HB, WH = 0.46, 0.26
def norm(pts, s): return [[round(x / s, 3), round(y / s, 3)] for x, y in pts]
side = [(0.0, 0.250), (0.012, 0.272), (0.030, 0.300), (0.055, 0.312), (0.080, 0.303), (0.110, 0.286), (0.140, 0.276),
        (0.175, 0.270), (0.230, 0.276), (0.300, 0.287), (0.360, 0.284), (0.420, 0.272), (0.460, 0.262), (0.470, 0.230),
        (0.462, 0.170), (0.478, 0.080), (0.470, 0.000), (0.420, 0.000), (0.440, 0.060), (0.400, 0.130), (0.350, 0.165),
        (0.300, 0.170), (0.240, 0.140), (0.180, 0.125), (0.150, 0.100), (0.150, 0.000), (0.105, 0.000), (0.120, 0.100),
        (0.110, 0.160), (0.085, 0.210), (0.050, 0.225), (0.020, 0.228)]
top_half = [(0.0, 0.0), (0.012, 0.016), (0.035, 0.030), (0.060, 0.033), (0.090, 0.028), (0.130, 0.040), (0.170, 0.058),
            (0.220, 0.058), (0.290, 0.046), (0.350, 0.055), (0.400, 0.060), (0.440, 0.045), (0.460, 0.012), (0.460, 0.0)]
top = top_half + [(x, -y) for x, y in reversed(top_half[1:-1])]
front_half = [(0.0, 0.330), (0.026, 0.362), (0.034, 0.318), (0.035, 0.290), (0.028, 0.255), (0.050, 0.235), (0.060, 0.200),
              (0.058, 0.150), (0.050, 0.110), (0.052, 0.0), (0.028, 0.0), (0.026, 0.100), (0.0, 0.122)]
front = front_half + [(-x, y) for x, y in reversed(front_half[1:-1])]
body_shape["outlines"] = {"conf": "E", "note": "schematic, drawn from body_shape.measures and body.*; for display beside the skin's silhouettes",
                          "side": norm(side, HB), "top": norm(top, HB), "front": norm(front, WH)}

rest_pose = {
 "definition": "included joint angle, 180 = straight; carpus >180 = dorsiflexed (hyperextended). Walking midstance values are the reference standing pose.",
 "joints_deg": {
   "scapula_spine_from_vertical": q(20, 15, 25, "M", ["MacphersonYe1998"], "top behind glenoid; ~70 deg to horizontal"),
   "shoulder": q(105, 95, 120, "E", ["Rahmati2024"], "scapula-humerus, midstance; walking range 87-124"),
   "elbow": q(127, 123, 131, "M", ["DayJayne2007"], "midstance; 129 at footfall"),
   "carpus": q(176, 170, 184, "M", ["DayJayne2007"], "midstance; 184 at footfall; loaded carpus reaches 190-198"),
   "mcp": q(107, 103, 111, "M", ["DayJayne2007"]),
   "hip": q(100, 95, 110, "E", ["DayJayne2007"], "femur to pelvic line; derived from femur 13 deg forward of vertical and ilium tilt"),
   "stifle": q(115, 109, 121, "M", ["DayJayne2007", "TingMacpherson2004"], "midstance 115; 130 at footfall; preserved reference posture ~100"),
   "hock": q(114, 108, 120, "M", ["DayJayne2007"], "118 at footfall"),
   "mtp": q(112, 108, 116, "M", ["DayJayne2007"]),
   "neck_atlanto_occipital": "head carried 10-30 deg nose-down while walking (Zubair2016); horizontal semicircular canal within 5-15 deg of horizontal (Graf1995)",
 },
 "segment_angles_from_vertical_deg": {"definition": "+ = distal end in front of proximal end",
   "footfall": {"humerus": -7, "radius": 42, "metacarpus": 38, "femur": 33, "tibia": -15, "metatarsus": 46},
   "midstance": {"humerus": -45, "radius": 8, "metacarpus": 11, "femur": 13, "tibia": -51, "metatarsus": 13},
   "conf": "M", "src": ["DayJayne2007"]},
}

# derived joint heights from rig lengths & midstance angles
def chain(segs):
    y = 0.0; z = 0.0; pts = []
    for L, a in segs:
        y -= L * math.cos(math.radians(a)); z -= L * math.sin(math.radians(a)); pts.append((round(y, 4), round(z, 4)))
    return pts
fore = chain([(0.095, -45), (0.092, 8), (0.033, 11)])
hind = chain([(0.100, 13), (0.108, -51), (0.067, 13)])
rest_pose["derived_heights_m"] = {
 "conf": "D", "note": "rig lengths at midstance segment angles, plus ~0.005 m digit/pad height",
 "shoulder_joint": round(-fore[-1][0] + 0.005, 3), "elbow": round(-fore[-1][0] + fore[0][0] + 0.005, 3),
 "carpus": round(-fore[-1][0] + fore[1][0] + 0.005, 3),
 "withers_scapula_top": round(-fore[-1][0] + 0.005 + 0.071 * math.cos(math.radians(20)), 3),
 "hip_joint": round(-hind[-1][0] + 0.005, 3), "stifle": round(-hind[-1][0] + hind[0][0] + 0.005, 3),
 "hock": round(-hind[-1][0] + hind[1][0] + 0.005, 3),
}

rom = {
 "definition": "passive goniometry, included angle, 180 straight; healthy adult cats (n=20) awake ~= sedated",
 "shoulder": {"flexion_deg": 32, "extension_deg": 165, "conf": "M", "src": ["Jaeger2007"], "sd": 3},
 "elbow": {"flexion_deg": 22, "extension_deg": 163, "conf": "M", "src": ["Jaeger2007"], "sd": 4},
 "carpus": {"flexion_deg": 22, "extension_deg": 198, "conf": "M", "src": ["Jaeger2007"]},
 "hip": {"flexion_deg": 33, "extension_deg": 164, "conf": "M", "src": ["Jaeger2007"], "sd": 3},
 "stifle": {"flexion_deg": 24, "extension_deg": 164, "conf": "M", "src": ["Jaeger2007"], "sd": 4},
 "tarsus": {"flexion_deg": 21, "extension_deg": 168, "conf": "M", "src": ["Jaeger2007"], "sd": 4},
 "mtp": {"flexion_deg": 100, "extension_deg": 270, "conf": "E", "src": ["KuhtzBuschbeck1994"], "note": "dorsal angle reaches ~270 at end of stance (toes bent up 90 deg)"},
 "scapula": {"sagittal_rotation_deg": [25, 35], "vertical_travel_m": [0.01, 0.02], "conf": "E", "src": ["BoczekFuncke1996", "English1978"],
             "note": "fulcrum near vertebral border; highest at midstance, lowest at midswing; yields (drops) relative to trunk after paw contact; centre moves forward in swing, back in stance"},
 "spine": {"lateral_flexion_per_joint_deg_max": 5, "torsion_total_deg": 180, "torsion_region": "T4-T11",
           "sagittal_per_joint_deg": [10, 20], "max_sagittal_at": "C7-T3", "min_sagittal_at": "L6-L7",
           "peak_ventroflexion": ["T11-L4", "C2-C5"], "peak_dorsiflexion": "C6-T7",
           "conf": "M", "src": ["MacphersonYe1998"], "note": "per-joint sagittal values E (figures only); torsion and lateral limit M"},
 "neck": {"atlanto_occipital_total_deg": [90, 105], "cervicothoracic_total_deg": [6, 80], "conf": "M", "src": ["Graf1995"],
          "note": "head raise/lower happens mainly at the atlanto-occipital and cervicothoracic junctions"},
 "tail": {"per_proximal_joint_deg": [15, 25], "conf": "E", "src": ["Wada1994"]},
 "end_point_landmarks": ["carpal flexion: pads touch forearm", "elbow flexion: carpus touches shoulder", "stifle flexion: tuber calcanei touches ischial tuber", "hip extension: femur almost parallel to spine", "thoracolumbar flexion: knees reach elbows"],
}

P = list(range(0, 101, 10))
def curve(vals, conf="E", src=(), note=None):
    d = {"pct": P, "deg": vals, "conf": conf, "src": list(src)}
    if note: d["note"] = note
    return d

walk_curves = {
 "definition": "included angle (180 straight); pct = % of that limb's stride from its own paw contact; hind stance ends ~62%, fore ~65% at 0.6 m/s",
 "hip": curve([100, 104, 109, 115, 121, 127, 133, 120, 103, 96, 100], src=["DayJayne2007", "Frigon2017ladder", "Halbertsma1983"], note="excursion 38-54 deg measured; extension starts ~20 ms before contact"),
 "stifle": curve([130, 119, 116, 118, 123, 129, 132, 98, 96, 115, 130], src=["DayJayne2007", "Maas2010", "Halbertsma1983"], note="12 deg yield in early stance (M); 130/115 at contact/midstance (M); 128-133 at lift-off (M, trot)"),
 "hock": curve([118, 110, 109, 114, 124, 135, 140, 100, 96, 110, 118], src=["DayJayne2007", "Halbertsma1983", "Frigon2017ladder"], note="yields with stifle; excursion 31-48; flexes ~20 ms after knee at lift-off"),
 "mtp": curve([140, 125, 112, 118, 150, 210, 260, 200, 160, 145, 140], src=["DayJayne2007", "KuhtzBuschbeck1994"], note="dorsal angle; 230->270 X-ray convention differs, shape is what matters"),
 "shoulder": curve([122, 118, 114, 110, 106, 101, 96, 88, 95, 115, 122], src=["Rahmati2024"], note="min 86.8+-6.6 early-mid swing, max 124.3+-4.5 end swing (M)"),
 "elbow": curve([112, 105, 106, 108, 110, 108, 100, 80, 90, 108, 112], src=["Rahmati2024", "DayJayne2007"], note="Rahmati convention: 78.5 min mid swing, 113.5 max end swing (M); DayJayne joint-centre convention reads ~127-129 in stance"),
 "carpus": curve([184, 188, 186, 182, 180, 176, 160, 130, 140, 170, 184], src=["DayJayne2007", "Rahmati2024", "English1978"], note="dorsiflexes under load, palmar-flexes (paw curls) rapidly at lift-off, ~50 deg curl early swing"),
}
crouch_offsets = {"stifle": -43, "hock": -43, "hip_at_contact": -10, "conf": "M", "src": ["Trank1996"], "note": "knee and ankle 41-45 deg more flexed through stance; hip/MTP start more flexed but extend to normal by lift-off"}

def halbertsma(v):
    Tc = 0.54 / v ** 0.59
    return Tc

gaits = {
 "conventions": {"phase": "touchdown time as a fraction of stride, LH = 0; legs LH, LF, RH, RF", "duty": "stance time / stride time"},
 "source_audit": {
   "Norgren1977": {"read": False, "reason": "paywalled; no web access in worker environment", "numbers": None, "impact": "gallop and half-bound footfall phase separations remain unverified secondary summary (Wetzel1977), tagged [E]"},
   "Eisenstein1977": {"read": False, "reason": "paywalled; no web access in worker environment", "numbers": None, "impact": "gallop and half-bound footfall phase separations remain unverified secondary summary (Wetzel1977), tagged [E]"},
   "WetzelStuart1976": {"read": False, "reason": "paywalled; no web access in worker environment", "numbers": None, "impact": "no primary gallop timing or duty numbers extracted"},
   "Goslow1973": {"read": False, "reason": "paywalled; no web access in worker environment", "numbers": None, "impact": "no primary gallop/hindlimb stance, swing, or angle numbers extracted"},
   "Hildebrand": {"read": False, "reason": "paywalled; no web access in worker environment", "numbers": None, "impact": "no primary asymmetrical gait footfall or duty values extracted"},
 },
 "walk": {
   "sequence": "lateral (LH, LF, RH, RF)", "conf": "M", "src": ["GalvezLopez2011", "Halbertsma1983", "Verdugo2013"],
   "speed_mps": {"range": [0.2, 1.1], "typical": 0.6, "self_selected": [0.5, 0.8], "conf": "M", "src": ["Halbertsma1983", "GalvezLopez2011", "AfeltKasicki1975"]},
   "stride_length_m": {"formula": "0.54 * v^0.41", "alt_formula": "0.258 + 0.296*v (overground, 0.21-0.72 m/s)", "at_0.6": 0.44, "range_at_0.6": [0.40, 0.49], "conf": "M", "src": ["Halbertsma1983", "GalvezLopez2011", "Verdugo2013"]},
   "stride_frequency_hz": {"formula": "1.85 * v^0.59", "at_0.6": 1.37, "range_at_0.6": [1.2, 1.6], "conf": "M", "src": ["Halbertsma1983", "GalvezLopez2011"]},
   "duty_factor": {"hind_formula": "0.888 - 0.173*f", "fore_formula": "0.943 - 0.172*f", "hind_at_0.6": 0.65, "fore_at_0.6": 0.71, "range": [0.55, 0.75], "range_speed_mps": 0.6, "conf": "M", "src": ["Halbertsma1983", "Verdugo2013", "Maas2010", "TreadmillPressure2025"],
                   "note": "range [0.55, 0.75] is scoped to 0.6 m/s (where walk duty checks apply); forelimb duty is 0.03-0.06 above hind; overground slightly lower than treadmill; Halbertsma1983 Table 2 cat SN left-limb law (fitted 0.1-1.0 m/s; right hind c=0.932 gives ~0.03 s longer stance) gives hind/fore 0.764/0.820 at 0.2 m/s, 0.651/0.707 at 0.6 m/s, and 0.549/0.606 at 1.1 m/s (10% extrapolation above 1.0 m/s)"},
   "swing_s": {"formula": "0.183 * v^-0.391 (fore, overground)", "at_0.6": 0.22, "range": [0.20, 0.40], "conf": "M", "src": ["GalvezLopez2011", "Verdugo2013", "Halbertsma1983"], "note": "swing shrinks far less than stance with speed"},
   "footfall_phase": {"LH": 0.0, "LF": 0.20, "RH": 0.50, "RF": 0.70, "LF_range": [0.17, 0.25], "conf": "D", "src": ["GalvezLopez2011"], "note": "pair lag falls 83%->75% over 0.21-0.72 m/s (LF 0.17-0.25); 0.20 is typical"},
   "support_pattern": "3-2-3-2 at normal walk; 4-3-2-3 at slowest (amble-like) [M, AfeltKasicki1975]",
   "step_width_m": {"fore": [0.032, 0.035], "hind": [0.025, 0.028], "conf": "M", "src": ["TreadmillPressure2025"]},
   "register": {"hind_ahead_of_fore_print_frac_stride": 0.068, "sd": 0.073, "conf": "M", "note": "near-direct register with slight overstep (+2-3 cm) overground; hind lands behind fore print on narrow beams", "src": ["GalvezLopez2011"]},
   "paw_touchdown_ahead_of_hip_m": 0.10, "paw_liftoff_behind_hip_m": 0.151, "paw_hip_conf": "M", "paw_hip_src": ["Maas2010"],
   "paw_clearance_m": {"value": 0.02, "range": [0.01, 0.035], "conf": "E", "src": [], "note": "hind toe; no direct measurement found"},
   "com_vertical_pp_m": {"hindquarters": [0.010, 0.020], "shoulder": [0.022, 0.029], "cycles_per_stride": 2, "conf": "M", "src": ["Halbertsma1983", "Zubair2016"]},
   "com_lateral_pp_m": {"value": [0.005, 0.010], "conf": "E", "src": []},
   "head": {"vertical_pp_m": 0.015, "lateral_pp_m": 0.010, "pitch_pp_deg": 3, "roll_pp_deg": [1.5, 3], "yaw": "negligible", "carriage_nose_down_deg": [10, 30], "height_m": 0.23,
            "phase": "vertical peak lags shoulder peak 20-90 deg of step cycle; nose up at end of fore swing", "gaze_ahead_m": [0.75, 0.80], "conf": "M", "src": ["Zubair2016", "Rivers2014"]},
   "spine": {"sagittal_flex_pp_deg": [0, 4], "conf": "E", "note": "0-4 deg bound is [E]; small, unpatterned lumbar motion in walk and trot and 2x/stride stabilising epaxial bursts are [M, English1980, Zomlefer1984]", "src": ["English1980", "Zomlefer1984"]},
   "tail": {"note": "held up/curved in relaxed walk, low in a purposeful walk; passive sway at stride frequency, amplitude not measured", "conf": "E", "src": []},
   "grf_peak_bw": {"fore": [0.48, 0.58], "hind": [0.38, 0.43], "fore_time_to_peak_pct_stance": 58, "hind_time_to_peak_pct_stance": [39, 48], "conf": "M", "src": ["Lascelles2007", "Verdugo2013", "SchnablFeichter2018"]},
   "joint_curves": walk_curves,
 },
 "crouched_walk_and_stalk": {
   "conf": "M", "src": ["Trank1996", "GalvezLopez2011"],
   "lab_crouched_walk": {"speed_mps": [0.5, 0.6], "hip_height_ratio": 0.70, "cycle_s": 0.766, "duty_factor": 0.70, "stride_scale_vs_walk": 1.0, "conf": "M", "src": ["Trank1996"], "note": "same cycle time as normal walk; paw lands less far ahead of hip; trunk horizontal, head in line with back"},
   "joint_offsets": crouch_offsets,
   "stalk": {"speed_mps": [0.05, 0.3], "cycle_s": [1.5, 3.0], "duty_factor": [0.80, 0.90], "height_ratio": [0.5, 0.7], "conf": "E", "src": [],
             "note": "lateral sequence; freezes with a paw held mid-swing; head low, level and fixed on target; tail low with tip twitching; near-direct register"},
 },
 "pace": {"conf": "M", "src": ["BlaszczykLoeb1993", "Miller1975", "vanderMeche1976"], "footfall_phase": {"LH": 0.0, "LF": 0.05, "RH": 0.5, "RF": 0.55, "conf": "M", "src": ["BlaszczykLoeb1993", "vanderMeche1976"]}, "speed_mps": [0.5, 1.2], "duty_factor": [0.55, 0.65],
          "note": "mostly on treadmills and below 1.0-1.4 m/s; rare overground. Optional variety only."},
 "trot": {
   "conf": "M", "src": ["AfeltKasicki1975", "Halbertsma1983", "Wisleder1990"],
   "speed_mps": {"range": [1.0, 2.2], "typical": 1.5, "walk_trot_transition": [1.0, 1.1], "conf": "M", "src": ["AfeltKasicki1975"]},
   "stride_frequency_hz": [2.2, 2.9], "stride_length_m": {"at_1.5": 0.64, "at_2.0": 0.72, "conf": "D", "src": ["Halbertsma1983"]},
   "swing_s": {"fore": [0.20, 0.24], "hind": [0.18, 0.25], "conf": "M", "src": ["AfeltKasicki1975"]}, "stance_s": [0.13, 0.23],
   "duty_factor": {"range": [0.34, 0.56], "at_1.5": {"hind": 0.49, "fore": 0.54}, "conf": "D", "src": ["AfeltKasicki1975", "Halbertsma1983"],
                   "note": "range recomputed from AfeltKasicki1975 overground trot stance 130-230 ms and swing 180-250 ms: 130/(130+250)=0.342 to 230/(230+180)=0.561; at_1.5 values extrapolated from Halbertsma1983 SN stance law (fitted 0.1-1.0 m/s)"},
   "footfall_phase": {"LH": 0.0, "RF": 0.02, "RH": 0.5, "LF": 0.52, "conf": "M", "src": ["AfeltKasicki1975"], "note": "diagonal pairs near-synchronous, fore of the pair can trail by 0-5%"},
   "support_pattern": "2-1-0-1 or 2-0-2-0 (short float at fast trot) [M, AfeltKasicki1975]",
   "com_vertical_pp_m": [0.010, 0.020], "cycles_per_stride": 2,
   "stifle_at_liftoff_deg": [128, 133],
 },
 "half_bound": {
   "conf": "E", "src": ["Wetzel1977", "English1980", "vanderMeche1976"],
   "speed_mps": [1.8, 3.5],
   "footfall_phase": {"LH": 0.0, "RH": 0.0, "LF": 0.50, "RF": 0.75, "hind_sep": [0.0, 0.03], "fore_sep": 0.25, "lead_fore_first_range": [0.45, 0.55], "conf": "E", "src": ["Wetzel1977"], "note": "unverified secondary summary of Norgren1977/Eisenstein1977 [not read]"},
   "duty_factor": {"range": [0.25, 0.4], "conf": "E", "src": ["Wetzel1977"], "note": "unverified secondary summary; primary not read"},
   "note": "used for acceleration from rest and short dashes; single epaxial burst per stride; lumbar spine flexes in the gathered phase and extends at hind push-off [M qualitative, English1980, vanderMeche1976]",
 },
 "gallop_rotary": {
   "conf": "M", "src": ["vanderMeche1976", "Wetzel1977", "Halbertsma1983", "AfeltKasicki1975", "Smith1993"],
   "speed_mps": {"range": [2.5, 6.0], "trot_gallop_transition": [1.8, 3.5], "typical_transition": 2.5, "top_unverified": 13, "conf": "M", "src": ["vanderMeche1976", "Wisleder1990"], "note": "2.5-6.0 m/s treadmill and 1.8-3.5 m/s transition [M]; top_unverified 13 m/s is [E, unverified]"},
   "cycle_s": [0.25, 0.40], "stride_frequency_hz": [2.5, 4.0],
   "halbertsma_cycle_s": q(0.308, conf="M", src=["Halbertsma1983"], note="Halbertsma1983 Table 4, cat FR, 7 strides, belt <= 3.0 m/s, speed unknown; regular gallops at different speeds could not be recorded"),
   "stride_length_m": {"at_4": [1.0, 1.4], "conf": "D", "src": ["vanderMeche1976", "Halbertsma1983"], "note": "v * cycle"},
   "duty_factor": {"range": [0.29, 0.44], "speed_mps": [2.0, 2.6], "stance_s_at_2.2": [0.12, 0.14], "swing_s": [0.18, 0.30], "conf": "D", "src": ["AfeltKasicki1975"],
                   "note": "recomputed from AfeltKasicki1975 stance 120-140 ms and swing 180-300 ms at ~8 km/h (~2.2 m/s, 1-2 springing strides): 120/(120+300)=0.286 to 140/(140+180)=0.438; scoped to 2.0-2.6 m/s (no read primary above 2.6 m/s); stance_s_at_2.2 and swing_s are [M, AfeltKasicki1975]; with vanderMeche1976 period 250-400 ms the ratio would be 0.30-0.56"},
   "footfall_phase": {"LH": 0.0, "RH": 0.11, "RF": 0.50, "LF": 0.75, "hind_sep": 0.11, "fore_sep": 0.25, "conf": "E", "src": ["Wetzel1977"], "note": "unverified secondary summary of Norgren1977/Eisenstein1977 [not read]; rotary order goes round the body, lead fore on side opposite lead hind; rotary is most common gallop in cats (vanderMeche1976 [M])"},
   "com_vertical_pp_m": 0.060, "com_vertical_pp_conf": "M", "com_vertical_pp_src": ["Halbertsma1983"], "cycles_per_stride": 1,
   "spine": {"lumbar_sagittal_excursion_total_deg": [20, 40], "conf": "E", "src": ["English1980", "Zomlefer1984"], "note": "20-40 deg is [E]; substantial contribution to step length (English1980, M qualitative); single epaxial burst ~200 ms starting ~75 ms before vastus lateralis (Zomlefer1984, M)"},
   "flexion_durations_ms": {"scapula": 152, "elbow": 109, "hip": 110, "knee": 71, "conf": "M", "src": ["Halbertsma1983"]},
   "note_lead": "leading limb has longer flexion, shorter extension than trailing limb; leading forelimb lifts the rib cage so the trailing forelimb retracts further [E, secondary]",
   "respiration": "1:1 with stride [E, secondary]",
 },
 "gallop_transverse": {"conf": "E", "src": ["Wetzel1977", "vanderMeche1976"], "footfall_phase": {"LH": 0.0, "RH": 0.11, "LF": 0.50, "RF": 0.75, "conf": "E", "src": ["Wetzel1977"]}, "note": "phase timing from unverified secondary summary of Norgren1977/Eisenstein1977 [not read]; fore lead on same side as trailing hind (order LH, RH, LF, RF); appears at lead changes (vanderMeche1976 [M])"},
}

jump = {
 "takeoff_velocity_mps": q(3.43, 2.86, 4.11, "M", ["HarrisSteudel2002"], "max effort, 18 cats, SD 0.33; best cat 4.11"),
 "com_rise_m": q(0.61, 0.42, 0.86, "D", ["HarrisSteudel2002", "physics"], "v^2/2g"),
 "reachable_ledge_m": q(1.3, 1.2, 1.5, "E", ["HarrisSteudel2002", "physics"], "COM rise + stretched COM height + fore reach/hook-on"),
 "launch_duration_s": q(0.15, conf="M", src=["Zajac1981"], note="stereotyped launching phase; preparatory phase variable"),
 "mean_launch_accel_mps2": q(23, conf="D", src=["Zajac1981", "HarrisSteudel2002"]),
 "mean_hind_grf_bw": q(3.3, conf="D", src=["Zajac1981"], note="peak likely 5-6 BW (E)"),
 "mean_power_w_per_kg": q(50, conf="D", src=["Zajac1981", "HarrisSteudel2002"]),
 "extension_sequence": {"order": ["hip", "knee", "ankle"], "note": "proximal extensors activated before distal; ankle finishes last; uniarticular extensors max after heel-off; hind limbs push together", "conf": "M", "src": ["Zajac1981", "Zajac1993"]},
 "joint_angles_deg": {"crouch": {"hip": 90, "knee": 45, "ankle": 80}, "takeoff": {"hip": 175, "knee": 160, "ankle": 150}, "conf": "E", "note": "secondary summary of Zomlefer/Zajac; ankle dips ~20 deg early in launch then extends"},
 "takeoff_speed_vs_com_rise": {"rise_m": [0.3, 0.45, 0.6, 0.75, 0.86], "speed_mps": [round(math.sqrt(2*9.81*h), 2) for h in (0.3, 0.45, 0.6, 0.75, 0.86)], "conf": "D", "src": ["physics", "HarrisSteudel2002"], "note": "v = sqrt(2 g h), ballistic; 0.86 m is the best cat's rise in HarrisSteudel2002 (v 4.11 m/s)"},
 "propulsion_epochs": {"epochs": ["preparatory", "launching"], "launch_s": 0.15, "hind_force_profile": "identical stereotyped profile in both hind limbs during launch; preparatory phase (crouch) varies", "hind_extensors_fully_activated": True, "conf": "M", "src": ["Zajac1981"], "note": "abstract only; full text paywalled"},
 "determinants_of_takeoff_speed": {"n_cats": 18, "explained_by": ["hind limb length (+)", "fat mass relative to lean mass (-)"], "not_explained_by": ["extensor muscle mass relative to lean mass", "fast-twitch fibre content"], "conf": "M", "src": ["HarrisSteudel2002"], "note": "summary only; full text paywalled"},
 "not_read": {"items": ["Zajac1981 full text: crouch depth, take-off angle, peak GRF in BW, EMG onset times", "HarrisSteudel2002 full text: mass, crouch, take-off angle", "Zomlefer/Zajac 1984 and Zajac 1993: joint angle series"], "note": "paywalled, only abstracts read; joint_angles_deg, takeoff_angle_deg and peak GRF below remain [E]/[D] and have no measured replacement"},
 "forelimbs": "leave the ground first in a vertical jump, trunk pitches nose-up; no measured forelimb push",
 "crouch_prep_s": q(0.4, 0.2, 1.5, "E", [], "considered jump; near zero for a reflex hop"),
 "pre_jump": {"head_bob": "lateral/vertical head bobs consistent with motion-parallax depth estimation (E, mouse data)",
              "butt_wiggle_s": [0.5, 2.0], "butt_wiggle_note": "hind paws tread alternately, rump sways side to side; no controlled study (E)",
              "gaze": "head leads eyes by 45-58 ms; head supplies ~78% of gaze shift (M, Ruhland2013)", "conf": "E"},
 "takeoff_angle_deg": {"high_ledge": [70, 85], "long_jump": [30, 45], "conf": "E", "src": ["physics"]},
}
landing = {
 "contact_order": "forelimbs first at heights <= 1.8 m; at 2.0 m hind can land first",
 "fore_to_hind_delay_ms": {"by_height_m": {"1.0": 60, "1.2": 30, "1.4": 28, "1.6": 23, "1.8": 17, "2.0": -10}, "conf": "M", "src": ["Wu2019"], "low_drop_estimate_ms": [40, 80]},
 "buffer_time_ms": {"fore": 47, "hind_by_height": {"1.0": 34, "1.6": 54, "2.0": 59}, "conf": "M", "src": ["Wu2019"]},
 "peak_vgrf_pct_bw_per_limb": {"30cm": {"fore": 76, "hind": 61}, "50cm": {"fore": 100, "hind": 83}, "70cm": {"fore": 112, "hind": 101}, "90cm": {"fore": 138, "hind": 119}, "conf": "M", "src": ["Wang2019"]},
 "joint_excursion_deg": {"1.0m": {"elbow": 68, "wrist": 50, "knee": 37, "ankle": 31}, "1.6m": {"elbow": 89, "wrist": 30, "knee": 74, "ankle": 43}, "2.0m": {"elbow": 98, "wrist": 46, "knee": 120, "ankle": 71}, "conf": "M", "src": ["Wu2019"]},
 "energy_absorption": {"elbow_j_per_kg": [7.8, 11.4], "wrist": [1.7, 2.6], "shoulder": [0.8, 1.8], "hip": [0.6, 7.0], "ankle": [0.3, 4.7], "knee": [0.1, 1.9],
                       "hind_share_by_height": {"1.0": 0.08, "1.4": 0.21, "1.6": 0.40, "2.0": 0.47}, "conf": "M", "src": ["Wu2019"]},
 "wu2019_design": {"n_cats": 5, "mass_kg": [3.6, 0.35], "heights_m": [1.0, 1.2, 1.4, 1.6, 1.8, 2.0], "protocol": "self-initiated jump-downs from platform onto pressure mat", "conf": "M", "src": ["Wu2019"]},
 "wu2019_peak_vgrf_n_per_kg": {"fore": {"1.0": 29.44, "1.2": 30.13, "1.4": 32.53, "1.6": 36.05, "1.8": 39.58, "2.0": 45.94}, "hind": {"1.0": 4.27, "1.2": 7.77, "1.4": 8.72, "1.6": 13.04, "1.8": 20.43, "2.0": 26.64}, "sd_fore": {"1.0": 8.39, "2.0": 11.34}, "sd_hind": {"1.0": 1.64, "2.0": 7.41}, "conf": "M", "src": ["Wu2019"], "note": "Wu Table 1, one fore (RF) and one hind (RH) limb, in N/kg: Wu's text confirms the unit (peak forces from a MatScan pressure plate at 150 Hz), so the fore peak at 1.0 m is about 3.0 BW (value / 9.81). Read from Wu's text by the landing work, which gates on it. Higher than Wang2019 at lower drops: Wang's passive drops from a flip board differ from Wu's self-initiated jumps"},
 "wang2019_design": {"n_cats": 7, "mass_kg": [4.0, 0.8], "heights_m": [0.3, 0.5, 0.7, 0.9], "protocol": "passive drop from flip board, 5 trials per height", "conf": "M", "src": ["Wang2019"]},
 "wang2019_peak_vgrf_pct_bw_mean_sd": {"fore_right": {"30cm": [76.51, 5.12], "50cm": [104.51, 9.23], "70cm": [117.47, 8.95], "90cm": [149.74, 9.57]}, "fore_left": {"30cm": [75.47, 7.83], "50cm": [94.64, 9.05], "70cm": [106.11, 7.04], "90cm": [125.77, 8.09]}, "hind_right": {"30cm": [60.79, 1.70], "50cm": [82.56, 2.5], "70cm": [98.81, 9.11], "90cm": [120.21, 7.66]}, "hind_left": {"30cm": [62.18, 1.53], "50cm": [83.77, 2.54], "70cm": [103.57, 8.64], "90cm": [117.92, 2.54]}, "conf": "M", "src": ["Wang2019"], "note": "Wang Table 2; fore > hind at every height; the fore_right/left asymmetry grows with height"},
 "wang2019_contact_area_cm2": {"fore": {"30cm": 5.71, "50cm": 6.11, "70cm": 6.65, "90cm": 7.3}, "hind": {"30cm": 7.67, "50cm": 8.25, "70cm": 9.97, "90cm": 9.64}, "conf": "M", "src": ["Wang2019"]},
 "wu2019_buffer_and_gap_ms_mean_sd": {"1.0": {"fore": [47.29, 1.56], "hind": [33.67, 4.27], "fore_to_hind": [60.0, 8.22]}, "1.2": {"fore": [46.18, 2.28], "hind": [40.33, 3.62], "fore_to_hind": [30.26, 6.31]}, "1.4": {"fore": [48.67, 1.09], "hind": [42.28, 1.91], "fore_to_hind": [27.57, 5.24]}, "1.6": {"fore": [47.33, 3.62], "hind": [53.67, 2.13], "fore_to_hind": [23.33, 7.10]}, "1.8": {"fore": [46.96, 1.33], "hind": [57.0, 5.84], "fore_to_hind": [17.42, 8.99]}, "2.0": {"fore": [48.21, 2.77], "hind": [59.19, 4.38], "fore_to_hind": [-10.0, 10.57]}, "conf": "M", "src": ["Wu2019"], "note": "Wu Table 2"},
 "wu2019_rom_deg_by_height": {"order": ["fore_paw_to_ground", "wrist", "elbow", "hind_paw_to_ground", "ankle", "knee"], "1.0": [52.03, 49.86, 68.25, 15.84, 30.64, 37.13], "1.2": [47.83, 34.16, 78.49, 20.51, 41.22, 56.75], "1.4": [45.82, 31.35, 80.93, 26.51, 42.52, 61.70], "1.6": [39.99, 30.41, 88.90, 32.61, 43.40, 73.90], "1.8": [37.18, 32.97, 90.12, 34.29, 43.62, 74.07], "2.0": [36.08, 46.08, 97.76, 46.70, 70.89, 120.26], "elbow_sd_1.0": 11.93, "conf": "M", "src": ["Wu2019"], "note": "Wu Table 3, range of motion during buffering, not touchdown or peak angles; touchdown/peak flexion angles are graphs only (Fig. 4) and shoulder/hip ROM are not reported"},
 "wu2019_joint_work_j_per_kg": {"order": ["wrist", "elbow", "shoulder", "ankle", "knee", "hip"], "1.0": [2.1696, 7.7547, 1.3223, 0.2714, 0.1552, 0.61], "1.2": [2.6243, 9.661, 1.0907, 0.6408, 0.1184, 1.0944], "1.4": [1.7404, 9.4252, 0.7686, 1.0496, 0.2508, 1.9049], "1.6": [2.1053, 9.6083, 1.2798, 1.9996, 1.9437, 4.6483], "1.8": [1.8471, 8.7272, 1.8247, 3.3068, 0.5844, 5.7561], "2.0": [2.524, 11.352, 1.2378, 4.7424, 1.4591, 6.9656], "conf": "M", "src": ["Wu2019"], "note": "Wu Table 4; elbow is the main fore-limb absorber, hip and knee grow with height"},
 "spine_in_landing": {"text": "Wu2019 suspects the second peak of the fore VGRF comes from spinal rotation; no spine angle is reported", "conf": "E", "src": ["Wu2019"], "note": "Zhang2014 (back flexion and energy numbers) not read"},
 "not_read": {"items": ["Zhang2014: back flexion angle and energy share", "McKinley1983: elbow extensor EMG onset relative to touchdown", "Prochazka1977: ankle EMG timing and 16-19 ms reflex latency", "touchdown joint angles by height (graphs only in Wu2019)"], "note": "paywalled or not located; pre_activation_ms below is a tag [E] and the dossier's 16-19 ms reflex latency is unverified"},
 "back": "back flexes and stores energy elastically during landing (Zhang2014, M qualitative)",
 "pre_activation_ms": q(-60, -100, -50, "E", ["Prochazka1977"], "extensor EMG starts before contact [E]: Prochazka1977 and McKinley1983 were not read, so the -60 ms (range -100 to -50) is an estimate; the 16-19 ms ankle reflex latency is unverified"),
 "fore_paw_to_ground_deg": {"1.0m": 52, "2.0m": 36}, "hind_paw_to_ground_deg": {"1.0m": 16, "2.0m": 47},
 "style": "stick low-horizontal-speed landings; run out high-speed ones into the next stride; shoulder-rolls are not cat behaviour",
}
righting = {
 "sequence": ["head rotates first (vestibular/visual)", "front half rotates with forelimbs tucked, hind extended", "rear half rotates with forelimbs extended, hind tucked", "back arches, all limbs reach, forelimbs slightly ahead"],
 "front_before_rear_ms": q(83, 72, 94, "M", ["Higurashi2026"], "anterior trunk finishes rotating this long before posterior trunk"),
 "drop_to_land_from_1m_s": q(0.333, 0.324, 0.342, "M", ["Higurashi2026"]),
 "righting_complete_s": q(0.25, 0.2, 0.3, "D", ["Higurashi2026", "physics"]),
 "min_height_m": q(0.3, 0.3, 1.0, "E", [], "commonly quoted; no accessible primary measurement"),
 "marey1894": {"sequence": "rotation acts first almost only on the forepart; when it has turned about 180 deg the hindpart turns", "forepart_turn_before_rear_deg": 180, "initial_state": "no rotation in the first instants of the fall", "mechanism": "forelegs tucked (small inertia), hindlegs extended; forepart then acts as fulcrum for the hindpart", "frame_rate_hz": 60, "conf": "M", "src": ["Marey1894"], "note": "read in full; the 180 deg is Marey's 'environ 180', not a measurement; no drop height or total time stated"},
 "front_rear_rotation_asymmetry": {"front_deg": 90, "rear_counter_deg": 10, "conf": "E", "src": ["KaneScher1969"], "note": "up to 90 front and as little as 10 back, from a secondary summary; Kane & Scher not read; McDonald 1955 (front angle larger than rear) not read"},
 "min_height_evidence": {"anecdote": "Maxwell: a cat dropped from about two inches onto a table or bed still lands on its feet", "unsourced_claim_m": 0.9, "conf": "E", "src": ["Maxwell1894"], "note": "no primary study of minimum righting height was found; 0.3 m (min_height_m) and 0.9 m (an uncited encyclopaedia line) are both unverified"},
 "high_fall_survival": {"n": 119, "survival": 0.965, "mean_fall_storeys": 4, "terminal_speed_note": "about 100 km/h after five storeys for a 4 kg cat in horizontal posture", "conf": "M", "src": ["Vnuk2004"]},
 "not_read": {"items": ["KaneScher1969", "Nguyen2022", "Higurashi2026 primary (timings via press coverage)", "McDonald1955/1960", "Magnus1922 head-righting latency", "Fredrickson1989", "Whitney & Mehlhaff 1987"], "note": "no righting duration, total rotation per half or minimum height from a read primary source"},
 "spine": "thoracic segment twists (ROM ~3x lumbar, low stiffness); lumbar stiff, follows",
 "tail_required": False, "tail_note": "tailless and tailed cats right equally (McDonald 1960, Fredrickson 1989)",
 "terminal_posture": "after ~5+ storeys: limbs spread horizontally, body flattened; terminal velocity ~27 m/s (E)",
 "src": ["KaneScher1969", "Jusufi2011", "Higurashi2026", "WhitneyMehlhaff1987", "Vnuk2004"],
}
turning = {
 "lean_deg": {"formula": "atan(v^2/(r g)) = atan(v*omega/g)", "friction_limit_deg": 45, "conf": "D", "src": ["physics"]},
 "speed_vs_turn": "fast animals slow before tight turns; total (fore-aft + lateral) force stays ~constant (cheetah, M); peak limb force rises >50% in bends (greyhound, M)",
 "spine": "lateral flexion <5 deg per joint; most visible bend is torsion in T4-T11 plus scapular protraction on the outside; C-curve in tight pivots",
 "head_lead": {"head_before_eyes_ms": [45, 58], "head_before_trunk_s": [0.05, 0.2], "conf": "E", "note": "head-before-eyes M (Ruhland2013); head-before-trunk is transferred from human/footage"},
 "tail": "counter-swings to the outside of turns and in roll; cheetah tail flicks ~17 rad/s (Patel2016)",
 "src": ["physics", "WilsonJW2013", "UsherwoodWilson2005", "Ruhland2013", "MacphersonYe1998", "Patel2016"],
}
tail = {
 "vertebrae": [20, 24], "length_m": [0.25, 0.30], "mass_fraction": q(0.02, 0.015, 0.025, "E", []),
 "muscles": "six paired muscles (sacrocaudalis dorsalis medialis/lateralis, coccygeus medialis/lateralis, sacrocaudalis ventralis medialis/lateralis); lateral pairs act via long tendons for fast strong moves",
 "balance": "swings opposite to beam displacement to recentre hips; falls 4.6% intact vs 16.1% after transection at 2.5 cm perturbation",
 "posture": {"relaxed_walk": "raised, tip curved (tail-up = affiliative signal)", "trot_gallop": "near horizontal, following spine wave", "stalk": "low, still, tip twitching", "beam": "raised"},
 "src": ["Wada1994", "Walker1998", "CafazzoNatoli2009"],
}

checks = [
 {"id": "bone_ratio_brachial", "metric": "radius length / humerus length", "min": 0.90, "max": 1.0, "src": ["Poradowski2024", "Rahmati2024"]},
 {"id": "bone_ratio_crural", "metric": "tibia length / femur length", "min": 1.0, "max": 1.10, "src": ["Poradowski2024", "Prilutsky2022"]},
 {"id": "bone_ratio_hind_fore", "metric": "(femur+tibia+metatarsus+hind digits) / (humerus+radius+metacarpus+fore digits)", "min": 1.30, "max": 1.45, "src": ["DayJayne2007"]},
 {"id": "humerus_over_shoulder_hip", "metric": "humerus / shoulder-hip joint distance", "min": 0.27, "max": 0.33, "src": ["Poradowski2024", "DayJayne2007"]},
 {"id": "femur_over_shoulder_hip", "metric": "femur / shoulder-hip joint distance", "min": 0.29, "max": 0.35, "src": ["Poradowski2024", "DayJayne2007"]},
 {"id": "stance_withers_height", "metric": "scapula top height standing, m", "min": 0.234, "max": 0.285, "src": ["Poradowski2024"]},
 {"id": "stance_hip_height", "metric": "hip joint height standing, m", "min": 0.22, "max": 0.25, "src": ["DayJayne2007", "Maas2010"]},
 {"id": "stance_shoulder_joint_height", "metric": "shoulder joint height standing, m", "min": 0.17, "max": 0.20, "src": ["DayJayne2007"]},
 {"id": "stance_elbow_deg", "metric": "elbow included angle at rest", "min": 120, "max": 135, "src": ["DayJayne2007"]},
 {"id": "stance_carpus_deg", "metric": "carpus angle at rest (180 straight)", "min": 170, "max": 195, "src": ["DayJayne2007"]},
 {"id": "stance_stifle_deg", "metric": "stifle included angle at rest", "min": 108, "max": 130, "src": ["DayJayne2007"]},
 {"id": "stance_hock_deg", "metric": "hock included angle at rest", "min": 108, "max": 122, "src": ["DayJayne2007"]},
 {"id": "stance_humerus_seg_deg", "metric": "humerus angle from vertical at rest (+ distal forward)", "min": -50, "max": -35, "src": ["DayJayne2007"]},
 {"id": "stance_femur_seg_deg", "metric": "femur angle from vertical at rest (+ distal forward)", "min": 5, "max": 25, "src": ["DayJayne2007"]},
 {"id": "stance_scapula_tilt_deg", "metric": "scapular spine from vertical, top behind glenoid", "min": 15, "max": 30, "src": ["MacphersonYe1998"]},
 {"id": "rom_all_joints", "metric": "every sampled joint angle within passive ROM (joint_rom) across all gait frames", "min": 0, "max": 0, "unit": "violations", "src": ["Jaeger2007"]},
 {"id": "walk_stride_length_at_0.6", "metric": "stride length at 0.6 m/s, m", "min": 0.40, "max": 0.49, "src": ["Halbertsma1983", "GalvezLopez2011", "Verdugo2013"]},
 {"id": "walk_frequency_at_0.6", "metric": "stride frequency at 0.6 m/s, Hz", "min": 1.2, "max": 1.6, "src": ["Halbertsma1983", "GalvezLopez2011"]},
 {"id": "walk_swing_s", "metric": "swing duration at 0.6 m/s, s", "min": 0.20, "max": 0.40, "src": ["GalvezLopez2011", "Verdugo2013"]},
 {"id": "walk_duty_hind", "metric": "hind duty factor at 0.6 m/s", "min": 0.55, "max": 0.70, "src": ["Halbertsma1983", "Verdugo2013", "Maas2010"]},
 {"id": "walk_duty_fore_minus_hind", "metric": "fore duty - hind duty at walk", "min": 0.0, "max": 0.08, "src": ["Halbertsma1983", "TreadmillPressure2025"]},
 {"id": "walk_LF_phase", "metric": "LF touchdown phase relative to LH", "min": 0.15, "max": 0.27, "src": ["GalvezLopez2011"]},
 {"id": "walk_RH_phase", "metric": "RH touchdown phase", "min": 0.45, "max": 0.55, "src": ["GalvezLopez2011"]},
 {"id": "walk_step_width", "metric": "lateral distance between left and right paw prints, m", "min": 0.02, "max": 0.05, "src": ["TreadmillPressure2025"]},
 {"id": "walk_register", "metric": "hind print minus ipsilateral fore print, fore-aft, fraction of stride (+ = hind ahead)", "min": -0.05, "max": 0.15, "src": ["GalvezLopez2011"]},
 {"id": "foot_slip_stance", "metric": "max horizontal displacement of a planted paw during stance, m", "min": 0.0, "max": 0.003, "conf": "E", "src": [], "note": "zero-slip kinematics target [E]"},
 {"id": "walk_paw_clearance", "metric": "peak toe height during swing at walk, m", "min": 0.01, "max": 0.04, "conf": "E", "src": []},
 {"id": "walk_com_bob_pp", "metric": "pelvis vertical peak-to-peak at walk, m", "min": 0.008, "max": 0.025, "src": ["Halbertsma1983"]},
 {"id": "walk_shoulder_bob_pp", "metric": "withers vertical peak-to-peak at walk, m", "min": 0.015, "max": 0.030, "src": ["Zubair2016"]},
 {"id": "walk_head_vertical_pp", "metric": "head vertical peak-to-peak at walk, m (must be < withers p-p)", "min": 0.005, "max": 0.02, "src": ["Zubair2016"]},
 {"id": "walk_head_pitch_pp", "metric": "head pitch peak-to-peak at walk, deg", "min": 1, "max": 5, "src": ["Zubair2016"]},
 {"id": "walk_spine_pitch_pp", "metric": "pelvis-to-chest sagittal flex peak-to-peak at walk/trot, deg", "min": 0, "max": 5, "src": ["English1980"]},
 {"id": "walk_trot_transition", "metric": "speed of walk->trot switch, m/s", "min": 0.9, "max": 1.2, "src": ["AfeltKasicki1975", "vanderMeche1976"]},
 {"id": "trot_duty", "metric": "duty factor at 1.5 m/s", "min": 0.38, "max": 0.55, "src": ["AfeltKasicki1975", "Halbertsma1983"]},
 {"id": "trot_diagonal_sync", "metric": "|phase(RF) - phase(LH)| at trot", "min": 0.0, "max": 0.06, "src": ["AfeltKasicki1975"]},
 {"id": "trot_frequency", "metric": "stride frequency at 1.5-2 m/s, Hz", "min": 2.2, "max": 2.9, "src": ["AfeltKasicki1975"]},
 {"id": "trot_gallop_transition", "metric": "speed of trot->gallop switch, m/s", "min": 1.8, "max": 3.5, "src": ["vanderMeche1976", "Wisleder1990"]},
 {"id": "gallop_frequency", "metric": "stride frequency in gallop, Hz", "min": 2.5, "max": 4.0, "src": ["vanderMeche1976", "Halbertsma1983"]},
 {"id": "gallop_duty", "metric": "duty factor in gallop (2.0-2.6 m/s)", "min": 0.29, "max": 0.44, "speed_spans_mps": [[2.0, 2.6]], "conf": "D", "src": ["AfeltKasicki1975"], "note": "recomputed from AfeltKasicki1975 stance 120-140 ms and swing 180-300 ms at ~2.2 m/s (1-2 springing strides): 120/(120+300)=0.286 to 140/(140+180)=0.438; scoped to 2.0-2.6 m/s; no read primary covers higher speeds"},
 {"id": "gallop_hind_sep", "metric": "phase separation of the two hind touchdowns (rotary)", "min": 0.06, "max": 0.16, "conf": "E", "src": ["Wetzel1977"], "note": "unverified secondary summary of Norgren1977/Eisenstein1977 [not read]"},
 {"id": "gallop_fore_sep", "metric": "phase separation of the two fore touchdowns", "min": 0.18, "max": 0.30, "conf": "E", "src": ["Wetzel1977"], "note": "unverified secondary summary of Norgren1977/Eisenstein1977 [not read]"},
 {"id": "halfbound_hind_sep", "metric": "phase separation of hind touchdowns in half-bound", "min": 0.0, "max": 0.04, "conf": "E", "src": ["Wetzel1977"], "note": "unverified secondary summary of Norgren1977/Eisenstein1977 [not read]"},
 {"id": "gallop_com_bob_pp", "metric": "pelvis vertical peak-to-peak in gallop, m", "min": 0.04, "max": 0.08, "src": ["Halbertsma1983"]},
 {"id": "gallop_spine_pitch_pp", "metric": "pelvis-to-chest sagittal excursion in gallop, deg", "min": 20, "max": 45, "conf": "E", "src": ["English1980"]},
 {"id": "gait_track_f", "metric": "|measured stride frequency / commanded-law frequency at the measured speed - 1| (rhythm tracking, physcat)", "min": 0.0, "max": 0.05, "conf": "E", "src": [], "note": "design physcat-measured-gait §8 G2: measured f within 5% of f(v) at the measured mean speed; G4 holds relax it to 10% [E]"},
 {"id": "gait_track_duty", "metric": "max over girdles |measured duty - commanded-law duty at the measured speed| (rhythm tracking, physcat)", "min": 0.0, "max": 0.05, "conf": "E", "src": [], "note": "design physcat-measured-gait §8 G2: measured duty per girdle within 0.05 of d(v); G4 holds relax it to 0.07 [E]"},
 {"id": "gait_track_phase", "metric": "max over legs, circular |measured touchdown phase - graph phase| (rhythm tracking, physcat)", "min": 0.0, "max": 0.05, "conf": "E", "src": [], "note": "design physcat-measured-gait §8 G2: touchdown phases within 0.05 (circular) of the graph; G4 holds relax it to 0.07 [E]"},
 {"id": "speed_track", "metric": "|mean speed over the steady window / commanded speed - 1| (physcat)", "min": 0.0, "max": 0.10, "conf": "E", "src": [], "note": "design physcat-measured-gait §8 G2 and G4: mean speed within 10% of the commanded speed"},
 {"id": "crouch_hip_height_ratio", "metric": "hip height in crouched walk / standing", "min": 0.5, "max": 0.75, "src": ["Trank1996"]},
 {"id": "crouch_stride_scale", "metric": "crouched-walk stride / normal stride at same speed", "min": 0.85, "max": 1.05, "src": ["Trank1996"]},
 {"id": "stalk_speed", "metric": "stalk speed, m/s", "min": 0.05, "max": 0.3, "conf": "E", "src": []},
 {"id": "jump_takeoff_speed", "metric": "max take-off speed, m/s", "min": 2.9, "max": 4.1, "src": ["HarrisSteudel2002"]},
 {"id": "jump_launch_duration", "metric": "hind extension (launch) duration, s", "min": 0.10, "max": 0.20, "src": ["Zajac1981"]},
 {"id": "jump_gravity", "metric": "vertical acceleration in flight, m/s^2 (ballistic)", "min": 9.3, "max": 10.3, "src": ["physics"], "note": "non-physical gravity multipliers make arcs read as game-y"},
 {"id": "landing_fore_first", "metric": "fore touchdown precedes hind (s) for drops <= 1.5 m", "min": 0.015, "max": 0.08, "src": ["Wu2019"]},
 {"id": "landing_fore_buffer", "metric": "fore buffering duration, s", "min": 0.035, "max": 0.06, "src": ["Wu2019"]},
 {"id": "righting_front_before_rear", "metric": "front-half rotation completes before rear, s", "min": 0.06, "max": 0.10, "src": ["Higurashi2026"]},
 {"id": "righting_total", "metric": "time to complete righting from inverted drop, s", "min": 0.2, "max": 0.33, "src": ["Higurashi2026"]},
 {"id": "jump_takeoff_angle_ledge", "metric": "take-off velocity angle above horizontal for a high-ledge jump, deg", "min": 70, "max": 85, "conf": "E", "src": [], "note": "NOT_SCORED; [E] physics, no read measurement"},
 {"id": "jump_apex_matches_takeoff", "metric": "|apex rise of the centre of mass - v_vertical^2/2g|, m", "min": 0.0, "max": 0.03, "src": ["physics"], "note": "NOT_SCORED; ballistic consistency"},
 {"id": "landing_peak_vgrf_fore_30cm", "metric": "peak vertical GRF of one fore limb after a 0.3 m drop, BW", "min": 0.67, "max": 0.82, "src": ["Wang2019"], "note": "NOT_SCORED; union of left/right mean +- SD, 7 cats"},
 {"id": "landing_peak_vgrf_hind_30cm", "metric": "peak vertical GRF of one hind limb after a 0.3 m drop, BW", "min": 0.59, "max": 0.64, "src": ["Wang2019"], "note": "NOT_SCORED; union of left/right mean +- SD"},
 {"id": "landing_peak_vgrf_fore_90cm", "metric": "peak vertical GRF of one fore limb after a 0.9 m drop, BW", "min": 1.17, "max": 1.59, "src": ["Wang2019"], "note": "NOT_SCORED; union of left/right mean +- SD"},
 {"id": "landing_peak_vgrf_hind_90cm", "metric": "peak vertical GRF of one hind limb after a 0.9 m drop, BW", "min": 1.15, "max": 1.28, "src": ["Wang2019"], "note": "NOT_SCORED; union of left/right mean +- SD"},
 {"id": "landing_elbow_rom_1m", "metric": "elbow range of motion during fore buffering after a 1.0 m drop, deg", "min": 56, "max": 80, "src": ["Wu2019"], "note": "NOT_SCORED; mean 68.25 +- SD 11.93, 5 cats"},
 {"id": "landing_preactivation_lead", "metric": "extensor activation lead before touchdown, s", "min": 0.05, "max": 0.10, "conf": "E", "src": [], "note": "NOT_SCORED; [E]: McKinley1983 and Prochazka1977 not read"},
 {"id": "righting_front_turn_before_rear", "metric": "front-half rotation when the rear half starts to turn, deg", "min": 150, "max": 210, "conf": "E", "src": ["Marey1894"], "note": "NOT_SCORED; Marey's 'about 180' read as a band, tagged [E]"},
 {"id": "anatomy31_mass_sum", "metric": "sum of the 31 segments' mass fractions", "min": 0.995, "max": 1.005, "src": ["HoyZernicke1985"], "note": "NOT_SCORED; a table check, tested in src/physcat/anatomy31.rs"},
 {"id": "anatomy31_trunk_mass_share", "metric": "mass share of the lumbar and thoracic segments", "min": 0.54, "max": 0.555, "src": ["HoyZernicke1985"], "note": "NOT_SCORED; Hoy & Zernicke trunk 54.7%, MASSES 54.8%"},
 {"id": "anatomy31_thoracic_torsion_deg", "metric": "torsion range of the thoracic segments (T4-T11), deg", "min": 150, "max": 210, "src": ["MacphersonYe1998"], "note": "NOT_SCORED; 180 deg total over T4-T11, a table check"},
 {"id": "turn_lean", "metric": "|lean - atan(v*omega/g)| deg", "min": 0, "max": 5, "src": ["physics"]},
 {"id": "spine_lateral_per_joint", "metric": "lateral bend per spine joint, deg (more = torsion should carry it)", "min": 0, "max": 5, "src": ["MacphersonYe1998"]},
]

# ---------------- anatomy31: the 31-body cat's segment table ----------------
# Engine-neutral: masses, centres, principal radii of gyration, joint axes, ranges and passive stiffness for the 31
# bodies of the physics cat (15 axial + 16 limb, the layout benches/physcat_scale tried). Every row says where it
# came from; where no paper we hold gives a value, it is [E] and the rule is in `note`.
SOURCES.update({
 "HoyZernicke1985": "Hoy MG, Zernicke RF (1985) Modulation of limb dynamics in the swing phase of locomotion. J Biomech 18:49-60. doi:10.1016/0021-9290(85)90044-2 [paper not read: values via MinettiRuggiero2022 Table 2 and Rahmati2024 Table 3, as src/telemetry/joints.rs MASSES records]",
 "MinettiRuggiero2022": "Minetti AE, Ruggiero L (2022) Inertial biometry from 3D body meshes (cat mesh, compared with Hoy & Zernicke 1985) [paper not re-read here: values as recorded in src/telemetry/joints.rs MASSES]",
 "Boszczyk2001": "Boszczyk BM, Boszczyk AA, Putz R (2001) Comparative and functional anatomy of the mammalian lumbar spine. Anat Rec 264:157-168 [NOT READ: no value taken]",
 "Galis2014": "Galis F et al. (2014) Fast running restricts evolutionary change of the vertebral column in mammals. PNAS 111:11401 [NOT READ: it is about vertebral counts, not stiffness; no value taken]",
 "WadaSpine": "Wada et al. on cat spine stiffness: the paper was not identified (Wada1994 is the tail-muscle paper) [NOT READ: no value taken]",
})
CARRIER = 0.25   # body.rs CARRIER_SHARE [E]
LONG = 0.35      # body.rs LONG_AXIS_GYRATION_SHARE [E]
M18 = "HoyZernicke1985 via MinettiRuggiero2022 (src/telemetry/joints.rs MASSES)"
B = {b[0]: b[4] for b in bones}   # rig lengths by bone
SPINE_LEN = {k: v["value"] for k, v in vertebrae["region_length_m"].items()}
Lv = SPINE_LEN["lumbar"] / 7
def part(name, frac, com, k, length, share=1.0):
    return {"name": name, "mass_fraction": round(frac * share, 6), "com_fraction": com, "gyration_over_length": k, "length_m": round(length, 5)}
segs31 = []
MASS_S = {"conf": "D", "src": ["HoyZernicke1985", "MinettiRuggiero2022"]}
TRUNK_SPLIT = {"conf": "E", "src": ["HoyZernicke1985"], "note": "Hoy&Zernicke give the trunk whole (54.7%); each region is split between its segments by length (no source splits it)"}
def dof(name, axis, lo, hi, rest=0.0, conv="column", k=None):
    d = {"name": name, "axis": axis, "convention": conv, "lo_deg": round(lo, 2), "hi_deg": round(hi, 2), "rest_deg": round(rest, 2)}
    d["stiffness_nm_per_rad"] = None if k is None else round(k, 3)
    return d
# (id, region, parent, vertebrae, joints, length, mass row, row k, row length, row mass, pitch(per-joint R, ventral share, stance/joint), lateral R, torsion/joint, src notes)
AX = [
 ("pelvis", "lumbar", None, "S1-S3, L7", 0, SPINE_LEN["sacrum"] + Lv),
 ("lumbar_1", "lumbar", "pelvis", "L6-L5", 2, 2 * Lv),
 ("lumbar_2", "lumbar", "lumbar_1", "L4-L3", 2, 2 * Lv),
 ("lumbar_3", "lumbar", "lumbar_2", "L2-L1", 2, 2 * Lv),
 ("thorax_1", "thorax", "lumbar_3", "T13-T7", 7, SPINE_LEN["thoracic"] * 7 / 13),
 ("thorax_2", "thorax", "thorax_1", "T6-T1", 6, SPINE_LEN["thoracic"] * 6 / 13),
 ("neck_1", "neck", "thorax_2", "C7-C5", 3, SPINE_LEN["cervical"] * 3 / 7),
 ("neck_2", "neck", "neck_1", "C4-C1", 4, SPINE_LEN["cervical"] * 4 / 7),
 ("head", "head", "neck_2", "skull", 1, B["skull"]),
] + [(f"tail_{i+1}", "tail", "pelvis" if i == 0 else f"tail_{i}", f"Cd{a}-Cd{b}", n, SPINE_LEN["tail"] / 6)
     for i, (a, b, n) in enumerate([(1, 3, 3), (4, 6, 3), (7, 9, 3), (10, 12, 3), (13, 16, 4), (17, 20, 4)])]
# per joint a segment spans: (stance deg, sagittal range deg, share of the range on the ventral side of stance)
J_ = lambda n, st, R, vs: [(st, R, vs)] * n
JOINTS31 = {
 "lumbar_1": J_(2, 3, 10, 0.85), "lumbar_2": J_(1, 3, 10, 0.85) + J_(1, 0, 10, 0.5), "lumbar_3": J_(2, 0, 10, 0.5),
 "thorax_1": J_(1, 0, 12, 0.5) + J_(3, -12, 15, 0.33) + J_(1, 0, 15, 0.5) + J_(2, 8, 15, 0.5),
 "thorax_2": J_(6, 8, 15, 0.5),
 "neck_1": J_(2, 8, 20, 0.5) + J_(1, 0, 18, 0.5), "neck_2": J_(4, 0, 15, 0.5),
}
# region: (mass fraction of the MASSES row, gyration/length, per-joint sagittal range, ventral share, stance deg per joint,
#          lateral range per joint, torsion per joint, src)
REG = {
 "lumbar": (0.240, 0.295, 10, 0.85, 3, 5, 4, "rear trunk"),
 "thorax": (0.308, 0.295, 15, 0.33, -12, 5, 25.7, "front trunk"),
 "neck": (0.049, 0.323, 18, 0.5, 8, 5, 30, "neck"),
 "head": (0.079, 0.264, 97, 0.5, 0, 0, 10, "head"),
 "tail": (0.020, 0.289, 40, 0.5, 0, 40, 4, "tail"),
}
def axial_rows():
    out = []
    reg_len = {}
    for (i, r, p, v, n, L) in AX: reg_len[r] = reg_len.get(r, 0) + L
    for (i, r, p, v, n, L) in AX:
        mfrac, k, rs, vs, st, lat, tor, _ = REG[r]
        m = mfrac * L / reg_len[r]
        npiece = sum(1 for a in AX if a[1] == r)
        section = max(k * k - 1 / 12, 0) * reg_len[r] ** 2
        kt2 = (k * reg_len[r]) ** 2 if npiece == 1 else section + L * L / 12
        kt = math.sqrt(kt2); kl = LONG * kt
        out.append((i, r, p, v, n, L, m, kt, kl))
    return out
ax_rows = axial_rows()
mass_of = {a[0]: a[6] for a in ax_rows}
G = 9.81
# carried mass and its lever (1-D along the spine from each hinge) for the passive-stiffness rule
fore_limb = 2 * (0.0215 + 0.0275 + 0.013 + 0.006)
hind_limb = 2 * (0.050 + 0.024 + 0.010)
order = [a[0] for a in ax_rows]
def subtree(i):
    kids = [a[0] for a in ax_rows if a[2] == i]
    s = [i]
    for k_ in kids: s += subtree(k_)
    return s
def passive(i, R_rad_half):
    # lever: spine length from this hinge to the carried centre, along the chain
    chain = {a[0]: a[5] for a in ax_rows}
    lev = 0.0; wsum = 0.0
    pos = 0.0
    def walk(j, at):
        nonlocal lev, wsum
        mj = mass_of[j] + (fore_limb if j == "thorax_2" else 0)
        lev += mj * (at + chain[j] / 2); wsum += mj
        for a in ax_rows:
            if a[2] == j:
                walk(a[0], at + chain[j])
    walk(i, 0.0)
    lever = lev / wsum
    return 0.5 * wsum * 4.0 * G * lever / R_rad_half
for (i, r, p, v, n, L, m, kt, kl) in ax_rows:
    mfrac, k, rs, vs, st, lat, tor, rname = REG[r]
    row = {"id": i, "name": i, "region": r, "parent": p, "side": None, "vertebrae": v, "intervertebral_joints": n,
           "length_m": round(L, 5), "mass_fraction": round(m, 6),
           "com_from_proximal_m": round(L / 2, 5),
           "radii_of_gyration_m": [round(kl, 5), round(kt, 5), round(kt, 5)],
           "parts": [{"name": rname, "mass_fraction": round(m, 6), "note": "row share by length"}],
           "conf": {"mass": TRUNK_SPLIT if r in ("lumbar", "thorax") else MASS_S,
                    "com": {"conf": "E", "src": [], "note": "mid-segment, as MASSES for the same rows"},
                    "inertia": {"conf": "E", "src": ["MinettiRuggiero2022"], "note": f"row gyration {k} x row length, split into segments (cross-section term kept, each piece its own rod term); long axis {LONG} of the piece's transverse (body.rs)"}}}
    if p is None:
        row["dofs"] = []
        row["conf"]["rom"] = {"conf": "D", "src": [], "note": "root body: no hinge (L7/S1 stance -7 deg per Macpherson is inside it)"}
        segs31.append(row); continue
    J = max(n, 1)
    if r == "head":
        half = 48.5
        pitch = dof("pitch", [1, 0, 0], -half, half, 0.0)
        yaw = dof("yaw", [0, 1, 0], -10, 10, 0.0)
        roll = dof("roll", [0, 0, 1], -10, 10, 0.0)
        rom_conf = {"conf": "M", "src": ["Graf1995"], "note": "atlanto-occipital total 90-105 deg (M), centred on the rest head pose (E); lateral/axial ranges E, atlanto-axial roll not read"}
        R = 97
    else:
        if r == "tail":
            R = min(rs * J, 120)
            pitch = dof("pitch", [1, 0, 0], -R / 2, R / 2, 0.0)
            yaw = dof("yaw", [0, 1, 0], -R / 2, R / 2, 0.0)
            roll = dof("roll", [0, 0, 1], -tor * J / 2, tor * J / 2, 0.0)
            rom_conf = {"conf": "E", "src": ["Wada1994"], "note": "joint_rom.tail 15-25 deg per proximal joint x joints spanned (20 used, either way; capped at 120 total); roll E"}
        else:
            stance = lo = hi = 0.0
            for (js, rj, vj) in JOINTS31[i]:
                stance += js; lo += js - rj * vj; hi += js + rj * (1 - vj)
            pitch = dof("pitch", [1, 0, 0], lo, hi, stance)
            yaw = dof("yaw", [0, 1, 0], -lat * J, lat * J, 0.0)
            tj = tor * {"thorax_1": 4, "thorax_2": 3}.get(i, J)
            roll = dof("roll", [0, 0, 1], -tj / 2, tj / 2, 0.0)
            rom_conf = {"conf": "M" if r == "thorax" else "E", "src": ["MacphersonYe1998"] + (["Higurashi2026"] if r == "thorax" else []),
                        "note": "per joint (stance, range, ventral share) from MacphersonYe1998: stance curvature M (L4-L7 +3, T10-T13 -12 with peak -17, T9-C6 +8), sagittal range 10-20 per joint E (figures); summed over the joints a segment spans; lateral 5 deg per joint each way (M, a limit); torsion 180 deg total over T4-T11 (M) shared 4+3 joints, elsewhere E (Boszczyk2001 not read)"}
    half_rad = lambda d: math.radians(max(d["hi_deg"] - d["rest_deg"], d["rest_deg"] - d["lo_deg"], 1.0))
    k_ = passive(i, half_rad(pitch))
    pitch["stiffness_nm_per_rad"] = round(k_, 3); yaw["stiffness_nm_per_rad"] = round(k_, 3); roll["stiffness_nm_per_rad"] = round(k_ * 0.5, 3)
    row["dofs"] = [pitch, yaw, roll]
    row["conf"]["rom"] = rom_conf
    row["conf"]["stiffness"] = {"conf": "E", "src": [], "note": "no cat value read (Boszczyk2001, Galis2014, WadaSpine not read). Rule: passive torque at the end of a range = half the weight moment of everything carried (mass x g x lever along the spine), so k = 0.5 m g lever / half-range; roll half of that; damping ratio 0.5"}
    row["damping_ratio"] = 0.5
    segs31.append(row)
# limbs: (row, mass fraction, com, k, length) per MASSES; lumped into the 16 limb bodies as body.rs does
LIM = {
 "scapula": [("scapula", 0.0215, 0.477, 0.408, B["scapula"])],
 "humerus": [("upper arm", 0.0275, 0.488, 0.293, B["humerus"])],
 "forearm": [("forearm", 0.013, 0.454, 0.308, B["radius_ulna"]), ("fore paw", 0.006, 0.5, 0.318, B["carpus_metacarpus"] + B["fore_digits"])],
 "femur": [("thigh", 0.050, 0.443, 0.516, B["femur"])],
 "tibia": [("leg", 0.024, 0.423, 0.341, B["tibia_fibula"])],
 "tarsus": [("hind foot", 0.010, 0.5, 0.325, B["tarsus_metatarsus"] + B["hind_digits"])],
}
def lumped(name, share=1.0, only=None):
    rows = LIM[name]
    offs = 0.0; ps = []
    for (pn, f, c, k, L) in rows:
        ps.append((pn, f * share, offs + c * L, k * L, L)); offs += L
    # forearm segment: paw follows the forearm row; origin at its proximal joint
    m = sum(p[1] for p in ps); com = sum(p[1] * p[2] for p in ps) / m
    kt2 = sum(p[1] * (p[3] ** 2 + (p[2] - com) ** 2) for p in ps) / m
    kl2 = sum(p[1] * (LONG * p[3]) ** 2 for p in ps) / m
    return m, com, math.sqrt(kt2), math.sqrt(kl2), [{"name": p[0], "mass_fraction": round(p[1], 6), "com_from_segment_proximal_m": round(p[2], 5), "length_m": round(p[4], 5), "gyration_transverse_m": round(p[3], 5)} for p in ps], offs
LIMBROM = {  # joint_rom key, rest_pose key
 "shoulder": ("shoulder", "shoulder"), "elbow": ("elbow", "elbow"), "carpus": ("carpus", "carpus"),
 "hip": ("hip", "hip"), "stifle": ("stifle", "stifle"), "tarsus": ("tarsus", "hock"),
}
JOINTS_OF = {"humerus": "shoulder", "forearm": "elbow", "femur": "hip", "tibia": "stifle", "tarsus": "tarsus"}
rp = rest_pose["joints_deg"]
def limb_dof(seg):
    if seg == "scapula":
        return [dof("pitch", [1, 0, 0], -17.5, 17.5, 0.0, "from_rest", None)], {"conf": "E", "src": ["BoczekFuncke1996", "English1978"], "note": "scapular rotation 25-35 deg total (joint_rom.scapula), centred on rest"}
    j = JOINTS_OF[seg]; rk, pk = LIMBROM[j]
    rr = rom[rk]; rest = rp[pk]["value"]
    d = dof("pitch", [1, 0, 0], rr["flexion_deg"], rr["extension_deg"], rest, "included")
    return [d], {"conf": "M", "src": ["Jaeger2007", "DayJayne2007"], "note": "goniometric included angle (180 straight), min = full flexion, max = full extension; rest from rest_pose.joints_deg." + (" Rest E." if rp[pk]["conf"] == "E" else "")}
PARENT = {"scapula": "thorax_2", "fore_carrier": "scapula_{side}", "humerus": "fore_carrier_{side}", "forearm": "humerus_{side}",
          "hind_carrier": "pelvis", "femur": "hind_carrier_{side}", "tibia": "femur_{side}", "tarsus": "tibia_{side}"}
for side in ("l", "r"):
    for (limb, names) in (("fore", ["scapula", "fore_carrier", "humerus", "forearm"]), ("hind", ["hind_carrier", "femur", "tibia", "tarsus"])):
        for nm in names:
            if nm.endswith("carrier"):
                base = "humerus" if limb == "fore" else "femur"
                m, com, kt, kl, parts, L = lumped(base, CARRIER)
                parts = [dict(p, name=p["name"] + " (carrier share)") for p in parts]
                dofs = [dof("abduction", [0, 0, 1], -20.0, 40.0, 0.0, "from_rest")]
                rom_c = {"conf": "E", "src": [], "note": "ab/adduction 40 out, 20 in from rest: joint_rom has none (body.rs [E]); the carrier is the abduction link and takes 25% of the upper limb row (body.rs CARRIER_SHARE, E)"}
                row_len = B["humerus"] if limb == "fore" else B["femur"]
                share_note = "carrier"
                mass_conf = {"conf": "E", "src": ["HoyZernicke1985"], "note": "25% of the upper-limb row (E); the rest goes to the humerus/femur body"}
            else:
                share = (1 - CARRIER) if nm in ("humerus", "femur") else 1.0
                m, com, kt, kl, parts, L = lumped(nm, share)
                dofs, rom_c = limb_dof(nm)
                mass_conf = MASS_S
            segs31.append({
                "id": f"{nm}_{side}", "name": f"{nm}_{side}", "region": limb + "limb", "parent": PARENT[nm].format(side=side),
                "side": side, "vertebrae": None, "intervertebral_joints": 0,
                "length_m": round(L if not nm.endswith("carrier") else row_len, 5), "mass_fraction": round(m, 6), "com_from_proximal_m": round(com, 5),
                "radii_of_gyration_m": [round(kl, 5), round(kt, 5), round(kt, 5)], "parts": parts, "dofs": dofs,
                "conf": {"mass": mass_conf, "com": {"conf": "M" if nm in ("scapula", "humerus", "forearm", "femur", "tibia") else "E", "src": ["HoyZernicke1985", "Rahmati2024"], "note": "Hoy&Zernicke via Rahmati2024 / MinettiRuggiero2022; mid-segment where no value (E)"},
                         "inertia": {"conf": "D", "src": ["HoyZernicke1985", "Rahmati2024", "MinettiRuggiero2022"], "note": "radius of gyration x row length, rod-like; long axis 0.35 of transverse (E); lumped parts shifted to the segment's centre"},
                         "rom": rom_c,
                         "stiffness": {"conf": "E", "src": [], "note": "limb joints are muscle-driven (src/physcat/muscle.rs); no passive torque value read, none given"}}})
# the 18-body cat's lumps, for the tests
LUMPS18 = {
 "rear": [a[0] for a in AX if a[1] in ("lumbar", "tail")],
 "front": [a[0] for a in AX if a[1] in ("thorax", "neck", "head")],
}
anatomy31 = {
 "definition": "31 rigid bodies: 15 axial (pelvis root, 3 lumbar, 2 thoracic, 2 neck, head, 6 tail) and 16 limb (per leg 4: scapula, carrier, humerus, forearm+paw for fore; carrier, femur, tibia, tarsus+foot for hind). Mass fractions of the 4 kg reference body, lengths in m along the segment from its proximal joint, radii of gyration in m (long axis first, then the two transverse), ranges in degrees.",
 "conventions": {"frame": "rest root space, +Y up, -Z forward, left = -X; axes in that frame",
                 "pitch": "about +X; spine convention 'column': angle from a straight column, + = dorsiflexion (extension), - = ventroflexion",
                 "yaw": "lateral bend about +Y", "roll": "torsion about the long axis (Z)",
                 "included": "limb joints in goniometric included angle, 180 = straight", "from_rest": "hinge angle from the rest pose",
                 "inertia": "I_axis = mass_kg x radius_of_gyration^2 about the segment's centre of mass; principal axes: long (proximal to distal), then two transverse"},
 "reference_mass_kg": 4.0,
 "segments": segs31,
 "lumps_for_18_body_cat": LUMPS18,
 "tolerances": {"mass_fraction_sum": [0.995, 1.005], "lump_mass_rel": 0.01, "lump_inertia_rel": 0.4, "note": "mass: the same Hoy&Zernicke rows, so the lumps must agree to rounding. Inertia trace: trunk halves and the other limb bodies agree within ~2%; the forearm+paw (+23%) and tarsus+foot (+37%) differ because the 18-body cat measures the paw row as a chord of the bent rest skeleton and this table as the along-bone length (rig lengths, DayJayne2007); 40% covers that [E]"},
 "not_read": [
   {"paper": "Hoy & Zernicke 1985", "used": "only through MinettiRuggiero2022 Table 2 and Rahmati2024 Table 3 (as MASSES records); hind-segment moments of inertia not to hand"},
   {"paper": "Boszczyk et al. 2001", "used": "nothing: lumbar range of motion and axial rotation limits for the lumbar/neck regions are [E] placeholders"},
   {"paper": "Galis et al. 2014", "used": "nothing: no stiffness data in it"},
   {"paper": "Wada et al. (spine stiffness)", "used": "nothing: paper not identified; passive stiffness is the [E] weight-moment rule"},
 ],
}

# ---------------- hill: Hill-type muscle-tendon units (src/physcat/hill) ----------------
# Engine-neutral muscle parameters for the main hind and fore limb muscles of one side. Every number says where
# it came from. Five papers the brief names could not be read (paywalled, or the PMC copy is captcha-blocked
# for this environment): they are listed in hill.not_read and no value is taken from them directly.
SOURCES.update({
 "Cheng2000": "Cheng EJ, Brown IE, Loeb GE (2000) Virtual muscle: a computational approach to understanding the effects of muscle properties on motor control. J Neurosci Methods 101:117-130. Table 1 and Appendices A-B read in full (https://viterbi.usc.edu/pdfs/gloeb/49128.pdf)",
 "Spector1980": "Spector SA, Gardiner PF, Zernicke RF, Roy RR, Edgerton VR (1980) Muscle architecture and force-velocity characteristics of cat soleus and medial gastrocnemius. J Neurophysiol 44:951-960 [NOT READ: paywalled; its Vmax values are quoted by Cheng2000 App. A and its 22.5 N/cm^2 by Rahmati2024]",
 "SacksRoy1982": "Sacks RD, Roy RR (1982) Architecture of the hind limb muscles of cats: functional significance. J Morphol 173:185-195 [NOT READ: paywalled; its pennation angles reach us only through Cui2008 Table 1]",
 "BrownScottLoeb1996": "Brown IE, Scott SH, Loeb GE (1996) Mechanics of feline soleus: II. Design and validation of a mathematical model. J Muscle Res Cell Motil 17:221-233 [NOT READ: paywalled; its fitted curves reach us only through Cheng2000 Table 1]",
 "Zajac1989": "Zajac FE (1989) Muscle and tendon: properties, models, scaling, and application to biomechanics and motor control. Crit Rev Biomed Eng 17:359-411 [NOT READ: no open copy; the dimensionless form is used, no value is taken from it]",
 "RackWestbury1969": "Rack PMH, Westbury DR (1969) The effects of length and stimulus rate on tension in the isometric cat soleus muscle. J Physiol 204:443-460 [NOT READ: PMC copy captcha-blocked; abstract only, via a search snippet]",
 "BurkholderNichols2004": "Burkholder TJ, Nichols TR (2004) Three-dimensional model of the feline hindlimb. J Morphol 261:118-129. PMC2043500, Table 6 (knee and ankle moment arms at the stance configuration) read through a summarising web fetch (raw PMC HTML blocked)",
 "Cui2008": "Cui L, Perreault EJ, Maas H, Sandercock TG (2008) Modeling short-range stiffness of feline lower hindlimb muscles. J Biomech 41:1945-1952. PMC2488157, Table 1A (measured specimens) read through a summarising web fetch (raw PMC HTML blocked)",
 "Millard2013": "Millard M, Uchida T, Seth A, Delp SL (2013) Flexing computational muscle: modeling and simulation of musculotendon dynamics. J Biomech Eng 135:021005 (activation and deactivation time constants 10 and 40 ms, citing Thelen 2003; human defaults)",
 "Vaz2012": "Vaz MA, de la Rocha Freitas C, Leonard T, Herzog W (2012) The force-length relationship of the cat soleus muscle. Muscles Ligaments Tendons J 2:79-84. PMC3666510, read through a summarising web fetch; numbers in figures only",
 "Burke1967": "Burke RE (1967) Motor unit types of cat triceps surae muscle. J Physiol 193:141-160 [abstract only: every soleus unit slow, gastrocnemius about 3 fast to 1 slow]",
 "Karabulut2020": "Karabulut D, Dogru SC, Lin Y-C, Pandy MG, Herzog W, Arslan YZ (2020) Direct validation of model-predicted muscle forces in the cat hindlimb during locomotion. J Biomech Eng 142(5):051014. Table 2 read from the open PDF: https://simtk.org/docman/view.php/1811/12105/Direct+Validation+of+Model+Predicted+Muscle+Forces+in+the+Cat+Hindlimb+During+Locomotion.pdf. Its Table 2 is MacFadden2010 Table 4.2, rounded; the hind rows cite that table directly",
 "MacFaddenBrown2010": "MacFadden LN, Brown NAT (2010) A musculoskeletal model of the cat hindlimb. J Biomech Eng 132(8):081003. Not read: its parameters as Karabulut2020 Table 2 tabulates them",
 "MacFadden2010": "MacFadden LN (2010) Musculoskeletal modeling for intrafascicular multielectrode stimulation of the feline hindlimb. PhD dissertation, University of Utah. Table 4.2 (architecture of the modelled hindlimb muscles, from Sacks & Roy 1982, Roy et al., Chanaud et al. and Korkmaz) read from the owner's PDF",
 "ScottBrownLoeb1996": "Scott SH, Brown IE, Loeb GE (1996) Mechanics of feline soleus: I. Effect of fascicle length and velocity on force output. J Muscle Res Cell Motil 17:207-219. Table 1 (five cats, 2.8-4.7 kg) read from the owner's PDF",
})
HILL_READ = "read through a summarising web fetch; spot-check against the paper when it can be opened"
# Brown-Cheng-Loeb curves, Cheng2000 Table 1. Velocities in L0/s, + = lengthening; lengths in L0 (Lmax for FPE1,
# L0T for the tendon). The slow and fast columns are Cheng's human-extrapolated sets: App. B scales only the
# optimal sarcomere length (FL, FPE2) and V0.5 (FV) from the feline fits of Brown1996/1999, which we did not read.
BCL_SLOW = {"omega": 1.12, "beta": 2.30, "rho": 1.62, "vmax": -7.88, "cv0": 5.88, "cv1": 0.0, "av0": -4.70, "av1": 8.41, "av2": -5.34, "bv": 0.35}
BCL_FAST = {"omega": 0.75, "beta": 1.55, "rho": 2.12, "vmax": -9.15, "cv0": -5.70, "cv1": 9.18, "av0": -1.53, "av1": 0.0, "av2": 0.0, "bv": 0.69}
def fibre_set(base, vmax):
    """Cheng2000 App. A: a fibre type's FV is rescaled by scaling Vmax and bV together (V0.5); FL is unchanged."""
    s = vmax / -base["vmax"]
    d = dict(base); d["vmax"] = round(-vmax, 4); d["bv"] = round(base["bv"] * s, 5)
    return d
def fv(p, V, L=1.0):
    if V <= 0:
        return (p["vmax"] - V) / (p["vmax"] + (p["cv0"] + p["cv1"] * L) * V)
    return (p["bv"] - (p["av0"] + p["av1"] * L + p["av2"] * L * L) * V) / (p["bv"] + V)
SPECTOR_VMAX = {"soleus": 4.8, "medial_gastrocnemius": 12.8}
SIGMA = 22.5  # N/cm^2, Rahmati2024 citing Spector1980
# Hind limb stance configuration of Burkholder & Nichols: hip ~90, knee 100, ankle 110 deg, muscles at 0.95 L0.
BN_STANCE = {"hip": 90.0, "knee": 100.0, "ankle": 110.0}
# Rahmati2024 walking ranges (M, Rahmati2024 in rest_pose/walk_curves): shoulder 86.8-124.3, elbow 78.5-113.5 deg.
FORE_WALK = {"shoulder": [86.8, 124.3], "elbow": [78.5, 113.5]}
def arm_const(joint, r_cm, conf, src, note):
    return {"joint": joint, "shape": "constant", "r_m": round(r_cm / 100, 5), "conf": conf, "src": src, "note": note}
def arm_lever(joint, r_cm, at_deg, conf, src, note):
    return {"joint": joint, "shape": "lever", "r_m": round(r_cm / 100, 5), "at_deg": at_deg, "conf": conf, "src": src, "note": note}
LEVER_NOTE = "[E] shape: r = r_stance * sin(angle) / sin(stance angle), a lever in line with the distal segment pulled by a tendon parallel to the proximal one; anchored at the read stance value"
BN = ["BurkholderNichols2004"]
def hind(id_, name, ftype, vmax, l0, pen, lt, f0, arms, conf, src, note=None):
    return {"id": id_, "name": name, "limb": "hind", "fibre": ftype, "vmax_l0_per_s": vmax, "l0_m": round(l0 / 1000, 6), "pennation_deg": pen,
            "tendon_slack_m": round(lt / 1000, 6), "f0_n": round(f0, 2), "arms": arms,
            "mtu_ref": {"rule": "pose", "pose_deg": BN_STANCE, "fibre_over_l0": 0.95, "conf": "D", "src": BN, "note": "Burkholder & Nichols place every muscle at 95% of L0 in their stance configuration; the tendon is at its slack length there"},
            "conf": conf, "src": src, **({"note": note} if note else {})}
# Measured shank muscles: Cui2008 Table 1A (fascicle, tendon length, Po; pennation from SacksRoy1982 via Cui2008).
CUI = {"SOL": (36.63, 64.94, 7, 24.4, 4.30), "MG": (21.57, 98.36, 21, 97.9, 9.90), "PLA": (20.19, 96.06, 14, 46.2, 6.61), "TA": (55.23, 68.78, 7, 31.9, 7.62)}
CUI_NOTE = "Cui2008 Table 1A: one measured specimen per muscle (cats 2.7-4.1 kg, not scaled to the 4.0 kg reference); F0 = Po, the specimen's maximum measured force; pennation from SacksRoy1982 via Cui2008; tendon = Cui's tendon length, taken as slack. " + HILL_READ
# Thigh: IP still uses Prilutsky2022 Table 4 (a model hand-tuned to paw shaking) and muscle.rs STRENGTH [E].
# The rest of the thigh, LG, FHL, FDL and PLA F0 use MacFadden2010 Table 4.2 (read from the owner's PDF;
# Karabulut2020 Table 2 tabulates it rounded), and SOL uses ScottBrownLoeb1996 Table 1.
PRIL = {"IP": (39.7, 0.55), "RF": (93.0, 0.20), "VA": (94.58, 0.27), "BFA": (104.81, 0.36), "HAM": (103.98, 0.56)}
PRIL_NOTE = "[E]: Prilutsky2022 Table 4 optimal MTU length x fibre share, values the authors adjusted by hand to reproduce paw shaking (not measurements); pennation 0 and tendon = MTU - L0. SacksRoy1982, which holds the measured thigh architecture, was not read"
STR = {"hip_flexion": 1.2, "hip_extension": 4.4, "knee_extension": 3.2, "knee_flexion": 2.6}   # muscle.rs STRENGTH, N m
R_HIP = {"flexor": 1.2, "extensor": 1.5}   # muscle.rs Hip moment_arm_m (cm) [E]
RF_SHARE = 0.25   # [E] rectus femoris share of the knee extensors' torque; the vasti carry the rest
BN_KNEE = {"RF": 1.05, "VL": 0.95, "VM": 0.98, "VI": 0.98, "BFP": -2.78, "ST": -3.65, "SMP": -0.67, "MG": -0.86, "LG": -0.88, "PLAN": -0.94}
BN_ANKLE = {"SOL": 1.35, "MG": 1.57, "LG": 1.50, "PLAN": 1.55, "FHL": 0.23, "FDL": 0.22, "TA": -1.50}   # extension (plantarflexion) positive: B&N ankle flexion sign flipped
HAM_KNEE = round((BN_KNEE["BFP"] + BN_KNEE["ST"]) / 2, 4)
f_rf_old = STR["knee_extension"] * RF_SHARE / (BN_KNEE["RF"] / 100)
f_ip = (STR["hip_flexion"] - f_rf_old * R_HIP["flexor"] / 100) / (R_HIP["flexor"] / 100)
assert f_ip > 0
F0_E = "[E] F0 set so the joint groups' summed isometric torque at the stance configuration equals src/physcat/muscle.rs STRENGTH (an [E] estimate): one estimate matched to another, NOT a measurement"
HIP_E = "[E]: no hip moment arm was read (Burkholder & Nichols Table 6 has none); src/physcat/muscle.rs's representative hip moment arm, itself [E]"
THIGH_FIBRE = {"conf": "E", "src": ["Spector1980", "Cheng2000"], "note": "fast set at medial gastrocnemius speed [E]; no thigh fibre-type data read"}
BN_VERBATIM = "Burkholder & Nichols 2004 Table 6 at stance (hip 90, knee 100, ankle 110 deg), read verbatim from the PMC page"
MF_PREFIX = "MacFadden2010 Table 4.2 (the model's architecture, read from the owner's PDF; Karabulut2020 Table 2 tabulates it, rounded); F0, optimal fibre length and pennation, "
MF_PRIL_LT = "Tendon slack stays [E]: the earlier row's value (Prilutsky2022 MTU length less L0), kept"
MF_OWN_LT = "Tendon slack stays [E]: MacFadden2010 Table 4.2's tendon slack [E]: their model's paths differ from these, so only the tendon's compliance carries over"
def mf_conf(arch_src, arch_note, f0_src=None, f0_note="Fom, Table 4.2", fibre=None):
    return {"architecture": {"conf": "M", "src": arch_src, "note": arch_note},
            "f0": {"conf": "M", "src": f0_src or arch_src, "note": f0_note},
            "fibre": fibre or THIGH_FIBRE}
def pril_lt(k): return PRIL[k][0] * (1 - PRIL[k][1])
# MacFadden2010 Table 4.2: ST (47.61 N; Karabulut rounded 48 N, 60.5 mm, 0 deg) + BFP (21.70 N; Karabulut rounded 22 N, 44.3 mm, 14 deg)
ST_F0, ST_F0_R, ST_L0, ST_PEN = 47.61, 48.0, 60.5, 0
BFP_F0, BFP_F0_R, BFP_L0, BFP_PEN = 21.70, 22.0, 44.3, 14
HAM_F0 = ST_F0 + BFP_F0
HAM_L0 = (ST_F0_R * ST_L0 + BFP_F0_R * BFP_L0) / (ST_F0_R + BFP_F0_R)
HAM_PEN = round((ST_F0_R * ST_PEN + BFP_F0_R * BFP_PEN) / (ST_F0_R + BFP_F0_R), 1)
SOL_F0 = 25.8   # ScottBrownLoeb1996 Table 1 (mean of 5 cats, 2.8-4.7 kg)
PLA_F0 = 78.43  # MacFadden2010 Table 4.2
SHANK_FAST = {"conf": "E", "src": ["Spector1980", "Cheng2000", "Burke1967"], "note": "fast set at the medial gastrocnemius Vmax [E]"}
hill_muscles = [
    hind("IP", "iliopsoas", "fast", SPECTOR_VMAX["medial_gastrocnemius"], PRIL["IP"][0] * PRIL["IP"][1], 0, pril_lt("IP"), f_ip,
         [arm_const("hip", -R_HIP["flexor"], "E", [], HIP_E)],
         {"architecture": {"conf": "E", "src": ["Prilutsky2022"], "note": PRIL_NOTE}, "f0": {"conf": "E", "src": [], "note": F0_E}, "fibre": THIGH_FIBRE},
         ["Prilutsky2022", "BurkholderNichols2004"]),
    hind("RF", "rectus femoris", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 19.2, 7, pril_lt("RF"), 124.43,
         [arm_const("hip", -R_HIP["flexor"], "E", [], HIP_E), arm_const("knee", BN_KNEE["RF"], "M", BN, "[E] constant over angle (patellar tendon over the condyles); value at stance M. " + HILL_READ)],
         mf_conf(["MacFadden2010", "SacksRoy1982"], MF_PREFIX + "which the table takes from Sacks & Roy 1982 (not read). " + MF_PRIL_LT),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("VL", "vastus lateralis", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 27.3, 17, pril_lt("VA"), 149.5,
         [arm_const("knee", BN_KNEE["VL"], "M", BN, BN_VERBATIM + "; [E] constant over angle")],
         mf_conf(["MacFadden2010", "SacksRoy1982"], MF_PREFIX + "which the table takes from Sacks & Roy 1982 (not read). " + MF_PRIL_LT + "; the vasti row's, split"),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("VM", "vastus medialis", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 26.9, 17, pril_lt("VA"), 62.33,
         [arm_const("knee", BN_KNEE["VM"], "M", BN, BN_VERBATIM + "; [E] constant over angle")],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_PRIL_LT + "; the vasti row's, split"),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("VI", "vastus intermedius", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 22.6, 7, pril_lt("VA"), 41.63,
         [arm_const("knee", BN_KNEE["VI"], "M", BN, BN_VERBATIM + "; [E] constant over angle")],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_PRIL_LT + "; the vasti row's, split"),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("BFA", "biceps femoris anterior", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 36.9, 14, pril_lt("BFA"), 86.85,
         [arm_const("hip", R_HIP["extensor"], "E", [], HIP_E)],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_PRIL_LT + ". Biceps femoris anterior alone: the earlier 252 N stood in for every hip extensor"),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("HAM", "hamstrings: semitendinosus and biceps femoris posterior", "fast", SPECTOR_VMAX["medial_gastrocnemius"], HAM_L0, HAM_PEN, pril_lt("HAM"), HAM_F0,
         [arm_const("hip", R_HIP["extensor"], "E", [], HIP_E), arm_lever("knee", HAM_KNEE, BN_STANCE["knee"], "D", BN, "mean of BFP and ST at stance. " + LEVER_NOTE + ". " + HILL_READ)],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_PRIL_LT + ". Semitendinosus (48 N, 60.5 mm, 0 deg) and biceps femoris posterior (22 N, 44.3 mm, 14 deg) summed; fibre length and pennation F0-weighted",
                 f0_note="peak isometric force, Table 2; MacFadden2010 Table 4.2's semitendinosus 47.61 + biceps femoris posterior 21.70 N (was 70.0 as Karabulut2020 rounds them)"),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("AM", "adductor magnus", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 62.6, 0, 31.0, 103.04,
         [arm_const("hip", R_HIP["extensor"], "E", [], HIP_E)],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_OWN_LT),
         ["MacFadden2010"]),
    hind("SMA", "semimembranosus anterior", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 84.0, 0, 25.0, 39.33,
         [arm_const("hip", R_HIP["extensor"], "E", [], HIP_E)],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_OWN_LT),
         ["MacFadden2010"]),
    hind("SMP", "semimembranosus posterior", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 62.0, 0, 60.0, 78.89,
         [arm_const("hip", R_HIP["extensor"], "E", [], HIP_E),
          arm_const("knee", BN_KNEE["SMP"], "E", BN, BN_VERBATIM + ": its single semimembranosus row, given to the posterior head [E]: Karabulut's anterior head has the shorter tendon (25 against 60 mm), read here as hip-only; constant over angle")],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_OWN_LT),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("MG", "medial gastrocnemius", "fast", SPECTOR_VMAX["medial_gastrocnemius"], CUI["MG"][0], CUI["MG"][2], CUI["MG"][1], CUI["MG"][3],
         [arm_const("knee", BN_KNEE["MG"], "M", BN, "[E] constant over angle; value at stance M. " + HILL_READ), arm_lever("ankle", BN_ANKLE["MG"], BN_STANCE["ankle"], "M", BN, LEVER_NOTE + ". " + HILL_READ)],
         {"architecture": {"conf": "M", "src": ["Cui2008", "SacksRoy1982"], "note": CUI_NOTE, "mass_g": CUI["MG"][4]}, "f0": {"conf": "M", "src": ["Cui2008"], "note": "Po"},
          "fibre": {"conf": "D", "src": ["Spector1980", "Cheng2000", "Burke1967"], "note": "fast set at Spector's medial gastrocnemius Vmax 12.8 L0/s (via Cheng2000 App. A); gastrocnemius is about 3 fast to 1 slow (Burke1967 abstract)"}},
         ["Cui2008", "BurkholderNichols2004"]),
    hind("LG", "lateral gastrocnemius", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 24.5, 17, 101.7, 105.34,
         [arm_const("knee", BN_KNEE["LG"], "M", BN, BN_VERBATIM + "; [E] constant over angle"),
          arm_lever("ankle", BN_ANKLE["LG"], BN_STANCE["ankle"], "M", BN, BN_VERBATIM + "; [E] shape as the medial gastrocnemius's: r = r_stance * sin(angle) / sin(stance angle)")],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_OWN_LT,
                 fibre={"conf": "D", "src": ["Spector1980", "Cheng2000", "Burke1967"], "note": "fast set at Spector's medial gastrocnemius Vmax [E], as its medial head"}),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("PLA", "plantaris", "fast", SPECTOR_VMAX["medial_gastrocnemius"], CUI["PLA"][0], CUI["PLA"][2], CUI["PLA"][1], PLA_F0,
         [arm_const("knee", BN_KNEE["PLAN"], "M", BN, "[E] constant over angle; value at stance M. " + HILL_READ), arm_lever("ankle", BN_ANKLE["PLAN"], BN_STANCE["ankle"], "M", BN, LEVER_NOTE + ". " + HILL_READ)],
         {"architecture": {"conf": "M", "src": ["Cui2008", "SacksRoy1982"], "note": CUI_NOTE, "mass_g": CUI["PLA"][4]},
          "f0": {"conf": "M", "src": ["MacFadden2010"], "note": "Fom, Table 4.2 (from Sacks & Roy 1982's PCSA). Cui2008's one specimen gave Po 46.2 N, low against its own mass: 6.61 g at L0 20.19 mm and 14 deg is about 3.0 cm2, 68 N at 22.5 N/cm2, while the same estimate for Cui's medial gastrocnemius (91 N) matches its 97.9 N Po"},
          "fibre": SHANK_FAST},
         ["Cui2008", "BurkholderNichols2004", "MacFadden2010"]),
    hind("SOL", "soleus", "slow", SPECTOR_VMAX["soleus"], 38.0, CUI["SOL"][2], CUI["SOL"][1], SOL_F0,
         [arm_lever("ankle", BN_ANKLE["SOL"], BN_STANCE["ankle"], "M", BN, LEVER_NOTE + ". " + HILL_READ)],
         {"architecture": {"conf": "M", "src": ["ScottBrownLoeb1996", "Cui2008", "SacksRoy1982"],
                           "note": "L0 from ScottBrownLoeb1996 Table 1 (3.8 +- 0.6 cm, by sonomicrometry); pennation and tendon from Cui2008 as the other shank units. " + CUI_NOTE, "mass_g": CUI["SOL"][4]},
          "f0": {"conf": "M", "src": ["ScottBrownLoeb1996"], "note": "Table 1: F0 25.8 +- 5.1 N, the mean of five cats (2.8-4.7 kg); Cui2008's one specimen gave Po 24.4 N, MacFadden2010 Table 4.2 20.93 N"},
          "fibre": {"conf": "D", "src": ["Spector1980", "Cheng2000", "Burke1967"], "note": "slow set at Spector's soleus Vmax 4.8 L0/s (via Cheng2000 App. A); every soleus unit is slow (Burke1967 abstract)"}},
         ["ScottBrownLoeb1996", "Cui2008", "BurkholderNichols2004"]),
    hind("FHL", "flexor hallucis longus", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 15.6, 7, 175.0, 109.94,
         [arm_const("ankle", BN_ANKLE["FHL"], "M", BN, BN_VERBATIM + " (their literature column: 0.57 cm); [E] constant over angle; the digits it also crosses are not modelled")],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_OWN_LT, fibre=SHANK_FAST),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("FDL", "flexor digitorum longus", "fast", SPECTOR_VMAX["medial_gastrocnemius"], 20.6, 10, 179.0, 20.7,
         [arm_const("ankle", BN_ANKLE["FDL"], "M", BN, BN_VERBATIM + " (their literature column: 0.18 cm); [E] constant over angle; the digits it also crosses are not modelled")],
         mf_conf(["MacFadden2010"], MF_PREFIX + "as that table gives them. " + MF_OWN_LT, fibre=SHANK_FAST),
         ["MacFadden2010", "BurkholderNichols2004"]),
    hind("TA", "tibialis anterior", "fast", SPECTOR_VMAX["medial_gastrocnemius"], CUI["TA"][0], CUI["TA"][2], CUI["TA"][1], CUI["TA"][3],
         [arm_const("ankle", BN_ANKLE["TA"], "M", BN, "[E] constant over angle (under the extensor retinaculum); value at stance M. " + HILL_READ)],
         {"architecture": {"conf": "M", "src": ["Cui2008", "SacksRoy1982"], "note": CUI_NOTE, "mass_g": CUI["TA"][4]}, "f0": {"conf": "M", "src": ["Cui2008"], "note": "Po"},
          "fibre": SHANK_FAST},
         ["Cui2008", "BurkholderNichols2004"]),
]
# Fore limb: Rahmati2024's equivalent MTUs (Table 5 'equivalent' rows: their own reduction of 40 MTUs into groups;
# the biceps and triceps long head groups are the single muscles). F0 = 22.5 N/cm^2 x PCSA (Spector1980 via Rahmati).
# One-joint groups use Rahmati's Table 7 path geometry (Fig. 2B: origin a1, phi1 from the proximal segment,
# insertion a2, phi2 from the distal one, wrapping circle R); the two-joint ones are read off Fig. 5C.
def wrap(joint, a1, a2, p1, p2, R, side):
    return {"joint": joint, "shape": "wrap", "a1_m": a1 / 100, "a2_m": a2 / 100, "phi1_rad": p1, "phi2_rad": p2, "r_wrap_m": R / 100, "side": side,
            "conf": "M", "src": ["Rahmati2024"], "note": "Table 7 geometry, Fig. 2B path: straight O-I at gamma = angle - phi1 + phi2 (side +1) or 2 pi - gamma (side -1) unless it wraps the circle; side picked so the walking-range moment arms match Fig. 5C"}
FORE_EQ = [  # id, name, MTU mm, L0 mm, pennation, tendon mm, PCSA cm^2, nVmax, arms
 ("SHP", "shoulder protractors (equivalent: acromiodeltoid, coracobrachialis, infraspinatus, supraspinatus, subscapularis, teres minor)", 59.8, 15.9, 15, 44.4, 25.87, 11.0,
  [wrap("shoulder", 5.64, 0.795, -0.277, 2.392, 0.794, -1)]),
 ("SHR", "shoulder retractors (equivalent: spinodeltoid, teres major)", 71.4, 39.5, 4, 32.0, 2.7, 11.0,
  [wrap("shoulder", 5.08, 1.67, 0.128, 0.595, 0.184, 1)]),
 ("BB", "biceps brachii", 70.5, 25.1, 10, 45.8, 2.27, 11.9,
  [arm_const("shoulder", 1.00, "D", ["Rahmati2024"], "Fig. 5C: flat at the wrapping radius R1 = 1.00 cm through the walking cycle (figure-read)"),
   {"joint": "elbow", "shape": "linear", "points_deg_m": [[78.5, -0.011], [113.5, -0.0053]], "conf": "E", "src": ["Rahmati2024"],
    "note": "[E] straight line between Fig. 5C's largest elbow moment arm (about 11 mm, figure-read, in swing when the elbow is most flexed) and the wrapping radius R2 = 5.3 mm at the most extended walking elbow; constant outside"}]),
 ("TLONG", "triceps brachii long head", 98.8, 23.9, 13, 75.5, 9.2, 11.4,
  [arm_const("shoulder", -0.9, "D", ["Rahmati2024"], "Fig. 5C: about -8 to -10 mm through walking (figure-read), 9 mm taken"),
   arm_const("elbow", 1.19, "D", ["Rahmati2024"], "Fig. 5C: about 12-13 mm, near flat at the wrapping radius R2 = 1.19 cm (figure-read)")]),
 ("ELE", "elbow extensors (equivalent: anconeus, epitrochlearis, triceps lateral and medial heads)", 69.7, 29.1, 10, 41.0, 5.58, 8.7,
  [wrap("elbow", 6.00, 0.56, 0.155, -2.691, 0.21, -1)]),
 ("ELF", "elbow flexors (equivalent: brachioradialis, brachialis, pronator teres)", 69.7, 44.5, 10, 25.9, 2.5, 12.2,
  [wrap("elbow", 7.15, 0.74, -0.070, 0.899, 0.32, 1)]),
]
for (id_, name, mtu, l0, pen, lt, pcsa, nv, arms) in FORE_EQ:
    hill_muscles.append({"id": id_, "name": name, "limb": "fore", "fibre": "fast", "vmax_l0_per_s": nv, "l0_m": round(l0 / 1000, 6), "pennation_deg": pen,
        "tendon_slack_m": round(lt / 1000, 6), "f0_n": round(SIGMA * pcsa, 2), "arms": arms,
        "mtu_ref": {"rule": "walking_max", "ranges_deg": FORE_WALK, "mtu_m": round(mtu / 1000, 6), "conf": "D", "src": ["Rahmati2024"],
                    "note": "Rahmati: the optimal MTU length is the longest the MTU gets in walking, where the fascicle is at L0 (tendon slack = MTU - L0 cos pennation, rigid tendon)"},
        "conf": {"architecture": {"conf": "M", "src": ["Rahmati2024"], "note": "Table 5 equivalent-MTU row: mass and PCSA summed over the group, lengths fitted by Rahmati's optimisation (their D from M). Specimen body mass is not restated in Table 5; not scaled to 4.0 kg"},
                 "f0": {"conf": "D", "src": ["Rahmati2024", "Spector1980"], "note": "22.5 N/cm^2 x PCSA"},
                 "fibre": {"conf": "D", "src": ["Rahmati2024", "Cheng2000"], "note": "fast set scaled to Rahmati's nVmax; their tendon is rigid, ours has Cheng2000's compliance [E]"}},
        "src": ["Rahmati2024"]})
hill = {
 "definition": "Hill-type muscle-tendon units for one side of the cat: a contractile element with the Brown-Cheng-Loeb force-length FL(L), force-velocity FV(V, L) and thick-filament compression FPE2, a parallel elastic FPE1 and a series elastic tendon FSE, with constant-thickness pennation and first-order activation. Fibre force = F0 * (a * (FL * FV + FPE2) + FPE1), along the tendon x cos(pennation). Joint angles are included angles (180 = straight); moment arms and torques are + where they open the joint (extension; at the shoulder, protraction).",
 "joints": {"hip": "femur to pelvic line, as rest_pose.joints_deg.hip", "knee": "stifle, as rest_pose", "ankle": "hock (tarsus), as rest_pose",
            "shoulder": "scapula-humerus, as rest_pose and Rahmati2024 Fig. 1", "elbow": "Rahmati2024 Fig. 1 convention (walking 78.5-113.5); rest_pose.joints_deg.elbow (DayJayne2007) reads about 15-20 deg more"},
 "curves": {
   "slow": BCL_SLOW, "fast": BCL_FAST,
   "passive_fpe1": {"c1": 23.0, "k1": 0.046, "lr1": 1.17, "eta": 0.001}, "thick_filament_fpe2": {"c2": -0.020, "k2": -21.0, "lr2": 0.70},
   "tendon_fse": {"ct": 27.8, "kt": 0.0047, "ltr": 0.964},
   "conf": "D", "src": ["Cheng2000", "BrownScottLoeb1996"],
   "note": "Cheng2000 Table 1 (read in full). FSE(LT) = ct kt ln(exp((LT - ltr)/kt) + 1), LT in the tendon length at F0 (L0T); FPE1(L) = c1 k1 ln(exp((L/Lmax - lr1)/k1) + 1) + eta V; FPE2(L) = c2 (exp(k2 (L - lr2)) - 1) <= 0; FL = exp(-|(L^beta - 1)/omega|^rho); FV = (vmax - V)/(vmax + (cv0 + cv1 L) V) for V <= 0, (bv - (av0 + av1 L + av2 L^2) V)/(bv + V) for V > 0. Both sets are Cheng's human-extrapolated columns (only sarcomere length and V0.5 rescaled from the feline fits); each muscle's FV is rescaled to its own Vmax by scaling vmax and bv together (Cheng App. A). The combination rule F = a (FL FV + FPE2) + FPE1 is Virtual Muscle's form, with a in place of its frequency-driven Af [E]. The tendon slack length (measured, unloaded) is taken as ltr L0T, so the strain at F0 is 1/ltr - 1 = 3.7%",
 },
 "vmax_l0_per_s": {"soleus": SPECTOR_VMAX["soleus"], "medial_gastrocnemius": SPECTOR_VMAX["medial_gastrocnemius"], "conf": "M", "src": ["Spector1980", "Cheng2000"], "note": "quoted from Spector1980 by Cheng2000 App. A (Spector not read)"},
 "specific_tension_n_per_cm2": q(SIGMA, conf="M", src=["Spector1980", "Rahmati2024"], note="Rahmati2024 Methods, citing Spector1980"),
 "activation": {"tau_act_s": 0.010, "tau_deact_s": 0.040, "conf": "E", "src": ["Millard2013"], "note": "Millard2013's defaults (from Thelen 2003, human); da/dt = (u - a)/tau with tau_act when u > a, else tau_deact [E form]; Brown & Loeb's frequency-driven rise, fall, sag and yield are not modelled; no cat time constant read (Burke1967 abstract: slow units' twitch time-to-peak >= 40 ms, fast <= 30 ms)"},
 "lmax_rule": {"conf": "D", "src": ["Cheng2000"], "note": "FPE1 is normalised to Lmax, the muscle's longest anatomical fibre length (Cheng App. A, Brown 1996a): taken as the longest fibre length (rigid tendon at slack) over the joint ranges in joint_rom"},
 "fore_walking_ranges_deg": FORE_WALK,
 "tendon_energy_walking": {"soleus_share_of_positive_work": [0.21, 0.50], "gastrocnemius": [0.14, 0.30], "plantaris": [0.18, 0.25], "conf": "M", "src": ["Prilutsky1996"], "note": "tendon recoil share of the muscle-tendon unit's positive work in walking, falling with speed (dossier section 3); hysteresis not read"},
 "muscles": hill_muscles,
 "not_read": [
   {"paper": "Sacks & Roy 1982", "used": "rectus femoris and vastus lateralis F0, fibre length and pennation, as Karabulut2020 Table 2 tabulates them; pennation of SOL, MG, PLA, TA via Cui2008"},
   {"paper": "Spector et al. 1980", "used": "Vmax 4.8 (SOL) and 12.8 (MG) L0/s as quoted by Cheng2000; 22.5 N/cm^2 as quoted by Rahmati2024"},
   {"paper": "Brown, Scott & Loeb 1996", "used": "its curves only through Cheng2000 Table 1 (human-extrapolated columns); no measured force-velocity point"},
   {"paper": "Zajac 1989", "used": "nothing: the dimensionless form (F0, L0, L0T, Vmax units) is the standard one; tendon strain at F0 comes from Cheng2000"},
   {"paper": "Rack & Westbury 1969", "used": "the abstract's 'maximum active tension at about 60 deg at the ankle' (angle convention unknown), only as the lower edge of an [E] band"},
   {"paper": "Burkholder & Nichols 2004 Figs. 5-6", "used": "moment arm against angle not digitised; stance values only (Table 6)"},
   {"paper": "MacFadden & Brown 2010", "used": "nothing directly: the hind rows cite MacFadden2010, the dissertation's Table 4.2 of the same model"},
 ],
}
SOL_ANKLE_E = "[E]: Rack & Westbury 1969 (abstract only) put soleus's best length at 'about 60 deg' ankle, convention unknown, as the lower edge; Burkholder & Nichols' 95% L0 at 110 deg puts it a little more flexed than stance, the upper edge"
peak_d = sum(f0 * BN_ANKLE[k] / 100 for f0, k in ((SOL_F0, "SOL"), (CUI["MG"][3], "MG"), (PLA_F0, "PLAN")))
checks += [
 {"id": "hill_soleus_vmax", "metric": "soleus unloaded shortening speed of the hill model, L0/s", "min": 4.3, "max": 5.3, "src": ["Spector1980", "Cheng2000"], "note": "NOT_SCORED; a table check, tested in physcat::hill; Spector 4.8 L0/s +-10%"},
 {"id": "hill_mg_vmax", "metric": "medial gastrocnemius unloaded shortening speed of the hill model, L0/s", "min": 11.5, "max": 14.1, "src": ["Spector1980", "Cheng2000"], "note": "NOT_SCORED; a table check, tested in physcat::hill; Spector 12.8 L0/s +-10%"},
 {"id": "hill_tendon_strain_at_f0", "metric": "tendon strain from slack at F0", "min": 0.03, "max": 0.045, "conf": "D", "src": ["Cheng2000"], "note": "NOT_SCORED; a table check, tested in physcat::hill; Cheng Table 1 gives 3.7%; Zajac1989 not read"},
 {"id": "hill_ankle_extensor_peak_nm", "metric": "peak isometric ankle extension torque of SOL + MG + PLA at full activation (knee 100 deg), N m", "min": round(0.8 * peak_d, 2), "max": round(1.2 * peak_d, 2), "conf": "D", "src": ["ScottBrownLoeb1996", "Cui2008", "MacFadden2010", "BurkholderNichols2004"], "note": f"NOT_SCORED; tested in physcat::hill; sum of F0 x stance moment arm = {peak_d:.2f} N m (SOL ScottBrownLoeb1996, MG Cui2008, PLA MacFadden2010), +-20%; LG not in the sum"},
 {"id": "hill_soleus_best_ankle_deg", "metric": "ankle angle of the soleus's peak isometric torque, deg", "min": 60, "max": 105, "conf": "E", "src": ["RackWestbury1969", "BurkholderNichols2004"], "note": "NOT_SCORED; tested in physcat::hill; " + SOL_ANKLE_E},
 {"id": "hill_ssc_tendon_return", "metric": "tendon energy returned / stored over a hop-like stretch-shorten cycle of MG", "min": 0.9, "max": 1.01, "conf": "E", "src": [], "note": "NOT_SCORED; tested in physcat::hill; an [E] check: the model tendon is purely elastic, so over a periodic cycle return differs from 1 only by integration error; real tendon hysteresis (about 7-10%) was not read"},
]

ref = {"schema": "catsim cat-reference v1", "generated": "2026-12-16",
       "conventions": {"units": "SI (m, s, deg)", "frame": "catsim: +Y up, -Z forward, left = -X", "joint_angle": "included angle, 180 = straight",
                       "conf": {"M": "measured in cited study", "D": "derived from measured data", "E": "estimate (physics, figures, footage or unverified secondary)"}},
       "sources": SOURCES, "body": body, "vertebrae": vertebrae, "bones": bone_list, "ratios": ratios, "body_shape": body_shape, "rest_pose": rest_pose,
       "joint_rom": rom, "gaits": gaits, "jump": jump, "landing": landing, "righting": righting, "turning": turning, "tail": tail, "anatomy31": anatomy31, "hill": hill, "checks": checks}
# validate source ids
def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "src":
                for s in v: assert s in SOURCES, s
            else: walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
walk(ref)
for c in checks:
    assert c.get("src") or c.get("conf") == "E", f"check {c['id']} lacks citation or [E]"
json.dump(ref, open(sys.argv[1], "w"), indent=1)
print(json.dumps(rest_pose["derived_heights_m"]))
