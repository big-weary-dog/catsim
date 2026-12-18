# Physcat hybrid walk: where it stands

Status: **the cat stands, and walks about 2.5 strides before falling.** The walk does not yet pass its checks. This
lands the controller, its harness and its measurement so that a parameter search can start from them. Estimates are
tagged [E]. Every tuned value and its band is in `shots/hybrid-walk/tuned-values.md`.

## What is here

The muscled physics cat tracks the measured joint-angle reference, with balance feedback, after Coros et al. 2011.
Nothing is played back and nothing pushes the root: the cat moves only through hinge torques and contacts.

- `clock.rs`: the gait clock. It reads each leg's phase from the gait table's row for the asked speed and slews from
  the walk to the trot.
- `reference.rs`: the joint-angle reference (the cat kinematics data's means and SDs), time-warped so its stance
  matches the table's duty.
- `controller.rs`: per step:
  - stance legs: PD toward differential-IK targets, plus Jᵀ of the QP's paw forces and limb gravity compensation;
  - swing legs: PD toward the reference, plus IPM foot placement;
  - virtual-force loops on height and sideways position (the latter on the 16 ms reflex path), and a fore-aft speed
    drive;
  - lifts gated on load: a leg's lift waits, at most 0.5 s, until the QP takes that paw's load away and the staying
    paws hold the extrapolated COM.
- `measure.rs`: the checks over the steady window:
  - no fall;
  - each tracked joint inside the reference's mean ± 2 SD for 80 % of the stride;
  - duty and stride frequency against the table;
  - lateral sway and step width against the reference walk.
- `tests.rs`: the gates (standing, and the walk's floor below) and the probe `hybrid_probe`, which runs variants of
  the settings side by side.

## The walk as measured (0.4 m/s)

- Falls at **4.62 s**, after **3 left-hind steps** from the first lift at 1.5 s, at about 0.3 m/s.
- Duty during the ramp: LF 0.81, RF 0.58, LH 0.75, RH 0.51.
- The steady window (from 4.7 s) is never reached, so the joint, timing, sway and width checks don't run. An empty
  check reports FAIL, not pass.
- The trot scene (1.0 m/s) falls at 4.11 s, still in its walk ramp.

### Why it falls

The QP's fore/hind split matches the ground's to within about 0.05 throughout, so the paws deliver what is asked. The
loss is in where the paws are:

1. Through the preshift, the drive moves the COM forward over planted paws. The static fore share goes 0.54 → 0.75.
2. While a hind lift waits on its gate, the trunk keeps moving. The held hind paw trails to 290 mm behind the COM,
   against 160 mm standing. The fores then take 0.78–0.85 of the weight, which matches that geometry, and the cat
   pitches onto them.

Fixing either directly made the walk worse:

| Change | Falls at |
|---|---|
| Defaults | 4.62 s |
| No drive before the first lift, COM held fore-aft in the preshift | 2.65 s |
| No drive while a lift waits on its gate | 3.91 s |

About 15 rounds of hand probes (sway, sideways loop, roll and pitch loops, drive, damping, lift wait) all fall between
2 and 4.6 s.

## Next

A CMA-ES search (`cma.rs`) over the controller's 10–20 parameters, each inside its band:
- **objective:** survival to 20 s and clean strides;
- **penalties:** joints outside the reference's band, and duty or frequency off the table.

If it can't pass 10 s, the structure is wrong rather than the tuning.

Known gaps in the plant:
- the 18-body cat has no carpus, MCP or MTP hinge;
- the stance IK holds the scapula and ankle at rest.
