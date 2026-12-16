#!/usr/bin/env python3
"""Builds assets/physcat/gait-table.json: physcat's measured gait graphs, speed -> timing per leg.

Design: catsim-physcat-measured-gait.md (rev 3.3) §2. A function of speed only; nothing fitted to clips or
bands, nothing optimised. Graph phases and measured ranges are read from cat-reference.json; the regression
coefficients live here, with their citations, and the reference's formula strings are asserted to match.
Tags: [read] primary text read, [secondary], [E] an engineering choice with no cat data behind it.

Usage: physcat-gait-table.py            write the table
       physcat-gait-table.py --stdout   print it (G0g compares this with the committed file)
"""
import json, math, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "assets/reference/cat-reference.json"
OUT = ROOT / "assets/physcat/gait-table.json"

# Leg order of the table, as the game's `LEGS`.
LEGS = ["LF", "RF", "LH", "RH"]
FORE = [True, True, False, False]

# --- Walk (§2.2) ------------------------------------------------------------------------------------
# Period: f = 1.85 v^0.59 Hz, the population law of Halbertsma 1983 Table 1 (Tc = a/v^b per cat, belts
# 0.3-3.0 m/s) [read]. Cross-check, Galvez-Lopez 2011 overground: 1.898 v^0.628 [read].
WALK_F = (1.85, 0.59)
# Stance: T_st = c T - e, Halbertsma 1983 Table 2, cat SN, left limbs [read]; fitted 0.1-1.0 m/s, used to
# 1.1 m/s (10% extrapolation, the walk-trot hysteresis band).
WALK_STANCE = {"fore": (0.943, 0.172), "hind": (0.888, 0.173)}
# Phases: Galvez-Lopez 2011's pair lag falling 83% -> 75% over 0.21-0.72 m/s [read]: LF 0.17 -> 0.25 there,
# linear in v [E: the shape], held outside. RH 0.5, RF = LF + 0.5.
WALK_LF_SPEEDS = (0.21, 0.72)

# --- Trot (§2.2): Afelt & Kasicki 1975 overground, 3.5-8 km/h [read] --------------------------------
TROT_SPEEDS = (0.97, 2.2)  # 3.5 and 8 km/h, to 0.01 m/s
# Swing 0.218 s, all legs: the midpoint of fore 200-240 and hind 180-250 ms ("almost the same"), to 1 ms.
TROT_SWING_S = 0.218
# Stance 230 -> 130 ms ("the same for both"), mapped linearly onto the speed range [E: the mapping].

# --- Gallop (§2.2, rev 3.1) -------------------------------------------------------------------------
GALLOP_SPEEDS = (2.0, 4.0)
# Stance sweep: 0.13 s at 2.2 m/s (Afelt & Kasicki's 120-140 ms at ~8 km/h [read], a weak anchor),
# T_st = 0.286 m / max(v, 2.2); constant sweep above 2.2 m/s [E].
GALLOP_STANCE_AT = 2.2
# Period: max(Halbertsma's cat FR 0.308 s [read; constant base E], T_st + floor + slack).

# --- Swing (§2.2, §3.2) -----------------------------------------------------------------------------
# Floor 0.18 s: Afelt & Kasicki's shortest trot and gallop swings [read]. Slack 0.02 s [E]: every row plans
# swing >= 0.20 s so the scheduler can always pull a late leg earlier.
SWING_FLOOR_S = 0.18
SWING_SLACK_S = 0.02

# --- Switches (§2.4) --------------------------------------------------------------------------------
# walk -> trot 1.10, trot -> walk 0.97: Afelt & Kasicki's band [read]. trot -> gallop 2.2 (they saw it at
# ~8 km/h [read]); gallop -> trot 2.0 [E].
SWITCHES = {"walk_trot": 1.10, "trot_walk": 0.97, "trot_gallop": 2.2, "gallop_trot": 2.0}

STEP = 0.01  # row spacing, m/s
DIGITS = 6


def get(ref, path):
    """The node at `path`: dot-separated keys, or a list of keys (some keys hold a dot)."""
    node = ref
    for key in path.split(".") if isinstance(path, str) else path:
        node = node[key]
    return node


def phases(fp):
    return [fp[leg] for leg in LEGS]


def speeds(lo, hi):
    return [k / 100 for k in range(round(lo * 100), round(hi * 100) + 1)]


def walk_row(ref, v):
    f = WALK_F[0] * v ** WALK_F[1]
    period = 1 / f
    stance = []
    for fore in FORE:
        c, e = WALK_STANCE["fore" if fore else "hind"]
        stance.append(c * period - e)
    lf_lo, lf_hi = get(ref, "gaits.walk.footfall_phase.LF_range")
    v0, v1 = WALK_LF_SPEEDS
    lf = lf_lo + (lf_hi - lf_lo) * min(max((v - v0) / (v1 - v0), 0.0), 1.0)
    fp = get(ref, "gaits.walk.footfall_phase")
    td = {"LH": fp["LH"], "RH": fp["RH"], "LF": lf, "RF": lf + 0.5}
    return period, stance, [td[leg] for leg in LEGS]


def trot_row(ref, v):
    st_lo, st_hi = get(ref, "gaits.trot.stance_s")
    v0, v1 = TROT_SPEEDS
    st = st_hi - (st_hi - st_lo) * (v - v0) / (v1 - v0)
    return st + TROT_SWING_S, [st] * 4, phases(get(ref, "gaits.trot.footfall_phase"))


def gallop_row(ref, v):
    lo, hi = get(ref, ["gaits", "gallop_rotary", "duty_factor", "stance_s_at_2.2"])
    sweep = (lo + hi) / 2 * GALLOP_STANCE_AT
    st = sweep / max(v, GALLOP_STANCE_AT)
    base = get(ref, "gaits.gallop_rotary.halbertsma_cycle_s.value")
    period = max(base, st + SWING_FLOOR_S + SWING_SLACK_S)
    return period, [st] * 4, phases(get(ref, "gaits.gallop_rotary.footfall_phase"))


def assert_reference(ref):
    """The reference's informational strings and ranges agree with the coefficients here (§2.1)."""
    walk = get(ref, "gaits.walk")
    assert walk["stride_frequency_hz"]["formula"] == f"{WALK_F[0]} * v^{WALK_F[1]}", walk["stride_frequency_hz"]
    for girdle in ("fore", "hind"):
        c, e = WALK_STANCE[girdle]
        assert walk["duty_factor"][f"{girdle}_formula"] == f"{c} - {e}*f", walk["duty_factor"]
    trot = get(ref, "gaits.trot.swing_s")
    mid = (sum(trot["fore"]) + sum(trot["hind"])) / 4
    assert abs(mid - TROT_SWING_S) <= 0.0005 + 1e-12, mid  # to 1 ms
    floor = min(get(ref, "gaits.gallop_rotary.duty_factor.swing_s")[0], trot["hind"][0])
    assert floor == SWING_FLOOR_S, floor


def row(v, period, stance, td):
    r = lambda x: round(x, DIGITS)
    return {"v": r(v), "period_s": r(period), "stance_s": [r(s) for s in stance],
            "touchdown": [r(p % 1.0) for p in td]}


def build():
    ref = json.loads(REFERENCE.read_text())
    assert_reference(ref)
    graphs = {}
    for name, (lo, hi), make in (("walk", (0.2, SWITCHES["walk_trot"]), walk_row),
                                 ("trot", TROT_SPEEDS, trot_row),
                                 ("gallop", GALLOP_SPEEDS, gallop_row)):
        rows = [row(v, *make(ref, v)) for v in speeds(lo, hi)]
        for rw in rows:
            swing = min(rw["period_s"] - s for s in rw["stance_s"])
            assert swing >= SWING_FLOOR_S + SWING_SLACK_S - 0.0005, (name, rw)
        graphs[name] = {"speed_mps": [lo, hi], "rows": rows}
    return {
        "schema": "physcat-gait-table/1",
        "generator": "scripts/physcat-gait-table.py",
        "design": "catsim-physcat-measured-gait.md rev 3.3, section 2",
        "legs": LEGS,
        "row_step_mps": STEP,
        "swing_floor_s": SWING_FLOOR_S,
        "swing_slack_s": SWING_SLACK_S,
        "switches_mps": SWITCHES,
        "graphs": graphs,
    }


def main():
    text = json.dumps(build(), indent=1) + "\n"
    if "--stdout" in sys.argv[1:]:
        sys.stdout.write(text)
    else:
        OUT.write_text(text)


if __name__ == "__main__":
    main()
