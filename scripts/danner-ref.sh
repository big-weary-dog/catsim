#!/bin/sh
# The G0a reference fixture: builds ModelDB 234101 (Danner, Shevtsova, Frigon & Rybak 2017, eLife 6:e31050)
# with its supplied makefile, runs its shipped protocol (`stepwise 50 10000 0.02 1.05`: alpha up in 50 steps
# of 10 s, then back down) with the noise off, and writes one row per alpha step and direction to
# tests/fixtures/danner2017_bif.csv. Also copies the published model file to assets/physcat/danner2017.txt.
#
# Usage: scripts/danner-ref.sh [--check <dir>]
#   --check <dir>: also run an independent C port (gen.py and sim.c, as in
#   fleet/reports/catsim-physcat-coupling-critique-sim/) through the same protocol and analysis, and check it
#   against the fixture with G0a as amended below. Exits 1 if the check fails.
#
# G0a, amended (this replaces the per-row clause of the §7 G0a row of the coupling design; physcat-spinal's
# Rust G0a uses this same definition). Tolerances everywhere: each of the 4 phases within 0.02 (circular);
# period, T_F, T_E, RH's T_F and RH's T_E within 2%.
#   1. Up rows: the port runs noise-off and matches every row.
#   2. Down rows: the port runs with seeded Ornstein-Uhlenbeck noise, 1e-9 pA (tau 10 ms, seed 1). Each row
#      passes if it matches the fixture row or its L/R mirror (LR hind -> 1 - LR hind, LR fore -> 1 - LR fore,
#      homolateral -> diagonal - LR hind, diagonal -> homolateral - LR hind, LH and RH timings swapped). Why:
#      noise off, both runs reach exact L/R synchrony at the bound, which nothing in a symmetric model can
#      break; ModelDB leaves it only through round-off in its sums, and which side then leads the gallop is
#      chance. Noise-off, this port stays synchronous down to alpha 0.04 (44 of 49 down rows fail).
#   3. Synchrony breakup gate: the first down row whose LR hind leaves 0 (by more than 0.02) after a row at 0
#      (`sync_breakup` = 1 in the CSV; ModelDB: alpha 0.9264) must be within 1 step of the port's. Only the
#      row between the two breakups is exempt from 2. (one row at most).
#   Result for this port: up 51/51; down 48/48, 5 of them (0.9264-0.8440, the gallop) as the mirror; breakup
#   at 0.9264 in ModelDB and 0.9470 in the port, so the exempt row is 0.9470 down. Reported, not gated: the
#   same at 1e-12 and 1e-6 pA.
#
# The model run: ModelDB's Network.cpp, unmodified, integrated exactly as its Simulator::run does in stepwise
# mode (RK4 to 1 ms, then adaptive RKF78 at 1e-5), with an observer that streams each RG-F's burst edges
# instead of recording every state (the stock program keeps ~1e7 states in memory). The model file is a copy
# with `sigmaNoise 0` (its default noise, 0.005, is seeded from the clock).
#
# Per step: the LH RG-F's cycles (onset to onset, f(V) >= 0.1) in the step's second half, the last 5 of
# them. Phases as in ModelDB's create_bfdiag.m: (onset of the other centre - reference onset) / reference
# period, circular mean; LR hind LH->RH, LR fore LF->RF, homolateral LH->LF, diagonal LH->RF. T_F is LH's
# burst, T_E = period - T_F, and the same from RH's own cycles. alpha is the model's own
# (Network::calcAlpha); create_bfdiag.m labels the down run one step low. The down run holds alpha steps 49 to 1: the protocol returns to 0.02 only at its
# last instant.
#
# Needs g++, curl and python3. Boost and the netCDF C++ headers come from /usr/include if installed,
# otherwise from the Ubuntu packages, unpacked into the work folder (no root needed).
set -eu

check=
case $# in
0) ;;
2) [ "$1" = --check ] || { echo "usage: $0 [--check <dir>]" >&2; exit 2; }; check=$(cd "$2" && pwd) ;;
*) echo "usage: $0 [--check <dir>]" >&2; exit 2 ;;
esac
repo=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/dl" "$work/bin"

commit=7bbc92e408eef4d87626365d4ec2767809c49a86
curl -sSfL -o "$work/dl/234101.zip" "https://codeload.github.com/ModelDBRepository/234101/zip/$commit"
(cd "$work/dl" && unzip -q 234101.zip && mv "234101-$commit" mdb)
mdb=$work/dl/mdb
sha256sum -c --quiet <<EOF
ec2afb509c64cd151e99fc3a4557aebe777a04f3a5eaa4259c38ac97b5bfd04e  $mdb/models/Danner-etal-eLife.txt
8dc3e0a7f49a389fc789913f59dd9a30563ee2eb33637503a84fc283ab2e9050  $mdb/src/Network.cpp
2afd8e8354496a3a248bad21550a1e0ea57c8c361aa800b9a01c5484b5981b66  $mdb/src/Network.h
EOF

inc=/usr/include
lib="-lnetcdf_c++4"
if [ ! -f /usr/include/boost/numeric/odeint.hpp ] || [ ! -f /usr/include/netcdf ]; then
    mkdir "$work/debs"
    (cd "$work/debs" && apt-get download -qq libboost1.90-dev libnetcdf-c++4-dev libnetcdf-c++4-1 libnetcdf-dev >/dev/null &&
        for d in *.deb; do dpkg -x "$d" root; done)
    inc=$work/debs/root/usr/include
    l=$work/debs/root/usr/lib/x86_64-linux-gnu
    lib="-L$l -Wl,-rpath,$l -lnetcdf_c++4 -l:libnetcdf.so.22"
fi
# Boost >= 1.81's odeint needs C++14; the makefile asks for C++11.
make -s -C "$mdb" CPPFLAGS=-std=c++14 BOOSTINC="-I$inc" LINKFLAGS="$lib" >/dev/null

cat >"$work/bin/ref.cpp" <<'EOF'
// Simulator::run's stepwise branch, with a streaming observer: prints `on|off <leg> <t ms> <alpha>` when an
// RG-F's output f(V) crosses 0.1 (t interpolated linearly between accepted steps). Legs: 0 LH, 1 RH, 2 LF, 3 RF.
#include "Network.h"
#include <cstdio>
struct Edges {
    Network *net; int idx[4]; double tp = -1, fp[4]; int on[4];
    double f(const myvec &x, int i) const {
        return std::min(1.0, std::max(0.0, (x[i] - net->Vmin[i]) / (net->Vmax[i] - net->Vmin[i])));
    }
};
struct EdgeObserver {
    Edges *e;
    void operator()(const myvec &x, double t) const {
        for (int l = 0; l < 4; ++l) {
            double f = e->f(x, e->idx[l]);
            int on = f >= 0.1;
            if (e->tp >= 0 && on != e->on[l]) {
                double tc = e->tp + (0.1 - e->fp[l]) / (f - e->fp[l]) * (t - e->tp);
                std::printf("%s %d %.4f %.6f\n", on ? "on" : "off", l, tc, e->net->calcAlpha(tc));
            }
            e->on[l] = on; e->fp[l] = f;
        }
        e->tp = t;
    }
};
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    Network *net = new Network(std::string(argv[1]));
    if (net->N_Neurons == -1 || !net->stepwise) return 1;
    Edges e; e.net = net;
    const char *rgf[4] = {"RGF_NaP_L_hind", "RGF_NaP_R_hind", "RGF_NaP_L_front", "RGF_NaP_R_front"};
    for (int l = 0; l < 4; ++l) {
        e.idx[l] = -1;
        for (auto &n : net->names) if (n.second == rgf[l]) e.idx[l] = n.first;
        if (e.idx[l] < 0) return 1;
    }
    ode_system sys; sys.net = net;
    // From here as in Simulator::run(double), stepwise branch.
    typedef runge_kutta_fehlberg78<myvec> error_stepper_type;
    runge_kutta4<myvec> rk;
    auto controlled_stepper = make_controlled(1e-5, 1e-5, error_stepper_type());
    myvec x = net->genInitialCond();
    net->randomGen.calculateUntil((double)((net->nSteps * 2 + 1) * net->stepDur));
    integrate_const(rk, sys, x, 0.0, 1.0, 0.0001);
    integrate_adaptive(controlled_stepper, sys, x, 0.0, (double)(net->nSteps * net->stepDur * 2), 0.00001,
                       EdgeObserver{&e});
    return 0;
}
EOF
g++ -std=c++14 -O3 -I"$inc" -I"$mdb/src" -c "$work/bin/ref.cpp" -o "$work/bin/ref.o"
g++ "$work/bin/ref.o" "$mdb/Network.o" $lib -o "$work/bin/ref"

model=$work/bin/model.txt
sed 's|^//sigmaNoise .*|sigmaNoise 0|' "$mdb/models/Danner-etal-eLife.txt" >"$model"
grep -q '^sigmaNoise 0$' "$model"
grep -q '^stepwise 50 10000 0.02 1.05' "$model"

cat >"$work/bin/bif.py" <<'EOF'
"""Edge events (on|off leg t alpha) of the stepwise protocol -> one CSV row per alpha step and direction."""
import cmath, math, sys

N_STEPS, DUR, A0, A1 = 50, 10000.0, 0.02, 1.05
CYCLES = 5
on = {l: [] for l in range(4)}
off = {l: [] for l in range(4)}
for line in open(sys.argv[1]):
    s = line.split()
    if s[0] in ('on', 'off'):
        (on if s[0] == 'on' else off)[int(s[1])].append(float(s[2]))


def cycles(leg, t0, t1):
    """The last CYCLES complete cycles [a, b) of leg with t0 <= a, b < t1."""
    o = [t for t in on[leg] if t0 <= t < t1]
    return list(zip(o, o[1:]))[-CYCLES:]


def phase(cyc, other):
    z, n = 0j, 0
    for a, b in cyc:
        t = next((t for t in on[other] if a <= t < b), None)
        if t is None:
            return math.nan, 0.0
        z += cmath.exp(2j * math.pi * (t - a) / (b - a))
        n += 1
    return (cmath.phase(z / n) / (2 * math.pi)) % 1.0, abs(z / n)


windows = [('up', k, k * DUR) for k in range(N_STEPS + 1)]
windows += [('down', k, (2 * N_STEPS + 1 - (k + 1)) * DUR) for k in range(N_STEPS - 1, 0, -1)]
rows = []
for direction, k, start in windows:
    alpha = A0 + k * (A1 - A0) / N_STEPS
    t0, t1 = start + DUR / 2, start + DUR
    hind, fore, rh = cycles(0, t0, t1), cycles(2, t0, t1), cycles(1, t0, t1)
    if min(len(hind), len(fore), len(rh)) < 2:
        rows.append(['%.4f' % alpha, direction] + [''] * 7 + ['%d' % len(hind), '', '', '0'])
        continue
    ph = [phase(hind, 1), phase(fore, 3), phase(hind, 2), phase(hind, 3)]
    per = [b - a for a, b in hind]
    p = sum(per) / len(per)
    sd = math.sqrt(sum((x - p) ** 2 for x in per) / len(per))
    f = sum(next(t for t in off[0] if t > a) - a for a, _ in hind) / len(hind)
    p_rh = sum(b - a for a, b in rh) / len(rh)
    f_rh = sum(next(t for t in off[1] if t > a) - a for a, _ in rh) / len(rh)
    rows.append(['%.4f' % alpha, direction] + ['%.4f' % x for x, _ in ph] + [
        '%.3f' % p, '%.3f' % f, '%.3f' % (p - f), '%.3f' % f_rh, '%.3f' % (p_rh - f_rh), '%d' % len(hind),
        '%.3f' % sd, '%.4f' % min(r for _, r in ph), '0'])


def in_sync(row):
    """LR hind within G0a's phase tolerance of 0."""
    return row[2] != '' and min(float(row[2]), 1.0 - float(row[2])) <= 0.02


# The synchrony breakup: the first down row whose LR hind leaves 0 after a row at 0.
down = [r for r in rows if r[1] == 'down']
for prev, row in zip(down, down[1:]):
    if in_sync(prev) and not in_sync(row):
        row[-1] = '1'
        break
print('alpha,direction,phase_lr_hind,phase_lr_fore,phase_homolateral,phase_diagonal,'
      'period_ms,t_f_ms,t_e_ms,t_f_rh_ms,t_e_rh_ms,cycles,period_sd_ms,phase_r_min,sync_breakup')
for row in rows:
    print(','.join(row))
EOF

cat >"$work/bin/cmp.py" <<'EOF'
"""G0a (amended), port against the fixture: cmp.py <fixture> <port, noise off> <port, perturbed> <label> [report].
Prints each failing row and a summary line; exits 1 on a failure unless `report` is given."""
import csv, sys

ref, off, pert = (list(csv.DictReader(open(p))) for p in sys.argv[1:4])
label, report = sys.argv[4], len(sys.argv) > 5
PH = ['phase_lr_hind', 'phase_lr_fore', 'phase_homolateral', 'phase_diagonal']
T = ['period_ms', 't_f_ms', 't_e_ms', 't_f_rh_ms', 't_e_rh_ms']
for q in (off, pert):
    assert [(r['alpha'], r['direction']) for r in ref] == [(r['alpha'], r['direction']) for r in q]


def num(row, k):
    return float(row[k]) if row[k] else float('nan')


def mirror(q):
    """The same row with left and right swapped: LH <-> RH, LF <-> RF."""
    h, f, ho, di = (num(q, k) for k in PH)
    m = dict(q)
    m.update(phase_lr_hind=(1 - h) % 1, phase_lr_fore=(1 - f) % 1, phase_homolateral=(di - h) % 1,
             phase_diagonal=(ho - h) % 1, t_f_ms=q['t_f_rh_ms'], t_e_ms=q['t_e_rh_ms'],
             t_f_rh_ms=q['t_f_ms'], t_e_rh_ms=q['t_e_ms'])
    return {k: float(v) if k in PH else v for k, v in m.items()}


def misses(r, q):
    why = []
    for k in PH:
        d = abs(num(r, k) - float(q[k] if q[k] != '' else 'nan')) % 1.0
        if not min(d, 1.0 - d) <= 0.02:
            why.append('%s %s vs %.4f' % (k, r[k], float(q[k] or 'nan')))
    for k in T:
        if not abs(float(q[k] or 'nan') / num(r, k) - 1.0) <= 0.02:
            why.append('%s %s vs %s' % (k, r[k], q[k]))
    return why


def breakup(rows):
    return next((i for i, r in enumerate(rows) if r['direction'] == 'down' and r['sync_breakup'] == '1'), None)


bad, up_ok, down_ok, mirrored, n_up, n_down = 0, 0, 0, 0, 0, 0
i_ref, i_port = breakup(ref), breakup(pert)
gate = i_ref is not None and i_port is not None and abs(i_ref - i_port) <= 1
exempt = min(i_ref, i_port) if gate and i_ref != i_port else None
if not gate:
    bad += 1
    print('FAIL %s: synchrony breakup, fixture %s, port %s' % (
        label, i_ref is not None and ref[i_ref]['alpha'], i_port is not None and pert[i_port]['alpha']))
for i, r in enumerate(ref):
    if r['direction'] == 'up':
        n_up += 1
        why = misses(r, off[i])
        up_ok += not why
    else:
        if i == exempt:
            continue
        n_down += 1
        why = misses(r, pert[i])
        if why and not misses(r, mirror(pert[i])):
            why, mirrored = [], mirrored + 1
        down_ok += not why
    if why:
        bad += 1
        print('DIFF %s alpha %s %s: %s' % (label, r['alpha'], r['direction'], '; '.join(why)))
print('%s: up %d/%d; down %d/%d (%d as the L/R mirror); breakup alpha fixture %s, port %s; exempt row %s' % (
    label, up_ok, n_up, down_ok, n_down, mirrored, i_ref is not None and ref[i_ref]['alpha'],
    i_port is not None and pert[i_port]['alpha'], exempt is not None and ref[exempt]['alpha'] + ' down'))
sys.exit(1 if bad and not report else 0)
EOF

"$work/bin/ref" "$model" >"$work/ref.events"
python3 -I "$work/bin/bif.py" "$work/ref.events" >"$work/ref.csv"
mkdir -p "$repo/tests/fixtures" "$repo/assets/physcat"
cp "$work/ref.csv" "$repo/tests/fixtures/danner2017_bif.csv"
cp "$mdb/models/Danner-etal-eLife.txt" "$repo/assets/physcat/danner2017.txt"
echo "wrote tests/fixtures/danner2017_bif.csv ($(($(wc -l <"$work/ref.csv") - 1)) rows)"

[ -n "$check" ] || exit 0
# The port, unchanged but for alpha: its linear ramp becomes the model's stepwise schedule. RK4 at 0.02 ms.
mkdir "$work/port"
cp "$check/gen.py" "$check/sim.c" "$work/port/"
(cd "$work/port" && python3 -I gen.py "$mdb/models/Danner-etal-eLife.txt" >/dev/null)
sed -i 's|^static double alpha(double t){.*}$|static double alpha(double t){ double m=50.5*10000, tb=t>m?2*m-t:t; return 0.02+floor(tb/10000)*(1.05-0.02)/50; }|' \
    "$work/port/sim.c"
grep -q 'floor(tb/10000)' "$work/port/sim.c"
gcc -O2 -o "$work/port/sim" "$work/port/sim.c" -lm
# Noise off for the up rows; for the down rows seeded OU noise (seed 1), the gated 1e-9 pA and, reported only,
# 1e-12 and 1e-6.
for sig in 0 1e-12 1e-9 1e-6; do
    "$work/port/sim" 0 0 0 0 1000000 0.02 $sig 1 0 0 0 0 0 0 0 0 >"$work/port-$sig.events" &
done
wait
for sig in 0 1e-12 1e-9 1e-6; do
    python3 -I "$work/bin/bif.py" "$work/port-$sig.events" >"$work/port-$sig.csv"
done
python3 -I "$work/bin/cmp.py" "$work/ref.csv" "$work/port-0.csv" "$work/port-1e-12.csv" 'OU 1e-12 (report)' report
python3 -I "$work/bin/cmp.py" "$work/ref.csv" "$work/port-0.csv" "$work/port-1e-6.csv" 'OU 1e-6 (report)' report
python3 -I "$work/bin/cmp.py" "$work/ref.csv" "$work/port-0.csv" "$work/port-1e-9.csv" 'G0a, OU 1e-9'
