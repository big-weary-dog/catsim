# Physcat muscle-level actuation (stage 3, for M6)

Status: design, for critique. Tags: **[E]** an estimate or choice of ours; **[to read]** a source named but
not yet read into the reference (`assets/reference/cat-reference.json`). Everything else cites a source
already in the reference, the code, or a measurement made for this design.

## 1. Why

The ABA engine drives every hinge with a spring-damper law whose torque is boxed by a per-hinge cap
(`aba/caps.rs`: the lumped `muscle.rs` table, or the Hill units of `physcat/hill`). The jump report (#87, in git history before this cleanup:
`src/physcat/jump/REPORT.md`) and the 17 Dec actuation critique (in the fleet's shots, not
in the repo) show
that per-hinge caps cannot produce a jump, for structural reasons:

- **Biarticular muscles.** Each cap is computed with the other joints at rest and still. So MG and PLA are
  scored as shortening at the full ankle rate, while in a real jump knee extension keeps them near
  isometric (Bobbert & van Ingen Schenau 1988; Zajac 1993). The modelled ankle cap falls from 1.59 to
  0.19 N·m at 10 rad/s, and the ankle collapses under the push (#87).
- **No state.** Caps have no tendon length and no activation, so there is no pre-stretch, no tendon
  recoil and no catapult (Roberts & Azizi 2011).
- **The controller asks for torques**, not muscle effort. So it cannot trade between units that share a
  joint, and it does not control the trunk's pitch or the ground force's direction (#87, review). It
  reaches 0.71–0.73 m/s against the 3.43 m/s reference (HarrisSteudel2002).

Stage 2 (caps at the leg's actual angles and rates; #89's end-rate force–velocity) helps only in part,
since a cap per hinge still splits each biarticular unit's force between hinges. Stage 3 removes the
per-hinge abstraction: **each muscle–tendon unit (MTU) is simulated, its force acts on every joint it
crosses, and controllers output activations**, as in muscle-driven characters (Wang et al. 2012; Geijtenbeek
et al. 2013; Lee et al. 2019; compare Jiang et al. 2019's state-dependent torque limits).

**Use what exists.** No maintained Rust crate simulates Hill MTUs inside an articulated solver for Bevy
0.20. OpenSim and MuJoCo (whose muscle actuators act through tendons; Todorov et al. 2012) are C++ engines
outside the decided stack. The Hill library (`physcat/hill`, #79, #86, #88) and the ABA solver are ours and
already cited, so this design extends them.

**Data honesty (which numbers this rests on).** On main the thigh units' F0 (IP, RF, vasti, BFA, HAM)
were set [E] so that the joint groups' isometric torque matched the lumped `muscle.rs` STRENGTH table. That
is one estimate fitted to another.
- **What #88 replaces.** #88 replaces RF, VL/VM/VI (split), BFA and HAM with Karabulut 2020 Table 2 [M]
  (F0, fibre length and pennation, which that table takes from Sacks & Roy 1982 and MacFadden & Brown
  2010). It adds AM, SMA, SMP, LG, FHL and FDL from the same table.
- **What is still [E] after #88:**
  - IP's F0 and architecture, still fitted to STRENGTH;
  - every thigh unit's fibre type and Vmax (no thigh fibre-type data has been read);
  - every thigh unit's tendon slack length;
  - the gluteals and quadratus femoris, which are not modelled at all.
- **What this design rests on.** Every budget, residual and gate here uses #88's values. M6.0 starts
  only after #88 lands.

## 2. MTU state

Each unit keeps two states, as the library's `MtuState` already does:

- **Fibre length x** along the tendon, with constant-thickness pennation. The force is
  F = F0·(a·(FL·FV + FPE2) + FPE1)·cos α, in series with a compliant tendon FSE: Brown–Cheng–Loeb curves
  (Cheng 2000 Table 1; BrownScottLoeb1996), as now.
- **Activation a**, first-order: da/dt = (u − a)/τ, with τ_act when u > a, else τ_deact (Zajac 1989;
  Thelen 2003). The reference's τ_act = 10 ms and τ_deact = 40 ms are Millard 2013's defaults, from
  human data, and are tagged [E].
  - **Cat data:** Burke 1967 gives twitch times to peak of 40 ms or more for slow units and 30 ms or less
    for fast units (in the reference). Cheng 2000 Table 1 also lists the rise and fall times of its
    activation filter per fibre type (Brown & Loeb 2000) [to read].
  - **M6.0** reads them in and sets each unit's τ from its slow-fibre share (Cheng 2000's mixed-unit
    form [to read]), keeping the first-order law. Brown & Loeb's frequency-dependent rise, sag and yield
    stay out [E: the controller sets excitation, not firing rate].

**Why stateful, not the equilibrium.** The quasi-static equilibrium (`Muscle::equilibrium`, made
continuous through Vmax in #88 after Millard 2013) has no tendon state, so it can't store energy. It also
costs about 0.32 ms per unit call (§8). It stays for the cap tables until they retire, and for budgets and
plots.

**The fibre integrator changes.** Today's integrator runs RK4 with substeps of at most 0.1 ms
(`DT_MAX`), so it costs 9.5 µs per unit per physics substep (§8). It also inverts FV, which is undefined
at low activation (hence `A_MIN`, `DRIVE_MIN`). M6.0 replaces it with **one backward-Euler step per
physics substep**. That is the implicit, inverse-free form of van den Bogert et al. 2011 and De Groote et
al. 2016:

  R(x⁺) = F_T(l⁺ − x⁺) − F_fibre(x⁺, a⁺, v(x⁺)) = 0,   v(x⁺) = (x⁺ − x)/h, converted to the fibre's own
  speed in L0/s.

- R is monotone in x⁺ wherever the FV term (its slope over h) outweighs the descending force–length
  limb, where fibre force falls as x grows. At h = 1/480 s that should hold [E]. So a bracketed root
  is unique, and false position finds it. M6.0 confirms this by scanning R over every unit's range.
- On the prototype (§8) it takes 14 residual evaluations to reach 1e-6 F0, in 1.4 µs.
- It needs no FV inverse and no activation floor for the inversion. It is unconditionally stable in the
  fibre, the way the solver's drives are.
- The bracket's short end is the fibre at −Vmax over the substep. So the shortening limit is built in,
  which is #89's property ("no drive powers its hinge past its muscles' shortening speed"), and needs no
  separate check.

## 3. From muscle force to the ABA step

### 3.1 Options

- **(a) Explicit.** Each MTU's force at the substep's start is applied as joint torques τ = Σ r·F. This
  is unstable on the light links. A unit's force–velocity slope, seen at the joint, is a damping of
  c = r²·F0·FV′/L0. For SOL [E: F0 ≈ 20 N, FV′ ≈ 5 per L0/s, L0 ≈ 0.04 m, r ≈ 1 cm] that is about
  0.25 N·m·s/rad. On a tarsus-and-paw inertia of order 1e-4 kg·m² [E], h·c/I is about 5 at 480 Hz, well
  past explicit Euler's limit of 2. The tendon's series stiffness is near the limit too: FHL's k_t is
  about 17 kN/m (#88 probe).
- **(b) Implicit, diagonal.** Linearise each unit's force in joint rate and add the diagonal of
  Jᵀ·diag(dF/dv)·J to the hinge's armature, as the drives' implicit damping is now (`solver.rs` step 1).
  This is stable, but it drops the off-diagonal coupling that a biarticular unit puts between hip and
  knee, or knee and ankle. That coupling is the reason for this stage.
- **(c) Implicit, a muscle row in the PGS (recommended).** Each MTU is a one-sided constraint row whose
  Jacobian is its moment-arm vector over every hinge it crosses: v_mtu = −Σ_j r_j(q)·q̇_j. That is a
  cable or tendon row, as MuJoCo's tendon actuators are (Todorov et al. 2012). Its impulse is
  soft-constrained (Catto 2011, already used for the capped drives):
  - The force is F⁺ = F̂ + (∂F/∂v)·(v⁺ − v̂), floored at 0.
  - F̂ is the unit's force from its state at the predicted MTU speed v̂. ∂F/∂v is the series slope:
    tendon stiffness times h, in series with the fibre's FV slope, from the same backward-Euler step.
  - So a muscle only pulls, and pulls at most what its state allows at the speed it ends with. The row's
    Delassus entry couples every joint the unit crosses through the articulated inertia, which is exact
    for biarticular units.

### 3.2 The recommended step

1. **Free motion.** Run as now, with the MTU forces out of the drives. Hinges with no cited units (§3.4)
   keep their drive law and caps.
2. **Rows.** Each MTU adds one joint-space row beside the contacts, limits and capped drives, and joins
   the same PGS and warm start. Muscle rows have only joint terms, so the test-impulse response is a
   joint impulse along the row's path (`respond`), as limit rows already are.
3. **After the solve.** Each unit's fibre state takes its backward-Euler step with the MTU length it
   actually reached (l⁺ from q⁺) and the activation stepped exactly over h.

**One linearisation for both (row consistency).** The row and the fibre step must agree, or the impulse
the bodies feel differs from the force the state carries.
- **The row's force law.** Before the sweeps, each unit solves its backward-Euler root at the predicted
  length l̂⁺ (§2). That gives F̂, and the derivative dF/dl⁺ of that same implicit step by the implicit
  function theorem: the tendon's stiffness in series with the fibre's ∂F/∂x⁺, which includes the FV term
  through v = (x⁺ − x)/h. The row's force is F = F̂ + (dF/dl⁺)·h·(v⁺ − v̂), floored at 0, so its
  compliance is the step's own.
- **After the solve,** the fibre takes one Newton correction from the linearised x⁺ at the reached l⁺, not
  a fresh root.
- **The check.** The mismatch |F_row − F_state| is measured every substep. Its worst case is a gate
  (≤ 1% F0 [E], M6.0), and the reached force carries into the next substep's F̂. A row re-linearises at
  the reached length (a fresh root there, then the solve re-run, at most three times a substep) when its
  mismatch passes 0.5% F0 or the reached length is more than 0.2 mm from l̂⁺ [E].
4. **Report.** Each substep reports its applied muscle forces, fibre speeds, activations and tendon
   energies to the measurements (§9).

**Pinned (Featherstone 2008 §9).** The ABA's joint-space step and the PGS rows are unchanged in kind;
only the row type is new. The block solve of limit rows (`limit_block_every`) may take muscle rows too
[E: measure in M6.0 whether PGS converges on the knee's three-vasti-plus-RF stack].

### 3.3 Muscle paths

Moment arms come from the Hill library's arm shapes (`hill/geometry.rs`). The library is exact in the
sense that r = −dl/dθ for each joint it crosses (Burkholder & Nichols 2004; Rahmati 2024; Karabulut
2020). It covers hip, knee, ankle, shoulder and elbow, 23 units a side (#88).

Each unit maps from the library's included angles to the ABA's hinge angles through a fixed offset and
sign per joint. That offset is the one `HillCaps` already uses: Hill's elbow convention reads about 15°
under the rest pose (`aba/caps.rs`).

### 3.4 What retires, and when

- **`HillCaps` and its cap tables** are deleted in M6.0, with no parallel path. The Hill hinges move to
  rows in the same PR, and every scene moves through the adapter (§4.0).
- **The caps-versus-Hill comparison and the jump's budget tests** move to the rows.
- **`Drive::Law` with `MuscleCaps`** stays for hinges with no cited units:
  - hip and shoulder ab/adduction, scapula, carpus, digits, neck, tail;
  - lumbar, until §7.
  Each retires when its units are cited; adding units is a reference change, not an engine change.
- **The lumped `muscle.rs` table** is then used only by those hinges, and by the stance QP's caps for them.
- **#89's end-rate force–velocity** stays for the remaining capped drives.
- **Duplication, named.** The Hill units have sagittal moment arms only, but some of them also act out
  of plane.
  - AM is an adductor: it is a hip-extension row here, and the lumped hip ab/adduction cap
    (`muscle.rs` HindAbduction) also counts the adductors' capacity. So the same tissue is counted twice.
    The gluteals have the same problem once they are units.
  - Until then the duplication is reported (the ab/ad cap's share that AM's F0 explains [to read: the
    lumped table's sources]), not hidden.
  - **Stage M6.5b**, before gait's lateral balance needs it, adds out-of-plane moment arms for AM and the
    gluteals, retires the ab/ad cap for the hind limb, and gates the ab/ad work in stance on the existing
    stance gates. Its source is cat hip ab/adduction moment arms [to read: Burkholder & Nichols 2004
    cover the sagittal arms; a three-dimensional source is still to find].

The remaining Law drives are the passive and postural tone of joints we do not yet model. This is stated
in the report each stage writes, not hidden.

## 4. Controller output: activations

### 4.0 M6.0's adapter: any torque target to activations

So that every scene runs on muscles from M6.0, before any controller is rewritten, M6.0 ships a generic
**torque-to-activation adapter**.
- **The torque each hinge wants.** Any controller that writes a `Drive::Law` (k, c, θ_eq) for a muscled
  hinge has its law evaluated at the substep's state: τ* = k·(θ_eq − θ) − c·θ̇.
- **The QP.** The vector τ* goes per leg to the unit QP of §4.1, without the paw-wrench term: it finds
  the unit forces whose joint torques Σ r·F best match τ*, at least effort.
- **Excitations.** The tracker below turns the result into excitations.
- **What it means for the gates.** Stance, gait, righting and landing keep their controllers and their
  gates, now on muscles. A scene that loses a gate under the adapter is a finding about its torques
  (they asked for more than the units give), reported in M6.0. Later stages replace the adapter's input
  with native muscle-level controllers.

Every controller writes **excitations u ∈ [0, 1] per unit**, plus the existing Law targets for un-muscled
hinges. Two layers, after Computed Muscle Control (Thelen & Anderson 2006; Thelen, Anderson & Delp 2003):

- **Distribution.** A QP picks unit forces for the wrench and joint torques the posture or motion
  controller wants (§4.1).
- **Tracking, with a look-ahead (CMC).** A one-substep inversion of the activation filter would ask for
  bang-bang excitations at every target change. Instead, each unit's excitation is chosen as in Computed
  Muscle Control:
  - The target is the force T = 10 ms ahead (Thelen, Anderson & Delp 2003 use T = 10 ms).
  - Activation and fibre are predicted over T at constant u. The unit's force is affine in activation at
    its fibre length and speed, F = F_pas + a·F_act(x, v), so the u that reaches the target is closed
    form.
  - A PD term on the force error is added: F*_corrected = F* + k_p·(F* − F) + k_d·d(F* − F)/dt. Thelen
    et al. 2003 put PD on kinematics; here the force error is the tracked quantity. The gains are [E],
    tuned in M6.0 on the library-agreement scene.
- **A stretch reflex (M6.1).** The tracker's output gets a reflex term, so stance holds against
  pushes the QP has not seen yet:
  - The term follows Prochazka, Gillard & Bennett 1997: positive force feedback and length feedback for
    the cat's ankle extensors [to read].
  - Its delay is a cited short-latency reflex delay [to read, same source].
  - Its gains are read from that source. Until they are read, the term is [E] and off by default.

### 4.1 Stance: the QP becomes static optimisation

Today's stance QP (`qp.rs`) chooses paw forces F to track a body wrench w*, with each leg hinge's torque
(Jᵢᵀ Fᵢ)_j bounded by its cap and weighted by its effort. It becomes:

```text
min_{F, a}  ‖S(A F − w*)‖²  +  Σ_m ρ_m · a_m²  (+ the un-muscled hinges' effort terms, as now)
s.t.  Σ_m r_mj(q) · (F_pas,m + a_m F_act,m)  =  (Jᵢᵀ Fᵢ)_j + g_j    for each muscled leg hinge j
      0 ≤ a_m ≤ 1;   the friction pyramid on F, as now
```

- **The cost.** Σ a² is minimum activation squared, which approximates fatigue and effort (Crowninshield
  & Brand 1981, who use the cube; Anderson & Pandy 2001 show that static optimisation matches dynamic
  optimisation in gait). The weights are ρ_m = 1 [E], or F0-weighted, chosen in M6.1 against §9.
- **The rows.** The torque rows become equality rows over activations. Biarticular units appear in two
  hinges' rows, so the optimiser shares them between joints itself (§5).
- **The size, and its block structure.** Four paws' 12 force components plus 46 activations, against 12
  now. But each leg's variables (3 paw forces and 6 to 17 activations) meet the other legs' only through
  the 6-dimensional wrench term. So the KKT system is block-diagonal plus a rank-6 coupling: each leg's
  block is factored alone and the wrench is solved by a 6 × 6 Schur complement. The active-set changes
  stay per leg (Nocedal & Wright 2006 §16.5 for the active set; §16.2 for the Schur complement). Its
  cost is measured in M6.1 against the 2 ms frame budget (§8).
- **Gravity-limited hinges.** The equality can be infeasible: today that is a hinge with bound 0, whose
  units can't hold up the limb. So the equality is softened into the tracking cost with weight 10³, as w*
  is, and F = 0 and a = 0 stay feasible. The miss shows in the residual.

### 4.2 Motion plans over activation patterns

The jump and landing are not static. Each is a plan of **excitation patterns per synergy group**,
optimised offline by the existing CMA-ES (`physcat/cma.rs`), with the QP's feedback on top:

- **Groups [E].** Hip extensors (BFA, AM, SMA, HAM, SMP); knee extensors (vasti); RF; ankle extensors
  (SOL, MG, LG, PLA, FHL, FDL); TA; the fore groups; lumbar.
- **The pattern per group.** An onset, a ramp and a level, then off: three to four numbers per group, so
  about 30 numbers for the jump [E].
- **The prior.** Pandy et al. 1990 found the optimal excitations for a maximum-height jump to be close to
  bang-bang, in a proximal-to-distal sequence. That matches the cat's hip–knee–ankle sequence (Zajac
  1981, in the reference). Their result is the prior, and the initial plan is that sequence.
- **One launch controller.** The plan does not output activations to be added to the QP's. It outputs,
  over time, the QP's **inputs**:
  - a ground-force direction d(t) and a pitch-rate target;
  - each group's activation **lower bound** a_min(t): its onset and pre-activation, from the patterns
    above.
  The QP in **maximum-effort mode** then serves them, with a_min ≤ a ≤ 1:

```text
min_{F,a} −d·ΣF + 10³·(pitch-moment error)² + ε·Σ a²
```

  So one optimiser owns every activation, and the plan shapes it only through targets and bounds. That
  answers the review's point that pitch and ground-force direction were not controlled. CMA-ES then
  searches the plan's timings, directions and bounds.
- **Landing.** The plan pre-activates the extensors before touchdown (Prochazka 1977: about 60 ms, in
  the reference). After touchdown the QP tracks a decelerating wrench, so the joints absorb the energy
  and do not lock.

## 5. Biarticular coordination

Bobbert & van Ingen Schenau 1988 and van Ingen Schenau 1989 show that the biarticular units (RF, HAM,
SMP, MG, LG, PLA) transfer power from proximal joints to distal ones in a jump. The knee extends while
the ankle extends, so the gastrocnemius stays near isometric and its force does ankle work powered by the
knee extensors.

- **In this design** the transfer is built in, not added: rows act on every joint a unit crosses (§3.1c),
  and the unit's length is computed from all the joints it crosses. Nothing in it is a special case.
- **A measurement, not a tuning knob.** M6.2 reports MG's and PLA's fibre speeds through the launch and
  the knee-to-ankle power transfer through them. It is not gated: no cat measurement of their fibre
  speeds in a jump has been read. Bobbert & van Ingen Schenau 1988's near-isometric gastrocnemius is
  human.
- **Both-joint antagonists** (RF against HAM at the hip and knee) are handled by the same QP. Any
  co-contraction the QP chooses is reported, since cats co-contract in landing (Prochazka 1977) and in
  stance [to read: Macpherson's stance EMG].

## 6. Tendon storage and the catapult

The tendon is the unit's series spring, F_T(l_T) from Cheng 2000 (FSE). Stored energy E_T = ∫F_T dl_T is
reported per unit per substep.

- **Gait.** Prilutsky 1996 gives the tendon-recoil share of positive work in walking: soleus 21–50%,
  gastrocnemius 14–30%, plantaris 18–25%, falling with speed (in the reference). M6.5 checks it.
- **Jump.** The #87 budget, on #88's units at 0.15 s, gives stored tendon energy at the start of the push
  of 1.8 J (squat) and 2.65 J (countermovement). That is about 8% of the 33.6 J needed [measured]. So a
  catapult alone can't close the gap, and this design does not promise it. In frogs a catapult needs a
  latch that holds the joint while the muscle loads the tendon (Astley & Roberts 2012). No anatomical
  latch is known in cats.
  - The plan's search may find a co-contraction latch: TA holding the ankle while the triceps surae
    loads.
  - The countermovement's stretch–shorten is free, since the state carries it through.
  - Bobbert 2001 shows that the jump height of a simulated squat jump depends on tendon compliance. M6.2
    reports the jump at tendon compliance ±20% [E] as a sensitivity, not a tuning knob.

## 7. The epaxial unit: data gap

The #87 budget on #88's cited units, both legs, comes to:
- 8.6 J (equilibrium) to 9.7 J (countermovement) at 0.15 s;
- a 17.3 J hind ceiling with no force–velocity loss;
- fore limbs adding 4.8 J, or 7.3 J at their ceiling.

That leaves **9 to 20 J of the 33.6 J** (33.6 − 24.6 at the ceilings; 33.6 − 8.6 − 4.8 at 0.15 s) that only the spine (or an unmodelled hind source) can give.

**Scaled by measured mammalian muscle.** Askew & Marsh 1997 give the measured maximum cyclic power of
mouse muscle at 37 °C as 92 W/kg (soleus) and 247 W/kg (EDL) (abstract; PubMed 9364020). Sustained over
the 0.15 s launch that is 14–37 J/kg. Treating cyclic power as a per-launch bound is [E]: a single
contraction may do better.
- **The residual.** At those rates the spine would need 0.24–0.55 kg of epaxial muscle (37 J/kg), or up
  to 1.4 kg (14 J/kg).
- **The check on the legs.** The same rate checks the hind units: 2 × 196 g × 37 J/kg = 14.5 J, against
  the units' 17.3 J ceiling with no force–velocity loss. So the hind numbers are of the right order.
- **The frog figure is dropped.** The earlier 36–60 J/kg figure came from frog search snippets, not a
  read source.

This residual is circular: it says what the spine must supply, not that a cat's spine does.

- **Data gap.** No cat epaxial mass, PCSA, fascicle length or lumbar moment arm has been read.
  - **Candidates:** Cuff et al. 2016 (*J Anat* 229, hindlimb and lumbosacral, Table S1: masses and fascicle
    lengths across felids, behind PMC's browser check) [to read]; Carlson 1978 (cat lumbar back muscle
    morphology and contraction properties) [to read].
  - **EMG timing:** English 1980 (the cat's lumbar spine in stepping) [to read]; Schilling & Carrier 2010
    (epaxial EMG in dogs, by gait) [to read].
- **The design once the data is read.**
  - **The units.** One lumped extensor unit per side (multifidus and longissimus) and one flexor
    (iliopsoas's lumbar part, already a hip unit in #88, plus the abdominal wall [to read]). Each crosses
    the seven lumbar pitch hinges, with moment arms from vertebral geometry (spinous-process height
    [to read]), as one muscle row per unit over seven joints.
  - **The engine.** The row type takes any number of joints, so this needs no engine change.
  - **Scope.** It touches the cap table's rest array, so it needs its own scope (raised earlier).
- **Until then** the lumbar stays a `Drive::Law` with the lumped cap. Its torque target goes through
  the adapter only where it has units; the lumbar has none, so it stays a Law drive.
  - **M6.2 gates the jump** only on measured data that the spine's absence doesn't decide: the hip–knee–
    ankle extension order and the launch duration (Zajac 1981).
  - **Reported, not gated:** take-off speed, rise and mean hind GRF are reported against the reference
    until M6.6.
  - **M6.6** turns those into gates once the epaxial unit is cited. If the cited spine still can't close
    the gap, that is a finding for the reference (body mass, the 3.43 m/s itself), not a reason to scale
    F0. No [E] fraction of the model's own ceiling is gated: that would test the model against itself.

## 8. Cost

The prototype was timed on this machine (Ryzen 7 8700F), on the 23 units of #88, in release, warm, and
averaged over 2000 states per unit. It was a throwaway test, not committed.

| Per unit | Time |
|---|---|
| quasi-static equilibrium (#88's fixed point) | 324 µs |
| `MtuState::step` over one 1/480 s substep (RK4, ≤ 0.1 ms) | 9.5 µs |
| backward-Euler fibre step (§2), false position to 1e-6 F0, 14 evaluations | 1.4 µs |
| one fibre-force evaluation | 0.06 µs |

- **The frame.** At 240 Hz × 2 substeps, a 60 Hz frame has 8 substeps. 46 limb units take 46 × 8 × 1.4
  µs ≈ **0.5 ms per frame** for the fibre states, and lumbar units would add 4 to that.
- **The solver.** The whole ABA step is 0.33–0.40 ms per frame in the scenes now, and the solver
  standing alone is 0.34 ms at 31 bodies (`aba/REPORT.md`). The 46 joint rows join about 16 contact rows
  and 60 limit rows [E]. M6.0 measures what they add to the Delassus build and the sweeps.
- **The budget [E].** The whole physcat step stays at **2 ms per frame** or less. That is still below
  avian's 2.7–4.2 ms, which it replaced.
- **If that's over**, in order:
  - step the fibre once per 240 Hz step, holding the row's linearisation across both substeps;
  - warm-start the root from the last substep's slope (Newton, 3 to 4 evaluations);
  - lump twin units (VM and VI) [E].
- **The stance QP** grows from 12 to 58 variables. M6.1 benches it, budget 0.3 ms [E].

The equilibrium's cost (324 µs here; about 26 µs since its two roots are found by false position) is why it
stays off the runtime path. The cap tables that read it are filled from when the caps are made (near the standing
pose first, the rest in the background), and retire in M6.0.

## 9. Migration and self-evaluation

Each stage is one PR, or a few, with its gates. A stage lands only if its own gates pass and every
earlier gate (stance, gait, righting, landing, jump, cap replay) still passes or is moved deliberately to
the new actuation in the same PR. The stages run in this order, the cheapest validation first and the
jump as early as the engine allows (the critic's order).

| Stage | What moves | Gates: data it is checked against |
|---|---|---|
| **M6.0 Engine** | MTU rows (§3), backward-Euler states (§2), cited activation τ. The torque-to-activation adapter (§4.0), so every scene runs on muscles. `HillCaps` deleted. The PGS cost of the rows measured. | All of these are **verification** (the engine against our own Hill model), not validation against a cat. **Library agreement:** an isolated joint with units at fixed activation, held isometric, then stepped isokinetically at 0, ±2 and ±5 rad/s, matches `hill::joint_torques` at equilibrium within 2% [E] once settled. **Row consistency:** \|F_row − F_state\| ≤ 1% F0 [E] (§3.2). **Numerical dissipation:** a passive limb swinging on its units (a = A_MIN) loses energy at no more than the model's own damping (FPE1's η and FV) plus 2% per cycle [E], measured against the same limb at h/16. **Work loop:** a unit driven sinusoidally in length with phased stimulation (Josephson's work-loop method) does net work per cycle within 3% [E] of the library's RK4 integrator at 0.1 ms. **Shortening limit:** no fibre is faster than Vmax (Spector 1980 via Cheng 2000). **Every scene's existing gates** pass through the adapter, or the loss is reported as a finding (§4.0). **Cost:** §8 budget. |
| **M6.1 Stance** | The stance QP becomes static optimisation (§4.1). Leg hinges are driven by units; the rest keep Law. | Existing stance gates (#62): load split 0.58/0.42 (Lascelles 2007 et al.), rest pose (Day & Jayne 2007), push recovery. The stretch reflex (§4) from Prochazka et al. 1997, once read. The activation totals are reported, not gated. |
| **M6.2 Jump** | The launch plan over excitation patterns (§4.2), the max-effort QP, CMA-ES over about 30 numbers. | Gated: the hip–knee–ankle extension order and the 0.15 s launch (Zajac 1981). Reported against the reference until M6.6 (§7): take-off speed 3.43 m/s and rise 0.61 m (Harris & Steudel 2002), mean hind GRF 3.3 BW (Zajac 1981). Gated once read: EMG onset order against Zajac 1981's records [to read in full]; the MG and SOL forces in jumping (Walmsley et al. 1978 [to read]). Reported: MG and PLA fibre speeds (§5) and tendon energy. |
| **M6.3 Landing** | Pre-activation plan, then a decelerating QP. | Reference `landing.*`: pre-activation about 60 ms (Prochazka 1977); fore-to-hind delay and buffer times (Wu 2019); joint excursions and work per kg (Wu 2019); peak VGRF per limb (Wang 2019, gated only after its instrument is checked, per the critique: Wang's contact areas suggest a pressure mat that reads peaks low). |
| **M6.4 Righting** | The limbs' tuck and reach move to activations. The spine stays Law until §7. | Reference `righting.*`: front before rear 83 ms, 0.25 s to complete, 0.333 s drop-to-land from 1 m (Higurashi 2026); front/rear asymmetry (Kane & Scher 1969). The #89 retune's gates carry over. |
| **M6.5 Gait** | The gait scheduler (#84) drives stance legs through the QP. Swing is tracked by per-unit force targets from the existing swing torques. | Existing gait gates (the reference's `gaits.*`: speed, duty factor and phases per gait). New: tendon recoil share of positive work for SOL, MG and PLA (Prilutsky 1996, in the reference). Herzog et al. 1993 (abstract, read): gastrocnemius and plantaris peak forces rise with the intensity of the movement, while soleus peak force stays nearly the same across conditions. That trend is gated across the walk, trot and gallop, and the forces in N are gated once read. Force sharing among SOL, MG and PLA is checked against Prilutsky et al. 1997's measured forces (walk and trot, 0.4–1.8 m/s, three cats) [to read]. Their abstract reports that a minimum-fatigue criterion predicted stance forces with an error of 26–52% and r of 0.97–0.99, against 59–322% for minimum force or stress. So M6.5 tries that criterion in the QP's cost (§4.1). |
| **M6.6 Spine** | The epaxial units (§7), when cited. | The jump's full 3.43 m/s gate. Gallop lumbar flexion and extension timing (English 1980 [to read]). |

**How each stage evaluates itself.** Every stage's PR states the numbers it measured against each gate's
source, not just pass or fail, and puts its scene clips through the existing capture.

- **Writing to the reference.** Where a gate's data is [to read], the stage reads it into the reference
  first (its value, source and confidence), as #88 did for Karabulut 2020. It does not gate on a number
  quoted from memory.
- **The in-vivo cat forces.** Only the abstracts are openly readable so far, and they contain no forces
  in N. This design quotes nothing beyond those abstracts.

| Paper | What is open | Status |
|---|---|---|
| Walmsley et al. 1978, *J Neurophysiol* 41:1203 (MG and SOL in posture, locomotion and jumping) | No abstract retrieved from PubMed. The publisher refused automated fetches (403). Old *J Neurophysiol* issues are often free, so check by hand. | [to read] |
| Herzog et al. 1993, *J Biomech* 26:945 (gastrocnemius, soleus and plantaris tendon forces, 10 cats) | The PubMed abstract is open; the Elsevier full text is not. | Trend read; values [to read] |
| Prilutsky et al. 1997, *J Biomech* 30:1025 (static optimisation against measured forces) | The PubMed abstract is open; the Elsevier full text is not. | Criterion errors read; forces [to read] |
- **Measurements, not gates.** A measurement with no published counterpart is reported but not gated:
  co-contraction (§5), tendon energy in the jump (§6) and activation totals.

### 9.1 The M6.0 plan (ready to start)

M6.0 starts the moment #88 lands. It is one PR in five steps, each with its own focused check, in this
order:

1. **Units in the ABA.**
   - A muscle set per side maps #88's units onto the tree's hinges: the angle offsets and signs of §3.3.
   - Each unit holds its fibre and activation state, stepped by backward Euler (§2), with Cheng 2000's
     cat activation times read into the reference first.
   - *Check:* the prototype's 1.4 µs per unit holds inside the crate, and the work loop and the library
     agreement pass on a fixed joint (no rows yet: the joint is kinematically driven).
2. **Muscle rows.**
   - A new joint-space row kind spans several hinges: its one-sided, soft impulse comes from §3.2's shared
     linearisation, and it joins the PGS, its warm start and the convergence error.
   - *Check:* row consistency, numerical dissipation, and the cost of the Delassus build and the sweeps
     for 46 rows standing and in the jump's crouch. If PGS stalls on the knee stack, use the limit block
     (§10).
3. **The adapter** (§4.0): a per-leg unit QP with the block solve (§4.1) and the CMC tracker.
   - *Check:* an isolated leg tracks a commanded torque sweep, and the QP's cost is measured.
4. **The switch.** Every muscled hinge's Law drive goes through the adapter, and `HillCaps` and its
   tables are deleted, along with the caps-versus-Hill comparison. The jump's budget tests move to the
   rows.
   - *Check:* every scene's existing gates (stance, gait, righting, landing, cap replay). Losses are
     reported scene by scene.
5. **Report.** The numbers against each §9 M6.0 gate, the cost table, and clips of stance, a drop and the
   jump on muscles. Gated parts are marked apart from measured ones.

**First visible step (landed ahead of the plan).** The hind ankles run on soleus, the gastrocnemii and
plantaris as rows, chosen by the cap model (`PHYSCAT_CAPS=ankles`; the default is unchanged), and the cat
stands on them. Two simplifications hold until steps 3 and 4:
- **Excitation.** The ankle's law asks τ*, as in §4.0. One excitation for all four units is solved so
  that their isometric torque at the hinge's angle is τ*. There is no unit QP or CMC tracker yet.
- **Partial wiring.** A unit that crosses an un-muscled hinge pulls only its muscled ones. The
  gastrocnemii's and plantaris's knee torque is already inside the knee's Law drive, which is the net of
  every unit crossing it. Pulling the knee from their rows as well counts it twice: on p-stand the knee
  then gives way, and the cat sinks 4 cm in 8 s. The knee's motion still sets their length.

**Out of M6.0:** native controllers (M6.1 and later), the stretch reflex, epaxial units, and
out-of-plane arms.

## 10. Risks [E]

- **PGS convergence on muscle stacks.** The knee has four parallel units and RF. If the sweeps stall,
  solve the muscle rows in the limit rows' block (§3.2), or merge parallel monoarticular units into one
  row per joint and direction, splitting its force back by activation.
- **The QP's size and degeneracy.** Parallel units with near-identical arms make the Hessian
  near-singular. ρ_m > 0 keeps it strictly convex.
- **Tracking lag.** The tendon and the 40 ms deactivation make force tracking lag the QP. The
  look-ahead (§4) and M6.1's cited stretch reflex are the answer. If stance still sways, the reflex
  gains are the first thing to read in full, not to tune.
- **Light links.** The light spine, neck and tail links whip (#89). They stay on Law drives here and
  need cited passive intervertebral stiffness, as #89 notes.

## Sources

Cited by the name used in the reference where it has one; full entries are in the reference's sources
list. Entries new to this design:

- Anderson FC, Pandy MG (2001). *J Biomech* 34:153–161.
- Astley HC, Roberts TJ (2012). *Biol Lett* 8:386–389.
- Bobbert MF (2001). *J Exp Biol* 204:533–542.
- Askew GN, Marsh RL (1997). *J Exp Biol* 200:3119–3131. (Abstract read, PubMed 9364020.)
- Bobbert MF, van Ingen Schenau GJ (1988). *J Biomech* 21:249–262.
- Brown IE, Loeb GE (2000). *J Muscle Res Cell Motil* 21:33–47. [to read]
- Carlson H (1978). *Acta Physiol Scand* 103:180–197. [to read]
- Catto E (2011). Soft constraints. GDC 2011 (cited in `aba/solver.rs`).
- Crowninshield RD, Brand RA (1981). *J Biomech* 14:793–801.
- Cuff AR et al. (2016). *J Anat* 229:142–152. [to read: Table S1]
- De Groote F, Kinney AL, Rao AV, Fregly BJ (2016). *Ann Biomed Eng* 44:2922–2936.
- English AW (1980). *J Morphol* 165:55–66. [to read]
- Geijtenbeek T, van de Panne M, van der Stappen AF (2013). *ACM TOG* 32(6):206.
- Herzog W, Leonard TR, Guimaraes AC (1993). *J Biomech* 26:945–953. (Abstract read, PubMed 8349719; full text [to read].)
- Jiang Y, Van Wouwe T, De Groote F, Liu CK (2019). *ACM TOG* 38(4):72.
- Josephson RK (1985). *J Exp Biol* 114:493–512. (The work-loop method.)
- Lee S, Park M, Lee K, Lee J (2019). *ACM TOG* 38(4):73.
- Nocedal J, Wright SJ (2006). *Numerical Optimization*, 2nd ed. (cited in `qp.rs`).
- Pandy MG, Zajac FE, Sim E, Levine WS (1990). *J Biomech* 23:1185–1198.
- Prochazka A, Gillard D, Bennett DJ (1997). *J Neurophysiol* 77:3226–3236. [to read]
- Prilutsky BI, Herzog W, Allinger TL (1997). *J Biomech* 30:1025–1033. (Abstract read, PubMed 9391869; full text [to read].)
- Roberts TJ, Azizi E (2011). *J Exp Biol* 214:353–361.
- Schilling N, Carrier DR (2010). *J Exp Biol* 213:1490–1502. [to read]
- Thelen DG (2003). *J Biomech Eng* 125:70–77.
- Thelen DG, Anderson FC, Delp SL (2003). *J Biomech* 36:321–328.
- Thelen DG, Anderson FC (2006). *J Biomech* 39:1107–1115.
- Todorov E, Erez T, Tassa Y (2012). *IROS 2012*.
- van den Bogert AJ, Blana D, Heinrich D (2011). *Procedia IUTAM* 2:297–316.
- van Ingen Schenau GJ (1989). *Hum Mov Sci* 8:301–337.
- Walmsley B, Hodgson JA, Burke RE (1978). *J Neurophysiol* 41:1203–1216. [to read]
- Wang JM, Hamner SR, Delp SL, Koltun V (2012). *ACM TOG* 31(4):25.
- Zajac FE (1989). *Crit Rev Biomed Eng* 17:359–411.
- Zajac FE (1993). *J Biomech* 26 Suppl 1:109–124.