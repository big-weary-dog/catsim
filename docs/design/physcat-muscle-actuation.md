# Physcat muscle-level actuation (stage 3, for M6)

Status: design, for critique. Tags: **[E]** an estimate or choice of ours; **[to read]** a source named but
not yet read into the reference (`assets/reference/cat-reference.json`). Everything else cites a source
already in the reference, the code, or a measurement made for this design.

## 1. Why

The ABA engine drives every hinge with a spring-damper law whose torque is boxed by a per-hinge cap
(`aba/caps.rs`: the lumped `muscle.rs` table, or the Hill units of `physcat/hill`). The jump report (#87,
`src/physcat/jump/REPORT.md`) and the 17 Dec critique (`shots/sources/critic-actuation-2026-12-17.md`) show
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

Stage 2 (aba-solver: caps at the leg's actual angles and rates; #89 already moves force–velocity to the
substep's end rate) fixes the first point only in part, since a cap per hinge still splits each
biarticular unit's force between hinges. Stage 3 removes the per-hinge abstraction: **each muscle–tendon
unit (MTU) is simulated, its force acts on every joint it crosses, and controllers output activations.**
Jiang et al. 2019 make the same argument for torque-driven characters: state-dependent torque limits
learned from a muscle model, rather than fixed boxes. We already have the muscle model, so we drive it
directly, as muscle-driven character work does (Wang et al. 2012; Geijtenbeek et al. 2013; Lee et al. 2019).

**Use what exists.** No maintained Rust crate simulates Hill MTUs inside an articulated solver for Bevy
0.20. OpenSim and MuJoCo (whose muscle actuators act through tendons; Todorov et al. 2012) are C++ engines
outside the decided stack. The Hill library (`physcat/hill`, #79, #86, #88) and the ABA solver are ours and
already cited, so this design extends them.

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

- R is monotone in x⁺: tendon force falls and fibre force rises as x⁺ grows, while FV rises with v. So
  a bracketed root is unique, and false position finds it.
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
   actually reached (l⁺ from q⁺) and the activation stepped exactly over h. The force carried into the next
   substep's F̂ is the state's force, so the row's linearisation error does not accumulate.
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

- **`HillCaps` and the Hill rows of the cap tables** retire in M6.0, for every hinge whose units are all
  rows.
- **The caps-versus-Hill comparison and the jump's budget tests** move to the rows.
- **`Drive::Law` with `MuscleCaps`** stays for hinges with no cited units:
  - hip and shoulder ab/adduction, scapula, carpus, digits, neck, tail;
  - lumbar, until §7.
  Each retires when its units are cited; adding units is a reference change, not an engine change.
- **The lumped `muscle.rs` table** is then used only by those hinges, and by the stance QP's caps for them.
- **#89's end-rate force–velocity** stays for the remaining capped drives.

The remaining Law drives are the passive and postural tone of joints we do not yet model. This is stated
in the report each stage writes, not hidden.

## 4. Controller output: activations

Every controller writes **excitations u ∈ [0, 1] per unit**, plus the existing Law targets for un-muscled
hinges. Two layers, after Computed Muscle Control (Thelen & Anderson 2006; Thelen, Anderson & Delp 2003):

- **Distribution.** A QP picks unit forces for the wrench and joint torques the posture or motion
  controller wants (§4.1).
- **Tracking.** Each unit turns its target force into an excitation. Its force is affine in activation at
  its current fibre length and speed: F = F_pas + a·F_act(x, v). That gives a* = (F* − F_pas)/F_act, and
  then u = a* + τ·(a* − a)/h, clamped to [0, 1]: the activation filter inverted over one substep. A small
  force-error feedback term is added [E gain] for the tendon's lag.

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
- **The size.** Four paws' 12 force components plus 46 activations, against 12 now. The dense active-set
  solver stays (Nocedal & Wright 2006 §16.5). Its cost is measured in M6.1 against the 2 ms frame budget
  (§8).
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
- **Launch feedback.** Through launch, the stance QP runs in a **maximum-effort mode**. It maximises the
  ground force along the take-off direction, subject to the body's pitch moment tracking the plan's pitch
  rate:

```text
min_{F,a} −d·ΣF + 10³·(pitch-moment error)² + ε·Σ a²
```

  Its activations are added to the plan's pattern, clamped to [0, 1]. This answers the review's point
  that pitch and ground-force direction were not controlled.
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
- **A check, not a tuning knob.** M6.3 measures MG's and PLA's fibre speeds through the launch. The
  pass condition: their mean shortening speed is under 0.3 Vmax [E threshold; Bobbert & van Ingen
  Schenau 1988 report near-isometric human gastrocnemius in the final push]. The knee-to-ankle power
  transfer through them is reported.
- **Both-joint antagonists** (RF against HAM at the hip and knee) are handled by the same QP. Any
  co-contraction the QP chooses is reported, since cats co-contract in landing (Prochazka 1977) and in
  stance [to read: Macpherson's stance EMG].

## 6. Tendon storage and the catapult

The tendon is the unit's series spring, F_T(l_T) from Cheng 2000 (FSE). Stored energy E_T = ∫F_T dl_T is
reported per unit per substep.

- **Gait.** Prilutsky 1996 gives the tendon-recoil share of positive work in walking: soleus 21–50%,
  gastrocnemius 14–30%, plantaris 18–25%, falling with speed (in the reference). M6.2 checks it.
- **Jump.** The #87 budget, on #88's units at 0.15 s, gives stored tendon energy at the start of the push
  of 1.8 J (squat) and 2.65 J (countermovement). That is about 8% of the 33.6 J needed [measured]. So a
  catapult alone can't close the gap, and this design does not promise it. In frogs a catapult needs a
  latch that holds the joint while the muscle loads the tendon (Astley & Roberts 2012). No anatomical
  latch is known in cats.
  - The plan's search may find a co-contraction latch: TA holding the ankle while the triceps surae
    loads.
  - The countermovement's stretch–shorten is free, since the state carries it through.
  - Bobbert 2001 shows that the jump height of a simulated squat jump depends on tendon compliance. M6.3
    reports the jump at tendon compliance ±20% [E] as a sensitivity, not a tuning knob.

## 7. The epaxial unit: data gap

The #87 budget on #88's cited units, both legs, comes to:
- 8.6 J (equilibrium) to 9.7 J (countermovement) at 0.15 s;
- a 17.3 J hind ceiling with no force–velocity loss;
- fore limbs adding 4.8 J, or 7.3 J at their ceiling.

That leaves **9 to 19 J of the 33.6 J** that only the spine (or an unmodelled hind source) can give. At 36–60
J/kg (frog-derived [E]) that is 150–530 g of lumbar epaxial muscle. This residual is circular: it says
what the spine must supply, not that a cat's spine does.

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
- **Until then** the lumbar stays a `Drive::Law` with the lumped cap. M6.3 gates the jump in two steps:
  - **Hind and fore only:** the launch's work reaches ≥ 80% [E] of the units' own ceiling (24.6 J).
  - **The reference's 3.43 m/s:** gated once the epaxial unit is cited. If the cited spine still can't
    close the gap, that is a finding for the reference (body mass, the 3.43 m/s itself), not a reason
    to scale F0.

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

The equilibrium's cost (324 µs) is why it stays off the runtime path. The cap tables that read it fill
lazily and retire in M6.0.

## 9. Migration and self-evaluation

Each stage is one PR, or a few, with its gates. A stage lands only if its own gates pass and every
earlier gate (stance, gait, righting, landing, jump, cap replay) still passes or is moved deliberately to
the new actuation in the same PR. The stages run in this order, the cheapest validation first and the
jump as early as the engine allows (the critic's order).

| Stage | What moves | Gates: data it is checked against |
|---|---|---|
| **M6.0 Engine** | MTU rows (§3), backward-Euler states (§2), cited activation τ; a scene harness that drives units with set excitations. Nothing else changes. | **Library agreement:** an isolated joint with units at fixed activation, held isometric, then stepped isokinetically at 0, ±2 and ±5 rad/s, matches `hill::joint_torques` at equilibrium within 2% [E] once settled. **Energy:** with a = A_MIN, a dropped limb's total energy (kinetic, gravity, tendon and passive) never rises. **Shortening limit:** no fibre is faster than Vmax (Spector 1980 via Cheng 2000). **Stability:** the 1, 3 and 10× hold replay runs on rows. **Cost:** §8 budget. |
| **M6.1 Stance** | The stance QP becomes static optimisation (§4.1). Leg hinges are driven by units; the rest keep Law. | Existing stance gates (#62): load split 0.58/0.42 (Lascelles 2007 et al.), rest pose (Day & Jayne 2007), push recovery. New: quiet stance is held at mean activation ≤ 0.1 [E]. SOL carries more than MG in quiet stance (Walmsley et al. 1978 [to read into the reference]). |
| **M6.2 Jump** | The launch plan over excitation patterns (§4.2), the max-effort QP, CMA-ES over about 30 numbers. | Reference `jump.*`: launch 0.15 s, mean hind GRF 3.3 BW, hip–knee–ankle onset order (Zajac 1981); take-off speed 3.43 m/s and rise 0.61 m (Harris & Steudel 2002), gated as in §7. Muscle-level: EMG onset order against Zajac 1981's records [to read in full]; MG and PLA near-isometric (§5); tendon energy reported. |
| **M6.3 Landing** | Pre-activation plan, then a decelerating QP. | Reference `landing.*`: pre-activation about 60 ms (Prochazka 1977); fore-to-hind delay and buffer times (Wu 2019); joint excursions and work per kg (Wu 2019); peak VGRF per limb (Wang 2019, gated only after its instrument is checked, per the critique: Wang's contact areas suggest a pressure mat that reads peaks low). |
| **M6.4 Righting** | The limbs' tuck and reach move to activations. The spine stays Law until §7. | Reference `righting.*`: front before rear 83 ms, 0.25 s to complete, 0.333 s drop-to-land from 1 m (Higurashi 2026); front/rear asymmetry (Kane & Scher 1969). The #89 retune's gates carry over. |
| **M6.5 Gait** | The gait scheduler (#84) drives stance legs through the QP. Swing is tracked by per-unit force targets from the existing swing torques. | Existing gait gates (the reference's `gaits.*`: speed, duty factor and phases per gait). New: tendon recoil share of positive work for SOL, MG and PLA (Prilutsky 1996, in the reference). Peak SOL and MG forces and their trend with speed (Walmsley 1978; Herzog et al. 1993 [to read into the reference]). Ankle-extensor force sharing against cat static-optimisation predictions (Prilutsky et al. 1997 [to read]). |
| **M6.6 Spine** | The epaxial units (§7), when cited. | The jump's full 3.43 m/s gate. Gallop lumbar flexion and extension timing (English 1980 [to read]). |

**How each stage evaluates itself.** Every stage's PR states the numbers it measured against each gate's
source, not just pass or fail, and puts its scene clips through the existing capture.

- **Writing to the reference.** Where a gate's data is [to read], the stage reads it into the reference
  first (its value, source and confidence), as #88 did for Karabulut 2020. It does not gate on a number
  quoted from memory.
- **Measurements, not gates.** A measurement with no published counterpart is reported but not gated:
  co-contraction (§5), tendon energy in the jump (§6) and activation totals.

## 10. Risks [E]

- **PGS convergence on muscle stacks.** The knee has four parallel units and RF. If the sweeps stall,
  solve the muscle rows in the limit rows' block (§3.2), or merge parallel monoarticular units into one
  row per joint and direction, splitting its force back by activation.
- **The QP's size and degeneracy.** Parallel units with near-identical arms make the Hessian
  near-singular. ρ_m > 0 keeps it strictly convex.
- **Tracking lag.** The tendon and the 40 ms deactivation make force tracking lag the QP. Cats live with
  this, and reflexes (Prochazka 1977) are the real answer. If stance sways, add a stretch-reflex
  term (u += k·max(0, v_fibre)) [E], a later stage's question.
- **Light links.** The light spine, neck and tail links whip (#89). They stay on Law drives here and
  need cited passive intervertebral stiffness, as #89 notes.

## Sources

Cited by the name used in the reference where it has one; full entries are in the reference's sources
list. Entries new to this design:

- Anderson FC, Pandy MG (2001). Static and dynamic optimization solutions for gait are practically
  equivalent. *J Biomech* 34:153–161.
- Astley HC, Roberts TJ (2012). Evidence for a vertebrate catapult: elastic energy storage in the plantaris
  tendon during frog jumping. *Biol Lett* 8:386–389.
- Bobbert MF (2001). Dependence of human squat jump performance on the series elastic compliance of the
  triceps surae: a simulation study. *J Exp Biol* 204:533–542.
- Bobbert MF, van Ingen Schenau GJ (1988). Coordination in vertical jumping. *J Biomech* 21:249–262.
- Brown IE, Loeb GE (2000). Measured and modeled properties of mammalian skeletal muscle IV: dynamics of
  activation and deactivation. *J Muscle Res Cell Motil* 21:33–47. [to read]
- Carlson H (1978). Morphology and contraction properties of cat lumbar back muscles. *Acta Physiol Scand*
  103:180–197. [to read]
- Catto E (2011). Soft constraints. GDC 2011 (cited in `aba/solver.rs`).
- Crowninshield RD, Brand RA (1981). A physiologically based criterion of muscle force prediction in
  locomotion. *J Biomech* 14:793–801.
- Cuff AR et al. (2016). The scaling of postcranial muscles in cats (Felidae) II: hindlimb and
  lumbosacral muscles. *J Anat* 229:142–152. [to read: Table S1]
- De Groote F, Kinney AL, Rao AV, Fregly BJ (2016). Evaluation of direct collocation optimal control
  problem formulations for solving the muscle redundancy problem. *Ann Biomed Eng* 44:2922–2936.
- English AW (1980). The functions of the lumbar spine during stepping in the cat. *J Morphol* 165:55–66.
  [to read]
- Geijtenbeek T, van de Panne M, van der Stappen AF (2013). Flexible muscle-based locomotion for bipedal
  creatures. *ACM TOG* 32(6):206.
- Herzog W, Leonard TR, Guimaraes AC (1993). Forces in gastrocnemius, soleus, and plantaris tendons of the
  freely moving cat. *J Biomech* 26:945–953. [to read]
- Jiang Y, Van Wouwe T, De Groote F, Liu CK (2019). Synthesis of biologically realistic human motion using
  joint torque actuation. *ACM TOG* 38(4):72.
- Lee S, Park M, Lee K, Lee J (2019). Scalable muscle-actuated human simulation and control. *ACM TOG*
  38(4):73.
- Nocedal J, Wright SJ (2006). *Numerical Optimization*, 2nd ed. (cited in `qp.rs`).
- Pandy MG, Zajac FE, Sim E, Levine WS (1990). An optimal control model for maximum-height human jumping.
  *J Biomech* 23:1185–1198.
- Prilutsky BI, Herzog W, Allinger TL (1997). Forces of individual cat ankle extensor muscles during
  locomotion predicted using static optimization. *J Biomech* 30:1025–1033. [to read]
- Roberts TJ, Azizi E (2011). Flexible mechanisms: the diverse roles of biological springs in vertebrate
  movement. *J Exp Biol* 214:353–361.
- Schilling N, Carrier DR (2010). Function of the epaxial muscles in walking, trotting and galloping dogs.
  *J Exp Biol* 213:1490–1502. [to read]
- Thelen DG (2003). Adjustment of muscle mechanics model parameters to simulate dynamic contractions in
  older adults. *J Biomech Eng* 125:70–77.
- Thelen DG, Anderson FC, Delp SL (2003). Generating dynamic simulations of movement using computed muscle
  control. *J Biomech* 36:321–328.
- Thelen DG, Anderson FC (2006). Using computed muscle control to generate forward dynamic simulations of
  human walking from experimental data. *J Biomech* 39:1107–1115.
- Todorov E, Erez T, Tassa Y (2012). MuJoCo: a physics engine for model-based control. *IROS 2012*.
- van den Bogert AJ, Blana D, Heinrich D (2011). Implicit methods for efficient musculoskeletal simulation
  and optimal control. *Procedia IUTAM* 2:297–316.
- van Ingen Schenau GJ (1989). From rotation to translation: constraints on multi-joint movements and the
  unique action of bi-articular muscles. *Hum Mov Sci* 8:301–337.
- Walmsley B, Hodgson JA, Burke RE (1978). Forces produced by medial gastrocnemius and soleus muscles
  during locomotion in freely moving cats. *J Neurophysiol* 41:1203–1216. [to read]
- Wang JM, Hamner SR, Delp SL, Koltun V (2012). Optimizing locomotion controllers using biologically-based
  actuators and objectives. *ACM TOG* 31(4):25.
- Zajac FE (1989). Muscle and tendon: properties, models, scaling, and application to biomechanics and motor
  control. *Crit Rev Biomed Eng* 17:359–411.
- Zajac FE (1993). Muscle coordination of movement: a perspective. *J Biomech* 26 Suppl 1:109–124.
