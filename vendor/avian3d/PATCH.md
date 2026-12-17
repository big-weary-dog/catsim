# catsim's patched avian3d

This is avian3d **0.8.0** from crates.io (avianphysics/avian, released 2026-10-20), with five changes that
catsim's physics cat needs. catsim uses it through `[patch.crates-io]` in its `Cargo.toml`, so
bevy-tnua-avian3d builds against this copy as well. Everything else is the upstream crate unchanged,
including its licences (`LICENSE-MIT`, `LICENSE-APACHE`). catsim's gate doesn't format, lint or test
this copy.

Upstream context: [avian#440, "Replace XPBD joint solver"](https://github.com/avianphysics/avian/issues/440).
Nothing here has been filed upstream. The write-up below is meant for the owner to file.

## Symptom

A body hanging on an XPBD joint creeps along the ground while it rests on a contact. The bench (catsim's
ignored `paw_bench_measures` test) uses the cat's left hind tibia, 0.096 kg and rotation-locked, carrying
its leg's standing load. The tarsus, 0.040 kg, hangs on a `RevoluteJoint` with a `SpringDamper` motor and
has a 1 cm sphere resting on a static cuboid. Friction is 1.0, the step rate 240 Hz.

- The contact point slides steadily at about 0.8·g·h, in the joint's plane: 10.3 mm in 5 s at 16 substeps,
  5.2 mm at 32.
- The creep doesn't change with the light body's mass (×30), the load (none), the motor (off, with the
  hinge held by its limits), the contact stiffness or damping, `max_overlap_solve_speed`, joint
  compliance or `JointDamping`.
- A lone sphere under a sideways load of 30% of μN doesn't move.

## Change 1: solve XPBD joints before the contact relax pass (2 lines)

In 0.8, each substep runs these steps in order:

1. integrate velocity;
2. warm-start;
3. solve contacts (with bias);
4. integrate position;
5. relax contacts (no bias; this is the only pass that solves friction);
6. solve the XPBD joints and motors, which move positions directly;
7. project the joints' position change into velocity (Δx/h).

The joint correction therefore enters the velocity after the only friction pass. In the next substep,
friction removes its tangential part at the contact. That leaves a velocity that breaks the joint again,
so the joint corrects positions again, moving the contact point tangentially in a way friction (which
works on velocity only) never undoes. The two fight every substep, and the contact slides at a rate that
scales with h and doesn't depend on mass.

The fix runs `XpbdSolverSystems` after position integration and before `SubstepSolverSystems::Relax`.
The relax pass's friction then sees the joint-induced velocity in the same substep.

## Change 2: a static friction anchor for resting contacts

Friction in 0.8 holds velocity only. Any position change made outside velocity integration therefore moves
a resting contact for good: that includes what a chain of joints still corrects every substep, and it
accumulates. On the whole cat, after change 1, both fore paws still drifted together sideways at about
1.2 mm/s at 16 substeps, and splayed about 0.3 mm/s at 32.

The anchor works like this:

- Each `ContactPoint` carries `friction_drift`, the tangential displacement `point2 − point1` since the
  contact last stuck. It is matched across steps like the warm-start impulses.
- In the relax pass, friction aims for a relative tangential velocity of `−bias · drift`, using the
  contact's own softness bias, so the contact points return to where they stuck.
- A contact whose friction saturates (|impulse| ≥ μ·normal impulse) re-anchors where it is, so sliding
  is still Coulomb sliding.
- A new contact starts with zero drift.

A first attempt solved anchored friction in the biased solve stage instead. That made the jointed bench
slide (425 mm in 5 s even with zero anchor strength), so friction is still solved only in the relax pass,
as upstream does.

## Change 3: repeat a revolute joint's position passes within a substep

`RevoluteJoint` gains `position_iterations` (default 1, upstream's behaviour) and a
`with_position_iterations` builder. Its XPBD `solve` runs align → limits → point that many times per
substep, and the motor only on the first pass, so the motor's spring-damper doesn't change with the
pass count. (It still under-delivers in a loaded hinge; see change 5.)

**Symptom.** In 0.8 each substep solves the axis alignment, motor, limit and pivot once. The pivot's
correction turns the bodies and leaves the axis out of line until the next substep, whose alignment undoes
it. Under gravity every hinge's reported rate therefore rings at about g·h over its lever, a period-2-substep
mode (3 840 Hz at 32 substeps) that an even substep count aliases into a constant bias. It scales as 1/substeps,
vanishes without gravity, and doesn't change with the motor's stiffness or damping, its warm start, or putting
the motor first. A motor's damping term reads this rate, so the cat's light fore ab/ad hinge (the shoulder's
carrier body) spent 37–54% of quiet standing over its torque cap fighting a motion that wasn't there.
Repeating the whole joint step (motor included) at the plugin level, and solving the pivot first, both went
unstable.

**Bench** (catsim's `hinge_rates_follow_the_angle`: a static scapula, carrier, humerus and forearm on motors
at the cat's gains; reported rate rms against the finite-difference rms, rad/s):

| substeps | carrier, 1 pass | carrier, 3 passes | humerus, 1 / 3 | forearm, 1 / 3 |
|---|---|---|---|---|
| 32 | 0.083 (0.005) | 0.0047 (0.0004) | 0.207 / 0.0042 | 0.041 / 0.0024 |
| 33 | 0.088 (0.005) | 0.0045 (0.0003) | 0.188 / 0.0041 | 0.047 / 0.0023 |

One pass rms on the carrier: 0.35, 0.17, 0.083, 0.040 at 8, 16, 32, 64 substeps.

**Whole cat**, quiet standing at 32 substeps, 3 passes: the fore carrier's rate rms 1.03 → 0.026 rad/s
(finite difference 0.022 → 0.0015), and time over the fore ab/ad caps 37.4% / 54.3% → 0.0%. Two passes
put stance slip at 3.0 mm and three at 1.6 mm. Whole-cat step cost (harness and effort QP included) 0.515 → 0.655 ms, +27%.

## Change 4: record each contact's friction impulse in world space

`ContactPoint.tangent_impulse` is the last substep's accumulated friction impulse in world space, written
with the normal impulse when the solver stores impulses, and negated when the contact is flipped. Upstream
keeps friction only in the per-step tangent basis (`warm_start_tangent_impulse`), which isn't stored, so a
contact's horizontal force couldn't be read back. catsim measures each paw's ground reaction force from it.

## Change 5: an opt-in motor that carries its torque between substeps

`RevoluteJoint` gains `motor_carried` (default off, upstream's behaviour) and a `with_motor_carried`
builder, and `RevoluteJointSolverData` gains `motor_lagrange` and `limit_lagrange`, the step's summed
multipliers in world space, so a hinge's delivered torque can be read back (each substep's part over h²).

**Symptom.** A `SpringDamper` motor divides each substep's spring and damper correction by
`1 + 2ζωh + ω²h²`, with ω² = k·w and w the joint's angular inverse mass about the bodies' centres of mass:
the implicit Euler step of a lone pair of bodies. A segment held at its pivot by a joint turns far less
than w says, so in a held, loaded hinge the motor delivers k/D of the asked stiffness, not k. In physcat's
standing cat the motor's own torque (Σ Δλ/h²) equals what statics says each hinge carries, to within 1%,
and the paw forces balance in force and moment. The shortfall is the divisor: 1/D at each hinge's
command matches the delivered share on the lumbar, shoulder, hip and knee (0.98, 0.17, 0.53, 0.52) and
comes close on the elbow and ankle (0.48 against 0.55, 0.29 against 0.41). Running the motor in every
position pass, each with its share of the strength, changes nothing (it keeps the divisor). The gate's
shoulder pair cannot see this: a pure couple with no gravity turns the pair about their centres, as the
divisor assumes.

**Change.** Carried, each substep starts from the last substep's multiplier and closes the divided share
of the gap to the undivided one: λ ← λ_last + (λ_full − λ_last)/D. A held hinge converges to the asked
torque within a few substeps, and each substep still takes the implicit step's damping. Dropping the
divisor outright instead also delivers the torque but rings (hinge rates 0.1–0.2 rad/s rms in the
standing cat).

**Bench** (catsim's `held_stiffness`: each left leg pitch segment pinned to a static parent, its centre of
mass held level under gravity at the gains' stance stiffness; delivered stiffness over asked; both motors
settle from a 0.1 rad release with no overshoot in 0.113–0.121 s):

| segment | upstream | carried |
|---|---|---|
| scapula | 0.615 | 1.000 |
| humerus | 0.456 | 1.000 |
| forearm | 0.745 | 1.000 |
| femur | 0.821 | 1.000 |
| tibia | 0.591 | 1.000 |
| tarsus | 0.334 | 1.000 |

In the standing cat at physcat's current gains, carried, the hinges deliver the asked torque (shoulder,
hip and knee 1.00 of asked) but the cat rings at 0.1–0.4 rad/s rms, though it stands. Those gains were
tuned on the divided motor, so physcat doesn't switch it on until they are refit.

## Results (changes 1 and 2)

Paw bench, 5 s:

| case | upstream 0.8.0 creep (mm) | patched creep (mm) | patched penetration (mm) |
|---|---|---|---|
| 16 substeps | 10.3 | 0.00 | 0.98 |
| 32 substeps | 5.2 | 0.00 | 0.54 |
| light body ×30 | 10.4 | 0.00 | 0.011 |
| no load | 10.4 | 0.00 | 0.12 |
| motor off, limits holding rest | 12.6 | 0.00 | 0.94 |

On the whole cat, quiet standing at the reference width, 32 substeps:

| | upstream 0.8.0 | change 1 | changes 1 + 2 |
|---|---|---|---|
| paws while standing | hind splay until it sits and falls at 5.3 s (16 substeps) | fore paws splay ~0.3 mm/s | all paws hold within 0.7 mm from 0.5 s to 9.75 s |
| step cost | 0.415 ms (16 substeps) | 0.528 ms | 0.530 ms |

The anchor costs nothing measurable. What slip remains comes from the hind paws briefly leaving the ground
as the cat settles after its first steps; a paw that leaves the ground re-anchors, as it should.

## Diff against avian3d 0.8.0

```diff
diff -ru a/src/collision/contact_types/mod.rs b/src/collision/contact_types/mod.rs
--- a/src/collision/contact_types/mod.rs
+++ b/src/collision/contact_types/mod.rs
@@ -449,6 +449,7 @@
                     contact.warm_start_normal_impulse = previous_contact.warm_start_normal_impulse;
                     contact.warm_start_tangent_impulse =
                         previous_contact.warm_start_tangent_impulse;
+                    contact.friction_drift = previous_contact.friction_drift;
                     break;
                 }
 
@@ -470,6 +471,7 @@
                     contact.warm_start_normal_impulse = previous_contact.warm_start_normal_impulse;
                     contact.warm_start_tangent_impulse =
                         previous_contact.warm_start_tangent_impulse;
+                    contact.friction_drift = previous_contact.friction_drift;
                     break;
                 }
             }
@@ -663,6 +665,12 @@
     #[cfg(feature = "3d")]
     #[doc(alias = "warm_start_friction_impulse")]
     pub warm_start_tangent_impulse: Vec2,
+    /// How far the contact points have slid apart along the surface since the contact last stuck,
+    /// `point2 - point1` in world space: the static friction anchor (catsim patch).
+    pub friction_drift: Vector,
+    /// The last substep's accumulated friction impulse in world space, the same impulse as
+    /// `warm_start_tangent_impulse` (catsim patch): it acts on the second body, and its opposite on the first.
+    pub tangent_impulse: Vector,
     /// The contact feature ID on the first shape. This indicates the ID of
     /// the vertex, edge, or face of the contact, if one can be determined.
     pub feature_id1: PackedFeatureId,
@@ -692,6 +700,8 @@
             warm_start_tangent_impulse: 0.0,
             #[cfg(feature = "3d")]
             warm_start_tangent_impulse: Vec2::ZERO,
+            friction_drift: Vector::ZERO,
+            tangent_impulse: Vector::ZERO,
             feature_id1: PackedFeatureId::UNKNOWN,
             feature_id2: PackedFeatureId::UNKNOWN,
         }
@@ -714,6 +724,8 @@
         self.normal_impulse = -self.normal_impulse;
         self.warm_start_normal_impulse = -self.warm_start_normal_impulse;
         self.warm_start_tangent_impulse = -self.warm_start_tangent_impulse;
+        self.friction_drift = -self.friction_drift;
+        self.tangent_impulse = -self.tangent_impulse;
     }
 
     /// Returns a flipped copy of the contact data, swapping the points and feature IDs,
@@ -730,6 +742,8 @@
             normal_speed: self.normal_speed,
             warm_start_normal_impulse: -self.warm_start_normal_impulse,
             warm_start_tangent_impulse: -self.warm_start_tangent_impulse,
+            friction_drift: -self.friction_drift,
+            tangent_impulse: -self.tangent_impulse,
             feature_id1: self.feature_id2,
             feature_id2: self.feature_id1,
         }
diff -ru a/src/dynamics/joints/revolute.rs b/src/dynamics/joints/revolute.rs
--- a/src/dynamics/joints/revolute.rs
+++ b/src/dynamics/joints/revolute.rs
@@ -72,6 +72,10 @@
     pub limit_compliance: f32,
     /// A motor for driving the joint.
     pub motor: AngularMotor,
+    /// How many times each substep the axis alignment, angle limit and point constraint are solved, in
+    /// turn, after the motor (catsim patch). The point constraint's correction turns the bodies, so one
+    /// pass leaves the axis out of line until the next substep; 1 is upstream's behaviour.
+    pub position_iterations: usize,
 }
 
 impl EntityConstraint<2> for RevoluteJoint {
@@ -101,6 +105,7 @@
             align_compliance: 0.0,
             limit_compliance: 0.0,
             motor: AngularMotor::new_disabled(MotorModel::DEFAULT),
+            position_iterations: 1,
         }
     }
 
@@ -322,6 +327,14 @@
         self
     }
 
+    /// Sets how many times each substep the joint's position constraints are solved (catsim patch); see
+    /// [`position_iterations`](Self::position_iterations).
+    #[inline]
+    pub const fn with_position_iterations(mut self, iterations: usize) -> Self {
+        self.position_iterations = iterations;
+        self
+    }
+
     /// Sets the compliance of the point-to-point constraint (inverse of stiffness, m / N).
     #[inline]
     pub const fn with_point_compliance(mut self, compliance: f32) -> Self {
diff -ru a/src/dynamics/solver/contact/mod.rs b/src/dynamics/solver/contact/mod.rs
--- a/src/dynamics/solver/contact/mod.rs
+++ b/src/dynamics/solver/contact/mod.rs
@@ -45,6 +45,12 @@
     ///
     /// A negative separation indicates penetration.
     pub initial_separation: f32,
+
+    /// The contact's friction drift at the start of the step (catsim patch).
+    pub start_drift: Vector,
+    /// The contact's friction drift after the last solve, zero once friction saturates: a sliding
+    /// contact re-anchors (catsim patch).
+    pub drift: Vector,
 }
 
 /// A contact constraint used for resolving inter-penetration between two bodies.
@@ -186,6 +192,8 @@
                 anchor2,
                 normal_speed: point.normal_speed,
                 initial_separation: -point.penetration - (anchor2 - anchor1).dot(manifold.normal),
+                start_drift: point.friction_drift,
+                drift: point.friction_drift,
             };
 
             points.push(point);
@@ -308,6 +316,10 @@
 
         // Friction impulses, only during the relaxation stage.
         // Applying friction during the bias stage does not meaningfully improve quality for the cost.
+        // Static friction anchor (catsim patch): friction also pulls the contact points back to where
+        // they stuck, softly like the normal part, so position changes made outside velocity
+        // integration (XPBD joint corrections) don't creep a resting contact. The drift is carried
+        // across steps with the contact, and a contact whose friction saturates re-anchors.
         if !USE_BIAS {
             let tangent_directions = self.tangent_directions();
 
@@ -320,8 +332,14 @@
                 let r1 = point.anchor1;
                 let r2 = point.anchor2;
 
-                // Relative velocity at contact point
-                let relative_velocity = body2.velocity_at_point(r2) - body1.velocity_at_point(r1);
+                let drift = point.start_drift + delta_translation
+                    + (body2.delta_rotation * r2 - body1.delta_rotation * r1)
+                    - (r2 - r1);
+                let drift = drift - drift.dot(self.normal) * self.normal;
+
+                // Relative velocity at contact point, plus the anchor's pull
+                let relative_velocity = body2.velocity_at_point(r2) - body1.velocity_at_point(r1)
+                    + point.normal_part.softness.bias * drift;
 
                 // Compute the incremental impulse. The clamping and impulse accumulation is handled by the method.
                 let impulse = friction_part.solve_impulse(
@@ -334,6 +352,9 @@
                     self.friction,
                     point.normal_part.impulse,
                 );
+                let saturated = friction_part.impulse.length()
+                    >= 0.999 * self.friction * point.normal_part.impulse;
+                point.drift = if saturated { Vector::ZERO } else { drift };
 
                 // Apply the impulse.
                 body1.linear_velocity -= impulse * inv_mass1;
diff -ru a/src/dynamics/solver/plugin.rs b/src/dynamics/solver/plugin.rs
--- a/src/dynamics/solver/plugin.rs
+++ b/src/dynamics/solver/plugin.rs
@@ -1083,6 +1083,15 @@
                     .as_ref()
                     .map_or(default(), |part| part.impulse);
                 contact.normal_impulse = constraint_point.normal_part.total_impulse;
+                contact.friction_drift = constraint_point.drift;
+                #[cfg(feature = "3d")]
+                {
+                    let [t1, t2] = constraint.tangent_directions();
+                    contact.tangent_impulse = constraint_point.tangent_part.as_ref().map_or(
+                        Vector::ZERO,
+                        |part| t1 * part.impulse.x + t2 * part.impulse.y,
+                    );
+                }
             }
         }
     }
diff -ru a/src/dynamics/solver/xpbd/joints/revolute.rs b/src/dynamics/solver/xpbd/joints/revolute.rs
--- a/src/dynamics/solver/xpbd/joints/revolute.rs
+++ b/src/dynamics/solver/xpbd/joints/revolute.rs
@@ -129,49 +129,58 @@
         let inv_angular_inertia1 = inertia1.effective_inv_angular_inertia();
         let inv_angular_inertia2 = inertia2.effective_inv_angular_inertia();
 
-        #[cfg(feature = "3d")]
-        {
-            // Constrain the relative rotation of the bodies, only allowing rotation around one free axis
-            let a1 = body1.delta_rotation * solver_data.a1;
-            let a2 = body2.delta_rotation * solver_data.a2;
-            let difference = a1.cross(a2);
+        // catsim patch: the position constraints run `position_iterations` times; the motor only in the
+        // first pass, so its strength doesn't depend on the count.
+        for pass in 0..self.position_iterations.max(1) {
+            #[cfg(feature = "3d")]
+            {
+                // Constrain the relative rotation of the bodies, only allowing rotation around one free axis
+                let a1 = body1.delta_rotation * solver_data.a1;
+                let a2 = body2.delta_rotation * solver_data.a2;
+                let difference = a1.cross(a2);
+
+                solver_data.total_align_lagrange += self.align_orientation(
+                    body1,
+                    body2,
+                    inv_angular_inertia1,
+                    inv_angular_inertia2,
+                    difference,
+                    0.0,
+                    self.align_compliance,
+                    dt,
+                );
+            }
+
+            // Solve motors before limits to give limits higher priority.
+            if pass == 0 {
+                self.apply_motor(
+                    body1,
+                    body2,
+                    inv_angular_inertia1,
+                    inv_angular_inertia2,
+                    solver_data,
+                    dt,
+                );
+            }
 
-            solver_data.total_align_lagrange += self.align_orientation(
+            // Apply angle limits when rotating around the free axis
+            self.apply_angle_limits(
                 body1,
                 body2,
                 inv_angular_inertia1,
                 inv_angular_inertia2,
-                difference,
-                0.0,
-                self.align_compliance,
+                solver_data,
                 dt,
             );
-        }
 
-        // Solve motors before limits to give limits higher priority.
-        self.apply_motor(
-            body1,
-            body2,
-            inv_angular_inertia1,
-            inv_angular_inertia2,
-            solver_data,
-            dt,
-        );
-
-        // Apply angle limits when rotating around the free axis
-        self.apply_angle_limits(
-            body1,
-            body2,
-            inv_angular_inertia1,
-            inv_angular_inertia2,
-            solver_data,
-            dt,
-        );
-
-        // Align positions
-        solver_data
-            .point_constraint
-            .solve([body1, body2], inertias, self.point_compliance, dt);
+            // Align positions
+            solver_data.point_constraint.solve(
+                [&mut *body1, &mut *body2],
+                inertias,
+                self.point_compliance,
+                dt,
+            );
+        }
     }
 
     fn warm_start_motors(
diff -ru a/src/dynamics/solver/xpbd/plugin.rs b/src/dynamics/solver/xpbd/plugin.rs
--- a/src/dynamics/solver/xpbd/plugin.rs
+++ b/src/dynamics/solver/xpbd/plugin.rs
@@ -38,8 +38,8 @@
                 XpbdSolverSystems::VelocityProjection,
             )
                 .chain()
-                .after(SubstepSolverSystems::Relax)
-                .before(SubstepSolverSystems::Damping),
+                .after(crate::dynamics::integrator::IntegrationSystems::Position)
+                .before(SubstepSolverSystems::Relax),
         );
 
         // Prepare joints before the substepping loop.
```

Change 5, against the copy with changes 1–4:

```diff
diff -ru a/src/dynamics/joints/revolute.rs b/src/dynamics/joints/revolute.rs
--- a/src/dynamics/joints/revolute.rs
+++ b/src/dynamics/joints/revolute.rs
@@ -76,6 +76,14 @@ pub struct RevoluteJoint {
     /// turn, after the motor (catsim patch). The point constraint's correction turns the bodies, so one
     /// pass leaves the axis out of line until the next substep; 1 is upstream's behaviour.
     pub position_iterations: usize,
+    /// Whether a [`MotorModel::SpringDamper`] motor carries its torque from one substep to the next
+    /// (catsim patch). Upstream divides each substep's spring and damper torque by `1 + 2ζωh + ω²h²`, the
+    /// implicit Euler step of a lone body of the joint's angular inverse mass `w`. A segment held by its
+    /// joints turns far less than `w` says, so on light segments the hinge then holds only that fraction
+    /// of the asked torque. Carried, each substep starts from the last substep's torque and closes the
+    /// divided share of the gap to the asked one, so a held hinge converges to the asked torque in a few
+    /// substeps. Off is upstream's behaviour.
+    pub motor_carried: bool,
 }
 
 impl EntityConstraint<2> for RevoluteJoint {
@@ -106,6 +114,7 @@ impl RevoluteJoint {
             limit_compliance: 0.0,
             motor: AngularMotor::new_disabled(MotorModel::DEFAULT),
             position_iterations: 1,
+            motor_carried: false,
         }
     }
 
@@ -335,6 +344,14 @@ impl RevoluteJoint {
         self
     }
 
+    /// Sets whether a spring-damper motor carries its torque between substeps (catsim patch); see
+    /// [`motor_carried`](Self::motor_carried).
+    #[inline]
+    pub const fn with_motor_carried(mut self, carried: bool) -> Self {
+        self.motor_carried = carried;
+        self
+    }
+
     /// Sets the compliance of the point-to-point constraint (inverse of stiffness, m / N).
     #[inline]
     pub const fn with_point_compliance(mut self, compliance: f32) -> Self {
diff -ru a/src/dynamics/solver/xpbd/joints/revolute.rs b/src/dynamics/solver/xpbd/joints/revolute.rs
--- a/src/dynamics/solver/xpbd/joints/revolute.rs
+++ b/src/dynamics/solver/xpbd/joints/revolute.rs
@@ -37,6 +37,24 @@ pub struct RevoluteJointSolverData {
     /// Motor Lagrange multiplier from the previous frame, used for warm starting.
     /// This is zeroed after being applied in the first substep.
     pub(super) warm_start_motor_lagrange: AngularVector,
+    /// The motor's Lagrange multiplier in the last substep, along the hinge axis, for
+    /// [`RevoluteJoint::motor_carried`] (catsim patch). Kept across steps.
+    pub(super) carried_motor_lagrange: f32,
+}
+
+impl RevoluteJointSolverData {
+    /// The motor's Lagrange multiplier summed over this step's substeps, world, along the hinge axis
+    /// (catsim patch). Each substep's part over `h²`, for a substep of length `h`, is the torque the motor
+    /// applied that substep on the second body; the opposite acts on the first.
+    pub fn motor_lagrange(&self) -> AngularVector {
+        self.total_motor_lagrange
+    }
+
+    /// The angle limit's Lagrange multiplier summed over this step's substeps, world (catsim patch); see
+    /// [`motor_lagrange`](Self::motor_lagrange).
+    pub fn limit_lagrange(&self) -> AngularVector {
+        self.total_limit_lagrange
+    }
 }
 
 impl XpbdConstraintSolverData for RevoluteJointSolverData {
@@ -311,10 +329,19 @@ impl RevoluteJoint {
         let position_error = (raw_error + PI).rem_euclid(TAU) - PI;
 
         let Some(delta_lagrange) =
-            Self::compute_angular_motor_lagrange(velocity_error, position_error, w_sum, motor, dt)
+            Self::compute_angular_motor_lagrange(
+                velocity_error,
+                position_error,
+                w_sum,
+                motor,
+                self.motor_carried.then_some(solver_data.carried_motor_lagrange),
+                dt,
+            )
         else {
+            solver_data.carried_motor_lagrange = 0.0;
             return;
         };
+        solver_data.carried_motor_lagrange = delta_lagrange;
 
         #[cfg(feature = "2d")]
         {
@@ -353,6 +380,7 @@ impl RevoluteJoint {
         position_error: f32,
         w_sum: f32,
         motor: &AngularMotor,
+        carried: Option<f32>,
         dt: f32,
     ) -> Option<f32> {
         let target_velocity_change = match motor.motor_model {
@@ -381,7 +409,16 @@ impl RevoluteJoint {
             return None;
         }
 
-        let delta_lagrange = correction / w_sum;
+        let mut delta_lagrange = correction / w_sum;
+        // catsim patch: carried, start from the last substep's multiplier and close the divided share of
+        // the gap to the undivided one; see `RevoluteJoint::motor_carried`.
+        if let (Some(last), MotorModel::SpringDamper { frequency, damping_ratio }) =
+            (carried, motor.motor_model)
+        {
+            let omega = TAU * frequency;
+            let divisor = 1.0 + 2.0 * damping_ratio * omega * dt + omega * omega * dt * dt;
+            delta_lagrange = last + (delta_lagrange * divisor - last) / divisor;
+        }
 
         // Clamp to limit instantaneous torque per substep.
         let delta_lagrange = if motor.max_torque < f32::MAX && motor.max_torque > 0.0 {
```
