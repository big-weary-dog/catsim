# catsim's patched avian3d

This is avian3d **0.8.0** from crates.io (avianphysics/avian, released 2026-10-20), with two changes that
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

## Results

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
@@ -663,6 +665,9 @@
     #[cfg(feature = "3d")]
     #[doc(alias = "warm_start_friction_impulse")]
     pub warm_start_tangent_impulse: Vec2,
+    /// How far the contact points have slid apart along the surface since the contact last stuck,
+    /// `point2 - point1` in world space: the static friction anchor (catsim patch).
+    pub friction_drift: Vector,
     /// The contact feature ID on the first shape. This indicates the ID of
     /// the vertex, edge, or face of the contact, if one can be determined.
     pub feature_id1: PackedFeatureId,
@@ -692,6 +697,7 @@
             warm_start_tangent_impulse: 0.0,
             #[cfg(feature = "3d")]
             warm_start_tangent_impulse: Vec2::ZERO,
+            friction_drift: Vector::ZERO,
             feature_id1: PackedFeatureId::UNKNOWN,
             feature_id2: PackedFeatureId::UNKNOWN,
         }
@@ -714,6 +720,7 @@
         self.normal_impulse = -self.normal_impulse;
         self.warm_start_normal_impulse = -self.warm_start_normal_impulse;
         self.warm_start_tangent_impulse = -self.warm_start_tangent_impulse;
+        self.friction_drift = -self.friction_drift;
     }
 
     /// Returns a flipped copy of the contact data, swapping the points and feature IDs,
@@ -730,6 +737,7 @@
             normal_speed: self.normal_speed,
             warm_start_normal_impulse: -self.warm_start_normal_impulse,
             warm_start_tangent_impulse: -self.warm_start_tangent_impulse,
+            friction_drift: -self.friction_drift,
             feature_id1: self.feature_id2,
             feature_id2: self.feature_id1,
         }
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
@@ -1083,6 +1083,7 @@
                     .as_ref()
                     .map_or(default(), |part| part.impulse);
                 contact.normal_impulse = constraint_point.normal_part.total_impulse;
+                contact.friction_drift = constraint_point.drift;
             }
         }
     }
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
