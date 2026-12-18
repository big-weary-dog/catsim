"""Builds the cat body glb headless: `blender -b --factory-startup --python tools/blender/cat_body.py`.

Run it through `tools/blender/build.sh`, which first rewrites `assets/cat/skeleton.json` from the game's
`BONES`. This script:

1. builds an armature from `assets/cat/skeleton.json`, one Blender bone per game bone with the same name,
   its head at the game joint and its tail at its main child's joint;
2. builds skin-modifier parts along the skeleton (a trunk line under the spine, the neck, the tail and
   four legs), each node's radius sized from `assets/reference/cat-reference.json` (`body`,
   `body_shape.measures`), smoothed with subdivision; ellipsoid muscles (`muscles`) over them; and the
   head (`head_shapes`): cranium, cheeks, brows, nose, whisker pads, chin and jaw as ellipsoids sized in
   head widths, two cupped triangular ears (`Ear`) and an orbit for each eye (`orbits`). Each part,
   muscle and head shape becomes a signed-distance field; the trunk's fields (with neck, tail and head)
   are joined by a smooth union and the orbits cut out of it; each side's legs, and each side's paws,
   are separate fields sunk into the piece above with no fillet, as the lofted body's tubes are
   (`build_body`); the five pieces are meshed, joined, smoothed and decimated;
3. parents the body to the armature with computed weights (`compute_weights`): trunk skin shared
   softly between neighbouring regions, leg and paw skin along its chain as the lofted body's limb
   tubes (`LIMB_CHAINS`). Posed, the skin still stretches at the wrist and over the shoulders and loin,
   and folds at the elbow (docs/analysis/glb-skin.md);
4. paints a plain ginger coat with a cream belly, chin and whisker pads, a pink nose leather and pink
   inside the ears into a colour attribute (the tabby texture is later work);
5. sets two almond eyes with slit pupils into their orbits (`add_eyes`), under the lids, carried by the head;
6. exports `assets/cat/cat.glb`: +Y up, so its vertices are in the game's `Cat` root space at rest.

Coordinates: the game's root space is +Y up, facing -Z, left -X. Blender is +Z up; a game point
(x, y, z) is Blender (x, -z, y), which the glTF exporter's +Y-up conversion turns back.
"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

# The Blender this glb was built with. Another version may build a different mesh or weights: it
# refuses to run unless CAT_BODY_ANY_BLENDER=1.
BLENDER_VERSION = (5, 0, 1)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SKELETON = os.path.join(ROOT, "assets", "cat", "skeleton.json")
REFERENCE = os.path.join(ROOT, "assets", "reference", "cat-reference.json")
OUT = os.path.join(ROOT, "assets", "cat", "cat.glb")

# Subdivision levels on the skin hull; Catmull-Clark pulls the hull in, which SHRINK undoes. The parts'
# distance fields are sampled every VOXEL m, and the meshed surface is smoothed and decimated to
# TRIANGLES.
SUBDIV = 2
SHRINK = 1.18
VOXEL = 0.002
SMOOTH_FACTOR = 0.5
SMOOTH_ITERATIONS = 4
TRIANGLES = 16000
# The neck's root lies this far below the spine at the last thoracic joint, inside the chest, m.
NECK_ROOT_DOWN = 0.02
# The chest's half depth over the reference chest depth: the brisket and throat (`muscles`) deepen its
# front.
CHEST_DEEP = 0.49
# The waist's half width over the reference waist width: narrower than the haunch muscles and ribs.
WAIST_IN = 0.55
# The belly's half depth over the reference waist depth, at mid-loin and at the last rib.
BELLY_DEEP = (0.50, 0.64)
# The tail's root node sits this far below its first joint, so the croup slopes into the tail, m.
TAIL_ROOT_DOWN = 0.01
# The thigh's top lies against the flank, this share of the hip joint's distance from the midline.
THIGH_IN = 0.8

# Coat, linear RGB.
GINGER = (0.776, 0.205, 0.0194, 1.0)
CREAM = (0.913, 0.791, 0.591, 1.0)


def game_to_blender(p):
    return Vector((p[0], -p[2], p[1]))


def load():
    with open(SKELETON) as f:
        skeleton = json.load(f)
    with open(REFERENCE) as f:
        reference = json.load(f)
    joints = {b["name"]: Vector(b["joint"]) for b in skeleton["bones"]}
    return skeleton["bones"], joints, reference


def shape(reference, measure):
    return reference["body_shape"]["measures"][measure]["value"]


def body(reference, path):
    node = reference["body"]
    for key in path.split("."):
        node = node[key]
    return node["value"]


# The bone whose joint a bone's tail sits on, when it has more than one child.
MAIN_CHILD = {
    "pelvis": "lumbar_1",
    "chest": "neck_1",
    "head": "nose",
}


def build_armature(bones, joints):
    data = bpy.data.armatures.new("CatArmature")
    rig = bpy.data.objects.new("Cat", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    children = {}
    for b in bones:
        children.setdefault(b["parent"], []).append(b["name"])
    edit = {}
    for b in bones:
        name = b["name"]
        head = joints[name]
        kids = children.get(name, [])
        child = MAIN_CHILD.get(name, kids[0] if len(kids) == 1 else None)
        if child is not None:
            tail = joints[child]
        else:
            # A leaf (or a bone whose children splay, like the ears' head): on along the parent's line.
            parent = b["parent"]
            along = head - joints[parent] if parent else Vector((0, 0, -1))
            if along.length < 1e-4:
                along = Vector((0, 1, 0))
            tail = head + along.normalized() * 0.012
        eb = data.edit_bones.new(name)
        eb.head = game_to_blender(head)
        eb.tail = game_to_blender(tail)
        if (eb.tail - eb.head).length < 1e-4:
            eb.tail = eb.head + Vector((0, 0, 0.01))
        edit[name] = eb
    for b in bones:
        if b["parent"]:
            edit[b["name"]].parent = edit[b["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


SPINE = ["lumbar_1", "lumbar_2", "thoracolumbar", "thoracic_1", "thoracic_2", "thoracic_3", "thoracic_4", "chest"]
TAIL = [f"tail_{i}" for i in range(1, 9)] + ["tail_tip"]


def skin_graph(joints, reference):
    """The skin modifier's graph. Nodes are (game point, (radius, radius)); edges are (a, b, bones), where
    `bones` are the only bones that may weigh on the skin nearest that edge (see `compute_weights`).

    The trunk, the tail, the neck and each leg are chains of their own that start inside the body: the
    skin modifier folds the skin where a branch leaves a node, so `build_body` unites the parts with a
    smooth union of their distance fields instead. The neck ends in a core inside the cranium; the head
    itself is `head_shapes`."""
    j = joints
    nodes = []
    edges = []

    def node(p, rx, ry=None):
        nodes.append((Vector(p), (rx, rx if ry is None else ry)))
        return len(nodes) - 1

    def chain(ids, bones):
        for a, b in zip(ids, ids[1:]):
            edges.append((a, b, bones))
        return ids

    def lerp(a, b, t):
        return j[a].lerp(j[b], t)

    def down(p, dy):
        return Vector(p) + Vector((0, -dy, 0))

    trunk_bones = ["pelvis"] + SPINE

    # Trunk: below the spine, as deep and wide as the reference cat.
    withers = body(reference, "withers_height_m")
    chest_depth = shape(reference, "chest_depth_over_withers_height") * withers
    chest_w = shape(reference, "chest_width_over_chest_depth") * chest_depth
    waist_depth = shape(reference, "waist_depth_over_chest_depth") * chest_depth
    haunch_w = chest_w * 0.95
    waist_w = haunch_w / shape(reference, "haunch_width_over_waist_width")
    # How far the back's skin stands over each spine joint: low behind the withers and high over the
    # loin, for the dip and rise `analysis::shape` measures.
    # The rump ends in a dome past the tail's root, under the tail, which is a part of its own.
    trunk = [node(j["tail_1"] + Vector((0, -0.03, 0.012)), 0.012)]
    for p, half_w, half_d, over in [
        (j["tail_1"] + Vector((0, 0.0, -0.004)), haunch_w * 0.3, waist_depth * 0.36, 0.012),
        (Vector((0, j["lumbar_1"].y, j["pelvis"].z)), haunch_w * 0.5, waist_depth * 0.9, 0.012),
        (lerp("lumbar_1", "lumbar_2", 0.5), waist_w * WAIST_IN, waist_depth * BELLY_DEEP[0], 0.014),
        (j["thoracolumbar"], waist_w * WAIST_IN, waist_depth * BELLY_DEEP[1], 0.012),
        (j["thoracic_2"], chest_w * 0.5, chest_depth * CHEST_DEEP, 0.024),
        (j["thoracic_4"], chest_w * 0.5, chest_depth * CHEST_DEEP, 0.013),
        (j["chest"], chest_w * 0.46, chest_depth * 0.46 - 0.003, 0.024),
    ]:
        trunk.append(node(down(p, half_d - over), half_w, half_d))
    chain(trunk, trunk_bones)
    chest_node = trunk[-1]

    # Neck and head: a part of their own from inside the chest, blended into the shoulders
    # (`build_body`).
    head_w = shape(reference, "head_width_over_chest_width") * chest_w
    neck_w = shape(reference, "neck_width_over_head_width") * head_w
    head_axis = (j["nose"] - j["head"]).normalized()
    neck = chain(
        [
            node(down(j["thoracic_4"], NECK_ROOT_DOWN), neck_w * 0.4, neck_w * 0.45),
            node(down(j["neck_1"], 0.028), neck_w * 0.46, neck_w * 0.5),
            node(down(j["neck_2"], 0.012), neck_w * 0.44),
        ],
        ["thoracic_4", "chest", "neck_1", "neck_2"],
    )
    # The skull's back (the occiput) stands this far behind the atlanto-occipital joint; the skin of the
    # edge from the neck to the cranium blends from neck_2 to head over `NAPE_BLEND` behind that.
    occiput = 0.014
    nape = (j["head"] - head_axis * occiput, head_axis)
    # The neck ends in a core inside the cranium; the head's own shape is `head_shapes`.
    chain([neck[-1], node(head_point(j, head_w, *CRANIUM[0]), head_w * 0.25)], "nape")

    # Tail: tapering from the base to the tip.
    tail_base = shape(reference, "tail_base_diameter_m") / 2 * 1.4
    tail_tip = shape(reference, "tail_tip_diameter_m") / 2
    last = j["tail_tip"] - j["tail_8"]
    ids = [node(j["tail_1"] + Vector((0, -TAIL_ROOT_DOWN, -0.015)), tail_base)]
    for i, name in enumerate(TAIL):
        r = tail_base + (tail_tip - tail_base) * i / (len(TAIL) - 1)
        ids.append(node(j[name], r))
    ids.append(node(j["tail_tip"] + last * 0.6, tail_tip * 0.6))
    # The tail is a piece of its own (`build_body`), its root sunk into the rump, as the built-in
    # body's tail tube is: skin joining the two would stretch as the tail swings.
    chain(ids[:2], ["tail_1"])
    chain(ids[1:], TAIL)

    # Legs: girths at the stations `analysis::shape` measures.
    def g(m):
        return shape(reference, m) / 2

    for side in ("l", "r"):
        s = lambda n: f"{n}_{side}"  # noqa: E731
        # The foreleg is a piece a bone (`LIMB_CHAINS`), each from inside the one above past its own lower
        # joint, as the built-in body's tubes overlap: the elbow and wrist bend too far for one skin to
        # follow both bones. The upper arm's top is the shoulder blade, sinking into the withers and chest.
        over = FORE_OVERLAP
        chain(
            [
                node(lerp(s("scapula"), s("humerus"), 0.25), g("humerus_girth_top_m") * 0.9),
                node(lerp(s("scapula"), s("humerus"), 0.6), g("humerus_girth_top_m") * 1.1),
                node(lerp(s("humerus"), s("radius"), 0.15), g("humerus_girth_top_m")),
                node(lerp(s("humerus"), s("radius"), 0.85), g("humerus_girth_bottom_m") * 0.9),
                node(lerp(s("humerus"), s("radius"), 1.0 + over), g("humerus_girth_bottom_m") * 0.8),
            ],
            [s("humerus"), s("scapula")],
        )
        chain(
            [
                node(lerp(s("radius"), s("front_paw"), -over), g("radius_girth_top_m") * 0.8),
                node(lerp(s("radius"), s("front_paw"), 0.15), g("radius_girth_top_m")),
                node(lerp(s("radius"), s("front_paw"), 0.85), g("radius_girth_bottom_m")),
                node(lerp(s("radius"), s("front_paw"), 1.0 + over), g("radius_girth_bottom_m") * 0.85),
            ],
            [s("radius")],
        )
        chain(
            [
                node(lerp(s("front_paw"), s("front_toes"), -over), g("metacarpus_girth_top_m") * 0.85),
                node(lerp(s("front_paw"), s("front_toes"), 0.15), g("metacarpus_girth_top_m")),
                node(lerp(s("front_paw"), s("front_toes"), 0.6), g("metacarpus_girth_bottom_m")),
                node(lerp(s("front_paw"), s("front_toes"), 0.8), g("metacarpus_girth_bottom_m") * 0.9),
            ],
            [s("front_paw")],
        )
        # The paw: a piece of its own (`build_body`) from inside the metacarpus's foot, as the built-in
        # body's toes are a tube of their own, so the foot's bend lies where the two overlap.
        chain(
            [
                node(lerp(s("front_paw"), s("front_toes"), 0.7), g("metacarpus_girth_bottom_m") * 0.8),
                node(
                    lerp(s("front_toes"), s("front_toe_tip"), 0.3) + Vector((0, 0.002, 0)),
                    shape(reference, "fore_paw_width_m") / 2,
                    shape(reference, "fore_paw_height_m") / 2,
                ),
                node(j[s("front_toe_tip")] + Vector((0, 0.006, 0)), 0.009, 0.006),
            ],
            [s("front_toes"), s("front_toe_tip")],
        )
        # The hind leg likewise: thigh, shank and metatarsus, each overlapping the next past the stifle
        # and the hock.
        chain(
            [
                node(j[s("femur")] * Vector((THIGH_IN, 1, 1)), g("femur_girth_top_m") * 0.5),
                node(lerp(s("femur"), s("tibia"), 0.15) * Vector((THIGH_IN, 1, 1)), g("femur_girth_top_m") * 1.3),
                node(lerp(s("femur"), s("tibia"), 0.85), g("femur_girth_bottom_m")),
                node(lerp(s("femur"), s("tibia"), 1.0 + over), g("femur_girth_bottom_m") * 0.85),
            ],
            [s("femur")],
        )
        chain(
            [
                node(lerp(s("tibia"), s("tarsus"), -over), g("tibia_girth_top_m") * 0.85),
                node(lerp(s("tibia"), s("tarsus"), 0.15), g("tibia_girth_top_m")),
                node(lerp(s("tibia"), s("tarsus"), 0.85), g("tibia_girth_bottom_m")),
                node(lerp(s("tibia"), s("tarsus"), 1.0 + over), g("tibia_girth_bottom_m") * 0.85),
            ],
            [s("tibia")],
        )
        chain(
            [
                node(lerp(s("tarsus"), s("hind_paw"), -over), g("metatarsus_girth_top_m") * 0.85),
                node(lerp(s("tarsus"), s("hind_paw"), 0.15), g("metatarsus_girth_top_m")),
                node(lerp(s("tarsus"), s("hind_paw"), 0.6), g("metatarsus_girth_bottom_m")),
                node(lerp(s("tarsus"), s("hind_paw"), 0.8), g("metatarsus_girth_bottom_m") * 0.9),
            ],
            [s("tarsus")],
        )
        chain(
            [
                node(lerp(s("tarsus"), s("hind_paw"), 0.7), g("metatarsus_girth_bottom_m") * 0.8),
                node(
                    lerp(s("hind_paw"), s("hind_toes"), 0.4) + Vector((0, 0.002, 0)),
                    shape(reference, "hind_paw_width_m") / 2,
                    shape(reference, "hind_paw_height_m") / 2,
                ),
                node(j[s("hind_toes")] + Vector((0, 0.006, 0)), 0.008, 0.006),
            ],
            [s("hind_paw"), s("hind_toes")],
        )
    return nodes, edges, nape


class Muscle:
    """An ellipsoid of muscle laid over the skin graph's tubes, in game space: its centre, its unit axes
    (along the bone, front-back across it, out to the side) and its radii on them, and the bones that
    may weigh on the skin it raises. A `carve` one is cut out of the skin instead (an eye's orbit)."""

    def __init__(self, name, centre, along, radii, bones, blend=None, carve=False):
        self.name = name
        self.carve = carve
        self.blend = MUSCLE_BLEND if blend is None else blend
        self.centre = Vector(centre)
        a = Vector(along).normalized()
        side = Vector((1, 0, 0))
        cross = side.cross(a)
        if cross.length < 1e-6:
            cross = Vector((0, 0, 1))
        cross.normalize()
        self.axes = (a, cross, a.cross(cross).normalized())
        self.radii = radii
        self.bones = bones

    def gap(self, p):
        """How far game point `p` is from the centre, in radii: 1 on the surface."""
        d = Vector(p) - self.centre
        return math.sqrt(sum((d.dot(ax) / r) ** 2 for ax, r in zip(self.axes, self.radii)))

    def bounds(self):
        """A game-space sphere (centre, radius) holding the ellipsoid."""
        return self.centre, max(self.radii)

    def sdf(self, x, y, z):
        """Signed distance at game points (numpy arrays): Inigo Quilez's ellipsoid bound, exact on the
        surface and close near it."""
        q = [x - self.centre.x, y - self.centre.y, z - self.centre.z]
        k0 = 0.0
        k1 = 0.0
        for ax, r in zip(self.axes, self.radii):
            d = q[0] * ax.x + q[1] * ax.y + q[2] * ax.z
            k0 = k0 + (d / r) ** 2
            k1 = k1 + (d / (r * r)) ** 2
        k0, k1 = np.sqrt(k0), np.sqrt(k1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def muscles(joints, reference):
    """The muscle masses the skin graph's round tubes lack, each an ellipsoid sized from
    `cat-reference.json`'s limb girths (`body_shape.measures`): the shoulder blade's pad, the triceps
    behind the upper arm, the forearm's extensors, the thigh's teardrop blending into the flank, the calf
    and the point of the hock; along the midline, the nape's crest and the brisket in front of the chest."""
    j = joints
    out = []

    def g(m):
        return shape(reference, m) / 2

    def bone(a, b):
        return j[a], j[b], (j[b] - j[a])

    for side in ("l", "r"):
        s = lambda n: f"{n}_{side}"  # noqa: E731
        lateral = Vector((math.copysign(1.0, j[s("scapula")].x), 0, 0))

        def back_of(d):
            """The side of a leg bone running along `d` that faces the tail (up for one sloping back)."""
            n = Vector((1, 0, 0)).cross(d.normalized())
            return -n if n.z < 0 else n

        # Shoulder: the scapula with the supra- and infraspinatus and deltoid over it, a broad flat pad on
        # the chest's side from below the withers to the point of the shoulder.
        a, b, d = bone(s("scapula"), s("humerus"))
        out.append(
            Muscle(
                s("shoulder"),
                a.lerp(b, SHOULDER_AT) + lateral * SHOULDER_OUT,
                d,
                (d.length * 0.5, g("humerus_girth_top_m") * 0.8, g("humerus_girth_top_m") * SHOULDER_THICK),
                [s("scapula"), s("humerus")],
                blend=0.02,
            )
        )
        # Triceps: fills the angle behind the upper arm, from the shoulder blade to the elbow.
        a, b, d = bone(s("humerus"), s("radius"))
        out.append(
            Muscle(
                s("triceps"),
                a.lerp(b, 0.42) + back_of(d) * g("humerus_girth_top_m") * TRICEPS_BACK,
                d,
                (d.length * 0.55, g("humerus_girth_top_m") * 0.62, g("humerus_girth_top_m") * 0.5),
                [s("humerus"), s("scapula")],
            )
        )
        # Forearm: the extensors bulge in front of the radius's top and taper to a slim wrist.
        a, b, d = bone(s("radius"), s("front_paw"))
        out.append(
            Muscle(
                s("forearm"),
                a.lerp(b, 0.28) - back_of(d) * g("radius_girth_top_m") * 0.15,
                d,
                (d.length * 0.4, g("radius_girth_top_m") * 0.95, g("radius_girth_top_m") * 0.9),
                [s("radius"), s("humerus")],
            )
        )
        # Thigh: a teardrop from the croup to the stifle, on the leg's piece. Its broad top (the gluteals
        # and the top of the biceps femoris) sinks into the flank and croup; its narrow foot runs to the
        # stifle, its back edge the hamstrings' curve.
        a, b, d = bone(s("femur"), s("tibia"))
        out.append(
            Muscle(
                s("haunch"),
                a + Vector((0, -HAUNCH_DOWN, 0)) + lateral * THIGH_OUT,
                d,
                (g("femur_girth_top_m") * 1.4, g("femur_girth_top_m") * 1.35, g("femur_girth_top_m") * 0.75),
                [s("femur")],
                blend=0.022,
            )
        )
        out.append(
            Muscle(
                s("thigh"),
                a.lerp(b, 0.48) + back_of(d) * g("femur_girth_top_m") * 0.15,
                d,
                (d.length * 0.36, g("femur_girth_top_m") * 0.8, g("femur_girth_top_m") * 0.55),
                [s("femur")],
                blend=0.02,
            )
        )
        # Calf: the gastrocnemius behind the shank's top, tapering into the Achilles tendon.
        a, b, d = bone(s("tibia"), s("tarsus"))
        out.append(
            Muscle(
                s("calf"),
                a.lerp(b, 0.36) + back_of(d) * g("tibia_girth_top_m") * 0.35,
                d,
                (d.length * 0.32, g("tibia_girth_top_m") * 0.6, g("tibia_girth_top_m") * 0.55),
                [s("tibia")],
            )
        )
        # Hock: the heel bone's point behind the ankle.
        out.append(
            Muscle(
                s("hock"),
                b - d.normalized() * 0.004 + back_of(d) * g("tibia_girth_bottom_m") * 0.6,
                d,
                (0.011, g("tibia_girth_bottom_m") * 0.7, g("tibia_girth_bottom_m") * 0.75),
                [s("tibia"), s("tarsus")],
            )
        )

    # Along the midline. The nape's crest: the neck's top runs on level from the withers to the occiput.
    a, b = j["neck_1"], j["head"]
    head_w = head_width(reference)
    out.append(
        Muscle(
            "nape",
            a.lerp(b, NAPE_AT) + Vector((0, NAPE_UP, 0)),
            b - a,
            ((b - a).length * 0.5, NAPE_DEPTH, head_w * 0.42),
            ["neck_1", "neck_2", "head"],
            blend=0.02,
        )
    )
    # Withers: the shoulder blades' top edges with the trapezius and rhomboids over them, the back's
    # high point ahead of the dip behind it.
    blades = (j["scapula_l"] + j["scapula_r"]) / 2
    out.append(
        Muscle(
            "withers",
            blades + Vector((0, WITHERS_UP - 0.012, 0)),
            Vector((0, 0, 1)),
            (0.045, 0.012, abs(j["scapula_l"].x) + 0.018),
            ["chest", "thoracic_4"],
            blend=0.025,
        )
    )
    # Brisket: the breastbone's front and the muscles over it, between the shoulder joints.
    shoulder = (j["humerus_l"] + j["humerus_r"]) / 2
    out.append(
        Muscle(
            "brisket",
            shoulder + Vector((0, BRISKET_DOWN, -BRISKET_AHEAD)),
            Vector((0, 1, -0.4)),
            (0.032, 0.026, abs(j["humerus_l"].x) * 0.95),
            ["chest", "thoracic_4", "neck_1"],
        )
    )
    # Throat: the neck's underside, the sternohyoid and sternocephalic muscles running from the brisket
    # to the jaw, so the neck is as deep as the reference cat's rather than a stalk.
    a, b = shoulder + Vector((0, BRISKET_DOWN, -BRISKET_AHEAD)), j["jaw"]
    out.append(
        Muscle(
            "throat",
            a.lerp(b, 0.45),
            b - a,
            ((b - a).length * 0.5, THROAT_DEPTH, head_w * 0.36),
            ["neck_1", "neck_2", "chest"],
            blend=0.02,
        )
    )
    return out


# Where the muscles sit (see `muscles`):
# - the shoulder pad's centre along the blade, and how far out from its line, m;
# - the triceps' centre behind the humerus, in upper-arm radii;
# - the haunch's centre below the hip joint, and the thigh's how far out, m;
# - the nape crest's centre along neck_1 to head, how far above the neck's line, the withers' rise, and
#   the crest's half depth, m;
# - the brisket's centre below and ahead of the shoulder joints, and the throat's half depth, m.
SHOULDER_AT = 0.55
SHOULDER_OUT = 0.0
# The shoulder pad's half thickness out from the chest's side, in upper-arm radii.
SHOULDER_THICK = 0.14
TRICEPS_BACK = 0.55
HAUNCH_DOWN = 0.012
THIGH_OUT = 0.0
NAPE_AT = 0.7
NAPE_UP = 0.024
WITHERS_UP = 0.009
NAPE_DEPTH = 0.026
BRISKET_DOWN = 0.006
BRISKET_AHEAD = 0.016
THROAT_DEPTH = 0.026
# How far each part's skin blends into the rest (the smooth minimum's reach, `smooth_union`), m: the
# neck into the shoulders, the tail into the rump, and a muscle into what lies under
# it (each head shape has its own, `HEAD_PARTS`, `Ear`).
BLEND = {"neck": 0.02, "trunk": 0.0}
MUSCLE_BLEND = 0.012
# The bones of the legs: a muscle that only these carry is built with the legs (`build_body`).
LEG_BONES = (
    "scapula_", "humerus_", "radius_", "front_paw_", "front_toes_", "front_toe_tip_",
    "femur_", "tibia_", "tarsus_", "hind_paw_", "hind_toes_",
)


# How far each limb piece runs past its lower joint into the next, and the next back into it, as a
# share of the bone's length.
FORE_OVERLAP = 0.12
# The limbs' separate pieces of skin (`build_body`) and the chains their skin follows (`compute_weights`):
# each chain is (whether its first bone weighs on the skin, whether its last does, its bones). A leg's foot
# bone ends it without bending into the paw, which is a piece of its own.
LIMB_CHAINS = {
    "arm": ((True, True, ("humerus_",)),),
    "forearm": ((True, True, ("radius_",)),),
    "hand": ((True, True, ("front_paw_",)),),
    "fpaw": ((True, True, ("front_toes_", "front_toe_tip_")),),
    "thigh": ((True, True, ("femur_",)),),
    "shank": ((True, True, ("tibia_",)),),
    "foot": ((True, True, ("tarsus_",)),),
    "hpaw": ((True, True, ("hind_paw_", "hind_toes_")),),
    "tail": ((True, True, tuple(TAIL)),),
}
# Which limb piece a skin-graph chain or a muscle belongs to, by its first bone.
BONE_PIECE = {
    "scapula_": "arm", "humerus_": "arm", "radius_": "forearm", "front_paw_": "hand",
    "front_toes_": "fpaw", "front_toe_tip_": "fpaw",
    "femur_": "thigh", "tibia_": "shank", "tarsus_": "foot", "hind_paw_": "hpaw", "hind_toes_": "hpaw",
}
# The body's separate pieces of skin (`build_body`), by the "piece" attribute's value.
PIECES = ("trunk", "tail") + tuple(f"{k}_{side}" for k in LIMB_CHAINS if k != "tail" for side in "lr")


def is_leg_shape(m):
    return all(b.startswith(LEG_BONES) for b in m.bones)


def leg_side(bones):
    """The limb piece (`build_body`, `PIECES`) whose skin bones `bones` carry, by the first of them, or
    None for the rest."""
    if bones == "nape" or not all(b.startswith(LEG_BONES) for b in bones):
        return None
    first = bones[0]
    return next(f"{k}_{first[-1]}" for b, k in BONE_PIECE.items() if first.startswith(b))

# The signed-distance grid's band either side of the skin, in voxels: wider than any blend.
BAND_VOXELS = 12


def head_frame(j):
    """The skull's frame at the head joint: ahead along the skull to the nose, up over it, and the cat's
    left (-X) to right."""
    ahead = (j["nose"] - j["head"]).normalized()
    return ahead, Vector((1, 0, 0)).cross(ahead)


def head_point(j, w, a, u, x=0.0):
    """The game point `a` ahead, `u` up and `x` out to the side of the head joint, in head widths `w`."""
    ahead, up = head_frame(j)
    return j["head"] + (ahead * a + up * u + Vector((x, 0, 0))) * w


# The head's masses, in head widths in the skull's frame (`head_point`): (ahead, up, out) of the centre,
# its radii (ahead, up, out), the bones that carry it and how far it blends, m. Mirrored ones (`out` > 0)
# come in pairs. Proportions from front and side head photos (tabby7, white1, tortietabby1) against the
# reference head width and muzzle length.
CRANIUM = ((0.2, 0.29, 0.0), (0.42, 0.38, 0.41), ["head"], 0.012)
HEAD_PARTS = [
    # The cheeks over the zygomatic arches, the head's widest part, just behind and below the eyes.
    ("cheek", (0.48, -0.07, 0.3), (0.24, 0.27, 0.25), ["head"], 0.012),
    # The forehead between and above the eyes, falling to the nose's bridge.
    ("forehead", (0.66, 0.22, 0.0), (0.26, 0.2, 0.26), ["head"], 0.012),
    # The brows' ridges over the eyes.
    ("brow", (0.68, 0.33, 0.19), (0.08, 0.04, 0.12), ["head"], 0.006),
    # The nose's bridge, from the forehead's stop to the leather.
    ("bridge", (0.8, 0.02, 0.0), (0.16, 0.09, 0.12), ["head", "nose"], 0.008),
    # The whisker pads: two round lobes either side of the philtrum.
    ("pad", (0.9, -0.14, 0.095), (0.1, 0.1, 0.1), ["head", "nose"], 0.003),
    # The nose leather.
    ("leather", (0.99, -0.05, 0.0), (0.05, 0.055, 0.075), ["nose"], 0.004),
    # The chin, under the pads.
    ("chin", (0.79, -0.31, 0.0), (0.13, 0.08, 0.1), ["jaw", "head"], 0.005),
    # The lower jaw's underside, from the chin back to the throat.
    ("jaw", (0.42, -0.28, 0.0), (0.4, 0.2, 0.3), ["jaw", "head"], 0.012),
]


def head_shapes(joints, reference):
    """The head: a cranium, cheeks, forehead and brows, the nose's bridge and leather, the whisker pads,
    chin and jaw as ellipsoids (`HEAD_PARTS`), two ears (`Ear`) and the eyes' orbits (`orbits`)."""
    j = joints
    w = head_width(reference)
    ahead, up = head_frame(j)
    out = []
    for name, (a, u, x), radii, bones, blend in [("cranium",) + CRANIUM] + HEAD_PARTS:
        for sx in ((-1, 1) if x > 0 else (0,)):
            out.append(
                Muscle(
                    name if sx == 0 else f"{name}_{'l' if sx < 0 else 'r'}",
                    head_point(j, w, a, u, x * sx),
                    ahead,
                    tuple(r * w for r in radii),
                    bones,
                    blend=blend,
                )
            )
    for side, sx in (("l", -1), ("r", 1)):
        out.append(Ear(j, w, side, sx))
    out += orbits(j, w, out)
    return out


def eye_gaze(sx):
    """An eye's gaze, in game space: ahead level with the ground, turned out and up a little."""
    return (Vector((0, 0, -1)) + Vector((sx * EYE_TURN, EYE_LIFT, 0))).normalized()


def orbits(j, w, shapes):
    """Each eye's orbit, cut into the skin where the eye's gaze line leaves the head's shapes. It sits a
    little low, so the skin over its top rim overhangs the eye's top as the upper lid."""
    out = []
    rx, ry = EYE_SIZE[0] / 2, EYE_SIZE[1] / 2
    for side, sx in (("l", -1), ("r", 1)):
        gaze = eye_gaze(sx)
        at = head_point(j, w, EYE_AT[0], EYE_AT[1], EYE_AT[2] * sx)
        skin = at
        for k in range(200):
            p = at + gaze * (k * 0.0005)
            if min(float(m.sdf(np.array(p.x), np.array(p.y), np.array(p.z))) for m in shapes) > 0:
                skin = p
                break
        up = Vector((1, 0, 0)).cross(gaze).normalized()
        out.append(
            Muscle(
                f"orbit_{side}",
                skin - up * ry * ORBIT_DOWN,
                gaze,
                (ORBIT_DEPTH, ry * ORBIT_ROOM, rx * ORBIT_ROOM),
                [],
                ORBIT_BLEND,
                carve=True,
            )
        )
    return out


def head_width(reference):
    chest_depth = shape(reference, "chest_depth_over_withers_height") * body(reference, "withers_height_m")
    chest_w = shape(reference, "chest_width_over_chest_depth") * chest_depth
    return shape(reference, "head_width_over_chest_width") * chest_w


# The ear, in head widths: its base's centre (ahead, up, out) in the skull's frame (`head_point`), the
# base's width and the height to the tip; the pinna's half thickness at the base and the tip, m; how far
# its edges cup forward, in head widths; and how far it leans out and forward from straight up, rad.
EAR_BASE = (0.27, 0.47, 0.23)
EAR_WIDE = 0.5
EAR_TALL = 0.62
EAR_THICK = (0.003, 0.002)
# The pinna's edges and tip are rounded this much, m.
EAR_ROUND = 0.003
EAR_CUP = 0.07
EAR_SPLAY = 0.3
EAR_TIP_FORWARD = 0.1
EAR_TURN = 0.55


class Ear:
    """A pinna: a rounded triangle, thin and cupped forward, rising from the crown. Its root runs below
    the base into the cranium, so the smooth union fillets it into the head."""

    def __init__(self, j, w, side, sx):
        self.name = f"ear_{side}"
        self.bones = [f"ear_{side}"]
        self.blend = 0.004
        self.base = head_point(j, w, EAR_BASE[0], EAR_BASE[1], EAR_BASE[2] * sx)
        out = Vector((sx, 0, 0))
        world_up = Vector((0, 1, 0))
        front = Vector((0, 0, -1))
        self.up = (world_up + out * EAR_SPLAY + front * EAR_TIP_FORWARD).normalized()
        # The opening faces forward and turns out to the side.
        facing = (front + out * EAR_TURN).normalized()
        facing = (facing - self.up * facing.dot(self.up)).normalized()
        self.facing = facing
        self.across = self.up.cross(facing).normalized()
        self.wide = EAR_WIDE * w
        self.tall = EAR_TALL * w
        self.cup = EAR_CUP * w
        # Below the base, inside the head.
        self.root = 0.2 * self.tall

    def bounds(self):
        return self.base + self.up * self.tall * 0.4, self.tall + self.root

    def local(self, x, y, z):
        q = [x - self.base.x, y - self.base.y, z - self.base.z]
        return [q[0] * ax.x + q[1] * ax.y + q[2] * ax.z for ax in (self.across, self.up, self.facing)]

    def sdf(self, x, y, z):
        """Signed distance at game points (numpy arrays): a 2D rounded triangle in the ear's plane, bent
        forward at its edges into a cup, and given its thickness."""
        s, t, n = self.local(x, y, z)
        half = self.wide / 2
        # The triangle from the root's foot (wider, inside the head) to the tip; the tip leans to the
        # outer edge a little.
        tri = [(-half, -self.root), (half, -self.root), (half * 0.15, self.tall)]
        d2 = triangle_sdf(s, t, tri) - EAR_ROUND
        n = n + self.cup * (s / half) ** 2
        f = np.clip(t / self.tall, 0.0, 1.0)
        th = EAR_THICK[0] + (EAR_THICK[1] - EAR_THICK[0]) * f
        d3 = np.abs(n) - th
        return np.minimum(np.maximum(d2, d3), 0.0) + np.sqrt(np.maximum(d2, 0.0) ** 2 + np.maximum(d3, 0.0) ** 2)

    def gap(self, p):
        """Like `Muscle.gap`: 1 on the surface, growing outward by one per EAR_GAP m."""
        d = float(self.sdf(np.array(p.x), np.array(p.y), np.array(p.z)))
        return 1.0 + d / EAR_GAP


# The distance that counts as one radius for an ear's `gap`, m.
EAR_GAP = 0.006


def triangle_sdf(px, py, tri):
    """Signed distance from 2D points (numpy arrays) to a triangle (Inigo Quilez's sdTriangle)."""
    (x0, y0), (x1, y1), (x2, y2) = tri
    e = [(x1 - x0, y1 - y0), (x2 - x1, y2 - y1), (x0 - x2, y0 - y2)]
    v = [(px - x0, py - y0), (px - x1, py - y1), (px - x2, py - y2)]
    d = None
    sign = None
    orient = e[0][0] * e[2][1] - e[0][1] * e[2][0]
    for (ex, ey), (vx, vy) in zip(e, v):
        h = np.clip((vx * ex + vy * ey) / (ex * ex + ey * ey), 0.0, 1.0)
        qx, qy = vx - ex * h, vy - ey * h
        dd = qx * qx + qy * qy
        ss = np.sign(orient) * (vx * ey - vy * ex)
        d = dd if d is None else np.minimum(d, dd)
        sign = ss if sign is None else np.minimum(sign, ss)
    return -np.sqrt(d) * np.sign(sign)


# The eyes: the centre's (ahead, up, out) in head widths in the skull's frame, where a ray back along the
# eye's gaze finds the skin; the visible eye's width and height, m, the domestic cat's corneal diameters
# (16.5 +- 0.6 mm across, 16.2 +- 0.6 mm tall: "Corneal thickness and diameter in the domestic cat",
# Ophthalmic and Physiological Optics 6, 1986), so it is nearly round from the front; the globe's width
# over the cornea's and its half depth along the gaze, m (a cat's globe is about 21 mm long); and how far
# its front stands out of the orbit's floor, m. The gaze looks ahead level with the ground, turned out a
# little.
EYE_AT = (0.64, 0.19, 0.235)
EYE_SIZE = (0.0165, 0.0162)
EYE_GLOBE = 1.15
EYE_DEPTH = 0.0105
EYE_PROUD = 0.005
# How much the eye narrows to its corners (0: round).
EYE_ALMOND = 0.08
EYE_TURN = 0.12
EYE_LIFT = 0.1
# The orbit cut for each eye: its depth into the skin, m; its size over the eye's; how far its centre
# sits below the eye's, in eye half heights; and its rim's fillet, m.
ORBIT_DEPTH = 0.0055
ORBIT_ROOM = 1.05
ORBIT_DOWN = 0.08
ORBIT_BLEND = 0.004
# Eye colours, linear RGB: the lid's dark rim, the iris and the slit pupil.
EYELID = (0.02, 0.015, 0.01, 1.0)
IRIS = (0.55, 0.42, 0.03, 1.0)
IRIS_EDGE = (0.25, 0.3, 0.02, 1.0)
PUPIL = (0.005, 0.005, 0.005, 1.0)


def add_eyes(obj, joints, reference):
    """Two eyes, each a globe set into the floor of its orbit (`orbits`) so the rim shows its cornea, coloured lid,
    iris and slit pupil, carried by the head alone. Joined into the body's mesh."""
    j = joints
    w = head_width(reference)
    attr_name = obj.data.color_attributes.active_color.name
    eyes = []
    for sx in (-1, 1):
        gaze = eye_gaze(sx)
        at = head_point(j, w, EYE_AT[0], EYE_AT[1], EYE_AT[2] * sx)
        start = game_to_blender(at + gaze * 0.05)
        hit, skin, *_ = obj.ray_cast(start, -game_to_blender(gaze))
        if not hit:
            sys.exit("cat_body: an eye's ray missed the head")
        centre = skin - game_to_blender(gaze) * (EYE_DEPTH - EYE_PROUD)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0)
        eye = bpy.context.active_object
        # Blender's sphere: its +Z pole looks along the gaze, +X across and +Y up the eye.
        g = game_to_blender(gaze).normalized()
        across = Vector((0, 0, 1)).cross(g).normalized()
        upv = g.cross(across).normalized()
        rx, ry = EYE_SIZE[0] / 2 * EYE_GLOBE, EYE_SIZE[1] / 2 * EYE_GLOBE
        mesh = eye.data
        attr = mesh.color_attributes.new(attr_name, "FLOAT_COLOR", "POINT")
        for v in mesh.vertices:
            c = v.co.copy()
            # A slight almond: the corners a little pointed.
            c.y *= 1.0 - EYE_ALMOND * abs(c.x)
            p = centre + across * c.x * rx + upv * c.y * ry + g * c.z * EYE_DEPTH
            v.co = p
            r = math.hypot(c.x, c.y)
            # The cornea shows the iris; the globe round it is dark, under the lids' rims.
            if c.z < 0.2 or r > 1.0 / EYE_GLOBE:
                col = EYELID
            elif abs(c.x) < 0.14 * (1.0 - c.y * c.y) and c.z > 0:
                col = PUPIL
            else:
                f = min(1.0, r * EYE_GLOBE)
                col = tuple(a + (b - a) * f for a, b in zip(IRIS, IRIS_EDGE))
            attr.data[v.index].color = col
        mesh.color_attributes.active_color = attr
        for poly in mesh.polygons:
            poly.use_smooth = True
        group = eye.vertex_groups.new(name="head")
        group.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
        eyes.append(eye)
    bpy.ops.object.select_all(action="DESELECT")
    for e in eyes:
        e.select_set(True)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.join()


# Face colours, linear RGB: the nose leather and the inside of the ears.
NOSE_PINK = (0.62, 0.22, 0.2, 1.0)
EAR_PINK = (0.75, 0.38, 0.33, 1.0)


def part_kind(names):
    """A skin-graph part's kind, from the bones of all its edges."""
    # The tail's root edge also names the pelvis, so the tail is told apart first.
    if "tail_" in names:
        return "tail"
    if "pelvis" in names:
        return "trunk"
    return leg_side(names.split()) or "neck"


def skin_parts(nodes, edges):
    """The skin graph's parts (its connected chains), each as its own skinned, subdivided mesh object,
    with its kind (`part_kind`)."""
    part = list(range(len(nodes)))

    def find(i):
        while part[i] != i:
            i = part[i]
        return i

    for a, b, _ in edges:
        part[find(b)] = find(a)
    groups = {}
    for a, b, bones in edges:
        groups.setdefault(find(a), []).append((a, b, bones))
    out = []
    for root, part_edges in groups.items():
        ids = sorted({i for a, b, _ in part_edges for i in (a, b)})
        local = {i: n for n, i in enumerate(ids)}
        mesh = bpy.data.meshes.new("Part")
        mesh.from_pydata(
            [game_to_blender(nodes[i][0]) for i in ids], [(local[a], local[b]) for a, b, _ in part_edges], []
        )
        obj = bpy.data.objects.new("Part", mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.modifiers.new("Skin", "SKIN")
        for i in ids:
            rx, ry = nodes[i][1]
            mesh.skin_vertices[0].data[local[i]].radius = (rx * SHRINK, ry * SHRINK)
        mesh.skin_vertices[0].data[local[root]].use_root = True
        obj.modifiers.new("Subdivision", "SUBSURF").levels = SUBDIV
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for m in ("Skin", "Subdivision"):
            bpy.ops.object.modifier_apply(modifier=m)
        out.append((obj, part_kind(" ".join(" ".join(b) if not isinstance(b, str) else b for _, _, b in part_edges))))
    return out


def smooth_union(a, b, k):
    """Polynomial smooth minimum of two signed distances: their union with a fillet `k` wide (a number,
    or an array of them, one a point)."""
    if np.isscalar(k) and k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / np.maximum(k, 1e-9), 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def mesh_sdf(sdf, i0, name, piece):
    """Meshes the zero level of `sdf` (a VOXEL grid whose first voxel is `i0`) as a smoothed object `name`
    whose vertices carry `piece` in their "piece" attribute (`compute_weights`): its index in `PIECES`. A float, as decimation interpolates it."""
    import openvdb

    # Volume to Mesh takes the inside as above its threshold, so the grid holds the negated distance.
    grid = openvdb.FloatGrid(float(BAND_VOXELS * VOXEL) * -1.0)
    grid.copyFromArray((-sdf).astype(np.float32), ijk=tuple(i0), tolerance=0.0)
    grid.transform = openvdb.createLinearTransform(voxelSize=VOXEL)
    grid.name = "density"
    path = os.path.join(bpy.app.tempdir or "/tmp", f"{name}.vdb")
    openvdb.write(path, grids=[grid])
    volume = bpy.data.volumes.new(name + "Volume")
    volume.filepath = path
    vol_obj = bpy.data.objects.new(name + "Volume", volume)
    bpy.context.scene.collection.objects.link(vol_obj)
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    to_mesh = obj.modifiers.new("VolumeToMesh", "VOLUME_TO_MESH")
    to_mesh.object = vol_obj
    to_mesh.grid_name = "density"
    to_mesh.threshold = 0.0
    to_mesh.resolution_mode = "GRID"
    to_mesh.adaptivity = 0.0
    smooth = obj.modifiers.new("Smooth", "SMOOTH")
    smooth.factor = SMOOTH_FACTOR
    smooth.iterations = SMOOTH_ITERATIONS
    for m in ("VolumeToMesh", "Smooth"):
        bpy.ops.object.modifier_apply(modifier=m)
    bpy.data.objects.remove(vol_obj)
    os.remove(path)
    attr = obj.data.attributes.new("piece", "FLOAT", "POINT")
    attr.data.foreach_set("value", [piece] * len(obj.data.vertices))
    return obj


def build_body(nodes, edges, ms):
    """The skin: each skin-graph part and each muscle as a signed distance on a VOXEL grid, united by
    `smooth_union` so every junction is filleted rather than creased, meshed at the zero level, smoothed
    and decimated to about TRIANGLES. The legs are pieces of their own, apart from the rest."""
    import openvdb

    parts = skin_parts(nodes, edges)
    # The dense grid's box, in voxels, around every part and muscle with room for the band.
    lo = Vector((1e9, 1e9, 1e9))
    hi = -lo
    for obj, _ in parts:
        for v in obj.data.vertices:
            lo = Vector(map(min, lo, v.co))
            hi = Vector(map(max, hi, v.co))
    for m in ms:
        c, r = m.bounds()
        c = game_to_blender(c)
        lo = Vector(map(min, lo, c - Vector((r, r, r))))
        hi = Vector(map(max, hi, c + Vector((r, r, r))))
    pad = BAND_VOXELS + 2
    i0 = [math.floor(x / VOXEL) - pad for x in lo]
    i1 = [math.ceil(x / VOXEL) + pad for x in hi]
    shape = tuple(b - a + 1 for a, b in zip(i0, i1))
    transform = openvdb.createLinearTransform(voxelSize=VOXEL)

    def part_sdf(obj):
        mesh = obj.data
        mesh.calc_loop_triangles()
        points = np.array([v.co[:] for v in mesh.vertices], dtype=np.float32)
        tris = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int32)
        grid = openvdb.FloatGrid.createLevelSetFromPolygons(
            points, triangles=tris, transform=transform, halfWidth=float(BAND_VOXELS)
        )
        out = np.zeros(shape, dtype=np.float32)
        grid.copyToArray(out, ijk=tuple(i0))
        return out

    def shape_sdf(m, sdf):
        """Unites analytic shape `m` (a muscle, a head part or an ear) into `sdf`, evaluating it only in
        the box round it that its blend can reach. Voxel centres go to the shape in game space (Blender
        (x, y, z) is game (x, z, -y))."""
        c, r = m.bounds()
        c = game_to_blender(c)
        r += m.blend + 2 * VOXEL
        box = []
        for k in range(3):
            a = max(0, math.floor((c[k] - r) / VOXEL) - i0[k])
            b = min(shape[k], math.ceil((c[k] + r) / VOXEL) - i0[k] + 1)
            box.append(slice(a, b))
        bx, by, bz = np.meshgrid(
            *[(np.arange(sl.start, sl.stop, dtype=np.float32) + a) * VOXEL for sl, a in zip(box, i0)],
            indexing="ij",
        )
        d = m.sdf(bx, bz, -by).astype(np.float32)
        if getattr(m, "carve", False):
            sdf[tuple(box)] = -smooth_union(-sdf[tuple(box)], d, m.blend)
        else:
            sdf[tuple(box)] = smooth_union(sdf[tuple(box)], d, m.blend)

    # The legs (their tubes and the muscles only leg bones carry) and the rest are separate pieces of
    # skin, each leg sinking into the trunk as a real one does under the shoulder blade and the haunch.
    # Skin joining a leg to the trunk would tear as the leg swings: with linear skinning two neighbours
    # whose share of the upper arm differs by dw part by about dw * angle * reach, and a jump's shoulder
    # swing would need that share spread over more than the chest's length.
    # Each side's legs are one piece: the thighs' roots meet under the pelvis, and skin joining them
    # would tear as the hind legs part. Each side's paws are another, sunk into the foot of the leg, as
    # the built-in body's are: the foot bends too sharply for one skin to follow both.
    parts.sort(key=lambda p: p[1] != "trunk")
    body = None
    legs = {}
    for obj, kind in parts:
        d = part_sdf(obj)
        if kind != "trunk" and kind in PIECES:
            legs[kind] = np.minimum(legs[kind], d) if kind in legs else d
        else:
            body = d if body is None else smooth_union(body, d, BLEND[kind])
        bpy.data.objects.remove(obj)
    for m in ms:
        if not getattr(m, "carve", False):
            side = leg_side(m.bones)
            shape_sdf(m, legs[side] if side else body)
    # The carved shapes (eye orbits) last, so nothing fills them again.
    for m in ms:
        if getattr(m, "carve", False):
            shape_sdf(m, body)

    pieces = [mesh_sdf(body, i0, "CatBody", 0.0)]
    pieces += [mesh_sdf(d, i0, f"Cat_{side}", float(PIECES.index(side))) for side, d in sorted(legs.items())]
    del body, legs
    bpy.ops.object.select_all(action="DESELECT")
    for piece in pieces:
        piece.select_set(True)
    obj = pieces[0]
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.join()
    # The grid's mesh is much denser than the skinning needs; collapse it to about TRIANGLES.
    decimate = obj.modifiers.new("Decimate", "DECIMATE")
    decimate.ratio = min(1.0, TRIANGLES / (2 * len(obj.data.polygons)))
    bpy.ops.object.modifier_apply(modifier="Decimate")
    # Collapsing leaves long slivers along the tubes, which any small difference in weight across them
    # turns over; turning each edge to the shorter diagonal of its two triangles (Beautify) undoes them.
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.beautify_fill(angle_limit=math.pi)
    bpy.ops.object.mode_set(mode="OBJECT")
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def paint(obj, ms):
    """Ginger above, cream under the belly, chin and down the inside of the legs and on the whisker pads;
    a pink nose leather and pink inside the ears."""
    mesh = obj.data
    attr = mesh.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
    mesh.color_attributes.active_color = attr
    shapes = {m.name: m for m in ms}
    ears = [m for m in ms if isinstance(m, Ear)]
    for i, v in enumerate(mesh.vertices):
        down = max(0.0, -v.normal.z)
        t = min(1.0, max(0.0, (down - 0.35) / 0.4))
        game = Vector((v.co.x, v.co.z, -v.co.y))
        if min(shapes[n].gap(game) for n in ("pad_l", "pad_r", "chin")) < 1.15:
            t = 1.0
        col = tuple(a + (b - a) * t for a, b in zip(GINGER, CREAM))
        if shapes["leather"].gap(game) < 1.1:
            col = NOSE_PINK
        normal = Vector((v.normal.x, v.normal.z, -v.normal.y))
        for ear in ears:
            if ear.gap(game) < 1.15 and normal.dot(ear.facing) > 0.3:
                s, tt, _ = ear.local(game.x, game.y, game.z)
                # The rim and the tip keep their fur.
                if 0.05 * ear.tall < tt < 0.8 * ear.tall and abs(s) < ear.wide * 0.42 * (1 - tt / ear.tall):
                    col = EAR_PINK
        attr.data[i].color = col
    mat = bpy.data.materials.new("Fur")
    mesh.materials.append(mat)


def bind(obj, rig):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_NAME")


def segment_distance(p, a, b):
    """Distance from `p` to segment `a`-`b`, and how far along it the nearest point is (0..1)."""
    ab = b - a
    t = 0.0 if ab.length_squared < 1e-12 else max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - a.lerp(b, t)).length, t


# The span over which the nape's skin blends from neck_2 into head, behind the occiput, m.
NAPE_BLEND = 0.02


# Under the skull's axis the line between neck and head slopes forward by this much per metre down, so
# the throat stays the neck's and the head's skin ends under the jaw.
THROAT_SLOPE = 0.0
# Over the skull's axis it slopes back by this much per metre up: the occiput overhangs the nape, so the
# head's skin reaches furthest back at the top of the neck.
OCCIPUT_SLOPE = 0.5



def nape_share(p, nape):
    """How much of the skin at game point `p` the head (rather than neck_2) carries, from its place
    along the head."""
    at, axis = nape
    up = Vector((1, 0, 0)).cross(axis)
    h = (p - at).dot(up)
    s = (p - at).dot(axis) + THROAT_SLOPE * min(0.0, h) + OCCIPUT_SLOPE * max(0.0, h)
    return max(0.0, min(1.0, (s + NAPE_BLEND) / NAPE_BLEND))


# How sharply a vertex's skin passes from one region to the next (`compute_weights`), in the gap's units
# (radii): its share in a region falls by e for each REGION_SOFT it lies further out of it than out of
# the nearest one.
REGION_SOFT = 0.35
# How a region's skin passes from one bone to the next (`compute_weights`). Along a bone, a joint's two
# bones share the skin within JOINT_BLEND of the shorter one's length either side of it, as the built-in body's
# tubes do (`cat::mesh`); that spreads each joint's bend along the limb, however deep a crease lies. A
# vertex's share in each bone's view falls by e for each BONE_REACH (m) it lies further from that bone
# than from the nearest, so it passes from one view to the next smoothly.
JOINT_BLEND = 0.5
BONE_REACH = 0.008
# A limb piece's skin follows its chain (`LIMB_CHAINS`) as the built-in body's limb tubes do (`cat::mesh`,
# `chain_weights`): its bone, shared with its neighbour within LEG_BLEND of each bone's length from their
# joint, a half at it.
LEG_BLEND = 0.35
# The trunk's skin along the spine likewise (`spine_weights`), over half each vertebra so the weights run
# straight from one bone's middle to the next: the belly lies deep under bones a few centimetres long.
SPINE_BLEND = 0.5


def compute_weights(obj, nodes, edges, ms, nape, joints, children):
    """Each vertex's bone weights, computed from where it lies and smooth by construction. Bone heat
    spreads each bone over whatever skin is nearest, so the thigh takes the flank and the tail root the
    rump, and it fails outright on the leg tubes inside the trunk.

    The legs, the paws and the rest are separate pieces (`build_body`, the "piece" attribute). A leg's or
    paw's skin goes to its own chain's bones alone (`LIMB_CHAINS`). On the rest, every skin-graph edge and muscle (`muscles`) is a region with the bones that may weigh on its skin.
    A vertex's share in each region falls off with how much further out of it it lies than out of the
    nearest (REGION_SOFT), so the skin passes from one region to the next over a ramp, not a step.
    Within a region the vertex's weight goes to the region's bones along the chain (JOINT_BLEND), each
    bone's view counted by how much further the vertex lies from it than from the nearest (BONE_REACH), with the nape's own ramp (`nape_share`)."""
    index = {g.name: g for g in obj.vertex_groups}
    pieces = [0.0] * len(obj.data.vertices)
    obj.data.attributes["piece"].data.foreach_get("value", pieces)
    segments = []
    for a, b, bones in edges:
        (pa, (ra, _)), (pb, (rb, _)) = nodes[a], nodes[b]
        segments.append((game_to_blender(pa), game_to_blender(pb), ra * SHRINK, rb * SHRINK, bones))

    parent = {kid: p for p, kids in children.items() for kid in kids}

    def main_child(name):
        kids = children.get(name, [])
        return MAIN_CHILD.get(name, kids[0] if len(kids) == 1 else None)

    def bone_segment(name):
        return joints[name], joints[main_child(name) or name]

    def joint_share(a, b, p):
        """The share of parent bone `a` (the rest is child `b`'s) at game point `p`, by its side of the
        plane bisecting the two at their joint: a half on the plane, all of one past JOINT_BLEND of
        the shorter's length, so a bone's two joints' ramps meet at most at its middle. Both bones' views of the joint agree, however deep a crease lies."""
        for n in (a, b):
            if n not in seg:
                seg[n] = bone_segment(n)
        (ha, ta), (hb, tb) = seg[a], seg[b]
        da, db = ta - ha, tb - hb
        if da.length < 1e-6 or db.length < 1e-6:
            return 0.5
        normal = da.normalized() + db.normalized()
        if normal.length < 1e-6:
            normal = db.normalized()
        reach = JOINT_BLEND * min(da.length, db.length)
        side = (p - hb).dot(normal.normalized())
        return max(0.0, min(1.0, 0.5 - side / (2 * reach)))

    seg = {}
    # The trunk's bones from the hip joint to the neck's root, and the neck's from the chest to the head.
    spines = [["pelvis"] + SPINE + ["neck_1"], ["chest", "neck_1", "neck_2", "head", "nose"]]

    def spine_weights(game, line):
        """The weights at `game` by its station along the straight line from the first joint of `line`
        to its last: the bone whose span holds it, shared with its neighbour within SPINE_BLEND of the
        span from their joint, a half at it. The spine bends more tightly than the belly lies deep, so
        joint planes or the nearest bone would cross under it; a straight line's stations never do."""
        axis = (joints[line[-1]] - joints[line[0]]).normalized()
        stations = [(joints[n] - joints[line[0]]).dot(axis) for n in line]
        spine = line[:-1]
        x = (game - joints[line[0]]).dot(axis)
        i = 0
        while i < len(spine) - 1 and x >= stations[i + 1]:
            i += 1
        lo, hi = stations[i], stations[i + 1]
        t = (x - lo) / (hi - lo)
        w = {}
        if i > 0 and t < SPINE_BLEND:
            w[spine[i - 1]] = 0.5 * (1.0 - max(t, 0.0) / SPINE_BLEND)
        if i < len(spine) - 1 and t > 1.0 - SPINE_BLEND:
            w[spine[i + 1]] = 0.5 * (1.0 - (1.0 - t) / SPINE_BLEND)
        w[spine[i]] = 1.0 - sum(w.values())
        return w

    axial = set(spines[0][:-1] + spines[1][:-2])

    def axial_weights(game):
        """The trunk's and neck's weights at `game` (`spine_weights`): along the trunk's line behind the
        chest, along the neck's past it, and passing from one to the other along the chest."""
        axis = (joints["neck_1"] - joints["pelvis"]).normalized()
        span = (joints["neck_1"] - joints["chest"]).dot(axis)
        u = max(0.0, min(1.0, (game - joints["chest"]).dot(axis) / span))
        w = {}
        for line, share in ((spines[0], 1.0 - u), (spines[1], u)):
            if share > 0.0:
                for n, x in spine_weights(game, line).items():
                    w[n] = w.get(n, 0.0) + share * x
        return w

    def bone_weights(bones, game):
        if bones == "nape" or set(bones) <= axial:
            # The back, belly and neck: by station along the spine, the same all round it, so skin that
            # two regions share does not pull two ways (`axial_weights`).
            return axial_weights(game)
        d = {}
        for n in bones:
            if n not in seg:
                seg[n] = bone_segment(n)
            d[n] = segment_distance(game, *seg[n])
        near = min(x for x, _ in d.values())
        w = {}
        for n, (x, t) in d.items():
            share = math.exp(-(x - near) / BONE_REACH)
            if share < 1e-3:
                continue
            local = {n: 1.0}
            up = parent.get(n)
            if up in bones:
                local[up] = joint_share(up, n, game)
            down = main_child(n)
            if down in bones and (seg[n][1] - seg[n][0]).length > 1e-6:
                local[down] = 1.0 - joint_share(n, down, game)
            local[n] = max(0.0, 1.0 - sum(x for k, x in local.items() if k != n))
            for k, x in local.items():
                w[k] = w.get(k, 0.0) + share * x
        total = sum(w.values())
        kept = {n: x / total for n, x in w.items()}
        # The head's skin passes to the neck's as the neck's own does (`axial_weights`).
        line = axial_weights(game) if "head" in bones else {}
        if (t := line.get("head", 1.0)) < 1.0:
            kept = {n: x * t for n, x in kept.items()}
            for n, x in line.items():
                if n != "head":
                    kept[n] = kept.get(n, 0.0) + x
        return kept

    def chain_weights(game, piece):
        """A limb piece's weights at `game` along the nearer of its chains (`LIMB_CHAINS`, `plane_weights`)."""
        best = None
        sided = piece not in LIMB_CHAINS
        for start, end, names in LIMB_CHAINS[piece[:-2] if sided else piece]:
            chain = [n + piece[-1] if sided else n for n in names]
            first, last = (0 if start else 1), (len(chain) - 1 if end else len(chain) - 2)
            pts = [joints[n] for n in chain] + [joints[main_child(chain[-1]) or chain[-1]]]
            d = min(segment_distance(game, pts[k], pts[k + 1])[0] for k in range(first, last + 1))
            if best is None or d < best[0]:
                best = (d, first, last, chain, pts)
        return plane_weights(game, *best[1:])

    def plane_weights(game, first, last, chain, pts):
        """The weights at `game` along `chain` (its bones `first` to `last` weighing, its joints `pts`): the
        bone between the two joint planes it lies between, each plane bisecting its two bones, shared across
        it within LEG_BLEND of the bone on each side. As the built-in body's rings, by plane rather than
        nearest segment, so the weights stay continuous on the inside of a bent joint and the same all
        round the chain."""
        planes = []
        for k in range(first, last):
            da, db = pts[k + 1] - pts[k], pts[k + 2] - pts[k + 1]
            # An end bone may have no length (a toe tip): then the plane is square to the other bone.
            live = [x for x in (da, db) if x.length > 1e-6]
            normal = sum((x.normalized() for x in live), Vector()).normalized()
            ends = [LEG_BLEND * (x.length if x.length > 1e-6 else live[0].length) for x in (da, db)]
            planes.append(((game - pts[k + 1]).dot(normal), *ends))
        i = first
        while i < last and planes[i - first][0] > 0:
            i += 1
        w = {}
        if i > first:
            at, _, reach = planes[i - 1 - first]
            w[chain[i - 1]] = max(0.0, min(0.5, 0.5 - at / (2 * reach)))
        if i < last:
            at, reach, _ = planes[i - first]
            w[chain[i + 1]] = max(0.0, min(0.5, 0.5 + at / (2 * reach)))
        w[chain[i]] = 1.0 - sum(w.values())
        return w

    for v in obj.data.vertices:
        p = v.co
        game = Vector((p.x, p.z, -p.y))
        piece = PIECES[round(pieces[v.index])]
        if piece != "trunk":
            # A leg's or paw's piece: its own chain's bones, so no region's border cuts them.
            for n, w in chain_weights(game, piece).items():
                if w > 1e-5:
                    index[n].add([v.index], w, "REPLACE")
            continue
        gaps = []
        for a, b, ra, rb, bones in segments:
            d, t = segment_distance(p, a, b)
            # Relative to the radius, so a thick part (the trunk) keeps the skin round a thin one's root.
            gaps.append((d / (ra + (rb - ra) * t), bones))
        for m in ms:
            if not getattr(m, "carve", False):
                gaps.append((m.gap(game), m.bones))
        # The rest keeps to its own regions, apart from the limbs' and the tail's (`build_body`).
        gaps = [
            (g, bones)
            for g, bones in gaps
            if leg_side(bones) is None and (bones == "nape" or not any(b.startswith("tail_") for b in bones))
        ]
        nearest = min(g for g, _ in gaps)
        acc = {}
        for g, bones in gaps:
            share = math.exp(-(g - nearest) / REGION_SOFT)
            if share < 1e-3:
                continue
            for n, w in bone_weights(bones, game).items():
                acc[n] = acc.get(n, 0.0) + share * w
        total = sum(acc.values())
        for n, w in acc.items():
            if w / total > 1e-5:
                index[n].add([v.index], w / total, "REPLACE")
    print(f"cat_body: computed the weights of {len(obj.data.vertices)} vertices")


def limit_influences(obj, limit=4):
    """Keeps at most `limit` bones per vertex (glTF skins carry four) without a step: every weight
    loses the vertex's (limit + 1)th largest, so a bone fades to nothing as it drops out of the top
    `limit` instead of being cut while still large, which would tear the edges between a vertex that
    keeps it and one that does not. Then each vertex's weights are renormalised."""
    groups = obj.vertex_groups
    for v in obj.data.vertices:
        ws = sorted(((g.weight, g.group) for g in v.groups if g.weight > 0.0), reverse=True)
        floor = ws[limit][0] if len(ws) > limit else 0.0
        kept = [(w - floor, i) for w, i in ws[:limit] if w - floor > 1e-5]
        total = sum(w for w, _ in kept)
        for _, i in ws:
            groups[i].remove([v.index])
        for w, i in kept:
            groups[i].add([v.index], w / total, "REPLACE")


def main():
    if bpy.app.version != BLENDER_VERSION and os.environ.get("CAT_BODY_ANY_BLENDER") != "1":
        sys.exit(f"cat_body: built with Blender {BLENDER_VERSION}, this is {bpy.app.version}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bones, joints, reference = load()
    rig = build_armature(bones, joints)
    nodes, edges, nape = skin_graph(joints, reference)
    ms = muscles(joints, reference) + head_shapes(joints, reference)
    obj = build_body(nodes, edges, ms)
    paint(obj, ms)
    bind(obj, rig)
    children = {}
    for b in bones:
        children.setdefault(b["parent"], []).append(b["name"])
    compute_weights(obj, nodes, edges, ms, nape, joints, children)
    limit_influences(obj)
    add_eyes(obj, joints, reference)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=OUT,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_all_influences=False,
        export_def_bones=False,
        export_vertex_color="ACTIVE",
        export_animations=False,
        export_morph=False,
        export_materials="NONE",
        export_extras=False,
    )
    tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    print(f"cat_body: wrote {OUT}: {len(obj.data.vertices)} vertices, {tris} triangles")


main()
