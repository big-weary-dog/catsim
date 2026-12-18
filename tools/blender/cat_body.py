"""Builds the cat body glb headless: `blender -b --factory-startup --python tools/blender/cat_body.py`.

Run it through `tools/blender/build.sh`, which first rewrites `assets/cat/skeleton.json` from the game's
`BONES`. This script:

1. builds an armature from `assets/cat/skeleton.json`, one Blender bone per game bone with the same name,
   its head at the game joint and its tail at its main child's joint;
2. builds skin-modifier parts along the skeleton (a trunk line under the spine, the neck, the head, the
   tail, four legs and two ears), each node's radius sized from `assets/reference/cat-reference.json`
   (`body`, `body_shape.measures`), smoothed with subdivision, and ellipsoid muscles (`muscles`) over
   them; each part and muscle becomes a signed-distance field, and the fields are joined by a smooth
   union (`build_body`) into one closed surface, meshed, smoothed and decimated;
3. parents the body to the armature with automatic (bone heat) weights;
4. paints a plain ginger coat with a cream belly into a colour attribute (the tabby texture is later work);
5. exports `assets/cat/cat.glb`: +Y up, so its vertices are in the game's `Cat` root space at rest.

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
VOXEL = 0.0025
SMOOTH_FACTOR = 0.5
SMOOTH_ITERATIONS = 4
TRIANGLES = 16000
# The back of the cranium stands this share of the dome over the skull's axis.
OCCIPUT_UP = 1.0
# The back of the cranium's half width over the head width: narrower than the cheeks ahead of it.
OCCIPUT_WIDE = 0.44
# The neck's root lies this far below the spine at the last thoracic joint, inside the chest, m.
NECK_ROOT_DOWN = 0.02
# The chest's half depth over the reference chest depth: the brisket and throat (`muscles`) deepen its
# front.
CHEST_DEEP = 0.46
# The waist's half width over the reference waist width: narrower than the haunch muscles and ribs.
WAIST_IN = 0.55
# The tail's root node sits this far below its first joint, so the croup slopes into the tail, m.
TAIL_ROOT_DOWN = 0.004
# Ear bases sit this far ahead of the ear joints, m.
EAR_AHEAD = 0.004
# Ear bases sit at this share of the ear joints' distance from the midline.
EAR_IN = 0.72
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
    `bones` are the only bones that may weigh on the skin nearest that edge (see `limit_weights`).

    The trunk, the tail, the neck and head, each leg and each ear are chains of their own that start
    inside the body: the skin modifier folds the skin where a branch leaves a node, so `build_body`
    unites the parts with a smooth union of their distance fields instead."""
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
        (Vector((0, j["lumbar_1"].y, j["pelvis"].z)), haunch_w * 0.5, waist_depth * 0.85, 0.012),
        (lerp("lumbar_1", "lumbar_2", 0.5), waist_w * WAIST_IN, waist_depth * 0.51, 0.014),
        (j["thoracolumbar"], waist_w * WAIST_IN, waist_depth * 0.57, 0.012),
        (j["thoracic_2"], chest_w * 0.5, chest_depth * CHEST_DEEP, 0.014),
        (j["thoracic_4"], chest_w * 0.5, chest_depth * CHEST_DEEP, 0.009),
        (j["chest"], chest_w * 0.46, chest_depth * 0.46, 0.006),
    ]:
        trunk.append(node(down(p, half_d - over), half_w, half_d))
    chain(trunk, trunk_bones)
    chest_node = trunk[-1]

    # Neck and head: a part of their own from inside the chest, blended into the shoulders
    # (`build_body`).
    head_w = shape(reference, "head_width_over_chest_width") * chest_w
    neck_w = shape(reference, "neck_width_over_head_width") * head_w
    head_axis = (j["nose"] - j["head"]).normalized()
    skull = (j["nose"] - j["head"]).length
    # The head's up: the cranium domes above the skull's axis.
    head_up = Vector((1, 0, 0)).cross(head_axis)
    dome = 0.018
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
    occiput = 0.006
    nape = (j["head"] - head_axis * occiput, head_axis)
    chain([neck[-1], len(nodes)], "nape")
    head = chain(
        [
            node(
                j["head"] + head_axis * skull * 0.05 + head_up * dome * OCCIPUT_UP,
                head_w * OCCIPUT_WIDE,
                head_w * 0.5,
            ),
            node(j["head"] + head_axis * skull * 0.3 + head_up * dome, head_w * 0.46, head_w * 0.44),
            node(j["head"] + head_axis * skull * 0.7, head_w * 0.27, head_w * 0.5),
            node(j["nose"] + Vector((0, -0.01, 0)), head_w * 0.16, head_w * 0.16),
        ],
        ["head", "nose", "jaw"],
    )

    # Ears: flat, rising from inside the crown.
    for side in ("l", "r"):
        # Set in from the joint: the pinna's base wraps the crown.
        base = j[f"ear_{side}"] * Vector((EAR_IN, 1, 1)) + Vector((0, 0, -EAR_AHEAD))
        up = Vector((0, 1, 0))
        chain(
            [
                node(base - up * 0.008, 0.012, 0.004),
                node(base, 0.014, 0.004),
                node(base + up * 0.03 + Vector((0, 0, 0.004)), 0.003, 0.002),
            ],
            [f"ear_{side}"],
        )

    # Tail: tapering from the base to the tip.
    tail_base = shape(reference, "tail_base_diameter_m") / 2 * 1.4
    tail_tip = shape(reference, "tail_tip_diameter_m") / 2
    last = j["tail_tip"] - j["tail_8"]
    ids = [node(j["tail_1"] + Vector((0, -TAIL_ROOT_DOWN, -0.015)), tail_base)]
    for i, name in enumerate(TAIL):
        r = tail_base + (tail_tip - tail_base) * i / (len(TAIL) - 1)
        ids.append(node(j[name], r))
    ids.append(node(j["tail_tip"] + last * 0.6, tail_tip * 0.6))
    # The tail's root blends into the rump: both bones may weigh on it.
    chain(ids[:2], ["pelvis", "tail_1"])
    chain(ids[1:], TAIL)

    # Legs: girths at the stations `analysis::shape` measures.
    def g(m):
        return shape(reference, m) / 2

    for side in ("l", "r"):
        s = lambda n: f"{n}_{side}"  # noqa: E731
        fore = [s(n) for n in ("scapula", "humerus", "radius", "front_paw", "front_toes", "front_toe_tip")]
        # The shoulder blade's skin blends into the withers and chest.
        blade = chain(
            [
                node(lerp(s("scapula"), s("humerus"), 0.25), g("humerus_girth_top_m") * 0.9),
                node(lerp(s("scapula"), s("humerus"), 0.6), g("humerus_girth_top_m") * 1.1),
            ],
            [s("scapula"), "thoracic_4", "chest"],
        )
        chain(
            [
                blade[1],
                node(lerp(s("humerus"), s("radius"), 0.15), g("humerus_girth_top_m")),
                node(lerp(s("humerus"), s("radius"), 0.85), g("humerus_girth_bottom_m") * 0.9),
                node(lerp(s("radius"), s("front_paw"), 0.15), g("radius_girth_top_m")),
                node(lerp(s("radius"), s("front_paw"), 0.85), g("radius_girth_bottom_m")),
                node(lerp(s("front_paw"), s("front_toes"), 0.15), g("metacarpus_girth_top_m")),
                node(lerp(s("front_paw"), s("front_toes"), 0.6), g("metacarpus_girth_bottom_m")),
                node(
                    lerp(s("front_toes"), s("front_toe_tip"), 0.3) + Vector((0, 0.002, 0)),
                    shape(reference, "fore_paw_width_m") / 2,
                    shape(reference, "fore_paw_height_m") / 2,
                ),
                node(j[s("front_toe_tip")] + Vector((0, 0.006, 0)), 0.009, 0.006),
            ],
            fore,
        )
        hind = [s(n) for n in ("femur", "tibia", "tarsus", "hind_paw", "hind_toes")]
        chain(
            [
                node(j[s("femur")] * Vector((THIGH_IN, 1, 1)), g("femur_girth_top_m") * 0.5),
                node(lerp(s("femur"), s("tibia"), 0.15) * Vector((THIGH_IN, 1, 1)), g("femur_girth_top_m") * 1.3),
                node(lerp(s("femur"), s("tibia"), 0.85), g("femur_girth_bottom_m")),
                node(lerp(s("tibia"), s("tarsus"), 0.15), g("tibia_girth_top_m")),
                node(lerp(s("tibia"), s("tarsus"), 0.85), g("tibia_girth_bottom_m")),
                node(lerp(s("tarsus"), s("hind_paw"), 0.15), g("metatarsus_girth_top_m")),
                node(lerp(s("tarsus"), s("hind_paw"), 0.6), g("metatarsus_girth_bottom_m")),
                node(
                    lerp(s("hind_paw"), s("hind_toes"), 0.4) + Vector((0, 0.002, 0)),
                    shape(reference, "hind_paw_width_m") / 2,
                    shape(reference, "hind_paw_height_m") / 2,
                ),
                node(j[s("hind_toes")] + Vector((0, 0.006, 0)), 0.008, 0.006),
            ],
            hind,
        )
    return nodes, edges, nape


class Muscle:
    """An ellipsoid of muscle laid over the skin graph's tubes, in game space: its centre, its unit axes
    (along the bone, front-back across it, out to the side) and its radii on them, and the bones that
    may weigh on the skin it raises."""

    def __init__(self, name, centre, along, radii, bones, blend=None):
        self.name = name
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
                (d.length * 0.5, g("humerus_girth_top_m") * 0.8, g("humerus_girth_top_m") * 0.24),
                [s("scapula"), s("humerus"), "thoracic_4", "chest"],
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
        # Thigh: a teardrop from the croup to the stifle. Its broad top (the gluteals and the top of the
        # biceps femoris) blends into the flank and croup; its narrow foot runs to the stifle, its back
        # edge the hamstrings' curve.
        a, b, d = bone(s("femur"), s("tibia"))
        out.append(
            Muscle(
                s("haunch"),
                a + Vector((0, -HAUNCH_DOWN, 0)) + lateral * THIGH_OUT,
                d,
                (g("femur_girth_top_m") * 1.4, g("femur_girth_top_m") * 1.35, g("femur_girth_top_m") * 0.75),
                [s("femur"), "pelvis"],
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
    head_w = shape(reference, "head_width_over_chest_width") * shape(reference, "chest_width_over_chest_depth")
    head_w *= shape(reference, "chest_depth_over_withers_height") * body(reference, "withers_height_m")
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
TRICEPS_BACK = 0.55
HAUNCH_DOWN = 0.012
THIGH_OUT = 0.0
NAPE_AT = 0.7
NAPE_UP = 0.02
WITHERS_UP = 0.012
NAPE_DEPTH = 0.026
BRISKET_DOWN = 0.006
BRISKET_AHEAD = 0.016
THROAT_DEPTH = 0.02
# How far each part's skin blends into the rest (the smooth minimum's reach, `smooth_union`), m: a leg
# into the trunk, the neck into the shoulders, the tail into the rump, an ear into the crown, and a
# muscle into what lies under it.
BLEND = {"neck": 0.02, "leg": 0.012, "tail": 0.008, "ear": 0.002, "trunk": 0.0}
MUSCLE_BLEND = 0.012
# The signed-distance grid's band either side of the skin, in voxels: wider than any blend.
BAND_VOXELS = 12


def part_kind(names):
    """A skin-graph part's kind, from the bones of all its edges."""
    # The tail's root edge also names the pelvis, so the tail is told apart first.
    if "tail_" in names:
        return "tail"
    if "pelvis" in names:
        return "trunk"
    if "ear_" in names:
        return "ear"
    if any(k in names for k in ("radius_", "tibia_", "scapula_")):
        return "leg"
    return "neck"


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
    """Polynomial smooth minimum of two signed distances: their union with a fillet `k` wide."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def build_body(nodes, edges, ms):
    """The skin: each skin-graph part and each muscle as a signed distance on a VOXEL grid, united by
    `smooth_union` so every junction is filleted rather than creased, meshed at the zero level, smoothed
    and decimated to about TRIANGLES."""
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
        c = game_to_blender(m.centre)
        r = max(m.radii)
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

    # Voxel centres in Blender space, for the muscles' analytic distances.
    axes = [(np.arange(n) + a) * VOXEL for n, a in zip(shape, i0)]
    px, py, pz = np.meshgrid(*axes, indexing="ij")

    def muscle_sdf(m):
        c = game_to_blender(m.centre)
        q = [px - c.x, py - c.y, pz - c.z]
        k0 = np.zeros(shape, dtype=np.float32)
        k1 = np.zeros(shape, dtype=np.float32)
        for ax, r in zip(m.axes, m.radii):
            a = game_to_blender(ax)
            d = q[0] * a.x + q[1] * a.y + q[2] * a.z
            k0 += (d / r) ** 2
            k1 += (d / (r * r)) ** 2
        k0, k1 = np.sqrt(k0), np.sqrt(k1)
        # Inigo Quilez's ellipsoid bound: exact on the surface, close near it.
        return (k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)).astype(np.float32)

    parts.sort(key=lambda p: p[1] != "trunk")
    sdf = None
    for obj, kind in parts:
        d = part_sdf(obj)
        sdf = d if sdf is None else smooth_union(sdf, d, BLEND[kind])
        bpy.data.objects.remove(obj)
    for m in ms:
        sdf = smooth_union(sdf, muscle_sdf(m), m.blend)

    # Mesh the zero level: Volume to Mesh takes the inside as above its threshold, so the grid holds the
    # negated distance.
    grid = openvdb.FloatGrid(float(BAND_VOXELS * VOXEL) * -1.0)
    grid.copyFromArray((-sdf).astype(np.float32), ijk=tuple(i0), tolerance=0.0)
    grid.transform = transform
    grid.name = "density"
    path = os.path.join(bpy.app.tempdir or "/tmp", "cat_body.vdb")
    openvdb.write(path, grids=[grid])
    volume = bpy.data.volumes.new("CatVolume")
    volume.filepath = path
    vol_obj = bpy.data.objects.new("CatVolume", volume)
    bpy.context.scene.collection.objects.link(vol_obj)
    mesh = bpy.data.meshes.new("CatBody")
    obj = bpy.data.objects.new("CatBody", mesh)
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
    # The grid's mesh is much denser than the skinning needs; collapse it to about TRIANGLES.
    decimate = obj.modifiers.new("Decimate", "DECIMATE")
    decimate.ratio = min(1.0, TRIANGLES / (2 * len(obj.data.polygons)))
    bpy.ops.object.modifier_apply(modifier="Decimate")
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def paint(obj):
    """Ginger above, cream under the belly, chin and down the inside of the legs."""
    mesh = obj.data
    attr = mesh.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
    mesh.color_attributes.active_color = attr
    for i, v in enumerate(mesh.vertices):
        down = max(0.0, -v.normal.z)
        t = min(1.0, max(0.0, (down - 0.35) / 0.4))
        attr.data[i].color = tuple(a + (b - a) * t for a, b in zip(GINGER, CREAM))
    mat = bpy.data.materials.new("Fur")
    mesh.materials.append(mat)


def bind(obj, rig):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")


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


# The span below the hip joint over which the thigh's skin passes from the pelvis to the femur, m.
HIP_BLEND = 0.012


def nape_share(p, nape):
    """How much of the skin at game point `p` the head (rather than neck_2) carries, from its place
    along the head."""
    at, axis = nape
    up = Vector((1, 0, 0)).cross(axis)
    h = (p - at).dot(up)
    s = (p - at).dot(axis) + THROAT_SLOPE * min(0.0, h) + OCCIPUT_SLOPE * max(0.0, h)
    return max(0.0, min(1.0, (s + NAPE_BLEND) / NAPE_BLEND))


def limit_weights(obj, nodes, edges, ms, nape, joints, children):
    """Bone heat spreads each bone over whatever skin is nearest, so the thigh takes the flank and the
    tail root the rump. Each vertex keeps only the bones of the skin-graph edge or muscle (`muscles`)
    whose surface it is nearest (`skin_graph`), renormalised; one with none of them left goes to the
    nearest allowed bone."""
    groups = {g.name: g for g in obj.vertex_groups}
    index_name = {g.index: g.name for g in obj.vertex_groups}
    segments = []
    for a, b, bones in edges:
        (pa, (ra, _)), (pb, (rb, _)) = nodes[a], nodes[b]
        segments.append((game_to_blender(pa), game_to_blender(pb), ra * SHRINK, rb * SHRINK, bones))

    def bone_segment(name):
        head = joints[name]
        kids = children.get(name, [])
        tail = joints[MAIN_CHILD.get(name, kids[0] if len(kids) == 1 else name)]
        return game_to_blender(head), game_to_blender(tail)

    moved = 0
    for v in obj.data.vertices:
        p = v.co
        best = None
        for a, b, ra, rb, bones in segments:
            d, t = segment_distance(p, a, b)
            # Relative to the radius, so a thick part (the trunk) keeps the skin round a thin one's root.
            gap = d / (ra + (rb - ra) * t)
            if best is None or gap < best[0]:
                best = (gap, bones)
        game = Vector((p.x, p.z, -p.y))
        for m in ms:
            gap = m.gap(game)
            if gap < best[0]:
                best = (gap, m.bones)
        allowed = best[1]
        weights = {index_name[g.group]: g.weight for g in v.groups}
        if allowed == "nape":
            t = nape_share(game, nape)
            kept = {n: w for n, w in (("head", t), ("neck_2", 1.0 - t)) if w > 0.0}
            allowed = list(kept)
        else:
            kept = {n: w for n, w in weights.items() if n in allowed and w > 1e-4}
            if "head" in allowed and kept and (t := nape_share(game, nape)) < 1.0:
                total = sum(kept.values())
                kept = {n: w / total * t for n, w in kept.items()}
                kept["neck_2"] = 1.0 - t
                kept = {n: w for n, w in kept.items() if w > 0.0}
        hip = next((joints[n].y for n in ("femur_l", "femur_r") if n in allowed), None)
        if hip is not None and kept:
            # The croup's skin, over the hip joint, rides the pelvis; the thigh's takes over below it.
            t = max(0.0, min(1.0, (hip - game.y) / HIP_BLEND))
            total = sum(kept.values())
            kept = {n: w / total * t for n, w in kept.items()}
            kept["pelvis"] = 1.0 - t
            kept = {n: w for n, w in kept.items() if w > 0.0}
        if not kept:
            near = min(allowed, key=lambda n: segment_distance(p, *bone_segment(n))[0])
            kept = {near: 1.0}
        total = sum(kept.values())
        if set(kept) != {n for n, w in weights.items() if w > 1e-4}:
            moved += 1
        for name in weights:
            groups[name].remove([v.index])
        for name, w in kept.items():
            groups[name].add([v.index], w / total, "REPLACE")
    print(f"cat_body: limited the weights of {moved} of {len(obj.data.vertices)} vertices to their region")


# Smoothing passes over the limited weights: a region's edge is a hard step from one bone to the next,
# which tears the skin there as soon as the two bones move apart.
WEIGHT_SMOOTH_REPEAT = 4
WEIGHT_SMOOTH_FACTOR = 0.5


def blended(obj):
    return sum(1 for v in obj.data.vertices if sum(1 for g in v.groups if g.weight > 0.01) > 1)


def smooth_weights(obj):
    print(f"cat_body: before smoothing {blended(obj)} vertices blend bones")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_smooth(
        group_select_mode="ALL", factor=WEIGHT_SMOOTH_FACTOR, repeat=WEIGHT_SMOOTH_REPEAT
    )
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"cat_body: after smoothing {blended(obj)} vertices blend bones")


def main():
    if bpy.app.version != BLENDER_VERSION and os.environ.get("CAT_BODY_ANY_BLENDER") != "1":
        sys.exit(f"cat_body: built with Blender {BLENDER_VERSION}, this is {bpy.app.version}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bones, joints, reference = load()
    rig = build_armature(bones, joints)
    nodes, edges, nape = skin_graph(joints, reference)
    ms = muscles(joints, reference)
    obj = build_body(nodes, edges, ms)
    paint(obj)
    bind(obj, rig)
    children = {}
    for b in bones:
        children.setdefault(b["parent"], []).append(b["name"])
    limit_weights(obj, nodes, edges, ms, nape, joints, children)
    smooth_weights(obj)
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
