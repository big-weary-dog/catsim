"""Builds the cat body glb headless: `blender -b --factory-startup --python tools/blender/cat_body.py`.

Run it through `tools/blender/build.sh`, which first rewrites `assets/cat/skeleton.json` from the game's
`BONES`. This script:

1. builds an armature from `assets/cat/skeleton.json`, one Blender bone per game bone with the same name,
   its head at the game joint and its tail at its main child's joint;
2. builds a skin-modifier body along the skeleton (a trunk line under the spine, the neck and head, the
   tail, four legs and two ears), each node's radius sized from `assets/reference/cat-reference.json`
   (`body`, `body_shape.measures`), then smooths it with subdivision;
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
from mathutils import Vector

# The Blender this glb was built with. Another version may build a different mesh or weights: it
# refuses to run unless CAT_BODY_ANY_BLENDER=1.
BLENDER_VERSION = (5, 0, 1)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SKELETON = os.path.join(ROOT, "assets", "cat", "skeleton.json")
REFERENCE = os.path.join(ROOT, "assets", "reference", "cat-reference.json")
OUT = os.path.join(ROOT, "assets", "cat", "cat.glb")

# Subdivision levels on the skin hull; Catmull-Clark pulls the hull in, which SHRINK undoes. The parts
# are then united by a voxel remesh (VOXEL m) and smoothed where they meet.
SUBDIV = 2
SHRINK = 1.18
VOXEL = 0.0025
SMOOTH_FACTOR = 0.5
SMOOTH_ITERATIONS = 4
TRIANGLES = 16000
# Ear bases sit at this share of the ear joints' distance from the midline.
EAR_IN = 0.8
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

    The trunk, neck, head and tail are one chain. The legs and ears are chains of their own that start
    inside the body: the skin modifier folds the skin where a branch leaves a node, so `build_body`
    unites the parts with a voxel remesh instead."""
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
        (lerp("lumbar_1", "lumbar_2", 0.5), waist_w * 0.58, waist_depth * 0.5, 0.014),
        (j["thoracolumbar"], waist_w * 0.6, waist_depth * 0.56, 0.012),
        (j["thoracic_2"], chest_w * 0.5, chest_depth * 0.5, 0.014),
        (j["thoracic_4"], chest_w * 0.5, chest_depth * 0.5, 0.012),
        (j["chest"], chest_w * 0.46, chest_depth * 0.46, 0.006),
    ]:
        trunk.append(node(down(p, half_d - over), half_w, half_d))
    chain(trunk, trunk_bones)
    chest_node = trunk[-1]

    # Neck and head.
    head_w = shape(reference, "head_width_over_chest_width") * chest_w
    neck_w = shape(reference, "neck_width_over_head_width") * head_w
    head_axis = (j["nose"] - j["head"]).normalized()
    skull = (j["nose"] - j["head"]).length
    # The head's up: the cranium domes above the skull's axis.
    head_up = Vector((1, 0, 0)).cross(head_axis)
    dome = 0.014
    neck = chain(
        [
            chest_node,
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
            node(j["head"] + head_axis * skull * 0.05 + head_up * dome * 0.6, head_w * 0.44, head_w * 0.5),
            node(j["head"] + head_axis * skull * 0.3 + head_up * dome, head_w * 0.46, head_w * 0.44),
            node(j["head"] + head_axis * skull * 0.7, head_w * 0.27, head_w * 0.5),
            node(j["nose"] + Vector((0, -0.01, 0)), head_w * 0.16, head_w * 0.16),
        ],
        ["head", "nose", "jaw"],
    )

    # Ears: flat, rising from inside the crown.
    for side in ("l", "r"):
        # Set in from the joint: the pinna's base wraps the crown.
        base = j[f"ear_{side}"] * Vector((EAR_IN, 1, 1))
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
    ids = [node(j["tail_1"] + Vector((0, -0.004, -0.015)), tail_base)]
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


def build_body(nodes, edges):
    mesh = bpy.data.meshes.new("CatBody")
    mesh.from_pydata([game_to_blender(p) for p, _ in nodes], [(a, b) for a, b, _ in edges], [])
    obj = bpy.data.objects.new("CatBody", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    skin = obj.modifiers.new("Skin", "SKIN")
    skin.use_smooth_shade = True
    for v, (_, (rx, ry)) in zip(mesh.skin_vertices[0].data, nodes):
        v.radius = (rx * SHRINK, ry * SHRINK)
    # One root per part: the first node of each.
    part = list(range(len(nodes)))

    def find(i):
        while part[i] != i:
            i = part[i]
        return i

    for a, b, _ in edges:
        part[find(b)] = find(a)
    for i in range(len(nodes)):
        if find(i) == i:
            mesh.skin_vertices[0].data[i].use_root = True
    sub = obj.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = SUBDIV
    remesh = obj.modifiers.new("Remesh", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = VOXEL
    smooth = obj.modifiers.new("Smooth", "SMOOTH")
    smooth.factor = SMOOTH_FACTOR
    smooth.iterations = SMOOTH_ITERATIONS
    for m in ("Skin", "Subdivision", "Remesh", "Smooth"):
        bpy.ops.object.modifier_apply(modifier=m)
    # The remesh is much denser than the skinning needs; collapse it to about TRIANGLES.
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


# The span below the hip joint over which the thigh's skin passes from the pelvis to the femur, m.
HIP_BLEND = 0.012


def nape_share(p, nape):
    """How much of the skin at game point `p` the head (rather than neck_2) carries, from its place
    along the head."""
    at, axis = nape
    up = Vector((1, 0, 0)).cross(axis)
    s = (p - at).dot(axis) + THROAT_SLOPE * min(0.0, (p - at).dot(up))
    return max(0.0, min(1.0, (s + NAPE_BLEND) / NAPE_BLEND))


def limit_weights(obj, nodes, edges, nape, joints, children):
    """Bone heat spreads each bone over whatever skin is nearest, so the thigh takes the flank and the
    tail root the rump. Each vertex keeps only the bones of the skin-graph edge whose surface it is
    nearest (`skin_graph`), renormalised; one with none of them left goes to the nearest allowed bone."""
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
        allowed = best[1]
        weights = {index_name[g.group]: g.weight for g in v.groups}
        game = Vector((p.x, p.z, -p.y))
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
    obj = build_body(nodes, edges)
    paint(obj)
    bind(obj, rig)
    children = {}
    for b in bones:
        children.setdefault(b["parent"], []).append(b["name"])
    limit_weights(obj, nodes, edges, nape, joints, children)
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
