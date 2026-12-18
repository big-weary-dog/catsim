"""Scores the glb's rest silhouettes against real cat photos, headless:
`blender -b --factory-startup --python tools/blender/silhouette.py -- <photos dir> <out dir> [glb]`.

For each view in `VIEWS` it cuts the cat out of the photo (`photo_mask`), projects the glb's rest-pose
triangles orthographically (`model_mask`), fits the projection onto the photo by scale and offset to the
best overlap (`fit`), prints that overlap (intersection over union) and writes
`<out>/silhouette-<view>.png`: the photo with the cat's outline in red, the glb's in blue and their
overlap in purple.

Only the head and trunk are scored: both outlines are cut at the elbows and, from the side, just
behind the rump. The elbows stand at the chest's floor, so that is where the glb is cut. The
photographed cats walk, so their legs and tails are a pose, not a shape; leg girths have bands of their
own (`analysis::shape`). The cuts in each photo are pixel rows and columns read off it by eye (see
`VIEWS`); the glb's are its chest floor and tail root from `assets/cat/skeleton.json`. The front photo's
cat has its head turned off its body's midline, so the front is scored against the part of its outline
that its mirror image shares (`symmetric_part`). Every view must reach OVERLAP_GATE.

It also checks the face against bands the reference lacks (`FACE_BANDS`: eye spacing and whisker-pad
width over head width) and reports the head carriage of the glb and the side photo (`head_carriage`),
which is the skeleton's pose and not scored. It exits non-zero if a view or face band fails.
"""

import json
import math
import os
import sys

import bpy
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SKELETON = os.path.join(ROOT, "assets", "cat", "skeleton.json")

# Each view: the photo, how to cut the cat out of it, and where to cut it, in pixels (x right, y down):
# `elbow_y` is the row of the elbows, the chest's floor, `rump_x` the column just behind the buttock.
# `side`: tabby1-side.jpg, a cat cut out on white. `front`: white1-front.jpg, a white cat walking at the
# camera; its shaded side is as grey as the steps behind it, so its outline is traced by hand (the tail's
# white tip behind its right ear left out).
VIEWS = {
    "side": {"photo": "tabby1-side.jpg", "cut": "white_background", "elbow_y": 365, "rump_x": 875},
    "front": {
        "photo": "white1-front.jpg",
        "cut": [
            (385, 97), (379, 140), (382, 205), (385, 230), (365, 260), (345, 280), (327, 320), (317, 380),
            (320, 455), (330, 530), (332, 580), (585, 580), (590, 480), (600, 405), (615, 340), (635, 280),
            (642, 245), (640, 210), (642, 180), (647, 130), (650, 95), (585, 147), (570, 150), (490, 155),
            (455, 150),
        ],
        "elbow_y": 545,
        # The cat's head is turned off its body's midline, which no symmetric model can follow (the
        # outline against its own mirror image is IoU 0.70), so it is scored against `symmetric_part`.
        "symmetric": True,
    },
}

# The least overlap each view must reach.
OVERLAP_GATE = 0.85
# Head carriage, reported rather than scored (the glb's rest pose is the game's skeleton, not posed to a
# photo): the drop from the withers' top to the nose tip, deg below horizontal. The side photo's points,
# read off it by eye in pixels: (withers top, nose tip).
CARRIAGE_PHOTO = {"tabby1-side.jpg": ((300, 122), (60, 242))}


def head_carriage(tris, joints):
    """The glb's head carriage: from the highest skin over the shoulder blades to the foremost skin."""
    pts = tris.reshape(-1, 3)
    blades = (joints["scapula_l"][2] + joints["scapula_r"][2]) / 2
    over = pts[np.abs(pts[:, 2] - blades) < 0.01]
    withers = over[np.argmax(over[:, 1])]
    nose = pts[np.argmin(pts[:, 2])]
    return math.degrees(math.atan2(withers[1] - nose[1], withers[2] - nose[2]))


def photo_carriage(name):
    (wx, wy), (nx, ny) = CARRIAGE_PHOTO[name]
    return math.degrees(math.atan2(ny - wy, abs(wx - nx)))


# Half the width of the strip along the chest's midline in which the glb's chest floor is found, m.
CHEST_MIDLINE = 0.01
# The glb's rump cut: this far behind the tail's root joint, m (the buttock's dome, `cat_body.py`).
RUMP_BEHIND_TAIL_ROOT = 0.015
# The model's outline is drawn at this many pixels per metre before the fit samples it.
MODEL_PX_PER_M = 2000


def load_photo(path):
    img = bpy.data.images.load(path)
    w, h = img.size
    a = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
    bpy.data.images.remove(img)
    return a


def grow(seed, allowed):
    """The part of `allowed` connected to `seed` (4-neighbour flood fill by repeated dilation)."""
    region = seed & allowed
    while True:
        g = region.copy()
        g[1:] |= region[:-1]
        g[:-1] |= region[1:]
        g[:, 1:] |= region[:, :-1]
        g[:, :-1] |= region[:, 1:]
        g &= allowed
        if (g == region).all():
            return region
        region = g


def fill_holes(mask):
    border = np.zeros_like(mask)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    return ~grow(border & ~mask, ~mask)


def polygon_mask(points, shape):
    """Pixels inside a closed polygon (even-odd rule)."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w] + 0.5
    inside = np.zeros(shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        if y0 == y1:
            continue
        crosses = (ys >= min(y0, y1)) & (ys < max(y0, y1))
        x_at = x0 + (ys - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (xs < x_at)
    return inside


def photo_mask(rgb, cut):
    if cut == "white_background":
        return fill_holes(rgb.min(axis=2) < 0.93)
    return polygon_mask(cut, rgb.shape[:2])


def glb_triangles(glb):
    bpy.ops.import_scene.gltf(filepath=glb)
    tris = []
    for obj in bpy.context.scene.objects:
        # Only the skinned body: the importer also adds bone-shape meshes.
        if obj.type != "MESH" or not any(m.type == "ARMATURE" for m in obj.modifiers):
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        co = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
        idx = np.array([t.vertices[:] for t in mesh.loop_triangles])
        tris.append(co[idx])
    blender = np.concatenate(tris)
    # Blender (x, y, z) is game (x, z, -y).
    return np.stack([blender[..., 0], blender[..., 2], -blender[..., 1]], axis=-1)


# Face bands the reference (`assets/reference/cat-reference.json`) lacks, read off the front head photos
# (tabby7-head-front, white1-front; bicolour1-front34 as a foreshortened lower bound): the eyes' centres'
# spacing and the whisker pads' width, each over the head's widest width.
FACE_BANDS = {
    "eye_spacing_over_head_width": (0.38, 0.52),
    "muzzle_width_over_head_width": (0.3, 0.45),
}
HEAD_BONES = ("head", "nose", "jaw")


def is_eye(c):
    """Whether a vertex colour is an eye's (`cat_body.add_eyes`): near black (lid, pupil) or the iris's
    yellow-green, which no coat colour comes near."""
    r, g, b = c[0], c[1], c[2]
    return (r < 0.06 and g < 0.06) or (g > 0.25 and b < 0.1 and r < 0.6)


def face_bands(joints):
    """The glb's face measures against `FACE_BANDS`. The head's width is the widest span across the
    head-carried skin; the eyes' centres are the means of each side's eye vertices; the muzzle's width is
    the head skin's span across a slice through the whisker pads, square to the skull's axis halfway
    from the eyes to the nose joint."""
    obj = next(
        o for o in bpy.context.scene.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)
    )
    mesh = obj.data
    # The importer reads vertex colours per face corner.
    attr = mesh.color_attributes[0]
    colors = {}
    for loop in mesh.loops:
        colors[loop.vertex_index] = attr.data[loop.index].color if attr.domain == "CORNER" else None
    if attr.domain == "POINT":
        colors = {i: d.color for i, d in enumerate(attr.data)}
    names = {g.index: g.name for g in obj.vertex_groups}
    head, eyes = [], {-1: [], 1: []}
    for v in mesh.vertices:
        w = (obj.matrix_world @ v.co)
        p = np.array([w.x, w.z, -w.y])
        top = max(v.groups, key=lambda g: g.weight, default=None)
        if is_eye(colors[v.index]):
            eyes[1 if p[0] > 0 else -1].append(p)
        elif top is not None and names[top.group] in HEAD_BONES:
            head.append(p)
    head = np.array(head)
    width = np.ptp(head[:, 0])
    left, right = (np.mean(eyes[k], axis=0) for k in (-1, 1))
    nose, skull = np.array(joints["nose"]), np.array(joints["head"])
    ahead = (nose - skull) / np.linalg.norm(nose - skull)
    pads = ((left + right) / 2 + nose) / 2
    cut = head[np.abs((head - pads) @ ahead) < 0.002]
    measures = {
        "eye_spacing_over_head_width": float(np.linalg.norm(right - left)) / width,
        "muzzle_width_over_head_width": float(np.ptp(cut[:, 0])) / width,
    }
    return {k: (round(v, 3), bool(FACE_BANDS[k][0] <= v <= FACE_BANDS[k][1])) for k, v in measures.items()}


def rasterise(tris2d, shape):
    """Fills 2D triangles (pixel coordinates) into a mask of `shape`."""
    h, w = shape
    mask = np.zeros(shape, dtype=bool)
    for t in tris2d:
        x0, y0 = np.floor(t.min(axis=0)).astype(int)
        x1, y1 = np.ceil(t.max(axis=0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
        if x1 < x0 or y1 < y0:
            continue
        ys, xs = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        px, py = xs + 0.5, ys + 0.5
        (ax, ay), (bx, by), (cx, cy) = t
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-9:
            continue
        l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d
        l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d
        inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
        mask[y0 : y1 + 1, x0 : x1 + 1] |= inside
    return mask


def model_mask(view, tris, joints):
    """The glb's outline in metres (u right, v up), cut as the view says: a mask, its origin and scale."""
    # The chest's floor: the lowest skin under the chest's midline, shoulder joint to the last rib.
    z = tris[..., 2]
    chest = (z > joints["humerus_l"][2]) & (z < joints["thoracolumbar"][2])
    chest &= np.abs(tris[..., 0]) < CHEST_MIDLINE
    elbow = tris[..., 1][chest].min()
    if "rump_x" in view:
        u = tris[..., 2]
        rump = joints["tail_1"][2] + RUMP_BEHIND_TAIL_ROOT
    else:
        u = -tris[..., 0]
        rump = None
    v = tris[..., 1]
    u0, v0 = u.min(), v.min()
    w = int((u.max() - u0) * MODEL_PX_PER_M) + 2
    h = int((v.max() - v0) * MODEL_PX_PER_M) + 2
    px = (u - u0) * MODEL_PX_PER_M
    py = (v.max() - v) * MODEL_PX_PER_M
    mask = rasterise(np.stack([px, py], axis=-1), (h, w))
    # Rows from the top: v = v.max() - row / scale.
    rows = v.max() - (np.arange(h) + 0.5) / MODEL_PX_PER_M
    mask[rows < elbow] = False
    if rump is not None:
        cols = u0 + (np.arange(w) + 0.5) / MODEL_PX_PER_M
        mask[:, cols > rump] = False
    return mask


def place(model, shape, s, ox, oy):
    """`model` drawn into a photo of `shape` at `s` photo pixels per model pixel, its top left at (ox, oy)."""
    h, w = shape
    mh, mw = model.shape
    ys = ((np.arange(h) + 0.5 - oy) / s).astype(int)
    xs = ((np.arange(w) + 0.5 - ox) / s).astype(int)
    ys_ok = (ys >= 0) & (ys < mh)
    xs_ok = (xs >= 0) & (xs < mw)
    out = np.zeros(shape, dtype=bool)
    out[np.ix_(ys_ok, xs_ok)] = model[np.ix_(ys[ys_ok], xs[xs_ok])]
    return out


def symmetric_part(mask):
    """The mask's part that its mirror image about its best vertical axis shares, and that axis's IoU of
    the mask with its mirror image."""
    w = mask.shape[1]
    xs = np.arange(w)
    cols = np.flatnonzero(mask.any(axis=0))
    best = (-1.0, None)
    for c in np.arange(cols[0], cols[-1] + 0.5, 0.5):
        mx = np.rint(2 * c - xs).astype(int)
        ok = (mx >= 0) & (mx < w)
        mirror = np.zeros_like(mask)
        mirror[:, ok] = mask[:, mx[ok]]
        score = iou(mask, mirror)
        if score > best[0]:
            best = (score, mask & mirror)
    return best[1], best[0]


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max(), ys.max()


def fit(model, photo):
    """The scale and offset that lay `model` over `photo` with the most overlap: from matching bounding
    boxes, a coarse-to-fine search."""
    px0, py0, px1, py1 = bbox(photo)
    mx0, my0, mx1, my1 = bbox(model)
    s = ((px1 - px0) / (mx1 - mx0) + (py1 - py0) / (my1 - my0)) / 2
    best = (s, px0 - mx0 * s, py0 - my0 * s)
    best_iou = iou(place(model, photo.shape, *best), photo)
    for step_s, step_px in [(0.08, 24), (0.03, 8), (0.01, 3), (0.004, 1)]:
        improved = True
        while improved:
            improved = False
            s, ox, oy = best
            for ds in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        ns = s * (1 + ds * step_s)
                        # Scale about the model's middle, so a scale step does not also shift it.
                        cx, cy = (mx0 + mx1) / 2, (my0 + my1) / 2
                        cand = (ns, ox + cx * (s - ns) + dx * step_px, oy + cy * (s - ns) + dy * step_px)
                        score = iou(place(model, photo.shape, *cand), photo)
                        if score > best_iou + 1e-6:
                            best, best_iou, improved = cand, score, True
    return best, best_iou


def overlay(rgb, photo, model, path):
    out = rgb * 0.45 + 0.55
    out[photo & ~model] = (0.9, 0.15, 0.1)
    out[model & ~photo] = (0.1, 0.3, 0.95)
    out[photo & model] = (0.55, 0.2, 0.6)
    h, w, _ = out.shape
    img = bpy.data.images.new("overlay", w, h)
    rgba = np.concatenate([out, np.ones((h, w, 1), dtype=np.float32)], axis=2)[::-1]
    img.pixels = rgba.ravel()
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()


def main():
    args = sys.argv[sys.argv.index("--") + 1 :]
    photos, out = args[0], args[1]
    glb = args[2] if len(args) > 2 else os.path.join(ROOT, "assets", "cat", "cat.glb")
    os.makedirs(out, exist_ok=True)
    with open(SKELETON) as f:
        joints = {b["name"]: b["joint"] for b in json.load(f)["bones"]}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tris = glb_triangles(glb)
    scores = {}
    for name, view in VIEWS.items():
        rgb = load_photo(os.path.join(photos, view["photo"]))
        photo = photo_mask(rgb, view["cut"])
        photo[view["elbow_y"] :] = False
        if "rump_x" in view:
            photo[:, view["rump_x"] :] = False
        if view.get("symmetric"):
            photo, self_mirror = symmetric_part(photo)
            scores[f"{name}_photo_mirror_iou"] = round(float(self_mirror), 3)
        model = model_mask(view, tris, joints)
        placed, score = fit(model, photo)
        scores[name] = round(float(score), 3)
        overlay(rgb, photo, place(model, photo.shape, *placed), os.path.join(out, f"silhouette-{name}.png"))
    print("silhouette overlap:", json.dumps(scores))
    print(
        "head carriage (deg below horizontal, withers to nose; reported, not scored):",
        json.dumps(
            {
                "glb": round(head_carriage(tris, joints), 1),
                "photo": round(photo_carriage(VIEWS["side"]["photo"]), 1),
            }
        ),
    )
    face = face_bands(joints)
    print("face bands:", json.dumps({k: {"value": v, "band": FACE_BANDS[k], "ok": ok} for k, (v, ok) in face.items()}))
    if not all(ok for _, ok in face.values()):
        sys.exit("silhouette: a face measure is outside its band")
    if any(scores[name] < OVERLAP_GATE for name in VIEWS):
        sys.exit(f"silhouette: a view's overlap is under {OVERLAP_GATE}")


main()
