# SPDX-License-Identifier: GPL-3.0-or-later
"""Reversible Boom inspection; only object transforms move, never mesh/UV data."""
import random
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

REST = "slicer_rest_matrix"
DELTA = "slicer_boom_delta"
AMOUNT = "slicer_boom_amount"
CENTERS = "slicer_boom_centers"
DOMINANT = "slicer_boom_hit"
FALLBACK = "slicer_boom_fallback_center"
LAST = "slicer_last_family"


def _matrix(values):
    return Matrix([values[i:i + 4] for i in range(0, 16, 4)])


def _store(obj, matrix):
    obj[REST] = [float(x) for row in matrix for x in row]


def centers_of(obj):
    values = obj.get(CENTERS, ())
    return [Vector(values[i:i + 3]) for i in range(0, len(values), 3)]


def _shot_direction(point, shots, fallback, rng):
    """Where a piece flies when its break came from a projectile: away from
    the channel's axis; spall from the entry crater back towards the
    shooter, exit and scab spall on along the flight. None when no shot
    reaches it (it then flies from the model's middle)."""
    best, weight = None, 0.0
    for s in shots:
        a, b = Vector(s["entry"]), Vector(s["end"])
        D = b - a
        length = D.length
        D = D / length if length > 1e-12 else Vector((0.0, 0.0, 1.0))
        t = max(0.0, min(length, (point - a).dot(D)))
        radial = point - (a + D * t)
        w = s["strength"] * math.exp(-0.5 * (radial.length / max(s["reach"], 1e-12)) ** 2)
        if w > weight:
            best, weight = (s, a, D, length, radial), w
    if best is None or weight < 0.02:
        return None, ""
    s, a, D, length, radial = best
    out = radial.normalized() if radial.length > 1e-9 else D.orthogonal().normalized()
    axial = (point - a).dot(D)
    if axial < 1.6 * s["crater"]:
        push = -0.9           # the entry crater spalls back at the shooter
    elif (s["through"] or s["scab"]) and axial > length - 1.6 * max(s["exit"], s["calibre"]):
        push = 0.9            # exit crater / scab spall fly on
    else:
        push = 0.15
    return out + D * push, s["uid"]


def _volume(obj):
    me = obj.data
    if me is None or not hasattr(me, "polygons") or not len(me.polygons):
        return 0.0
    bm = bmesh.new()
    bm.from_mesh(me)
    v = abs(bm.calc_volume())
    bm.free()
    return v * abs(obj.matrix_world.to_3x3().determinant())


def initialize(objects, centers, scale, seed, rest_offset=None, shots=(), anchor=True):
    """Store a fixed snapshot; moving/deleting markers cannot change preview.

    anchor: a piece holding most of the volume is the model's body and stays
    where it is - the single piece of a hole, the bigger half of a cut, the
    intact rest after a hit; Boom throws the rest off it. A fracture into
    many pieces has no body: all of them fly. A re-cut piece of a family
    passes anchor=False - its halves fly on with the family, a body would
    jump back to where the piece stood before the Boom."""
    if not objects:
        return
    body = None
    if anchor:
        vols = [(_volume(o), o) for o in objects]
        total = sum(v for v, _o in vols)
        big = max(vols, key=lambda t: t[0])
        if total > 0.0 and big[0] > 0.5 * total:
            body = big[1]
    centers = list(centers)
    if not centers:
        centers = [sum((o.matrix_world.translation for o in objects), Vector()) / len(objects)]
    flat = [float(x) for p in centers for x in p]
    fallback = sum((o.matrix_world.translation for o in objects), Vector()) / len(objects)
    rng = random.Random(seed * 104729 + 31)
    for obj in objects:
        rest = obj.matrix_basis.copy()
        frame = obj.matrix_world @ rest.inverted_safe()
        if rest_offset is not None:
            rest.translation -= rest_offset
        point = (frame @ rest).translation
        center = min(centers, key=lambda p: (point - p).length_squared)
        direction = point - center
        distance = direction.length
        if shots:
            flown, uid = _shot_direction(point, shots, fallback, rng)
            obj[DOMINANT] = uid
            obj[FALLBACK] = list(fallback)
            if flown is None:
                direction = point - fallback
                distance = direction.length
            else:
                direction = flown
        dims = obj.dimensions
        if not shots and distance < 0.15 * dims.length:
            # a piece sitting right on the centre (a slice's plug): its own
            # longest side, not the noise in where its middle happens to sit
            axis = obj.matrix_world.to_3x3().col[max(range(3), key=lambda i: dims[i])].normalized()
            direction = axis if axis.dot(point - center) >= 0.0 else -axis
        if direction.length < 1e-8 * max(scale, 1e-8):
            direction = Vector((rng.uniform(-1, 1) for _ in range(3)))
        direction.normalize()
        reach = scale * (0.16 + 0.34 * min(1.0, distance / max(scale, 1e-12)))
        if obj is body:
            reach = 0.0
        delta = frame.to_3x3().inverted_safe() @ (direction * reach)
        _store(obj, rest)
        obj[DELTA] = list(delta)
        obj[AMOUNT] = 0.0
        obj[CENTERS] = flat
        obj.matrix_basis = rest


def apply(objects, amount):
    amount = max(0.0, float(amount))
    for obj in objects:
        values = obj.get(REST)
        if values is None or DELTA not in obj:
            continue
        rest = _matrix(values)
        delta = Vector(obj[DELTA])
        expected = rest.copy()
        expected.translation += delta * float(obj.get(AMOUNT, 0.0))
        # A manual artist transform while previewing becomes the new rest
        # transform; subsequent slider changes must not wipe that work.
        if any(abs(obj.matrix_basis[i][j] - expected[i][j]) > 1e-5
               for i in range(4) for j in range(4)):
            rest = obj.matrix_basis.copy()
            rest.translation -= delta * float(obj.get(AMOUNT, 0.0))
            _store(obj, rest)
        moved = rest.copy()
        moved.translation += delta * amount
        obj.matrix_basis = moved
        obj[AMOUNT] = amount


def suspend(objects):
    """Temporarily assemble a family for deterministic re-fracturing."""
    state = [(obj.name, obj.matrix_basis.copy(), float(obj.get(AMOUNT, 0)))
             for obj in objects if REST in obj]
    apply(objects, 0.0)
    bpy.context.view_layer.update()
    return state


def resume(state):
    for name, matrix, amount in state:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.matrix_basis = matrix
            obj[AMOUNT] = amount
    bpy.context.view_layer.update()


def update(settings, context):
    if context is None or context.scene is None:
        return
    scene = context.scene
    active = context.object
    families = {o.get("slicer_family") for o in context.selected_objects
                if o.get("slicer_family")}
    if active is not None and active.get("slicer_family"):
        families.add(active["slicer_family"])
    if not families and scene.get(LAST):
        families.add(scene[LAST])
    for family in families:
        objects = [o for o in scene.objects if o.get("slicer_piece") and o.get("slicer_family") == family]
        legacy = [o for o in objects if REST not in o]
        if legacy:
            corners = [o.matrix_world @ Vector(p) for o in objects for p in o.bound_box]
            lo = Vector([min(p[i] for p in corners) for i in range(3)])
            hi = Vector([max(p[i] for p in corners) for i in range(3)])
            initialize(legacy, [(lo + hi) * 0.5], (hi - lo).length, settings.seed)
        apply(objects, settings.boom)
    context.view_layer.update()
