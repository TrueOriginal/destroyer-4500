# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic torn-metal bends, with the existing UV coordinates carried along."""
import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree

from . import voronoi as VO
from . import budget as BG

BENT = "_slicer_bent"


def clean_flat_skin(me):
    """Keep the bend triangulated; merge its untouched planar interior again."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()
    cut = bm.faces.layers.bool.get("slicer_cut")
    source = bm.faces.layers.int.get("slicer_srcface")
    bent = bm.verts.layers.bool.get(BENT)
    if cut is None or source is None or bent is None:
        bm.free()
        return
    planar = {f for f in bm.faces if not f[cut] and not any(v[bent] for v in f.verts)}
    edges = [e for e in bm.edges if len(e.link_faces) == 2 and
             all(f in planar for f in e.link_faces) and
             e.link_faces[0][source] == e.link_faces[1][source]]
    if edges:
        bmesh.ops.dissolve_limit(bm, angle_limit=1e-4, use_dissolve_boundaries=False,
                                verts=[], edges=edges, delimit={"UV", "MATERIAL", "SEAM"})
        bm.to_mesh(me)
        me.update()
    bm.free()


def correct_normals(me):
    """Retain smooth bends, correcting only corners that shade into the sheet.

    Run in the FINAL object space, after restoring source custom normals.
    Thin, acute fans can average a corner onto the back side even when the
    actual solid and its winding are sound. Split only those exceptional
    faces: assigning a different normal without splitting the smooth fan
    lets Blender average it back into the sheet.
    """
    if not me.loops:
        return
    cn = np.empty(len(me.loops) * 3, dtype=np.float32)
    fn = np.empty(len(me.polygons) * 3, dtype=np.float32)
    lt = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_total", lt)
    cn, fn = cn.reshape(-1, 3), fn.reshape(-1, 3)
    face_of = np.repeat(np.arange(len(lt)), lt)
    # Re-encoding a split fan can expose a neighbouring corner. Check the
    # actual stored normals again, rather than assuming the setter kept every
    # requested per-corner vector unchanged.
    for _ in range(4):
        me.corner_normals.foreach_get("vector", cn.ravel())
        me.polygon_normals.foreach_get("vector", fn.ravel())
        bad = (cn * fn[face_of]).sum(axis=1) < 0
        if not bad.any():
            return
        faces = np.zeros(len(lt), dtype=bool)
        faces[face_of[bad]] = True
        sharp = me.attributes.get("sharp_face") or me.attributes.new("sharp_face", "BOOLEAN", "FACE")
        flat = np.zeros(len(lt), dtype=bool)
        sharp.data.foreach_get("value", flat)
        flat |= faces
        sharp.data.foreach_set("value", flat)
        corners = faces[face_of]
        cn[corners] = fn[face_of[corners]]
        me.update()
        me.normals_split_custom_set(cn.tolist())
        me.update()


def _refine_skin(me, cut, tree, band, divisions=4.0, plane=None, active=None):
    """Add bend support inside the outer faces, interpolating their UVs.

    A Boolean on a simple sheet leaves two huge n-gons. Moving only their
    rim vertices cannot curl an edge: it tilts the entire n-gon. Constrained
    triangulation adds support ONLY in the bend band, retaining every shared
    boundary vertex and every face/loop data layer.
    """
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    original = list(bm.faces)
    new_layer = bm.verts.layers.bool.get(BG.NEW)
    original_vertices = list(bm.verts)
    original_flags = [v[new_layer] for v in original_vertices] if new_layer is not None else []
    h = band / divisions

    def affected(p):
        if active is not None and not active(p):
            return False
        query = p if plane is None else p - plane[0] * (p - plane[1]).dot(plane[0])
        return tree.find_nearest(query, band)[0] is not None

    added = 0
    for face, is_cut in zip(original, cut):
        if is_cut or face.calc_area() < h * h:
            continue
        ring = list(face.verts)
        normal = face.normal.normalized()
        origin = ring[0].co.copy()
        edge = max(face.edges, key=lambda e: e.calc_length())
        ax = (edge.verts[1].co - edge.verts[0].co).normalized()
        ay = normal.cross(ax).normalized()
        coords = [Vector(((v.co - origin).dot(ax), (v.co - origin).dot(ay))) for v in ring]
        grid = VO._lattice_one([tuple(p) for p in coords], h, origin, ax, ay, None)
        inside = []
        for x, y, _rim in grid:
            p = origin + ax * x + ay * y
            if affected(p):
                inside.append(p)
        if not inside:
            continue
        coords.extend(Vector(((p - origin).dot(ax), (p - origin).dot(ay))) for p in inside)
        out, _edges, faces, origins, _oe, _of = geometry.delaunay_2d_cdt(
            coords, [], [list(range(len(ring)))], 1, 1e-8)
        verts = []
        for p, old in zip(out, origins):
            if old and old[0] < len(ring):
                verts.append(ring[old[0]])
            else:
                verts.append(bm.verts.new(origin + ax * p.x + ay * p.y))
        created = []
        for indices in faces:
            if len(indices) != 3:
                continue
            triangle = [verts[i] for i in indices]
            f = bm.faces.new(triangle)
            f.copy_from_face_interp(face, True)
            # Interpolation keeps loop/vertex data, but not source-face tags.
            # Attribute copying invalidates the destination's Python wrapper.
            f.copy_from(face)
            created.append(bm.faces.get(triangle))
        if created:
            bm.faces.remove(face)
            added += len(created) - 1
    # Freeze only affected n-gons' diagonals before bending. Otherwise the
    # deformation check sees the OLD tessellation, while Blender subsequently
    # picks different diagonals on a now non-planar face, introducing a fold.
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3 and
                                    any(affected(v.co) for v in f.verts)])
    if new_layer is not None:
        # Face interpolation must not turn a newly inserted support vertex
        # into an input vertex, or reclassify an existing bent one as new.
        for vertex, flag in zip(original_vertices, original_flags):
            vertex[new_layer] = flag
        for vertex in list(bm.verts)[len(original_vertices):]:
            vertex[new_layer] = True
    bm.to_mesh(me)
    bm.free()
    me.update()
    return added


def bend(me, P, pre, index, log):
    amount = max(0.0, min(1.0, P.crumple))
    attr = me.attributes.get("slicer_cut")
    if amount == 0 or attr is None:
        return
    cut = np.zeros(len(me.polygons), dtype=bool)
    attr.data.foreach_get("value", cut)
    if not cut.any() or cut.all():
        return
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    V = co.reshape(-1, 3).astype(np.float64)
    me.calc_loop_triangles()
    F = np.array([tuple(t.vertices) for t in me.loop_triangles], dtype=np.int32)
    faces = np.array([t.polygon_index for t in me.loop_triangles], dtype=np.int32)
    tree = BVHTree.FromPolygons(V.tolist(), F[cut[faces]].tolist(), all_triangles=True)
    values, axes = pre.pca
    thin = float(values[0]) < 0.04 * max(float(values[1]), 1e-30)
    normal = np.array(axes[:, 0])
    planar = V - np.outer(V @ normal, normal)
    span = float(np.linalg.norm(np.ptp(planar, axis=0)))
    thickness = math.sqrt(max(0.0, float(values[0])) * 12.0)
    band = min(max(2.8 * thickness, 0.10 * pre.spacing), 0.10 * span) if thin else 0.15 * pre.spacing
    if band < 1e-8:
        return
    center = (V.min(axis=0) + V.max(axis=0)) * 0.5
    # projectiles: the tear bends where they went through, and the way they flew
    shots = getattr(pre, "hit_snapshot", ())
    fields = [(np.asarray(pre.norm @ s["entry"], dtype=np.float64),
               np.asarray(pre.norm @ s["end"], dtype=np.float64),
               s["reach"] * pre.world_scale, s["strength"]) for s in shots]

    def weight(point):
        q = np.asarray(point, dtype=np.float64)
        best = None
        for a, b, r, strength in fields:
            ab = b - a
            t = min(1.0, max(0.0, float((q - a) @ ab) / max(float(ab @ ab), 1e-24)))
            dist = float(np.linalg.norm(q - (a + ab * t)))
            w = strength * math.exp(-0.5 * dist * dist / max(r * r, 1e-30))
            best = w if best is None else max(best, w)
        return 1.0 if best is None else best

    divisions = {"LOW": 3.0, "MEDIUM": 4.0, "HIGH": 6.0}.get(P.detail, 4.0)
    added = _refine_skin(me, cut, tree, band, divisions,
                         plane=(Vector(normal), Vector(center)) if thin else None,
                         active=(lambda point: weight(point) >= 0.02) if fields else None)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    V = co.reshape(-1, 3).astype(np.float64)
    center = (V.min(axis=0) + V.max(axis=0)) * 0.5
    rng = random.Random(P.seed * 65537 + index * 101)
    sign = rng.choice((-1.0, 1.0))
    if fields:
        # petals of a hole curl away from the shooter, out of the far side
        travel = fields[0][1] - fields[0][0]
        if float(np.linalg.norm(travel)) > 1e-12:
            sign = 1.0 if float(travel @ normal) > 0.0 else -1.0
    phase = rng.uniform(-math.pi, math.pi)
    angle = amount * rng.uniform(1.15, 1.75)
    across = np.array(axes[:, 2])
    D = np.zeros_like(V)
    for i, q in enumerate(V):
        local_force = min(2.0, weight(q))
        if local_force < 0.02:
            continue
        query = q - normal * float((q - center) @ normal) if thin else q
        loc, nor, _face, distance = tree.find_nearest(Vector(query), band)
        if loc is None:
            continue
        x = max(0.0, 1 - distance / band)
        home = center - q
        if thin:
            home -= normal * float(home @ normal)
        length = float(np.linalg.norm(home))
        direction = home / length if length > 1e-12 else np.zeros(3)
        if thin:
            # A curved hinge normal to the sheet, chosen automatically from
            # its actual thickness direction, even on a rotated object.
            height = band / max(angle, 1e-6) * (1 - math.cos(angle * x))
            ripple = amount * 0.10 * band * math.sin(float(q @ across) / band * 2.4 + phase) * x * x
            D[i] = normal * (sign * height + ripple) + home * (amount * 0.012 * x * x)
        else:
            # Thick metal: dents and a pulled-back tear rather than pretending
            # the whole object is a sheet with an arbitrary world-space normal.
            dent = (0.7 + 0.3 * math.sin(float(q @ across) / band * 2 + phase))
            D[i] = (direction * 0.18 + np.array(nor) * sign * 0.10 * dent) * amount * band * x * x
        D[i] *= local_force
    # Keep the actual tessellated piece sound, not just the analytic profile.
    from .engine import _crossings
    me.calc_loop_triangles()
    F = np.array([tuple(t.vertices) for t in me.loop_triangles], dtype=np.int32)
    factor = 1.0
    for _ in range(12):
        candidate = (V + D * factor).astype(np.float32)
        if not _crossings(candidate.astype(np.float64), F).any():
            break
        factor *= 0.65
    else:
        factor = 0.0
        candidate = V.astype(np.float32)
    me.vertices.foreach_set("co", candidate.ravel())
    moved = me.attributes.get(BENT) or me.attributes.new(BENT, "BOOLEAN", "POINT")
    mask = np.linalg.norm(D * factor, axis=1) > 1e-8
    moved.data.foreach_set("value", mask)
    sharp = me.attributes.get("sharp_face") or me.attributes.new("sharp_face", "BOOLEAN", "FACE")
    flat = np.zeros(len(me.polygons), dtype=bool)
    sharp.data.foreach_get("value", flat)
    for p in me.polygons:
        if mask[list(p.vertices)].any():
            flat[p.index] = False
    sharp.data.foreach_set("value", flat)
    me.update()
    log('Metal: %s, bend %.0f%%, %d support faces, correction %.3f' % (
        'automatic from sheet thickness' if thin else 'dents along the fracture', amount * 100, added, factor))
