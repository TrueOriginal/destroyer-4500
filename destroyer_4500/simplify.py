# SPDX-License-Identifier: GPL-3.0-or-later
"""Topology-only cleanup of shared knives: no vertex relocation or shape LOD.

Only coplanar interior edges/vertices are dissolved. Boundaries and creases
are retained; each cleaned face is still shared by both neighbouring pieces.
"""
import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree


def complex_faces(T, tolerance=1e-5, protected=None):
    out = {}
    for key, triangles in T.tris.items():
        if not triangles:
            out[key] = triangles
            continue
        ids = sorted(set(v for tri in triangles for v in tri))
        bm = bmesh.new()
        layer = bm.verts.layers.int.new("original_vertex")
        verts = {}
        for vid in ids:
            vert = bm.verts.new(T.pos[vid])
            vert[layer] = vid
            verts[vid] = vert
        for tri in triangles:
            bm.faces.new([verts[vid] for vid in tri])
        bm.normal_update()
        edges = [e for e in bm.edges if len(e.link_faces) == 2 and
                 (protected is None or not any(protected[v[layer]] for v in e.verts))]
        interior = [v for v in bm.verts if not v.is_boundary and
                    (protected is None or not protected[v[layer]])]
        bmesh.ops.dissolve_limit(bm, angle_limit=1e-3, use_dissolve_boundaries=False,
                                verts=interior, edges=edges, delimit=set())
        # A dissolved planar n-gon is retriangulated on the SAME positions.
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        result = [tuple(v[layer] for v in f.verts) for f in bm.faces]
        bm.free()
        if len(result) >= len(triangles):
            out[key] = triangles
            continue
        # Guard against angle accumulation across many almost-flat triangles.
        # The tolerance is floating-point precision, never a detail-level LOD.
        tree = BVHTree.FromPolygons(T.P.tolist(), result, all_triangles=True)
        old_tree = BVHTree.FromPolygons(T.P.tolist(), triangles, all_triangles=True)
        samples = [T.pos[vid] for vid in ids]
        forward = all(tree.find_nearest(p)[3] <= tolerance for p in samples)
        backward = all(old_tree.find_nearest(sum((T.pos[v] for v in tri), T.pos[tri[0]] * 0) / 3)[3]
                       <= tolerance for tri in result)
        out[key] = result if forward and backward else triangles
    return out
