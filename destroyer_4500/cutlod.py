# SPDX-License-Identifier: GPL-3.0-or-later
"""Fewer triangles on the break faces of finished pieces, with honest UVs.

Each break face (one UV island of the cut) keeps every vertex of its border -
the outline on the skin and the seams to the other break faces - and an even
subset of its own inner vertices, then is triangulated again, Delaunay, inside
its own UV island. Every vertex that stays is an original one, so the surface
is sampled exactly where it was and its UVs in every map are the ones the
unwrap gave it: the island keeps its place and shape in the break square, it
only gets coarser. The skin is not touched at all, not even re-triangulated.

The Decimate modifier this replaces collapsed edges across island seams (UVs
smeared between two islands into slivers), fanned whole break faces into one
vertex and triangulated the artist's skin.
"""
import math
import random

import bmesh
import numpy as np
from mathutils import geometry, kdtree

DENSE = "slicer_dense_mesh"     # object prop: the full-detail mesh the slider works from
UV_EPS = 1e-7
STATS = {"islands": 0, "thinned": 0, "slit": 0, "cross": 0, "flat": 0, "area": 0, "edges": 0}


def _islands(faces, uv0):
    """Break faces grouped by UV connectivity: two faces are one island when
    the edge between them has the same UV at both ends on either side."""
    fset = set(faces)
    seen = set()
    out = []
    for f0 in faces:
        if f0 in seen:
            continue
        seen.add(f0)
        isl, stack = [], [f0]
        while stack:
            f = stack.pop()
            isl.append(f)
            for l in f.loops:
                e = l.edge
                ends = {l.vert: l[uv0].uv, l.link_loop_next.vert: l.link_loop_next[uv0].uv}
                for g in e.link_faces:
                    if g is f or g in seen or g not in fset:
                        continue
                    same = all((m[uv0].uv - ends[m.vert]).length_squared < UV_EPS ** 2
                               for m in g.loops if m.vert in ends)
                    if same:
                        seen.add(g)
                        stack.append(g)
        out.append(isl)
    return out


def _poisson(cands, radius, rng):
    """An even subset of `cands` [(vert, uv)], no two closer than `radius`."""
    cell = radius / math.sqrt(2.0)
    grid = {}
    kept = []
    order = list(cands)
    rng.shuffle(order)
    r2 = radius * radius
    for v, p in order:
        gx, gy = int(math.floor(p.x / cell)), int(math.floor(p.y / cell))
        ok = True
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                q = grid.get((gx + dx, gy + dy))
                if q is not None and (q[1] - p).length_squared < r2:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            grid[(gx, gy)] = (v, p)
            kept.append((v, p))
    return kept


def _border_distance(points, border_segments):
    """Distance in UV from each point to the island's border, near enough:
    to the closest of the border's ends and quarter points."""
    samples = []
    for a, b in border_segments:
        samples.extend(a.lerp(b, t) for t in (0.0, 0.25, 0.5, 0.75))
    tree = kdtree.KDTree(len(samples))
    for i, q in enumerate(samples):
        tree.insert((q.x, q.y, 0.0), i)
    tree.balance()
    return [tree.find((p.x, p.y, 0.0))[2] for p in points]


def _rebuild(bm, faces, ratio, uv_layers, rng, looptris):
    """One island: keep the border, thin the inside, triangulate again.
    Returns the number of vertices removed (0 = left as it was)."""
    uv0 = uv_layers[0]
    fset = set(faces)
    verts = {v for f in faces for v in f.verts}
    border = {v for v in verts if v.is_boundary or any(g not in fset for g in v.link_faces)}
    inner = [v for v in verts if v not in border]
    if len(inner) < 2:
        return 0
    uv = {}                                        # vert -> its UV in every map, in this island
    for f in faces:
        for l in f.loops:
            if l.vert not in uv:
                uv[l.vert] = [l[layer].uv.copy() for layer in uv_layers]
            elif any((l[layer].uv - uv[l.vert][k]).length_squared > UV_EPS ** 2
                     for k, layer in enumerate(uv_layers)):
                STATS["slit"] += 1
                return 0            # a seam inside the island (a slit): one UV per vertex is not enough
    # the island as it is, in UV: what is inside, and which way it faces.
    # Boolean break faces can be concave n-gons: Blender's own triangulation
    # of each, never a fan from its first corner (that spills out of a notch)
    area, signed = 0.0, 0.0
    for f in faces:
        for la, lb, lc in looptris[f]:
            a, b, c = uv[la.vert][0], uv[lb.vert][0], uv[lc.vert][0]
            s = 0.5 * ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))
            signed += s
            area += abs(s)
    if area <= 0.0:
        return 0
    border_edges = [e for f in faces for e in f.edges
                    if all(v in border for v in e.verts) and
                    (e.is_boundary or any(g not in fset for g in e.link_faces))]
    border_edges = list(dict.fromkeys(border_edges))
    # the border as the island's own faces run along it: what it winds
    # around once is inside. Exact in doubles - a float32 BVH distance test
    # misjudged centroids in the small UV islands far from the origin and
    # left about one island in ten dense.
    bset = set(border_edges)
    seg = np.array([(uv[l.vert][0].x, uv[l.vert][0].y,
                     uv[l.link_loop_next.vert][0].x, uv[l.link_loop_next.vert][0].y)
                    for f in faces for l in f.loops if l.edge in bset], dtype=np.float64)
    segments = [(uv[e.verts[0]][0], uv[e.verts[1]][0]) for e in border_edges]

    target = max(1, int(round(ratio * len(inner))))
    radius = math.sqrt(area / target) * 1.05
    pts = [uv[v][0] for v in inner]
    dist = _border_distance(pts, segments)
    cands = [(v, p) for v, p, d in zip(inner, pts, dist) if d >= 0.5 * radius]
    kept = _poisson(cands, radius, rng)
    if not kept:
        # thin island: keep the one inner vertex farthest from its border
        k = max(range(len(inner)), key=lambda i: dist[i])
        kept = [(inner[k], pts[k])]
    if len(kept) >= len(inner):
        return 0

    # Delaunay in UV with every border edge forced in
    in_verts = list(border) + [v for v, _p in kept]
    slot = {v: i for i, v in enumerate(in_verts)}
    coords = [uv[v][0].copy() for v in in_verts]
    edges = [(slot[e.verts[0]], slot[e.verts[1]]) for e in border_edges]
    size = math.sqrt(area)
    try:
        out_co, _oe, out_faces, orig, _ooe, _oof = geometry.delaunay_2d_cdt(
            coords, edges, [], 0, 1e-9 * size, True)
    except Exception:
        return 0
    if len(out_co) != len(in_verts) or any(len(o) != 1 for o in orig):
        STATS["cross"] += 1
        return 0                    # border crosses itself in UV: leave this island alone
    back = [in_verts[o[0]] for o in orig]
    if any(len(tri) != 3 for tri in out_faces):
        STATS["cross"] += 1
        return 0
    C = np.array([[sum(uv[back[i]][0][k] for i in tri) / 3.0 for k in (0, 1)] for tri in out_faces],
                 dtype=np.float64)
    ax = seg[None, :, 0] - C[:, None, 0]
    ay = seg[None, :, 1] - C[:, None, 1]
    bx = seg[None, :, 2] - C[:, None, 0]
    by = seg[None, :, 3] - C[:, None, 1]
    wind = np.arctan2(ax * by - ay * bx, ax * bx + ay * by).sum(axis=1) / (2.0 * math.pi)
    new_tris = []
    new_area = 0.0
    for tri, w in zip(out_faces, wind):
        if abs(w) < 0.5:
            continue                # outside the island (convex hull, a notch, a hole)
        vs = [back[i] for i in tri]
        a, b, cc = (uv[v][0] for v in vs)
        s = (b.x - a.x) * (cc.y - a.y) - (cc.x - a.x) * (b.y - a.y)
        if s == 0.0:
            STATS["flat"] += 1
            return 0
        if (s > 0.0) != (signed > 0.0):
            vs = [vs[0], vs[2], vs[1]]
        new_area += 0.5 * abs(s)
        new_tris.append(vs)
    # the border encloses |signed| (small folds of the old unwrap cancel out in
    # it, and the new triangles have none)
    if not new_tris or abs(new_area - abs(signed)) > 1e-4 * area:
        STATS["area"] += 1
        return 0                    # the new triangles do not cover the island exactly
    # every border edge gets exactly one new face, every new inner edge two,
    # and no inner edge may already exist outside the island
    uses = {}
    for vs in new_tris:
        for k in range(3):
            key = frozenset((vs[k], vs[(k + 1) % 3]))
            uses[key] = uses.get(key, 0) + 1
    border_keys = {frozenset(e.verts) for e in border_edges}
    for key, n in uses.items():
        if key in border_keys:
            if n != 1:
                STATS["edges"] += 1
                return 0
            continue
        if n != 2:
            STATS["edges"] += 1
            return 0
        a, b = tuple(key)
        e = bm.edges.get((a, b))
        if e is not None and any(g not in fset for g in e.link_faces):
            STATS["edges"] += 1
            return 0
    if any(key not in uses for key in border_keys):
        STATS["edges"] += 1
        return 0

    template = faces[0]
    old = set(faces)
    keep_old = set()
    made = []
    for vs in new_tris:
        f = bm.faces.get(vs)
        if f is None:
            try:
                f = bm.faces.new(vs, template)
            except ValueError:
                f = None
            else:
                made.append(f)
                continue
        if f is not None and f in old:
            keep_old.add(f)
            continue
        # it would duplicate a face that is not this island's: undo, leave it be
        for g in made:
            bm.faces.remove(g)
        return 0
    for f in made + list(keep_old):
        f.material_index = template.material_index
        f.smooth = template.smooth
        for l in f.loops:
            for k, layer in enumerate(uv_layers):
                l[layer].uv = uv[l.vert][k]
    inner_edges = {e for f in faces for e in f.edges}
    bmesh.ops.delete(bm, geom=[f for f in faces if f not in keep_old], context="FACES_ONLY")
    kept_set = {v for v, _p in kept}
    gone = [v for v in inner if v not in kept_set]
    bmesh.ops.delete(bm, geom=gone, context="VERTS")
    loose = [e for e in inner_edges if e.is_valid and not e.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="EDGES")
    return len(gone)


def thin(dense, out, ratio, cut_name, seed=0):
    """Write into mesh `out` the break-face LOD of mesh `dense` at `ratio`
    (1 = full detail). Returns the number of vertices removed."""
    bm = bmesh.new()
    bm.from_mesh(dense)
    removed = 0
    try:
        cut = bm.faces.layers.bool.get(cut_name)
        uv_layers = list(bm.loops.layers.uv.values())
        if cut is not None and uv_layers and ratio < 0.999:
            faces = [f for f in bm.faces if f[cut]]
            rng = random.Random(seed)
            looptris = {}
            for tri in bm.calc_loop_triangles():
                looptris.setdefault(tri[0].face, []).append(tri)
            for isl in _islands(faces, uv_layers[0]):
                STATS["islands"] += 1
                n = _rebuild(bm, isl, ratio, uv_layers, rng, looptris)
                STATS["thinned"] += n > 0
                removed += n
            bm.normal_update()
        bm.to_mesh(out)
    finally:
        bm.free()
    out.update()
    return removed
