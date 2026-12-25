# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared crack complexes that a seed-only Voronoi diagram cannot express.

A pane's cracks are a planar graph extruded through its thickness. Rays keep
their identity across successive rings; a new ray starts ON an existing crack,
so branches do not introduce gaps or an unrelated cell pattern at the rim.
The ordinary Boolean/shading/UV pipeline consumes this complex too.
"""
import math
import random

import bmesh
import numpy as np
from mathutils import Vector

from .voronoi import Complex


def _area(poly):
    return 0.5 * sum(a[0] * b[1] - a[1] * b[0]
                     for a, b in zip(poly, poly[1:] + poly[:1]))


def _clip(poly, lo, hi):
    """Clip a CCW polygon to a rectangle, keeping shared edge intersections."""
    for axis, bound, sign in ((0, lo[0], 1), (0, hi[0], -1),
                              (1, lo[1], 1), (1, hi[1], -1)):
        if not poly:
            break
        out = []
        a = poly[-1]
        da = sign * (a[axis] - bound)
        for b in poly:
            db = sign * (b[axis] - bound)
            if (da >= 0) != (db >= 0):
                t = da / (da - db)
                p = a + (b - a) * t
                p[axis] = bound
                out.append(p)
            if db >= 0:
                out.append(b)
            a, da = b, db
        poly = out
    return poly


def _hull(points):
    points = sorted(set(tuple(float(x) for x in p) for p in points))

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    halves = []
    for order in (points, list(reversed(points))):
        half = []
        for p in order:
            while len(half) > 1 and cross(half[-2], half[-1], p) <= 0:
                half.pop()
            half.append(p)
        halves.extend(half[:-1])
    return [np.array(p) for p in halves]


def _clip_hull(poly, hull):
    for start, end in zip(hull, hull[1:] + hull[:1]):
        if not poly:
            break
        edge = end - start

        def side(p):
            d = p - start
            return edge[0] * d[1] - edge[1] * d[0]

        out = []
        a = poly[-1]
        da = side(a)
        for b in poly:
            db = side(b)
            if (da >= 0) != (db >= 0):
                out.append(a + (b - a) * (da / (da - db)))
            if db >= 0:
                out.append(b)
            a, da = b, db
        poly = out
    return poly


def _counts(total):
    bands = max(1, int(round(math.sqrt(total / 4.0))))
    bands = min(bands, max(1, total // 4))
    values = np.linspace(0.7, 1.3, bands) if bands > 1 else np.ones(1)
    values *= total / values.sum()
    counts = [int(v) for v in values]
    order = sorted(range(bands), key=lambda k: values[k] - counts[k], reverse=True)
    for k in order[:total - sum(counts)]:
        counts[k] += 1
    return counts


def _web(total, reach, core, rng, variation, chaos):
    """CCW cells of a connected polar graph; outer ring encloses the model."""
    if total == 2:
        # Two half-planes through the blow, rather than a degenerate 2-gon.
        p = [np.array((x, y)) * reach for x, y in
             ((-1, 0), (1, 0), (1, 1), (-1, 1), (-1, -1), (1, -1))]
        return p, [[0, 1, 2, 3], [1, 0, 4, 5]]
    counts = _counts(total)
    gaps = [rng.uniform(0.65, 1.35) for _ in range(counts[0])]
    angles = list(np.cumsum([0.0] + gaps[:-1]) * (2 * math.pi / sum(gaps)))
    points, cells = [np.zeros(2)], []
    previous = []
    owners = []
    old_angles = []

    def add(p):
        points.append(p)
        return len(points) - 1

    for band, count in enumerate(counts):
        # Fork the wider sectors, with an uneven division, from a point on
        # the previous ring. The two children inherit their parent's ray.
        while len(angles) < count:
            widths = [angles[j + 1] - a if j + 1 < len(angles) else 2 * math.pi - a
                      for j, a in enumerate(angles)]
            j = max(range(len(angles)), key=lambda k: widths[k] * rng.uniform(0.8, 1.2))
            angles.insert(j + 1, angles[j] + widths[j] * rng.uniform(0.38, 0.62))
        inner = []
        if band:
            for j, start in enumerate(old_angles):
                end = old_angles[j + 1] if j + 1 < len(old_angles) else 2 * math.pi
                a, b = previous[j], previous[(j + 1) % len(previous)]
                sector = [a]
                for angle in angles:
                    if start < angle < end:
                        t = (angle - start) / (end - start)
                        sector.append(add(points[a] + (points[b] - points[a]) * t))
                inner.extend(sector)
                # Subdivide the parent's edge too: all cells see exactly the
                # same T-junction vertices, including on their end caps.
                parent = cells[owners[j]]
                pos = parent.index(a)
                parent[pos + 1:pos + 1] = sector[1:]
        else:
            inner = [0] * count
        outer = []
        last = band == len(counts) - 1
        radius = reach if last else core * ((band + 1) / (len(counts) - 1)) ** 1.65
        prev_radius = core * (band / max(1, len(counts) - 1)) ** 1.65
        jitter = min(0.08 + 0.4 * variation + 0.1 * chaos,
                     0.4 * (radius - prev_radius) / radius)
        for j, angle in enumerate(angles):
            left = angle - angles[j - 1] if j else 2 * math.pi - angles[-1]
            right = angles[j + 1] - angle if j + 1 < count else 2 * math.pi - angle
            th = angle + rng.uniform(-1, 1) * min(left, right) * 0.16 * chaos
            r = radius * (1 + rng.uniform(-1, 1) * jitter) if not last else radius
            outer.append(add(np.array((math.cos(th), math.sin(th))) * r))
        owners = []
        for j in range(count):
            nxt = (j + 1) % count
            poly = [inner[j], outer[j], outer[nxt]]
            if band:
                poly.append(inner[nxt])
            owners.append(len(cells))
            cells.append(poly)
        previous, old_angles = outer, list(angles)
    return _broken_web(points, cells, core, rng, variation, chaos)


def _broken_web(points, cells, scale, rng, variation, chaos):
    """Interrupted cross cracks and shared crooked edges, rather than a target.

    Joining a few cells across a ring leaves large L-shaped/pointed shards.
    Edge polylines exist once and are inserted in both neighbours in reverse
    order: even the irregular fragments still fit without overlaps or holes.
    """
    if chaos <= 0:
        return points, cells
    edges = {}
    for i, poly in enumerate(cells):
        for a, b in zip(poly, poly[1:] + poly[:1]):
            edges.setdefault(tuple(sorted((a, b))), []).append((i, a, b))
    used = set()
    for owners in edges.values():
        if len(owners) != 2:
            continue
        (i, a, b), (j, _b, _a) = owners
        if i in used or j in used:
            continue
        d = points[b] - points[a]
        mid = (points[a] + points[b]) * 0.5
        length, radius = np.linalg.norm(d), np.linalg.norm(mid)
        if radius < 1e-9 or radius > 1.7 * scale or length < 1e-9:
            continue
        radial = abs(float(d @ mid)) / (length * radius)
        if radial > 0.5 or rng.random() > chaos * (0.22 + 0.2 * variation):
            continue
        A, B = cells[i], cells[j]
        ia, ib = A.index(a), B.index(b)
        pa, pb = A[ia + 1:] + A[:ia + 1], B[ib + 1:] + B[:ib + 1]
        cells[i] = pa + pb[1:-1]
        cells[j] = None
        used.update((i, j))
    cells = [p for p in cells if p is not None]
    paths = {}
    for poly in cells:
        for a, b in zip(poly, poly[1:] + poly[:1]):
            key = tuple(sorted((a, b)))
            if key in paths:
                continue
            start, end = points[key[0]], points[key[1]]
            d = end - start
            length = float(np.linalg.norm(d))
            steps = min(48, max(1, int(math.ceil(length / max(0.22 * scale, 1e-9)))))
            normal = np.array((-d[1], d[0])) / max(length, 1e-12)
            amplitude = min(0.065 * length, 0.055 * scale) * chaos
            path = [key[0]]
            for k in range(1, steps):
                t = k / steps
                offset = rng.uniform(-1, 1) * amplitude * math.sin(math.pi * t)
                path.append(len(points))
                points.append(start + d * t + normal * offset)
            paths[key] = path + [key[1]]
    out = []
    for poly in cells:
        loop = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            path = paths[tuple(sorted((a, b)))]
            loop.extend(path[:-1] if a < b else list(reversed(path))[:-1])
        out.append(loop)
    return points, out


def _extrude(polygons, center, u, v, axis, bottom, top, eps):
    """One canonical vertex/face per contact, with outward cell winding."""
    nodes, lookup, cells = [], {}, []
    for poly in polygons:
        ids = []
        for p in poly:
            key = tuple(int(round(float(x) / eps)) for x in p)
            if key not in lookup:
                lookup[key] = len(nodes)
                nodes.append(p)
            vid = lookup[key]
            if not ids or vid != ids[-1]:
                ids.append(vid)
        if len(ids) > 1 and ids[0] == ids[-1]:
            ids.pop()
        if len(ids) >= 3:
            cells.append(ids)
    cx = Complex()
    cx.n_cells = n = len(cells)
    for p in nodes:
        base = center + u * float(p[0]) + v * float(p[1])
        cx.verts.extend((base + axis * bottom, base + axis * top))
    edges = {}
    seeds = []
    for i, poly in enumerate(cells):
        cx.faces[(i, n, 0)] = [2 * vid for vid in reversed(poly)]
        cx.faces[(i, n + 1, 0)] = [2 * vid + 1 for vid in poly]
        mid = np.mean([nodes[vid] for vid in poly], axis=0)
        seeds.append(center + u * float(mid[0]) + v * float(mid[1]) + axis * ((bottom + top) * 0.5))
        for a, b in zip(poly, poly[1:] + poly[:1]):
            edges.setdefault(tuple(sorted((a, b))), []).append((i, a, b))
    for k, uses in enumerate(edges.values()):
        i, a, b = uses[0]
        other = uses[1][0] if len(uses) == 2 else n + 2 + k
        cx.faces[(i, other, k + 1)] = [2 * a, 2 * b, 2 * b + 1, 2 * a + 1]
    cx.open_cells = 0
    return cx, seeds


def glass(verts, center, axis, count, rng, variation, chaos, margin):
    """Pane web, rotation independent, dense at the blow and sparse at the rim.

    Only the last enclosing ring adapts to the model's extent. Interior rings
    have common physical radii even when the blow is near a corner: scaling
    each spoke by its own reach destroys the radial cracks.
    """
    a = Vector(axis).normalized()
    ref = Vector((0, 0, 1)) if abs(a.z) < 0.9 else Vector((1, 0, 0))
    u = a.cross(ref).normalized()
    v = a.cross(u)
    spin = rng.random() * 2 * math.pi
    u, v = u * math.cos(spin) + v * math.sin(spin), v * math.cos(spin) - u * math.sin(spin)
    D = np.asarray(verts, dtype=np.float64) - np.array(center)
    Q = np.column_stack((D @ np.array(u), D @ np.array(v)))
    lo, hi = Q.min(axis=0), Q.max(axis=0)
    hull = _hull(Q)
    extent = float(np.linalg.norm(hi - lo))
    eps = max(extent * 1e-8, 1e-10)
    reach = 3.5 * (float(np.linalg.norm(Q, axis=1).max()) + margin)
    core = 0.36 * float((hi - lo).min())
    along = D @ np.array(a)
    layout_seed = rng.getrandbits(64)
    budget = max(2, int(count))
    polygons = []
    # A corner blow clips away sectors on the short side of the pane. Estimate
    # the surviving cells before any expensive Boolean and replenish those,
    # rather than reducing the visible piece count by half.
    for _ in range(5):
        nodes, cells = _web(budget, reach, core, random.Random(layout_seed), variation, chaos)
        polygons = []
        visible = 0
        for cell in cells:
            raw = [nodes[vid] for vid in cell]
            inside = _clip_hull(raw, hull)
            if len(inside) >= 3 and _area(inside) > eps * extent:
                visible += 1
            padded = _clip(raw, lo - margin, hi + margin)
            if len(padded) >= 3 and _area(padded) > eps * extent:
                polygons.append(padded)
        if 0.94 * count <= visible <= 1.08 * count or visible == 0:
            break
        budget = max(2, min(1000, int(round(budget * count / visible))))
    return _extrude(polygons, Vector(center), u, v, a,
                    float(along.min()) - margin, float(along.max()) + margin, eps)


def clean_collapsed_faces(me, epsilon):
    """Close an extruded crack face that rounded down to a line after Boolean.

    Simply deleting/dissolving the zero-area face opens the solid: one side
    owns a long edge, the other a subdivided path along the same line. Split
    the long edge and weld matching path vertices, retaining both neighbours
    and their interpolated UVs. This acts on the Boolean output only; the
    original mesh is untouched, including when the empty face is a clipped
    zero-area portion of its skin.
    """
    bm = bmesh.new()
    bm.from_mesh(me)
    cut = bm.faces.layers.bool.get("slicer_cut")
    if cut is None:
        bm.free()
        return 0
    boundaries = sum(e.is_boundary for e in bm.edges)
    nonmanifold = sum(len(e.link_faces) > 2 for e in bm.edges)
    repaired = 0
    for face in list(bm.faces):
        if not face.is_valid or face.calc_area() > epsilon * epsilon:
            continue
        edge = max(face.edges, key=lambda e: e.calc_length())
        start, end = edge.verts
        direction = end.co - start.co
        length2 = direction.length_squared
        if length2 <= epsilon * epsilon:
            continue
        ring = list(face.verts)
        i = ring.index(start)
        path = ring[i:] + ring[:i]
        if path[1] == end:
            path = [path[0]] + list(reversed(path[1:]))
        if path[-1] != end:
            continue
        previous = 0.0
        valid = True
        for vert in path[1:-1]:
            offset = vert.co - start.co
            t = offset.dot(direction) / length2
            if not previous < t < 1.0 or (offset - direction * t).length > epsilon:
                valid = False
                break
            previous = t
        if not valid:
            continue
        bm.faces.remove(face)
        targets = {}
        cursor = start
        for vert in path[1:-1]:
            span = end.co - cursor.co
            t = (vert.co - cursor.co).dot(span) / span.length_squared
            _new_edge, new_vert = bmesh.utils.edge_split(edge, cursor, t)
            new_vert.co = vert.co
            targets[new_vert] = vert
            edge = next(e for e in new_vert.link_edges if end in e.verts)
            cursor = new_vert
        bmesh.ops.weld_verts(bm, targetmap=targets)
        repaired += 1
    if repaired and sum(e.is_boundary for e in bm.edges) == boundaries and sum(
            len(e.link_faces) > 2 for e in bm.edges) <= nonmanifold:
        bm.normal_update()
        bm.to_mesh(me)
        me.update()
    else:
        repaired = 0
    bm.free()
    return repaired
