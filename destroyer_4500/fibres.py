# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact piecewise-affine fibre cuts: preserve teeth without flattening them.

Every octave's knot planes subdivide the entire shared complex. The axial
shear is affine on each resulting polygon, so its triangles cannot fold at
acute Voronoi corners as independently sampled face grids did.
"""
import math

import numpy as np
from mathutils import Vector

from . import voronoi as VO


def _split(poly, normal, offset):
    distance = np.asarray(poly) @ normal + offset
    eps = 1e-10
    if distance.min() >= -eps or distance.max() <= eps:
        return [poly]
    low, high = [], []
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        da, db = distance[i], distance[(i + 1) % len(poly)]
        if da <= eps:
            low.append(a)
        if da >= -eps:
            high.append(a)
        if (da < -eps and db > eps) or (da > eps and db < -eps):
            point = a + (b - a) * (da / (da - db))
            low.append(point)
            high.append(point)
    return [p for p in (low, high) if len(p) >= 3]


def _triangles(ids, positions, normal):
    """Convex ears, retaining even collinear shared boundary knots."""
    ring = list(ids)
    result = []
    origin = positions[ring[0]]
    span = np.ptp(np.asarray([positions[i] for i in ring]), axis=0)
    epsilon = 1e-14 * max(float(span @ span), 1e-30)
    area = sum(float(np.cross(positions[a] - origin, positions[b] - origin) @ normal)
               for a, b in zip(ring, ring[1:] + ring[:1]))
    while len(ring) > 3:
        ears = []
        for i, b in enumerate(ring):
            a, c = ring[i - 1], ring[(i + 1) % len(ring)]
            size = float(np.cross(positions[b] - positions[a], positions[c] - positions[a]) @ normal)
            # Do not leave a last collinear chain: its boundary knots must
            # appear in real triangles, rather than be silently skipped.
            if size > epsilon and area - size > epsilon:
                ears.append((size, i, (a, b, c)))
        if not ears:
            return []
        size, index, tri = max(ears)
        result.append(tri)
        del ring[index]
        area -= size
    if area > epsilon:
        result.append(tuple(ring))
    return result


def tessellate(cx, warp):
    T = VO.Tessellation()
    base = np.asarray([tuple(v) for v in cx.verts], dtype=np.float64)
    families = []
    ny, nz = np.asarray(warp.to_noise[1], dtype=np.float64), np.asarray(warp.to_noise[2], dtype=np.float64)
    oy, oz = float(warp.offset.y), float(warp.offset.z)
    for _ in range(warp.octaves):
        families.extend(((ny.copy(), oy), (nz.copy(), oz), (ny + nz, oy + oz)))
        ny, nz = ny * warp.lacunarity, nz * warp.lacunarity
        oy, oz = oy * warp.lacunarity + 19.19, oz * warp.lacunarity - 3.33
    positions = []
    by_position = {}

    def vertex(point):
        key = tuple(np.rint(point * 1e8).astype(np.int64))
        index = by_position.get(key)
        if index is None:
            index = len(positions)
            by_position[key] = index
            positions.append(point.copy())
        return index

    for key, ring in sorted(cx.faces.items()):
        polygon = [base[i] for i in ring]
        normal = np.asarray(VO._newell([Vector(p) for p in polygon]), dtype=np.float64)
        origin = polygon[0]
        ax = polygon[1] - origin
        ax -= normal * float(ax @ normal)
        ax /= max(float(np.linalg.norm(ax)), 1e-30)
        ay = np.cross(normal, ax)
        regions = [polygon]
        for direction, offset in families:
            split_regions = []
            for region in regions:
                distance = np.asarray(region) @ direction + offset
                first, last = math.floor(float(distance.min())) + 1, math.ceil(float(distance.max()))
                # Sweep parallel knots through the remaining high half only.
                # Rechecking every already finished low strip at every knot
                # was quadratic on a long, thin blade face.
                for knot in range(first, last):
                    parts = _split(region, direction, offset - knot)
                    if len(parts) == 2:
                        split_regions.append(parts[0])
                        region = parts[1]
                split_regions.append(region)
            regions = split_regions
        triangles = []
        for region in regions:
            ids = [vertex(p) for p in region]
            ids = [vid for i, vid in enumerate(ids) if vid != ids[i - 1]]
            if len(set(ids)) < 3:
                continue
            triangles.extend(_triangles(ids, positions, normal))
        T.tris[key] = triangles
        T.fid[key] = len(T.fid)
        T.normal[key] = Vector(normal)
        T.inner[key] = []
        T.rings[key] = [vertex(p) for p in polygon]
        used = set(v for tri in triangles for v in tri)
        T.uv2d[key] = {vid: (float((positions[vid] - origin) @ ax), float((positions[vid] - origin) @ ay))
                       for vid in used}
    T.pos = [Vector(p) for p in positions]
    return T
