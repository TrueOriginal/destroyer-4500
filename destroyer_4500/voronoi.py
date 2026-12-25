# SPDX-License-Identifier: GPL-3.0-or-later
"""Voronoi cells built as ONE shared complex, so that warped cells still mate.

Cell Fracture builds every cell on its own, as a convex hull with a pinch of
random jitter. Two neighbours then own two separate copies of the face between
them, and nothing but luck keeps those copies identical. That is fine while the
faces are flat; the moment they are bent, two copies bend differently and the
shards open gaps and dig into each other.

Here every Voronoi vertex, every subdivided edge and every face exists once.
A cell is only a list of the faces that bound it. Bending the shared points
bends both sides of every face identically, so the cutters are watertight and
mate exactly by construction.

Face membership is decided geometrically - a vertex belongs to every seed that
is (to tolerance) nearest to it - rather than by trusting which cell happened to
report it. Both neighbours therefore derive the same polygon for their shared
face from the same rule, which is what keeps the complex consistent when two
cells' float arithmetic disagrees in the last digit.
"""

import math

import numpy as np
from mathutils import Matrix, Vector, geometry, kdtree


class Complex:
    """verts: canonical positions (working space).
    faces: {(a, b): [vid...]} polygon CCW around the normal pointing a -> b.
           a, b are cell indices; ids >= n_cells are exterior faces.
           Explicit crack graphs may use (a, b, segment) for several planar
           faces between the same neighbours.
    """

    def __init__(self):
        self.verts = []
        self.faces = {}
        self.n_cells = 0

    def cell_faces(self, i):
        return [k for k in self.faces if i in k[:2]]


def _box_planes(lo, hi):
    # n . x + d <= 0 is inside
    return [
        (Vector((1.0, 0.0, 0.0)), -hi.x), (Vector((-1.0, 0.0, 0.0)), lo.x),
        (Vector((0.0, 1.0, 0.0)), -hi.y), (Vector((0.0, -1.0, 0.0)), lo.y),
        (Vector((0.0, 0.0, 1.0)), -hi.z), (Vector((0.0, 0.0, -1.0)), lo.z),
    ]


def _solve_vertex(approx, members, ps, box, n):
    """The point equidistant to the member seeds and on the member box sides.

    Least squares on the defining equations, in Python (double) floats. Falls
    back to the averaged float32 copies when the system is degenerate.
    """
    cells = sorted(m for m in members if m < n)
    rows = []
    if cells:
        r = ps[cells[0]]
        rr = r.x * r.x + r.y * r.y + r.z * r.z
        for k in cells[1:]:
            q = ps[k]
            rows.append(((2.0 * (q.x - r.x), 2.0 * (q.y - r.y), 2.0 * (q.z - r.z)),
                         q.x * q.x + q.y * q.y + q.z * q.z - rr))
    for m in members:
        if m >= n:
            nrm, d = box[m - n]
            rows.append(((nrm.x, nrm.y, nrm.z), -d))
    if len(rows) < 3:
        return approx
    # normal equations
    A = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    for (a0, a1, a2), c in rows:
        a = (a0, a1, a2)
        for i in range(3):
            b[i] += a[i] * c
            for j in range(3):
                A[i][j] += a[i] * a[j]
    # Gaussian elimination with partial pivoting
    M = [A[i][:] + [b[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r_: abs(M[r_][col]))
        if abs(M[piv][col]) < 1e-18:
            return approx
        M[col], M[piv] = M[piv], M[col]
        for r_ in range(3):
            if r_ != col:
                f = M[r_][col] / M[col][col]
                for c_ in range(col, 4):
                    M[r_][c_] -= f * M[col][c_]
    x = Vector((M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]))
    if (x - approx).length > 1e-2 * (1.0 + approx.length):
        return approx
    return x


def build(seeds, lo, hi, metric=None, log=None):
    """Voronoi complex of `seeds` inside the box [lo, hi] (working space).

    metric: optional 3x3 matrix. Cells are Voronoi cells of metric @ x, which
    stretches them: a metric that shrinks one axis makes cells long along it.
    """
    n = len(seeds)
    M = metric if metric is not None else Matrix.Identity(3)
    Minv = M.inverted()
    ps = [M @ s for s in seeds]
    corners = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y)
               for z in (lo.z, hi.z)]
    mc = [M @ c for c in corners]
    mlo = Vector([min(c[i] for c in mc) for i in range(3)])
    mhi = Vector([max(c[i] for c in mc) for i in range(3)])
    diag = (mhi - mlo).length
    box = _box_planes(mlo, mhi)

    kd = kdtree.KDTree(n)
    for k, p in enumerate(ps):
        kd.insert(p, k)
    kd.balance()

    # ---- 1. every cell's polytope, the way Cell Fracture finds it, keeping
    #         track of WHICH neighbour each plane belongs to
    raw = []        # (position, member set from the planes it lies on)
    for i, p in enumerate(ps):
        near = kd.find_n(p, min(n, 2))
        # Work in a frame where this cell is about one unit across:
        # points_in_planes has ABSOLUTE epsilons, which are far too coarse for
        # a cell a hundred times smaller than the model.
        dnn = near[1][2] if len(near) > 1 else diag
        f = 1.0 / max(dnn, 1e-9 * diag)
        planes = []
        owners = []
        for s, (nrm, d) in enumerate(box):
            planes.append(Vector((nrm.x, nrm.y, nrm.z, (d + nrm.dot(p)) * f)))
            owners.append(n + s)
        verts = []
        dmax = 1e30
        for q, j, dist in kd.find_n(p, n):
            if j == i:
                continue
            if dist > dmax:
                break
            if dist < 1e-9 * diag:
                continue
            nrm = (q - p) / dist
            planes.append(Vector((nrm.x, nrm.y, nrm.z, -dist * 0.5 * f)))
            owners.append(j)
            verts, used = geometry.points_in_planes(planes)
            if not verts:
                break
            used = sorted(set(used))
            if len(used) != len(planes):
                planes = [planes[k] for k in used]
                owners = [owners[k] for k in used]
            dmax = 2.0 * max(v.length for v in verts) / f
        if not verts:
            verts, _u = geometry.points_in_planes(planes)
        for v in verts:
            # Which planes make this vertex: the three with the smallest
            # residual, plus any other that is just as close (a vertex where
            # four or more cells meet). Scale-free on purpose - an absolute
            # tolerance is too loose for a tiny cell and too tight for a big one.
            res = sorted((abs(pl.x * v.x + pl.y * v.y + pl.z * v.z + pl.w), ow)
                         for pl, ow in zip(planes, owners))
            lim = max(res[2][0] * 50.0, 1e-7) if len(res) >= 3 else 0.0
            m = {i}
            for k, (r, ow) in enumerate(res):
                if k < 3 or r <= lim:
                    m.add(ow)
            raw.append((v / f + p, m))

    # ---- 2. the copies of one vertex are recognised by WHO MEETS THERE, not
    #         by where float32 put them: at an ill-conditioned vertex (nearly
    #         regular seeds) the copies from different cells can disagree by
    #         more than any sane distance tolerance.
    by_set = {}
    for v, m in raw:
        by_set.setdefault(frozenset(m), []).append(v)
    cand_m = []
    cand_p = []
    for m, lst in by_set.items():
        approx = sum(lst, Vector()) / len(lst)
        cand_m.append(set(m))
        cand_p.append(_solve_vertex(approx, m, ps, box, n))

    # ---- 3. vertices where more cells meet than any one cell reported come
    #         out as several member sets at one exact position: merge those
    eps = 1e-6 * diag
    kv = kdtree.KDTree(len(cand_p))
    for k, v in enumerate(cand_p):
        kv.insert(v, k)
    kv.balance()
    parent = list(range(len(cand_p)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for k, v in enumerate(cand_p):
        for _co, j, _d in kv.find_range(v, eps):
            ra, rb = find(k), find(j)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    for k in range(len(cand_p)):
        groups.setdefault(find(k), []).append(k)
    canon = []
    members = []
    for g in groups.values():
        m = set()
        for k in g:
            m |= cand_m[k]
        members.append(m)
        if len(g) == 1:
            canon.append(cand_p[g[0]])
        else:
            approx = sum((cand_p[k] for k in g), Vector()) / len(g)
            canon.append(_solve_vertex(approx, m, ps, box, n))

    # ---- 4. faces = vertices shared by a pair, ordered around the face
    by_pair = {}
    for vid, m in enumerate(members):
        ms = sorted(m)
        for x in range(len(ms)):
            for y in range(x + 1, len(ms)):
                a, b = ms[x], ms[y]
                if a >= n and b >= n:
                    continue
                by_pair.setdefault((a, b), []).append(vid)

    cx = Complex()
    cx.n_cells = n
    cx.verts = [Minv @ v for v in canon]
    for (a, b), vids in by_pair.items():
        if len(vids) < 3:
            continue
        if b < n:
            normal = (ps[b] - ps[a]).normalized()
        else:
            normal = box[b - n][0].copy()
        pts = [canon[v] for v in vids]
        c = sum(pts, Vector()) / len(pts)
        u = (pts[0] - c)
        u = (u - normal * u.dot(normal))
        if u.length < 1e-12:
            continue
        u.normalize()
        w = normal.cross(u)
        order = sorted(range(len(vids)),
                       key=lambda k: math.atan2((pts[k] - c).dot(w), (pts[k] - c).dot(u)))
        poly = [vids[k] for k in order]
        cx.faces[(a, b)] = poly

    # ---- 5. sanity: every cell must be closed
    bad = 0
    for i in range(n):
        uses = {}
        for key in cx.cell_faces(i):
            poly = cx.faces[key]
            for k in range(len(poly)):
                e = tuple(sorted((poly[k], poly[(k + 1) % len(poly)])))
                uses[e] = uses.get(e, 0) + 1
        if any(c != 2 for c in uses.values()):
            bad += 1
    cx.open_cells = bad
    if log and bad:
        log("voronoi: %d of %d cells not closed before tessellation" % (bad, n))
    return cx


# --------------------------------------------------------------------------
# tessellation
# --------------------------------------------------------------------------

def _newell(pts):
    n = Vector((0.0, 0.0, 0.0))
    for k in range(len(pts)):
        a = pts[k]
        b = pts[(k + 1) % len(pts)]
        n.x += (a.y - b.y) * (a.z + b.z)
        n.y += (a.z - b.z) * (a.x + b.x)
        n.z += (a.x - b.x) * (a.y + b.y)
    return n.normalized()


def _lattice(ring2, h, o, ax, ay, near_box, band=None):
    """Hex-lattice points inside the polygon, at least 0.45h from its rim,
    with their rim distance. Vectorised: a big face far from the model can
    hold tens of thousands of candidate points, and a per-point Python loop
    over a hundred rim edges is what used to take seconds.

    band = (mask_fn, h_fine): inside the band (near the model's surface, where
    rounded edges are shaped) the coarse points are replaced by a lattice of
    spacing h_fine, so the fillet's arc has points to bend."""
    pts = _lattice_one(ring2, h, o, ax, ay, near_box)
    if band is None or not pts:
        return pts
    mask_fn, hf = band
    O, AX, AY = np.array(o), np.array(ax), np.array(ay)
    Q = np.array([(x, y) for x, y, _d in pts])
    P3 = O + np.outer(Q[:, 0], AX) + np.outer(Q[:, 1], AY)
    inb = mask_fn(P3)
    if not inb.any():
        return pts
    kept = [p for p, b in zip(pts, inb) if not b]
    # fine lattice only over the part of the face the band touches
    bq = Q[inb]
    lo2 = bq.min(axis=0) - h
    hi2 = bq.max(axis=0) + h
    R = np.array(ring2, dtype=np.float64)
    sub = np.array([[max(lo2[0], R[:, 0].min()), max(lo2[1], R[:, 1].min())],
                    [min(hi2[0], R[:, 0].max()), min(hi2[1], R[:, 1].max())]])
    fine = _lattice_one(ring2, hf, o, ax, ay, near_box, window=sub)
    if not fine:
        return kept
    F = np.array([(x, y) for x, y, _d in fine])
    F3 = O + np.outer(F[:, 0], AX) + np.outer(F[:, 1], AY)
    fin = mask_fn(F3)
    F = F[fin]
    fd = [d for (_x, _y, d), b in zip(fine, fin) if b]
    if kept and len(F):
        K = np.array([(x, y) for x, y, _d in kept])
        dmin = np.full(len(F), np.inf)
        for s in range(0, len(K), 2048):
            dd = np.sqrt(((F[:, None, :] - K[None, s:s + 2048, :]) ** 2).sum(axis=2)).min(axis=1)
            dmin = np.minimum(dmin, dd)
        far = dmin > 0.5 * h
        F = F[far]
        fd = [d for d, f in zip(fd, far) if f]
    return kept + [(float(x), float(y), float(d)) for (x, y), d in zip(F, fd)]


def _lattice_one(ring2, h, o, ax, ay, near_box, window=None):
    R = np.array(ring2, dtype=np.float64)
    x0, y0 = R[:, 0].min(), R[:, 1].min()
    x1, y1 = R[:, 0].max(), R[:, 1].max()
    if window is not None:
        x0, y0 = window[0]
        x1, y1 = window[1]
        if x1 <= x0 or y1 <= y0:
            return []
    dy = h * 0.8660254
    ys = np.arange(y0 + dy * 0.5, y1, dy)
    if len(ys) == 0:
        return []
    rows = []
    for r, y in enumerate(ys):
        xr = np.arange(x0 + (h * 0.5 if r % 2 else 0.0) + h * 0.25, x1, h)
        if len(xr):
            rows.append(np.stack([xr, np.full(len(xr), y)], axis=1))
    if not rows:
        return []
    Q = np.concatenate(rows)
    # cheap cull first: the point must lie in the model's (padded) box
    if near_box is not None:
        lo, hi = near_box
        O = np.array(o)
        AX = np.array(ax)
        AY = np.array(ay)
        P3 = O + np.outer(Q[:, 0], AX) + np.outer(Q[:, 1], AY)
        keep = np.all((P3 >= np.array(lo)) & (P3 <= np.array(hi)), axis=1)
        Q = Q[keep]
        if len(Q) == 0:
            return []
    A = R
    B = np.roll(R, -1, axis=0)
    out_pts = []
    # chunks keep the point x edge matrices small
    for s in range(0, len(Q), 4096):
        q = Q[s:s + 4096]
        qx = q[:, 0:1]
        qy = q[:, 1:2]
        ay_, by_ = A[:, 1][None, :], B[:, 1][None, :]
        ax_, bx_ = A[:, 0][None, :], B[:, 0][None, :]
        cross = (ay_ > qy) != (by_ > qy)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = ax_ + (qy - ay_) * (bx_ - ax_) / (by_ - ay_)
        inside = (np.count_nonzero(cross & (qx < xint), axis=1) % 2) == 1
        if not inside.any():
            continue
        q = q[inside]
        e = B - A
        L2 = np.maximum((e ** 2).sum(axis=1), 1e-30)
        t = ((q[:, None, :] - A[None, :, :]) * e[None, :, :]).sum(axis=2) / L2[None, :]
        t = np.clip(t, 0.0, 1.0)
        c = A[None, :, :] + t[:, :, None] * e[None, :, :]
        d = np.sqrt(((q[:, None, :] - c) ** 2).sum(axis=2)).min(axis=1)
        ok = d > 0.45 * h
        for (x, y), dr in zip(q[ok], d[ok]):
            out_pts.append((float(x), float(y), float(dr)))
    return out_pts


def _edge_params(A, B, L, h, band):
    """Where to split an edge: every h, and every h_fine where the edge runs
    through the band. Decided from the edge alone, so all faces sharing it
    agree."""
    m = max(1, int(math.ceil(L / h - 1e-6)))
    coarse = [k / m for k in range(1, m)]
    if band is None:
        return coarse
    mask_fn, hf = band
    mf = max(1, int(math.ceil(L / hf - 1e-6)))
    if mf <= m:
        return coarse
    tf = np.arange(1, mf) / mf
    P = np.array(A)[None, :] + np.outer(tf, np.array(B) - np.array(A))
    inb = mask_fn(P)
    if not inb.any():
        return coarse
    out = [float(x) for x in tf[inb]]
    step = 0.5 * hf / L
    for c in coarse:
        # keep coarse points away from the band, and clear of the fine ones
        if not out or min(abs(c - x) for x in out) > step + (h / L) * 0.5:
            out.append(c)
    return sorted(out)


class Tessellation:
    """Triangulated complex. Positions in `pos`; per face: triangles as global
    ids plus the face's own 2D coordinates of every vertex it uses (for UVs)."""

    def __init__(self):
        self.pos = []
        self.tris = {}      # face key -> [(v0, v1, v2), ...]  CCW around a->b
        self.uv2d = {}      # face key -> {vid: (x, y)}
        self.fid = {}       # face key -> small int id
        self.normal = {}    # face key -> unit normal (a -> b)
        self.inner = {}     # face key -> [(vid, distance to the face's rim)]
        self.rings = {}     # face key -> ordered boundary vertex ids
        self.edge_paths = {}  # canonical complex edge -> shared subdivided path


def tessellate(cx, h, near_box=None, near_point=None, band=None):
    """Subdivide every edge and face of the complex to spacing ~h.

    h None or <= 0: keep faces as they are (fan-free CDT of the polygon only).
    near_box: (lo, hi) - edges/faces outside it are left coarse.
    near_point: callable(Vector) -> bool, whether a lattice point is worth
    keeping (near or inside the model).
    """
    T = Tessellation()
    T.pos = [v.copy() for v in cx.verts]
    fine = h is not None and h > 0.0

    def in_box(a, b):
        if near_box is None:
            return True
        lo, hi = near_box
        for i in range(3):
            if max(a[i], b[i]) < lo[i] or min(a[i], b[i]) > hi[i]:
                return False
        return True

    edge_pts = {}

    def edge_points(u, v):
        key = (u, v) if u < v else (v, u)
        pts = edge_pts.get(key)
        if pts is None:
            A, B = T.pos[key[0]], T.pos[key[1]]
            L = (B - A).length
            pts = []
            if fine and in_box(A, B):
                ts = _edge_params(A, B, L, h, band)
                for tk in ts:
                    T.pos.append(A + (B - A) * tk)
                    pts.append(len(T.pos) - 1)
            edge_pts[key] = pts
        return pts if u < v else list(reversed(pts))

    for fi, (key, poly) in enumerate(sorted(cx.faces.items())):
        T.fid[key] = fi
        ring = []
        for k in range(len(poly)):
            u, v = poly[k], poly[(k + 1) % len(poly)]
            ring.append(u)
            ring.extend(edge_points(u, v))
        P = [T.pos[v] for v in ring]
        T.rings[key] = list(ring)
        nrm = _newell([T.pos[v] for v in poly])
        o = T.pos[poly[0]]
        ax = (T.pos[poly[1]] - o)
        ax = (ax - nrm * ax.dot(nrm)).normalized()
        ay = nrm.cross(ax)
        ring2 = [((p - o).dot(ax), (p - o).dot(ay)) for p in P]

        coords = [Vector(c) for c in ring2]
        ids = list(ring)
        inner = []
        T.normal[key] = nrm
        if fine:
            xs = [c[0] for c in ring2]
            ys = [c[1] for c in ring2]
            fa = max(xs) - min(xs)
            fb = max(ys) - min(ys)
            if fa > h * 0.9 or fb > h * 0.9:
                lo3 = [min(p[i] for p in P) for i in range(3)]
                hi3 = [max(p[i] for p in P) for i in range(3)]
                if in_box(Vector(lo3), Vector(hi3)):
                    for x, y, dr in _lattice(ring2, h, o, ax, ay, near_box, band):
                        p3 = o + ax * x + ay * y
                        if near_point is None or near_point(p3):
                            T.pos.append(p3)
                            ids.append(len(T.pos) - 1)
                            coords.append(Vector((x, y)))
                            inner.append((ids[-1], dr))

        n_ring = len(ring)
        # constraint face must be CCW in 2D; our 2D frame has +z = normal, and
        # the polygon is CCW around the normal, so the ring already is.
        out = geometry.delaunay_2d_cdt(coords, [], [list(range(n_ring))], 1,
                                       1e-9 * max(1.0, h if fine else 1.0))
        vco, _e, faces2, orig_v, _oe, _of = out
        remap = []
        for k, ov in enumerate(orig_v):
            if ov:
                remap.append(ids[ov[0]])
            else:
                c = vco[k]
                T.pos.append(o + ax * c[0] + ay * c[1])
                ids.append(len(T.pos) - 1)
                remap.append(ids[-1])
        tris = []
        for f in faces2:
            if len(f) != 3:
                # CDT may return polygons for output types other than 0/1;
                # fan them (they are convex pieces)
                for t in range(1, len(f) - 1):
                    tris.append((remap[f[0]], remap[f[t]], remap[f[t + 1]]))
            else:
                tris.append((remap[f[0]], remap[f[1]], remap[f[2]]))
        # orient CCW around the face normal
        fixed = []
        for a, b, c in tris:
            nn = (T.pos[b] - T.pos[a]).cross(T.pos[c] - T.pos[a])
            if nn.dot(nrm) < 0.0:
                fixed.append((a, c, b))
            else:
                fixed.append((a, b, c))
        T.tris[key] = fixed
        T.inner[key] = inner
        uvmap = {}
        for k, vid in enumerate(ids):
            if k < len(coords):
                uvmap[vid] = (coords[k][0], coords[k][1])
        for vid in set(v for t in fixed for v in t):
            if vid not in uvmap:
                p = T.pos[vid] - o
                uvmap[vid] = (p.dot(ax), p.dot(ay))
        T.uv2d[key] = uvmap
    T.edge_paths = {key: [key[0]] + pts + [key[1]] for key, pts in edge_pts.items()}
    return T


def finalize(T, n_cells):
    """Array views of the finished tessellation, built once.

    Assembling a cell by walking every face of the complex and every corner
    in Python cost O(cells x faces) and was most of the run time. Here each
    face's triangles and per-corner UVs become arrays, and each cell gets the
    list of its faces, so a cell is a handful of array concatenations.
    """
    T.P = np.array([(p.x, p.y, p.z) for p in T.pos], dtype=np.float64)
    T.tri_arr = {}
    T.tri_uv = {}
    T.by_cell = [[] for _ in range(n_cells)]
    for key, tris in T.tris.items():
        if not tris:
            continue
        T.tri_arr[key] = np.array(tris, dtype=np.int64).reshape(-1, 3)
        m = T.uv2d.get(key, {})
        T.tri_uv[key] = np.array([[m.get(g, (0.0, 0.0)) for g in t] for t in tris],
                                 dtype=np.float64).reshape(-1, 3, 2)
        a, b = key[:2]
        if a < n_cells:
            T.by_cell[a].append((key, False))
        if b < n_cells:
            T.by_cell[b].append((key, True))     # seen from b: reversed winding


def cell_triangles(T, cx, i):
    """Outward-facing triangles of cell i as (global ids, face key)."""
    out = []
    for key, tris in T.tris.items():
        if key[0] == i:
            for t in tris:
                out.append((t, key))
        elif key[1] == i:
            for a, b, c in tris:
                out.append(((a, c, b), key))
    return out
