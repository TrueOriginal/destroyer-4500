# SPDX-License-Identifier: GPL-3.0-or-later
"""Live relief on the break faces of pieces that are already cut.

The relief of a cut is shaped on the cutters, before the boolean, so changing
it there means cutting again. This layer works on the finished pieces
instead, and is cheap enough to follow a slider.

Every cutter point hands the pieces it ends up in a few numbers (point
attributes - the boolean carries them over, and gives the points it makes
where the cutter crosses the skin zeros):
  DIR   the direction its break face may move in: the Voronoi face's own
        normal (from the lower cell to the higher) or the drawn blade's - the
        SAME for both neighbours that share the face
  RIM   distance to the face's rim, where it meets the piece's other break
        faces; SKIN distance to the skin. 0 on both, and on the skin itself
  FINE  the cut's own fine relief at this point (the ripple), as it stands
Each piece also knows where its mesh sits in the family's common frame
(ORIGIN), so a vertex two neighbours share is the same point for both.

The relief is one height field over that frame, along DIR, faded out towards
the rims and the skin, plus the fine relief scaled. Both neighbours compute
it from the same numbers: their faces move together and still mate, and
neither the skin nor the outline of a crack moves. Positions are rebuilt
from the as-cut ones (BASE) on every change, so the sliders can go back and
forth; bake() keeps what is shown, unwraps the moved islands again and lays
the family's break square out anew.
"""

import math

import numpy as np
from mathutils import Vector, kdtree

DIR = "slicer_relief_dir"       # point, FLOAT_VECTOR: the shared direction
RIM = "slicer_relief_rim"       # point, FLOAT: distance to the face's rim, 0 = never moves
SKIN = "slicer_relief_skin"     # point, FLOAT: distance to the skin
FINE = "slicer_relief_fine"     # point, FLOAT_VECTOR: the cut's own fine relief here
BASE = "slicer_relief_base"     # point, FLOAT_VECTOR: as-cut position while the relief is live
ORIGIN = "slicer_frame_origin"  # object: this mesh's place in the family frame
UNIT = "slicer_relief_unit"     # object: the family's piece spacing, mesh units
GRID = "slicer_relief_grid"     # object: grid step of the break faces, mesh units
HAS_FINE = "slicer_relief_has_fine"   # object: the cut left a fine relief to scale

DEPTH_MAX = 0.7                 # bump height at «Глубина» 100%, of the bump size
SIZE_MIN, SIZE_MAX = 0.15, 1.2  # bump size at «Размер» 0 and 100%, of the piece spacing
GRID_SAMPLES = 2.2              # a bump needs this many grid steps, or it is noise
RIM_FADE = 0.25                 # the relief grows to full height this far from a rim (of the bump size)
SKIN_FADE = 0.2                 # ...and from the skin, but over no less than
SKIN_DEPTH = 0.6                # this much of its height: next to the skin a bump stays low
NEUTRAL = 1e-4                  # «Рябь» this close to 1 is the ripple as cut


# --------------------------------------------------------------------------
# noise: classic gradient noise, vectorised, the same on every machine
# --------------------------------------------------------------------------

_PERM = []
_STATS = []
_GRAD = np.array([(1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0),
                  (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
                  (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1)], dtype=np.float64)


def _perm():
    if not _PERM:
        p = np.random.RandomState(4500).permutation(256)
        _PERM.append(np.concatenate([p, p]).astype(np.int64))
    return _PERM[0]


def perlin(Q):
    """Gradient noise of the points Q (n x 3): smooth, zero on the integer
    lattice, roughly -1..1."""
    p = _perm()
    F = np.floor(Q)
    f = Q - F
    i = F.astype(np.int64) & 255
    u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    x, y, z = i[:, 0], i[:, 1], i[:, 2]

    def corner(dx, dy, dz):
        g = _GRAD[p[p[p[x + dx] + y + dy] + z + dz] % 12]
        return g[:, 0] * (f[:, 0] - dx) + g[:, 1] * (f[:, 1] - dy) + g[:, 2] * (f[:, 2] - dz)

    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    a = corner(0, 0, 0)
    b = corner(1, 0, 0)
    x0 = a + ux * (b - a)
    a = corner(0, 1, 0)
    b = corner(1, 1, 0)
    x1 = a + ux * (b - a)
    y0 = x0 + uy * (x1 - x0)
    a = corner(0, 0, 1)
    b = corner(1, 0, 1)
    x0 = a + ux * (b - a)
    a = corner(0, 1, 1)
    b = corner(1, 1, 1)
    x1 = a + ux * (b - a)
    y1 = x0 + uy * (x1 - x0)
    return y0 + uz * (y1 - y0)


def _stats():
    """Spread of the noise and mean of its ridged form, measured once: the
    field is scaled by them, so the sliders mean the same at any sharpness."""
    if not _STATS:
        Q = np.random.RandomState(7).uniform(-60.0, 60.0, (20000, 3))
        n = perlin(Q)
        sd = float(n.std())
        r = 1.0 - 2.0 * np.abs(n / (2.5 * sd))
        _STATS.append((sd, float(r.mean()), float(r.std())))
    return _STATS[0]


def field(Q, sharp, octaves):
    """Bumps of about unit height at unit wavelength. sharp 0: smooth rolling
    lumps; 1: ridged - knife-edge crests between hollows, the facets of a
    real break instead of ripples."""
    sd, r_mean, r_sd = _stats()
    total = np.zeros(len(Q))
    norm = 0.0
    amp = 1.0
    q = Q
    for _k in range(octaves):
        n = perlin(q) / (2.5 * sd)               # most of it within -1..1
        if sharp > 0.0:
            r = ((1.0 - 2.0 * np.abs(n)) - r_mean) * (0.4 / max(r_sd, 1e-9))
            n = (1.0 - sharp) * n + sharp * r
        total += amp * n
        norm += amp
        amp *= 0.5
        q = q * 2.07 + np.array((19.19, 7.77, -3.33))
    return total / norm


# --------------------------------------------------------------------------
# the family
# --------------------------------------------------------------------------

def meshes_of(obj, dense_key):
    """The meshes of a piece that carry its break faces: the shown one, and
    the full-detail one the live simplification keeps aside."""
    out = [obj.data]
    dense = obj.get(dense_key)
    if dense is not None and getattr(dense, "vertices", None) is not None:
        out.append(dense)
    return out


def capable(objects):
    """The pieces cut by a version that leaves the relief its frame."""
    return [o for o in objects if o.type == "MESH" and UNIT in o and ORIGIN in o]


def scale(objects):
    """(spacing, grid step) of a family, in mesh units: one value for all of
    it, or neighbours from different cuts would compute different bumps."""
    units = [float(o[UNIT]) for o in objects if UNIT in o]
    grids = [float(o.get(GRID, 0.0)) for o in objects if UNIT in o]
    return (max(units) if units else 0.0), (max(grids) if grids else 0.0)


def wavelength(size, unit, grid):
    """Bump size in mesh units, and whether the break faces' grid forced it
    up (smaller bumps than about two grid steps are noise, not relief)."""
    lam = unit * SIZE_MIN * (SIZE_MAX / SIZE_MIN) ** max(0.0, min(1.0, size))
    floor = GRID_SAMPLES * grid
    return max(lam, floor), floor > lam


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def heights(rest, rim, skin, depth, size, sharp, seed, unit, grid):
    """The relief at points `rest` of the family frame, `rim` and `skin`
    away from where it must vanish: height along their DIR, in mesh units."""
    lam, _clamped = wavelength(size, unit, grid)
    A = max(0.0, depth) * DEPTH_MAX * lam
    if A <= 0.0 or lam <= 0.0:
        return np.zeros(len(rest))
    # quick from the rims between break faces; from the skin over a way
    # that grows with the height, so a bump cannot poke out through it
    w = _smooth(rim / (RIM_FADE * lam)) * _smooth(skin / max(SKIN_FADE * lam, SKIN_DEPTH * A))
    # finer octaves only while the grid can still carry them
    octaves = 3 if grid <= 0.0 else \
        int(max(1, min(4, 1 + math.floor(math.log(max(lam / (2.5 * grid), 1.0), 2.07)))))
    rng = np.random.RandomState((int(seed) * 7919 + 101) % (2 ** 31))
    offset = rng.uniform(-200.0, 200.0, 3)
    return A * w * field(rest / lam + offset, max(0.0, min(1.0, sharp)), octaves)


def _read(me, name, width):
    a = me.attributes.get(name)
    if a is None or a.domain != "POINT":
        return None
    out = np.empty(len(me.vertices) * width, dtype=np.float32)
    a.data.foreach_get("vector" if width == 3 else "value", out)
    return out.reshape(-1, 3) if width == 3 else out


def _write_base(me, co):
    a = me.attributes.get(BASE) or me.attributes.new(BASE, "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", co.astype(np.float32).ravel())


def _drop_base(me):
    a = me.attributes.get(BASE)
    if a is not None:
        me.attributes.remove(a)


def _positions(me):
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def pending(objects, dense_key):
    """Some piece shows a relief that is not baked yet."""
    return any(me.attributes.get(BASE) is not None
               for o in objects if o.type == "MESH" for me in meshes_of(o, dense_key))


def update(objects, depth, size, sharp, ripple, seed, dense_key):
    """Rebuild the relief of one family's pieces from their as-cut positions:
    the new relief at `depth`, the cut's own ripple times `ripple`. Returns
    the number of vertices that moved."""
    family = capable(objects)
    unit, grid = scale(family)
    live = depth > 0.0 or abs(ripple - 1.0) > NEUTRAL
    moved = 0
    for obj in family:
        origin = np.array(tuple(obj[ORIGIN]), dtype=np.float64)
        for me in meshes_of(obj, dense_key):
            rim = _read(me, RIM, 1)
            if rim is None:
                continue
            idx = np.flatnonzero(rim > 0.0)
            base = _read(me, BASE, 3)
            if base is None:
                if not live or not len(idx):
                    continue
                base = _positions(me)
                _write_base(me, base)
            co = base.astype(np.float64)
            skin = _read(me, SKIN, 1)
            if live and len(idx) and skin is not None:
                sk = skin[idx].astype(np.float64)
                disp = np.zeros((len(idx), 3))
                d = _read(me, DIR, 3)
                if depth > 0.0 and d is not None:
                    h = heights(co[idx] + origin, rim[idx].astype(np.float64), sk, depth, size,
                                sharp, seed, unit, grid)
                    disp += d[idx].astype(np.float64) * h[:, None]
                fine = _read(me, FINE, 3)
                if abs(ripple - 1.0) > NEUTRAL and fine is not None:
                    # the ripple came with the cut, outline and all: changed,
                    # it eases in from the skin over a couple of grid steps
                    wf = _smooth(sk / max(2.0 * grid, 1e-12)) if grid > 0.0 else np.ones(len(idx))
                    disp += (ripple - 1.0) * fine[idx].astype(np.float64) * wf[:, None]
                co[idx] += disp
                moved += int(np.count_nonzero(np.abs(disp).max(axis=1) > 0.0))
            me.vertices.foreach_set("co", co.astype(np.float32).ravel())
            if not live:
                _drop_base(me)          # back as cut: nothing left to bake
            me.update()
    return moved


# --------------------------------------------------------------------------
# baking
# --------------------------------------------------------------------------

def _triangles(me):
    me.calc_loop_triangles()
    tv = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tv)
    return tv.reshape(-1, 3)


def untangle(family, dense_key, crossings, log=None, rounds=5):
    """Where a bump pokes through another face of its own piece (a sliver,
    a sharp wedge, the skin) halve the relief there, and drop it in the last
    round - at the same points of every piece, so the neighbours keep
    mating. Returns the points lowered."""
    lowered = 0
    eps = None
    for round_ in range(rounds):
        keep = 0.5 if round_ < rounds - 1 else 0.0
        bad = []
        meshes = []
        for obj in family:
            origin = np.array(tuple(obj[ORIGIN]), dtype=np.float64)
            for me in meshes_of(obj, dense_key):
                base = _read(me, BASE, 3)
                room = _read(me, RIM, 1)
                if base is None or room is None:
                    continue
                co = _positions(me).astype(np.float64)
                meshes.append((me, origin, base.astype(np.float64), co))
                F = _triangles(me)
                if not len(F):
                    continue
                hit = crossings(co, F)
                if not hit.any():
                    continue
                vs = np.unique(F[hit].ravel())
                moving = vs[(room[vs] > 0.0) & (np.abs(co[vs] - base[vs]).max(axis=1) > 0.0)]
                if len(moving):
                    bad.append(base[moving] + origin)
        if not bad:
            break
        pts = np.concatenate(bad)
        if eps is None:
            span = max((float(np.ptp(m[2], axis=0).max()) for m in meshes), default=1.0)
            eps = 1e-5 * max(span, 1e-9)
        tree = kdtree.KDTree(len(pts))
        for k, p in enumerate(pts):
            tree.insert(Vector(p), k)
        tree.balance()
        for me, origin, base, co in meshes:
            disp = co - base
            live = np.flatnonzero(np.abs(disp).max(axis=1) > 0.0)
            hit = [k for k in live if tree.find(Vector(base[k] + origin))[2] <= eps]
            if not hit:
                continue
            co[hit] = base[hit] + keep * disp[hit]
            me.vertices.foreach_set("co", co.astype(np.float32).ravel())
            me.update()
            lowered += len(hit)
    if lowered and log:
        log("рельеф опущен там, где бугор проходил сквозь кусок: %d точек" % lowered)
    return lowered


def bake(objects, dense_key, unwrap, crossings):
    """Keep the relief as it is shown: lower it where it would cut through a
    piece, forget the as-cut positions. Returns the meshes whose break faces
    moved (they need a fresh unwrap; `unwrap(meshes)` is called with them)."""
    family = capable(objects)
    untangle(family, dense_key, crossings)
    moved = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        for me in meshes_of(obj, dense_key):
            base = _read(me, BASE, 3)
            if base is None:
                continue
            if np.abs(_positions(me) - base).max(initial=0.0) > 0.0:
                moved.append(me)
            _drop_base(me)
    if moved:
        unwrap(moved)
    return moved
