# SPDX-License-Identifier: GPL-3.0-or-later
"""DESTROYER 4500 engine: one mesh object in, a set of mating pieces out.

Pipeline
  1. evaluated copy of the source (modifiers, shape keys applied), moved into a
     normalised WORKING space - diagonal 10 units - so every tolerance in here
     means the same thing for a 5 cm glass and a 50 m wall
  2. loose parts sorted: closed parts form the volume that gets cut; small
     open parts (eyes, buttons, stickers) are "decals" and ride along whole
  3. seeds inside the volume, laid out by the material's pattern
  4. shared cutter complex (Voronoi, or an explicit web for a glass pane),
     tessellated and bent by one fold-free warp
  5. one boolean per cell: piece = volume AND cell. The cell carries its own
     UVs and a "this is a cut face" flag, and the boolean hands both over
  6. shading, custom normals, UV packing into the tile left of the atlas
  7. back into the source's own space, parent and collections

The boolean never moves an artist's vertex; every new face comes from the
cutter. Only the explicit metal-bend stage deforms the skin near a tear.
"""

import math
import copy
import random
import time
import uuid

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, kdtree
from mathutils.bvhtree import BVHTree

from . import seeds as S
from . import patterns as PA
from . import metal as MT
from . import simplify as SP
from . import display as DP
from . import impacts as IP
from . import penetrate as PN
from . import fibres as FB
from . import budget as BG
from . import relief as RF
from . import unwrap as UW
from . import uvpack
from . import voronoi as VO
from . import warp as WP

CUT = "slicer_cut"          # face, BOOLEAN - kept on the pieces for the artist
FID = "slicer_fid"          # face, INT - temporary: which Voronoi face
SRCF = "slicer_srcface"     # face, INT - temporary: face of the original mesh
SEAM = "_slicer_seam"       # edge, BOOLEAN - temporary: unwrap seams
TAG = "slicer_piece"        # object prop: made by this addon
FAMILY = "slicer_family"    # object prop: shared by a source and its pieces
WORK = 10.0                 # working-space diagonal
TMP_COLL = "_slicer_tmp"

DETAIL_DIV = {"LOW": 2.2, "MEDIUM": 3.4, "HIGH": 5.0}
DETAIL_DIV_RELIEF = {"LOW": 1.2, "MEDIUM": 1.7, "HIGH": 2.5}
ROUND_WIDTH = 0.15          # fillet radius at "Края" 100%, as a fraction of piece spacing
BAND_DIV = {"LOW": 8.0, "MEDIUM": 12.0, "HIGH": 20.0}
FOLD_STATS = None           # debug: set to a dict to count cutter folds
TRI_BUDGET = {"LOW": 45000, "MEDIUM": 110000, "HIGH": 350000}


class Params:
    """Plain engine inputs, decoupled from the UI properties."""

    def __init__(self, **kw):
        self.pattern = "UNIFORM"        # UNIFORM RADIAL GRAIN (impact: see focus)
        self.pieces = 20
        self.variation = 0.5
        self.focus = 0.0
        self.impact = None              # world-space Vector or None
        self.impacts = ()               # immutable snapshots of object-marker recipes
        self.impact_radius = 0.0        # world radius; 0 preserves cursor auto radius
        self.impact_strength = 1.0
        self.clamp_impact = True
        self.style = "SOFT"
        self.roughness = 0.5
        self.bump_size = 0.5
        self.softness = 0.0
        self.detail = "MEDIUM"
        self.grain_axis = None          # the OBJECT's local axis (Vector), None = auto
        self.grain_length = 0.5
        self.chaos = 0.0                # 0 = even blunt pieces, 1 = random sharp ones
        self.crumple = 0.0              # metal: how much the torn edges bend and dent
        self.seed = 1
        self.flat_shading = False
        self.crease = 0.0               # radians; break-face crests sharper than this
        self.uv_margin = 0.004
        self.uv_tile = "LEFT"           # LEFT (U -1..0), RIGHT (UDIM 1002), UP (UDIM 1011)
        self.unwrap = "ANGLE_BASED"     # how the cutters are unwrapped (PLANAR = projection)
        self.inside_material = "SAME"   # SAME or NEW
        self.shell_thickness = 0.0      # fraction of model size, 0 = off
        self.keep_original = True
        self.simplify_cuts = True       # topology only, shared cutters, fixed positions
        self.cut_vertex_limit = 0       # added vertices in the WHOLE operation; 0 = unlimited
        # set by the budget loop in run(), not by the artist: the cut is
        # coarsened until it fits the limit instead of being refused
        self.coarse = 1.0               # extra multiplier on the cutter grid step
        self.flat_cuts = False          # last resort: no relief, warp or rounding at all
        self.vertex_target = 0.0        # estimated new vertices the cutters must fit; 0 = off
        self.budget_full_ok = 0.0       # keep full detail while the estimate is at most this
        self.max_chips = None           # ragged line: crumb cap under a limit; None = MAX_CHIPS
        self.eject_debris = True        # projectiles: spall and crushed material fly out of the hole
        self.boom = 0.0                # reversible object-transform inspection
        # seamless: the assembled pieces show no crack at all - no rounding,
        # no bending, the skin shaded with the original's own normals and the
        # two halves of a drawn line flush
        self.seamless = False
        # ragged line (line_cut(ragged=True))
        self.jag = 0.5                  # how far the crack zigzags off the stroke, 0..1
        self.chips = 0.5                # how much crumb breaks off along it, 0 = none
        self.chip_size = 0.4            # size of that crumb, 0..1
        self.ragged_ref = None          # world size of what the stroke crosses (set by line_cut)
        self.__dict__.update(kw)


class SlicerError(Exception):
    """A problem the artist can act on; the message is shown as is."""


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def is_piece(o):
    try:
        return bool(o.get(TAG))
    except (AttributeError, ReferenceError):
        return False


def _alive(o):
    if o is None:
        return False
    try:
        o.name
        return True
    except ReferenceError:
        return False


def _remove_object(o):
    if not _alive(o):
        return
    data = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    if data is not None and getattr(data, "users", 1) == 0 and isinstance(data, bpy.types.Mesh):
        bpy.data.meshes.remove(data)


def _restore_retired_names(state):
    for datablocks in state:
        for data, name in datablocks:
            if _alive(data):
                data.name = name


def _retire_names(objects):
    """Free output names reversibly, keeping the actual inputs until commit."""
    object_names = [(obj, obj.name) for obj in objects]
    users = {}
    for obj in objects:
        if isinstance(obj.data, bpy.types.Mesh):
            users[obj.data] = users.get(obj.data, 0) + 1
    # Shared artist data that will survive the cut keeps its own name.
    mesh_names = [(mesh, mesh.name) for mesh, count in users.items() if mesh.users == count]
    state = object_names, mesh_names
    try:
        for datablocks in state:
            for data, _name in datablocks:
                data.name = "_slicer_retiring"
    except Exception:
        _restore_retired_names(state)
        raise
    return state


def _hidden(o):
    try:
        return o.hide_get()
    except RuntimeError:          # not in the current view layer
        return False


def _hide(o, state):
    try:
        o.hide_set(state)
    except RuntimeError:
        pass


def family_members(fam):
    return [o for o in bpy.data.objects if is_piece(o) and o.get(FAMILY) == fam]


def _components(bm):
    """Loose parts of a bmesh as lists of faces."""
    bm.faces.ensure_lookup_table()
    seen = set()
    parts = []
    for f in bm.faces:
        if f.index in seen:
            continue
        stack = [f]
        seen.add(f.index)
        comp = []
        while stack:
            x = stack.pop()
            comp.append(x)
            for e in x.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        stack.append(g)
        parts.append(comp)
    return parts


def _face_attr(me, name, kind):
    """A face attribute as a numpy array, or None if the mesh has none."""
    a = me.attributes.get(name)
    if a is None or a.domain != "FACE":
        return None
    vals = np.empty(len(me.polygons), dtype=bool if kind == "BOOLEAN" else np.int32)
    a.data.foreach_get("value", vals)
    return vals


def _set_face_attr(me, name, kind, vals):
    a = me.attributes.get(name)
    if a is None:
        a = me.attributes.new(name, kind, "FACE")
    a.data.foreach_set("value", vals)


def _set_edge_attr(me, name, vals):
    a = me.attributes.get(name)
    if a is None:
        a = me.attributes.new(name, "BOOLEAN", "EDGE")
    a.data.foreach_set("value", vals)


def _get_edge_attr(me, name):
    a = me.attributes.get(name)
    vals = np.zeros(len(me.edges), dtype=bool)
    if a is not None and a.domain == "EDGE":
        a.data.foreach_get("value", vals)
    return vals


def _mesh_arrays(me):
    """Corner/face topology as arrays: loop_start, loop_total, face of each
    corner, vertex of each corner, edge of each corner."""
    nf, nl = len(me.polygons), len(me.loops)
    ls = np.empty(nf, dtype=np.int32)
    lt = np.empty(nf, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    cv = np.empty(nl, dtype=np.int32)
    ce = np.empty(nl, dtype=np.int32)
    me.loops.foreach_get("vertex_index", cv)
    me.loops.foreach_get("edge_index", ce)
    face_of = np.repeat(np.arange(nf, dtype=np.int32), lt)
    return ls, lt, face_of, cv, ce


def _triangulate_nonplanar(me):
    """Freeze Blender's displayed triangles of warped input n-gons.

    A boolean otherwise clips one non-planar polygon, then triangulates its
    new outline differently; that can fold the skin through its cut. Split
    only along the input's existing loop-triangle diagonals, retaining every
    position, corner UV and original SRCF. Planar polygons stay untouched.
    """
    ls, lt, face_of, cv, _ce = _mesh_arrays(me)
    if not len(ls) or not (lt > 3).any():
        return 0
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    normals = np.empty(len(ls) * 3, dtype=np.float32)
    me.polygons.foreach_get("normal", normals)
    offset = co[cv] - co[cv[ls]][face_of]
    distance = np.abs((offset * normals.reshape(-1, 3)[face_of]).sum(axis=1))
    worst = np.zeros(len(ls))
    np.maximum.at(worst, face_of, distance)
    tolerance = 1e-7 * np.linalg.norm(co.max(axis=0) - co.min(axis=0))
    selected = np.flatnonzero((lt > 3) & (worst > tolerance))
    if not len(selected):
        return 0

    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tv, tp = np.empty(nt * 3, dtype=np.int32), np.empty(nt, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tv)
    me.loop_triangles.foreach_get("polygon_index", tp)
    order = np.argsort(tp, kind="stable")
    triangles = tv.reshape(-1, 3)[order]
    counts = np.bincount(tp, minlength=len(ls))
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        faces, verts = list(bm.faces), list(bm.verts)
        for index in selected:
            fragments = [faces[index]]
            for tri in triangles[starts[index]:starts[index] + counts[index]]:
                for i in range(3):
                    a, b = verts[tri[i]], verts[tri[(i + 1) % 3]]
                    for face in fragments:
                        if len(face.verts) <= 3 or a not in face.verts or b not in face.verts:
                            continue
                        if any(a in edge.verts and b in edge.verts for edge in face.edges):
                            break
                        new_face, _loop = bmesh.utils.face_split(face, a, b)
                        fragments.append(new_face)
                        break
        bm.to_mesh(me)
        me.update()
    finally:
        bm.free()
    return len(selected)


def _edge_face_pairs(me):
    """(edge, face_a, face_b) for every edge with exactly two faces."""
    _ls, _lt, face_of, _cv, ce = _mesh_arrays(me)
    order = np.argsort(ce, kind="stable")
    e = ce[order]
    f = face_of[order]
    cnt = np.bincount(ce, minlength=len(me.edges))
    first = np.nonzero(np.concatenate(([True], e[1:] != e[:-1])))[0]
    idx = first[cnt[e[first]] == 2]
    return e[idx], f[idx], f[idx + 1]


def _drop_attr(me, name):
    a = me.attributes.get(name)
    if a is not None:
        me.attributes.remove(a)


# --------------------------------------------------------------------------
# preparation
# --------------------------------------------------------------------------

class Prepared:
    pass


def _prepare(src, P, log):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = src.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    if len(me.polygons) == 0:
        bpy.data.meshes.remove(me)
        raise SlicerError('This object has no faces to cut.')
    me.name = "_slicer_work"

    # original face index on every face, for restoring shading later
    _set_face_attr(me, SRCF, "INT", np.arange(len(me.polygons), dtype=np.int32))

    # custom normals of the original, captured before anything moves. A
    # seamless cut keeps the shading normals of ANY model: computed again on
    # each piece, a smooth skin goes faceted along every crack, because a
    # vertex there no longer sees the faces on the far side
    pre = Prepared()
    pre.has_custom = bool(me.has_custom_normals) or bool(getattr(P, "seamless", False))
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    if pre.has_custom:
        cn = np.empty(len(me.loops) * 3, dtype=np.float32)
        me.corner_normals.foreach_get("vector", cn)
        pre.corner_normals = cn.reshape(-1, 3).astype(np.float64)
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        tl = np.empty(nt * 3, dtype=np.int32)
        tp = np.empty(nt, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        me.loop_triangles.foreach_get("polygon_index", tp)
        order = np.argsort(tp, kind="stable")
        pre.tri_loops = tl.reshape(-1, 3)[order]
        pre.tri_count = np.bincount(tp, minlength=len(me.polygons))
        pre.tri_start = np.concatenate(([0], np.cumsum(pre.tri_count)[:-1]))
        lv = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", lv)
        pre.loop_vert = lv
        pre.orig_co = co.copy()                    # local space

    # Keep exactly the evaluated skin Blender displays, before any working-
    # space transform can choose another diagonal for a non-planar polygon.
    frozen = _triangulate_nonplanar(me)
    if frozen:
        log('Triangulated %d non-planar source faces (surface preserved)' % frozen)

    world = src.matrix_world.copy()
    M = np.array(world, dtype=np.float64)
    pts = co @ M[:3, :3].T + M[:3, 3]
    # measured on the faces only: one stray vertex far off would shrink the
    # model in working space, and every part of it would pass for a detail
    lv = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", lv)
    pts = pts[np.unique(lv)]
    lo = Vector(pts.min(axis=0))
    hi = Vector(pts.max(axis=0))
    diag = (hi - lo).length
    if diag < 1e-9:
        bpy.data.meshes.remove(me)
        raise SlicerError('Object has zero size.')
    s = WORK / diag
    center = (lo + hi) * 0.5
    norm = Matrix.Scale(s, 4) @ Matrix.Translation(-center)
    W = norm @ world
    me.transform(W)
    if W.determinant() < 0.0:
        # Mesh.transform leaves the winding alone, so a mirrored matrix turns
        # the model inside out; flip it back
        me.flip_normals()
    me.update()

    pre.me = me
    pre.W = W                                # source LOCAL -> working
    pre.W_inv = W.inverted()
    pre.norm = norm                          # WORLD -> working
    pre.world_scale = s                      # working units per world unit
    pre.world_from_work = norm.inverted()
    pre.src_world = world
    return pre


def _split_parts(pre, P, log):
    """Closed parts -> volume. Small open parts -> decals. Big open parts ->
    volume too, cut with the hole-tolerant solver."""
    me = pre.me
    if P.shell_thickness > 0.0:
        # give open shells a wall first, so everything below sees the final
        # geometry and face indices line up
        b = bmesh.new()
        b.from_mesh(me)
        geom = []
        for c in _components(b):
            if any(e.is_boundary for f in c for e in f.edges):
                geom.extend(c)
        if geom:
            bmesh.ops.solidify(b, geom=geom, thickness=P.shell_thickness * WORK)
            b.to_mesh(me)
            me.update()
            log('thickness added to open parts')
        b.free()
    # loose parts, from the mesh arrays: a vectorised union-find over edges
    # (walking a 100k-face mesh through bmesh in Python took seconds)
    nv = len(me.vertices)
    co = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    ls, lt, face_of, cv, ce = _mesh_arrays(me)
    ne = len(me.edges)
    ev = np.empty(ne * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    lab = uvpack._components(nv, ev[:, 0], ev[:, 1])
    _u, comp_v = np.unique(lab, return_inverse=True)
    ncomp = len(_u)
    comp_f = comp_v[cv[ls]]
    ecount = np.bincount(ce, minlength=ne)
    bad = (ecount == 1) | (ecount > 2)               # boundary or non-manifold
    comp_open = np.zeros(ncomp, dtype=bool)
    comp_open[comp_v[ev[bad, 0]]] = True
    clo = np.full((ncomp, 3), np.inf)
    chi = np.full((ncomp, 3), -np.inf)
    np.minimum.at(clo, comp_v, co)
    np.maximum.at(chi, comp_v, co)
    has_face = np.bincount(comp_f, minlength=ncomp) > 0
    size = np.linalg.norm(chi - clo, axis=1)
    small = size < 0.2 * WORK
    if getattr(pre, "is_piece", False) and (has_face & ~comp_open).any():
        # a piece re-cut: its open parts are the decals the first cut handed
        # it. Measured against the piece they can look big - the nose is a
        # fifth of the head - and cut as volume they tear holes in it
        small[:] = True
    decal_c = has_face & comp_open & small
    rays = getattr(pre, "line_rays", None)
    if rays and decal_c.any():
        # a drawn line cuts whatever it passes through, open or closed: a
        # small open part on its way is volume, not a detail carried whole
        idx = np.flatnonzero(decal_c)
        crossed = _stroke_crosses(pre, clo[idx], chi[idx], rays, STROKE_MARGIN * WORK)
        if crossed.any():
            decal_c[idx[crossed]] = False
            log('The line crosses %d small open parts; they are cut with the model.'
                % int(crossed.sum()))
    vol_c = has_face & ~decal_c

    me.calc_loop_triangles()
    ntri = len(me.loop_triangles)
    tv = np.empty(ntri * 3, dtype=np.int32)
    tp = np.empty(ntri, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tv)
    me.loop_triangles.foreach_get("polygon_index", tp)
    tv = tv.reshape(-1, 3)
    tcomp = comp_f[tp]
    co_list = co.tolist()
    closed_parts, open_parts = [], []
    for c in np.nonzero(vol_c)[0]:
        part = (co_list, tv[tcomp == c].tolist(), Vector(clo[c]), Vector(chi[c]))
        (open_parts if comp_open[c] else closed_parts).append(part)
    open_big = len(open_parts)
    # a drawn line also parts open sheets (a band, a plate): with no inside
    # to cap they get no break faces, and what the boolean leaves of the
    # cutter along them has to go - kept are only break faces held inside a
    # closed part or a nearly closed shell (see _strip_sheet_caps)
    pre.has_sheets = False
    pre.sheet_keep = None
    pre.sheet_solids = []
    if rays:
        order = np.argsort(tcomp, kind="stable")
        bounds = np.searchsorted(tcomp[order], np.arange(ncomp + 1))

        def tris_of(c):
            return co[tv[order[bounds[c]:bounds[c + 1]]]]

        sheets = np.zeros(ncomp, dtype=bool)
        for c in np.flatnonzero(vol_c & comp_open):
            sheets[c] = _is_sheet(tris_of(c))
        if sheets.any():
            pre.has_sheets = True
            solid_c = vol_c & ~sheets
            solid = tv[solid_c[tcomp]]
            if len(solid):
                pre.sheet_keep = BVHTree.FromPolygons(co_list, solid.tolist(), all_triangles=True)
            pre.sheet_solids = [(clo[c], chi[c], tris_of(c)) for c in np.flatnonzero(solid_c)]
            log('Open sheets without volume: %d (cut without fracture faces)' % int(sheets.sum()))
    vol_faces = np.nonzero(vol_c[comp_f])[0]
    decal_faces = np.nonzero(decal_c[comp_f])[0]
    n_decals = int(decal_c.sum())
    if len(vol_faces) == 0:
        if rays:
            raise SlicerError('The line does not cross the model.')
        raise SlicerError('The model consists only of small open parts with no volume. Enable Thickness in Advanced Settings.')

    # volume mesh and decal meshes as separate datablocks
    def extract(face_set, name):
        b = bmesh.new()
        b.from_mesh(me)
        b.faces.ensure_lookup_table()
        keep = np.zeros(len(b.faces), dtype=bool)
        keep[list(face_set)] = True
        kill = [f for f, k in zip(b.faces, keep) if not k]
        bmesh.ops.delete(b, geom=kill, context="FACES_ONLY")
        loose = [v for v in b.verts if not v.link_faces]
        bmesh.ops.delete(b, geom=loose, context="VERTS")
        m = me.copy()
        m.name = name
        b.to_mesh(m)
        b.free()
        return m

    pre.vol_me = extract(vol_faces.tolist(), "_slicer_volume")
    # all decals come out in ONE pass over the big mesh, then get split apart
    # on the small one - a pass over the full model per button was the cost
    pre.decal_mes = []
    if len(decal_faces):
        dm = extract(decal_faces.tolist(), "_slicer_decal")
        pre.decal_mes = _split_islands(dm)
    pre.closed_parts = closed_parts
    pre.open_parts = open_parts
    pre.vol_open = open_big > 0
    pre.vol_multi = (len(closed_parts) + len(open_parts)) > 1
    log('Parts: %d closed, %d large open, %d small details'
        % (len(closed_parts), open_big, n_decals))


STROKE_MARGIN = 0.01        # how near the drawn stroke a part counts as crossed, of WORK


def _winding(T, p):
    """Generalized winding number of point p for triangles T (n x 3 x 3):
    1 inside a closed skin, 0 outside, small for an open sheet or a band
    seen from its middle."""
    a, b, c = T[:, 0] - p, T[:, 1] - p, T[:, 2] - p
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
           + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb)
    return float(np.arctan2(det, den).sum() / (2.0 * math.pi))


def _is_sheet(T, samples=24):
    """An open part with no inside to speak of (a band, a plate, a leaf) as
    opposed to a shell with a hole (a pin, a cup, a scan, a piece with a few
    bad edges). Measured just off its own surface, on whichever side is the
    inside: a shell's winding number is near 1 there, a sheet's near 0.5.
    Not from the middle of the part - an L or a T has its middle outside."""
    n = len(T)
    if n == 0:
        return True
    pick = np.unique(np.linspace(0, n - 1, min(samples, n)).astype(np.int64))
    A, B, C = T[pick, 0], T[pick, 1], T[pick, 2]
    nor = np.cross(B - A, C - A)
    ln = np.linalg.norm(nor, axis=1)
    ok = ln > 1e-18
    if not ok.any():
        return True
    cen = ((A + B + C) / 3.0)[ok]
    nor = nor[ok] / ln[ok][:, None]
    eps = 1e-4 * WORK
    s = [max(abs(_winding(T, p - d * eps)), abs(_winding(T, p + d * eps)))
         for p, d in zip(cen, nor)]
    return float(np.median(s)) < 0.75


def _strip_sheet_caps(me, pre):
    """Drop the new break faces no solid part holds. Where the blade crossed
    an open sheet the hole-tolerant boolean leaves a strip of the cutter
    along it - the sheet has no inside to decide by - and that strip glues
    the two halves back together; a sheet gets no break faces, it just
    parts. Only the cutter's own faces are judged (SRCF < 0): a re-cut
    piece's old break faces are its skin now. Held means inside one of the
    closed parts or nearly closed shells (pre.sheet_keep, all of them; then
    part by part for what that calls outside - overlapping parts fool it)."""
    cut = _face_attr(me, CUT, "BOOLEAN")
    if cut is None or not cut.any():
        return
    src = _face_attr(me, SRCF, "INT")
    idx = np.flatnonzero(cut if src is None else cut & (src < 0))
    if not len(idx):
        return
    cen = np.empty(len(me.polygons) * 3, dtype=np.float32)
    me.polygons.foreach_get("center", cen)
    cen = cen.reshape(-1, 3)[idx].astype(np.float64)
    keep = pre.sheet_keep
    held = _inside(keep, cen) if keep is not None else np.zeros(len(idx), dtype=bool)
    for lo, hi, T in getattr(pre, "sheet_solids", ()):
        doubt = np.flatnonzero(~held)
        if not len(doubt):
            break
        p = cen[doubt]
        box = np.all((p >= np.asarray(lo) - 1e-6) & (p <= np.asarray(hi) + 1e-6), axis=1)
        if not box.any():
            continue
        bvh = BVHTree.FromPolygons(T.reshape(-1, 3).tolist(),
                                   np.arange(len(T) * 3).reshape(-1, 3).tolist(), all_triangles=True)
        held[doubt[box]] = _inside(bvh, p[box])
    drop = idx[~held]
    if not len(drop):
        return
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in drop.tolist()], context="FACES")
    bm.to_mesh(me)
    bm.free()


def _stroke_crosses(pre, lo, hi, rays, margin):
    """Which boxes (rows of lo/hi, working space) the drawn stroke passes
    through: the sheet its rays sweep between each two neighbours, give or
    take `margin`. Rays are world (origin, direction), as line_cut gets them;
    a box test, so a part beside the line can count as crossed - it is then
    cut as volume and simply stays whole."""
    hit = np.zeros(len(lo), dtype=bool)
    if len(lo) == 0 or len(rays) < 2:
        return hit
    norm3 = pre.norm.to_3x3()
    O = np.array([tuple(pre.norm @ Vector(o)) for o, _d in rays], dtype=np.float64)
    D = np.array([tuple((norm3 @ Vector(d)).normalized()) for _o, d in rays], dtype=np.float64)
    bits = np.array([[(k >> a) & 1 for a in range(3)] for k in range(8)], dtype=bool)
    C = np.where(bits[None, :, :], np.asarray(hi)[:, None, :], np.asarray(lo)[:, None, :])
    c = 0.5 * (np.asarray(lo).min(axis=0) + np.asarray(hi).max(axis=0))
    for k in range(len(O) - 1):
        A, B, Da, Db = O[k], O[k + 1], D[k], D[k + 1]
        # the sheet between rays k and k+1 (a fan from the eye, or a strip in
        # an orthographic view), and its two side planes through the rays
        n = np.cross(B + Db - A, A + Da - B)
        ea, eb = np.cross(n, Da), np.cross(n, Db)
        ln, la, lb = np.linalg.norm(n), np.linalg.norm(ea), np.linalg.norm(eb)
        if ln < 1e-12 or la < 1e-12 or lb < 1e-12:
            continue
        n, ea, eb = n / ln, ea / la, eb / lb
        Pa = A + Da * np.dot(c - A, Da)
        Pb = B + Db * np.dot(c - B, Db)
        if np.dot(Pb - Pa, ea) < 0.0:
            ea = -ea
        if np.dot(Pa - Pb, eb) < 0.0:
            eb = -eb
        todo = np.flatnonzero(~hit)
        Ct = C[todo]
        s = (Ct - A) @ n
        ok = ((s.max(axis=1) >= -margin) & (s.min(axis=1) <= margin)
              & (((Ct - A) @ ea).max(axis=1) >= -margin)
              & (((Ct - B) @ eb).max(axis=1) >= -margin))
        hit[todo[ok]] = True
        if hit.all():
            break
    return hit


# --------------------------------------------------------------------------
# seeds
# --------------------------------------------------------------------------

def _seeds(pre, P, rng, log):
    parts = pre.closed_parts + pre.open_parts
    lo = Vector([min(p[2][i] for p in parts) for i in range(3)])
    hi = Vector([max(p[3][i] for p in parts) for i in range(3)])
    pre.vlo, pre.vhi = lo, hi
    vol = S.Volume(pre.closed_parts, pre.open_parts, WORK)
    pre.volume = vol

    n = max(2, int(P.pieces))
    want = int(min(20000, max(2500, (150 if P.pattern == "RADIAL" else 90) * n)))
    cands, frac = S.candidates(vol, lo, hi, want, rng)
    if len(cands) < n * 3:
        raise SlicerError('The model has almost no closed volume. For imported seam-split meshes, try Merge by Distance on a copy. For genuinely thin or open surfaces, use Thickness in Advanced Settings.')
    box_vol = max((hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z), 1e-12)
    volume = frac * box_vol
    spacing = (volume / n) ** (1.0 / 3.0)
    pre.spacing = spacing
    C = S._to_np(cands)

    impact_w = None
    pre.passes = None
    pre.seed_tags = None
    pre.intact_rest = False
    # a projectile: where it went in and how deep (several hits are applied
    # one by one by impacts.pieces, each arriving here alone)
    shot = P.impacts[0] if len(P.impacts) == 1 else None
    if shot is not None:
        passes = IP.passes_in(pre, vol, shot, P.style)
        if not passes:
            raise SlicerError('Impact marker "%s" does not reach the object. Adjust the marker to intersect the model.' % (shot.name or shot.uid))
        pre.passes = passes
        pre.shot_d = IP.calibre(pre, shot)
        impact_w = passes[0].entry
    elif P.impact is not None:
        # a plain WORLD point (scripts, tests): it goes through the
        # normalisation only, never through the object's own matrix
        impact_w = pre.norm @ P.impact
        # clamp a point left far away onto the model's surface
        if P.clamp_impact and not vol.inside(impact_w):
            near = vol.nearest(impact_w)
            if near is not None:
                impact_w = near
    pre.impact_w = impact_w

    # principal axes of the material itself: rotation-proof, unlike a
    # world-aligned bounding box (a pane turned 30 degrees is thin along no
    # world axis, yet it is still a pane)
    evals, evecs = np.linalg.eigh(np.cov((C - C.mean(axis=0)).T))
    pre.pca = (evals, evecs)
    pre.mid = Vector(C.mean(axis=0))

    metric = None
    grain = None
    if P.pattern == "GRAIN" or P.style == "FIBRE":
        grain = _grain_axis(pre, P)
    pre.grain_w = grain
    pre.glass_complex = None

    pane = math.sqrt(max(evals[0], 0.0)) < 0.18 * math.sqrt(max(evals[1], 1e-30))
    if P.pattern == "RADIAL" and (shot is None or pane):
        center = impact_w if impact_w is not None else Vector(C.mean(axis=0))
        axis = _radial_axis(pre, center)
        if pane:
            co = np.empty(len(pre.vol_me.vertices) * 3, dtype=np.float32)
            pre.vol_me.vertices.foreach_get("co", co)
            pre.glass_complex, pts = PA.glass(
                co.reshape(-1, 3), center, axis, n, rng, P.variation, P.chaos, 0.06 * WORK)
            log('Spiderweb: connected rays and ring bridges')
        else:
            pts = S.radial(C, n, center, axis, rng, P.variation)
            # only true near-duplicates go: the web is SUPPOSED to crowd the centre
            pts = _enforce_gap(pts, 1e-3 * WORK)
    elif shot is not None:
        if P.pattern == "GRAIN":
            metric = S.grain_metric(grain, 1.3 + 2.0 * P.grain_length)
        focus = shot.focus if shot.focus >= 0.0 else P.focus
        zone = None
        if shot.zone:
            Zk = pre.norm @ Matrix([shot.zone[i:i + 4] for i in range(0, 16, 4)])
            if abs(Zk.determinant()) > 1e-18:
                zone = (Zk, Zk.inverted())
        pts, pre.seed_tags = PN.layout(pre.passes, pre.shot_d, shot.strength, P.style, n, rng,
                                       vol.inside, P.chaos, P.variation, focus, C, WORK,
                                       metric=metric, eject=bool(getattr(P, "eject_debris", True)),
                                       intact=not pre.passes[-1].through and not pre.passes[-1].scab,
                                       zone=zone)
        pre.intact_rest = zone is not None or (not pre.passes[-1].through and not pre.passes[-1].scab)
        first, last = pre.passes[0], pre.passes[-1]
        tags = pre.seed_tags
        log('Impact effect: depth %.3f of %.3f%s, %d seeds near the impact and %d away' % (
            sum(p.depth for p in pre.passes) / pre.world_scale,
            sum(p.thickness for p in pre.passes) / pre.world_scale,
            ' - through' if last.through else (' - back-face chip' if last.scab else ""),
            sum(t != "far" for t in tags), sum(t == "far" for t in tags)))
    else:
        weight = None
        if impact_w is not None and P.focus > 0.0:
            radius = P.impact_radius * pre.world_scale if P.impact_radius > 0 else 0.3 * WORK
            weight = S.impact_weight(C, impact_w, radius, P.focus * P.impact_strength)
        sp = spacing
        if P.pattern == "GRAIN":
            k = 1.3 + 2.0 * P.grain_length
            metric = S.grain_metric(grain, k)
            sp = spacing / (k ** (1.0 / 3.0))
        pts = S.uniform(C, n, rng, sp, P.variation, metric=metric, weight=weight,
                        chaos=P.chaos)
    if len(pts) < 2:
        raise SlicerError('Could not place fragments inside the model.')
    pre.metric = Matrix(metric.tolist()) if metric is not None else None
    log('Seeds: %d (step %.3f)' % (len(pts), spacing))
    return pts


def _grain_axis(pre, P):
    if P.grain_axis is not None:
        # an axis of the OBJECT (its local X/Y/Z), carried into working space
        return (pre.W.to_3x3() @ P.grain_axis).normalized()
    # the direction the material is longest in, whatever its local axes say
    evals, evecs = pre.pca
    return Vector(evecs[:, int(np.argmax(evals))]).normalized()


def _radial_axis(pre, center):
    """Thin object (a pane): its thin direction. Otherwise the direction of
    the blow: from the impact point towards the middle of the material."""
    evals, evecs = pre.pca
    k_min = int(np.argmin(evals))
    thin_dir = Vector(evecs[:, k_min]).normalized()
    if math.sqrt(max(evals[k_min], 0.0)) < 0.25 * math.sqrt(max(evals.max(), 1e-30)):
        return thin_dir
    d = pre.mid - center
    if d.length < 1e-6:
        return thin_dir
    return d.normalized()


def _enforce_gap(pts, gap):
    out = []
    for p in pts:
        if all((p - q).length >= gap for q in out):
            out.append(p)
    return out


# --------------------------------------------------------------------------
# cutters
# --------------------------------------------------------------------------

def _cutters(pre, P, seed_pts, rng, log, spacing=None, keep_face=None):
    """The bent, tessellated Voronoi complex of `seed_pts`.

    spacing:   the piece size the relief and the rounding scale with (the
               pieces' own spacing by default; the crumb's size for a ragged
               line).
    keep_face: optional filter on the complex's face keys. A face it rejects
               is never tessellated - for faces inside a union of cells that
               is cut as one piece, which nothing ever cuts with."""
    spacing = pre.spacing if spacing is None else spacing
    flat = bool(getattr(P, "flat_cuts", False))
    bump = 0.18 * (1.2 / 0.18) ** max(0.0, min(1.0, P.bump_size))
    wavelength = spacing * bump
    rough = 0.0 if flat else max(0.0, min(1.0, P.roughness))
    grain = pre.grain_w if P.style == "FIBRE" else None
    warp = WP.Warp(P.style, wavelength, rough, P.seed, grain=grain)
    amp = warp.amplitude
    pre.warp = warp
    face = WP.STYLE_SHAPES[P.style].get("face")
    relief = WP.Relief(P.style, wavelength,
                       rough * (face["amp"] if face else 0.0) * spacing, P.seed, grain=grain)
    # A height field cannot fold, but a steep one on a coarse grid grows
    # needles: "very ragged" with "tiny bumps" asked for a slope of 5+. Keep
    # the relief no deeper than 0.4 of its own wavelength.
    if relief.amplitude > 0.4 * getattr(relief, "wavelength", 0.0):
        relief.amplitude = 0.4 * relief.wavelength
    h = None
    if amp > 0.0:
        h = wavelength / DETAIL_DIV.get(P.detail, 3.4)
    if relief.amplitude > 0.0:
        hr = relief.wavelength / DETAIL_DIV_RELIEF.get(P.detail, 2.6)
        h = min(h, hr) if h else hr
    amp_total = amp + relief.amplitude
    # rounded edges: a fillet built into each cutter, radius w
    w = 0.0 if flat else max(0.0, min(1.0, P.softness)) * ROUND_WIDTH * spacing
    if w > 0.0 and h is None:
        h = spacing / 2.0          # flat cuts still need points to bend near the skin
    coarse = max(1.0, float(getattr(P, "coarse", 1.0) or 1.0))
    if h is not None:
        h *= coarse
    pre.h = h

    margin = max(0.06 * WORK, 3.0 * amp_total + (2.0 * h if h else 0.0))
    pad = (Vector((0.06 * WORK + 3.0 * amp_total * abs(grain[i]) for i in range(3)))
           if warp.fibre else Vector((margin,) * 3))
    lo = pre.vlo - pad
    hi = pre.vhi + pad
    t0 = time.time()
    cx = getattr(pre, "glass_complex", None)
    if cx is None:
        cx = VO.build(seed_pts, lo, hi, metric=pre.metric, log=log)
    if keep_face is not None:
        cx.faces = {k: f for k, f in cx.faces.items() if keep_face(k)}
    near_pad = amp_total + (2.0 * h if h else 0.0)
    near_box = (pre.vlo - Vector((near_pad,) * 3), pre.vhi + Vector((near_pad,) * 3))

    vm = pre.vol_me
    vco = np.empty(len(vm.vertices) * 3, dtype=np.float32)
    vm.vertices.foreach_get("co", vco)
    vm.calc_loop_triangles()
    vtri = np.empty(len(vm.loop_triangles) * 3, dtype=np.int32)
    vm.loop_triangles.foreach_get("vertices", vtri)
    vol_bvh = BVHTree.FromPolygons(vco.reshape(-1, 3).tolist(), vtri.reshape(-1, 3).tolist(),
                                   all_triangles=True)

    def near_point(p):
        loc, nor, _i, d = vol_bvh.find_nearest(p)
        if loc is None:
            return False
        return d <= near_pad or (p - loc).dot(nor) < 0.0

    # the band grid follows the detail level, not the radius: a small radius
    # must not mean MORE triangles
    h_fine = max(w / 2.2, spacing / BAND_DIV.get(P.detail, 12.0)) * coarse if w > 0.0 else None
    band_w = [1.3 * w + relief.amplitude]

    def in_band(P3):
        # tested where the point WILL be once bent: the band is a thin shell
        # under the skin, and judging it before the warp needed a margin as
        # wide as the warp itself - most of the extra points landed too deep
        out = np.zeros(len(P3), dtype=bool)
        for k, q in enumerate(P3):
            loc, _n, _i, d = vol_bvh.find_nearest(warp(Vector(q)), band_w[0])
            out[k] = loc is not None
        return out

    def tessellate(h, h_fine, w):
        band = (in_band, h_fine) if w > 0.0 else None
        if warp.fibre and warp.amplitude > 0.0:
            return FB.tessellate(cx, warp)
        return VO.tessellate(cx, h, near_box=near_box, near_point=near_point if h else None,
                             band=band)

    while True:
        T = tessellate(h, h_fine, w)
        ntri = sum(len(t) for t in T.tris.values())
        if warp.fibre or h is None or ntri <= TRI_BUDGET.get(P.detail, 110000):
            break
        h *= 1.4
        if h_fine:
            h_fine *= 1.4
        log('Too many triangles (%d); reducing detail.' % ntri)

    # Vertex limit: count what the booleans will leave BEFORE running them and
    # coarsen the cutters until the estimate fits - a limit is a target the cut
    # adapts to, never a reason to refuse it.
    pre.budget_floor = False
    target = float(getattr(P, "vertex_target", 0.0) or 0.0)
    if target > 0.0:
        skin = _skin_edge(vm)
        lo_b, hi_b = np.array(near_box[0]), np.array(near_box[1])

        def estimate(T, h):
            pts = np.array([(p.x, p.y, p.z) for p in T.pos], dtype=np.float64)
            ins = np.zeros(len(pts), dtype=bool)
            near = np.flatnonzero(np.all((pts >= lo_b) & (pts <= hi_b), axis=1))
            ins[near] = _inside(vol_bvh, pts[near])
            return _estimate_cells(T, cx.n_cells, ins, 1.0 + (h or spacing) / skin)

        est = estimate(T, h)
        pre.budget_est_full = est
        full_ok = float(getattr(P, "budget_full_ok", 0.0) or 0.0)
        amp0, relief0, w0 = warp.amplitude, relief.amplitude, w
        fibre_wave = wavelength
        coarsened = False
        if not (full_ok > 0.0 and est <= full_ok):
            for _ in range(16):
                if est <= target:
                    break
                f = max(1.2, math.sqrt(est / target) * 1.05)
                if warp.fibre and warp.amplitude > 0.0:
                    # wood: the knots of the teeth are what costs vertices -
                    # fewer, bigger teeth of the same shape
                    fibre_wave *= f
                    if fibre_wave > 2.5 * spacing:
                        warp.amplitude, h, h_fine = 0.0, None, None
                    else:
                        warp = WP.Warp(P.style, fibre_wave, rough, P.seed, grain=grain)
                        pre.warp = warp
                elif h is None:
                    break
                else:
                    h *= f
                    h_fine = h_fine * f if h_fine else None
                    if h > 2.5 * spacing:
                        h = h_fine = None
                coarsened = True
                # what a coarse grid cannot carry goes first: the fine relief,
                # the rounding band, then the depth of the warp
                if h is None:
                    relief.amplitude, w = 0.0, 0.0
                    if not warp.fibre:
                        warp.amplitude = 0.0
                elif not warp.fibre:
                    relief.amplitude = relief0 if h <= 0.9 * getattr(relief, "wavelength", 0.0) else 0.0
                    w = w0 if (h_fine is not None and h_fine <= 0.9 * w0) else 0.0
                    warp.amplitude = amp0 * min(1.0, 0.8 * wavelength / h)
                band_w[0] = 1.3 * w + relief.amplitude
                T = tessellate(h, h_fine, w)
                est = estimate(T, h)
            pre.budget_floor = est > target
        pre.budget_est = est
        pre.budget_flat = h is None and warp.amplitude == 0.0
        if coarsened:
            log('Vertex budget: cutters simplified, estimated %d new vertices (target %d)' % (est, target))
    amp = warp.amplitude
    pre.h = h
    lifted = {}                     # vid -> (flat position, normal, height)
    if relief.amplitude > 0.0:
        n_cells = cx.n_cells
        for key, inner in T.inner.items():
            if key[1] >= n_cells:
                continue            # faces on the outer box never reach the model
            nrm = T.normal[key]
            for vid, dr in inner:
                hgt = relief.height(T.pos[vid], dr)
                lifted[vid] = (T.pos[vid].copy(), nrm, hgt)
                T.pos[vid] = T.pos[vid] + nrm * hgt
    for k in range(len(T.pos)):
        T.pos[k] = warp(T.pos[k])
    VO.finalize(T, cx.n_cells)
    fine = None
    if lifted:
        _unfold_relief(T, cx.n_cells, lifted, warp, log)
        # what the fine relief really moved each point by, warp included: the
        # live relief scales exactly this («Рябь», relief.py)
        fine = np.zeros((len(T.P), 3))
        for vid, (p0, _n, _h) in lifted.items():
            fine[vid] = T.P[vid] - np.array(tuple(warp(p0)))
    pre.fillet = None
    if w > 0.0:
        # signed depth of every cutter point below the skin (+ inside)
        sd = np.empty(len(T.P))
        for k, q in enumerate(T.P):
            loc, nor, _i, d = vol_bvh.find_nearest(Vector(q))
            if loc is None:
                sd[k] = -1.0
            else:
                sd[k] = d if (Vector(q) - loc).dot(nor) < 0.0 else -d
        # per cell radius: never more than 1/8 of the cell's own thickness,
        # so a small cell near the impact cannot be eaten through and fold
        M = pre.metric
        ms = [M @ s for s in seed_pts] if M is not None else seed_pts
        kd = kdtree.KDTree(len(ms))
        for k, q in enumerate(ms):
            kd.insert(q, k)
        kd.balance()
        wc = np.array([min(w, 0.125 * (kd.find_n(q, 2)[1][2] if len(ms) > 1 else w * 8))
                       for q in ms])
        pre.fillet = (wc, sd, h_fine)
    if (P.simplify_cuts or P.cut_vertex_limit > 0) and h is not None:
        protected = None
        if pre.fillet is not None:
            # Keep support for the rounding that is added per cell later.
            protected = np.abs(pre.fillet[1]) < 1.5 * w + h
        old = T.tris
        tolerance = 1e-6 * WORK
        trial = SP.complex_faces(T, tolerance, protected)
        if trial is not None:
            T.tris = trial
            VO.finalize(T, cx.n_cells)
            folded = False
            for parts in T.by_cell:
                if not parts:
                    continue
                G = np.concatenate([T.tri_arr[k] for k, _f in parts])
                uniq, inv = np.unique(G.ravel(), return_inverse=True)
                if _crossings(T.P[uniq], inv.reshape(-1, 3)).any():
                    folded = True
                    break
            if folded:
                T.tris = old
                VO.finalize(T, cx.n_cells)
            else:
                reduced = sum(len(t) for t in T.tris.values())
                log('Fracture faces simplified: %d -> %d cutter triangles (topology only)' % (ntri, reduced))
                ntri = reduced
    log('Cutters: %d Voronoi faces, %d triangles, relief %.4f (+%.4f fine), step %.4f, %.2f s'
         % (len(cx.faces), ntri, amp, relief.amplitude, h or 0.0, time.time() - t0))
    T.fid_offset = getattr(pre, "fid_offset", 0)
    pre.fid_end = T.fid_offset + len(T.fid)
    _relief_frame(pre, T, cx.n_cells, vol_bvh, fine)
    return cx, T


def _local_length(pre):
    """Mesh units of the source per working unit."""
    M = pre.W_inv.to_3x3()
    return sum(M.col[i].length for i in range(3)) / 3.0


def _local_dirs(pre, D):
    """Working-space directions (n x 3) as unit vectors of the source's own
    space, where the pieces live."""
    M = np.array(pre.W_inv.to_3x3(), dtype=np.float64)
    out = D @ M.T
    L = np.linalg.norm(out, axis=1)
    ok = L > 1e-30
    out[ok] /= L[ok][:, None]
    out[~ok] = 0.0
    return out


def _skin_room(bvh, points, mask):
    """Each masked point's distance to the skin when it lies inside, else 0."""
    out = np.zeros(len(points))
    for k in np.flatnonzero(mask):
        q = Vector(points[k])
        loc, nor, _i, d = bvh.find_nearest(q)
        out[k] = 0.0 if loc is None or (q - loc).dot(nor) >= 0.0 else d
    return out


def _relief_frame(pre, T, n_cells, vol_bvh, fine=None):
    """What the live relief (relief.py) needs from the cutters, per point:
    the direction its break face may move in - the Voronoi face's own normal,
    one for both cells - its distance to the face's rim and to the skin
    (0 on a rim, on the skin and outside), and the fine relief it already
    carries. In the source's own units, ready for the pieces."""
    n = len(T.P)
    rdir = np.zeros((n, 3))
    rim = np.zeros(n)
    for key, inner in T.inner.items():
        if key[1] >= n_cells or not inner:
            continue
        vids = np.fromiter((v for v, _d in inner), dtype=np.int64, count=len(inner))
        rdir[vids] = tuple(T.normal[key])
        rim[vids] = [d for _v, d in inner]
    skin = _skin_room(vol_bvh, T.P, rim > 0.0)
    rim[skin <= 0.0] = 0.0
    k = _local_length(pre)
    M = np.array(pre.W_inv.to_3x3(), dtype=np.float64)
    T.rframe = (_local_dirs(pre, rdir), rim * k, skin * k,
                (fine @ M.T) if fine is not None else np.zeros((n, 3)))


def _frame_attrs(me, rdir, rim, skin, fine):
    """The live relief's frame as point attributes of a cutter mesh: the
    boolean hands them on to the break faces, and zeros to the points it
    makes where the cutter crosses the skin."""
    for name, kind, vals, key in ((RF.DIR, "FLOAT_VECTOR", rdir, "vector"),
                                  (RF.RIM, "FLOAT", rim, "value"),
                                  (RF.SKIN, "FLOAT", skin, "value"),
                                  (RF.FINE, "FLOAT_VECTOR", fine, "vector")):
        me.attributes.new(name, kind, "POINT").data.foreach_set(key, vals.astype(np.float32).ravel())


# --------------------------------------------------------------------------
# vertex limit: what a cut will add, known before its booleans run
# --------------------------------------------------------------------------

def _skin_edge(me):
    """Median edge length of the skin: a cut crosses one skin edge about every
    this far, and each crossing is a new vertex no cutter can avoid."""
    if not len(me.edges):
        return WORK
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    ev = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    return max(float(np.median(np.linalg.norm(co[ev[:, 0]] - co[ev[:, 1]], axis=1))), 1e-6 * WORK)


def _inside(bvh, points):
    """Which points lie behind the nearest face of a closed skin."""
    out = np.zeros(len(points), dtype=bool)
    for k, p in enumerate(points):
        q = Vector(p)
        loc, nor, _i, _d = bvh.find_nearest(q)
        out[k] = loc is not None and (q - loc).dot(nor) < 0.0
    return out


def _estimate_cells(T, n_cells, inside, cross_weight):
    """New vertices the booleans of a tessellated complex will leave: each
    piece keeps its own copy of every cutter vertex inside the model, plus
    one per place where its faces cross the skin (cross_weight per crossing
    cutter edge also covers the skin edges crossed in between)."""
    verts = [set() for _ in range(n_cells)]
    edges = [set() for _ in range(n_cells)]
    for key, tris in T.tris.items():
        cells = [c for c in key[:2] if c < n_cells]
        if not cells or not tris:
            continue
        vin, cross = set(), set()
        for tri in tris:
            for k in range(3):
                a, b = tri[k], tri[(k + 1) % 3]
                if inside[a]:
                    vin.add(a)
                if inside[a] != inside[b]:
                    cross.add((a, b) if a < b else (b, a))
        for c in cells:
            verts[c] |= vin
            edges[c] |= cross
    return float(sum(len(v) + cross_weight * len(e) for v, e in zip(verts, edges)))


def _crossings(V, F, eps=1e-6 * WORK):
    """Triangles of (V, F) that really cross another one of the same mesh
    (no shared corner, each straddling the other's plane): the mark of a
    folded cutter. Merely touching is not crossing."""
    bad = np.zeros(len(F), dtype=bool)
    if len(F) < 2:
        return bad
    tree = BVHTree.FromPolygons(V.tolist(), F.tolist(), all_triangles=True)
    pairs = np.array(tree.overlap(tree), dtype=np.int64).reshape(-1, 2)
    if not len(pairs):
        return bad
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    A, B = F[pairs[:, 0]], F[pairs[:, 1]]
    keep = ~(A[:, :, None] == B[:, None, :]).any(axis=(1, 2))
    pairs, A, B = pairs[keep], A[keep], B[keep]
    if not len(pairs):
        return bad

    def straddles(Ta, Tb):
        n = np.cross(V[Ta[:, 1]] - V[Ta[:, 0]], V[Ta[:, 2]] - V[Ta[:, 0]])
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-30
        n[ok] /= ln[ok][:, None]
        d = ((V[Tb] - V[Ta[:, 0]][:, None, :]) * n[:, None, :]).sum(axis=2)
        return ok & (d.max(axis=1) > eps) & (d.min(axis=1) < -eps)

    x = straddles(A, B) & straddles(B, A)
    bad[pairs[x, 0]] = True
    bad[pairs[x, 1]] = True
    return bad


def _unfold_relief(T, n_cells, lifted, warp, log):
    """The relief is a height field over each face and fades out at its
    rim, yet where two faces of one cell meet at a sharp angle a bump near
    the edge still reaches through the other face. Find the triangles that
    cross and lower the bumps under them. The points are shared by the two
    cells of their face, so both see the same change and still mate."""
    lowered = set()
    for _ in range(6):
        hit = set()
        for i in range(n_cells):
            parts = T.by_cell[i]
            if not parts:
                continue
            G = np.concatenate([T.tri_arr[k] for k, _f in parts])
            uniq, inv = np.unique(G.ravel(), return_inverse=True)
            F = inv.reshape(-1, 3)
            bad = _crossings(T.P[uniq], F)
            if bad.any():
                hit.update(int(v) for v in uniq[np.unique(F[bad].ravel())] if int(v) in lifted)
        if not hit:
            break
        for vid in hit:
            p0, nrm, hgt = lifted[vid]
            hgt *= 0.5
            lifted[vid] = (p0, nrm, hgt)
            q = warp(p0 + nrm * hgt)
            T.pos[vid] = q
            T.P[vid] = (q.x, q.y, q.z)
        lowered |= hit
    if lowered:
        log('Relief reduced at sharp edges: %d points' % len(lowered))


def _offset_dirs(T, parts, F, nv):
    """Per vertex: the displacement that moves EVERY face of the cell it
    touches inward by exactly 1 (so a vertex on a cell edge lands on both
    shifted planes, not short of them - short of them left a fin standing in
    the pocket where three rounded chunks meet)."""
    nk = len(parts)
    normals = np.array([np.array(T.normal[k]) * (1.0 if flip else -1.0) for k, flip in parts])
    tri_face = np.concatenate([np.full(len(T.tri_arr[k]), j) for j, (k, _f) in enumerate(parts)])
    pairs = np.unique(np.stack([F.ravel(), np.repeat(tri_face, 3)], axis=1), axis=0)
    v_of, f_of = pairs[:, 0], pairs[:, 1]
    cnt = np.bincount(v_of, minlength=nv)
    D = np.zeros((nv, 3))
    # one face: its normal
    one = cnt[v_of] == 1
    D[v_of[one]] = normals[f_of[one]]
    # two faces: n1 + n2 over 1 + n1.n2
    two_v = np.nonzero(cnt == 2)[0]
    if len(two_v):
        sel = cnt[v_of] == 2
        vv, ff = v_of[sel], f_of[sel]
        order = np.argsort(vv, kind="stable")
        vv, ff = vv[order], ff[order]
        n1, n2 = normals[ff[0::2]], normals[ff[1::2]]
        c = np.clip((n1 * n2).sum(axis=1), -0.9, 1.0)
        D[vv[0::2]] = (n1 + n2) / (1.0 + c)[:, None]
    # three or more (cell corners): least squares
    many = np.nonzero(cnt >= 3)[0]
    if len(many):
        sel = cnt[v_of] >= 3
        vv, ff = v_of[sel], f_of[sel]
        order = np.argsort(vv, kind="stable")
        vv, ff = vv[order], ff[order]
        starts = np.concatenate(([0], np.nonzero(np.diff(vv))[0] + 1, [len(vv)]))
        for a, b in zip(starts[:-1], starts[1:]):
            N = normals[ff[a:b]]
            sol, *_ = np.linalg.lstsq(N, np.ones(len(N)), rcond=None)
            D[vv[a]] = sol
    # very acute wedges would ask for huge moves: cap them
    L = np.linalg.norm(D, axis=1)
    big = L > 2.5
    D[big] *= (2.5 / L[big])[:, None]
    return D


def _edges_of(F):
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.unique(np.sort(E, axis=1), axis=0)


def _smooth_dirs(T, parts, F, nv, moving, iters=5):
    """Fillet direction per vertex: the faces' own inward normals, blended
    across the cell's edges by a few rounds of neighbour averaging. A hard
    switch from one face's normal to the next at a sharp edge is what made
    the offset slide over its neighbours and fold; blended, the chunk's
    corner is rounded instead. Only vertices that move are blended."""
    normals = np.array([np.array(T.normal[k]) * (1.0 if flip else -1.0) for k, flip in parts])
    tri_face = np.concatenate([np.full(len(T.tri_arr[k]), j) for j, (k, _f) in enumerate(parts)])
    N = np.zeros((nv, 3))
    for c in range(3):
        np.add.at(N, F[:, c], normals[tri_face])
    L = np.linalg.norm(N, axis=1)
    N[L > 1e-12] /= L[L > 1e-12][:, None]
    E = _edges_of(F)
    for _ in range(iters):
        acc = N.copy()
        np.add.at(acc, E[:, 0], N[E[:, 1]])
        np.add.at(acc, E[:, 1], N[E[:, 0]])
        L = np.linalg.norm(acc, axis=1)
        ok = moving & (L > 1e-12)
        N[ok] = acc[ok] / L[ok][:, None]
    return N


def _untangle(V, V0, F, moving, rounds=12):
    """Relax any triangle the fillet flipped back toward its neighbours,
    moving only vertices that were displaced (the rest are shared with the
    neighbouring cell and must not move)."""
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
    E = _edges_of(F)
    deg = np.bincount(E.ravel(), minlength=len(V)).astype(np.float64)
    for _ in range(rounds):
        n1 = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        flip = (n0 * n1).sum(axis=1) <= 0.0
        if not flip.any():
            return
        bad = np.zeros(len(V), dtype=bool)
        bad[F[flip].ravel()] = True
        bad &= moving
        if not bad.any():
            return
        acc = np.zeros_like(V)
        np.add.at(acc, E[:, 0], V[E[:, 1]])
        np.add.at(acc, E[:, 1], V[E[:, 0]])
        mean = acc / np.maximum(deg, 1.0)[:, None]
        V[bad] = 0.4 * V[bad] + 0.6 * mean[bad]


def _cell_mesh(T, i, uv_names, inside_mat, name, fillet=None, parts=None):
    """Closed mesh of cell i, assembled from the complex's arrays.

    fillet = (radius per cell, signed depth per point): near the model's
    surface the cell's faces curl inward along a quarter circle that meets the
    skin TANGENTIALLY - a rounded edge built into the cutter, so the skin
    itself is never moved. Each face moves along its own flat normal (not the
    normals of its rough relief, which point anywhere), and the radius is
    capped by the cell's size, so the cutter cannot fold.

    parts: the faces to build from instead of cell i's own, as (face key,
    flip) - a union of cells, see _group_parts(). i then only picks the
    radius."""
    parts = T.by_cell[i] if parts is None else parts
    if not parts:
        return None, False
    G = np.concatenate([T.tri_arr[k][:, [0, 2, 1]] if flip else T.tri_arr[k]
                        for k, flip in parts])
    UV = np.concatenate([T.tri_uv[k][:, [0, 2, 1]] if flip else T.tri_uv[k]
                         for k, flip in parts])
    fids = np.concatenate([np.full(len(T.tri_arr[k]), T.fid[k] + getattr(T, "fid_offset", 0), dtype=np.int32)
                           for k, _flip in parts])
    uniq, inv = np.unique(G.ravel(), return_inverse=True)
    F = inv.reshape(-1, 3)
    V = T.P[uniq].copy()
    nv, nf = len(V), len(F)

    # watertight = every edge used by exactly two triangles
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _u, counts = np.unique(E[:, 0] * nv + E[:, 1], return_counts=True)
    closed = bool(np.all(counts == 2))

    if fillet is not None:
        wc, sd, hf = fillet
        w = float(wc[i])
        if w > 0.0:
            # profile w*(1 - d/w)^2.5: flat into the break face at depth w,
            # 22 degrees to the skin at the rim. A true quarter circle would
            # meet the skin tangentially - lovely on paper, but two nearly
            # parallel surfaces are exactly what a boolean cannot intersect
            # cleanly (slivers, a ragged rim, normals flipping in the fan).
            d = sd[uniq]
            s = np.where(d <= 0.0, w,
                         np.where(d < w, w * np.clip(1.0 - d / w, 0.0, 1.0) ** 2.5, 0.0))
            V0 = V.copy()
            # the blend must reach as far as the offset slides: a few grid
            # steps per radius
            iters = int(min(18, max(4, round(3.0 * w / max(hf, 1e-9)))))
            V += _smooth_dirs(T, parts, F, nv, s > 0.0, iters) * s[:, None]
            _untangle(V, V0, F, s > 0.0, rounds=40)
            # At a sharp edge of the cell both faces recede into the wedge
            # between them and pass through each other - no triangle flips,
            # so _untangle cannot see it. Ease the rounding off right there.
            for _ in range(8):
                bad = _crossings(V, F)
                if not bad.any():
                    break
                vb = np.zeros(nv, dtype=bool)
                vb[F[bad].ravel()] = True
                vb &= s > 0.0
                if not vb.any():
                    break
                V[vb] = V0[vb] + 0.5 * (V[vb] - V0[vb])
            if FOLD_STATS is not None:
                n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
                n1 = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
                flip = (n0 * n1).sum(axis=1) < 0.0
                # how many faces of the cell touch each flipped triangle's vertices
                tri_face = np.concatenate([np.full(len(T.tri_arr[k]), j) for j, (k, _f) in enumerate(parts)])
                pairs = np.unique(np.stack([F.ravel(), np.repeat(tri_face, 3)], axis=1), axis=0)
                cnt = np.bincount(pairs[:, 0], minlength=nv)
                edge_tri = (cnt[F] >= 2).any(axis=1)
                FOLD_STATS["tris"] += len(F)
                FOLD_STATS["flip"] += int(flip.sum())
                FOLD_STATS["flip_at_edge"] += int((flip & edge_tri).sum())
                FOLD_STATS["flip_inside"] += int((flip & ~edge_tri).sum())

    me = bpy.data.meshes.new(name)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    _set_face_attr(me, CUT, "BOOLEAN", np.ones(nf, dtype=bool))
    _set_face_attr(me, FID, "INT", fids)
    _set_face_attr(me, SRCF, "INT", np.full(nf, -1, dtype=np.int32))
    if inside_mat:
        me.polygons.foreach_set("material_index", np.full(nf, inside_mat, dtype=np.int32))
    flat_uv = UV.astype(np.float32).ravel()
    for name_uv in uv_names:
        layer = me.uv_layers.new(name=name_uv)
        layer.data.foreach_set("uv", flat_uv)
    frame = getattr(T, "rframe", None)
    if frame is not None:
        _frame_attrs(me, *(a[uniq] for a in frame))
    return me, closed


# --------------------------------------------------------------------------
# booleans
# --------------------------------------------------------------------------

def _group_parts(T, cells):
    """The faces of a union of cells that face its outside, each oriented
    outward. A face between two of its own cells lies inside it and drops
    out, so the union is cut as one closed piece."""
    own = set(cells)
    out = []
    for c in cells:
        for key, flip in T.by_cell[c]:
            if (key[0] if flip else key[1]) not in own:
                out.append((key, flip))
    return out


def _self_crossing(m):
    if not len(m.polygons):
        return False
    m.calc_loop_triangles()
    co = np.empty(len(m.vertices) * 3, dtype=np.float32)
    m.vertices.foreach_get("co", co)
    tri = np.empty(len(m.loop_triangles) * 3, dtype=np.int32)
    m.loop_triangles.foreach_get("vertices", tri)
    return bool(_crossings(co.reshape(-1, 3).astype(np.float64), tri.reshape(-1, 3)).any())


def _manifold_refused(m, cut, size_in):
    """Manifold refuses anything it does not consider watertight and hands
    the input back UNCHANGED, without a word. A volume that already carries
    break faces (a piece, or the halves of a ragged line) has those with or
    without a cut, so an unchanged size is the tell as well."""
    if not len(m.polygons):
        return False
    return cut is None or not cut.any() or (len(m.vertices), len(m.polygons)) == size_in


def _booleans(pre, P, cx, T, log, groups=None):
    """One boolean per cell: piece = volume AND cell.

    groups: [(cells, rounding radius)] to cut with instead, each the UNION of
    its cells as one cutter (see _group_parts). Default: every cell alone."""
    scene = bpy.context.scene
    coll = bpy.data.collections.new(TMP_COLL)
    scene.collection.children.link(coll)
    uv_names = [l.name for l in pre.vol_me.uv_layers]
    inside_mat = pre.inside_mat_index
    temps = []
    jobs = []
    manifold_ok = not pre.vol_open and not pre.vol_multi
    size_in = (len(pre.vol_me.vertices), len(pre.vol_me.polygons))
    if groups is None:
        cutters = [(i, None) for i in range(cx.n_cells)]
        fillet = pre.fillet
    else:
        cutters = [(g, _group_parts(T, cells)) for g, (cells, _r) in enumerate(groups)]
        fillet = None if pre.fillet is None else (
            np.array([r for _c, r in groups]), pre.fillet[1], pre.fillet[2])
    try:
        vol_obj = bpy.data.objects.new("_slicer_vol", pre.vol_me)
        coll.objects.link(vol_obj)
        temps.append(vol_obj)
        open_cells = 0
        for i, parts in cutters:
            cme, closed = _cell_mesh(T, i, uv_names, inside_mat, "_slicer_cell",
                                     fillet=fillet, parts=parts)
            if cme is None:
                continue
            if not closed:
                open_cells += 1
            co = bpy.data.objects.new("_slicer_cell", cme)
            coll.objects.link(co)
            temps.append(co)
            ro = bpy.data.objects.new("_slicer_res", pre.vol_me)
            coll.objects.link(ro)
            temps.append(ro)
            mod = ro.modifiers.new("cut", "BOOLEAN")
            mod.operation = "INTERSECT"
            mod.object = co
            if manifold_ok and closed:
                mod.solver = "MANIFOLD"
            else:
                mod.solver = "EXACT"
                mod.use_self = pre.vol_multi
                mod.use_hole_tolerant = pre.vol_open or not closed
                mod.material_mode = "INDEX"
            jobs.append((i, ro, mod))
        if open_cells:
            log('open cutters: %d (using exact solver)' % open_cells)

        t0 = time.time()
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        results = []
        retry = []
        for i, ro, mod in jobs:
            m = bpy.data.meshes.new_from_object(ro.evaluated_get(dg), depsgraph=dg)
            cut = _face_attr(m, CUT, "BOOLEAN")
            if mod.solver == "MANIFOLD" and _manifold_refused(m, cut, size_in):
                # never take Manifold's untouched input for a cut
                bpy.data.meshes.remove(m)
                retry.append((i, ro, mod))
                continue
            if mod.solver == "MANIFOLD" and getattr(pre, "passes", None) and _self_crossing(m):
                # a cell grazing a carved crater wall: Manifold can fold the
                # result through itself there, Exact does not
                bpy.data.meshes.remove(m)
                retry.append((i, ro, mod))
                continue
            results.append((i, m))
        if retry:
            for i, ro, mod in retry:
                mod.solver = "EXACT"
                mod.use_self = pre.vol_multi
                mod.use_hole_tolerant = True
            dg = bpy.context.evaluated_depsgraph_get()
            dg.update()
            for i, ro, mod in retry:
                m = bpy.data.meshes.new_from_object(ro.evaluated_get(dg), depsgraph=dg)
                results.append((i, m))
            log('retried with exact solver: %d' % len(retry))
        log('Boolean operations: %d, %.2f s' % (len(jobs), time.time() - t0))
    finally:
        for o in temps:
            data = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if data is not None and data.users == 0 and data is not pre.vol_me:
                bpy.data.meshes.remove(data)
        bpy.data.collections.remove(coll)
    return results


# --------------------------------------------------------------------------
# pieces
# --------------------------------------------------------------------------

def _split_islands(me):
    """A cell that straddles a gap gives several separate chunks.

    A closed shell that faces inward is no chunk but the wall of a cavity
    (the model was hollow there, or something was cut out of its middle): it
    stays with the chunk around it instead of turning into an inside-out
    piece of its own."""
    out = _islands(me)
    if len(out) < 2:
        return out
    info = []
    for m in out:
        bm = bmesh.new()
        bm.from_mesh(m)
        closed = not any(e.is_boundary for e in bm.edges)
        info.append((bm.calc_volume(signed=True) if closed else 0.0, closed))
        bm.free()
    cav = [i for i, (v, closed) in enumerate(info) if closed and v < 0.0]
    if not cav:
        return out
    hosts = [i for i in range(len(out)) if i not in set(cav)]
    if not hosts:
        return out

    def box(m):
        co = np.empty(len(m.vertices) * 3, dtype=np.float32)
        m.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        return co.min(axis=0), co.max(axis=0)

    for i in cav:
        lo, hi = box(out[i])
        around = [j for j in hosts if np.all(box(out[j])[0] <= lo) and np.all(box(out[j])[1] >= hi)]
        host = min(around, key=lambda j: info[j][0]) if around else max(hosts, key=lambda j: info[j][0])
        bm = bmesh.new()
        bm.from_mesh(out[host])
        bm.from_mesh(out[i])
        bm.to_mesh(out[host])
        bm.free()
        bpy.data.meshes.remove(out[i])
    return [out[j] for j in hosts]


def _islands(me):
    """The loose parts of a mesh as separate meshes (`me` itself if one)."""
    nf = len(me.polygons)
    if nf == 0:
        return []
    # which faces hang together, from the edge-sharing pairs (vectorised)
    _ls, _lt, face_of, _cv, ce = _mesh_arrays(me)
    order = np.argsort(ce, kind="stable")
    e, f = ce[order], face_of[order]
    same = e[1:] == e[:-1]
    lab = uvpack._components(nf, f[:-1][same], f[1:][same])
    labels = np.unique(lab)
    if len(labels) <= 1:
        return [me]
    out = []
    for L in labels:
        keep = set(np.nonzero(lab == L)[0].tolist())
        b = bmesh.new()
        b.from_mesh(me)
        kill = [bf for bf in b.faces if bf.index not in keep]
        bmesh.ops.delete(b, geom=kill, context="FACES_ONLY")
        loose = [v for v in b.verts if not v.link_faces]
        bmesh.ops.delete(b, geom=loose, context="VERTS")
        m = me.copy()
        b.to_mesh(m)
        b.free()
        out.append(m)
    bpy.data.meshes.remove(me)
    return out


def _drop_empty_slots(me):
    """The boolean can append an empty material slot for the cutter; drop
    trailing empty slots no face uses."""
    used = {p.material_index for p in me.polygons}
    while (len(me.materials) > 1 and me.materials[-1] is None
           and (len(me.materials) - 1) not in used):
        me.materials.pop(index=len(me.materials) - 1)


def _mesh_volume(me):
    bm = bmesh.new()
    bm.from_mesh(me)
    v = abs(bm.calc_volume(signed=True))
    bm.free()
    return v


def _attach_decals(pre, pieces, log):
    """Each decal joins the piece that holds its middle, whole."""
    if not pre.decal_mes:
        return
    # measured against each piece's OUTER surface only: a decal sits on the
    # skin, and a break face of the neighbour can pass closer to its middle
    infos = []
    for me in pieces:
        cut = _face_attr(me, CUT, "BOOLEAN")
        if cut is None:
            cut = np.zeros(len(me.polygons), dtype=bool)
        vco = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", vco)
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        tv = np.empty(nt * 3, dtype=np.int32)
        tp = np.empty(nt, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        me.loop_triangles.foreach_get("polygon_index", tp)
        skin = tv.reshape(-1, 3)[~cut[tp]]
        infos.append(BVHTree.FromPolygons(vco.reshape(-1, 3).tolist(), skin.tolist(),
                                          all_triangles=True) if len(skin) else None)
    attached = 0
    for dm in pre.decal_mes:
        c = sum((v.co for v in dm.vertices), Vector()) / max(1, len(dm.vertices))
        best = None
        for k, bvh in enumerate(infos):
            if bvh is None:
                continue
            loc, _n, _i, d = bvh.find_nearest(c)
            if loc is None:
                continue
            if best is None or d < best[0]:
                best = (d, k)
        if best is None:
            continue
        target = pieces[best[1]]
        bm = bmesh.new()
        bm.from_mesh(target)
        bm.from_mesh(dm)
        bm.to_mesh(target)
        bm.free()
        attached += 1
    for dm in pre.decal_mes:
        bpy.data.meshes.remove(dm)
    pre.decal_mes = []
    log('small details attached intact: %d' % attached)


def _shade(me, P):
    """Smooth or flat cut faces, hard edges where the break meets the skin and
    where two break planes meet. The artist's own edges are left alone."""
    nf = len(me.polygons)
    cut = _face_attr(me, CUT, "BOOLEAN")
    if cut is None:
        cut = np.zeros(nf, dtype=bool)
    fid = _face_attr(me, FID, "INT")
    if fid is None:
        fid = np.zeros(nf, dtype=np.int32)
    # a shape cutter splits a smooth wall into several unwrap islands; only
    # its real edges (its shading groups) may turn hard
    shade = _face_attr(me, SHADE, "INT")
    if shade is not None:
        fid = np.where(shade != 0, shade, fid)
    sharp_face = _face_attr(me, "sharp_face", "BOOLEAN")
    if sharp_face is None:
        sharp_face = np.zeros(nf, dtype=bool)
    sharp_face[cut] = bool(P.flat_shading)
    _set_face_attr(me, "sharp_face", "BOOLEAN", sharp_face)

    e, a, b = _edge_face_pairs(me)
    sharp = _get_edge_attr(me, "sharp_edge")
    both = cut[a] & cut[b]
    mark = (cut[a] != cut[b]) | (both & (fid[a] != fid[b]))
    if P.softness > 0.0:
        # where the fillet really meets the skin at a shallow angle, no crease;
        # where it did not form (a cutter corner), the crease stays - a shared
        # smooth fan across a steep rim hands the break the skin's normal and
        # shades it black
        fnn = np.empty(nf * 3, dtype=np.float32)
        me.polygon_normals.foreach_get("vector", fnn)
        fnn = fnn.reshape(-1, 3)
        rim = cut[a] != cut[b]
        soft_rim = rim & ((fnn[a] * fnn[b]).sum(axis=1) > math.cos(math.radians(40.0)))
        mark &= ~soft_rim
        sharp[e[soft_rim]] = False
        sharp[e[rim & ~soft_rim]] = True
    if P.crease > 0.0:
        fn = np.empty(nf * 3, dtype=np.float32)
        me.polygon_normals.foreach_get("vector", fn)
        fn = fn.reshape(-1, 3)
        dots = (fn[a] * fn[b]).sum(axis=1)
        # a crest on the break reads as a chip
        mark |= both & (fid[a] == fid[b]) & (dots < math.cos(P.crease))
    sharp[e[mark]] = True
    _set_edge_attr(me, "sharp_edge", sharp)

    if P.style == "TEAR" and P.crumple > 0.0 and me.attributes.get(MT.BENT) is not None:
        # New metal skin triangles follow a curved hinge. Preserve smooth
        # broad bends, but split steep creases that would average their
        # corner normals through the sheet and make black shading.
        fn = np.empty(nf * 3, dtype=np.float32)
        me.polygon_normals.foreach_get("vector", fn)
        fn = fn.reshape(-1, 3)
        steep = (fn[a] * fn[b]).sum(axis=1) < math.cos(0.4)
        sharp[e[steep]] = True
        _set_edge_attr(me, "sharp_edge", sharp)


def _set_seams(me):
    """Unwrap seams between different break faces (islands of the unwrap)."""
    nf = len(me.polygons)
    cut = _face_attr(me, CUT, "BOOLEAN")
    fid = _face_attr(me, FID, "INT")
    seam = np.zeros(len(me.edges), dtype=bool)
    if cut is not None and fid is not None:
        e, a, b = _edge_face_pairs(me)
        seam[e[cut[a] & cut[b] & (fid[a] != fid[b])]] = True
    _set_edge_attr(me, SEAM, seam)


def _merge_slivers(pieces, spacing, log, validate=False):
    """Needle-thin fragments are not pieces: merge each into the neighbour it
    sits against (dropping it would leave a hole in the skin)."""
    if len(pieces) < 2:
        return pieces
    stats = []
    for m in pieces:
        bm = bmesh.new()
        bm.from_mesh(m)
        vol = abs(bm.calc_volume(signed=True))
        area = sum(f.calc_area() for f in bm.faces)
        cut = _face_attr(m, CUT, "BOOLEAN")
        # an open piece with no break face is a sheet that parted, not a
        # sliver: it has no volume to measure
        sheet = (cut is None or not cut.any()) and any(e.is_boundary for e in bm.edges)
        bm.free()
        stats.append((vol, area, sheet))
    avg = sum(v for v, _a, _s in stats) / len(stats)
    thin = [i for i, (v, a, sheet) in enumerate(stats)
            if a > 0 and not sheet and 3.0 * v / a < 0.03 * spacing and v < 0.05 * avg]
    if not thin:
        return pieces
    keep = [i for i in range(len(pieces)) if i not in set(thin)]
    if not keep:
        return pieces
    trees = {}
    for i in keep:
        m = pieces[i]
        co = np.empty(len(m.vertices) * 3, dtype=np.float32)
        m.vertices.foreach_get("co", co)
        m.calc_loop_triangles()
        tv = np.empty(len(m.loop_triangles) * 3, dtype=np.int32)
        m.loop_triangles.foreach_get("vertices", tv)
        trees[i] = BVHTree.FromPolygons(co.reshape(-1, 3).tolist(), tv.reshape(-1, 3).tolist(),
                                        all_triangles=True)
    eps = 1e-5 * WORK
    for i in thin:
        m = pieces[i]
        c = sum((v.co for v in m.vertices), Vector()) / max(1, len(m.vertices))
        # the neighbour it was cut from shares faces with it: most contact
        # wins, the nearest only breaks ties (a piece across a crack can be
        # nearer to its middle than the one it actually sits against)
        pts = [v.co for v in m.vertices]

        def contact(j):
            return sum(1 for p in pts if (trees[j].find_nearest(p, eps)[0] is not None))

        best = max(keep, key=lambda j: (contact(j), -(trees[j].find_nearest(c)[3] or 1e30)))
        fused = _fuse(pieces[best], m, validate=validate)
        if fused is not None:
            bpy.data.meshes.remove(pieces[best])
            pieces[best] = fused
        else:
            bm = bmesh.new()
            bm.from_mesh(pieces[best])
            bm.from_mesh(m)
            bm.to_mesh(pieces[best])
            bm.free()
        bpy.data.meshes.remove(m)
    log('Thin fragments joined to neighbors: %d' % len(thin))
    return [pieces[i] for i in keep]


def _drop_flaps(me):
    """Remove closed loose parts with no volume - two faces back to back, a
    leftover of fusing a sliver into its neighbour. Open parts (decals) and
    real parts are kept."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    seen, kill = set(), []
    for f in bm.faces:
        if f.index in seen:
            continue
        comp, st = [], [f]
        seen.add(f.index)
        while st:
            x = st.pop()
            comp.append(x)
            for e in x.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        st.append(g)
        if len(comp) == len(bm.faces) or any(e.is_boundary for x in comp for e in x.edges):
            continue
        area = sum(x.calc_area() for x in comp)
        vol = 0.0
        origin = np.asarray(tuple(comp[0].verts[0].co), dtype=np.float64)
        for x in comp:
            # A flap far from the origin used to acquire enough spurious
            # float32 volume to survive. Measure in its own translated frame,
            # in double precision; the geometric threshold stays the same.
            vs = np.asarray([tuple(l.vert.co) for l in x.loops], dtype=np.float64) - origin
            for k in range(1, len(vs) - 1):
                vol += float(vs[0] @ np.cross(vs[k], vs[k + 1])) / 6.0
        if area <= 0.0 or abs(vol) < 1e-4 * area ** 1.5:
            kill.extend(comp)
    if kill:
        bmesh.ops.delete(bm, geom=kill, context="FACES")
        bm.to_mesh(me)
    bm.free()


def _fuse(a, b, validate=False):
    """a OR b as one closed shell, or None. Laid side by side instead, two
    shells that touch read as two separate parts to every later cut, which
    then has to take the slow self-intersecting solver."""
    # Boolean outputs can have nonplanar n-gons too. Preserve their displayed
    # surface before a union clips/retriangulates them, just as at preparation.
    if validate:
        _triangulate_nonplanar(a)
        _triangulate_nonplanar(b)
    scene = bpy.context.scene
    coll = bpy.data.collections.new(TMP_COLL)
    scene.collection.children.link(coll)
    temps = []
    try:
        oa = bpy.data.objects.new("_slicer_fa", a)
        ob = bpy.data.objects.new("_slicer_fb", b)
        for o in (oa, ob):
            coll.objects.link(o)
            temps.append(o)
        mod = oa.modifiers.new("fuse", "BOOLEAN")
        mod.operation = "UNION"
        mod.object = ob
        for solver in ("MANIFOLD", "EXACT"):
            mod.solver = solver
            if solver == "EXACT":
                mod.material_mode = "INDEX"
            dg = bpy.context.evaluated_depsgraph_get()
            dg.update()
            m = bpy.data.meshes.new_from_object(oa.evaluated_get(dg),
                                                preserve_all_data_layers=True, depsgraph=dg)
            if len(m.polygons) and (len(m.vertices), len(m.polygons)) != (len(a.vertices),
                                                                         len(a.polygons)):
                if not validate:
                    return m
                bm = bmesh.new()
                bm.from_mesh(m)
                sound = all(e.is_manifold and e.is_contiguous for e in bm.edges)
                bm.free()
                if sound:
                    m.calc_loop_triangles()
                    points = np.asarray([tuple(v.co) for v in m.vertices], dtype=np.float64)
                    triangles = np.asarray([tuple(t.vertices) for t in m.loop_triangles], dtype=np.int32)
                    sound = not _crossings(points, triangles).any()
                if sound:
                    return m
            bpy.data.meshes.remove(m)
        return None
    finally:
        for o in temps:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(coll)


def _restore_normals(pre, me):
    """Skin corners get the ORIGINAL custom normal of the surface point they
    sit on; cut corners get automatic normals.

    The point is looked up in the original face it came from (carried through
    the cut as SRCF): the triangle of that face that contains it, barycentric
    weights, the three original corner normals blended. Vectorised in chunks.
    """
    if not pre.has_custom:
        return
    srcf = _face_attr(me, SRCF, "INT")
    if srcf is None:
        return
    nl = len(me.loops)
    _ls, _lt, face_of, cv, _ce = _mesh_arrays(me)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    out = np.zeros((nl, 3), dtype=np.float64)
    f = srcf[face_of]
    f_safe = np.where(f >= 0, f, 0)
    cnt = pre.tri_count[f_safe]
    valid = (f >= 0) & (cnt > 0)
    bent = me.attributes.get(MT.BENT)
    if bent is not None:
        moved = np.zeros(len(me.vertices), dtype=bool)
        bent.data.foreach_get("value", moved)
        valid &= ~moved[cv]
    idx = np.nonzero(valid)[0]
    K = int(cnt[idx].max()) if len(idx) else 0
    kk = np.arange(K)
    for s in range(0, len(idx), 16384):
        ci = idx[s:s + 16384]
        X = co[cv[ci]]
        start = pre.tri_start[f_safe[ci]]
        ok = kk[None, :] < cnt[ci][:, None]
        cand = np.where(ok, start[:, None] + kk[None, :], start[:, None])
        L = pre.tri_loops[cand]                      # (n, K, 3) original corners
        A = pre.orig_co[pre.loop_vert[L[..., 0]]]
        B = pre.orig_co[pre.loop_vert[L[..., 1]]]
        C = pre.orig_co[pre.loop_vert[L[..., 2]]]
        v0, v1, v2 = B - A, C - A, X[:, None, :] - A
        d00 = (v0 * v0).sum(-1)
        d01 = (v0 * v1).sum(-1)
        d11 = (v1 * v1).sum(-1)
        d20 = (v2 * v0).sum(-1)
        d21 = (v2 * v1).sum(-1)
        den = d00 * d11 - d01 * d01
        den = np.where(np.abs(den) < 1e-30, 1e-30, den)
        wv = (d11 * d20 - d01 * d21) / den
        ww = (d00 * d21 - d01 * d20) / den
        wu = 1.0 - wv - ww
        score = np.where(ok, np.minimum(np.minimum(wu, wv), ww), -np.inf)
        best = np.argmax(score, axis=1)
        r = np.arange(len(ci))
        Lb = L[r, best]
        n = (pre.corner_normals[Lb[:, 0]] * wu[r, best][:, None]
             + pre.corner_normals[Lb[:, 1]] * wv[r, best][:, None]
             + pre.corner_normals[Lb[:, 2]] * ww[r, best][:, None])
        ln = np.linalg.norm(n, axis=1)
        good = ln > 1e-12
        n[good] /= ln[good][:, None]
        n[~good] = 0.0
        out[ci] = n
    me.normals_split_custom_set(out.tolist())


def _bary(p, a, b, c):
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-30:
        return (1.0, 0.0, 0.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return (1.0 - v - w, v, w)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

_STAGE_DONE = {"prepare": 0.08, "seeds": 0.15, "cutters": 0.5, "booleans": 0.6,
               "islands": 0.65, "shade": 0.76, "uv": 0.9, "normals": 0.95,
               "objects": 0.97}


def _voronoi_pieces(pre, P, rng, log, mark):
    """The fracture: Voronoi cells, bent, one boolean each. A projectile
    first cuts its channel out of the volume: the cells then break a
    model that already has the hole in it."""
    seed_pts = _seeds(pre, P, rng, log)
    mark("seeds")
    whole, carved = pre.vol_me, None
    if pre.passes and P.impacts and P.impacts[0].channel:
        carved = _carve(pre, P, pre.passes, log)
        if carved is not None:
            pre.vol_me = carved
    try:
        cx, T = _cutters(pre, P, seed_pts, rng, log)
        if carved is not None and float(getattr(P, "vertex_target", 0.0) or 0.0) > 0.0:
            pre.budget_est = float(getattr(pre, "budget_est", 0.0) or 0.0) + pre.channel_cost
            pre.budget_est_full = float(getattr(pre, "budget_est_full", 0.0) or 0.0) + pre.channel_cost
        mark("cutters")
        groups = None
        tags = getattr(pre, "seed_tags", None)
        if tags and getattr(pre, "intact_rest", False):
            rest = [i for i, t in enumerate(tags) if t == "far"]
            if len(rest) >= 2:
                wc = pre.fillet[0] if pre.fillet is not None else np.zeros(len(tags))
                groups = [([i], float(wc[i])) for i, t in enumerate(tags) if t != "far"]
                groups.append((rest, float(np.median(wc[rest]))))
        results = _booleans(pre, P, cx, T, log, groups=groups)
    finally:
        if carved is not None:
            pre.vol_me = whole
            bpy.data.meshes.remove(carved)
    mark("booleans")
    return [m for _i, m in results]


def _carve(pre, P, passes, log):
    """The hole the projectile left, cut out of the volume: the channel and,
    when the hit throws its debris out, the entry crater and the exit crater
    or back scab as cones of their physical size. Their walls arrive as break
    faces - unwrapped into the break square like every other."""
    d = pre.shot_d
    hit = P.impacts[0]
    M = PN.MATERIAL.get(P.style, PN.MATERIAL["ROUGH"])
    radius = 0.5 * d * M["hole"]
    flat = bool(getattr(P, "flat_cuts", False))
    sides = 6 if flat else {"LOW": 10, "MEDIUM": 14, "HIGH": 20}.get(P.detail, 14)
    rng = random.Random(int(P.seed) * 7907 + 3)
    rod = bpy.data.objects.get(hit.name) if hit.rod and hit.by_object else None
    if rod is not None and rod.type == "MESH" and len(rod.data.polygons):
        # calibre by the object: the hole is the projectile's own shape
        tube = rod.data.copy()
        RM = pre.norm @ rod.matrix_world
        tube.transform(RM)
        if RM.determinant() < 0.0:
            tube.flip_normals()
        while tube.uv_layers:
            tube.uv_layers.remove(tube.uv_layers[0])
        for name in pre.uv_names:
            tube.uv_layers.new(name=name)
        nf = len(tube.polygons)
        for name, kind, value in ((CUT, "BOOLEAN", True), (FID, "INT", PN.CHANNEL_FID),
                                  (SRCF, "INT", -1)):
            attr = tube.attributes.get(name) or tube.attributes.new(name, kind, "FACE")
            attr.data.foreach_set("value", np.full(nf, value, dtype=bool if kind == "BOOLEAN" else np.int32))
        tube.polygons.foreach_set("material_index", np.full(nf, pre.inside_mat_index or 0, dtype=np.int32))
        cutters = [tube]
        section = [RM @ vert.co for vert in rod.data.vertices]
    else:
        section = None
        cutters = [PN.channel_mesh(passes, d, radius, sides, max(3.0 * radius, 0.02 * WORK), rng,
                                   pre.uv_names, pre.inside_mat_index, coarse=flat)]
    if getattr(P, "eject_debris", True) and M["crater"] > 0.0:
        cone_sides = 6 if flat else max(8, sides - 2)
        for k, p in enumerate(passes):
            pl = PN.plan(p, d, hit.strength, P.style, WORK)
            cutters.append(PN.crater_mesh(p.entry, -p.n_in, pl["R_c"], pl["h_c"], pl["r_hole"],
                                          cone_sides, rng, pre.uv_names, pre.inside_mat_index,
                                          PN.CHANNEL_FID + 8 + 2 * k, coarse=flat, section=section,
                                          axis=p.end - p.entry))
            if "R_x" in pl:
                S = p.end if p.through else p.back
                cutters.append(PN.crater_mesh(S, -p.n_out, pl["R_x"], pl["h_x"],
                                              pl["r_hole"] if p.through else 0.0, cone_sides, rng,
                                              pre.uv_names, pre.inside_mat_index,
                                              PN.CHANNEL_FID + 9 + 2 * k, coarse=flat,
                                              section=section, axis=p.end - p.entry))
    pre.channel_cost = 1.3 * sum(len(c.vertices) for c in cutters)
    whole, current = pre.vol_me, None
    try:
        for cutter in cutters:
            m = _boolean_single(pre, cutter, "DIFFERENCE", log)
            if m is not None:
                if current is not None:
                    bpy.data.meshes.remove(current)
                current = m
                pre.vol_me = current
    finally:
        pre.vol_me = whole
        for cutter in cutters:
            bpy.data.meshes.remove(cutter)
    if current is None:
        log('No channel created; impact effect without opening.')
    return current


def _pieces_once(pre, P, maker, log, mark, min_pieces, name, bend):
    """One complete cut in working space: finished pieces whose new vertices
    are flagged, ready to be counted against a limit."""
    results = maker(pre, P, random.Random(int(P.seed) * 1000003 + 11), log, mark)

    pieces = []
    for m in results:
        if getattr(pre, "has_sheets", False):
            _strip_sheet_caps(m, pre)
        if len(m.polygons) == 0:
            bpy.data.meshes.remove(m)
            continue
        pieces.extend(_split_islands(m))
    if len(pieces) < max(1, min_pieces):
        for m in pieces:
            bpy.data.meshes.remove(m)
        raise SlicerError('The cut did not produce any pieces.' if min_pieces <= 1 else
                          'The line does not split "%s" into pieces.' % name)

    # crumbs far below a real piece are dropped only if truly degenerate
    vols = [_mesh_volume(m) for m in pieces]
    avg = sum(vols) / len(vols)
    keep = []
    for m, v in zip(pieces, vols):
        if v < 1e-6 * avg and len(m.polygons) < 4:
            bpy.data.meshes.remove(m)
        else:
            keep.append(m)
    pieces = keep if getattr(pre, "keep_slivers", False) else \
        _merge_slivers(keep, pre.spacing, log, validate=P.style == "FIBRE")
    for m in pieces:
        _drop_flaps(m)
    if getattr(P, "seamless", False) and getattr(pre, "blade_a", None) is not None:
        _close_slab(pre, pieces)
    mark("islands")

    _attach_decals(pre, pieces, log)
    BG.annotate(pieces, pre)
    for m in pieces:
        _shade(m, P)
        _set_seams(m)
    mark("shade")
    uv_names = [l.name for l in pre.vol_me.uv_layers]
    UW.unwrap_pieces(pieces, P.unwrap, uv_names, log)
    mark("uv")

    if bend and P.crumple > 0.0 and P.style == "TEAR" and not getattr(pre, "no_bend", False):
        # Bend AFTER the break UVs exist: they travel with the metal too.
        # Fine metal support interpolates skin UVs, without a new unwrap.
        vols = [_mesh_volume(m) for m in pieces]
        big = max(vols) if vols else 0.0
        for k, m in enumerate(pieces):
            if bend == "halves" and vols[k] < 0.2 * big:
                continue    # a drawn line's crumbs stay flat: bent, they would dig into the halves
            MT.bend(m, P, pre, k, log)
            MT.clean_flat_skin(m)
            _shade(m, P)
    return pieces


def _nearest_on_segments(P, S, reach):
    """For points P (n x 3): the nearest point on any segment of S (k x 2 x 3)
    and whether it lies within `reach`."""
    out = P.copy()
    ok = np.zeros(len(P), dtype=bool)
    if not len(S) or not len(P):
        return out, ok
    S0, D = S[:, 0], S[:, 1] - S[:, 0]
    L2 = np.maximum((D * D).sum(axis=1), 1e-30)
    step = max(1, int(2e6 // max(len(S), 1)))
    for s in range(0, len(P), step):
        X = P[s:s + step]
        t = np.clip((((X[:, None, :] - S0[None]) * D[None]).sum(axis=2)) / L2[None], 0.0, 1.0)
        Q = S0[None] + t[:, :, None] * D[None]
        d2 = ((Q - X[:, None, :]) ** 2).sum(axis=2)
        j = np.argmin(d2, axis=1)
        r = np.arange(len(X))
        out[s:s + step] = Q[r, j]
        ok[s:s + step] = d2[r, j] <= reach * reach
    return out, ok


def _close_slab(pre, pieces):
    """Seamless: the halves of a drawn cut stand SLAB apart - a boolean needs
    a plate with some thickness. Lay the B half's break face onto the A
    half's, so the two meet flush: its inside onto the A face, its outline
    on the skin onto the A half's outline (dropped straight onto the A face,
    it would miss that outline by SLAB times the slope where a bumpy blade
    meets the skin at a slant - the crack would stay open there)."""
    A = pre.blade_a
    nu, nt = A.shape[:2]
    q = np.arange(nu * nt).reshape(nu, nt)
    a, b, c, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
    tris = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    bvh = BVHTree.FromPolygons(A.reshape(-1, 3).tolist(), tris.tolist(), all_triangles=True)

    def arrays(m):
        fid = _face_attr(m, FID, "INT")
        srcf = _face_attr(m, SRCF, "INT")
        cut = _face_attr(m, CUT, "BOOLEAN")
        if fid is None or srcf is None or cut is None:
            return None
        co = np.empty(len(m.vertices) * 3, dtype=np.float32)
        m.vertices.foreach_get("co", co)
        return fid, srcf, cut, co.reshape(-1, 3).astype(np.float64)

    def outline(fid_side):
        """Segments of the outline on the skin of the halves' break face
        `fid_side`: edges between that face and the skin."""
        segs = []
        for m in pieces:
            got = arrays(m)
            if got is None:
                continue
            fid, srcf, cut, co = got
            side = (fid == fid_side) & (srcf < 0)
            if not side.any():
                continue
            e, fa, fb = _edge_face_pairs(m)
            on = e[(side[fa] & ~cut[fb]) | (side[fb] & ~cut[fa])]
            if len(on):
                ev = np.empty(len(m.edges) * 2, dtype=np.int32)
                m.edges.foreach_get("vertices", ev)
                segs.append(co[ev.reshape(-1, 2)[on]])
        return np.concatenate(segs) if segs else np.zeros((0, 2, 3))

    def snap(fid_side, S, inside, reach):
        for m in pieces:
            got = arrays(m)
            if got is None:
                continue
            fid, srcf, cut, co = got
            side = (fid == fid_side) & (srcf < 0)
            if not side.any():
                continue
            _ls, _lt, face_of, cv, _ce = _mesh_arrays(m)
            vids = np.unique(cv[side[face_of]])
            rim = np.intersect1d(vids, np.unique(cv[~cut[face_of]]))
            if inside:
                for k in np.setdiff1d(vids, rim):
                    loc, _n, _i, _d = bvh.find_nearest(Vector(co[k]), 4.0 * SLAB)
                    if loc is not None:
                        co[k] = loc
            Q, ok = _nearest_on_segments(co[rim], S, reach)
            co[rim[ok]] = Q[ok]
            m.vertices.foreach_set("co", co.astype(np.float32).ravel())
            m.update()

    # B onto A; then A's outline corners onto B's chords, which the first
    # step left a hair inside them
    snap(SLAB_FID + 1, outline(SLAB_FID), True, 8.0 * SLAB)
    snap(SLAB_FID, outline(SLAB_FID + 1), False, 2.0 * SLAB)


BUDGET_TRIES = 6
# estimated / real new vertices, until a try measures it: the cutter estimate
# is close for a fracture; a blade's misses part of its outline on the skin
BUDGET_CAL = {"fracture": 1.0, "line": 0.78, "ragged": 0.78}


def _fit_budget(pre, P, maker, kind, log, mark, min_pieces, name, bend):
    """Cut so that the new vertices fit P.cut_vertex_limit.

    A limit is a target the cut adapts to, not a reason to refuse it. The
    first try keeps full detail whenever the estimate says it may fit, so a
    limit the cut already meets changes nothing. Over the limit, each next
    try gives up what costs vertices: the crumb of a ragged line first (its
    every crumb is a whole little piece), then a coarser grid on the break
    faces (relief and rounding go first), flat breaks, and for a fracture
    finally pieces. When a try lands far below the limit after giving
    something up, one try takes part of it back. A mesh so dense that even
    the flattest cut is too much still gets that cut, with a note - the best
    that its topology allows.

    Returns (pieces, info); info is None without a limit."""
    limit = int(getattr(P, "cut_vertex_limit", 0) or 0)
    if limit <= 0:
        return _pieces_once(pre, P, maker, log, mark, min_pieces, name, bend), None
    cal = BUDGET_CAL.get(kind, 1.0)
    bank = list(pre.decal_mes)          # every try attaches its own copies
    Pc = copy.copy(P)
    Pc.vertex_target = limit * cal * 0.93
    Pc.budget_full_ok = 1.5 * limit * cal
    best = None                          # (total, pieces, params, coarsened)
    raised = None                        # what the one finer try took back
    tries = 0
    try:
        for attempt in range(BUDGET_TRIES):
            tries = attempt + 1
            pre.decal_mes = [m.copy() for m in bank]
            pre.budget_est = pre.budget_est_full = 0.0
            pre.budget_floor = pre.budget_chip_floor = pre.budget_flat = False
            pre.budget_chip_est = pre.budget_chip_target = 0.0
            pre.budget_chip_count = 0
            try:
                pieces = _pieces_once(pre, Pc, maker, log, mark, min_pieces, name, bend)
            except SlicerError:
                if best is None:
                    raise
                break               # a coarser try that no longer splits: keep the best
            total = sum(BG.count(m) for m in pieces)
            est = float(getattr(pre, "budget_est", 0.0) or 0.0)
            full = float(getattr(pre, "budget_est_full", 0.0) or 0.0)
            coarsened = (est < 0.97 * full or Pc.flat_cuts or Pc.pieces != P.pieces
                         or Pc.chips != P.chips or Pc.max_chips is not None)
            log('Budget %d: attempt %d - %d new vertices' % (limit, tries, total))
            if best is None:
                better = True
            elif total <= limit:
                better = best[0] > limit or total > best[0]
            else:
                better = best[0] > limit and total < best[0]
            if better:
                if best is not None:
                    for m in best[1]:
                        bpy.data.meshes.remove(m)
                best = (total, pieces, Pc, coarsened)
            else:
                for m in pieces:
                    bpy.data.meshes.remove(m)
            if est > 0.0 and total > 0:
                cal = est / total
            if total <= limit:
                if raised is not None or not coarsened or total >= 0.72 * limit \
                        or tries >= BUDGET_TRIES:
                    break
                # far below the limit after giving something up: take part back
                Pc = copy.copy(Pc)
                Pc.budget_full_ok = 0.0
                room = 0.92 * limit / max(total, 1)
                if Pc.pieces < P.pieces:
                    raised = "pieces"
                    Pc.pieces = min(P.pieces, max(Pc.pieces + 1, int(Pc.pieces * room)))
                elif Pc.max_chips is not None and Pc.chips > 0.0:
                    raised = "chips"
                    Pc.max_chips = min(MAX_CHIPS, max(Pc.max_chips + 1, int(Pc.max_chips * room)))
                elif not Pc.flat_cuts and est > 0.0:
                    raised = "detail"
                    Pc.vertex_target = est * room
                else:
                    break
                continue
            if raised is not None:
                break                # the finer try overshot: the fitting one stays
            Pc = copy.copy(Pc)
            Pc.budget_full_ok = 0.0
            chip_est = float(getattr(pre, "budget_chip_est", 0.0) or 0.0)
            n_chip = int(getattr(pre, "budget_chip_count", 0) or 0)
            if (kind == "ragged" and Pc.chips > 0.0 and n_chip > 0
                    and getattr(pre, "budget_chip_floor", False)):
                # every crumb is a whole little piece: fewer of them, each
                # about as dear as the last try's crumbs were on average
                share = float(getattr(pre, "budget_chip_target", 0.0) or 0.0) / max(chip_est, 1.0)
                cap = min(n_chip - 1, int(n_chip * share * 0.85))
                if cap < 1:
                    Pc.chips, Pc.max_chips = 0.0, 0
                else:
                    Pc.max_chips = cap
                Pc.vertex_target = limit * cal * 0.92
            elif est > 0.0 and not pre.budget_floor:
                Pc.vertex_target = limit * cal * 0.92
            elif not Pc.flat_cuts and not getattr(pre, "budget_flat", False):
                Pc.flat_cuts = True
                Pc.vertex_target = limit * cal * 0.92
            elif kind == "ragged" and Pc.chips > 0.0:
                Pc.chips, Pc.max_chips = 0.0, 0
            elif kind == "fracture" and Pc.pieces > 2:
                Pc.flat_cuts = True
                Pc.pieces = max(2, min(Pc.pieces - 1, int(Pc.pieces * limit / total * 0.92)))
            else:
                break                # nothing left to give up: the floor of this mesh
    finally:
        for m in bank:
            if m.users == 0:
                bpy.data.meshes.remove(m)
        pre.decal_mes = []
    total, pieces, used, coarsened = best
    info = dict(limit=limit, new_vertices=total, over=total > limit, tries=tries,
                coarsened=bool(coarsened), flat=bool(used.flat_cuts),
                pieces_requested=int(P.pieces), pieces_target=int(used.pieces),
                chips_requested=float(P.chips), chips=float(used.chips),
                crumb_cap=used.max_chips)
    return pieces, info


def run(src, P, log=print, progress=None, make=None, repack=True, min_pieces=1):
    """Cut `src` with parameters `P`. Returns a summary dict.

    make:       piece generator (pre, P, rng, log, mark) -> meshes in working
                space; the Voronoi fracture by default, see line_cut().
    repack:     lay out the whole family's break UVs at the end.
    min_pieces: fewer pieces than this is a failure that leaves everything
                as it was (a line that does not split the piece).
    progress:   optional callable(fraction 0..1), called between stages."""
    t_start = time.time()
    if src is None or src.type != "MESH":
        raise SlicerError('Select a mesh object.')
    if getattr(P, "seamless", False) and (P.softness > 0.0 or P.crumple > 0.0):
        # flush pieces: a rounded edge is a groove, a bent sheet a gap
        P = copy.copy(P)
        P.softness = 0.0
        P.crumple = 0.0
    meshes_before = {m.as_pointer() for m in bpy.data.meshes}
    original_family = src.get(FAMILY)
    selected = {o.name for o in bpy.context.view_layer.objects if o is not None and o.select_get()}
    active = bpy.context.object
    last = bpy.context.scene.get(DP.LAST)
    retired_names = (), ()

    recut = is_piece(src)
    fam = src.get(FAMILY)
    if recut and fam is None:
        # a piece made by the old version carries no family id
        fam = uuid.uuid4().hex[:12]
    if not recut:
        # a duplicated source carries the same id as its original - give it
        # its own, or re-cutting one would wipe the other's pieces
        if fam is None or any(o is not src and not is_piece(o) and o.get(FAMILY) == fam
                              for o in bpy.data.objects):
            fam = uuid.uuid4().hex[:12]
            src[FAMILY] = fam
    # the previous result is replaced only once the new one has been computed:
    # a cut that fails must leave the artist exactly what they had
    old_pieces = [] if recut else family_members(fam)
    boom_centers = DP.centers_of(src) if recut else []
    rest_offset = None
    preview_state = []
    if make is None:
        preview_state = DP.suspend(family_members(fam))
    elif recut and DP.REST in src:
        rest_offset = src.matrix_basis.translation - DP._matrix(src[DP.REST]).translation

    pre = None
    created = []
    uv_backup = []
    # "Re-cut the whole object" runs on the hidden original; a hidden object
    # may not be evaluated at all, so show it for the duration
    stages = {}
    clock = [time.time()]

    def mark(name):
        now = time.time()
        stages[name] = round(stages.get(name, 0.0) + now - clock[0], 3)
        clock[0] = now
        if progress is not None:
            try:
                progress(_STAGE_DONE.get(name, 0.0))
            except Exception:
                pass

    vis = (src.hide_viewport, _hidden(src), src.hide_render)
    if vis[0] or vis[1]:
        src.hide_viewport = False
        _hide(src, False)
        bpy.context.view_layer.update()
    try:
        pre = _prepare(src, P, log)
        pre.is_piece = recut
        pre.line_rays = getattr(make, "rays", None)
        _split_parts(pre, P, log)
        pre.uv_names = [l.name for l in pre.vol_me.uv_layers]

        # material slot for the break faces
        pre.inside_mat_index = 0
        if P.inside_material == "NEW":
            mats = list(pre.vol_me.materials)
            base = mats[0] if mats else None
            name = (base.name if base else src.name) + "_inside"
            mat = bpy.data.materials.get(name)
            if mat is None:
                mat = base.copy() if base else bpy.data.materials.new(name)
                mat.name = name
            for m in [pre.vol_me] + pre.decal_mes:
                if mat.name not in [x.name for x in m.materials if x]:
                    m.materials.append(mat)
            pre.inside_mat_index = [x.name if x else "" for x in pre.vol_me.materials].index(mat.name)

        mark("prepare")
        maker = make or (IP.pieces if P.impacts else _voronoi_pieces)
        kind = getattr(make, "budget_kind", "line") if make is not None else "fracture"
        pieces, budget = _fit_budget(pre, P, maker, kind, log, mark, min_pieces, src.name,
                                     bend="all" if make is None else getattr(make, "bend", "halves"))
        uv_names = [l.name for l in pre.vol_me.uv_layers]

        # back to the source's own space, origin at each piece's middle
        base_name = src.name
        added_vertices = 0
        colls = list(src.users_collection) or [bpy.context.scene.collection]
        # the live relief's frame (relief.py): where each piece's mesh sits in
        # the family's common space, and one scale for the whole family - a
        # re-cut piece hands on its own
        k_len = _local_length(pre)
        frame0 = Vector(tuple(src[RF.ORIGIN])) if recut and RF.ORIGIN in src else Vector()
        unit = float(src[RF.UNIT]) if recut and RF.UNIT in src else \
            float(getattr(pre, "spacing", 0.0) or 0.2 * WORK) * k_len
        grid = max(float(src.get(RF.GRID, 0.0)) if recut else 0.0,
                   float(getattr(pre, "h", 0.0) or 0.0) * k_len)
        for k, m in enumerate(pieces):
            m.transform(pre.W_inv)
            if pre.W_inv.determinant() < 0.0:
                m.flip_normals()
            if getattr(pre, "glass_complex", None) is not None:
                epsilon = 1e-8 * WORK * max(pre.W_inv.to_3x3().col[i].length for i in range(3))
                repaired = PA.clean_collapsed_faces(m, epsilon)
                if repaired:
                    log('Glass: stitched %d collapsed micro-faces' % repaired)
            # normals are looked up by position on the ORIGINAL surface, so
            # this has to happen before the piece is shifted to its own origin
            mark("objects")
            _restore_normals(pre, m)
            if m.attributes.get(MT.BENT) is not None:
                MT.correct_normals(m)
            mark("normals")
            c = sum((v.co for v in m.vertices), Vector()) / max(1, len(m.vertices))
            m.transform(Matrix.Translation(-c))
            new_vertices = BG.count(m)
            added_vertices += new_vertices
            for a in (FID, SRCF, SEAM, SHADE, MT.BENT, BG.NEW):
                _drop_attr(m, a)
            _drop_empty_slots(m)
            m.update()
            nm = "%s_%02d" % (base_name, k) if recut else "%s_piece_%02d" % (base_name, k)
            m.name = nm
            o = bpy.data.objects.new(nm, m)
            for cl in colls:
                cl.objects.link(o)
            o.parent = src.parent
            o.parent_type = src.parent_type
            if src.parent_type == "BONE":
                o.parent_bone = src.parent_bone
            o.matrix_parent_inverse = src.matrix_parent_inverse.copy()
            o.matrix_basis = src.matrix_basis @ Matrix.Translation(c)
            for vg in src.vertex_groups:
                o.vertex_groups.new(name=vg.name)
            o[TAG] = 1
            o[FAMILY] = fam
            o[BG.COUNT] = new_vertices
            o[RF.ORIGIN] = list(frame0 + c)
            o[RF.UNIT] = unit
            o[RF.GRID] = grid
            fine = m.attributes.get(RF.FINE)
            if fine is not None and len(m.vertices):
                vals = np.empty(len(m.vertices) * 3, dtype=np.float32)
                fine.data.foreach_get("vector", vals)
                o[RF.HAS_FINE] = bool(np.abs(vals).max() > 0.0)
            for name in (IP.HIT, IP.PATH):
                if name in m:
                    o[name] = m[name]
            created.append(o)

        budget_note = BG.note(budget)
        if budget_note:
            log(budget_note)

        # one layout for the whole family: a re-cut piece's new islands must
        # not land on top of its siblings' islands in the break square
        info = {}
        if repack:
            siblings = [o for o in family_members(fam) if o is not src and o not in old_pieces and o not in created]
            for obj in siblings:
                for layer in obj.data.uv_layers:
                    values = np.empty(len(layer.data) * 2, dtype=np.float32)
                    layer.data.foreach_get("uv", values)
                    uv_backup.append((obj.data, layer.name, values))
            info = uvpack.pack([o.data for o in siblings + created], uv_names,
                                P.uv_margin, log, tile=P.uv_tile)
        mark("uv")

        bpy.context.view_layer.update()
        snapshot = getattr(pre, "hit_snapshot", ())
        if snapshot:
            boom_centers = [shot["entry"] for shot in snapshot]
        if not boom_centers:
            center_w = pre.impact_w if getattr(pre, "impact_w", None) is not None else getattr(pre, "mid", Vector())
            boom_centers = [pre.world_from_work @ center_w]
        DP.initialize(created, boom_centers, WORK / pre.world_scale, P.seed, rest_offset,
                      shots=snapshot, anchor=not recut)
        DP.apply(created, P.boom)
        IP.copy_recipe(src, created)

        # Names, visibility, selection and the final preview are still fallible.
        # Retain the original datablocks through ALL of them, not only packing.
        retiring = old_pieces + ([src] if recut or not P.keep_original else [])
        retired_names = _retire_names(retiring)
        for k, obj in enumerate(created):
            obj.name = "%s_%02d" % (base_name, k) if recut else "%s_piece_%02d" % (base_name, k)
            obj.data.name = obj.name
        if not recut and P.keep_original:
            _hide(src, True)
            src.hide_render = True
        bpy.context.view_layer.update()

        for o in bpy.context.view_layer.objects:
            if o is not None and o.select_get():
                o.select_set(False)
        for o in created:
            o.select_set(True)
        if created:
            bpy.context.view_layer.objects.active = created[0]
        # parented pieces get their world matrices only on evaluation; anything
        # that reads matrix_world right after the operator must see real ones
        bpy.context.view_layer.update()

        DP.apply([obj for obj in family_members(fam) if obj not in retiring], P.boom)
        bpy.context.scene[DP.LAST] = fam
        bpy.context.view_layer.update()

        faces = sum(len(o.data.polygons) for o in created)
        tris = sum(len(p.vertices) - 2 for o in created for p in o.data.polygons)
        mark("objects")
        summary = {"pieces": len(created), "faces": faces, "tris": tris,
                   "new_vertices": added_vertices,
                   "vertices": sum(len(o.data.vertices) for o in created),
                   "time": round(time.time() - t_start, 2), "stages": stages,
                    "family": fam, "uv_names": uv_names, "created": [o.name for o in created]}
        if snapshot:
            summary["impacts"] = len(snapshot)
        if budget is not None:
            summary["budget"] = budget
            summary["budget_note"] = budget_note
        summary.update(info)
    except Exception:
        for o in created:
            _remove_object(o)
        _restore_retired_names(retired_names)
        for mesh, name, values in uv_backup:
            mesh.uv_layers[name].data.foreach_set("uv", values)
        if vis is not None and _alive(src):
            src.hide_viewport = vis[0]
            _hide(src, vis[1])
            src.hide_render = vis[2]
            if original_family is None:
                if FAMILY in src:
                    del src[FAMILY]
            else:
                src[FAMILY] = original_family
        if last is None:
            if DP.LAST in bpy.context.scene:
                del bpy.context.scene[DP.LAST]
        else:
            bpy.context.scene[DP.LAST] = last
        DP.resume(preview_state)
        for obj in bpy.context.view_layer.objects:
            if obj is not None:
                obj.select_set(obj.name in selected)
        bpy.context.view_layer.objects.active = active if _alive(active) else None
        bpy.context.view_layer.update()
        raise
    else:
        # Irreversible removal is the last step, after all output setup succeeds.
        for obj in retiring:
            _remove_object(obj)
        vis = None
        bpy.context.view_layer.update()
        return summary
    finally:
        if pre is not None:
            for attr in ("me", "vol_me"):
                m = getattr(pre, attr, None)
                if m is not None:
                    try:
                        if m.users == 0:
                            bpy.data.meshes.remove(m)
                    except ReferenceError:
                        pass
            for m in getattr(pre, "decal_mes", []) or []:
                try:
                    bpy.data.meshes.remove(m)
                except ReferenceError:
                    pass
        # Includes intermediate meshes of a failed later impact. Only data
        # created by this operation is eligible; artist-owned orphans stay.
        for m in list(bpy.data.meshes):
            if m.as_pointer() not in meshes_before and m.users == 0:
                bpy.data.meshes.remove(m)


# --------------------------------------------------------------------------
# cutting along a drawn line
# --------------------------------------------------------------------------

SLAB = 2e-4 * WORK          # the two halves of a line cut stand this far apart


def _measure(pre, P, rng):
    """Size, volume and principal axes of the material, without seeding it."""
    parts = pre.closed_parts + pre.open_parts
    lo = Vector([min(p[2][i] for p in parts) for i in range(3)])
    hi = Vector([max(p[3][i] for p in parts) for i in range(3)])
    pre.vlo, pre.vhi = lo, hi
    vol = S.Volume(pre.closed_parts, pre.open_parts, WORK)
    pre.volume = vol
    cands, frac = S.candidates(vol, lo, hi, 1500, rng)
    # only open sheets, nothing solid: the few "inside" samples a sheet
    # yields are noise, and a crack sized by them would be needlessly fine
    sheets_only = getattr(pre, "has_sheets", False) and pre.sheet_keep is None
    if len(cands) >= 20 and not sheets_only:
        box_vol = max((hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z), 1e-12)
        # relief scales with the pieces of an ordinary cut of this model, so a
        # drawn line looks like one crack of the same material
        pre.spacing = (frac * box_vol / 20.0) ** (1.0 / 3.0)
        C = S._to_np(cands)
    elif getattr(pre, "line_rays", None):
        # a sheet or a shell with no inside: a drawn line cuts it all the
        # same, its crack sized by the box and laid out by the vertices
        pre.spacing = 0.2 * (hi - lo).length
        C = np.empty(len(pre.vol_me.vertices) * 3, dtype=np.float32)
        pre.vol_me.vertices.foreach_get("co", C)
        C = C.reshape(-1, 3).astype(np.float64)
    else:
        raise SlicerError('The model has almost no closed volume. For imported seam-split meshes, try Merge by Distance on a copy. For genuinely thin or open surfaces, use Thickness in Advanced Settings.')
    evals, evecs = np.linalg.eigh(np.cov((C - C.mean(axis=0)).T))
    pre.pca = (evals, evecs)
    pre.mid = Vector(C.mean(axis=0))
    pre.metric = None
    pre.grain_w = _grain_axis(pre, P) if P.style == "FIBRE" else None


def _ray_box(o, d, lo, hi):
    t0, t1 = -1e30, 1e30
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if o[i] < lo[i] or o[i] > hi[i]:
                return None
            continue
        a = (lo[i] - o[i]) / d[i]
        b = (hi[i] - o[i]) / d[i]
        t0 = max(t0, min(a, b))
        t1 = min(t1, max(a, b))
    return (t0, t1) if t1 > t0 else None


def _dp_keep(points, tol):
    """Indices of the polyline's points that Douglas-Peucker keeps at `tol`:
    the corners of a drawn stroke, without its hand-drawn jitter."""
    n = len(points)
    if n <= 2:
        return list(range(n))
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        a, ab = points[i], points[j] - points[i]
        l2 = ab.length_squared
        best, k = -1.0, -1
        for m in range(i + 1, j):
            q = points[m] - a
            t = 0.0 if l2 < 1e-24 else max(0.0, min(1.0, q.dot(ab) / l2))
            d = (q - ab * t).length
            if d > best:
                best, k = d, m
        if best > tol:
            keep.add(k)
            stack.extend(((i, k), (k, j)))
    return sorted(keep)


def _blade_estimate(G, bvh, h, skin, perim=None):
    """New vertices a slab on grid G will leave in the two halves, and the
    length of its outline on the skin (measured once, on the fine grid, so a
    coarse grid that skips over the outline still pays for it)."""
    nu, nt = G.shape[:2]
    ins = _inside(bvh, G.reshape(-1, 3)).reshape(nu, nt)
    if perim is None:
        cross = int((ins[1:] != ins[:-1]).sum() + (ins[:, 1:] != ins[:, :-1]).sum())
        perim = cross * h / 1.27
    est = 2.0 * (int(ins.sum()) + 1.27 * perim / h + 1.27 * perim / skin)
    # a column through the model (a kept corner of a zigzag) leaves at least
    # its two rims in both halves, however coarse the grid
    return max(est, 4.0 * int(ins.any(axis=1).sum())), perim


def _vol_bvh(vm):
    vco = np.empty(len(vm.vertices) * 3, dtype=np.float32)
    vm.vertices.foreach_get("co", vco)
    vm.calc_loop_triangles()
    vtri = np.empty(len(vm.loop_triangles) * 3, dtype=np.int32)
    vm.loop_triangles.foreach_get("vertices", vtri)
    return BVHTree.FromPolygons(vco.reshape(-1, 3).tolist(), vtri.reshape(-1, 3).tolist(),
                                all_triangles=True)


def _blade(pre, P, rays, need_bvh=False, h_max=None, log=None):
    """The drawn line as a bent blade through the model.

    Returns a grid G (nu x nt x 3) along the line (u) and away from the eye
    (t), with the material's relief and warp exactly as for the fracture; its
    normals N; the rounding offset sa of every grid point (0 without rounded
    edges) and the model's BVH (None unless rounding or need_bvh asks for
    it). h_max caps the grid step: a ragged stroke has kinks to keep.

    Under a vertex limit (P.vertex_target) the grid is coarsened until the
    estimated new vertices fit. The stroke's own corners stay grid columns,
    so even the coarsest blade still runs along the drawn line."""
    spacing = pre.spacing
    pre.cleanup_slab = P.simplify_cuts or P.cut_vertex_limit > 0
    norm3 = pre.norm.to_3x3()
    O = [pre.norm @ Vector(o) for o, _d in rays]
    D = [(norm3 @ Vector(d)).normalized() for _o, d in rays]

    flat = bool(getattr(P, "flat_cuts", False))
    bump = 0.18 * (1.2 / 0.18) ** max(0.0, min(1.0, P.bump_size))
    wavelength = spacing * bump
    rough = 0.0 if flat else max(0.0, min(1.0, P.roughness))
    grain = pre.grain_w if P.style == "FIBRE" else None
    warp = WP.Warp(P.style, wavelength, rough, P.seed, grain=grain)
    face = WP.STYLE_SHAPES[P.style].get("face")
    relief = WP.Relief(P.style, wavelength,
                       rough * (face["amp"] if face else 0.0) * spacing, P.seed, grain=grain)
    if relief.amplitude > 0.4 * getattr(relief, "wavelength", 0.0):
        relief.amplitude = 0.4 * relief.wavelength
    w = 0.0 if flat else max(0.0, min(1.0, P.softness)) * ROUND_WIDTH * spacing
    h = spacing / 3.0
    if warp.amplitude > 0.0:
        h = min(h, wavelength / DETAIL_DIV.get(P.detail, 3.4))
    if relief.amplitude > 0.0:
        h = min(h, relief.wavelength / DETAIL_DIV_RELIEF.get(P.detail, 1.7))
    if w > 0.0:
        h = min(h, max(w / 3.5, spacing / BAND_DIV.get(P.detail, 24.0)))
    if h_max is not None:
        h = min(h, h_max)
    h *= max(1.0, float(getattr(P, "coarse", 1.0) or 1.0))

    def grid(h, corners=False):
        # only the stretch of each ray that passes the model matters
        pad = 3.0 * (warp.amplitude + relief.amplitude + w) + 2.0 * h
        blo = pre.vlo - Vector((pad,) * 3)
        bhi = pre.vhi + Vector((pad,) * 3)
        spans = [_ray_box(o, d, blo, bhi) for o, d in zip(O, D)]
        hit = [k for k, sp in enumerate(spans) if sp is not None]
        if not hit:
            raise SlicerError('The line does not cross the model.')
        k0, k1 = max(0, hit[0] - 1), min(len(O) - 1, hit[-1] + 1)
        Os, Ds, sps = O[k0:k1 + 1], D[k0:k1 + 1], spans[k0:k1 + 1]
        t0 = min(sp[0] for sp in sps if sp) - h
        t1 = max(sp[1] for sp in sps if sp) + h

        # resample the line evenly (at mid depth), so the blade grid is even
        tm = 0.5 * (t0 + t1)
        mids = [o + d * tm for o, d in zip(Os, Ds)]
        seg = [0.0]
        for a, b in zip(mids[:-1], mids[1:]):
            seg.append(seg[-1] + (b - a).length)
        total = seg[-1]
        if total < 1e-9:
            raise SlicerError('The line is too short.')
        for _ in range(6):
            nu = max(2, int(math.ceil(total / h)) + 1)
            nt = max(2, int(math.ceil((t1 - t0) / h)) + 1)
            if nu * nt * 4 <= TRI_BUDGET.get(P.detail, 110000):
                break
            h *= 1.3
        us = np.linspace(0.0, total, nu)
        if corners:
            # a coarse grid keeps the stroke's corners, not its jitter
            tol = min(0.15 * h, (0.05 if flat else 0.01) * WORK)
            keep = np.array(sorted(set(seg[k] for k in _dp_keep(mids, tol))))
            far = [u for u in us if np.min(np.abs(keep - u)) > 0.3 * h]
            us = np.array(sorted(far + list(keep)))
        ts = np.linspace(t0, t1, nt)
        segs = np.array(seg)
        Oa = np.array([tuple(o) for o in Os])
        Da = np.array([tuple(d) for d in Ds])
        k = np.clip(np.searchsorted(segs, us, side="right") - 1, 0, len(segs) - 2)
        f = (us - segs[k]) / np.maximum(segs[k + 1] - segs[k], 1e-12)
        Ou = Oa[k] * (1 - f)[:, None] + Oa[k + 1] * f[:, None]
        Du = Da[k] * (1 - f)[:, None] + Da[k + 1] * f[:, None]
        Du /= np.linalg.norm(Du, axis=1)[:, None]
        return Ou[:, None, :] + ts[None, :, None] * Du[:, None, :], h      # (nu, nt, 3)

    G, h = grid(h)
    vol_bvh = None
    pre.budget_floor = False
    target = float(getattr(P, "vertex_target", 0.0) or 0.0)
    if target > 0.0:
        vol_bvh = _vol_bvh(pre.vol_me)
        skin = _skin_edge(pre.vol_me)
        est, perim = _blade_estimate(G, vol_bvh, h, skin)
        pre.budget_est_full = est
        full_ok = float(getattr(P, "budget_full_ok", 0.0) or 0.0)
        coarsened = False
        if not (full_ok > 0.0 and est <= full_ok):
            for _ in range(16):
                if est <= target or h > 1.5 * WORK:
                    break
                h *= max(1.2, math.sqrt(est / target) * 1.05)
                G, h = grid(h, corners=True)
                est, _perim = _blade_estimate(G, vol_bvh, h, skin, perim)
                coarsened = True
            pre.budget_floor = est > target
        pre.budget_est = est
        if coarsened:
            # what a coarse blade cannot carry goes first: the fine relief,
            # the rounding, then the depth of the warp
            if h > 0.9 * getattr(relief, "wavelength", 0.0):
                relief.amplitude = 0.0
            if h > 0.9 * w:
                w = 0.0
            warp.amplitude *= min(1.0, 0.8 * wavelength / h)
            if log is not None:
                log('Vertex budget: cutter simplified, step %.3f, estimated %d new vertices (target %d)'
                    % (h, est, target))
    nu, nt = G.shape[:2]

    def normals_of(G):
        du = np.gradient(G, axis=0)
        dt = np.gradient(G, axis=1)
        n = np.cross(du, dt)
        return n / np.maximum(np.linalg.norm(n, axis=2), 1e-12)[:, :, None]

    def warped(G):
        return np.array([[tuple(warp(Vector(G[i, j]))) for j in range(nt)] for i in range(nu)])

    # relief along the blade normal, then the material's warp
    fine = None
    if relief.amplitude > 0.0:
        N0 = normals_of(G)
        H = np.array([[relief.height(Vector(G[i, j]), 1e9) for j in range(nt)]
                      for i in range(nu)])
        flat = G
        G = G + N0 * H[:, :, None]
        fine = N0 * H[:, :, None]
    if warp.amplitude > 0.0:
        G = warped(G)
        if fine is not None:
            fine = G - warped(flat)     # the fine relief as it stands, warp included
    N = normals_of(G)

    pre.h = h
    vol_bvh = vol_bvh or _vol_bvh(pre.vol_me)
    pre.blade_relief = _blade_room(pre, G, N, vol_bvh, fine)

    # rounded edges: each face of the slab recedes into its own half
    sa = np.zeros((nu, nt))
    bvh = None
    if w > 0.0 or need_bvh:
        bvh = vol_bvh or _vol_bvh(pre.vol_me)
    if w > 0.0:
        sd = np.empty((nu, nt))
        for i in range(nu):
            for j in range(nt):
                q = Vector(G[i, j])
                loc, nor, _x, d = bvh.find_nearest(q)
                sd[i, j] = -1.0 if loc is None else (d if (q - loc).dot(nor) < 0.0 else -d)
        sa = np.where(sd <= 0.0, w,
                      np.where(sd < w, w * np.clip(1.0 - sd / w, 0.0, 1.0) ** 2.5, 0.0))
    return G, N, sa, bvh


def _blade_room(pre, G, N, bvh, fine=None):
    """The live relief's frame on a blade (see _relief_frame) as grids: its
    normal; as the rim, the distance along the stroke to its nearest sharp
    bend (a zigzag's corner is an edge between two break faces - a bump there
    would push one through the other); the distance to the skin; the fine
    relief it carries."""
    nu, nt = G.shape[:2]
    skin = _skin_room(bvh, G.reshape(-1, 3), np.ones(nu * nt, dtype=bool)).reshape(nu, nt)
    rim = np.where(skin > 0.0, WORK, 0.0)
    if nu > 2:
        dots = (N[1:] * N[:-1]).sum(axis=2).min(axis=1)              # per gap between columns
        kinks = np.flatnonzero(dots < math.cos(math.radians(25.0)))
        if len(kinks):
            mid = G[:, nt // 2]
            s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(mid[1:] - mid[:-1], axis=1))))
            at = 0.5 * (s[kinks] + s[kinks + 1])
            rim = np.minimum(rim, np.abs(s[:, None] - at[None, :]).min(axis=1)[:, None])
    k = _local_length(pre)
    M = np.array(pre.W_inv.to_3x3(), dtype=np.float64)
    fine = np.zeros((nu, nt, 3)) if fine is None else (fine.reshape(-1, 3) @ M.T).reshape(nu, nt, 3)
    return (_local_dirs(pre, N.reshape(-1, 3)).reshape(nu, nt, 3), rim * k, skin * k, fine)


def _slab(G, N, sa, pre):
    """The blade as a thin closed plate. Each side recedes into its own half
    by the rounding offset; where the blade bends tighter than that offset a
    side folds through itself, so the offset is eased off there until no two
    triangles of the plate cross."""
    nu, nt, _ = G.shape
    sa = sa.copy()
    if sa.any():
        q = np.arange(nu * nt).reshape(nu, nt)
        a, b, c, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
        quads = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        F = np.concatenate([quads, quads + nu * nt])
        for _ in range(8):
            V = np.concatenate([(G - N * sa[:, :, None]).reshape(-1, 3),
                                (G + N * (SLAB + sa)[:, :, None]).reshape(-1, 3)])
            bad = _crossings(V, F)
            if not bad.any():
                break
            pts = np.unique(F[bad].ravel()) % (nu * nt)
            if not sa.ravel()[pts].any():
                break
            sa.ravel()[pts] *= 0.5
    pre.blade_a = G - N * sa[:, :, None]       # the A half's break face: a seamless cut closes onto it
    return _slab_mesh(pre.blade_a, G + N * (SLAB + sa)[:, :, None], pre)


def _line_maker(rays):
    """Piece generator for a drawn line: one bent blade through the model
    along the line, subtracted as a thin slab, so both halves carry the
    same break surface and mate."""

    def make(pre, P, rng, log, mark):
        _measure(pre, P, rng)
        G, N, sa, _bvh = _blade(pre, P, rays, log=log)
        slab = _slab(G, N, sa, pre)
        mark("cutters")
        res = _boolean_single(pre, slab, "DIFFERENCE", log)
        bpy.data.meshes.remove(slab)
        mark("booleans")
        return [res] if res is not None else []

    make.budget_kind = "line"
    make.rays = rays
    return make


# --------------------------------------------------------------------------
# ragged line: a zigzagging crack with crumbs chipped off along it
# --------------------------------------------------------------------------

JAG_AMP = 0.03          # zigzag reach at "Зигзаг" 100%, of the size of what the stroke crosses
JAG_LEG = 0.07          # one leg of the zigzag, same units
CHIP_MIN, CHIP_MAX = 0.015, 0.085   # crumb size at "Размер" 0 and 100%, same units
MAX_CHIPS = 70
_GUARD_DIRS = None


def _zigzag(total, leg, amp, rng):
    """Knots of a random zigzag over [0, total]: legs of about `leg`
    swinging from side to side with uneven reach, and now and then two legs
    to one side, so it never reads as a saw."""
    xs = [0.0]
    zs = [rng.uniform(-1.0, 1.0) * amp]
    side = -1.0 if zs[0] > 0.0 else 1.0
    x = 0.0
    while x < total:
        x += leg * rng.uniform(0.55, 1.45)
        if rng.random() < 0.22:
            side = -side
        xs.append(x)
        zs.append(side * rng.uniform(0.3, 1.0) * amp)
        side = -side
    return np.array(xs), np.array(zs)


def _jag_rays(rays, amount, size, center, rng):
    """The stroke made ragged: shifted sideways, in the view plane, by a
    random zigzag - legs of a few percent of `size`, kinks on top of them.
    Done to the rays, once per stroke, so every piece the stroke crosses
    gets the same crack and the halves of neighbours line up."""
    if amount <= 0.0 or len(rays) < 2:
        return rays
    O = [Vector(o) for o, _d in rays]
    D = [Vector(d).normalized() for _o, d in rays]
    X = [o + d * (center - o).dot(d) for o, d in zip(O, D)]      # the stroke at the model
    step = 0.25 * JAG_LEG * 0.3 * size
    O2, D2, X2 = [O[0]], [D[0]], [X[0]]
    for k in range(1, len(X)):
        m = min(400, max(1, int(math.ceil((X[k] - X[k - 1]).length / step))))
        for q in range(1, m + 1):
            f = q / m
            O2.append(O[k - 1].lerp(O[k], f))
            D2.append(D[k - 1].lerp(D[k], f).normalized())
            X2.append(X[k - 1].lerp(X[k], f))
    s = np.zeros(len(X2))
    for k in range(1, len(X2)):
        s[k] = s[k - 1] + (X2[k] - X2[k - 1]).length
    if s[-1] < 1e-12:
        return rays
    amp = amount * JAG_AMP * size
    leg = JAG_LEG * size
    # three scales: a slow wander, the zigzag itself, and kinks on its legs
    z = np.zeros(len(s))
    for k_leg, k_amp in ((3.2, 0.8), (1.0, 1.0), (0.3, 0.3)):
        xk, zk = _zigzag(s[-1], leg * k_leg, amp * k_amp, rng)
        z += np.interp(s, xk, zk)
    out = []
    for k in range(len(X2)):
        t = X2[min(len(X2) - 1, k + 1)] - X2[max(0, k - 1)]
        side = t.cross(D2[k])
        if side.length < 1e-12:
            out.append((O2[k], D2[k]))
            continue
        out.append((O2[k] + side.normalized() * float(z[k]), D2[k]))
    return out


def _guard_dirs():
    """Twelve directions, evenly spread (Fibonacci sphere)."""
    global _GUARD_DIRS
    if _GUARD_DIRS is None:
        n = 12
        k = np.arange(n) + 0.5
        z = 1.0 - 2.0 * k / n
        r = np.sqrt(1.0 - z * z)
        a = math.pi * (3.0 - math.sqrt(5.0)) * k
        _GUARD_DIRS = np.stack([r * np.cos(a), r * np.sin(a), z], axis=1)
    return _GUARD_DIRS


def _rotation(rng):
    """A random rotation (uniform quaternion -> 3x3)."""
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    a, b = math.sqrt(1.0 - u1), math.sqrt(u1)
    q = (a * math.sin(2 * math.pi * u2), a * math.cos(2 * math.pi * u2),
         b * math.sin(2 * math.pi * u3), b * math.cos(2 * math.pi * u3))
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _rim_hits(G, bvh):
    """Where each column of the blade (one sight line, bent) passes the
    skin: (column, segment, point) in order along the column, so the hits
    alternate in, out. Ray casts rather than depth samples - a pane of glass
    is thinner than any sane grid step, and sampling would step right over
    it."""
    nu, nt, _ = G.shape
    eps = 1e-6 * WORK
    out = []
    for i in range(nu):
        for j in range(nt - 1):
            o = Vector(G[i, j])
            d = Vector(G[i, j + 1]) - o
            left = d.length
            if left < 1e-12:
                continue
            d /= left
            for _ in range(32):
                hit, _n, _x, dist = bvh.ray_cast(o, d, left)
                if hit is None:
                    break
                out.append((i, j, np.array(hit)))
                o = hit + d * eps
                left -= dist + eps
                if left <= 0.0:
                    break
    return out


def _chip_seeds(pre, P, G, N, bvh, scale, rng, metric=None):
    """Seeds of the crumbs along the rims - where the blade meets the skin -
    and of the guards that fence each crumb in, chips first.

    A crumb is the Voronoi cell of a seed just under the skin, a little to
    either side of the crack. Its guards sit around it on a squashed
    ellipsoid - long along the crack, shallow into the model - so the cell
    comes out a flake chipped off the rim rather than a pebble. The guards'
    own cells are the rest of the model.

    `scale` is the typical crumb size. Now and then a big wedge breaks off
    instead, with a crumb or two beside it; the spread of sizes follows
    "Размер кусков" (variation), how close they sit follows "Крошка"."""
    amount = max(0.0, min(1.0, P.chips))
    cap = MAX_CHIPS if getattr(P, "max_chips", None) is None else min(MAX_CHIPS, int(P.max_chips))
    if amount <= 0.0 or cap <= 0 or bvh is None:
        return [], []
    nu = G.shape[0]
    hits = _rim_hits(G, bvh)
    if not hits:
        return [], []
    ii = np.array([h[0] for h in hits])
    jj = np.array([h[1] for h in hits])
    R = np.array([h[2] for h in hits])                       # rim points
    NR = N[ii, jj]                                           # across the crack
    TR = G[np.minimum(ii + 1, nu - 1), jj] - G[np.maximum(ii - 1, 0), jj]
    TR /= np.maximum(np.linalg.norm(TR, axis=1), 1e-12)[:, None]   # along it
    # how thick the model is there: from the rim point to where the same
    # sight line leaves the material again. A crumb thicker than that would
    # punch a round hole through a wall or a pane
    span = np.full(len(R), np.inf)
    first = np.flatnonzero(np.r_[True, ii[1:] != ii[:-1]])
    for s0, e0 in zip(first, np.r_[first[1:], len(ii)]):
        for q in range(s0, e0 - 1, 2):
            span[q] = span[q + 1] = np.linalg.norm(R[q + 1] - R[q])
    M = np.eye(3) if metric is None else np.asarray(metric, dtype=np.float64)
    Minv = np.linalg.inv(M)

    sig = 0.15 + 0.45 * max(0.0, min(1.0, P.variation))
    gap = 1.0 + 2.0 * (1.0 - amount) ** 1.5
    take = 0.5 + 0.5 * amount
    spots = []                  # (rim point, size): taken, or left as a gap
    chips = []                  # (seed, size, frame) - frame: local axes as rows

    def crowded(r, size):
        return any(np.linalg.norm(r - q) < gap * 0.5 * (size + qs) for q, qs in spots)

    def add(k, size, deep):
        r = R[k]
        loc, nor, _i, _d = bvh.find_nearest(Vector(r))
        if loc is None:
            return False
        n = np.array(nor)
        a_n = rng.uniform(0.8, 1.1) if deep else rng.uniform(0.55, 0.85)
        # mostly to one side, its edge about on the crack: a spall off the
        # rim of one half; now and then one lodged right across it. Never
        # deeper than the cell reaches back up (guards at >= 0.95 of the
        # reach, the cell ends half way): a crumb that misses the skin is a
        # hidden lump, and leaves a cavity in the rest
        side = rng.uniform(0.2, 0.6) if rng.random() < 0.75 else rng.uniform(0.0, 0.2)
        seed = (r - n * rng.uniform(0.1, 0.65) * 0.475 * a_n * size
                + NR[k] * (side if rng.random() < 0.5 else -side) * size)
        # two seeds nearly on top of each other make a sliver cell
        if any(np.linalg.norm(M @ (seed - c)) < 0.3 * (size + cs) for c, cs, _f in chips):
            return False
        t = TR[k] - n * float(TR[k] @ n)
        if np.linalg.norm(t) < 1e-9:
            t = NR[k]
        t /= np.linalg.norm(t)
        frame = np.array([t * rng.uniform(1.0, 1.45),
                          np.cross(n, t) * rng.uniform(0.85, 1.1),
                          n * a_n])
        chips.append((seed, size, frame))
        spots.append((r, size))
        return True

    order = list(range(len(R)))
    rng.shuffle(order)
    for k in order:
        if len(chips) >= cap:
            break
        big = rng.random() < 0.25
        size = scale * (rng.uniform(2.0, 3.2) if big else
                        min(1.7, max(0.5, math.exp(rng.gauss(0.0, sig)))))
        size = min(size, 0.9 * span[k])
        if crowded(R[k], size):
            continue
        if rng.random() > take:
            spots.append((R[k], size))          # left whole: a gap in the crumb
            continue
        if not add(k, size, big) or not big:
            continue
        # crumbs beside a big wedge, just past its rim
        wedge = len(spots) - 1
        d = np.linalg.norm(R - R[k], axis=1)
        near = np.nonzero((d > 0.55 * size) & (d < 0.95 * size))[0].tolist()
        rng.shuffle(near)
        for q in near[:rng.randint(1, 3)]:
            if len(chips) >= cap:
                break
            small = min(scale * rng.uniform(0.35, 0.6), 0.9 * span[q])
            if not any(np.linalg.norm(R[q] - p) < 0.5 * (small + ps)
                       for s, (p, ps) in enumerate(spots) if s != wedge):
                add(q, small, False)
    if not chips:
        return [], []

    S0 = np.array([c for c, _s, _f in chips])
    SZ = np.array([s for _c, s, _f in chips])
    dirs = _guard_dirs()
    rings, owner = [], []
    for k, (c, size, frame) in enumerate(chips):
        rot = _rotation(rng)
        reach = np.array([rng.uniform(0.95, 1.25) for _ in range(len(dirs))]) * size
        local = (dirs @ rot.T) * reach[:, None]
        rings.append(c + (local @ frame) @ Minv.T)
        owner.extend([k] * len(dirs))
    guards = np.concatenate(rings)
    owner = np.array(owner)
    # a guard must not bite into ANOTHER crumb: keep it about that crumb's
    # half-width clear of its seed (measured in the crumbs' metric)
    dM = np.linalg.norm(((guards[:, None, :] - S0[None, :, :]) @ M.T), axis=2)
    dM[np.arange(len(guards)), owner] = np.inf
    ok = np.all(dM >= 0.72 * SZ[None, :], axis=1)
    # inside the complex's box
    lo = np.array(pre.vlo) - 0.5
    hi = np.array(pre.vhi) + 0.5
    ok &= np.all((guards > lo) & (guards < hi), axis=1)
    guards = guards[ok]
    # no two guards on top of each other
    dd = np.linalg.norm(guards[:, None, :] - guards[None, :, :], axis=2)
    gone = np.zeros(len(guards), dtype=bool)
    keep = []
    min_d = 0.35 * float(SZ.min())
    for g in range(len(guards)):
        if not gone[g]:
            keep.append(g)
            gone |= dd[g] < min_d
    seeds = [Vector(c) for c in S0] + [Vector(guards[g]) for g in keep]
    return seeds, SZ.tolist()


def _no_crumb(me, size):
    """A crumb cell that gave no crumb: nothing, a sliver (the cell only
    grazed the skin), or a lump buried inside with not one face of the
    model's surface on it - cut out, it would leave a cavity in the rest."""
    if not len(me.polygons):
        return True
    src = _face_attr(me, SRCF, "INT")
    if src is None or not (src >= 0).any():
        return True
    # a cell can meet the model twice - once at the skin, once buried deep
    # inside (past a thin wall): every island must reach the skin
    _ls, _lt, face_of, _cv, ce = _mesh_arrays(me)
    order = np.argsort(ce, kind="stable")
    e, f = ce[order], face_of[order]
    same = e[1:] == e[:-1]
    lab = uvpack._components(len(me.polygons), f[:-1][same], f[1:][same])
    if not np.isin(np.unique(lab), lab[src >= 0]).all():
        return True
    bm = bmesh.new()
    bm.from_mesh(me)
    v = abs(bm.calc_volume(signed=True))
    a = sum(f.calc_area() for f in bm.faces)
    bm.free()
    return a <= 0.0 or 3.0 * v / a < 0.1 * size or v < 0.004 * size ** 3


def _ragged_maker(rays):
    """Piece generator for a drawn line that breaks like a real crack: the
    blade of _line_maker along the (already zigzagged) stroke, and crumbs
    chipped off along the rims where it meets the skin.

    The crumbs are cells of a small Voronoi complex grown around the rims,
    bent and rounded like any fracture's, so they mate with each other and
    with the rest exactly as fracture pieces do. The rest of the model is
    the union of the guard cells, cut as ONE piece out of the model minus
    the blade's slab - that is what splits it in two. The crumbs come out
    of the whole model: one lodged across the crack stays one crumb instead
    of splitting into a crumb and a sliver."""

    def make(pre, P, rng, log, mark):
        _measure(pre, P, rng)
        ref = (P.ragged_ref * pre.world_scale) if P.ragged_ref else WORK
        scale = ref * (CHIP_MIN + (CHIP_MAX - CHIP_MIN) * max(0.0, min(1.0, P.chip_size)))
        # under a vertex limit the blade and the crumb share it
        target = float(getattr(P, "vertex_target", 0.0) or 0.0)
        Pb = P
        if target > 0.0:
            Pb = copy.copy(P)
            Pb.vertex_target = 0.55 * target
            Pb.budget_full_ok = 0.55 * float(getattr(P, "budget_full_ok", 0.0) or 0.0)
        G, N, sa, bvh = _blade(pre, Pb, rays, need_bvh=True,
                               h_max=JAG_LEG * ref / 3.0 if P.jag > 0.0 else None, log=log)
        blade_est = float(getattr(pre, "budget_est", 0.0) or 0.0)
        blade_full = float(getattr(pre, "budget_est_full", 0.0) or 0.0)
        blade_floor = bool(getattr(pre, "budget_floor", False))
        slab = _slab(G, N, sa, pre)
        metric = None
        if pre.grain_w is not None:
            # wood: the crumbs are splinters, long along the grain
            metric = S.grain_metric(pre.grain_w, 1.5 + 3.0 * P.grain_length)
        seeds, sizes = _chip_seeds(pre, P, G, N, bvh, scale, rng, metric)
        n_chip = len(sizes)
        pre.budget_chip_count = n_chip
        halves = _boolean_single(pre, slab, "DIFFERENCE", log)
        bpy.data.meshes.remove(slab)
        if halves is None:
            mark("booleans")
            return []
        if n_chip == 0 or len(seeds) <= n_chip:
            mark("booleans")
            return [halves]
        n = len(seeds)

        def keep(key):
            a, b = key
            return not (a >= n_chip and n_chip <= b < n)

        pre.metric = Matrix(metric.tolist()) if metric is not None else None
        Pc = P
        if target > 0.0:
            Pc = copy.copy(P)
            Pc.vertex_target = max(target - blade_est, 0.25 * target)
            Pc.budget_full_ok = max(float(getattr(P, "budget_full_ok", 0.0) or 0.0) - blade_full, 0.0)
        cx, T = _cutters(pre, Pc, seeds, rng, log, spacing=scale, keep_face=keep)
        if target > 0.0:
            # the crumb's own share, so the budget loop can thin it out first
            pre.budget_chip_est = float(getattr(pre, "budget_est", 0.0) or 0.0)
            pre.budget_chip_target = Pc.vertex_target
            pre.budget_chip_floor = bool(getattr(pre, "budget_floor", False))
            pre.budget_est = blade_est + pre.budget_chip_est
            pre.budget_est_full = blade_full + float(getattr(pre, "budget_est_full", 0.0) or 0.0)
            pre.budget_floor = blade_floor or pre.budget_chip_floor
        mark("cutters")
        wc = pre.fillet[0] if pre.fillet is not None else np.zeros(n)
        rest = list(range(n_chip, n))
        out = []
        whole = pre.vol_me
        try:
            for g, m in _booleans(pre, P, cx, T, log,
                                  groups=[([k], float(wc[k])) for k in range(n_chip)]):
                if not _no_crumb(m, sizes[g]):
                    out.append(m)
                    continue
                # no crumb after all: its cell goes back to the rest
                bpy.data.meshes.remove(m)
                rest.append(g)
            pre.vol_me = halves
            out += [m for _g, m in _booleans(
                pre, P, cx, T, log, groups=[(rest, float(np.median(wc[:n_chip])))])]
        finally:
            pre.vol_me = whole
            bpy.data.meshes.remove(halves)
        mark("booleans")
        log('Debris along line: %d (size %.3f)' % (len(out) - 1, scale))
        return out

    make.budget_kind = "ragged"
    make.rays = rays
    return make


SLAB_FID = 1 << 24          # face ids of the slab, clear of any Voronoi complex's


def _slab_mesh(A, B, pre):
    """Closed thin plate between the two grids A and B (nu x nt x 3), carrying
    the break flag and a face id per side (SLAB_FID + 0 = A-half, + 1 =
    B-half, + 2 = rim): a crumb's faces must never share an id with it, or
    the shading and the unwrap would take the two for one break face."""
    nu, nt, _ = A.shape
    bm = bmesh.new()
    cl = bm.faces.layers.bool.new(CUT)
    fl = bm.faces.layers.int.new(FID)
    sl = bm.faces.layers.int.new(SRCF)
    frame = getattr(pre, "blade_relief", None)
    if frame is not None and frame[0].shape[:2] != (nu, nt):
        frame = None
    if frame is not None:
        # layers first: adding one later reallocates every vertex made so far
        layers = (bm.verts.layers.float_vector.new(RF.DIR), bm.verts.layers.float.new(RF.RIM),
                  bm.verts.layers.float.new(RF.SKIN), bm.verts.layers.float_vector.new(RF.FINE))
    va = [[bm.verts.new(tuple(A[i, j])) for j in range(nt)] for i in range(nu)]
    vb = [[bm.verts.new(tuple(B[i, j])) for j in range(nt)] for i in range(nu)]
    if frame is not None:
        # both sides of the plate get the same frame: the two halves' break
        # faces move together under the live relief
        for i in range(nu):
            for j in range(nt):
                vals = (Vector(frame[0][i, j]), float(frame[1][i, j]), float(frame[2][i, j]),
                        Vector(frame[3][i, j]))
                for layer, val in zip(layers, vals):
                    va[i][j][layer] = val
                    vb[i][j][layer] = val

    def face(vs, side):
        f = bm.faces.new(vs)
        f[cl] = True
        f[fl] = SLAB_FID + side
        f[sl] = -1

    for i in range(nu - 1):
        for j in range(nt - 1):
            face((va[i][j], va[i][j + 1], va[i + 1][j + 1], va[i + 1][j]), 0)
            face((vb[i][j], vb[i + 1][j], vb[i + 1][j + 1], vb[i][j + 1]), 1)
    ring = ([(i, 0) for i in range(nu)] + [(nu - 1, j) for j in range(1, nt)] +
            [(i, nt - 1) for i in range(nu - 2, -1, -1)] + [(0, j) for j in range(nt - 2, 0, -1)])
    for k in range(len(ring)):
        (i0, j0), (i1, j1) = ring[k], ring[(k + 1) % len(ring)]
        face((va[i0][j0], va[i1][j1], vb[i1][j1], vb[i0][j0]), 2)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])      # freeze the raw surface first
    if getattr(pre, "cleanup_slab", False):
        # Quads of a curved/perspective blade need not be planar. Dissolving
        # them before triangulation changes their surface even at a tiny angle
        # limit. Use the shared-face cleanup and its two-way shape guard instead.
        bm.verts.index_update()
        verts = list(bm.verts)
        tess = VO.Tessellation()
        tess.pos = [v.co.copy() for v in verts]
        tess.P = np.asarray([tuple(p) for p in tess.pos], dtype=np.float64)
        for f in bm.faces:
            tess.tris.setdefault(f[fl] - SLAB_FID, []).append(tuple(v.index for v in f.verts))
        cleaned = SP.complex_faces(tess, 1e-6 * WORK)
        triangles = np.asarray([tri for tris in cleaned.values() for tri in tris], dtype=np.int32)
        uniq, inv = np.unique(triangles.ravel(), return_inverse=True)
        if not _crossings(tess.P[uniq], inv.reshape(-1, 3)).any():
            bmesh.ops.delete(bm, geom=list(bm.faces), context="FACES_ONLY")
            for side, tris in cleaned.items():
                for tri in tris:
                    face([verts[i] for i in tri], side)
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    me = bpy.data.meshes.new("_slicer_slab")
    bm.to_mesh(me)
    bm.free()
    if pre.inside_mat_index:
        me.polygons.foreach_set("material_index",
                                np.full(len(me.polygons), pre.inside_mat_index, dtype=np.int32))
    for name_uv in pre.uv_names:
        me.uv_layers.new(name=name_uv)
    return me


def _slit_along(res, before, cutter):
    """An open sheet cut through by the cutter: it has no inside to cap, so
    no break faces show the cut - only new vertices lying on the cutter."""
    def co(me):
        a = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", a)
        return a.reshape(-1, 3)
    old = {tuple(p) for p in np.round(co(before), 5).tolist()}
    new = [p for p in np.round(co(res), 5).tolist() if tuple(p) not in old]
    if not new:
        return False
    bvh = _vol_bvh(cutter)
    tol = 1e-3 * WORK
    for p in new[:400]:
        loc, _n, _i, d = bvh.find_nearest(Vector(p))
        if loc is not None and d < tol:
            return True
    return False


def _boolean_single(pre, cutter_me, op, log):
    """volume <op> cutter, Manifold when both are watertight, Exact otherwise
    (and whenever Manifold hands the input back untouched)."""
    scene = bpy.context.scene
    coll = bpy.data.collections.new(TMP_COLL)
    scene.collection.children.link(coll)
    temps = []
    try:
        co = bpy.data.objects.new("_slicer_cut", cutter_me)
        coll.objects.link(co)
        temps.append(co)
        ro = bpy.data.objects.new("_slicer_res", pre.vol_me)
        coll.objects.link(ro)
        temps.append(ro)
        mod = ro.modifiers.new("cut", "BOOLEAN")
        mod.operation = op
        mod.object = co
        manifold_ok = not pre.vol_open and not pre.vol_multi
        size_in = (len(pre.vol_me.vertices), len(pre.vol_me.polygons))
        for attempt in (("MANIFOLD",) if manifold_ok else ()) + ("EXACT",):
            mod.solver = attempt
            if attempt == "EXACT":
                mod.use_self = pre.vol_multi
                mod.use_hole_tolerant = True
                mod.material_mode = "INDEX"
            dg = bpy.context.evaluated_depsgraph_get()
            dg.update()
            m = bpy.data.meshes.new_from_object(ro.evaluated_get(dg), depsgraph=dg)
            cut = _face_attr(m, CUT, "BOOLEAN")
            if cut is not None and cut.any() and not (
                    attempt == "MANIFOLD" and _manifold_refused(m, cut, size_in)):
                return m
            if attempt == "EXACT" and pre.vol_open and _slit_along(m, pre.vol_me, cutter_me):
                return m
            bpy.data.meshes.remove(m)
        log('Boolean operation produced no fracture faces.')
        return None
    finally:
        for o in temps:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(coll)


def line_cut(targets, rays, P, log=print, progress=None, ragged=False):
    """Cut each object in `targets` along one drawn line.

    rays: [(origin, direction)] in world space, in drawing order - the line
    as seen from the viewport, already extended past the model. Each target
    that the line splits is replaced by its halves; one that it does not
    split is left alone. The family's break UVs are laid out once, at the end.

    ragged: the crack zigzags around the stroke (P.jag) and crumbs break off
    along it (P.chips, P.chip_size). Both are sized from everything the
    stroke crosses together, so the crack runs on from piece to piece.
    """
    done, skipped = [], []
    fam = uv_names = None
    maker = _line_maker
    if ragged and targets:
        pts = [o.matrix_world @ Vector(c) for o in targets for c in o.bound_box]
        lo = Vector([min(p[i] for p in pts) for i in range(3)])
        hi = Vector([max(p[i] for p in pts) for i in range(3)])
        P.ragged_ref = max((hi - lo).length, 1e-9)
        rays = _jag_rays(rays, max(0.0, min(1.0, P.jag)), P.ragged_ref, (lo + hi) * 0.5,
                         random.Random(int(P.seed) * 7919 + 5))
        maker = _ragged_maker
    if P.cut_vertex_limit > 0:
        return _line_budget_transaction(targets, rays, P, maker, log, progress)
    for obj in targets:
        try:
            r = run(obj, P, log=log, progress=progress, make=maker(rays),
                    repack=False, min_pieces=2)
        except SlicerError as e:
            skipped.append((obj.name, str(e)))
            continue
        done.append(r)
        fam, uv_names = r["family"], r["uv_names"]
    info = {}
    if fam is not None:
        info = uvpack.pack([o.data for o in family_members(fam)], uv_names,
                           P.uv_margin, log, tile=P.uv_tile)
    created = [n for r in done for n in r["created"]]
    return {"pieces": len(created), "cut": len(done), "skipped": skipped,
            "created": created, "family": fam,
            "new_vertices": sum(r["new_vertices"] for r in done), **info}


def _line_budget_transaction(targets, rays, P, maker, log, progress):
    """Stage all crossed objects, check ONE budget, then publish the line."""
    scene = bpy.context.scene
    selected = {o.name for o in bpy.context.view_layer.objects if o is not None and o.select_get()}
    active = bpy.context.object
    last = scene.get(DP.LAST)
    staged, skipped, clones, uv_backup = [], [], [], []
    input_state = []
    retired_names = (), ()
    params = copy.copy(P)
    params.simplify_cuts = True  # a positive budget always requests topology cleanup
    params.keep_original = False  # staging copies are disposable, unlike the real inputs
    # ONE limit for the whole drawn cut. Every crossed object is staged at
    # full detail first: if the sum fits, the limit changes nothing. If not,
    # each gets a share in proportion to what it really took, and what one
    # leaves unused passes on to the next.
    limit = int(P.cut_vertex_limit)
    families = {}

    def stage(shares, out):
        # appends as it goes: a failure half way must still find what was made
        remaining = limit
        weight_left = float(sum(shares)) if shares else 0.0
        for k, target in enumerate(targets):
            fam = families.get(target.name)
            if fam is None:
                fam = target.get(FAMILY)
                if fam is None or (not is_piece(target) and any(
                        o is not target and not is_piece(o) and o.get(FAMILY) == fam
                        for o in bpy.data.objects)):
                    fam = uuid.uuid4().hex[:12]
                families[target.name] = fam
            clone = target.copy()
            clone.data = target.data.copy()
            clone.name = "_slicer_pending_line"
            for coll in list(target.users_collection) or [scene.collection]:
                coll.objects.link(clone)
            clone[FAMILY] = uuid.uuid4().hex[:12]
            clone.hide_viewport = False
            _hide(clone, False)
            clones.append(clone)
            bpy.context.view_layer.update()
            share = copy.copy(params)
            if shares is None:
                share.cut_vertex_limit = 0
            else:
                weight = shares[k]
                share.cut_vertex_limit = max(1, int(remaining * weight / max(weight_left, 1e-12)))
                weight_left -= weight
            try:
                result = run(clone, share, log, progress, make=maker(rays), repack=False, min_pieces=2)
            except SlicerError as exc:
                if shares is None:
                    skipped.append((target.name, str(exc)))
                _remove_object(clone)
                continue
            remaining = max(0, remaining - result["new_vertices"])
            result["source_name"] = target.name
            result["was_piece"] = is_piece(target)
            objects = [bpy.data.objects[name] for name in result["created"]]
            out.append((target, fam, result, objects))

    try:
        # one object: its own budget loop keeps an exact fit unchanged, no
        # full-detail rehearsal needed (that doubled the wait on a ragged line)
        stage(None if len(targets) > 1 else [1.0], staged)
        total = sum(result["new_vertices"] for _target, _fam, result, _objects in staged)
        if total > limit and staged and len(targets) > 1:
            took = {target.name: result["new_vertices"] for target, _f, result, _o in staged}
            for _target, _fam, _result, objects in staged:
                for obj in objects:
                    _remove_object(obj)
            staged.clear()
            targets = [t for t in targets if t.name in took]
            stage([max(1, took[t.name]) for t in targets], staged)
        total = sum(result["new_vertices"] for _target, _fam, result, _objects in staged)
        budget_note = None
        if total > limit:
            budget_note = ('Budget %d: cannot reduce further. This line requires at least %d new vertices; the minimum cut was used.' % (limit, total))
        elif len(staged) == 1:
            budget_note = staged[0][2].get("budget_note")
        elif any(result.get("budget", {}).get("coarsened") for _t, _f, result, _o in staged):
            budget_note = 'Budget %d: %d new vertices - cut simplified' % (limit, total)
        if budget_note:
            log(budget_note)
        replacing = set()
        groups = {}
        for target, fam, result, objects in staged:
            if result["was_piece"]:
                replacing.add(target)
            else:
                replacing.update(family_members(fam))
            groups.setdefault(fam, []).extend(objects)
        info = {}
        for fam, objects in groups.items():
            siblings = [o for o in family_members(fam) if o not in replacing]
            for obj in siblings:
                for layer in obj.data.uv_layers:
                    values = np.empty(len(layer.data) * 2, dtype=np.float32)
                    layer.data.foreach_get("uv", values)
                    uv_backup.append((obj.data, layer.name, values))
            uv_names = list(dict.fromkeys(name for _target, group_fam, result, _objects in staged
                                         if group_fam == fam for name in result["uv_names"]))
            info = uvpack.pack([o.data for o in siblings + objects], uv_names,
                               P.uv_margin, log, tile=P.uv_tile)
        retiring = replacing | {target for target, _fam, result, _objects in staged
                                if not result["was_piece"] and not P.keep_original}
        input_state = [(target, target.get(FAMILY), target.hide_viewport,
                        _hidden(target), target.hide_render)
                       for target, _fam, result, _objects in staged if not result["was_piece"]]
        retired_names = _retire_names(retiring)
        created = []
        for target, fam, result, objects in staged:
            if not result["was_piece"]:
                target[FAMILY] = fam
                if P.keep_original:
                    _hide(target, True)
                    target.hide_render = True
            for index, obj in enumerate(objects):
                obj[FAMILY] = fam
                obj.name = "%s_%02d" % (result["source_name"], index)
                obj.data.name = obj.name
                created.append(obj)
            scene[DP.LAST] = fam
        bpy.context.view_layer.update()
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in created if created else obj.name in selected)
        bpy.context.view_layer.objects.active = created[0] if created else active
        bpy.context.view_layer.update()
        summary = {"pieces": len(created), "cut": len(staged), "skipped": skipped,
                   "created": [o.name for o in created], "new_vertices": total,
                   "budget_note": budget_note,
                   "family": staged[-1][1] if staged else None, **info}
    except Exception:
        for _target, _fam, _result, objects in staged:
            for obj in objects:
                _remove_object(obj)
        _restore_retired_names(retired_names)
        for target, family, hide_viewport, hidden, hide_render in input_state:
            if family is None:
                if FAMILY in target:
                    del target[FAMILY]
            else:
                target[FAMILY] = family
            target.hide_viewport = hide_viewport
            _hide(target, hidden)
            target.hide_render = hide_render
        for mesh, name, values in uv_backup:
            mesh.uv_layers[name].data.foreach_set("uv", values)
        if last is None:
            if DP.LAST in scene:
                del scene[DP.LAST]
        else:
            scene[DP.LAST] = last
        bpy.context.view_layer.update()
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj.name in selected)
        bpy.context.view_layer.objects.active = active
        raise
    else:
        for obj in retiring:
            _remove_object(obj)
        bpy.context.view_layer.update()
        return summary
    finally:
        for clone in clones:
            _remove_object(clone)


# --------------------------------------------------------------------------
# cutting by a shape: a closed mesh the artist modelled leaves its own hole
# --------------------------------------------------------------------------

SHAPE_FID = 1 << 26                          # face ids of shape walls, clear of slab and channel ids
SHAPE_CREASE = math.cos(math.radians(30.0))  # a sharper edge of the shape is a real edge of the hole
SHAPE_CONE = math.cos(math.radians(70.0))    # one unwrap island bends at most this far from its first face
SHADE = "_slicer_shade"                      # face, INT - temporary: hard edges only between these groups


def _shape_look(pre, P):
    """The material's break recipe for shape cutters - the warp, relief,
    rounding and grid step a drawn line gets on this model - or None for a
    plain cut (no roughness and no rounding, or a model too thin to measure)."""
    flat = bool(getattr(P, "flat_cuts", False))
    rough = 0.0 if flat else max(0.0, min(1.0, P.roughness))
    soft = 0.0 if flat else max(0.0, min(1.0, P.softness))
    if not getattr(pre, "measured", False) or (rough <= 0.0 and soft <= 0.0):
        return None
    spacing = pre.spacing
    bump = 0.18 * (1.2 / 0.18) ** max(0.0, min(1.0, P.bump_size))
    wavelength = spacing * bump
    grain = pre.grain_w if P.style == "FIBRE" else None
    warp = WP.Warp(P.style, wavelength, rough, P.seed, grain=grain)
    face = WP.STYLE_SHAPES[P.style].get("face")
    relief = WP.Relief(P.style, wavelength,
                       rough * (face["amp"] if face else 0.0) * spacing, P.seed, grain=grain)
    if relief.amplitude > 0.4 * getattr(relief, "wavelength", 0.0):
        relief.amplitude = 0.4 * relief.wavelength
    w = soft * ROUND_WIDTH * spacing
    h = spacing / 3.0
    if warp.amplitude > 0.0:
        h = min(h, wavelength / DETAIL_DIV.get(P.detail, 3.4))
    if relief.amplitude > 0.0:
        h = min(h, relief.wavelength / DETAIL_DIV_RELIEF.get(P.detail, 1.7))
    if w > 0.0:
        h = min(h, max(w / 3.5, spacing / BAND_DIV.get(P.detail, 24.0)))
    h *= max(1.0, float(getattr(P, "coarse", 1.0) or 1.0))
    return dict(warp=warp, relief=relief, w=w, h=h,
                budget=TRI_BUDGET.get(P.detail, 110000),
                bvh=_vol_bvh(pre.vol_me) if w > 0.0 else None,
                pad=3.0 * (warp.amplitude + relief.amplitude + w) + 2.0 * h)


def _shape_surface(obj, pre):
    """bmesh of the artist's closed mesh in working space, normals outward.
    Its own UVs and attributes stay behind - the hole's walls get fresh ones
    in the break square."""
    dg = bpy.context.evaluated_depsgraph_get()
    src = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), depsgraph=dg)
    bm = bmesh.new()
    bm.from_mesh(src)
    bpy.data.meshes.remove(src)
    try:
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        if not bm.faces:
            raise SlicerError('Cutter "%s" has no faces.' % obj.name)
        if any(not e.is_manifold for e in bm.edges):
            raise SlicerError('Cutter "%s" is open. Use a closed mesh with no holes; give the shape thickness using Extrude or Solidify.' % obj.name)
        M = pre.norm @ obj.matrix_world
        for v in bm.verts:
            v.co = M @ v.co
        bm.normal_update()
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        if bm.calc_volume() < 1e-9 * WORK ** 3:
            raise SlicerError('Cutter "%s" is flat; the shape has no volume.' % obj.name)
    except Exception:
        bm.free()
        raise
    return bm


def _shape_regions(bm, cone):
    """Face groups that grow across smooth edges (dihedral under 30°) and
    stop where a group bends more than `cone` from its first face. With the
    cone they are the unwrap islands (a round tube opens in strips); without
    it (cone=-2) the hole's real faces, the only hard edges it gets."""
    bm.faces.index_update()
    region = [-1] * len(bm.faces)
    n = 0
    for f0 in bm.faces:
        if region[f0.index] >= 0:
            continue
        n0 = f0.normal.copy()
        region[f0.index] = n
        stack = [f0]
        while stack:
            f = stack.pop()
            for e in f.edges:
                if e.seam:
                    continue
                for g in e.link_faces:
                    if region[g.index] >= 0 or f.normal.dot(g.normal) < SHAPE_CREASE \
                            or n0.dot(g.normal) < cone:
                        continue
                    region[g.index] = n
                    stack.append(g)
        n += 1
    return region


def _shape_fit(look, bm):
    """The material's relief and warp are sized for pieces of a whole cut; a
    shape smaller than those would melt into them (a star in wood smeared to
    needles). Keep them within a third of the shape's own thickness."""
    area = sum(f.calc_area() for f in bm.faces)
    limit = 0.35 * 3.0 * bm.calc_volume() / max(area, 1e-12)
    total = look["warp"].amplitude + look["relief"].amplitude
    if total <= limit:
        return look
    k = limit / total
    out = dict(look)
    out["warp"] = copy.copy(look["warp"])
    out["warp"].amplitude *= k
    out["relief"] = copy.copy(look["relief"])
    out["relief"].amplitude *= k
    out["pad"] = 3.0 * (out["warp"].amplitude + out["relief"].amplitude + look["w"]) + 2.0 * look["h"]
    return out


def _shape_refine(bm, look, pre):
    """Split the cutter's edges near the model until none is longer than the
    material's grid step: the relief and the warp need points to move."""
    pad = look["pad"]
    lo = pre.vlo - Vector((pad,) * 3)
    hi = pre.vhi + Vector((pad,) * 3)

    def near(verts):
        return all(min(v.co[i] for v in verts) <= hi[i] and max(v.co[i] for v in verts) >= lo[i]
                   for i in range(3))

    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    h = look["h"]
    area = sum(f.calc_area() for f in bm.faces if near(f.verts))
    if 4.0 * area / (h * h) > look["budget"]:
        h = math.sqrt(4.0 * area / look["budget"])
    for _ in range(32):
        long = [e for e in bm.edges if e.calc_length() > h and near(e.verts)]
        if not long:
            break
        bmesh.ops.subdivide_edges(bm, edges=long, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        if len(bm.faces) > 1.5 * look["budget"]:
            break
    look["h"] = h


def _shape_bend(bm, look):
    """The material's relief along the normals - fading out towards the
    shape's sharp edges so a star keeps its points - then its warp."""
    relief, warp = look["relief"], look["warp"]
    bm.normal_update()
    if relief.amplitude > 0.0:
        crease = {v for e in bm.edges if len(e.link_faces) == 2 and
                  e.link_faces[0].normal.dot(e.link_faces[1].normal) < SHAPE_CREASE for v in e.verts}
        tree = None
        if crease:
            tree = kdtree.KDTree(len(crease))
            for i, v in enumerate(crease):
                tree.insert(v.co, i)
            tree.balance()
        lift = [v.normal * relief.height(v.co, tree.find(v.co)[2] if tree else 1e9) for v in bm.verts]
        for v, dv in zip(bm.verts, lift):
            v.co += dv
    if warp.amplitude > 0.0:
        for v in bm.verts:
            v.co = warp(v.co)
    bm.normal_update()


def _shape_round(V, F, N, bvh, w, sign):
    """The rounded rim: near the skin the cutter gives way by the rounding
    offset - outward for the hole (its edge rounds), inward for the plug -
    eased off wherever the offset would fold the cutter through itself."""
    sd = np.empty(len(V))
    for k, q in enumerate(V):
        loc, nor, _i, d = bvh.find_nearest(Vector(q))
        sd[k] = -1.0 if loc is None else (d if (Vector(q) - loc).dot(nor) < 0.0 else -d)
    sa = np.where(sd <= 0.0, w, np.where(sd < w, w * np.clip(1.0 - sd / w, 0.0, 1.0) ** 2.5, 0.0))
    for _ in range(8):
        W = V + sign * N * sa[:, None]
        bad = _crossings(W, F)
        if not bad.any():
            return W
        pts = np.unique(F[bad].ravel())
        if not sa[pts].any():
            return W
        sa[pts] *= 0.5
    return V + sign * N * sa[:, None]


def _shape_mesh(V, faces, chart, shade, pre, base_fid):
    me = bpy.data.meshes.new("_slicer_shape")
    me.from_pydata([tuple(p) for p in V], [], faces)
    nf = len(me.polygons)
    _set_face_attr(me, CUT, "BOOLEAN", np.ones(nf, dtype=bool))
    _set_face_attr(me, FID, "INT", base_fid + np.asarray(chart, dtype=np.int32))
    _set_face_attr(me, SHADE, "INT", base_fid + np.asarray(shade, dtype=np.int32))
    _set_face_attr(me, SRCF, "INT", np.full(nf, -1, dtype=np.int32))
    me.polygons.foreach_set("material_index", np.full(nf, pre.inside_mat_index or 0, dtype=np.int32))
    for uv_name in pre.uv_names:
        me.uv_layers.new(name=uv_name)
    me.update()
    return me


def _shape_cutters(obj, pre, base_fid, look):
    """(cutter for the hole, cutter for the plug) of one artist's shape. They
    are one mesh unless rounded edges part them, like the two sides of a
    drawn cut's slab."""
    bm = _shape_surface(obj, pre)
    try:
        # islands and hard edges come from the clean shape: on the rough wall
        # nearly every edge is sharp, and judged there the unwrap fell apart
        # into a thousand crumbs. Splitting and triangulating carry the ids.
        chart_l = bm.faces.layers.int.new("_slicer_chart")
        shade_l = bm.faces.layers.int.new("_slicer_shade_group")
        for f, c, g in zip(bm.faces, _shape_regions(bm, SHAPE_CONE), _shape_regions(bm, -2.0)):
            f[chart_l] = c
            f[shade_l] = g
        if look is not None:
            look = _shape_fit(look, bm)
            _shape_refine(bm, look, pre)
            _shape_bend(bm, look)
        bm.verts.index_update()
        chart = [f[chart_l] for f in bm.faces]
        shade = [f[shade_l] for f in bm.faces]
        V = np.array([tuple(v.co) for v in bm.verts], dtype=np.float64)
        faces = [[v.index for v in f.verts] for f in bm.faces]
        N = np.array([tuple(v.normal) for v in bm.verts], dtype=np.float64)
    finally:
        bm.free()
    if look is None or look["w"] <= 0.0:
        me = _shape_mesh(V, faces, chart, shade, pre, base_fid)
        return me, me
    F = np.array(faces, dtype=np.int64)
    hole = _shape_mesh(_shape_round(V, F, N, look["bvh"], look["w"], 1.0), faces, chart, shade,
                       pre, base_fid)
    plug = _shape_mesh(_shape_round(V, F, N, look["bvh"], look["w"], -1.0), faces, chart, shade,
                       pre, base_fid)
    return hole, plug


def _shape_maker(names, keep_plug=False):
    """Piece generator for shape cutters: the model minus each shape, and
    with keep_plug what each shape took out as a piece of its own. The walls
    break like any cut of the chosen material - its roughness, bumps, rounded
    edges, detail and grain, bent by the same warp field - and metal tears
    and bends at the rim."""

    def make(pre, P, rng, log, mark):
        pre.keep_slivers = True       # the shape is the artist's: no thin bit is fused back
        try:
            _measure(pre, P, rng)
            pre.measured = True
        except SlicerError:
            pre.measured = False
            pre.no_bend = True
            log('Shape cut: model too thin for material relief; using a flat cut')
        look = _shape_look(pre, P)
        cutters = []
        current, plugs = None, []
        whole = pre.vol_me
        try:
            for k, name in enumerate(names):
                obj = bpy.data.objects.get(name)
                if obj is not None:
                    cutters.append(_shape_cutters(obj, pre, SHAPE_FID + (k << 12), look))
            mark("cutters")
            for hole, plug in cutters:
                if keep_plug:
                    piece = _boolean_single(pre, plug, "INTERSECT", log)
                    if piece is not None:
                        plugs.append(piece)
                m = _boolean_single(pre, hole, "DIFFERENCE", log)
                if m is not None:
                    if current is not None:
                        bpy.data.meshes.remove(current)
                    current = m
                    pre.vol_me = current
        finally:
            pre.vol_me = whole
            for pair in cutters:
                for c in {id(x): x for x in pair}.values():
                    bpy.data.meshes.remove(c)
        mark("booleans")
        return ([current] if current is not None else []) + plugs

    make.budget_kind = "shape"
    make.bend = "halves"            # metal: the rim of the hole tears and bends, crumbs stay flat
    return make


def shape_cut(jobs, P, keep_plug=False, log=print, progress=None):
    """Cut holes the shape of closed meshes the artist modelled.

    jobs: [(target object, [cutter object names])] - each target with the
    shapes that reach into it. A target the shapes do not really touch is
    left alone. Each family's break UVs are laid out once, at the end."""
    P = copy.copy(P)
    P.cut_vertex_limit = 0          # the shape is the shape: there is nothing to coarsen
    done, skipped, families = [], [], {}
    for obj, names in jobs:
        try:
            r = run(obj, P, log=log, progress=progress, make=_shape_maker(names, keep_plug),
                    repack=False)
        except SlicerError as e:
            skipped.append((obj.name, str(e)))
            continue
        done.append(r)
        families[r["family"]] = r["uv_names"]
    info = {}
    for fam, uv_names in families.items():
        info = uvpack.pack([o.data for o in family_members(fam)], uv_names,
                           P.uv_margin, log, tile=P.uv_tile)
    created = [n for r in done for n in r["created"]]
    return {"pieces": len(created), "cut": len(done), "skipped": skipped,
            "created": created, "new_vertices": sum(r["new_vertices"] for r in done), **info}
