# SPDX-License-Identifier: GPL-3.0-or-later
"""Impact recipes: projectiles applied in order, on temporary working meshes.

Each hit is a projectile (see penetrate.py): it goes in where its line
crosses the surface and breaks the material as deep as it got. The first
hit breaks the whole model; every later one breaks only the pieces its line
passes through, so cracks already there stop the new ones - as they do in
a real wall. The piece slider is a budget for the whole recipe, shared by
strength, not repeated per hit.
"""
import copy
import hashlib
import random

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import penetrate as PN
from .penetrate import Hit  # noqa: F401  (the recipe's snapshot type)

HIT = "slicer_hit_id"
PATH = "slicer_hit_path"


def _shares(total, weights):
    """Integer shares with a deterministic largest-remainder tie break."""
    if not weights or total <= 0:
        return [0] * len(weights)
    w = np.asarray(weights, dtype=np.float64)
    exact = total * w / max(float(w.sum()), 1e-30)
    out = np.floor(exact).astype(int)
    for i in sorted(range(len(w)), key=lambda k: (-(exact[k] - out[k]), k))[:total - int(out.sum())]:
        out[i] += 1
    return out.tolist()


def _seed(base, hit, path, first=False):
    # the first hit with its own variant 0 keeps the plain cut's sequence
    if first and hit.seed == 0:
        return base
    key = "%d:%s:%d:%s" % (base, hit.uid, hit.seed, path)
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little") & 0x7fffffff


def copy_recipe(source, targets):
    """Keep the recipe on children too, including when no original is retained."""
    recipe = getattr(source, "slicer_impacts", None)
    if recipe is None or not recipe.hits:
        return
    for obj in targets:
        dest = obj.slicer_impacts
        dest.enabled = recipe.enabled
        dest.active_index = recipe.active_index
        dest.hits.clear()
        for hit in recipe.hits:
            row = dest.hits.add()
            for name in ("uid", "auto", "object", "enabled", "strength", "caliber", "caliber_auto",
                         "channel", "focus", "seed", "zone"):
                setattr(row, name, getattr(hit, name))


def calibre(pre, hit):
    """The projectile's diameter in working units."""
    from . import engine as E
    if hit.caliber > 0.0:
        return hit.caliber * pre.world_scale
    return PN.AUTO_CALIBRE * E.WORK


def passes_in(pre, volume, hit, style):
    """The hit's passes through `volume` (an S.Volume in working space)."""
    from . import engine as E
    O = pre.norm @ hit.origin
    D = (pre.norm.to_3x3() @ hit.direction).normalized()
    bvhs = [b for b, _lo, _hi in volume.closed + volume.open]
    return PN.trace(bvhs, volume.inside, O, D, hit.length * pre.world_scale, volume.far,
                    1e-5 * E.WORK, rod=hit.rod, style=style, calibre=calibre(pre, hit))


def snapshot(pre, hit, passes, style):
    """What Boom and the metal bend need of a hit, in world space."""
    d = calibre(pre, hit)
    W = pre.world_from_work
    out = []
    for p in passes:
        pl = PN.plan(p, d, hit.strength, style, 10.0)
        s = 1.0 / pre.world_scale
        out.append(dict(uid=hit.uid, entry=W @ p.entry, end=W @ p.end, back=W @ p.back,
                        through=p.through, scab=p.scab, strength=hit.strength,
                        crater=pl["h_c"] * s, exit=pl.get("h_x", 0.0) * s,
                        reach=pl["reach"] * s, calibre=d * s))
    return out


def _volume_of(me):
    from . import engine as E
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    part = (co.tolist(), tri.reshape(-1, 3).tolist(), Vector(co.min(axis=0)), Vector(co.max(axis=0)))
    return E.S.Volume([part], [], E.WORK)


def pieces(pre, P, rng, log, mark):
    from . import engine as E

    hits = tuple(h for h in P.impacts if h.strength > 0.0)
    if not hits:
        raise E.SlicerError("Нет включённых ударов с ненулевой силой")
    if len(hits) == 1:
        hit = hits[0]
        local = copy.copy(P)
        local.impacts = (hit,)
        local.seed = _seed(P.seed, hit, "root", first=True)
        results = E._voronoi_pieces(pre, local, random.Random(int(local.seed) * 1000003 + 11), log, mark)
        pre.hit_snapshot = snapshot(pre, hit, pre.passes, P.style)
        for k, mesh in enumerate(results):
            mesh[HIT] = hit.uid
            mesh[PATH] = "root/%s:%d" % (hit.uid, k)
        return results

    # several hits, in order: trace each through the whole model first
    E._measure(pre, P, random.Random(int(P.seed) * 1000003 + 11))
    traced = []
    for hit in hits:
        passes = passes_in(pre, pre.volume, hit, P.style)
        if not passes:
            raise E.SlicerError("Удар «%s» не достаёт до объекта: удлините стрелку или "
                                "направьте её в модель" % (hit.name or hit.uid))
        traced.append((hit, passes))
    pre.hit_snapshot = [s for hit, passes in traced for s in snapshot(pre, hit, passes, P.style)]
    pre.passes = traced[0][1]

    budget = max(int(P.pieces) - 1, len(hits))
    shares = _shares(budget, [h.strength for h in hits])
    current = [pre.vol_me.copy()]
    current[0][PATH] = "root"
    fid_base = 0
    old_fid = E._face_attr(current[0], E.FID, "INT")
    if old_fid is not None and len(old_fid):
        fid_base = int(old_fid.max()) + 1
    target = float(getattr(P, "vertex_target", 0.0) or 0.0)
    est_sum = est_full = 0.0
    floor = False
    carry = 0
    for step, ((hit, passes), share) in enumerate(zip(traced, shares)):
        allowance = share + carry
        if allowance <= 0:
            continue
        # the pieces this projectile really went through; a crack already
        # there stops the new ones, so nothing else breaks
        candidates = []
        for i, me in enumerate(current):
            if step == 0:
                candidates.append((i, 1.0))
                continue
            inside = passes_in(pre, _volume_of(me), hit, P.style)
            if inside:
                depth = sum(p.depth for p in inside)
                candidates.append((i, max(depth, 1e-9) * max(E._mesh_volume(me), 1e-12) ** (1.0 / 3.0)))
        allocated = _shares(allowance, [w for _i, w in candidates])
        by_index = {i: n for (i, _w), n in zip(candidates, allocated) if n > 0}
        out = []
        added = 0
        for i, me in enumerate(current):
            extra = by_index.get(i, 0)
            if extra == 0:
                out.append(me)
                continue
            path = str(me.get(PATH, "root"))
            local = copy.copy(P)
            local.impacts = (hit,)
            local.pieces = extra + 1
            local.shell_thickness = 0.0
            local.seed = _seed(P.seed, hit, path, first=step == 0)
            if target > 0.0:
                local.vertex_target = target * (extra + 1) / max(budget + 1, 1)
                local.budget_full_ok = float(getattr(P, "budget_full_ok", 0.0) or 0.0) * \
                    (extra + 1) / max(budget + 1, 1)
            if pre.grain_w is not None and P.grain_axis is None:
                local.grain_axis = pre.W.to_3x3().inverted_safe() @ pre.grain_w
            child = copy.copy(pre)
            child.me = me.copy()
            child.decal_mes = []
            child.fid_offset = fid_base
            E._split_parts(child, local, log)
            try:
                child_rng = random.Random(int(local.seed) * 1000003 + 11)
                try:
                    results = E._voronoi_pieces(child, local, child_rng, log, mark)
                except E.SlicerError:
                    if step == 0:
                        raise
                    out.append(me)          # this piece turned out to be out of its way
                    continue
                # the coarsest break grid of all the hits: the live relief's floor
                pre.h = max(float(getattr(pre, "h", 0.0) or 0.0), float(getattr(child, "h", 0.0) or 0.0))
                est_sum += float(getattr(child, "budget_est", 0.0) or 0.0)
                est_full += float(getattr(child, "budget_est_full", 0.0) or 0.0)
                floor = floor or bool(getattr(child, "budget_floor", False))
                group = []
                for result in results:
                    if result.polygons:
                        group.extend(E._split_islands(result))
                    else:
                        bpy.data.meshes.remove(result)
                group = E._merge_slivers(group, child.spacing, log)
                for result in group:
                    if child.glass_complex is not None:
                        E.PA.clean_collapsed_faces(result, 1e-8 * E.WORK)
                    E._drop_flaps(result)
                fid_base = getattr(child, "fid_end", fid_base)
                if child.glass_complex is not None:
                    pre.glass_complex = True  # final-space collapsed-face repair
                if len(group) < 2:
                    for result in group:
                        bpy.data.meshes.remove(result)
                    out.append(me)
                    continue
                added += len(group) - 1
                for k, result in enumerate(group):
                    result[HIT] = hit.uid
                    result[PATH] = "%s/%s:%d" % (path, hit.uid, k)
                out.extend(group)
                bpy.data.meshes.remove(me)
            finally:
                for name in ("me", "vol_me"):
                    mesh = getattr(child, name, None)
                    if mesh is not None and mesh.users == 0:
                        bpy.data.meshes.remove(mesh)
                for mesh in child.decal_mes:
                    if mesh.users == 0:
                        bpy.data.meshes.remove(mesh)
        current = out
        carry = max(0, allowance - added)
        log("удар %d: сила %.2f, глубина %.3f%s, новых частей %d, всего %d" % (
            step + 1, hit.strength, sum(p.depth for p in passes) / pre.world_scale,
            " насквозь" if passes[-1].through else "", added, len(current)))
    if target > 0.0:
        pre.budget_est, pre.budget_est_full, pre.budget_floor = est_sum, est_full, floor
    mark("booleans")
    return current
