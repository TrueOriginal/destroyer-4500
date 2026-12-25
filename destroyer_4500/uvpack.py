# SPDX-License-Identifier: GPL-3.0-or-later
"""Lay the break faces out in their own UV square, next to the artist's atlas.

Every cut face arrives from the cutter already unwrapped (see unwrap.py), in
working-space units, so the islands only need packing - and because they all
share those units, one common scale gives every piece the same texel density.
The old grid gave a crumb as much of the tile as a boulder.

Islands never overlap (Blender's own box packer places them), so the layout is
also safe for a lightmap channel. Nothing outside the chosen square is touched:
the artist's own UVs keep every coordinate they had.
"""

import math

import numpy as np
from mathutils import geometry

CUT = "slicer_cut"
FID = "slicer_fid"

# where the break faces go, as the lower-left corner of a unit square
TILES = {"LEFT": (-1.0, 0.0), "RIGHT": (1.0, 0.0), "UP": (0.0, 1.0)}


def _face_vals(me, name, dtype):
    a = me.attributes.get(name)
    if a is None or a.domain != "FACE":
        return None
    vals = np.empty(len(me.polygons), dtype=dtype)
    a.data.foreach_get("value", vals)
    return vals


def _components(n, a, b):
    """Connected components of n nodes joined by pairs (a, b), as a label per
    node (the smallest index in its component). Vectorised union-find."""
    parent = np.arange(n)
    if len(a) == 0:
        return parent
    while True:
        pa = parent[a]
        pb = parent[b]
        if np.array_equal(pa, pb):
            return parent
        m = np.minimum(pa, pb)
        np.minimum.at(parent, pa, m)
        np.minimum.at(parent, pb, m)
        while True:
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt


def island_of_loops(me, uv=None):
    """Island label for every corner of a cut face, -1 for the skin.

    An island is what the UV editor calls one: cut faces joined through an
    edge whose two ends carry the same UV on both sides. Nothing else is
    needed, so a family can be re-packed at any time, whatever cut it."""
    cut = _face_vals(me, CUT, bool)
    if cut is None or not cut.any():
        return None
    nf, nl = len(me.polygons), len(me.loops)
    ls = np.empty(nf, dtype=np.int32)
    lt = np.empty(nf, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    ce = np.empty(nl, dtype=np.int32)
    me.loops.foreach_get("edge_index", ce)
    face_of = np.repeat(np.arange(nf, dtype=np.int32), lt)
    idx = np.arange(nl)
    nxt = np.where(idx + 1 < (ls + lt)[face_of], idx + 1, ls[face_of])
    sel = np.nonzero(cut[face_of])[0]
    order = np.argsort(ce[sel], kind="stable")
    L = sel[order]
    e = ce[L]
    same = np.nonzero(e[1:] == e[:-1])[0]
    la, lb = L[same], L[same + 1]
    if uv is not None and len(la):
        eps = 1e-6
        ok = (np.abs(uv[la] - uv[nxt[lb]]).max(axis=1) < eps) & \
             (np.abs(uv[nxt[la]] - uv[lb]).max(axis=1) < eps)
        la, lb = la[ok], lb[ok]
    lab = _components(nf, face_of[la], face_of[lb])
    out = np.full(nl, -1, dtype=np.int64)
    out[sel] = lab[face_of[sel]]
    return out


def pack(meshes, uv_names, margin, log=print, tile="LEFT"):
    """Pack every mesh's cut islands into one unit square (see TILES).

    margin: gap between islands and around the square, in UV units.
    """
    if not uv_names:
        return {"uv_islands": 0}
    tx, ty = TILES.get(tile, TILES["LEFT"])
    items = []
    per_mesh = []
    for mi, me in enumerate(meshes):
        if uv_names[0] not in me.uv_layers:
            per_mesh.append(None)
            continue
        nl = len(me.loops)
        uv0 = np.empty(nl * 2, dtype=np.float32)
        me.uv_layers[uv_names[0]].data.foreach_get("uv", uv0)
        uv0 = uv0.reshape(-1, 2).astype(np.float64)
        lab = island_of_loops(me, uv0)
        if lab is None:
            per_mesh.append(None)
            continue
        # Every island back to real size first: sqrt(3D area / UV area). The
        # input can be anything - a fresh unwrap, or islands a previous pack
        # already scaled - and the family still comes out at one density.
        nf = len(me.polygons)
        ls = np.empty(nf, dtype=np.int32)
        me.polygons.foreach_get("loop_start", ls)
        farea = np.empty(nf, dtype=np.float32)
        me.polygons.foreach_get("area", farea)
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        tl = np.empty(nt * 3, dtype=np.int32)
        tp = np.empty(nt, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        me.loop_triangles.foreach_get("polygon_index", tp)
        tuv = uv0[tl.reshape(-1, 3)]
        d1 = tuv[:, 1] - tuv[:, 0]
        d2 = tuv[:, 2] - tuv[:, 0]
        fuv = np.bincount(tp, weights=0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]),
                          minlength=nf)
        flab = lab[ls]
        cf = flab >= 0
        ulab, finv = np.unique(flab[cf], return_inverse=True)
        A3 = np.bincount(finv, weights=farea[cf].astype(np.float64), minlength=len(ulab))
        A2 = np.bincount(finv, weights=fuv[cf], minlength=len(ulab))
        s_lab = np.sqrt(np.divide(A3, A2, out=np.zeros_like(A3), where=A2 > 1e-30))
        scale_of = dict(zip(ulab.tolist(), s_lab.tolist()))
        loops = np.nonzero(lab >= 0)[0]
        labs = lab[loops]
        order = np.argsort(labs, kind="stable")
        loops, labs = loops[order], labs[order]
        groups = np.split(loops, np.nonzero(np.diff(labs))[0] + 1)
        per_mesh.append(loops)
        for g in groups:
            pts = uv0[g] * scale_of.get(int(lab[g[0]]), 1.0)
            if len(pts) < 3 or not np.isfinite(pts).all():
                continue
            ang = geometry.box_fit_2d(pts.tolist())
            best = None
            for a_ in (ang, -ang):
                c, s = math.cos(a_), math.sin(a_)
                rp = pts @ np.array([[c, s], [-s, c]])
                mn, mx = rp.min(axis=0), rp.max(axis=0)
                area = float(np.prod(mx - mn))
                if best is None or area < best[0]:
                    best = (area, rp - mn, mx - mn)
            _a, rp, (w, h) = best
            if h > w:
                # tall islands lie down: the packer fills rows better
                rp = np.stack([rp[:, 1], w - rp[:, 0]], axis=1)
                w, h = h, w
            items.append({"mi": mi, "loops": g, "pts": rp, "w": float(w), "h": float(h)})
    if not items:
        return {"uv_islands": 0}

    usable = 1.0 - 2.0 * margin
    scale = usable / math.sqrt(sum(it["w"] * it["h"] for it in items) * 1.6)
    boxes = None
    for _ in range(3):
        gap = margin / max(scale, 1e-12)
        boxes = [[0.0, 0.0, it["w"] + gap, it["h"] + gap] for it in items]
        W, H = geometry.box_pack_2d(boxes)
        new_scale = usable / max(W, H, 1e-12)
        done = abs(new_scale - scale) < 0.01 * scale
        scale = new_scale
        if done:
            break
    gap = margin / max(scale, 1e-12) if boxes is None else boxes[0][2] - items[0]["w"]

    # new coordinates, then one write per mesh and layer
    new_uv = {}
    covered = 0.0
    for it, (bx, by, _bw, _bh) in zip(items, boxes):
        xy = (it["pts"] + np.array([bx + gap * 0.5, by + gap * 0.5])) * scale
        xy += np.array([tx + margin, ty + margin])
        new_uv.setdefault(it["mi"], []).append((it["loops"], xy))
        covered += it["w"] * it["h"] * scale * scale
    for mi, parts in new_uv.items():
        me = meshes[mi]
        loops = np.concatenate([p[0] for p in parts])
        xy = np.concatenate([p[1] for p in parts])
        nl = len(me.loops)
        for name in uv_names:
            if name not in me.uv_layers:
                continue
            data = np.empty(nl * 2, dtype=np.float32)
            layer = me.uv_layers[name].data
            layer.foreach_get("uv", data)
            data = data.reshape(-1, 2)
            data[loops] = xy
            layer.foreach_set("uv", data.ravel())
    if log:
        log("UV: %d островов, одна плотность текселей на все куски, заполнено %.0f%% квадрата"
            % (len(items), covered * 100.0))
    return {"uv_islands": len(items), "uv_scale": scale, "uv_fill": round(covered, 3)}
