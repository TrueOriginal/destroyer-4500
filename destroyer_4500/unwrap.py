# SPDX-License-Identifier: GPL-3.0-or-later
"""Unwrap the cutters - the surfaces the model is cut WITH - before the cut.

Every break face a piece will ever have is a clipped copy of one Voronoi face
of the cutter complex. So the unwrap is done once, here, on the cutter's final
bent surface, and the boolean hands it over to the pieces: the new faces
arrive already unwrapped, and nobody has to find them among the artist's own
faces afterwards to unwrap them there.

Blender's own unwrapper does the work (Geometry Nodes "UV Unwrap": Angle Based
by default, the same solver as the U menu), so the islands are unfolded rather
than projected - a flat projection of a bent, sheared surface stretches the
texture by up to 1.7x on rough stone.

Each Voronoi face goes in as its own separate piece of mesh, so it comes out as
exactly one island; its scale is then reset from its real 3D area, which gives
every island of every piece the same texel density.
"""

import bpy
import numpy as np

UV_ATTR = "_slicer_uv"
GROUP = "_slicer_unwrap"
CUT = "slicer_cut"
SEAM = "_slicer_seam"

METHODS = {"ANGLE_BASED": "Angle Based", "CONFORMAL": "Conformal",
           "MINIMUM_STRETCH": "Minimum Stretch"}


def _node_group(method):
    ng = bpy.data.node_groups.new(GROUP, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    uw = ng.nodes.new("GeometryNodeUVUnwrap")
    uw.inputs["Method"].default_value = METHODS.get(method, "Angle Based")
    uw.inputs["Margin"].default_value = 0.0
    uw.inputs["Fill Holes"].default_value = True
    st = ng.nodes.new("GeometryNodeStoreNamedAttribute")
    st.data_type = "FLOAT2"
    st.domain = "CORNER"
    st.inputs["Name"].default_value = UV_ATTR
    ng.links.new(gi.outputs[0], st.inputs["Geometry"])
    ng.links.new(uw.outputs["UV"], st.inputs["Value"])
    ng.links.new(st.outputs["Geometry"], go.inputs[0])
    return ng


def unwrap_faces(T, keys, method="ANGLE_BASED", log=None):
    """Unwrap the final (bent) triangles of every Voronoi face in `keys` as
    its own island and store the result in T.tri_uv[key] (working-space
    units, one texel density for all). Needs voronoi.finalize() first.
    Returns the number of islands."""
    keys = [k for k in keys if k in T.tri_arr]
    if not keys:
        return 0
    # every face gets its own copy of its vertices -> one island per face
    vert_ids, faces, counts = [], [], []
    off = 0
    for k in keys:
        A = T.tri_arr[k]
        u, inv = np.unique(A.ravel(), return_inverse=True)
        vert_ids.append(u)
        faces.append(inv.reshape(-1, 3) + off)
        counts.append(len(A))
        off += len(u)
    V = T.P[np.concatenate(vert_ids)]
    F = np.concatenate(faces)
    counts = np.array(counts)
    fk = np.repeat(np.arange(len(keys)), counts)
    nv, nf = len(V), len(F)

    me = bpy.data.meshes.new("_slicer_uvtmp")
    me.vertices.add(nv)
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)

    obj = bpy.data.objects.new("_slicer_uvtmp", me)
    bpy.context.scene.collection.objects.link(obj)
    ng = _node_group(method)
    mod = obj.modifiers.new("unwrap", "NODES")
    mod.node_group = ng
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        em = obj.evaluated_get(dg).data
        attr = em.attributes.get(UV_ATTR)
        if attr is None or len(attr.data) != nf * 3:
            if log:
                log("развёртка ножей не удалась - остаётся плоская проекция")
            return 0
        uv = np.empty(nf * 3 * 2, dtype=np.float32)
        attr.data.foreach_get("vector", uv)
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(me)
        bpy.data.node_groups.remove(ng)

    # per island: rescale from its real 3D area -> one texel density for all
    U = uv.reshape(nf, 3, 2).astype(np.float64)
    a3 = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    d1 = U[:, 1] - U[:, 0]
    d2 = U[:, 2] - U[:, 0]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    A3 = np.bincount(fk, weights=a3, minlength=len(keys))
    A2 = np.bincount(fk, weights=a2, minlength=len(keys))
    scale = np.sqrt(np.divide(A3, A2, out=np.zeros_like(A3), where=A2 > 1e-30))
    U *= scale[fk][:, None, None]
    ends = np.cumsum(counts)
    starts = ends - counts
    for k, s, e in zip(keys, starts, ends):
        T.tri_uv[k] = U[s:e]
    return len(keys)


def _piece_group(method):
    """UV Unwrap of the break faces only (Selection = the cut flag), islands
    split along the seams between different break faces."""
    ng = bpy.data.node_groups.new(GROUP + "_pieces", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    sel = ng.nodes.new("GeometryNodeInputNamedAttribute")
    sel.data_type = "BOOLEAN"
    sel.inputs["Name"].default_value = CUT
    seam = ng.nodes.new("GeometryNodeInputNamedAttribute")
    seam.data_type = "BOOLEAN"
    seam.inputs["Name"].default_value = SEAM
    uw = ng.nodes.new("GeometryNodeUVUnwrap")
    uw.inputs["Method"].default_value = METHODS.get(method, "Angle Based")
    uw.inputs["Margin"].default_value = 0.0
    uw.inputs["Fill Holes"].default_value = True
    st = ng.nodes.new("GeometryNodeStoreNamedAttribute")
    st.data_type = "FLOAT2"
    st.domain = "CORNER"
    st.inputs["Name"].default_value = UV_ATTR
    ng.links.new(sel.outputs["Attribute"], uw.inputs["Selection"])
    ng.links.new(seam.outputs["Attribute"], uw.inputs["Seam"])
    ng.links.new(gi.outputs[0], st.inputs["Geometry"])
    ng.links.new(uw.outputs["UV"], st.inputs["Value"])
    ng.links.new(st.outputs["Geometry"], go.inputs[0])
    return ng


def unwrap_pieces(meshes, method, uv_names, log=None):
    """Unwrap the break faces of the finished pieces - rounded edges included -
    and write the result into every UV map, for break corners only. The
    artist's own UVs are not read, not written, not moved.

    Scale is arbitrary per island here; uvpack.pack() evens it out from the
    real 3D area. Returns the number of meshes unwrapped."""
    if not uv_names or method == "PLANAR" or not meshes:
        return 0
    ng = _piece_group(method)
    objs = []
    try:
        for me in meshes:
            o = bpy.data.objects.new("_slicer_uwp", me)
            bpy.context.scene.collection.objects.link(o)
            o.modifiers.new("unwrap", "NODES").node_group = ng
            objs.append(o)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        done = 0
        for me, o in zip(meshes, objs):
            em = o.evaluated_get(dg).data
            attr = em.attributes.get(UV_ATTR)
            nl = len(me.loops)
            if attr is None or len(attr.data) != nl:
                continue
            uv = np.empty(nl * 2, dtype=np.float32)
            attr.data.foreach_get("vector", uv)
            uv = uv.reshape(-1, 2)
            a = me.attributes.get(CUT)
            if a is None:
                continue
            cut = np.zeros(len(me.polygons), dtype=bool)
            a.data.foreach_get("value", cut)
            lt = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get("loop_total", lt)
            on = np.repeat(cut, lt)
            for name in uv_names:
                if name not in me.uv_layers:
                    continue
                layer = me.uv_layers[name].data
                data = np.empty(nl * 2, dtype=np.float32)
                layer.foreach_get("uv", data)
                data = data.reshape(-1, 2)
                data[on] = uv[on]
                layer.foreach_set("uv", data.ravel())
            done += 1
        return done
    finally:
        for o in objs:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.node_groups.remove(ng)
