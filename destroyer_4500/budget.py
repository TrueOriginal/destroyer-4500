# SPDX-License-Identifier: GPL-3.0-or-later
"""Budget only newly generated vertices, excluding the evaluated input mesh."""
import numpy as np
from mathutils import kdtree

NEW = "_slicer_new_vertex"
COUNT = "slicer_added_vertices"


def annotate(meshes, prepared):
    # Classification is done before metal moves input vertices. The flag then
    # travels with the mesh, so an existing vertex stays existing when bent.
    tree = kdtree.KDTree(len(prepared.me.vertices))
    for i, vertex in enumerate(prepared.me.vertices):
        tree.insert(vertex.co, i)
    tree.balance()
    for mesh in meshes:
        values = np.asarray([tree.find(v.co)[2] > 1e-6 for v in mesh.vertices], dtype=bool)
        attr = mesh.attributes.get(NEW) or mesh.attributes.new(NEW, "BOOLEAN", "POINT")
        attr.data.foreach_set("value", values)


def count(mesh):
    attr = mesh.attributes.get(NEW)
    if attr is None:
        return 0
    values = np.zeros(len(mesh.vertices), dtype=bool)
    attr.data.foreach_get("value", values)
    return int(values.sum())


def note(info):
    """What the artist reads about the limit; None when nothing had to give.

    The cut never fails on the limit. It gives up detail until it fits, and a
    mesh too dense even for its flattest cut still gets that cut."""
    if not info:
        return None
    limit, total = info["limit"], info["new_vertices"]
    if info["over"]:
        return ('Budget %d: cannot reduce further. This mesh requires at least %d new vertices, so the minimum cut was used.' % (limit, total))
    parts = []
    if info["pieces_target"] < info["pieces_requested"]:
        parts.append('fewer pieces (%d instead of %d)' % (info["pieces_target"], info["pieces_requested"]))
    if info["chips"] < info["chips_requested"] or info.get("crumb_cap") is not None:
        parts.append('no small debris' if info["chips"] <= 0.0 else 'less small debris')
    if info["flat"]:
        parts.append('flat fracture faces')
    elif info["coarsened"]:
        parts.append('simplified fracture faces')
    if not parts:
        return None
    return 'Budget %d: %d new vertices - %s' % (limit, total, ", ".join(parts))
