# SPDX-License-Identifier: GPL-3.0-or-later
"""DESTROYER 4500's own icons: PNGs in icons/, drawn by tools/gen_slicer_icons.py.

Loaded through bpy.utils.previews at register(); id(name) gives the
icon_value for a button, 0 (no icon) when something is missing, so the UI
never breaks over a lost file.
"""
import os

_COLL = [None]
NAMES = ("logo", "fracture", "piece", "recut", "reroll", "remove", "draw_line",
         "draw_ragged", "select_cuts", "reset", "impact", "tune", "mat_snow", "mat_stone",
         "mat_glass", "mat_metal", "mat_wood", "mat_ceramic")


def load():
    import bpy.utils.previews
    if _COLL[0] is not None:
        return
    coll = bpy.utils.previews.new()
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")
    for n in NAMES:
        path = os.path.join(here, n + ".png")
        if os.path.exists(path):
            coll.load(n, path, "IMAGE")
    _COLL[0] = coll


def unload():
    import bpy.utils.previews
    if _COLL[0] is not None:
        try:
            bpy.utils.previews.remove(_COLL[0])
        except Exception:
            pass
        _COLL[0] = None


def id(name):
    coll = _COLL[0]
    if coll is None:
        return 0
    item = coll.get(name)
    return item.icon_id if item is not None else 0
