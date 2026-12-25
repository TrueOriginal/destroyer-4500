# SPDX-License-Identifier: GPL-3.0-or-later
bl_info = {
    "name": "DESTROYER 4500",
    "author": "DESTROYER 4500 contributors",
    "version": (3, 7, 4),
    "blender": (5, 2, 0),
    "location": "View3D > Sidebar (N) > DESTROYER 4500",
    "description": 'Material-based mesh fracture for Blender (snow, stone, glass, metal, wood, ceramic), impact effects, custom shape cuts and a new-vertex budget. Existing outer UVs are preserved; new faces use a separate UV tile.',
    "category": "Object",
}

import functools
import os
import random
import re
import shutil
import sys
import tempfile
import time
import uuid
import zipfile

import bmesh
import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
from mathutils import Matrix, Vector

from . import engine
from . import cutlod as LOD
from . import iconset as IC
from . import presets as PR
from . import display as DP
from . import impacts as IP
from . import penetrate as PN
from . import relief as RF
from . import unwrap as UW

_LOG = []

# Enum items handed to Blender must stay referenced, or the strings get freed
_PRESET_ITEMS = [(k, PR.PRESETS[k]["label"], PR.PRESETS[k]["hint"], PR.PRESETS[k]["icon"], i)
                 for i, k in enumerate(PR.ORDER)]

_LOOK_KEYS = ("variation", "roughness", "bump_size", "softness", "focus",
              "grain_length", "flat_shading", "jag", "chips", "chip_size", "chaos", "crumple")

_MAT_ICON = {"SNOW": "mat_snow", "STONE": "mat_stone", "GLASS": "mat_glass", "METAL": "mat_metal",
             "WOOD": "mat_wood", "CERAMIC": "mat_ceramic"}
_PRESET_LIVE = []


def _preset_items(self, context):
    """The materials with their own icons (ids exist only once the icons
    are loaded, so the list is built on demand and kept referenced)."""
    items = [(k, PR.PRESETS[k]["label"], PR.PRESETS[k]["hint"],
              IC.id(_MAT_ICON[k]) or PR.PRESETS[k]["icon"], i) for i, k in enumerate(PR.ORDER)]
    if items != _PRESET_LIVE:
        _PRESET_LIVE[:] = items
    return _PRESET_LIVE


def _apply_preset(s, with_count=False):
    """A material sets the LOOK. The piece count and the variant are the
    artist's own choices and survive a change of material."""
    p = PR.PRESETS[s.preset]
    for k in _LOOK_KEYS:
        setattr(s, k, p.get(k, 0.0))
    s.detail = p["detail"]
    s.use_impact = p["impact"]
    if with_count:
        s.pieces = p["pieces"]


def _on_preset(self, context):
    _apply_preset(self)


def _marker_poll(self, obj):
    return obj is not self.id_data and not engine.is_piece(obj)


_TRACE_CACHE = {}


def _trace_hit(owner, hit):
    """(passes, hit snapshot) of a recipe row against its owner, world space,
    for the panel. The owner's volume is cached until it moves or changes."""
    obj = hit.object
    if owner is None or obj is None or owner.type != "MESH" or not len(owner.data.polygons):
        return None, None
    key = (owner.name, owner.data.name, len(owner.data.vertices),
           tuple(round(x, 6) for row in owner.matrix_world for x in row))
    vol = _TRACE_CACHE.get(key)
    if vol is None or not hasattr(vol, "inside"):
        me = owner.data
        mw = owner.matrix_world
        verts = [mw @ v.co for v in me.vertices]
        me.calc_loop_triangles()
        tris = [tuple(t.vertices) for t in me.loop_triangles]
        lo = Vector([min(v[i] for v in verts) for i in range(3)])
        hi = Vector([max(v[i] for v in verts) for i in range(3)])
        vol = engine.S.Volume([(verts, tris, lo, hi)], [], max((hi - lo).length, 1e-9))
        for k in [k for k in _TRACE_CACHE if k != "calibre"]:
            del _TRACE_CACHE[k]
        _TRACE_CACHE[key] = vol
    shot = PN.hit_from_object(obj, hit.uid or "?", hit.strength, _calibre_of(hit), hit.seed,
                              hit.channel)
    size = vol.far / 4.0
    d = shot.caliber if shot.caliber > 0 else PN.AUTO_CALIBRE * size
    _TRACE_CACHE["calibre"] = d
    style = PR.PRESETS[bpy.context.scene.slicer.preset]["style"]
    passes = PN.trace([b for b, _lo, _hi in vol.closed], vol.inside, shot.origin, shot.direction,
                      shot.length, vol.far, 1e-6 * size, rod=shot.rod, style=style, calibre=d)
    return passes, shot


MARKER_TAG = "slicer_impact_marker"
ZONE_TAG = "slicer_impact_zone"
ZONE_MESH = "DESTROYER_zone_sphere"


def _in_scene(obj):
    """Deleted from the scene, an object a recipe points at lingers in the
    file (the pointer is a user of it): count it as gone."""
    return obj is not None and bool(obj.users_scene)


def _zone_size(z):
    """Radius of the zone object's own sphere, before its transform."""
    if z.type == "EMPTY":
        return max(z.empty_display_size, 1e-9)
    return max(max(abs(c) for corner in z.bound_box for c in corner), 1e-9)


def _zone_matrix(hit):
    """The sphere of breaking off as 16 floats (unit sphere -> world), or None."""
    z = hit.zone
    if not _in_scene(z) or z.type not in {"EMPTY", "MESH"}:
        return None
    M = z.matrix_world @ Matrix.Scale(_zone_size(z), 4)
    return tuple(float(x) for row in M for x in row)


def _world(obj):
    """The world matrix from the transform values themselves: matrix_world
    lags until the next depsgraph update, and the radius field must read
    back what was just typed into it."""
    M = obj.matrix_basis.copy()
    while obj.parent is not None:
        M = obj.matrix_parent_inverse @ M
        obj = obj.parent
        M = obj.matrix_basis @ M
    return M


def _zone_radius_get(self):
    z = self.zone
    if not _in_scene(z):
        return 0.0
    s = _world(z).to_scale()
    return _zone_size(z) * (abs(s.x) + abs(s.y) + abs(s.z)) / 3.0


def _zone_radius_set(self, value):
    z = self.zone
    if not _in_scene(z):
        return
    s = _world(z).to_scale()
    mean = max((abs(s.x) + abs(s.y) + abs(s.z)) / 3.0, 1e-9)
    if z.type == "EMPTY":
        z.empty_display_size = max(1e-6, value / mean)
    else:
        z.scale = z.scale * (max(1e-6, value) / (_zone_size(z) * mean))


def _zone_sphere_mesh():
    """One wire sphere of radius 1, shared by every zone object."""
    me = bpy.data.meshes.get(ZONE_MESH)
    if me is None:
        me = bpy.data.meshes.new(ZONE_MESH)
    if not len(me.vertices):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0)
        bm.to_mesh(me)
        bm.free()
    return me


def _new_zone(owner, parent, matrix, name):
    """The sphere of breaking off: a real wire sphere (an Empty's three rings
    read as a rotation gizmo), riding with its arrow, never rendered."""
    zone = bpy.data.objects.new(name, _zone_sphere_mesh())
    coll = owner.users_collection[0] if owner is not None and owner.users_collection \
        else bpy.context.scene.collection
    coll.objects.link(zone)
    zone.display_type = "WIRE"
    # never in front and not picked by a click: a sphere bigger than its
    # projectile used to win every click meant for the projectile. The
    # sphere button in the panel unlocks it for moving and scaling
    zone.show_in_front = False
    zone.hide_select = True
    zone.hide_render = True
    for prop in ("visible_camera", "visible_shadow", "visible_diffuse", "visible_glossy",
                 "visible_transmission", "visible_volume_scatter"):
        if hasattr(zone, prop):
            setattr(zone, prop, False)
    zone[ZONE_TAG] = True
    if parent is not None:
        zone.parent = parent
        zone.matrix_parent_inverse = parent.matrix_world.inverted()
    zone.matrix_world = matrix
    return zone


def _calibre_of(hit):
    """0 asks the engine to measure the projectile itself."""
    return 0.0 if hit.caliber_auto else hit.caliber


def _get_depth(self):
    passes, _shot = _trace_hit(self.id_data, self)
    return float(sum(p.depth for p in passes)) if passes else 0.0


def _set_depth(self, value):
    """Push the projectile to that depth: a longer arrow, or the rod moved."""
    passes, shot = _trace_hit(self.id_data, self)
    obj = self.object
    if not passes or obj is None:
        return
    delta = max(0.0, value) - sum(p.depth for p in passes)
    if obj.type == "EMPTY":
        scale = obj.matrix_world.col[2].to_3d().length
        obj.empty_display_size = max(1e-6, obj.empty_display_size + delta / max(scale, 1e-12))
    else:
        obj.matrix_world = Matrix.Translation(shot.direction * delta) @ obj.matrix_world


class SlicerImpact(bpy.types.PropertyGroup):
    uid: StringProperty(options={"HIDDEN"})
    auto: BoolProperty(options={"HIDDEN"})          # its arrow and zone were made by the addon
    object: PointerProperty(
        name='Impact object', type=bpy.types.Object, poll=_marker_poll,
        description='The scene object used to position the visual impact effect. An arrow Empty or a separate mesh may serve as its marker.')
    enabled: BoolProperty(name='Enabled', default=True,
                          description='Include this impact effect in the fracture.')
    strength: FloatProperty(name='Strength', description='Adjusts the strength of the visual fracture effect. A value of 0 disables it.',
                            default=1.0, min=0.0, soft_max=3.0, max=10.0)
    caliber: FloatProperty(name='Diameter', description="Adjusts the visual impact effect's diameter; 0 uses automatic sizing.",
                           default=0.0, min=0.0, subtype="DISTANCE")
    caliber_auto: BoolProperty(name='From object', default=True,
                               description='Derive the effect size from its scene object. Disable to enter the size manually.')
    focus: FloatProperty(name='Near impact', default=0.6, min=0.0, max=1.0, subtype="FACTOR",
                         description='Controls fragment size near the impact effect: large pieces on the left, many small pieces on the right.')
    zone: PointerProperty(
        name='Fracture zone', type=bpy.types.Object,
        description='Sphere defining the area where fragments are separated. The outside stays as one piece. Use the sphere button to select and transform it. Delete the selected sphere to remove the zone.')
    zone_radius: FloatProperty(
        name='Zone radius', subtype="DISTANCE", get=_zone_radius_get, set=_zone_radius_set,
        description='Radius of the visual fracture zone. Everything outside the sphere remains intact. Adjust the sphere shape in the viewport.')
    channel: BoolProperty(name='Cut channel', default=True,
                          description='Create an opening for the visual impact effect.')
    depth: FloatProperty(name='Depth', subtype="DISTANCE", get=_get_depth, set=_set_depth,
                         description='Adjust the depth of the visual impact effect.')
    seed: IntProperty(name='Impact variant', default=0, min=0, max=2 ** 31 - 1,
                      description='Choose a different crack pattern for this impact with the same settings.')


class SlicerImpactRecipe(bpy.types.PropertyGroup):
    enabled: BoolProperty(name='Impacts', default=True,
                          description='Apply impact effects in order. Click Recalculate Impacts after making changes; the button remains red until changes are applied.')
    eject: BoolProperty(name='Remove separated chips', default=True,
                        description='Remove chipped material from the generated visual effect. Disable to retain the chips as separate pieces for animation.')
    hits: CollectionProperty(type=SlicerImpact)
    active_index: IntProperty(default=0, min=0)


_RELIEF_KEYS = ("depth", "size", "sharp", "ripple", "seed")
_RELIEF_BUSY = [False]


def _relief_family(obj):
    fam = obj.get(engine.FAMILY)
    return engine.family_members(fam) if fam is not None else [obj]


def _on_relief(self, context):
    """One relief for the whole family: a face two neighbours share must move
    the same for both, so every piece takes the values and all are rebuilt."""
    if _RELIEF_BUSY[0]:
        return
    obj = self.id_data
    members = _relief_family(obj)
    _RELIEF_BUSY[0] = True
    try:
        for o in members:
            if o is obj:
                continue
            r = o.slicer_relief
            for k in _RELIEF_KEYS:
                if getattr(r, k) != getattr(self, k):
                    setattr(r, k, getattr(self, k))      # _RELIEF_BUSY: no call back
        RF.update(members, self.depth, self.size, self.sharp, self.ripple, self.seed, LOD.DENSE)
    finally:
        _RELIEF_BUSY[0] = False


class SlicerRelief(bpy.types.PropertyGroup):
    """The live relief of a family's break faces (see relief.py); every piece
    of the family carries the same values."""
    depth: FloatProperty(
        name='Depth', default=0.0, min=0.0, max=1.0, subtype="FACTOR", update=_on_relief,
        description='Depth of relief on finished fracture faces. 0 retains the original cut. Neighboring faces update together, preserving their fit and exterior crack outlines.')
    size: FloatProperty(
        name='Size', default=0.5, min=0.0, max=1.0, subtype="FACTOR", update=_on_relief,
        description='Small bumps on the left, broad waves on the right. To add finer detail, increase Fracture or Detail and recut.')
    sharp: FloatProperty(
        name='Sharpness', default=0.5, min=0.0, max=1.0, subtype="FACTOR", update=_on_relief,
        description='Smooth bumps on the left, sharp ridges and facets on the right.')
    ripple: FloatProperty(
        name='Fine relief', default=1.0, min=0.0, max=2.0, update=_on_relief,
        description='Fine relief of the original cut: 0 removes it, 1 preserves it, and 2 doubles it. Exterior crack outlines stay in place.')
    seed: IntProperty(
        name='Relief variant', default=0, min=0, max=2 ** 31 - 1, update=_on_relief,
        description='Choose a different relief pattern while keeping the same pieces and shared boundaries.')


class SlicerSettings(bpy.types.PropertyGroup):
    hit_target: PointerProperty(type=bpy.types.Object, options={"HIDDEN"})
    preset: EnumProperty(
        name='Material',
        description='Choose the object material to set the sliders below; customize them afterward.',
        items=_preset_items, default=0, update=_on_preset)

    pieces: IntProperty(
        name='Pieces',
        description='Target number of pieces. The result may be slightly higher if a piece spans a gap and splits in two.',
        default=20, min=2, soft_max=150, max=500)

    variation: FloatProperty(
        name='Piece size variation',
        description='Similar fragment sizes on the left, a mix of large blocks and small pieces on the right.',
        default=0.45, min=0.0, max=1.0, subtype="FACTOR")

    chaos: FloatProperty(
        name='Shape',
        description='Even clumps with blunt corners on the left, irregular sharp shards on the right.',
        default=0.25, min=0.0, max=1.0, subtype="FACTOR")

    roughness: FloatProperty(
        name='Fracture',
        description='Roughness of the fracture surface: flat on the left, jagged on the right. The generated pieces are designed not to intersect.',
        default=0.75, min=0.0, max=1.0, subtype="FACTOR")

    bump_size: FloatProperty(
        name='Bump size',
        description='Size of irregularities on fracture surfaces: fine ripple on the left, broad waves on the right. Relative to piece size.',
        default=0.65, min=0.0, max=1.0, subtype="FACTOR")

    softness: FloatProperty(
        name='Edges',
        description='Sharp stone-like fracture edges or rounded snow-like edges. Rounded edges produce grooves along cracks when assembled. Not used with Seamless Geometry.',
        default=0.45, min=0.0, max=1.0, subtype="FACTOR")

    seamless: BoolProperty(
        name='Seamless geometry',
        description='Assembled pieces resemble the intact source with invisible cracks. Edges meet tightly, metal bending is disabled, source normals shade the exterior, and drawn cuts meet without gaps. Separate pieces to reveal the fracture faces.',
        default=False)

    use_impact: BoolProperty(
        name='Impact at 3D Cursor',
        description='Place the visual impact at the 3D Cursor (Shift+RMB on the model). Fragments are smaller near the effect; glass cracks center there. A cursor outside the model snaps to its nearest surface.',
        default=False)

    focus: FloatProperty(
        name='Near impact',
        description='Controls how much smaller fragments are near the visual impact.',
        default=0.6, min=0.0, max=1.0, subtype="FACTOR")

    grain_axis: EnumProperty(
        name='Grain direction',
        description='Direction of the wood grain on the object.',
        items=[("AUTO", 'Along longest side', "Along the object's longest dimension"),
               ("X", "X", "Along the object's local X axis"),
               ("Y", "Y", "Along the object's local Y axis"),
               ("Z", "Z", "Along the object's local Z axis")],
        default="AUTO")

    grain_length: FloatProperty(
        name='Splinters',
        description='How far pieces stretch along the grain.',
        default=0.6, min=0.0, max=1.0, subtype="FACTOR")

    crumple: FloatProperty(
        name='Bending',
        description='Bend and dent torn metal edges for a visual effect while preserving UVs. 0 disables deformation.',
        default=0.0, min=0.0, max=1.0, subtype="FACTOR")

    boom: FloatProperty(
        name='Explode view',
        description='Separate pieces to inspect fracture faces, from the impact location or object center. A piece larger than half the volume stays in place. Zero reassembles them; geometry and UVs are unchanged.',
        default=0.0, min=0.0, max=1.0, subtype="FACTOR", update=DP.update)

    detail: EnumProperty(
        name='Detail',
        description='Triangle density of fracture surface relief and custom shape-cut walls.',
        items=[("LOW", 'Low', 'Fewer triangles for games and background assets'),
               ("MEDIUM", 'Medium', 'Standard detail'),
               ("HIGH", 'High', 'Detailed fracture surfaces for close-ups; about 2-3 times more triangles.')],
        default="MEDIUM")

    seed: IntProperty(
        name='Variant',
        description='Choose a different fracture with the same settings. The same seed gives the same result.',
        default=1, min=0, max=2 ** 31 - 1)

    keep_original: BoolProperty(
        name='Keep original',
        description='Hide rather than delete the source object. Restore it using Remove Pieces or Alt+H.',
        default=True)

    # -------------------------------------------------------------- advanced
    uv_tile: EnumProperty(
        name='Fracture UV tile',
        description="UV tile for new fracture faces. The object's existing UV layout remains unchanged.",
        items=[("LEFT", 'Left of atlas', 'U from -1 to 0 (legacy layout)'),
               ("RIGHT", 'Right (UDIM 1002)', 'U from 1 to 2, the next UDIM tile'),
               ("UP", 'Above (UDIM 1011)', 'V from 1 to 2, above the atlas')],
        default="LEFT")

    uv_method: EnumProperty(
        name='Fracture UV unwrap',
        description='Unwrap the cutter surfaces before cutting; their UVs transfer to the new fracture faces.',
        items=[("ANGLE_BASED", 'Angle Based', 'Angle Based (like U > Unwrap); the standard choice preserves texture angles.'),
               ("MINIMUM_STRETCH", 'Minimum Stretch', 'Minimum Stretch: more even texture area, slower to calculate.'),
               ("CONFORMAL", 'Conformal', 'Conformal: faster, with slightly more distortion.'),
               ("PLANAR", 'Flat Projection', 'Projection without unwrapping: fastest, but may stretch textures on jagged surfaces.')],
        default="ANGLE_BASED")

    uv_margin_px: IntProperty(
        name='UV margin (px)',
        description='Gap between fracture islands in pixels on a 2048 texture. All islands in the fracture tile share consistent texel density.',
        default=8, min=0, max=64)

    inside_material: EnumProperty(
        name='Fracture material',
        description='Material assigned to the new fracture faces.',
        items=[("SAME", 'Same as object', "Use the object's primary material on fracture faces."),
               ("NEW", 'Separate slot', 'Assign a material copy with the _inside suffix to fracture faces, ready for recoloring.')],
        default="SAME")

    flat_shading: BoolProperty(
        name='Flat fracture faces',
        description='Disable smoothing on fracture faces, like glass.',
        default=False)

    shell_thickness: FloatProperty(
        name='Shell thickness',
        description='For meshes without volume (planes, sheets, or open shells), add thickness before cutting as a percentage of model size. 0 disables it.',
        default=0.0, min=0.0, max=10.0, subtype="PERCENTAGE", precision=1)

    simplify_cuts: BoolProperty(
        name='Auto-simplify fracture faces',
        description='Remove unnecessary geometry only from the new fracture faces. Shared fragment boundaries are simplified consistently, preserving exterior surfaces, UVs, silhouette and vertex positions.',
        default=True)

    cut_vertex_limit: IntProperty(
        name='Automatic cut',
        description='Budget for new vertices from the automatic cut across the selected object and its pieces. Source vertices are excluded. 0 means unlimited. Cut detail is adjusted to fit, with fewer pieces as a last resort. Custom shape cuts are governed by Detail instead.',
        default=0, min=0, soft_max=100000, max=100000000)
    line_vertex_limit: IntProperty(
        name='Drawn cut',
        description='Budget for new vertices created by the drawn line, across all affected pieces. 0 means unlimited. The cutter is simplified to fit the budget, with a straight cut as a last resort.',
        default=0, min=0, soft_max=5000, max=100000000)
    last_cut_vertices: IntProperty(default=0, options={"HIDDEN"})
    decimate: FloatProperty(        # 3.2-3.5: one slider for the whole family; read once by the migration
        name='Fracture polygon ratio', default=1.0, min=0.02, max=1.0, subtype="FACTOR",
        options={"HIDDEN"})
    decimate_info: StringProperty(default="", options={"HIDDEN"})
    last_budget_note: StringProperty(default="", options={"HIDDEN"})

    # ------------------------------------------------------- ragged line
    jag: FloatProperty(
        name='Crack',
        description='How irregular the crack is around the drawn line: straight on the left, zigzag on the right.',
        default=0.45, min=0.0, max=1.0, subtype="FACTOR")

    chips: FloatProperty(
        name='Debris',
        description='How many chips break off along the jagged crack. 0 leaves only the crack itself.',
        default=0.55, min=0.0, max=1.0, subtype="FACTOR")

    chip_size: FloatProperty(
        name='Chip size',
        description='Size of debris along the crack, relative to the object. On thin objects such as glass or boards, chips are no thicker than the object.',
        default=0.45, min=0.0, max=1.0, subtype="FACTOR")

    # ------------------------------------------------------- shape cutters
    shape_keep_plug: BoolProperty(
        name='Slice - keep the interior piece',
        description='When enabled, the volume inside the cutter remains as a separate piece with material-style walls, and Explode View separates it. When disabled, the interior is removed, leaving an opening.',
        default=False)
    shape_hide_cutter: BoolProperty(
        name='Hide cutter',
        description='Hide the cutter shapes after cutting so the opening is visible. Hidden cutters no longer cut until shown again (Alt+H).',
        default=True)

    last_result: StringProperty(default="")
    last_note: StringProperty(default="")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _source_of(obj):
    """The object a piece was cut from (the hidden original), or None."""
    if obj is None or not engine.is_piece(obj):
        return None
    fam = obj.get(engine.FAMILY)
    if fam is None:
        return None
    for o in bpy.data.objects:
        if not engine.is_piece(o) and o.get(engine.FAMILY) == fam:
            return o
    return None


def _object_size(obj):
    if obj is None or obj.type != "MESH":
        return 1.0
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return (Vector([max(c[i] for c in corners) for i in range(3)]) -
            Vector([min(c[i] for c in corners) for i in range(3)])).length


def _is_marker(obj):
    """A projectile or a zone sphere of some recipe - never a model to cut."""
    if obj is None:
        return False
    if obj.get(MARKER_TAG) or obj.get(ZONE_TAG):
        return True
    return any(hit.object is obj for owner in bpy.context.scene.objects
               for hit in owner.slicer_impacts.hits)


def _recipe_owner(context):
    obj = context.object
    if obj is not None and obj.type == "MESH" and not _is_marker(obj):
        return _source_of(obj) or obj
    target = context.scene.slicer.hit_target
    return target if target is not None and target.type == "MESH" else None


def _snapshot_hits(owner):
    recipe = owner.slicer_impacts if owner is not None else None
    if recipe is None or not recipe.enabled or not recipe.hits:
        return ()
    snapshots = []
    for hit in recipe.hits:
        if not hit.enabled or hit.strength == 0.0:
            continue
        if not _in_scene(hit.object):
            if hit.auto:
                continue            # its arrow was deleted: the row is on its way out
            raise engine.SlicerError('An enabled impact has no marker object.')
        if hit.object is owner or engine.is_piece(hit.object):
            raise engine.SlicerError('The impact marker must be a separate object, not the fragment being cut.')
        if not hit.uid:
            hit.uid = uuid.uuid4().hex[:12]
        snapshots.append(PN.hit_from_object(hit.object, hit.uid, hit.strength, _calibre_of(hit),
                                            hit.seed, hit.channel, focus=hit.focus,
                                            zone=_zone_matrix(hit)))
    if not snapshots:
        raise engine.SlicerError('Enable at least one impact marker with nonzero strength.')
    return tuple(snapshots)


RECIPE_SIG = "slicer_recipe_sig"


def _recipe_sig(owner):
    """A checksum of everything the hits of `owner` cut with: arrows, rods,
    zones and their settings. Stored at the cut; different now = not applied."""
    import zlib
    recipe = owner.slicer_impacts if owner is not None else None
    if recipe is None or not recipe.enabled:
        return ""
    parts = []
    for h in recipe.hits:
        if not h.enabled or h.strength == 0.0 or not _in_scene(h.object):
            continue
        o = h.object
        parts.append((h.uid, [round(x, 4) for row in o.matrix_world for x in row],
                      round(o.empty_display_size, 4) if o.type == "EMPTY" else 0.0,
                      [round(x, 4) for x in (_zone_matrix(h) or ())], round(h.strength, 3),
                      round(h.caliber, 4), h.caliber_auto, h.channel, round(h.focus, 3), h.seed))
    return "%08x" % zlib.crc32(repr((parts, recipe.eject)).encode()) if parts else ""


def _hits_pending(owner):
    """The hits changed since the pieces were cut (or were never cut with)."""
    sig = _recipe_sig(owner)
    return bool(sig) and owner.get(RECIPE_SIG) != sig


def _params(s, context, src=None, with_hits=False):
    p = PR.PRESETS[s.preset]
    axis = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)),
            "Z": Vector((0, 0, 1))}.get(s.grain_axis)
    owner = _source_of(src) or src
    hits = _snapshot_hits(owner) if with_hits else ()
    eject = bool(owner.slicer_impacts.eject) if owner is not None else True
    return engine.Params(
        pattern=p["pattern"], pieces=s.pieces, variation=s.variation,
        focus=s.focus if hits else 0.0,
        impact=None,                  # impacts come from projectiles, never the 3D cursor
        impacts=hits, eject_debris=eject,
        style=p["style"], roughness=s.roughness, bump_size=s.bump_size,
        softness=s.softness, detail=s.detail, grain_axis=axis,
        grain_length=s.grain_length, seed=s.seed, flat_shading=s.flat_shading,
        crease=p.get("crease", 0.0), crumple=s.crumple,
        uv_margin=s.uv_margin_px / 2048.0,
        uv_tile=s.uv_tile, unwrap=s.uv_method,
        inside_material=s.inside_material,
        shell_thickness=s.shell_thickness / 100.0, keep_original=s.keep_original,
        simplify_cuts=s.simplify_cuts,
        cut_vertex_limit=s.cut_vertex_limit,
        boom=s.boom, seamless=s.seamless,
        jag=s.jag, chips=s.chips, chip_size=s.chip_size, chaos=s.chaos)


def _run(op, context, src):
    s = context.scene.slicer
    _LOG.clear()
    wm = context.window_manager
    wm.progress_begin(0, 100)
    owner = _source_of(src) or src
    _bake_families(context, [src])
    sig = _recipe_sig(owner)
    try:
        res = engine.run(src, _params(s, context, src, with_hits=True), log=_LOG.append,
                         progress=lambda f: wm.progress_update(int(f * 100)))
    except engine.SlicerError as e:
        op.report({"ERROR"}, str(e))
        return {"CANCELLED"}
    finally:
        wm.progress_end()
    # the hits these pieces were cut with: a change after this lights up «Пересчитать удары»
    for name in [owner.name] + list(res.get("created", ())):
        o = bpy.data.objects.get(name)
        if o is not None:
            o[RECIPE_SIG] = sig
    s.hit_target = owner if engine._alive(owner) else context.object
    s.last_result = '%d pieces · %s tris · %.1f s' % (
        res["pieces"], format(res["tris"], ",").replace(",", " "), res["time"])
    s.last_cut_vertices = res["new_vertices"]
    s.last_budget_note = res.get("budget_note") or ""
    notes = [l for l in _LOG if l.startswith(('small details', 'open cutters', 'retried', 'thickness'))]
    s.last_note = s.last_budget_note or (notes[0] if notes else "")
    op.report({"INFO"}, "DESTROYER 4500: " + s.last_result)
    if s.last_budget_note:
        op.report({"WARNING"} if res["budget"]["over"] else {"INFO"}, s.last_budget_note)
    return {"FINISHED"}


# --------------------------------------------------------------------------
# operators
# --------------------------------------------------------------------------

class OBJECT_OT_slicer_fracture(bpy.types.Operator):
    bl_idname = "object.slicer_fracture"
    bl_label = 'Fracture'
    bl_description = ('Fracture the active object using the selected material. Existing fragments of that object are replaced. If a fragment is active, only that fragment is cut.')
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        o = context.object
        return o is not None and o.type == "MESH" and not _is_marker(o) and context.mode == "OBJECT"

    def execute(self, context):
        return _run(self, context, context.object)


class OBJECT_OT_slicer_recut(bpy.types.Operator):
    bl_idname = "object.slicer_recut"
    bl_label = 'Recut entire object'
    bl_description = ('Fracture the source again using the current settings, replacing all existing pieces.')
    bl_options = {"REGISTER", "UNDO"}

    reroll: BoolProperty(
        name='New variant', default=False, options={"HIDDEN", "SKIP_SAVE"},
        description='Choose a new random seed.')

    @classmethod
    def description(cls, context, properties):
        if properties.reroll:
            return 'New fracture pattern with the same settings and a new random seed.'
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        o = _recipe_owner(context)
        if context.mode != "OBJECT" or o is None or o.type != "MESH":
            return False
        return _source_of(o) is not None or not engine.is_piece(o)

    def execute(self, context):
        s = context.scene.slicer
        src = _recipe_owner(context)
        if self.reroll:
            rng = random.Random(time.time_ns())
            new = s.seed
            while new == s.seed:
                new = rng.randint(1, 99999)
            s.seed = new
        return _run(self, context, src)


def _thickness_along(owner, entry, direction):
    """How much material the line from `entry` along `direction` crosses."""
    me = owner.data
    mw = owner.matrix_world
    me.calc_loop_triangles()
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([mw @ v.co for v in me.vertices],
                               [tuple(t.vertices) for t in me.loop_triangles], all_triangles=True)
    size = _object_size(owner)
    loc, _n, _i, dist = bvh.ray_cast(entry + direction * (1e-4 * size), direction, 4.0 * size)
    return dist if loc is not None else 0.3 * size


def _place_arrow(context, owner, entry, direction, depth=0.0):
    """The projectile of a new hit: an arrow poking into the model at `entry`,
    its tip where the projectile stopped (40% of the way through by default)."""
    recipe = owner.slicer_impacts
    hit = recipe.hits.add()
    hit.uid = uuid.uuid4().hex[:12]
    d = Vector(direction).normalized()
    if depth <= 0.0:
        depth = 0.4 * _thickness_along(owner, Vector(entry), d)
    lead = 0.25 * max(depth, 1e-6)
    marker = bpy.data.objects.new('Impact_%02d' % len(recipe.hits), None)
    (owner.users_collection[0] if owner.users_collection else context.scene.collection).objects.link(marker)
    marker.empty_display_type = "SINGLE_ARROW"
    marker.empty_display_size = lead + depth
    marker.matrix_world = Matrix.Translation(Vector(entry) - d * lead) @         d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    marker.show_in_front = True
    marker[MARKER_TAG] = True
    hit.object = marker
    hit.auto = True
    # the sphere of breaking off, centred where it went in, riding with the arrow
    hit.zone = _new_zone(owner, marker, Matrix.Translation(Vector(entry)) @
                         Matrix.Scale(max(1e-6, 0.2 * _object_size(owner)), 4),
                         'Zone_%02d' % len(recipe.hits))
    recipe.active_index = len(recipe.hits) - 1
    recipe.enabled = True
    context.scene.slicer.hit_target = owner
    return hit


class OBJECT_OT_slicer_hit_add(bpy.types.Operator):
    bl_idname = "object.slicer_hit_add"
    bl_label = 'Add impact'
    bl_description = ('Click the model to place the visual impact marker. Its position and size can be adjusted in the viewport or the panel.')
    bl_options = {"REGISTER", "UNDO"}
    create_marker: BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    entry: bpy.props.FloatVectorProperty(size=3, subtype="XYZ", options={"HIDDEN", "SKIP_SAVE"})
    direction: bpy.props.FloatVectorProperty(size=3, subtype="XYZ", options={"HIDDEN", "SKIP_SAVE"})
    depth: FloatProperty(default=0.0, min=0.0, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        if not properties.create_marker:
            return ('Pick a separate object in the scene to use as an impact marker.')
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _recipe_owner(context) is not None

    def invoke(self, context, event):
        if Vector(self.direction).length > 0.0:
            return self.execute(context)
        v = _view3d(context)
        if v is None:
            return self.execute(context)
        self.area, self.region, self.rv3d = v
        self.owner_name = _recipe_owner(context).name
        if self.create_marker:
            self.area.header_text_set('Impact: click the model to place the marker · RMB or Esc to cancel · wheel/MMB to orbit')
            context.window.cursor_modal_set("CROSSHAIR")
        else:
            self.area.header_text_set('Impact object: click an object in the scene · RMB or Esc to cancel · wheel/MMB to orbit')
            context.window.cursor_modal_set("EYEDROPPER")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _end(self, context):
        self.area.header_text_set(None)
        context.window.cursor_modal_restore()
        self.area.tag_redraw()

    def modal(self, context, event):
        if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            self._end(context)
            return {"CANCELLED"}
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN",
                          "TRACKPADZOOM", "MOUSEMOVE"}:
            return {"PASS_THROUGH"}
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"RUNNING_MODAL"}
        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
        xy = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
        origin = region_2d_to_origin_3d(self.region, self.rv3d, xy)
        direction = region_2d_to_vector_3d(self.region, self.rv3d, xy)
        owner = bpy.data.objects.get(self.owner_name)
        fam = owner.get(engine.FAMILY) if owner is not None else None
        allowed = {owner.name} | ({o.name for o in engine.family_members(fam)} if fam else set())
        dg = context.evaluated_depsgraph_get()
        ok, loc, _n, _i, obj, _m = _ray(context, dg, origin, direction)
        if not self.create_marker:
            # the eyedropper: any other object becomes the projectile
            if not ok or obj is None:
                self.report({"WARNING"}, 'Click the impact object.')
                return {"RUNNING_MODAL"}
            if obj.name in allowed or engine.is_piece(obj) or obj.get(ZONE_TAG):
                self.report({"WARNING"}, 'This is the model itself; choose a separate object.')
                return {"RUNNING_MODAL"}
            self._end(context)
            recipe = owner.slicer_impacts
            hit = recipe.hits.add()
            hit.uid = uuid.uuid4().hex[:12]
            hit.object = obj
            recipe.active_index = len(recipe.hits) - 1
            recipe.enabled = True
            context.scene.slicer.hit_target = owner
            self.report({"INFO"}, 'Impact object: %s' % obj.name)
            return {"FINISHED"}
        if not ok or obj is None or obj.name not in allowed:
            self.report({"WARNING"}, 'Click the model itself.')
            return {"RUNNING_MODAL"}
        self._end(context)
        _place_arrow(context, owner, loc, direction)
        return {"FINISHED"}

    def execute(self, context):
        owner = _recipe_owner(context)
        if not self.create_marker:
            recipe = owner.slicer_impacts
            hit = recipe.hits.add()
            hit.uid = uuid.uuid4().hex[:12]
            recipe.active_index = len(recipe.hits) - 1
            recipe.enabled = True
            context.scene.slicer.hit_target = owner
            return {"FINISHED"}
        direction = Vector(self.direction)
        entry = Vector(self.entry)
        if direction.length == 0.0:
            # scripted, without a viewport: straight into the model's front
            direction = Vector((0.0, 1.0, 0.0))
            corners = [owner.matrix_world @ Vector(c) for c in owner.bound_box]
            mid = sum(corners, Vector()) / 8.0
            size = _object_size(owner)
            entry = mid - direction * (2.0 * size)
            from mathutils.bvhtree import BVHTree
            me = owner.data
            me.calc_loop_triangles()
            bvh = BVHTree.FromPolygons([owner.matrix_world @ v.co for v in me.vertices],
                                       [tuple(t.vertices) for t in me.loop_triangles], all_triangles=True)
            loc, _n, _i, _d = bvh.ray_cast(entry, direction, 4.0 * size)
            entry = loc if loc is not None else mid
        _place_arrow(context, owner, entry, direction, self.depth)
        return {"FINISHED"}


class OBJECT_OT_slicer_zone(bpy.types.Operator):
    bl_idname = "object.slicer_zone"
    bl_label = 'Fracture zone sphere'
    bl_description = ('Select the fracture zone sphere to move and scale it along axes. The sphere cannot be selected by viewport clicks, so it does not obstruct impact markers. If absent, create one at the visual impact location.')
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        owner = _recipe_owner(context)
        return context.mode == "OBJECT" and owner is not None and bool(owner.slicer_impacts.hits)

    def execute(self, context):
        owner = _recipe_owner(context)
        recipe = owner.slicer_impacts
        hit = recipe.hits[min(recipe.active_index, len(recipe.hits) - 1)]
        if not _in_scene(hit.zone):
            passes, shot = _trace_hit(owner, hit) if _in_scene(hit.object) else (None, None)
            if not passes:
                self.report({"WARNING"}, 'Impact marker does not intersect the model; cannot place the zone.')
                return {"CANCELLED"}
            hit.zone = _new_zone(owner, hit.object, Matrix.Translation(passes[0].entry) @
                                 Matrix.Scale(max(1e-6, 0.2 * _object_size(owner)), 4),
                                 'Zone_%02d' % (min(recipe.active_index, len(recipe.hits) - 1) + 1))
        context.scene.slicer.hit_target = owner
        for o in context.view_layer.objects:
            if o is not None:
                o.select_set(False)
        hit.zone.hide_select = False        # locked again once it is deselected
        _ZONES_OPEN.add(hit.zone.name)
        hit.zone.select_set(True)
        context.view_layer.objects.active = hit.zone
        return {"FINISHED"}


def _drop_hit(recipe, index):
    """Remove a hit from the recipe - and from the copies its pieces carry
    (same uid) - then the helpers made for it, its arrow and its zone
    sphere, once no row uses them. An artist's own projectile object stays."""
    hit = recipe.hits[index]
    uid = hit.uid
    mine = [o for o in (hit.zone, hit.object)
            if o is not None and (o.get(ZONE_TAG) or o.get(MARKER_TAG))]
    recipe.hits.remove(index)
    recipe.active_index = max(0, min(recipe.active_index, len(recipe.hits) - 1))
    if uid:
        for owner in bpy.data.objects:
            rec = owner.slicer_impacts
            gone = [k for k, h in enumerate(rec.hits) if h.uid == uid]
            for k in reversed(gone):
                rec.hits.remove(k)
            if gone:
                rec.active_index = max(0, min(rec.active_index, len(rec.hits) - 1))
    used = {o.name for owner in bpy.data.objects for h in owner.slicer_impacts.hits
            for o in (h.object, h.zone) if o is not None}
    for o in mine:
        if o.name not in used:
            bpy.data.objects.remove(o, do_unlink=True)


def _tidy_hits():
    """After the artist deleted an arrow (Delete/X in the viewport) its row
    and its zone sphere go too; a deleted zone stops counting; zone spheres
    that no row uses any more are removed."""
    for name in [o.name for o in bpy.data.objects]:
        owner = bpy.data.objects.get(name)
        if owner is None:
            continue
        recipe = owner.slicer_impacts
        k = len(recipe.hits) - 1
        while k >= 0:
            if k >= len(recipe.hits):          # removing one hit can take its copies along
                k = len(recipe.hits) - 1
                continue
            hit = recipe.hits[k]
            arrow = hit.object
            if (hit.auto or (arrow is not None and arrow.get(MARKER_TAG))) and not _in_scene(arrow):
                _drop_hit(recipe, k)
            elif hit.zone is not None and not _in_scene(hit.zone):
                hit.zone = None
            k -= 1
    used = {o.name for owner in bpy.data.objects for h in owner.slicer_impacts.hits
            for o in (h.object, h.zone) if o is not None}
    for name in [o.name for o in bpy.data.objects]:
        o = bpy.data.objects.get(name)
        if o is None or name in used:
            continue
        if o.get(ZONE_TAG) or (o.get(MARKER_TAG) and not o.users_scene):
            bpy.data.objects.remove(o, do_unlink=True)
    return None


_SCENE_COUNT = {}


@bpy.app.handlers.persistent
def _on_depsgraph(scene, depsgraph=None):
    """An object left the scene: maybe an arrow or a zone - tidy up after
    the update, never inside it."""
    n = len(scene.objects)
    before = _SCENE_COUNT.get(scene.name)
    _SCENE_COUNT[scene.name] = n
    if before is not None and n < before and not bpy.app.timers.is_registered(_tidy_hits):
        bpy.app.timers.register(_tidy_hits, first_interval=0.0)
    if _ZONES_OPEN and not bpy.app.timers.is_registered(_relock_zones):
        bpy.app.timers.register(_relock_zones, first_interval=0.0)


_ZONES_OPEN = set()


def _relock_zones():
    """A zone sphere the panel button opened for editing is closed to clicks
    again as soon as it is no longer selected."""
    for name in list(_ZONES_OPEN):
        z = bpy.data.objects.get(name)
        try:
            if z is not None and z.select_get():
                continue
        except Exception:
            pass
        if z is not None:
            z.hide_select = True
        _ZONES_OPEN.discard(name)
    return None


def _ray(context, dg, origin, direction):
    """scene.ray_cast that looks through the addon's own helpers: a click on
    the model behind a zone sphere must reach the model."""
    o = Vector(origin)
    d = Vector(direction).normalized()
    for _ in range(16):
        hit = context.scene.ray_cast(dg, o, d)
        obj = hit[4]
        if not hit[0] or obj is None or not (obj.get(ZONE_TAG) or obj.get(MARKER_TAG)):
            return hit
        o = hit[1] + d * (1e-4 * max(1.0, (hit[1] - Vector(origin)).length))
    return (False, None, None, -1, None, None)


def _hit_of(obj):
    """(owner, index, row) of the hit whose arrow or zone `obj` is - the
    source's own recipe before the copies its pieces carry."""
    found = (None, -1, None)
    for owner in bpy.context.scene.objects:
        for k, h in enumerate(owner.slicer_impacts.hits):
            if h.object == obj or h.zone == obj:
                if not engine.is_piece(owner):
                    return owner, k, h
                if found[2] is None:
                    found = (owner, k, h)
    return found


class OBJECT_OT_slicer_hit_drop(bpy.types.Operator):
    bl_idname = "object.slicer_hit_drop"
    bl_label = 'Delete impact'
    bl_description = 'Delete this impact from the recipe along with its arrow and zone sphere.'
    bl_options = {"REGISTER", "UNDO"}
    uid: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        for owner in context.scene.objects:
            recipe = owner.slicer_impacts
            for k, h in enumerate(recipe.hits):
                if h.uid and h.uid == self.uid:
                    _drop_hit(recipe, k)
                    return {"FINISHED"}
        return {"CANCELLED"}


class OBJECT_OT_slicer_hit_remove(bpy.types.Operator):
    bl_idname = "object.slicer_hit_remove"
    bl_label = 'Remove impact'
    bl_description = ('Remove the impact from the recipe along with its arrow and sphere. Custom scene objects remain in the scene.')
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        owner = _recipe_owner(context)
        return owner is not None and bool(owner.slicer_impacts.hits)

    def execute(self, context):
        recipe = _recipe_owner(context).slicer_impacts
        _drop_hit(recipe, min(recipe.active_index, len(recipe.hits) - 1))
        return {"FINISHED"}


class OBJECT_OT_slicer_hit_move(bpy.types.Operator):
    bl_idname = "object.slicer_hit_move"
    bl_label = 'Reorder impacts'
    bl_options = {"REGISTER", "UNDO"}
    direction: EnumProperty(items=[("UP", 'Up', 'Apply earlier'),
                                   ("DOWN", 'Down', 'Apply later')], default="UP")

    @classmethod
    def poll(cls, context):
        owner = _recipe_owner(context)
        return owner is not None and len(owner.slicer_impacts.hits) > 1

    def execute(self, context):
        recipe = _recipe_owner(context).slicer_impacts
        index = min(recipe.active_index, len(recipe.hits) - 1)
        target = index + (-1 if self.direction == "UP" else 1)
        if 0 <= target < len(recipe.hits):
            recipe.hits.move(index, target)
            recipe.active_index = target
        return {"FINISHED"}


def _family_source(fam):
    for o in bpy.data.objects:
        if not engine.is_piece(o) and o.get(engine.FAMILY) == fam:
            return o
    return None


def _current_family(context):
    """The model the main buttons work on. A selected model or piece: its
    own family only (never another model's pieces). A selected arrow or
    zone: its hit's model. Nothing selected: the model cut last."""
    obj = context.object
    if obj is not None and obj.type == "MESH" and not _is_marker(obj):
        fam = obj.get(engine.FAMILY)
        return fam if fam is not None and engine.family_members(fam) else None
    cands = []
    if obj is not None and _is_marker(obj):
        owner, _i, _h = _hit_of(obj)
        cands.append(owner)
    elif obj is None:
        cands.append(context.scene.slicer.hit_target)
    for o in cands:
        fam = o.get(engine.FAMILY) if o is not None else None
        if fam is not None and engine.family_members(fam):
            return fam
    if obj is None:
        fam = context.scene.get(DP.LAST)
        if fam and engine.family_members(fam):
            return fam
    return None


class OBJECT_OT_slicer_remove(bpy.types.Operator):
    bl_idname = "object.slicer_remove"
    bl_label = 'Remove pieces'
    bl_description = 'Delete all fragments of the model and restore the original.'
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _current_family(context) is not None

    def execute(self, context):
        fam = _current_family(context)
        src = _family_source(fam)
        n = 0
        for p in engine.family_members(fam):
            engine._remove_object(p)
            n += 1
        context.view_layer.update()     # drop the stale entries of removed pieces
        if src is not None:
            src.hide_viewport = False
            engine._hide(src, False)
            src.hide_render = False
            for x in context.view_layer.objects:
                if x is not None:
                    x.select_set(False)
            src.select_set(True)
            context.view_layer.objects.active = src
        context.scene.slicer.last_result = ""
        context.scene.slicer.last_note = ""
        self.report({"INFO"}, 'Removed pieces: %d' % n)
        return {"FINISHED"}


def _view3d(context):
    """(area, window region, region_3d) of the 3D viewport the tool draws in."""
    area = context.area
    if area is None or area.type != "VIEW_3D":
        return None
    region = next((r for r in area.regions if r.type == "WINDOW"), None)
    if region is None:
        return None
    return area, region, area.spaces.active.region_3d


def _draw_stroke(op):
    pts = op.pts
    if len(pts) < 2:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": [(x, y, 0.0) for x, y in pts]})
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", 3.0)
    shader.uniform_float("color", (1.0, 0.78, 0.3, 1.0) if op.ragged else (1.0, 0.4, 0.1, 1.0))
    gpu.state.blend_set("ALPHA")
    batch.draw(shader)
    gpu.state.blend_set("NONE")


class VIEW3D_OT_slicer_draw_cut(bpy.types.Operator):
    bl_idname = "view3d.slicer_draw_cut"
    bl_label = 'Draw cut'
    bl_description = ('Draw a line across the model to create a cut in the current material, viewed from the camera. Short lines extend to the model edge. Only pieces crossed by the line are cut.')
    bl_options = {"REGISTER", "UNDO"}

    ragged: BoolProperty(
        name='Jagged', default=False, options={"HIDDEN", "SKIP_SAVE"},
        description='Zigzag crack and small debris along it.')

    @classmethod
    def description(cls, context, properties):
        if properties.ragged:
            return ('Draw a line for an irregular crack, adding wedges and small chips along its edges. Adjust these using the sliders in this section.')
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        o = context.object
        return (context.mode == "OBJECT" and o is not None and o.type == "MESH"
                and not _is_marker(o) and _view3d(context) is not None)

    def invoke(self, context, event):
        v = _view3d(context)
        if v is None:
            self.report({"ERROR"}, 'A 3D View is required.')
            return {"CANCELLED"}
        self.area, self.region, self.rv3d = v
        o = context.object
        fam = o.get(engine.FAMILY)
        cands = {x.name for x in engine.family_members(fam)} if fam else set()
        cands.add(o.name)
        src = _source_of(o)
        if src is not None:
            cands.add(src.name)
        self.cands = cands
        self.pts = []
        self.drawing = False
        self.handle = bpy.types.SpaceView3D.draw_handler_add(_draw_stroke, (self,), "WINDOW",
                                                              "POST_PIXEL")
        self.area.header_text_set('DESTROYER 4500%s: LMB - draw cut line · RMB or Esc - cancel · wheel/MMB - orbit'
                                  % (' · jagged' if self.ragged else ""))
        context.window.cursor_modal_set("KNIFE")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _mouse(self, event):
        return (event.mouse_x - self.region.x, event.mouse_y - self.region.y)

    def _end(self, context):
        if getattr(self, "handle", None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        self.area.header_text_set(None)
        context.window.cursor_modal_restore()
        self.area.tag_redraw()

    def modal(self, context, event):
        self.area.tag_redraw()
        if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            self._end(context)
            return {"CANCELLED"}
        if not self.drawing and event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE",
                                               "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.drawing = True
            self.pts = [self._mouse(event)]
            return {"RUNNING_MODAL"}
        if event.type == "MOUSEMOVE" and self.drawing:
            x, y = self._mouse(event)
            lx, ly = self.pts[-1]
            if (x - lx) ** 2 + (y - ly) ** 2 > 16.0:
                self.pts.append((x, y))
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.drawing:
            pts = list(self.pts)
            self._end(context)
            return self._cut(context, pts)
        return {"RUNNING_MODAL"}

    def _cut(self, context, pts):
        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
        from mathutils import Vector as V2
        if len(pts) < 2:
            self.report({"WARNING"}, 'The line is too short.')
            return {"CANCELLED"}
        P2 = [V2((x, y)) for x, y in pts]
        if (P2[-1] - P2[0]).length < 8.0 and len(P2) < 4:
            self.report({"WARNING"}, 'The line is too short.')
            return {"CANCELLED"}
        # carry the line on, straight, well past the model: the cut must split
        far = float(self.region.width + self.region.height) * 2.0
        t0 = (P2[0] - P2[1]).normalized()
        t1 = (P2[-1] - P2[-2]).normalized()
        head = [P2[0] + t0 * (far * (6 - k) / 6.0) for k in range(6)]
        tail = [P2[-1] + t1 * (far * k / 6.0) for k in range(1, 7)]
        screen = head + P2 + tail
        rays = [(region_2d_to_origin_3d(self.region, self.rv3d, p),
                 region_2d_to_vector_3d(self.region, self.rv3d, p)) for p in screen]
        # what the drawn part (not the extension) actually passes over
        dg = context.evaluated_depsgraph_get()
        hit = []
        for p in P2:
            o = region_2d_to_origin_3d(self.region, self.rv3d, p)
            d = region_2d_to_vector_3d(self.region, self.rv3d, p)
            ok, _loc, _n, _i, obj, _m = _ray(context, dg, o, d)
            if ok and obj is not None and obj.name in self.cands and obj not in hit:
                hit.append(obj)
        if not hit:
            self.report({"WARNING"}, 'The line does not cross the model.')
            return {"CANCELLED"}
        s = context.scene.slicer
        prm = _params(s, context)
        prm.impact = None
        prm.cut_vertex_limit = s.line_vertex_limit       # the drawn cut has its own limit
        _bake_families(context, hit)
        _LOG.clear()
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            res = engine.line_cut(hit, rays, prm, log=_LOG.append,
                                  progress=lambda f: wm.progress_update(int(f * 100)),
                                  ragged=self.ragged)
        except engine.SlicerError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        if not res["cut"]:
            why = res["skipped"][0][1] if res["skipped"] else 'line did not divide any pieces'
            self.report({"WARNING"}, why)
            return {"CANCELLED"}
        created = [bpy.data.objects[n] for n in res["created"] if n in bpy.data.objects]
        context.view_layer.update()
        for x in context.view_layer.objects:
            if x is not None:
                x.select_set(x in created)
        if created:
            context.view_layer.objects.active = created[0]
        s.last_result = '%s: %d pieces -> %d' % ('Jagged cut' if self.ragged else 'Line cut',
                                                 res["cut"], res["pieces"])
        s.last_budget_note = res.get("budget_note") or ""
        s.last_note = s.last_budget_note
        s.last_cut_vertices = res.get("new_vertices", 0)
        self.report({"INFO"}, "DESTROYER 4500: " + s.last_result)
        if s.last_budget_note:
            self.report({"INFO"}, s.last_budget_note)
        return {"FINISHED"}


class OBJECT_OT_slicer_select_cuts(bpy.types.Operator):
    bl_idname = "object.slicer_select_cuts"
    bl_label = 'Select fracture faces'
    bl_description = ('Enter Edit Mode on the pieces and select only the new fracture faces. Uses selected pieces, or all pieces if none are selected. Their UV islands appear in their own tile, separate from the existing layout.')
    bl_options = {"REGISTER", "UNDO"}

    @staticmethod
    def _targets(context):
        chosen = [o for o in context.selected_objects if engine.is_piece(o) and o.type == "MESH"]
        if chosen:
            return chosen
        fam = _current_family(context)
        return [o for o in engine.family_members(fam) if o.type == "MESH" and o.visible_get()] if fam else []

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(cls._targets(context))

    def execute(self, context):
        targets = self._targets(context)
        if not targets:
            return {"CANCELLED"}
        import numpy as np
        n_sel = 0
        for o in targets:
            me = o.data
            cut = engine._face_attr(me, engine.CUT, "BOOLEAN")
            if cut is None:
                cut = np.zeros(len(me.polygons), dtype=bool)
            me.polygons.foreach_set("select", cut)
            _ls, _lt, face_of, cv, ce = engine._mesh_arrays(me)
            vsel = np.zeros(len(me.vertices), dtype=bool)
            esel = np.zeros(len(me.edges), dtype=bool)
            on = cut[face_of]
            vsel[cv[on]] = True
            esel[ce[on]] = True
            me.vertices.foreach_set("select", vsel)
            me.edges.foreach_set("select", esel)
            n_sel += int(cut.sum())
        for x in context.view_layer.objects:
            if x is not None:
                x.select_set(x in targets)
        context.view_layer.objects.active = targets[0]
        context.tool_settings.mesh_select_mode = (False, False, True)
        bpy.ops.object.mode_set(mode="EDIT")
        self.report({"INFO"}, 'Selected %d fracture faces on %d pieces' % (n_sel, len(targets)))
        return {"FINISHED"}


class OBJECT_OT_slicer_reset(bpy.types.Operator):
    bl_idname = "object.slicer_reset"
    bl_label = 'Reset material settings'
    bl_description = 'Restore all sliders to the selected material preset.'
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _apply_preset(context.scene.slicer, with_count=True)
        return {"FINISHED"}


# --------------------------------------------------------------------------
# shape cutters: a closed mesh flagged by the artist cuts its own hole
# --------------------------------------------------------------------------

def _on_cutter_flag(obj, context):
    """A cutter shows as a wireframe and stays out of renders; unflagged, it
    gets its own look back."""
    if obj.slicer_shape_cutter:
        if "slicer_cutter_display" not in obj:
            obj["slicer_cutter_display"] = obj.display_type
            obj["slicer_cutter_render"] = int(obj.hide_render)
        obj.display_type = "WIRE"
        obj.hide_render = True
    elif "slicer_cutter_display" in obj:
        if obj["slicer_cutter_display"] in {"BOUNDS", "WIRE", "SOLID", "TEXTURED"}:
            obj.display_type = obj["slicer_cutter_display"]
        obj.hide_render = bool(obj.get("slicer_cutter_render", 0))
        del obj["slicer_cutter_display"]
        obj.pop("slicer_cutter_render", None)


def _world_box(obj):
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return (Vector([min(c[i] for c in corners) for i in range(3)]),
            Vector([max(c[i] for c in corners) for i in range(3)]))


def _boxes_touch(a, b):
    return all(a[0][i] <= b[1][i] and b[0][i] <= a[1][i] for i in range(3))


def _shape_cutters(context):
    return [o for o in context.view_layer.objects
            if o is not None and o.type == "MESH" and o.slicer_shape_cutter and o.visible_get()]


def _shape_jobs(context, cutters):
    """[(target, [cutter names])]: the active model and its pieces, or - with
    a cutter or nothing active - every visible model a cutter reaches into."""
    obj = context.object
    if obj is not None and obj.type == "MESH" and not obj.slicer_shape_cutter:
        fam = obj.get(engine.FAMILY)
        pool = set(engine.family_members(fam)) if fam else set()
        pool.add(obj)
        src = _source_of(obj)
        if src is not None:
            pool.add(src)
    else:
        pool = set(context.view_layer.objects)
    boxes = [(c, _world_box(c)) for c in cutters]
    jobs = []
    for target in sorted((o for o in pool if o is not None), key=lambda o: o.name):
        if target.type != "MESH" or target.slicer_shape_cutter or not target.visible_get() \
                or not len(target.data.polygons) or _is_marker(target):
            continue
        box = _world_box(target)
        names = [c.name for c, cb in boxes if _boxes_touch(box, cb)]
        if names:
            jobs.append((target, names))
    return jobs


class OBJECT_OT_slicer_shape_cut(bpy.types.Operator):
    bl_idname = "object.slicer_shape_cut"
    bl_label = 'Cut with shape'
    bl_description = ("Use a custom closed mesh marked as a Shape Cutter to make a cut with the selected material's fracture settings. Slice keeps the interior as a piece, otherwise an opening remains. Cut the active model or, if a cutter is active, all models it intersects. New walls use the fracture UV tile.")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(_shape_cutters(context))

    def execute(self, context):
        s = context.scene.slicer
        cutters = _shape_cutters(context)
        jobs = _shape_jobs(context, cutters)
        if not jobs:
            self.report({"WARNING"}, 'No cutters intersect a model.')
            return {"CANCELLED"}
        prm = _params(s, context)
        _bake_families(context, [t for t, _n in jobs])
        _LOG.clear()
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            res = engine.shape_cut(jobs, prm, keep_plug=s.shape_keep_plug, log=_LOG.append,
                                   progress=lambda f: wm.progress_update(int(f * 100)))
        except engine.SlicerError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        if not res["cut"]:
            why = res["skipped"][0][1] if res["skipped"] else 'cutter did not intersect the model'
            self.report({"WARNING"}, why)
            return {"CANCELLED"}
        if s.shape_hide_cutter:
            used = {n for _t, names in jobs for n in names}
            for c in cutters:
                if c.name in used:
                    c.hide_set(True)
        created = [bpy.data.objects[n] for n in res["created"] if n in bpy.data.objects]
        context.view_layer.update()
        for x in context.view_layer.objects:
            if x is not None:
                x.select_set(x in created)
        if created:
            context.view_layer.objects.active = created[0]
        s.last_result = 'Shape cut: %d objects -> %d pieces' % (res["cut"], res["pieces"])
        s.last_note = ('not intersected: ' + ", ".join(n for n, _w in res["skipped"])) if res["skipped"] else ""
        s.last_cut_vertices = res.get("new_vertices", 0)
        self.report({"INFO"}, "DESTROYER 4500: " + s.last_result)
        return {"FINISHED"}


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

def _length(value):
    """A length as the scene shows lengths."""
    try:
        us = bpy.context.scene.unit_settings
        return bpy.utils.units.to_string(us.system, "LENGTH", value * us.scale_length, precision=3)
    except Exception:
        return "%.3g" % value


def _wrap(text, width):
    """Panel labels do not wrap: split a note into short lines."""
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    return lines + ([line] if line else [])


def _slider(layout, s, prop, enabled=True):
    """A slider that says what its value MEANS: the label changes as it
    moves ("Скол: бугристый" -> "Скол: рваный"), so nobody has to guess what
    0.62 does to the model."""
    row = layout.row()
    row.enabled = enabled
    row.prop(s, prop, text=PR.word(prop, getattr(s, prop)), slider=True)


def _card(layout, title, icon="NONE", icon_value=0):
    """A window in the window: a framed block with its own title line, so a
    section reads as a few clear groups, not one long column."""
    box = layout.box()
    if icon_value:
        box.label(text=title, icon_value=icon_value)
    else:
        box.label(text=title, icon=icon)
    return box


def _group(layout, title, icon="NONE", icon_value=0):
    """Lightweight native panel heading; child panels already supply a frame."""
    layout.separator()
    col = layout.column()
    if icon_value:
        col.label(text=title, icon_value=icon_value)
    else:
        col.label(text=title, icon=icon)
    return col


def _hint(layout, *lines, icon="NONE"):
    col = layout.column()
    col.scale_y = 0.8
    for k, line in enumerate(lines):
        col.label(text=line, icon=icon if k == 0 else "NONE")


class VIEW3D_PT_slicer(bpy.types.Panel):
    bl_label = "DESTROYER 4500  " + ".".join(str(v) for v in bl_info["version"])
    bl_idname = "VIEW3D_PT_slicer"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DESTROYER 4500"

    def draw_header(self, context):
        self.layout.label(text="", icon_value=IC.id("logo"))

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        obj = context.object
        p = PR.PRESETS[s.preset]

        helper = obj is not None and (obj.get(ZONE_TAG) or obj.get(MARKER_TAG))
        piece = obj is not None and obj.type == "MESH" and engine.is_piece(obj)
        model = obj is not None and obj.type == "MESH" and not helper and not piece
        fam = _current_family(context)
        src = _source_of(obj) if piece else (_family_source(fam) if fam else None)

        # The selection card stays in the same place as the controls change.
        target = layout.box()
        if piece:
            target.label(text='Fracture piece', icon_value=IC.id("piece"))
            target.label(text=src.name if src else obj.name)
        elif model:
            target.label(text='Source mesh', icon="OUTLINER_OB_MESH")
            target.label(text=obj.name)
        elif src is not None:
            target.label(text='Fracture family', icon_value=IC.id("piece"))
            target.label(text=src.name)
        else:
            target.label(text='No mesh selected', icon="INFO")
            target.label(text='Select a mesh to begin.')
        if helper:
            owner, index, hit = _hit_of(obj)
            row = target.row(align=True)
            if hit is None:
                row.label(text='Arrow without impact', icon="EMPTY_SINGLE_ARROW")
                row.operator("object.delete", text="", icon="X")
            elif obj.get(ZONE_TAG):
                row.label(text='Impact zone %d · "%s"' % (index + 1, owner.name), icon="MESH_UVSPHERE")
                target.prop(hit, "zone_radius")
            else:
                row.label(text='Impact %d · "%s"' % (index + 1, owner.name), icon="EMPTY_SINGLE_ARROW")
                row.operator("object.slicer_hit_drop", text="", icon="X").uid = hit.uid

        layout.separator()
        setup = layout.column(align=True)
        setup.label(text='Fracture setup', icon="TOOL_SETTINGS")
        setup.prop(s, "preset", text="")
        _hint(setup, *_wrap(p["hint"], 30))
        setup.prop(s, "pieces")
        setup.prop(s, "keep_original", icon="HIDE_OFF")

        # Primary action is prominent; follow-up actions use native compact buttons.
        primary = layout.column()
        primary.scale_y = 1.65
        primary.operator("object.slicer_fracture", text='Fracture Piece' if piece else 'Fracture Mesh',
                         icon_value=IC.id("piece" if piece else "fracture"))
        tools = layout.column(align=True)
        row = tools.row(align=True)
        row.operator("object.slicer_recut", text='Recut Object', icon_value=IC.id("recut"))
        row.operator("object.slicer_recut", text="", icon_value=IC.id("reroll")).reroll = True
        tools.operator("object.slicer_select_cuts", text='Select Fracture Faces',
                       icon_value=IC.id("select_cuts"))
        tools.operator("object.slicer_remove", text='Remove Pieces', icon_value=IC.id("remove"))

        layout.separator()
        preview = layout.box()
        preview.label(text='Preview', icon="HIDE_OFF")
        preview.prop(s, "boom", slider=True)
        if s.last_result:
            preview.separator()
            _hint(preview, *_wrap(s.last_result, 31), icon="CHECKMARK")
            if s.last_note:
                _hint(preview, *_wrap(s.last_note, 33))


# Colour flags of the sections, in panel order (the strip colour tags)
FLAGS = {"relief": "STRIP_COLOR_06", "look": "STRIP_COLOR_01", "detail": "STRIP_COLOR_02",
         "impacts": "STRIP_COLOR_03", "draw": "STRIP_COLOR_04", "shape": "STRIP_COLOR_05",
         "more": "STRIP_COLOR_09"}


class _Section:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DESTROYER 4500"
    bl_parent_id = "VIEW3D_PT_slicer"
    flag = "more"

    def draw_header(self, context):
        self.layout.label(text="", icon=FLAGS[getattr(self, "flag", "more")])


class VIEW3D_PT_slicer_relief(_Section, bpy.types.Panel):
    """The relief of break faces already cut, live: right under Boom, which
    spreads the pieces to show them."""
    bl_label = 'Live Fracture Relief'
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}
    bl_idname = "VIEW3D_PT_slicer_relief"
    flag = "relief"

    def draw(self, context):
        layout = self.layout
        holder = _relief_holder(context)
        box = _group(layout, 'Surface relief', icon="MOD_DISPLACE")
        if holder is None:
            _hint(box, 'Fracture a mesh first.', 'Then refine its surface relief.',
                  icon="INFO")
            return
        members = _relief_family(holder)
        able = RF.capable(members)
        if not able:
            _hint(box, 'Older fracture mesh.', 'Recut to enable live relief.',
                  icon="INFO")
            return
        r = holder.slicer_relief
        col = box.column(align=True)
        col.prop(r, "depth", text=PR.word("relief_depth", r.depth), slider=True)
        sub = col.column(align=True)
        sub.enabled = r.depth > 0.0
        sub.prop(r, "size", text=PR.word("relief_size", r.size), slider=True)
        sub.prop(r, "sharp", text=PR.word("relief_sharp", r.sharp), slider=True)
        row = sub.row(align=True)
        row.prop(r, "seed")
        row.operator("object.slicer_relief_reroll", text="", icon_value=IC.id("reroll"))
        row = box.row()
        row.enabled = any(o.get(RF.HAS_FINE) for o in able)     # glass and ceramic are cut without one
        row.prop(r, "ripple", text=PR.word("relief_ripple", r.ripple), slider=True)
        unit, grid = RF.scale(able)
        if r.depth > 0.0 and RF.wavelength(r.size, unit, grid)[1]:
            _hint(box, 'Mesh limits relief detail.', 'Increase Fracture or Detail', 'and recut.',
                  icon="INFO")
        pending = RF.pending(members, LOD.DENSE)
        row = box.row()
        row.scale_y = 1.2
        row.alert = pending
        row.operator("object.slicer_relief_apply", icon="CHECKMARK")
        _hint(box, 'Shared edges stay aligned.', 'Apply to regenerate fracture UVs.')


class VIEW3D_PT_slicer_look(_Section, bpy.types.Panel):
    bl_label = 'Piece Shape & Edges'
    bl_order = 0
    bl_idname = "VIEW3D_PT_slicer_look"
    flag = "look"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        p = PR.PRESETS[s.preset]
        box = _group(layout, 'Piece variation', icon_value=IC.id("piece"))
        col = box.column(align=True)
        _slider(col, s, "variation")
        _slider(col, s, "chaos")
        box = _group(layout, 'Fracture', icon="MOD_DISPLACE")
        col = box.column(align=True)
        _slider(col, s, "roughness")
        _slider(col, s, "bump_size", enabled=s.roughness > 0.0)
        col = box.column(align=True)
        col.prop(s, "seamless", toggle=True, icon="AUTOMERGE_ON" if s.seamless else "AUTOMERGE_OFF")
        # flush pieces have no rounded edges and no bent metal
        _slider(col, s, "softness", enabled=not s.seamless)
        if s.preset == "METAL":
            _slider(col, s, "crumple", enabled=not s.seamless)
        if s.seamless:
            _hint(box, 'Tight edges hide cracks', 'when pieces are assembled.')
        if p["pattern"] == "GRAIN" or p["style"] == "FIBRE":
            box = _group(layout, 'Grain direction', icon_value=IC.id("mat_wood"))
            col = box.column(align=True)
            col.prop(s, "grain_axis", text="Direction")
            _slider(col, s, "grain_length")


class VIEW3D_PT_slicer_detail(_Section, bpy.types.Panel):
    bl_label = 'Mesh Detail & Budget'
    bl_order = 1
    bl_options = {"DEFAULT_CLOSED"}
    bl_idname = "VIEW3D_PT_slicer_detail"
    flag = "detail"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        obj = context.object
        box = _group(layout, 'Fracture mesh', icon="MESH_GRID")
        col = box.column(align=True)
        col.row(align=True).prop(s, "detail", expand=True)
        row = col.row(align=True)
        row.prop(s, "seed")
        src = _source_of(obj)
        if obj is not None and obj.type == "MESH" and (src is not None or not engine.is_piece(obj)):
            op = row.operator("object.slicer_recut", text="", icon_value=IC.id("reroll"))
            op.reroll = True

        box = _group(layout, 'Vertex budget', icon="VERTEXSEL")
        col = box.column(align=True)
        col.label(text='0 = unlimited')
        col.prop(s, "cut_vertex_limit")
        col.prop(s, "line_vertex_limit")
        _hint(box, 'Source vertices are excluded.', 'Cut detail adapts automatically.')
        info = box.column()
        info.scale_y = 0.85
        if obj is not None and obj.type == "MESH":
            info.label(text='Active mesh: %s vertices' % format(len(obj.data.vertices), ",").replace(",", " "),
                       icon="OUTLINER_OB_MESH")
        info.label(text='Added by last cut: %s' %
                   format(s.last_cut_vertices, ",").replace(",", " "), icon="ADD")
        if s.last_budget_note:
            note = box.column()
            note.scale_y = 0.85
            for line in _wrap(s.last_budget_note, 30):
                note.label(text=line)

        box = _group(layout, 'Simplify fracture faces', icon="MOD_DECIM")
        pieces = _selected_pieces(context)
        act = obj if obj is not None and obj in pieces else (pieces[0] if pieces else None)
        col = box.column()
        col.enabled = act is not None
        if act is not None:
            col.prop(act, "slicer_decimate", slider=True)
            tris = sum(len(o.data.loops) - 2 * len(o.data.polygons) for o in pieces)
            col.label(text='Selected pieces: %d · %s tris' % (len(pieces), format(tris, ",").replace(",", " ")),
                      icon="MESH_DATA")
            _hint(box, 'Preserves exterior and UV islands.')
        else:
            _hint(box, 'Select one or more pieces,', 'or all (A); slider affects selected pieces.', icon="INFO")
        waiting = sum(1 for o in pieces if o.get(LOD.DENSE) is not None)
        row = box.row()
        row.alert = waiting > 0
        row.operator("object.slicer_decimate_apply", icon="CHECKMARK",
                     text='Apply simplification (%d)' % waiting if waiting else 'Apply simplification')


class SLICER_UL_impacts(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        obj = item.object if _in_scene(item.object) else None
        kind = ("ERROR" if obj is None else
                "EMPTY_SINGLE_ARROW" if obj.type == "EMPTY" else "OBJECT_DATA")
        row.label(text="%d  %s" % (index + 1, obj.name if obj else 'no impact object'), icon=kind)
        word = PR.word("strength", item.strength).split(": ")[-1]
        row.label(text="%s %.1f" % (word, item.strength))


class VIEW3D_PT_slicer_impacts(_Section, bpy.types.Panel):
    bl_label = 'Impact markers - ordered'
    bl_idname = "VIEW3D_PT_slicer_impacts"
    bl_order = 5
    bl_options = {"DEFAULT_CLOSED"}
    flag = "impacts"

    def draw(self, context):
        layout = self.layout
        owner = _recipe_owner(context)
        if owner is None:
            layout.label(text='Select the source or one of its pieces.', icon="INFO")
            return
        recipe = owner.slicer_impacts
        box = _card(layout, 'Recipe: ' + owner.name, icon_value=IC.id("impact"))
        box.prop(recipe, "enabled")
        row = box.row()
        row.template_list("SLICER_UL_impacts", "", recipe, "hits", recipe, "active_index", rows=3)
        col = row.column(align=True)
        col.operator("object.slicer_hit_add", text="", icon="ADD")
        col.operator("object.slicer_hit_remove", text="", icon="REMOVE")
        col.separator()
        col.operator("object.slicer_hit_move", text="", icon="TRIA_UP").direction = "UP"
        col.operator("object.slicer_hit_move", text="", icon="TRIA_DOWN").direction = "DOWN"
        col = box.column(align=True)
        if not recipe.hits:
            col.operator("object.slicer_hit_add", text='Add impact', icon_value=IC.id("impact"))
        col.operator("object.slicer_hit_add", text='Custom impact object',
                     icon="EYEDROPPER").create_marker = False
        if not recipe.hits:
            _hint(box, 'No impacts: fracture without an impact effect.')
            return

        index = min(recipe.active_index, len(recipe.hits) - 1)
        hit = recipe.hits[index]
        box = _card(layout, 'Impact %d' % (index + 1), icon="EMPTY_SINGLE_ARROW")
        box.enabled = recipe.enabled
        col = box.column(align=True)
        col.prop(hit, "object", icon="EMPTY_SINGLE_ARROW")
        col.prop(hit, "strength", text=PR.word("strength", hit.strength), slider=True)
        row = col.row(align=True)
        row.prop(hit, "caliber_auto", toggle=True, icon="DRIVER_DISTANCE")
        sub = row.row(align=True)
        sub.enabled = not hit.caliber_auto
        sub.prop(hit, "caliber")
        col.prop(hit, "depth")
        passes, _shot = _trace_hit(owner, hit) if _in_scene(hit.object) else (None, None)
        info = box.column()
        info.scale_y = 0.8
        if not _in_scene(hit.object):
            info.label(text='Choose an impact object.', icon="INFO")
        elif not passes:
            info.alert = True
            info.label(text='Marker does not intersect the model.', icon="ERROR")
        else:
            last = passes[-1]
            total = sum(p.thickness for p in passes)
            state = ('through' if last.through else
                     'inside, with back-face chip' if last.scab else 'inside')
            info.label(text='%s of %s: %s' % (
                _length(sum(p.depth for p in passes)), _length(total), state), icon="INFO")
            if hit.caliber_auto and "calibre" in _TRACE_CACHE:
                info.label(text='size from object: %s' % _length(_TRACE_CACHE["calibre"]))

        sub = _card(box, 'Fracture zone sphere', icon="MESH_UVSPHERE")
        row = sub.row(align=True)
        if _in_scene(hit.zone):
            row.prop(hit, "zone_radius")
        else:
            row.label(text='No zone: apply normal fracture.')
        row.operator("object.slicer_zone", text="", icon="RESTRICT_SELECT_OFF")
        col = box.column(align=True)
        col.prop(hit, "focus", text=PR.word("focus", hit.focus), slider=True)
        col.prop(hit, "channel", toggle=True, icon="MOD_BOOLEAN")
        col.prop(hit, "seed")

        box = layout.box()
        box.prop(recipe, "eject", toggle=True, icon="MOD_EXPLODE")
        row = box.row()
        row.scale_y = 1.3
        pending = _hits_pending(owner)
        row.alert = pending
        row.operator("object.slicer_recut", text='Recalculate impacts - changes pending' if pending
                     else 'Recalculate impacts', icon_value=IC.id("recut"))


class VIEW3D_PT_slicer_draw(_Section, bpy.types.Panel):
    """The two drawing tools, apart from the fracture so they read as their own thing."""
    bl_label = 'Draw Cut'
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}
    bl_idname = "VIEW3D_PT_slicer_draw"
    flag = "draw"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        box = _group(layout, 'Cutter', icon_value=IC.id("draw_line"))
        col = box.column(align=True)
        col.scale_y = 1.4
        op = col.operator("view3d.slicer_draw_cut", text='Straight cut',
                          icon_value=IC.id("draw_line"))
        op.ragged = False
        op = col.operator("view3d.slicer_draw_cut", text='Jagged cut',
                          icon_value=IC.id("draw_ragged"))
        op.ragged = True
        _hint(box, 'Cuts from the current view.', icon="VIEW_CAMERA")
        box = _group(layout, 'Jagged cut settings', icon_value=IC.id("draw_ragged"))
        col = box.column(align=True)
        _slider(col, s, "jag")
        _slider(col, s, "chips")
        _slider(col, s, "chip_size", enabled=s.chips > 0.0)


def _is_closed(obj):
    """Every edge between exactly two faces. Judged on the mesh itself; with
    modifiers on (a Solidify closes a sheet) the cut checks it for real."""
    import numpy as np
    me = obj.data
    if obj.mode == "EDIT" or obj.modifiers or not len(me.loops):
        return obj.mode == "EDIT" or bool(obj.modifiers)
    ei = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("edge_index", ei)
    return bool((np.bincount(ei, minlength=len(me.edges)) == 2).all())


class VIEW3D_PT_slicer_shape(_Section, bpy.types.Panel):
    """A hole - or a slice - the shape of the artist's own closed mesh."""
    bl_label = 'Shape Cut'
    bl_order = 4
    bl_options = {"DEFAULT_CLOSED"}
    bl_idname = "VIEW3D_PT_slicer_shape"
    flag = "shape"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        obj = context.object
        box = _group(layout, 'Shape cutter', icon="MOD_BOOLEAN")
        if obj is not None and obj.type == "MESH" and not _is_marker(obj):
            flagged = obj.slicer_shape_cutter
            box.prop(obj, "slicer_shape_cutter", toggle=True, icon="MOD_BOOLEAN",
                     text=('"%s" is a cutter' if flagged else 'Make "%s" a cutter') % obj.name)
            if flagged and not _is_closed(obj):
                warn = box.column()
                warn.alert = True
                warn.label(text='Open cutter: closed geometry required.', icon="ERROR")
        n = len(_shape_cutters(context))
        _hint(box, 'Visible cutters: %d' % n if n else 'No cutters: mark a closed mesh.',
              'Cutters must be closed meshes.', icon="INFO")
        box = _group(layout, 'Cut', icon="SELECT_SUBTRACT")
        col = box.column(align=True)
        col.scale_y = 1.4
        col.operator("object.slicer_shape_cut", icon="SELECT_SUBTRACT",
                     text='Cut with shape (%d cutters)' % n if n else 'Cut with shape')
        col = box.column(align=True)
        col.prop(s, "shape_keep_plug", toggle=True, icon="MESH_CUBE")
        col.prop(s, "shape_hide_cutter", toggle=True, icon="HIDE_ON")
        _hint(box, 'Wall style follows the selected material.')


DECIM_MOD = "DESTROYER сколы"
DECIM_GROUP = "_destroyer_cut"


def _selected_pieces(context):
    """The pieces the simplification works on: the selected ones."""
    return [o for o in context.selected_objects if o.type == "MESH" and engine.is_piece(o)]


_LOD_BUSY = [False]


def _set_lod_value(obj, value):
    """Store a piece's slider value without rebuilding anything. Through RNA:
    an obj["..."] write makes a double the float slider does not read."""
    busy, _LOD_BUSY[0] = _LOD_BUSY[0], True
    try:
        obj.slicer_decimate = value
    finally:
        _LOD_BUSY[0] = busy


def _on_piece_lod(obj, context):
    """The slider of the active piece moves every selected piece with it;
    each piece keeps its own value."""
    if _LOD_BUSY[0]:
        return
    _LOD_BUSY[0] = True
    try:
        ratio = obj.slicer_decimate
        targets = {obj.name: obj}
        for o in _selected_pieces(context):
            targets[o.name] = o
        for o in targets.values():
            if o is not obj:
                o.slicer_decimate = ratio           # _LOD_BUSY: no call back
            _apply_lod(o, ratio, context.scene.slicer.seed)
    finally:
        _LOD_BUSY[0] = False


def _drop_old_modifier(obj):
    """3.2 did this with a Decimate modifier; it smeared UVs across island seams."""
    mod = obj.modifiers.get(DECIM_MOD)
    if mod is not None:
        obj.modifiers.remove(mod)
    group = obj.vertex_groups.get(DECIM_GROUP)
    if group is not None:
        obj.vertex_groups.remove(group)


def _apply_lod(obj, ratio, seed):
    """One piece at `ratio`, rebuilt from its full-detail mesh (kept aside
    until «Применить»); 1.0 puts the full mesh back."""
    _drop_old_modifier(obj)
    dense = obj.get(LOD.DENSE)
    if ratio >= 0.999:
        if dense is not None:
            old = obj.data
            del obj[LOD.DENSE]
            obj.data = dense
            dense.name = old.name
            if old.users == 0:
                bpy.data.meshes.remove(old)
        return
    if dense is None:
        if engine._face_attr(obj.data, engine.CUT, "BOOLEAN") is None:
            return
        dense = obj.data.copy()
        dense.name = obj.data.name + "_full"
        obj[LOD.DENSE] = dense
    LOD.thin(dense, obj.data, ratio, engine.CUT, seed=seed)


def _migrate_lod():
    """Bring scenes of older versions up to date: the 3.2-3.3 Decimate
    modifier that smeared UVs becomes the island-true simplification at the
    same slider, zone Empties (three rings, read as a gizmo) become wire
    spheres, and leftovers of deleted hits are tidied away."""
    rows = [(o, h) for o in bpy.data.objects for h in o.slicer_impacts.hits if h.zone is not None]
    olds = {h.zone.name: o for o, h in rows
            if h.zone.type == "EMPTY" and h.zone.get(ZONE_TAG) and h.zone.users_scene}
    for name, owner in olds.items():
        # one sphere for every row that used the Empty: the source's recipe
        # and the copies its pieces carry
        z = bpy.data.objects[name]
        new = _new_zone(owner, z.parent, z.matrix_world @ Matrix.Scale(_zone_size(z), 4), name + "~")
        for _o, h in rows:
            if h.zone is not None and h.zone.name == name:
                h.zone = new
        bpy.data.objects.remove(z, do_unlink=True)
        new.name = name
    _tidy_hits()
    for o in bpy.data.objects:
        if o.get(ZONE_TAG) and o.type == "MESH" and o.name not in _ZONES_OPEN:
            o.show_in_front = False
            o.hide_select = True
    for scene in bpy.data.scenes:
        # 3.3-3.5.1 wrote "обновлено до ..." into the cut's result line
        settings = getattr(scene, "slicer", None)
        if settings is not None and settings.last_result.startswith(("обновлено до", "обновление не удалось")):
            settings.last_result = ""
    done = 0
    for scene in bpy.data.scenes:
        settings = getattr(scene, "slicer", None)
        ratio = settings.decimate if settings else 1.0
        for obj in scene.objects:
            if obj.type == "MESH" and obj.modifiers.get(DECIM_MOD) is not None:
                _apply_lod(obj, ratio, settings.seed if settings else 1)
                _set_lod_value(obj, ratio)
                done += 1
            elif obj.get(LOD.DENSE) is not None and "slicer_decimate" not in obj:
                _set_lod_value(obj, ratio)          # 3.4-3.5 kept the value on the scene
    if done:
        print('DESTROYER 4500: migrated old fracture simplification on %d pieces' % done)
    return None


@bpy.app.handlers.persistent
def _on_load(*_args):
    _migrate_lod()


def _bake_lod(objects):
    """Keep what the slider shows and forget the full-detail meshes. Returns
    how many pieces were baked."""
    done = 0
    for obj in objects:
        _drop_old_modifier(obj)
        dense = obj.get(LOD.DENSE)
        if dense is None:
            continue
        removed = len(dense.vertices) - len(obj.data.vertices)
        del obj[LOD.DENSE]
        if dense.users == 0:
            bpy.data.meshes.remove(dense)
        if engine.BG.COUNT in obj:
            obj[engine.BG.COUNT] = max(0, int(obj[engine.BG.COUNT]) - removed)
        _set_lod_value(obj, 1.0)                    # baked: the slider starts afresh
        done += 1
    return done


def _bake_families(context, objects):
    """A new cut repacks the family's break UVs, which the kept full-detail
    meshes would not follow: bake the live simplification first - and the
    live relief, whose as-cut positions the new pieces would not have."""
    fams = {o.get(engine.FAMILY) for o in objects if o is not None} - {None}
    done = 0
    for f in fams:
        members = engine.family_members(f)
        _bake_relief(context, members)
        done += _bake_lod(members)
    return done


def _uv_seams(me):
    """Seams between break faces of different UV islands: a fresh unwrap
    keeps the islands the cut made."""
    import numpy as np
    if not me.uv_layers:
        return
    nl = len(me.loops)
    uv = np.empty(nl * 2, dtype=np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    lab = engine.uvpack.island_of_loops(me, uv.reshape(-1, 2).astype(np.float64))
    seam = np.zeros(len(me.edges), dtype=bool)
    if lab is not None:
        ls = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("loop_start", ls)
        flab = lab[ls]
        e, a, b = engine._edge_face_pairs(me)
        seam[e[(flab[a] >= 0) & (flab[b] >= 0) & (flab[a] != flab[b])]] = True
    engine._set_edge_attr(me, UW.SEAM, seam)


def _relief_unwrap(context, meshes):
    """The break faces the relief moved, unwrapped again on their new shape
    (same islands, same method as the cut)."""
    method = context.scene.slicer.uv_method
    names = list(dict.fromkeys(l.name for me in meshes for l in me.uv_layers))
    for me in meshes:
        _uv_seams(me)
    try:
        UW.unwrap_pieces(meshes, method, names)
    finally:
        for me in meshes:
            engine._drop_attr(me, UW.SEAM)


def _bake_relief(context, members):
    """Keep the live relief as it is shown: it is lowered where a bump would
    cut through its own piece, the moved break faces are unwrapped again and
    the family's break square is laid out anew. The depth slider starts
    afresh. Returns how many meshes changed."""
    if not RF.pending(members, LOD.DENSE):
        return 0
    s = context.scene.slicer
    moved = RF.bake(members, LOD.DENSE, lambda ms: _relief_unwrap(context, ms), engine._crossings)
    if moved:
        truth = [o.get(LOD.DENSE) or o.data for o in members if o.type == "MESH"]
        names = list(dict.fromkeys(l.name for me in truth for l in me.uv_layers))
        engine.uvpack.pack(truth, names, s.uv_margin_px / 2048.0, log=None, tile=s.uv_tile)
        for o in members:
            if o.get(LOD.DENSE) is not None:
                _apply_lod(o, o.slicer_decimate, s.seed)     # the simplified mesh takes the new UVs
    _RELIEF_BUSY[0] = True
    try:
        for o in members:
            o.slicer_relief.depth = 0.0          # baked: the sliders start afresh from here
            o.slicer_relief.ripple = 1.0
    finally:
        _RELIEF_BUSY[0] = False
    return len(moved)


def _relief_holder(context):
    """The piece whose relief values the panel shows: the active one, or any
    piece of the current family."""
    obj = context.object
    if obj is not None and obj.type == "MESH" and engine.is_piece(obj):
        return obj
    fam = _current_family(context)
    members = engine.family_members(fam) if fam else []
    return members[0] if members else None


class OBJECT_OT_slicer_relief_apply(bpy.types.Operator):
    bl_idname = "object.slicer_relief_apply"
    bl_label = 'Apply relief'
    bl_description = ('Keep the current fracture relief. The moved faces are unwrapped again and packed into the fracture tile. The button stays red until the relief is applied. Recutting automatically applies it.')
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        holder = _relief_holder(context)
        return context.mode == "OBJECT" and holder is not None and \
            RF.pending(_relief_family(holder), LOD.DENSE)

    def execute(self, context):
        members = _relief_family(_relief_holder(context))
        t0 = time.time()
        n = _bake_relief(context, members)
        self.report({"INFO"}, 'Relief applied: %d pieces, %.1f s' % (n, time.time() - t0))
        return {"FINISHED"}


class OBJECT_OT_slicer_relief_reroll(bpy.types.Operator):
    bl_idname = "object.slicer_relief_reroll"
    bl_label = 'New relief variant'
    bl_description = 'Choose a new random relief pattern while keeping the same pieces.'
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _relief_holder(context) is not None

    def execute(self, context):
        r = _relief_holder(context).slicer_relief
        rng = random.Random(time.time_ns())
        new = r.seed
        while new == r.seed:
            new = rng.randint(1, 99999)
        r.seed = new
        return {"FINISHED"}


class OBJECT_OT_slicer_decimate_apply(bpy.types.Operator):
    bl_idname = "object.slicer_decimate_apply"
    bl_label = 'Apply simplification'
    bl_description = ("Keep the selected pieces' current fracture surfaces and discard their full-detail versions. The button stays red until the simplification is applied. Exterior surfaces remain unchanged; each fracture mesh is reduced independently.")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(o.get(LOD.DENSE) is not None for o in _selected_pieces(context))

    def execute(self, context):
        done = _bake_lod(_selected_pieces(context))
        self.report({"INFO"}, 'Simplification applied to %d pieces' % done)
        return {"FINISHED"}


class VIEW3D_PT_slicer_more(_Section, bpy.types.Panel):
    bl_label = 'Advanced Settings'
    bl_order = 6
    bl_idname = "VIEW3D_PT_slicer_more"
    bl_options = {"DEFAULT_CLOSED"}
    flag = "more"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        box = _group(layout, 'Fracture UV unwrap', icon="UV")
        col = box.column(align=True)
        col.prop(s, "uv_tile", icon="UV")
        col.prop(s, "uv_method", icon="UV_DATA")
        col.prop(s, "uv_margin_px")
        box = _group(layout, 'Material and shading', icon="MATERIAL")
        col = box.column(align=True)
        col.prop(s, "inside_material", icon="MATERIAL")
        col.prop(s, "flat_shading", toggle=True, icon="SHADING_SOLID")
        box = _group(layout, 'Geometry', icon="MESH_DATA")
        col = box.column(align=True)
        col.prop(s, "shell_thickness")
        col.prop(s, "simplify_cuts", toggle=True, icon="MOD_DECIM")
        layout.separator()
        layout.operator("object.slicer_reset", icon_value=IC.id("reset"))


CLASSES = (
    SlicerImpact,
    SlicerImpactRecipe,
    SlicerRelief,
    SlicerSettings,
    OBJECT_OT_slicer_fracture,
    OBJECT_OT_slicer_recut,
    OBJECT_OT_slicer_hit_add,
    OBJECT_OT_slicer_zone,
    OBJECT_OT_slicer_hit_remove,
    OBJECT_OT_slicer_hit_drop,
    OBJECT_OT_slicer_hit_move,
    OBJECT_OT_slicer_remove,
    OBJECT_OT_slicer_select_cuts,
    VIEW3D_OT_slicer_draw_cut,
    OBJECT_OT_slicer_reset,
    OBJECT_OT_slicer_shape_cut,
    OBJECT_OT_slicer_decimate_apply,
    OBJECT_OT_slicer_relief_apply,
    OBJECT_OT_slicer_relief_reroll,
    VIEW3D_PT_slicer,
    VIEW3D_PT_slicer_relief,
    VIEW3D_PT_slicer_look,
    VIEW3D_PT_slicer_detail,
    SLICER_UL_impacts,
    VIEW3D_PT_slicer_impacts,
    VIEW3D_PT_slicer_draw,
    VIEW3D_PT_slicer_shape,
    VIEW3D_PT_slicer_more,
)


def register():
    IC.load()
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.slicer = PointerProperty(type=SlicerSettings)
    bpy.types.Object.slicer_impacts = PointerProperty(type=SlicerImpactRecipe)
    bpy.types.Object.slicer_relief = PointerProperty(type=SlicerRelief)
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    if _on_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
    bpy.app.timers.register(_migrate_lod, first_interval=0.5)   # the file open right now
    bpy.types.Object.slicer_decimate = FloatProperty(
        name='Fracture polygon ratio', default=1.0, min=0.02, max=1.0, subtype="FACTOR",
        update=_on_piece_lod,
        description="Live simplification of selected pieces' fracture faces (1 = unchanged). Each piece has its own value. UV island boundaries and exterior geometry remain intact. Apply commits the result.")
    bpy.types.Object.slicer_shape_cutter = BoolProperty(
        name='Shape cutter', default=False, update=_on_cutter_flag,
        description='CLOSED GEOMETRY ONLY: a watertight mesh with no holes. Open shells and planes need thickness from Extrude or Solidify.\nThis mesh becomes a cutter: Cut With Shape creates a material-style cut where it intersects the model. The cutter is displayed as wireframe and hidden from renders.')


def unregister():
    for handlers, name in ((bpy.app.handlers.load_post, "_on_load"),
                           (bpy.app.handlers.depsgraph_update_post, "_on_depsgraph")):
        for handler in [h for h in handlers if getattr(h, "__name__", "") == name
                        and getattr(h, "__module__", "") == __name__]:
            handlers.remove(handler)
    for timer in (_tidy_hits, _relock_zones):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    if bpy.app.timers.is_registered(_migrate_lod):
        bpy.app.timers.unregister(_migrate_lod)
    del bpy.types.Object.slicer_shape_cutter
    del bpy.types.Object.slicer_decimate
    del bpy.types.Object.slicer_relief
    del bpy.types.Object.slicer_impacts
    del bpy.types.Scene.slicer
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    IC.unload()


if __name__ == "__main__":
    register()
