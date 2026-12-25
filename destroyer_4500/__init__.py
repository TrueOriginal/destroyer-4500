# SPDX-License-Identifier: GPL-3.0-or-later
bl_info = {
    "name": "DESTROYER 4500",
    "author": "DESTROYER 4500 contributors",
    "version": (3, 7, 2),
    "blender": (5, 2, 0),
    "location": "View3D > Sidebar (N) > DESTROYER 4500",
    "description": "Раскол объекта на куски по материалу (снег, камень, стекло, "
                   "металл, дерево, керамика), удары снарядом с глубиной проникновения, "
                   "вырез своей формой, лимит новых вершин. Развёртка снаружи не меняется, "
                   "новые грани - в квадрат слева от атласа",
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
        name="Снаряд", type=bpy.types.Object, poll=_marker_poll,
        description="Чем ударили. Стрелка (Empty) летит по своей оси Z, её кончик - "
                    "где снаряд остановился. Любой другой объект - стержень вдоль "
                    "своей длинной стороны: конец внутри модели - его остриё")
    enabled: BoolProperty(name="Включён", default=True,
                          description="Учитывать этот удар при разрезе")
    strength: FloatProperty(name="Сила", description="Насколько сильный удар: шире воронка, дальше "
                            "радиальные трещины, больше кусков общего бюджета. 0 выключает удар",
                            default=1.0, min=0.0, soft_max=3.0, max=10.0)
    caliber: FloatProperty(name="Калибр", description="Толщина снаряда. От неё зависят канал, "
                           "воронка и трещины. 0 - стержень меряется сам, у стрелки берётся "
                           "от размера модели",
                           default=0.0, min=0.0, subtype="DISTANCE")
    caliber_auto: BoolProperty(name="По объекту", default=True,
                               description="Калибр по самому снаряду: толщина стержня "
                                           "(у стрелки - от размера модели). Выключите, "
                                           "чтобы задать калибр числом")
    focus: FloatProperty(name="У удара", default=0.6, min=0.0, max=1.0, subtype="FACTOR",
                         description="Этот удар: слева крупные куски, справа много "
                                     "мелочи вокруг пробоины")
    zone: PointerProperty(
        name="Зона отвала", type=bpy.types.Object,
        description="Сфера, внутри которой откалываются куски. Всё снаружи остаётся "
                    "одним целым куском. Выделяется кнопкой-сферой рядом с радиусом (кликом во "
                    "вьюпорте - нет, чтобы не мешать выбрать снаряд), дальше двигайте и тяните по "
                    "осям (S X/Y/Z). Delete по выделенной сфере убирает её - тогда разносит по физике")
    zone_radius: FloatProperty(
        name="Радиус отвала", subtype="DISTANCE", get=_zone_radius_get, set=_zone_radius_set,
        description="Радиус отвала кусков вокруг снаряда: сколько материала разносит. "
                    "Снаружи сферы объект целый. Форму сферы меняйте во вьюпорте")
    channel: BoolProperty(name="Пробить канал", default=True,
                          description="Вырезать отверстие, которое оставил снаряд")
    depth: FloatProperty(name="Глубина", subtype="DISTANCE", get=_get_depth, set=_set_depth,
                         description="Как глубоко вошёл снаряд от точки входа. Длиннее толщины - "
                                     "насквозь. Меняет длину стрелки (или двигает стержень)")
    seed: IntProperty(name="Вариант удара", default=0, min=0, max=2 ** 31 - 1,
                      description="Другое число - другой рисунок трещин этого удара при тех же настройках")


class SlicerImpactRecipe(bpy.types.PropertyGroup):
    enabled: BoolProperty(name="Удары", default=True,
                          description="Применить удары по порядку. После изменений нажмите «Пересчитать "
                                      "удары» - кнопка горит красным, пока изменения не применены")
    eject: BoolProperty(name="Выбить осколки", default=True,
                        description="Воронку на входе, выходную воронку и тыльный откол "
                                    "выбивает, как при настоящем ударе: они вырезаются "
                                    "открытыми, своего физического размера. Выключите, чтобы "
                                    "их осколки остались кусками (например, для симуляции разлёта)")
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
        name="Глубина", default=0.0, min=0.0, max=1.0, subtype="FACTOR", update=_on_relief,
        description="Насколько глубокий рельеф на сколах готовых кусков. 0 - сколы как разрезаны. "
                    "Соседние куски меняются вместе: стыки и контур трещин на коже остаются на месте")
    size: FloatProperty(
        name="Размер", default=0.5, min=0.0, max=1.0, subtype="FACTOR", update=_on_relief,
        description="Слева мелкие бугры, справа крупные волны во весь скол. Мельче шага сетки "
                    "сколов не бывает - нужна сетка мельче: «Скол» или «Детализация» выше и перерезать")
    sharp: FloatProperty(
        name="Острота", default=0.5, min=0.0, max=1.0, subtype="FACTOR", update=_on_relief,
        description="Слева плавные бугры, справа острые гребни и грани, как у настоящего излома")
    ripple: FloatProperty(
        name="Рябь", default=1.0, min=0.0, max=2.0, update=_on_relief,
        description="Мелкая рябь, с которой сколы разрезаны: 0 убирает её, 1 - как разрезано, "
                    "2 - вдвое сильнее. У самой кожи не меняется - контур трещин на месте")
    seed: IntProperty(
        name="Вариант рельефа", default=0, min=0, max=2 ** 31 - 1, update=_on_relief,
        description="Другое число - другой рисунок рельефа, куски и их стыки те же")


class SlicerSettings(bpy.types.PropertyGroup):
    hit_target: PointerProperty(type=bpy.types.Object, options={"HIDDEN"})
    preset: EnumProperty(
        name="Материал",
        description="Из чего сделан объект. Выбор материала выставляет все "
                    "ползунки ниже; дальше их можно двигать как угодно",
        items=_preset_items, default=0, update=_on_preset)

    pieces: IntProperty(
        name="Кусков",
        description="Сколько кусков нужно. Их может выйти чуть больше: кусок, "
                    "который прошёл через щель модели, делится на два",
        default=20, min=2, soft_max=150, max=500)

    variation: FloatProperty(
        name="Размер кусков",
        description="Слева - все куски примерно одного размера. Справа - "
                    "крупные глыбы вперемешку с мелкими",
        default=0.45, min=0.0, max=1.0, subtype="FACTOR")

    chaos: FloatProperty(
        name="Форма",
        description="Слева - ровные похожие комья с тупыми углами. Справа - "
                    "длинные и короткие осколки с острыми углами, как у "
                    "настоящего излома",
        default=0.25, min=0.0, max=1.0, subtype="FACTOR")

    roughness: FloatProperty(
        name="Скол",
        description="Насколько неровная поверхность излома. Слева - ровный "
                    "плоский срез, справа - рваный. Рельеф всегда безопасен: "
                    "куски не проходят друг сквозь друга при любом значении",
        default=0.75, min=0.0, max=1.0, subtype="FACTOR")

    bump_size: FloatProperty(
        name="Бугры",
        description="Размер неровностей на изломе: слева мелкая рябь, справа "
                    "крупные волны. Считается от размера куска, а не в метрах",
        default=0.65, min=0.0, max=1.0, subtype="FACTOR")

    softness: FloatProperty(
        name="Края",
        description="Острые края, как у колотого камня, или мягкие, как у "
                    "снежного кома. Мягкие края видны и на целой модели - "
                    "как бороздки вдоль трещин. Со «Слитной геометрией» не действует",
        default=0.45, min=0.0, max=1.0, subtype="FACTOR")

    seamless: BoolProperty(
        name="Слитная геометрия",
        description="Собранные куски выглядят как целая модель: трещин не видно совсем. "
                    "Края встык (ползунок «Края» не действует), металл не гнётся, кожа "
                    "затеняется нормалями оригинала, половинки рисованного разреза сходятся "
                    "без зазора. Стоит разнести куски - сколы видны как обычно",
        default=False)

    use_impact: BoolProperty(
        name="Удар в 3D-курсор",
        description="Удар пришёлся туда, где стоит 3D-курсор (поставить: "
                    "Shift+ПКМ по модели). Там куски мельче, у стекла там "
                    "центр паутины трещин. Курсор вне модели притягивается "
                    "к ближайшей точке её поверхности",
        default=False)

    focus: FloatProperty(
        name="У места удара",
        description="Насколько мельче куски у места удара",
        default=0.6, min=0.0, max=1.0, subtype="FACTOR")

    grain_axis: EnumProperty(
        name="Волокна",
        description="Вдоль какой стороны объекта идут волокна дерева",
        items=[("AUTO", "Вдоль длинной", "Вдоль самой длинной стороны объекта"),
               ("X", "X", "Вдоль локальной оси X объекта"),
               ("Y", "Y", "Вдоль локальной оси Y объекта"),
               ("Z", "Z", "Вдоль локальной оси Z объекта")],
        default="AUTO")

    grain_length: FloatProperty(
        name="Щепки",
        description="Насколько куски вытянуты вдоль волокон",
        default=0.6, min=0.0, max=1.0, subtype="FACTOR")

    crumple: FloatProperty(
        name="Погнутость",
        description="Автоматически загнуть края разрыва и помять металл. "
                    "Направление загиба определяется по толщине листа; "
                    "UV остаются на месте. 0 - без деформации",
        default=0.0, min=0.0, max=1.0, subtype="FACTOR")

    boom: FloatProperty(
        name="Boom / разлёт",
        description="Раздвинуть куски от места удара, чтобы рассмотреть сколы. "
                    "Без удара - от центра объекта. Кусок больше половины объёма (тело модели) "
                    "стоит на месте, одиночный кусок не двигается. Ноль собирает их обратно; "
                    "геометрия и UV не меняются, повторный разрез не накапливает разлёт",
        default=0.0, min=0.0, max=1.0, subtype="FACTOR", update=DP.update)

    detail: EnumProperty(
        name="Детализация",
        description="Сколько треугольников тратить на рельеф излома - и на стенки выреза формой",
        items=[("LOW", "Низкая", "Меньше треугольников: для игры и фоновых объектов"),
               ("MEDIUM", "Средняя", "Обычный вариант"),
               ("HIGH", "Высокая", "Для крупных планов: рельеф подробнее, "
                                   "треугольников в 2-3 раза больше")],
        default="MEDIUM")

    seed: IntProperty(
        name="Вариант",
        description="Другое число - другой раскол при тех же настройках. Одно "
                    "и то же число всегда даёт один и тот же результат",
        default=1, min=0, max=2 ** 31 - 1)

    keep_original: BoolProperty(
        name="Оставить оригинал",
        description="Оригинал прячется, а не удаляется (вернуть: кнопка "
                    "«Убрать куски» или Alt+H)",
        default=True)

    # -------------------------------------------------------------- advanced
    uv_tile: EnumProperty(
        name="Квадрат сколов",
        description="Куда в UV складываются новые грани сколов. Основная "
                    "развёртка объекта при этом не меняется ни на пиксель",
        items=[("LEFT", "Слева от атласа", "U от -1 до 0 (как раньше)"),
               ("RIGHT", "Справа (UDIM 1002)", "U от 1 до 2 - следующий UDIM-тайл"),
               ("UP", "Сверху (UDIM 1011)", "V от 1 до 2 - тайл над атласом")],
        default="LEFT")

    uv_method: EnumProperty(
        name="Развёртка сколов",
        description="Как разворачиваются поверхности, которыми режется модель. "
                    "Развёртка делается ДО разреза, на самих ножах, и приезжает "
                    "на куски вместе с новыми гранями",
        items=[("ANGLE_BASED", "По углам", "Angle Based - как U > Unwrap: углы "
                                          "текстуры не искажаются. Обычный выбор"),
               ("MINIMUM_STRETCH", "Без растяжения", "Minimum Stretch - площадь "
                                                     "текстуры ровнее, считается дольше"),
               ("CONFORMAL", "Конформная", "Conformal - быстрее, чуть больше искажений"),
               ("PLANAR", "Плоская проекция", "Проекция без развёртки: самая быстрая, "
                                              "на рваных сколах тянет текстуру")],
        default="ANGLE_BASED")

    uv_margin_px: IntProperty(
        name="Отступ UV, пикс.",
        description="Промежуток между островами сколов в пикселях текстуры "
                    "2048. Все острова в квадрате сколов имеют одинаковую "
                    "плотность текселей",
        default=8, min=0, max=64)

    inside_material: EnumProperty(
        name="Материал сколов",
        description="Какой материал получают новые грани сколов",
        items=[("SAME", "Как у объекта", "Сколы получают основной материал объекта"),
               ("NEW", "Отдельный слот", "Сколам назначается копия материала с "
                                         "суффиксом _inside - её можно сразу "
                                         "перекрасить")],
        default="SAME")

    flat_shading: BoolProperty(
        name="Плоские сколы",
        description="Сколы без сглаживания - как у стекла",
        default=False)

    shell_thickness: FloatProperty(
        name="Толщина оболочки",
        description="Для моделей без объёма (плоскость, лист, открытая "
                    "оболочка): перед разрезом добавить стенку такой толщины, "
                    "в процентах от размера модели. 0 - не добавлять",
        default=0.0, min=0.0, max=10.0, subtype="PERCENTAGE", precision=1)

    simplify_cuts: BoolProperty(
        name="Автоупрощение сколов",
        description="Удалить лишнюю сетку только у новых сколов. "
                    "Общие границы кусков упрощаются согласованно; "
                    "внешняя поверхность и её UV сохраняются. "
                    "Зубцы, силуэт и положения вершин не сглаживаются",
        default=True)

    cut_vertex_limit: IntProperty(
        name="Авторазрез",
        description="Сколько новых вершин может добавить разрез кнопкой: на выбранный "
                    "объект и все его куски вместе. Исходная сетка не считается. "
                    "0 — без лимита. Разрез сам упрощается, чтобы уложиться: сначала "
                    "крупнее сетка сколов, потом плоские сколы, в крайнем случае "
                    "меньше кусков. Он никогда не отменяется из-за лимита. Вырез формой "
                    "лимит не трогает - его плотность задаёт «Детализация»",
        default=0, min=0, soft_max=100000, max=100000000)
    line_vertex_limit: IntProperty(
        name="Ручной разрез",
        description="Сколько новых вершин может добавить линия, которую рисуете: "
                    "только этот разрез, во всех кусках, через которые она прошла. "
                    "0 — без лимита. Линия сама упрощается, чтобы уложиться: крупнее "
                    "сетка ножа, меньше крошки, в крайнем случае ровный срез "
                    "по нарисованной линии",
        default=0, min=0, soft_max=5000, max=100000000)
    last_cut_vertices: IntProperty(default=0, options={"HIDDEN"})
    decimate: FloatProperty(        # 3.2-3.5: one slider for the whole family; read once by the migration
        name="Сколы: полигонов", default=1.0, min=0.02, max=1.0, subtype="FACTOR",
        options={"HIDDEN"})
    decimate_info: StringProperty(default="", options={"HIDDEN"})
    last_budget_note: StringProperty(default="", options={"HIDDEN"})

    # ------------------------------------------------------- ragged line
    jag: FloatProperty(
        name="Трещина",
        description="Насколько рваная трещина виляет вокруг нарисованной линии: "
                    "слева идёт ровно по ней, справа - зигзагом",
        default=0.45, min=0.0, max=1.0, subtype="FACTOR")

    chips: FloatProperty(
        name="Крошка",
        description="Сколько кусочков откалывается вдоль рваной трещины: от "
                    "края отлетают сколы и клинья. 0 - только сама трещина",
        default=0.55, min=0.0, max=1.0, subtype="FACTOR")

    chip_size: FloatProperty(
        name="Осколки",
        description="Размер крошки вдоль трещины, от размера объекта. На тонком "
                    "(стекло, доска) она не толще самого объекта",
        default=0.45, min=0.0, max=1.0, subtype="FACTOR")

    # ------------------------------------------------------- shape cutters
    shape_keep_plug: BoolProperty(
        name="Слайс — внутреннее остаётся куском",
        description="Включено - слайс: то, что внутри резака, остаётся отдельным куском, "
                    "его стенки тоже по свойствам материала, Boom выталкивает его наружу. "
                    "Выключено - внутреннее удаляется, на месте формы дыра",
        default=False)
    shape_hide_cutter: BoolProperty(
        name="Спрятать резак",
        description="После выреза спрятать формы-резаки, чтобы дыру было видно. "
                    "Спрятанный резак больше ничего не режет, пока его не покажете (Alt+H)",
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
            raise engine.SlicerError("У включённого удара не указан объект-точка")
        if hit.object is owner or engine.is_piece(hit.object):
            raise engine.SlicerError("Точка удара должна быть отдельным объектом, а не разрезаемым куском")
        if not hit.uid:
            hit.uid = uuid.uuid4().hex[:12]
        snapshots.append(PN.hit_from_object(hit.object, hit.uid, hit.strength, _calibre_of(hit),
                                            hit.seed, hit.channel, focus=hit.focus,
                                            zone=_zone_matrix(hit)))
    if not snapshots:
        raise engine.SlicerError("Включите хотя бы одну точку удара с ненулевой силой")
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
    s.last_result = "%d кусков · %s треуг. · %.1f с" % (
        res["pieces"], format(res["tris"], ",").replace(",", " "), res["time"])
    s.last_cut_vertices = res["new_vertices"]
    s.last_budget_note = res.get("budget_note") or ""
    notes = [l for l in _LOG if l.startswith(("мелких", "незамкнутых", "повторно", "толщина"))]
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
    bl_label = "Разрезать"
    bl_description = ("Расколоть активный объект по выбранному материалу. "
                      "Прошлые куски этого же объекта заменяются новыми. "
                      "Если активен кусок - режется только он")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        o = context.object
        return o is not None and o.type == "MESH" and not _is_marker(o) and context.mode == "OBJECT"

    def execute(self, context):
        return _run(self, context, context.object)


class OBJECT_OT_slicer_recut(bpy.types.Operator):
    bl_idname = "object.slicer_recut"
    bl_label = "Перерезать весь объект"
    bl_description = ("Разрезать исходный объект заново с текущими настройками: "
                      "все его куски заменятся новыми")
    bl_options = {"REGISTER", "UNDO"}

    reroll: BoolProperty(
        name="Другой вариант", default=False, options={"HIDDEN", "SKIP_SAVE"},
        description="Взять новое случайное число варианта")

    @classmethod
    def description(cls, context, properties):
        if properties.reroll:
            return "Другой вариант раскола: новое случайное число, те же настройки"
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
    marker = bpy.data.objects.new("Удар_%02d" % len(recipe.hits), None)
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
                         "Зона_%02d" % len(recipe.hits))
    recipe.active_index = len(recipe.hits) - 1
    recipe.enabled = True
    context.scene.slicer.hit_target = owner
    return hit


class OBJECT_OT_slicer_hit_add(bpy.types.Operator):
    bl_idname = "object.slicer_hit_add"
    bl_label = "Добавить удар"
    bl_description = ("Кликните по модели: там снаряд вошёл, летел он от камеры. Появится "
                      "стрелка - её кончик там, где снаряд остановился: тяните или "
                      "масштабируйте её, чтобы задать глубину, или впишите глубину в панели")
    bl_options = {"REGISTER", "UNDO"}
    create_marker: BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    entry: bpy.props.FloatVectorProperty(size=3, subtype="XYZ", options={"HIDDEN", "SKIP_SAVE"})
    direction: bpy.props.FloatVectorProperty(size=3, subtype="XYZ", options={"HIDDEN", "SKIP_SAVE"})
    depth: FloatProperty(default=0.0, min=0.0, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        if not properties.create_marker:
            return ("Пипетка: кликните по объекту в сцене - он станет снарядом нового удара. "
                    "Стержень летит вдоль своей длинной стороны, его конец внутри модели - остриё")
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
            self.area.header_text_set("Удар: кликните по модели - точка входа, снаряд летит от "
                                      "камеры  ·  ПКМ или Esc - отмена  ·  колесо/СКМ - вращать вид")
            context.window.cursor_modal_set("CROSSHAIR")
        else:
            self.area.header_text_set("Снаряд: кликните по объекту в сцене  ·  ПКМ или Esc - "
                                      "отмена  ·  колесо/СКМ - вращать вид")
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
                self.report({"WARNING"}, "Кликните по объекту-снаряду")
                return {"RUNNING_MODAL"}
            if obj.name in allowed or engine.is_piece(obj) or obj.get(ZONE_TAG):
                self.report({"WARNING"}, "Это сама модель: выберите отдельный объект")
                return {"RUNNING_MODAL"}
            self._end(context)
            recipe = owner.slicer_impacts
            hit = recipe.hits.add()
            hit.uid = uuid.uuid4().hex[:12]
            hit.object = obj
            recipe.active_index = len(recipe.hits) - 1
            recipe.enabled = True
            context.scene.slicer.hit_target = owner
            self.report({"INFO"}, "Снаряд: %s" % obj.name)
            return {"FINISHED"}
        if not ok or obj is None or obj.name not in allowed:
            self.report({"WARNING"}, "Кликните по самой модели")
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
    bl_label = "Сфера отвала"
    bl_description = ("Выделить сферу отвала удара, чтобы двигать и тянуть её по осям "
                      "(S X/Y/Z). Кликом во вьюпорте сфера не выделяется - чтобы не мешать "
                      "выбрать снаряд. Если сферы нет - создать её у точки входа")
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
                self.report({"WARNING"}, "Снаряд не достаёт до модели: сферу негде поставить")
                return {"CANCELLED"}
            hit.zone = _new_zone(owner, hit.object, Matrix.Translation(passes[0].entry) @
                                 Matrix.Scale(max(1e-6, 0.2 * _object_size(owner)), 4),
                                 "Зона_%02d" % (min(recipe.active_index, len(recipe.hits) - 1) + 1))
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
    bl_label = "Удалить удар"
    bl_description = "Удалить этот удар: строку рецепта, его стрелку и сферу отвала"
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
    bl_label = "Убрать удар"
    bl_description = ("Убрать удар из рецепта вместе с его стрелкой и сферой отвала. Свой "
                      "объект-снаряд остаётся в сцене")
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
    bl_label = "Изменить порядок ударов"
    bl_options = {"REGISTER", "UNDO"}
    direction: EnumProperty(items=[("UP", "Выше", "Применить раньше"),
                                   ("DOWN", "Ниже", "Применить позже")], default="UP")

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
    bl_label = "Убрать куски"
    bl_description = "Удалить все куски модели и вернуть оригинал"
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
        self.report({"INFO"}, "Удалено кусков: %d" % n)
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
    bl_label = "Нарисовать разрез"
    bl_description = ("Провести линию по модели - разрез пойдёт по ней вглубь, как "
                      "видит камера, с текущими настройками материала. Короткая "
                      "линия продолжается прямо до края модели. Режутся только "
                      "куски, по которым прошла линия")
    bl_options = {"REGISTER", "UNDO"}

    ragged: BoolProperty(
        name="Рваный", default=False, options={"HIDDEN", "SKIP_SAVE"},
        description="Трещина зигзагом и крошка вдоль неё")

    @classmethod
    def description(cls, context, properties):
        if properties.ragged:
            return ("Провести линию - модель треснет вдоль неё по-настоящему: "
                    "трещина виляет вокруг линии, от краёв откалываются клинья и "
                    "крошка. Насколько - ползунки в этом же блоке")
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        o = context.object
        return (context.mode == "OBJECT" and o is not None and o.type == "MESH"
                and not _is_marker(o) and _view3d(context) is not None)

    def invoke(self, context, event):
        v = _view3d(context)
        if v is None:
            self.report({"ERROR"}, "Нужно окно 3D-вида")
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
        self.area.header_text_set("DESTROYER 4500%s: ЛКМ - провести линию разреза  ·  "
                                  "ПКМ или Esc - отмена  ·  колесо/СКМ - вращать вид"
                                  % (" · рваный" if self.ragged else ""))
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
            self.report({"WARNING"}, "Линия слишком короткая")
            return {"CANCELLED"}
        P2 = [V2((x, y)) for x, y in pts]
        if (P2[-1] - P2[0]).length < 8.0 and len(P2) < 4:
            self.report({"WARNING"}, "Линия слишком короткая")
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
            self.report({"WARNING"}, "Линия не прошла по модели")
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
            why = res["skipped"][0][1] if res["skipped"] else "линия ничего не разделила"
            self.report({"WARNING"}, why)
            return {"CANCELLED"}
        created = [bpy.data.objects[n] for n in res["created"] if n in bpy.data.objects]
        context.view_layer.update()
        for x in context.view_layer.objects:
            if x is not None:
                x.select_set(x in created)
        if created:
            context.view_layer.objects.active = created[0]
        s.last_result = "%s: %d кусков -> %d" % ("Рваный разрез" if self.ragged else "Разрез по линии",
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
    bl_label = "Выделить сколы"
    bl_description = ("Войти в Edit Mode на кусках и выделить только новые грани сколов: на "
                      "выбранных кусках, а если их не выбрано - на всех кусках модели. В "
                      "UV-редакторе будут видны ровно их острова - в своём квадрате, отдельно от "
                      "основной развёртки")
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
        self.report({"INFO"}, "Выделено граней сколов: %d на %d кусках" % (n_sel, len(targets)))
        return {"FINISHED"}


class OBJECT_OT_slicer_reset(bpy.types.Operator):
    bl_idname = "object.slicer_reset"
    bl_label = "Вернуть настройки материала"
    bl_description = "Поставить все ползунки так, как их задаёт выбранный материал"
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
    bl_label = "Вырезать формой"
    bl_description = ("Вырезать в модели форму резака - ЗАКРЫТОГО меша с флагом «Резак-форма», "
                      "воткнутого в модель. Стенки ломаются по материалу сверху: скол, бугры, "
                      "края, детализация, волокна, у металла загиб. Слайс оставляет внутреннее "
                      "куском, без него - дыра. Режется активная модель и её куски; если "
                      "активен резак - всё, во что он воткнут. Стенки разворачиваются в "
                      "квадрат сколов")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(_shape_cutters(context))

    def execute(self, context):
        s = context.scene.slicer
        cutters = _shape_cutters(context)
        jobs = _shape_jobs(context, cutters)
        if not jobs:
            self.report({"WARNING"}, "Резаки ни во что не воткнуты")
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
            why = res["skipped"][0][1] if res["skipped"] else "резак не задел модель"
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
        s.last_result = "Вырез формой: %d объект. -> %d кусков" % (res["cut"], res["pieces"])
        s.last_note = ("не задеты: " + ", ".join(n for n, _w in res["skipped"])) if res["skipped"] else ""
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

        box = layout.box()
        box.prop(s, "preset", text="")
        _hint(box, p["hint"])

        # the actions are always here, whatever is selected: unusable ones go grey
        helper = obj is not None and (obj.get(ZONE_TAG) or obj.get(MARKER_TAG))
        piece = obj is not None and obj.type == "MESH" and engine.is_piece(obj)
        model = obj is not None and obj.type == "MESH" and not helper and not piece
        fam = _current_family(context)
        src = _source_of(obj) if piece else (_family_source(fam) if fam else None)
        if piece:
            box = _card(layout, "Кусок объекта «%s»" % (src.name if src else "?"), icon_value=IC.id("piece"))
        elif model:
            box = _card(layout, "«%s»" % obj.name, icon="OUTLINER_OB_MESH")
        elif src is not None:
            box = _card(layout, "Куски «%s»" % src.name, icon_value=IC.id("piece"))
        else:
            box = _card(layout, "Выберите меш-объект", icon="INFO")
        col = box.column(align=True)
        col.scale_y = 1.3
        col.operator("object.slicer_fracture", text="Разрезать этот кусок" if piece else "Разрезать",
                     icon_value=IC.id("piece" if piece else "fracture"))
        r = col.row(align=True)
        r.operator("object.slicer_recut", text="Перерезать весь объект", icon_value=IC.id("recut"))
        op = r.operator("object.slicer_recut", text="", icon_value=IC.id("reroll"))
        op.reroll = True
        col.operator("object.slicer_remove", text="Убрать куски", icon_value=IC.id("remove"))
        box.operator("object.slicer_select_cuts", text="Выделить сколы", icon_value=IC.id("select_cuts"))
        if helper:
            owner, index, hit = _hit_of(obj)
            row = box.row(align=True)
            if hit is None:
                row.label(text="Стрелка без удара", icon="EMPTY_SINGLE_ARROW")
                row.operator("object.delete", text="", icon="X")
            elif obj.get(ZONE_TAG):
                row.label(text="Сфера удара %d · «%s»" % (index + 1, owner.name), icon="MESH_UVSPHERE")
                box.prop(hit, "zone_radius")
            else:
                row.label(text="Удар %d · «%s»" % (index + 1, owner.name), icon="EMPTY_SINGLE_ARROW")
                row.operator("object.slicer_hit_drop", text="", icon="X").uid = hit.uid

        box = layout.box()
        col = box.column(align=True)
        col.prop(s, "keep_original", toggle=True, icon="HIDE_OFF")
        col.prop(s, "boom", slider=True)
        if s.last_result:
            res = box.column()
            res.label(text=s.last_result, icon="CHECKMARK")
            if s.last_note:
                res.label(text=s.last_note)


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
    bl_label = "Рельеф сколов"
    bl_idname = "VIEW3D_PT_slicer_relief"
    flag = "relief"

    def draw(self, context):
        layout = self.layout
        holder = _relief_holder(context)
        box = _card(layout, "Рельеф готовых сколов — вживую", icon="MOD_DISPLACE")
        if holder is None:
            _hint(box, "Разрежьте модель: рельеф меняется", "на готовых кусках, без перереза",
                  icon="INFO")
            return
        members = _relief_family(holder)
        able = RF.capable(members)
        if not able:
            _hint(box, "Куски разрезаны старой версией:", "перережьте модель - рельеф заработает",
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
            _hint(box, "Мельче не даёт сетка сколов: «Скол»", "или «Детализация» выше и перерезать",
                  icon="INFO")
        pending = RF.pending(members, LOD.DENSE)
        row = box.row()
        row.scale_y = 1.2
        row.alert = pending
        row.operator("object.slicer_relief_apply", icon="CHECKMARK")
        _hint(box, "Соседи меняются вместе: стыки и контур", "трещин на коже на месте. UV сколов -",
              "заново при «Применить»")


class VIEW3D_PT_slicer_look(_Section, bpy.types.Panel):
    bl_label = "Форма кусков"
    bl_idname = "VIEW3D_PT_slicer_look"
    flag = "look"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        p = PR.PRESETS[s.preset]
        box = _card(layout, "Куски", icon_value=IC.id("piece"))
        col = box.column(align=True)
        col.prop(s, "pieces")
        _slider(col, s, "variation")
        _slider(col, s, "chaos")
        box = _card(layout, "Скол", icon="MOD_DISPLACE")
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
            _hint(box, "Края встык: целая модель без трещин")
        if p["pattern"] == "GRAIN" or p["style"] == "FIBRE":
            box = _card(layout, "Волокна", icon_value=IC.id("mat_wood"))
            col = box.column(align=True)
            col.row(align=True).prop(s, "grain_axis", expand=True)
            _slider(col, s, "grain_length")


class VIEW3D_PT_slicer_detail(_Section, bpy.types.Panel):
    bl_label = "Детализация"
    bl_idname = "VIEW3D_PT_slicer_detail"
    flag = "detail"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        obj = context.object
        box = _card(layout, "Сетка сколов", icon="MESH_GRID")
        col = box.column(align=True)
        col.row(align=True).prop(s, "detail", expand=True)
        row = col.row(align=True)
        row.prop(s, "seed")
        src = _source_of(obj)
        if obj is not None and obj.type == "MESH" and (src is not None or not engine.is_piece(obj)):
            op = row.operator("object.slicer_recut", text="", icon_value=IC.id("reroll"))
            op.reroll = True

        box = _card(layout, "Ограничитель сколов", icon="VERTEXSEL")
        col = box.column(align=True)
        col.label(text="Лимит новых вершин (0 — без лимита):")
        col.prop(s, "cut_vertex_limit")
        col.prop(s, "line_vertex_limit")
        _hint(box, "Разрез подстраивается под лимит сам", "Исходная сетка в лимит не входит")
        info = box.column()
        info.scale_y = 0.85
        if obj is not None and obj.type == "MESH":
            info.label(text="В активной сетке: %s вершин" % format(len(obj.data.vertices), ",").replace(",", " "),
                       icon="OUTLINER_OB_MESH")
        info.label(text="Добавлено последним разрезом: %s" %
                   format(s.last_cut_vertices, ",").replace(",", " "), icon="ADD")
        if s.last_budget_note:
            note = box.column()
            note.scale_y = 0.85
            for line in _wrap(s.last_budget_note, 44):
                note.label(text=line)

        box = _card(layout, "Упростить сколы кусков", icon="MOD_DECIM")
        pieces = _selected_pieces(context)
        act = obj if obj is not None and obj in pieces else (pieces[0] if pieces else None)
        col = box.column()
        col.enabled = act is not None
        if act is not None:
            col.prop(act, "slicer_decimate", slider=True)
            tris = sum(len(o.data.loops) - 2 * len(o.data.polygons) for o in pieces)
            col.label(text="Выбрано кусков: %d · %s треуг." % (len(pieces), format(tris, ",").replace(",", " ")),
                      icon="MESH_DATA")
            _hint(box, "Оболочка и UV-острова на месте")
        else:
            _hint(box, "Выберите кусок - один, несколько", "или все (A): ползунок для них", icon="INFO")
        waiting = sum(1 for o in pieces if o.get(LOD.DENSE) is not None)
        row = box.row()
        row.alert = waiting > 0
        row.operator("object.slicer_decimate_apply", icon="CHECKMARK",
                     text="Применить упрощение (%d)" % waiting if waiting else "Применить упрощение")


class SLICER_UL_impacts(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        obj = item.object if _in_scene(item.object) else None
        kind = ("ERROR" if obj is None else
                "EMPTY_SINGLE_ARROW" if obj.type == "EMPTY" else "OBJECT_DATA")
        row.label(text="%d  %s" % (index + 1, obj.name if obj else "нет снаряда"), icon=kind)
        word = PR.word("strength", item.strength).split(": ")[-1]
        row.label(text="%s %.1f" % (word, item.strength))


class VIEW3D_PT_slicer_impacts(_Section, bpy.types.Panel):
    bl_label = "Точки удара — по порядку"
    bl_idname = "VIEW3D_PT_slicer_impacts"
    flag = "impacts"

    def draw(self, context):
        layout = self.layout
        owner = _recipe_owner(context)
        if owner is None:
            layout.label(text="Выберите исходник или его кусок", icon="INFO")
            return
        recipe = owner.slicer_impacts
        box = _card(layout, "Рецепт: " + owner.name, icon_value=IC.id("impact"))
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
            col.operator("object.slicer_hit_add", text="Добавить удар", icon_value=IC.id("impact"))
        col.operator("object.slicer_hit_add", text="Свой объект-снаряд",
                     icon="EYEDROPPER").create_marker = False
        if not recipe.hits:
            _hint(box, "Ударов нет: раскол без места удара")
            return

        index = min(recipe.active_index, len(recipe.hits) - 1)
        hit = recipe.hits[index]
        box = _card(layout, "Удар %d" % (index + 1), icon="EMPTY_SINGLE_ARROW")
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
            info.label(text="Выберите снаряд", icon="INFO")
        elif not passes:
            info.alert = True
            info.label(text="Не достаёт до модели: удлините стрелку", icon="ERROR")
        else:
            last = passes[-1]
            total = sum(p.thickness for p in passes)
            state = ("насквозь" if last.through else
                     "застрял, тыл отколется" if last.scab else "застрял внутри")
            info.label(text="%s из %s: %s" % (
                _length(sum(p.depth for p in passes)), _length(total), state), icon="INFO")
            if hit.caliber_auto and "calibre" in _TRACE_CACHE:
                info.label(text="калибр по объекту: %s" % _length(_TRACE_CACHE["calibre"]))

        sub = _card(box, "Сфера отвала", icon="MESH_UVSPHERE")
        row = sub.row(align=True)
        if _in_scene(hit.zone):
            row.prop(hit, "zone_radius")
        else:
            row.label(text="Зоны нет: разносит по физике")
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
        row.operator("object.slicer_recut", text="Пересчитать удары — есть изменения" if pending
                     else "Пересчитать удары", icon_value=IC.id("recut"))


class VIEW3D_PT_slicer_draw(_Section, bpy.types.Panel):
    """The two drawing tools, apart from the fracture so they read as their own thing."""
    bl_label = "Рисовать разрез"
    bl_idname = "VIEW3D_PT_slicer_draw"
    flag = "draw"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        box = _card(layout, "Нож", icon_value=IC.id("draw_line"))
        col = box.column(align=True)
        col.scale_y = 1.4
        op = col.operator("view3d.slicer_draw_cut", text="Ровный разрез",
                          icon_value=IC.id("draw_line"))
        op.ragged = False
        op = col.operator("view3d.slicer_draw_cut", text="Рваный разрез",
                          icon_value=IC.id("draw_ragged"))
        op.ragged = True
        _hint(box, "Режет вглубь так, как видит камера", icon="VIEW_CAMERA")
        box = _card(layout, "Рваный разрез", icon_value=IC.id("draw_ragged"))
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
    bl_label = "Вырезать формой"
    bl_idname = "VIEW3D_PT_slicer_shape"
    flag = "shape"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        obj = context.object
        box = _card(layout, "Резак", icon="MOD_BOOLEAN")
        if obj is not None and obj.type == "MESH" and not _is_marker(obj):
            flagged = obj.slicer_shape_cutter
            box.prop(obj, "slicer_shape_cutter", toggle=True, icon="MOD_BOOLEAN",
                     text=("«%s» — резак" if flagged else "Сделать «%s» резаком") % obj.name)
            if flagged and not _is_closed(obj):
                warn = box.column()
                warn.alert = True
                warn.label(text="Резак не закрыт: нужна закрытая геометрия", icon="ERROR")
        n = len(_shape_cutters(context))
        _hint(box, "Видимых резаков: %d" % n if n else "Резаков нет: отметьте закрытый меш",
              "Резак — только закрытая геометрия", icon="INFO")
        box = _card(layout, "Вырез", icon="SELECT_SUBTRACT")
        col = box.column(align=True)
        col.scale_y = 1.4
        col.alert = n > 0
        col.operator("object.slicer_shape_cut", icon="SELECT_SUBTRACT",
                     text="Вырезать формой (резаков: %d)" % n if n else "Вырезать формой")
        col = box.column(align=True)
        col.prop(s, "shape_keep_plug", toggle=True, icon="MESH_CUBE")
        col.prop(s, "shape_hide_cutter", toggle=True, icon="HIDE_ON")
        _hint(box, "Стенки — по материалу сверху")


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
        print("DESTROYER 4500: старое упрощение сколов заменено на %d кусках" % done)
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
    bl_label = "Применить рельеф"
    bl_description = ("Оставить рельеф сколов таким, как сейчас: развёртка сдвинутых сколов "
                      "делается заново и раскладывается в квадрат сколов. Кнопка горит красным, "
                      "пока рельеф не применён. Новый разрез этих кусков применяет его сам")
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
        self.report({"INFO"}, "Рельеф применён: %d кусков, %.1f с" % (n, time.time() - t0))
        return {"FINISHED"}


class OBJECT_OT_slicer_relief_reroll(bpy.types.Operator):
    bl_idname = "object.slicer_relief_reroll"
    bl_label = "Другой рельеф"
    bl_description = "Другой рисунок рельефа: новое случайное число, куски те же"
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
    bl_label = "Применить упрощение"
    bl_description = ("Оставить сколы выбранных кусков такими, как сейчас, и выбросить их полные "
                      "версии. Кнопка горит красным, пока у выбранных кусков упрощение не "
                      "запечено. Наружная поверхность не менялась; сколы соседних кусков "
                      "прорежены каждый сам по себе")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(o.get(LOD.DENSE) is not None for o in _selected_pieces(context))

    def execute(self, context):
        done = _bake_lod(_selected_pieces(context))
        self.report({"INFO"}, "Упрощение запечено в %d кусков" % done)
        return {"FINISHED"}


class VIEW3D_PT_slicer_more(_Section, bpy.types.Panel):
    bl_label = "Тонкая настройка"
    bl_idname = "VIEW3D_PT_slicer_more"
    bl_options = {"DEFAULT_CLOSED"}
    flag = "more"

    def draw(self, context):
        layout = self.layout
        s = context.scene.slicer
        box = _card(layout, "Развёртка сколов", icon="UV")
        col = box.column(align=True)
        col.prop(s, "uv_tile", icon="UV")
        col.prop(s, "uv_method", icon="UV_DATA")
        col.prop(s, "uv_margin_px")
        box = _card(layout, "Материал и тени", icon="MATERIAL")
        col = box.column(align=True)
        col.prop(s, "inside_material", icon="MATERIAL")
        col.prop(s, "flat_shading", toggle=True, icon="SHADING_SOLID")
        box = _card(layout, "Геометрия", icon="MESH_DATA")
        col = box.column(align=True)
        col.prop(s, "shell_thickness")
        col.prop(s, "simplify_cuts", toggle=True, icon="MOD_DECIM")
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
        name="Сколы: полигонов", default=1.0, min=0.02, max=1.0, subtype="FACTOR",
        update=_on_piece_lod,
        description="Живое упрощение граней сколов у выбранных кусков (1 - как есть), у "
                    "каждого куска своё значение. Края островов, оболочка и её UV не "
                    "трогаются, острова остаются на месте в квадрате сколов. «Применить» "
                    "запекает результат")
    bpy.types.Object.slicer_shape_cutter = BoolProperty(
        name="Резак-форма", default=False, update=_on_cutter_flag,
        description="ТОЛЬКО ЗАКРЫТАЯ ГЕОМЕТРИЯ: замкнутый меш без дыр, все стенки на месте "
                    "(плоскость или открытая оболочка не режут - дайте толщину экструзией "
                    "или Solidify).\nЭтот меш становится резаком: «Вырезать формой» вырежет "
                    "его форму в модели, в которую он воткнут, со сколом выбранного материала. "
                    "Резак показывается каркасом и не рендерится")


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
