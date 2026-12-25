# SPDX-License-Identifier: GPL-3.0-or-later
"""Materials: what a break in each of them looks like, as engine recipes.

A preset sets every slider the artist sees. The sliders stay live afterwards -
the preset is a starting point, not a lock. Everything is relative to the
model, so the same preset reads the same on a 5 cm cup and a 50 m wall.

The words under each slider (WORDS) are what the artist reads instead of a
number: the label changes as the slider moves.
"""

# pattern: UNIFORM / RADIAL / GRAIN      style: see warp.STYLE_SHAPES
PRESETS = {
    "SNOW": dict(
        label="Снег", icon="FREEZE",
        hint="Мягкие комья: пологие бугры на сколе, скруглённые края",
        pattern="UNIFORM", pieces=20, variation=0.45, focus=0.6,
        style="SOFT", roughness=0.75, bump_size=0.65, softness=0.45,
        detail="MEDIUM", grain_length=0.5, flat_shading=False, impact=False, crease=0.0,
        jag=0.45, chips=0.55, chip_size=0.45, chaos=0.25),
    "STONE": dict(
        label="Камень / бетон", icon="MESH_ICOSPHERE",
        hint="Угловатые глыбы, зернистый рваный скол, у места удара - крошка",
        pattern="UNIFORM", pieces=30, variation=0.65, focus=0.6,
        style="ROUGH", roughness=0.85, bump_size=0.35, softness=0.0,
        detail="MEDIUM", grain_length=0.5, flat_shading=False, impact=False,
        crease=0.7,
        jag=0.6, chips=0.65, chip_size=0.35, chaos=0.6),
    "GLASS": dict(
        label="Стекло", icon="MOD_WIREFRAME",
        hint="Паутина трещин от точки удара, гладкие плоские сколы, острые края",
        pattern="RADIAL", pieces=64, variation=0.35, focus=0.0,
        style="SHELL", roughness=0.0, bump_size=0.5, softness=0.0,
        detail="LOW", grain_length=0.5, flat_shading=True, impact=True, crease=0.0,
        jag=0.3, chips=0.7, chip_size=0.25, chaos=0.85),
    "METAL": dict(
        label="Металл", icon="MOD_SIMPLEDEFORM",
        hint="Рваные зубчатые края, у разрыва металл мнётся и загибается",
        pattern="UNIFORM", pieces=8, variation=0.6, focus=0.6,
        style="TEAR", roughness=0.6, bump_size=0.3, softness=0.0,
        detail="MEDIUM", grain_length=0.5, flat_shading=False, impact=True, crease=0.5,
        jag=0.8, chips=0.3, chip_size=0.3, chaos=0.9, crumple=0.6),
    "WOOD": dict(
        label="Дерево", icon="OUTLINER_OB_FORCE_FIELD",
        hint="Длинные щепки вдоль волокон, волокнистый зубчатый излом",
        pattern="GRAIN", pieces=16, variation=0.4, focus=0.5,
        style="FIBRE", roughness=0.85, bump_size=0.3, softness=0.0,
        detail="MEDIUM", grain_length=0.6, flat_shading=False, impact=False,
        crease=0.3,
        jag=0.7, chips=0.6, chip_size=0.35, chaos=0.75),
    "CERAMIC": dict(
        label="Керамика / фарфор", icon="MATSHADERBALL",
        hint="Черепки с чистыми, чуть изогнутыми сколами и острыми краями",
        pattern="UNIFORM", pieces=14, variation=0.6, focus=0.5,
        style="SHELL", roughness=0.18, bump_size=0.7, softness=0.0,
        detail="LOW", grain_length=0.5, flat_shading=False, impact=False, crease=0.0,
        jag=0.3, chips=0.45, chip_size=0.3, chaos=0.85),
}

ORDER = ["SNOW", "STONE", "GLASS", "METAL", "WOOD", "CERAMIC"]

# Slider value -> word shown on the slider. Thresholds are upper bounds.
WORDS = {
    "variation": ("Куски", [(0.15, "одинаковые"), (0.4, "похожие"),
                            (0.7, "разные"), (1.01, "очень разные")]),
    "roughness": ("Скол", [(0.05, "гладкий, плоский"), (0.3, "чуть волнистый"),
                           (0.6, "бугристый"), (0.85, "рваный"),
                           (1.01, "очень рваный")]),
    "bump_size": ("Бугры", [(0.25, "мелкие"), (0.5, "средние"),
                            (0.75, "крупные"), (1.01, "огромные")]),
    "softness": ("Края", [(0.05, "острые"), (0.35, "чуть сглажены"),
                          (0.7, "мягкие"), (1.01, "очень мягкие")]),
    "strength": ("Удар", [(0.4, "слабый"), (1.3, "средний"), (3.0, "сильный"),
                          (10.01, "сокрушительный")]),
    "focus": ("У удара", [(0.15, "как везде"), (0.45, "мельче"),
                          (0.75, "много мелочи"), (1.01, "в крошку")]),
    "grain_length": ("Щепки", [(0.3, "короткие"), (0.65, "длинные"),
                               (1.01, "очень длинные")]),
    "chaos": ("Форма", [(0.2, "ровные комья"), (0.5, "угловатые"), (0.8, "острые"),
                        (1.01, "колючие осколки")]),
    "jag": ("Трещина", [(0.05, "по линии"), (0.35, "чуть виляет"),
                        (0.7, "зигзагом"), (1.01, "рваная")]),
    "chips": ("Крошка", [(0.02, "нет"), (0.35, "редкая"), (0.7, "густая"),
                         (1.01, "сплошная")]),
    "chip_size": ("Осколки", [(0.3, "мелкие"), (0.65, "средние"), (1.01, "крупные")]),
    "crumple": ("Погнутость", [(0.02, "нет"), (0.35, "лёгкая"), (0.7, "заметная"),
                               (1.01, "сильная")]),
    # the live relief of break faces already cut
    "relief_depth": ("Глубина", [(0.01, "как разрезано"), (0.3, "лёгкая"), (0.65, "заметная"),
                                 (1.01, "глубокая")]),
    "relief_size": ("Размер", [(0.25, "мелкие бугры"), (0.5, "средние"), (0.75, "крупные"),
                               (1.01, "волны во весь скол")]),
    "relief_sharp": ("Острота", [(0.15, "плавно"), (0.45, "угловато"), (0.8, "острые гребни"),
                                 (1.01, "колюче")]),
    "relief_ripple": ("Рябь", [(0.05, "убрана"), (0.75, "слабее"), (1.25, "как разрезано"),
                               (2.01, "сильнее")]),
}


def word(prop, value):
    title, table = WORDS[prop]
    for limit, text in table:
        if value < limit:
            return "%s: %s" % (title, text)
    return "%s: %s" % (title, table[-1][1])
