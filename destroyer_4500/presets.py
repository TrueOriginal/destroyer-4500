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
        label='Snow', icon="FREEZE",
        hint='Soft clumps with gently undulating fracture faces and rounded edges',
        pattern="UNIFORM", pieces=20, variation=0.45, focus=0.6,
        style="SOFT", roughness=0.75, bump_size=0.65, softness=0.45,
        detail="MEDIUM", grain_length=0.5, flat_shading=False, impact=False, crease=0.0,
        jag=0.45, chips=0.55, chip_size=0.45, chaos=0.25),
    "STONE": dict(
        label='Stone / Concrete', icon="MESH_ICOSPHERE",
        hint='Angular blocks with rough, grainy fracture surfaces and small chips around impact',
        pattern="UNIFORM", pieces=30, variation=0.65, focus=0.6,
        style="ROUGH", roughness=0.85, bump_size=0.35, softness=0.0,
        detail="MEDIUM", grain_length=0.5, flat_shading=False, impact=False,
        crease=0.7,
        jag=0.6, chips=0.65, chip_size=0.35, chaos=0.6),
    "GLASS": dict(
        label='Glass', icon="MOD_WIREFRAME",
        hint='Spiderweb cracks, smooth flat fracture faces and sharp edges',
        pattern="RADIAL", pieces=64, variation=0.35, focus=0.0,
        style="SHELL", roughness=0.0, bump_size=0.5, softness=0.0,
        detail="LOW", grain_length=0.5, flat_shading=True, impact=True, crease=0.0,
        jag=0.3, chips=0.7, chip_size=0.25, chaos=0.85),
    "METAL": dict(
        label='Metal', icon="MOD_SIMPLEDEFORM",
        hint='Jagged torn edges, dented and bent near the fracture',
        pattern="UNIFORM", pieces=8, variation=0.6, focus=0.6,
        style="TEAR", roughness=0.6, bump_size=0.3, softness=0.0,
        detail="MEDIUM", grain_length=0.5, flat_shading=False, impact=True, crease=0.5,
        jag=0.8, chips=0.3, chip_size=0.3, chaos=0.9, crumple=0.6),
    "WOOD": dict(
        label='Wood', icon="OUTLINER_OB_FORCE_FIELD",
        hint='Long splinters along the grain with a fibrous, serrated fracture',
        pattern="GRAIN", pieces=16, variation=0.4, focus=0.5,
        style="FIBRE", roughness=0.85, bump_size=0.3, softness=0.0,
        detail="MEDIUM", grain_length=0.6, flat_shading=False, impact=False,
        crease=0.3,
        jag=0.7, chips=0.6, chip_size=0.35, chaos=0.75),
    "CERAMIC": dict(
        label='Ceramic / Porcelain', icon="MATSHADERBALL",
        hint='Shards with clean, slightly curved fracture faces and sharp edges',
        pattern="UNIFORM", pieces=14, variation=0.6, focus=0.5,
        style="SHELL", roughness=0.18, bump_size=0.7, softness=0.0,
        detail="LOW", grain_length=0.5, flat_shading=False, impact=False, crease=0.0,
        jag=0.3, chips=0.45, chip_size=0.3, chaos=0.85),
}

ORDER = ["SNOW", "STONE", "GLASS", "METAL", "WOOD", "CERAMIC"]

# Slider value -> word shown on the slider. Thresholds are upper bounds.
WORDS = {
    "variation": ('Pieces', [(0.15, 'equal'), (0.4, 'similar'),
                            (0.7, 'varied'), (1.01, 'highly varied')]),
    "roughness": ('Fracture', [(0.05, 'smooth, flat'), (0.3, 'slightly wavy'),
                           (0.6, 'bumpy'), (0.85, 'jagged'),
                           (1.01, 'very jagged')]),
    "bump_size": ('Bump size', [(0.25, 'small'), (0.5, 'medium'),
                            (0.75, 'large'), (1.01, 'huge')]),
    "softness": ('Edges', [(0.05, 'sharp'), (0.35, 'slightly rounded'),
                          (0.7, 'soft'), (1.01, 'very soft')]),
    "strength": ('Impact', [(0.4, 'weak'), (1.3, 'medium'), (3.0, 'strong'),
                          (10.01, 'extreme')]),
    "focus": ('Near impact', [(0.15, 'same as elsewhere'), (0.45, 'smaller'),
                          (0.75, 'many small pieces'), (1.01, 'fine debris')]),
    "grain_length": ('Splinters', [(0.3, 'short'), (0.65, 'long'),
                               (1.01, 'very long')]),
    "chaos": ('Shape', [(0.2, 'rounded clumps'), (0.5, 'angular'), (0.8, 'sharp'),
                        (1.01, 'spiky shards')]),
    "jag": ('Crack', [(0.05, 'straight'), (0.35, 'slightly uneven'),
                        (0.7, 'zigzag'), (1.01, 'jagged')]),
    "chips": ('Debris', [(0.02, 'none'), (0.35, 'sparse'), (0.7, 'dense'),
                         (1.01, 'continuous')]),
    "chip_size": ('Chips', [(0.3, 'small'), (0.65, 'medium'), (1.01, 'large')]),
    "crumple": ('Bending', [(0.02, 'none'), (0.35, 'slight'), (0.7, 'moderate'),
                               (1.01, 'strong')]),
    # the live relief of break faces already cut
    "relief_depth": ('Depth', [(0.01, 'as cut'), (0.3, 'slight'), (0.65, 'moderate'),
                                 (1.01, 'deep')]),
    "relief_size": ('Size', [(0.25, 'small bumps'), (0.5, 'medium'), (0.75, 'large'),
                               (1.01, 'broad waves')]),
    "relief_sharp": ('Sharpness', [(0.15, 'smooth'), (0.45, 'angular'), (0.8, 'sharp ridges'),
                                 (1.01, 'spiky')]),
    "relief_ripple": ('Fine relief', [(0.05, 'removed'), (0.75, 'reduced'), (1.25, 'as cut'),
                               (2.01, 'increased')]),
}


def word(prop, value):
    title, table = WORDS[prop]
    for limit, text in table:
        if value < limit:
            return "%s: %s" % (title, text)
    return "%s: %s" % (title, table[-1][1])
