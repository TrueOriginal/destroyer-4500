# SPDX-License-Identifier: GPL-3.0-or-later
"""The warp field that bends flat Voronoi cuts into organic ones.

Every cutting surface is displaced by ONE smooth vector field D(x) = x + A*V(x).
Because every cell is warped by the same D, two neighbours that shared a flat
face still share it after the warp - the pieces keep mating exactly - and the
three faces that met along a Voronoi edge still meet along one curve.

That only holds while D is one-to-one. If the field is too steep for its
amplitude it folds space, the warped cells overlap, and the boolean produces
shards that intersect each other. So the amplitude is not a free number: it is
derived from the field's own steepness, measured here, so that the Jacobian of
D stays invertible. "Roughness 100%" means "as rough as this field can be
without folding", for every style and at every scale.
"""

import math
import random

from mathutils import Matrix, Vector, noise

# Largest stretch A * |dV/dx| allowed. Below 1 the map cannot fold; the margin
# covers the directions the sampler below did not happen to probe.
FOLD_LIMIT = 0.72

_OFFSETS = (Vector((0.0, 0.0, 0.0)), Vector((31.416, -17.7, 5.3)),
            Vector((-11.3, 47.1, 23.9)))
_OCT_SHIFT = Vector((19.19, 7.77, -3.33))


class Warp:
    """A fold-free vector warp.

    style      - one of STYLE_SHAPES keys (how the relief looks)
    wavelength - size of one bump, in the working space's units
    roughness  - 0..1, fraction of the steepest fold-free amplitude
    seed       - picks a different but repeatable field
    grain      - unit Vector or None; stretches the field along it (wood)
    """

    def __init__(self, style, wavelength, roughness, seed, grain=None):
        shape = STYLE_SHAPES[style]
        self.octaves = shape["octaves"]
        self.gain = shape["gain"]
        self.lacunarity = shape["lacunarity"]
        self.basis = shape["basis"]
        self.ridged = shape["ridged"]
        self.fibre = style == "FIBRE" and grain is not None
        self.wavelength = max(float(wavelength), 1e-9)
        rng = random.Random(seed * 7919 + 17)
        self.offset = Vector((rng.uniform(-500, 500) for _ in range(3)))

        # world -> noise space. Anisotropy: along the grain the field varies
        # slowly (long fibres), across it quickly.
        stretch = shape["grain_stretch"] if grain is not None else 1.0
        self.frame = _frame_from(grain) if grain is not None else Matrix.Identity(3)
        # Wood is an axial shear h(across fibres), not rolling 3D noise.
        # Sliding a fibre along itself leaves longitudinal split planes
        # straight but pulls cross-grain breaks into pointed splinters.
        s = Matrix.Diagonal((0.0 if self.fibre else 1.0 / stretch, 1.0, 1.0))
        self.to_noise = (s @ self.frame) * (1.0 / self.wavelength)
        # displacement weights in the grain frame (x = along grain)
        w = shape["disp_weights"] if grain is not None else (1.0, 1.0, 1.0)
        self.disp = self.frame.transposed() @ Matrix.Diagonal(w)

        self.amplitude = 0.0
        if roughness > 0.0:
            self.amplitude = roughness * self.max_amplitude()

    # ------------------------------------------------------------ field
    def _scalar(self, p):
        total = 0.0
        amp = 1.0
        q = p
        for k in range(self.octaves):
            n = noise.noise(q, noise_basis=self.basis)
            if self.ridged:
                n = 1.0 - 2.0 * abs(n)
            total += amp * n
            amp *= self.gain
            q = q * self.lacunarity + _OCT_SHIFT
        return total

    def _vec(self, p):
        if self.fibre:
            total, amp = 0.0, 1.0
            y, z = p.y, p.z
            for _ in range(self.octaves):
                total += amp * _fibre_height(y, z)
                amp *= self.gain
                y, z = y * self.lacunarity + 19.19, z * self.lacunarity - 3.33
            return Vector((total, 0.0, 0.0))
        return Vector((self._scalar(p + _OFFSETS[0]),
                       self._scalar(p + _OFFSETS[1]),
                       self._scalar(p + _OFFSETS[2])))

    def displacement(self, x, amplitude=None):
        a = self.amplitude if amplitude is None else amplitude
        if a == 0.0:
            return Vector((0.0, 0.0, 0.0))
        if self.fibre:
            # Double scalar arithmetic keeps the piecewise-linear knots exact:
            # adding a large float32 noise offset used to round tiny teeth.
            y = sum(float(self.to_noise[1][i]) * float(x[i]) for i in range(3)) + self.offset.y
            z = sum(float(self.to_noise[2][i]) * float(x[i]) for i in range(3)) + self.offset.z
            total, weight = 0.0, 1.0
            for _ in range(self.octaves):
                total += weight * _fibre_height(y, z)
                weight *= self.gain
                y, z = y * self.lacunarity + 19.19, z * self.lacunarity - 3.33
            return Vector(tuple(float(self.frame[0][i]) * total * a for i in range(3)))
        p = self.to_noise @ x + self.offset
        return self.disp @ self._vec(p) * a

    def __call__(self, x):
        if self.amplitude == 0.0:
            return x.copy()
        return x + self.displacement(x)

    # ----------------------------------------------------- calibration
    def max_amplitude(self, samples=500):
        """Largest amplitude whose warp still cannot fold.

        Estimates max |J| of the unit-amplitude displacement by central
        differences at random points (deterministic), spectral norm by power
        iteration. Returns FOLD_LIMIT / max|J|.
        """
        if self.fibre:
            # x' = x + h(y,z), y' = y, z' = z: determinant is exactly 1,
            # regardless of the tooth's slope. No lateral waves or folds.
            return 2.2 * self.wavelength
        rng = random.Random(4242)
        h = self.wavelength * 1e-3
        worst = 1e-9
        for _ in range(samples):
            x = Vector((rng.uniform(-50, 50) for _ in range(3))) * self.wavelength
            cols = []
            for axis in range(3):
                e = Vector((0.0, 0.0, 0.0))
                e[axis] = h
                d = (self.displacement(x + e, 1.0) - self.displacement(x - e, 1.0)) / (2 * h)
                cols.append(d)
            J = Matrix((cols[0], cols[1], cols[2])).transposed()
            worst = max(worst, _spectral_norm(J))
        return FOLD_LIMIT / (worst * 1.1)


class Relief:
    """Fine relief: a height field on each flat Voronoi face, along its normal.

    The warp above has to stay one-to-one, which caps its slopes - enough for
    rolling curvature, not for the grain of broken stone or the teeth of torn
    wood. A height field over a plane cannot fold whatever its slope, and a
    shared face is literally the same vertices for both neighbours, so they
    still mate. It fades to zero towards the face's rim, where the face meets
    the other faces of the same cell, so a bump can never cross into them.
    """

    def __init__(self, style, wavelength, amplitude, seed, grain=None):
        shape = STYLE_SHAPES[style].get("face")
        self.shape = shape
        self.amplitude = amplitude if shape else 0.0
        if not shape or amplitude <= 0.0:
            self.amplitude = 0.0
            return
        self.wavelength = wavelength * shape["scale"]
        rng = random.Random(seed * 104729 + 3)
        self.offset = Vector((rng.uniform(-500, 500) for _ in range(3)))
        stretch = shape.get("grain_stretch", 1.0) if grain is not None else 1.0
        frame = _frame_from(grain) if grain is not None else Matrix.Identity(3)
        self.to_noise = (Matrix.Diagonal((1.0 / stretch, 1.0, 1.0)) @ frame) * (1.0 / self.wavelength)
        self.taper = 0.7 * self.wavelength

    def height(self, p, rim_distance):
        if self.amplitude == 0.0:
            return 0.0
        s = self.shape
        q = self.to_noise @ p + self.offset
        total, amp = 0.0, 1.0
        for _k in range(s["octaves"]):
            n = noise.noise(q, noise_basis=s["basis"])
            if s["ridged"] and _k == 0:
                n = 1.0 - 2.0 * abs(n)
            total += amp * n
            amp *= s["gain"]
            q = q * 2.2 + _OCT_SHIFT
        x = min(1.0, rim_distance / self.taper)
        return self.amplitude * total * (x * x * (3.0 - 2.0 * x))


def _spectral_norm(J):
    M = J.transposed() @ J
    v = Vector((0.577, 0.577, 0.577))
    lam = 0.0
    for _ in range(12):
        w = M @ v
        n = w.length
        if n < 1e-20:
            return 0.0
        v = w / n
        lam = n
    return math.sqrt(lam)


def _frame_from(axis):
    """Rotation whose first row is `axis`: world -> grain frame."""
    a = Vector(axis).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(a.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    b = a.cross(ref).normalized()
    c = a.cross(b).normalized()
    return Matrix((a, b, c))


def _fibre_height(y, z):
    """Faceted bundles of fibres: a continuous, piecewise-linear height field.

    Smooth noise makes rounded hills on the ends of a broken board. Linear
    triangles between repeatable bundle heights make actual sharp teeth.
    """
    iy, iz = math.floor(y), math.floor(z)
    fy, fz = y - iy, z - iz

    def height(i, j):
        h = ((i * 73856093) ^ (j * 19349663)) & 0xffffffff
        h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
        return (h ^ (h >> 16)) / 2147483647.5 - 1.0

    a, b = height(iy, iz), height(iy + 1, iz)
    c, d = height(iy, iz + 1), height(iy + 1, iz + 1)
    if fy + fz <= 1.0:
        return a + fy * (b - a) + fz * (c - a)
    return d + (1 - fy) * (c - d) + (1 - fz) * (b - d)


# How each material's cut surface is shaped. `disp_weights` only matters with a
# grain: x along the fibres, y/z across.
#
# `face`: the fine relief layer (Relief). amp is a fraction of the piece
# spacing at roughness 100%, scale is its wavelength relative to the warp's.
STYLE_SHAPES = {
    # soft rounded lumps
    "SOFT": dict(octaves=2, gain=0.45, lacunarity=2.1, basis="PERLIN_NEW",
                 ridged=False, grain_stretch=1.0, disp_weights=(1, 1, 1),
                 face=dict(amp=0.03, scale=0.55, octaves=2, gain=0.45,
                           basis="PERLIN_NEW", ridged=False)),
    # angular chunks: gentle bend plus sharp-crested grain on the faces
    "ROUGH": dict(octaves=2, gain=0.45, lacunarity=2.2, basis="PERLIN_NEW",
                  ridged=False, grain_stretch=1.0, disp_weights=(1, 1, 1),
                  face=dict(amp=0.10, scale=0.62, octaves=2, gain=0.5,
                            basis="PERLIN_NEW", ridged=True)),
    # shell-like smooth curvature (glass, ice, ceramic)
    "SHELL": dict(octaves=1, gain=0.5, lacunarity=2.0, basis="PERLIN_NEW",
                  ridged=False, grain_stretch=1.0, disp_weights=(1, 1, 1),
                  face=None),
    # torn metal: creased bends, fine sharp teeth along the tear
    "TEAR": dict(octaves=2, gain=0.5, lacunarity=2.3, basis="PERLIN_NEW",
                 ridged=True, grain_stretch=1.0, disp_weights=(1, 1, 1),
                 face=dict(amp=0.06, scale=0.35, octaves=2, gain=0.5,
                           basis="PERLIN_NEW", ridged=True)),
    # Straight fibres, jagged cross-grain ends, without swollen wavy sides.
    "FIBRE": dict(octaves=2, gain=0.35, lacunarity=2.3, basis="PERLIN_NEW",
                  ridged=False, grain_stretch=1.0, disp_weights=(1.0, 0.0, 0.0),
                  face=None),
}
