# SPDX-License-Identifier: GPL-3.0-or-later
"""Impacts as projectiles: where it went in, how deep, and whether through.

A marker is the projectile itself. An arrow (Empty, Single Arrow) flies
along its own +Z and its tip is where it stopped; any other object is read
as a rod along its longest axis, its inner end being the tip. Where the line
crosses the surface is the entry. A tip past the far side went through;
otherwise the projectile stopped inside, and the damage stops with it.

What breaks follows the local damage of a hard projectile in a brittle
target (concrete above all, see e.g. Li et al., "Local impact effects of
hard missiles on concrete targets", 2005):

  * a spall crater at the entry - a shallow cone, a few calibres wide, in
    flakes split by radial cracks;
  * the channel the projectile made, lined with crushed material;
  * radial cracks around the channel, reaching further for a harder blow;
  * on the far side either an exit crater (through, wider than the entry
    one), or - when the wall left behind the tip is thin - a scab: the back
    face spalls although the projectile stopped inside. The NDRC formula
    (Kennedy, 1976) says how thin is thin.

Materials keep the same anatomy with their own proportions: glass and
ceramic spall the far side much wider (the cone of a bullet hole in glass),
wood splinters, snow compacts and hardly cracks, metal tears into petals.
The 3D cursor plays no part in any of it.
"""
import math
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Vector

# per break style: crater radius / depth in calibres, exit crater against
# the entry one, radial cracks (fewest, most), their reach in calibres at
# strength 1, crushed lining, back-face scab factor (0 = never), channel
# radius in calibres (the crushed margin around the projectile itself)
MATERIAL = {
    "ROUGH": dict(crater=1.3, depth=0.6, exit=1.7, spokes=(5, 9), reach=10.0,
                  lining=True, scab=1.0, hole=0.6),
    "SHELL": dict(crater=1.0, depth=0.45, exit=2.3, spokes=(7, 12), reach=14.0,
                  lining=False, scab=1.25, hole=0.55),
    "SOFT": dict(crater=1.6, depth=0.8, exit=1.2, spokes=(3, 5), reach=5.0,
                 lining=True, scab=0.0, hole=0.7),
    "FIBRE": dict(crater=0.8, depth=0.4, exit=2.4, spokes=(4, 6), reach=8.0,
                  lining=False, scab=0.85, hole=0.55),
    "TEAR": dict(crater=0.0, depth=0.0, exit=0.0, spokes=(4, 7), reach=5.0,
                 lining=False, scab=0.0, hole=0.5),
}
AUTO_CALIBRE = 0.035        # projectile diameter without a rod to measure, of the model's size
DEBRIS = {"crater", "exit", "scab"}     # flake seeds; with eject the craters are carved instead
CHANNEL_FID = 1 << 25       # face ids of channel walls, clear of Voronoi and slab ids


@dataclass(frozen=True)
class Hit:
    """One projectile, snapshotted in world space when the cut starts."""
    uid: str
    origin: Vector              # tail
    direction: Vector           # unit, the way it flew
    length: float               # tail to tip
    strength: float = 1.0
    caliber: float = 0.0        # diameter; 0 = from the model's size
    seed: int = 0
    channel: bool = True        # cut the hole it made
    rod: bool = False           # a rod: whichever end is inside is the tip
    name: str = ""              # the marker's name, for messages
    focus: float = -1.0         # small debris vs big chunks for this hit; < 0 = the global one
    zone: tuple = None          # 16 floats: unit sphere -> world ellipsoid where pieces break off
    by_object: bool = False     # calibre measured from the projectile: cut its own shape

    @property
    def tip(self):
        return self.origin + self.direction * self.length


@dataclass
class Pass:
    """The stretch of one solid part a projectile went into (working space)."""
    entry: Vector
    n_in: Vector                # outward normal of the face it went in through
    end: Vector                 # its tip, or where it came out
    through: bool
    n_out: Vector               # outward normal of the far face
    back: Vector                # where the line leaves the part behind the tip
    depth: float                # entry -> end
    thickness: float            # entry -> far face, along the line
    scab: bool = False          # stopped inside, but the far face spalls


def hit_from_object(obj, uid, strength=1.0, caliber=0.0, seed=0, channel=True, focus=-1.0,
                    zone=None):
    """The projectile an object stands for: an arrow, or a rod. caliber 0
    measures it from the object (a rod's thickness)."""
    M = obj.matrix_world
    if obj.type == "EMPTY":
        axis = M.col[2].to_3d()
        length = axis.length * max(obj.empty_display_size, 1e-9)
        if axis.length < 1e-12:
            axis = Vector((0.0, 0.0, 1.0))
        return Hit(uid, M.translation.copy(), axis.normalized(), length,
                   strength, caliber, seed, channel, rod=False, name=obj.name, focus=focus,
                   zone=zone)
    corners = [Vector(c) for c in obj.bound_box]
    lo = Vector([min(c[i] for c in corners) for i in range(3)])
    hi = Vector([max(c[i] for c in corners) for i in range(3)])
    ext = hi - lo
    # the long side as it stands in the scene: a cube scaled into a rod is a
    # unit box in its own space, and its X won every time - the rod then
    # "flew" sideways and its channel ran along the surface
    k = max(range(3), key=lambda i: (M.col[i].to_3d() * ext[i]).length)
    mid = (lo + hi) * 0.5
    a, b = mid.copy(), mid.copy()
    a[k], b[k] = lo[k], hi[k]
    wa, wb = M @ a, M @ b
    by_object = caliber <= 0.0
    if by_object:
        widths = [(M.col[i].to_3d() * ext[i]).length for i in range(3) if i != k]
        caliber = sum(widths) / len(widths)
    span = wb - wa
    return Hit(uid, wa, span.normalized() if span.length > 1e-12 else Vector((0, 0, 1)),
               span.length, strength, caliber, seed, channel, rod=True, name=obj.name, focus=focus,
               zone=zone, by_object=by_object)


def scab_thickness(depth, calibre):
    """NDRC: the wall below which the back face spalls, for a projectile that
    went `depth` deep (Kennedy 1976, as cited by Li et al. 2005)."""
    r = depth / max(calibre, 1e-12)
    if r < 0.65:
        return calibre * max(0.0, 7.91 * r - 5.06 * r * r)
    return calibre * (2.12 + 1.36 * r)


def crossings(bvhs, O, D, far, eps):
    """(t, normal) of every crossing of the line O + tD with the surfaces."""
    out = []
    for bvh in bvhs:
        start = O - D * far
        p, travelled = start, 0.0
        for _ in range(512):
            loc, nor, _i, dist = bvh.ray_cast(p, D, 2.0 * far - travelled)
            if loc is None:
                break
            out.append(((loc - O).dot(D), nor.copy()))
            travelled += dist + eps
            p = loc + D * eps
    out.sort(key=lambda h: h[0])
    merged = []
    for t, n in out:
        if merged and t - merged[-1][0] < 4.0 * eps:
            continue            # an edge or a vertex met twice
        merged.append((t, n))
    return merged


def trace(bvhs, inside, O, D, L, far, eps, rod=False, style="ROUGH", calibre=1.0):
    """The passes of a projectile from O along D, its tip L further on.

    bvhs: surfaces of the solid; inside(point) -> bool. Lengths are in the
    same space as O. A rod with only its tail inside is turned round: its
    inner end is the tip."""
    if rod and inside(O) and not inside(O + D * L):
        return trace(bvhs, inside, O + D * L, -D, L, far, eps, False, style, calibre)
    hits = crossings(bvhs, O, D, far, eps)
    stretches = []
    for (ta, na), (tb, nb) in zip(hits, hits[1:]):
        if tb - ta > 2.0 * eps and inside(O + D * (0.5 * (ta + tb))):
            if stretches and abs(stretches[-1][2] - ta) < 4.0 * eps:
                stretches[-1] = (stretches[-1][0], stretches[-1][1], tb, nb)   # inner wall
            else:
                stretches.append((ta, na, tb, nb))
    passes = []
    scab_k = MATERIAL.get(style, MATERIAL["ROUGH"])["scab"]
    for ta, na, tb, nb in stretches:
        if tb <= 0.0:
            continue            # behind the tail
        if ta >= L:
            break               # the tip never got there
        n_in = na if na.dot(D) < 0.0 else -na
        n_out = nb if nb.dot(D) > 0.0 else -nb
        through = L >= tb - eps
        end_t = tb if through else L
        p = Pass(entry=O + D * ta, n_in=n_in.normalized(), end=O + D * end_t, through=through,
                 n_out=n_out.normalized(), back=O + D * tb, depth=end_t - ta, thickness=tb - ta)
        if not through and scab_k > 0.0:
            p.scab = p.thickness < scab_k * scab_thickness(p.depth, calibre)
        passes.append(p)
        if not through:
            break
    return passes


# --------------------------------------------------------------------------
# where the pieces go
# --------------------------------------------------------------------------

def _frame(axis, ref=None):
    a = Vector(axis).normalized()
    if ref is not None:
        u = Vector(ref) - a * Vector(ref).dot(a)
        if u.length > 1e-9:
            u.normalize()
            return a, u, a.cross(u)
    r = Vector((0, 0, 1)) if abs(a.z) < 0.9 else Vector((1, 0, 0))
    u = a.cross(r).normalized()
    return a, u, a.cross(u)


def _spokes(count, rng, chaos):
    """Uneven gaps between radial cracks: a star, not a dartboard."""
    gaps = [rng.uniform(1.0 - 0.45 * chaos, 1.0 + 0.45 * chaos) for _ in range(count)]
    total = sum(gaps)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    out, acc = [], 0.0
    for g in gaps:
        out.append(phase + 2.0 * math.pi * acc / total)
        acc += g
    return out


class Zones:
    """Seeds with what they stand for, in placement priority."""

    def __init__(self):
        self.points, self.tags = [], []

    def add(self, p, tag):
        self.points.append(Vector(p))
        self.tags.append(tag)


def _crater(z, S, a, ref, R, depth, r_hole, angles, rings, rng, jit, tag, flakes=True):
    """A spall cone at surface point S, opening out of the material along -a.

    Flake seeds sit half way between the surface and the cone; their
    mirrors across the cone and across the rim make the cone's facets and
    its rim - Voronoi bisectors exactly where the crater ends."""
    a, u, v = _frame(a, ref)
    R = max(R, r_hole * 1.6)
    span = max(R - r_hole, 1e-9)
    e = Vector((span, -depth)).normalized()          # along the cone, (rho, z)
    m = Vector((-e.y, e.x))                          # into the material
    if m.y < 0.0:
        m = -m
    fr = (0.5,) if rings == 1 else (0.36, 0.78)
    for i, f in enumerate(fr):
        for phi in angles:
            ph = phi + rng.uniform(-1.0, 1.0) * jit * 0.18
            rho = (r_hole + span * f) * (1.0 + rng.uniform(-1.0, 1.0) * jit * 0.12)
            zs = depth * max(0.0, 1.0 - (rho - r_hole) / span)
            if zs <= 1e-9:
                continue
            q = Vector((rho, 0.5 * zs))
            d = (q - Vector((R, 0.0))).dot(m)
            mirror = q - m * (2.0 * d)
            radial = u * math.cos(ph) + v * math.sin(ph)
            if flakes:
                z.add(S + radial * q.x + a * q.y, tag)
            if mirror.x > r_hole:
                z.add(S + radial * mirror.x + a * mirror.y, "below")
            if i == len(fr) - 1:
                z.add(S + radial * (2.0 * R - rho) + a * q.y, "rim")


def _lining(z, E, D, ref, z0, z1, r_hole, d, step, count, rng, jit):
    """Crushed material along the channel: small wedges, brick-laid."""
    a, u, v = _frame(D, ref)
    if z1 - z0 < 0.3 * step:
        return
    layers = max(1, int(round((z1 - z0) / step)))
    rho = r_hole + 0.75 * d
    for j in range(layers):
        t = z0 + (j + 0.5) * (z1 - z0) / layers
        shift = (0.5 if j % 2 else 0.0) * 2.0 * math.pi / count
        for k in range(count):
            ph = shift + 2.0 * math.pi * k / count + rng.uniform(-1.0, 1.0) * jit * 0.25
            z.add(E + a * t + (u * math.cos(ph) + v * math.sin(ph)) * rho, "lining")


def _sectors(z, E, D, ref, angles, rho0, reach, z_end, rng, jit, q=1.75):
    """Radial cracks around the channel: aligned spokes, rings growing out,
    pieces longer along the channel the further out they are."""
    a, u, v = _frame(D, ref)
    rho = rho0
    k = 0
    while rho <= reach * 1.0001 or k == 0:
        dz = max(0.9 * rho * (q - 1.0), 1e-9)
        layers = max(1, int(round(z_end / dz)))
        for j in range(layers):
            t = (j + 0.5) * z_end / layers
            for phi in angles:
                ph = phi + rng.uniform(-1.0, 1.0) * jit * 0.12
                r = rho * (1.0 + rng.uniform(-1.0, 1.0) * jit * 0.15)
                z.add(E + a * t + (u * math.cos(ph) + v * math.sin(ph)) * r, "sector")
        rho *= q
        k += 1


def plan(p, d, strength, style, size):
    """Sizes of the damage of one pass, in the pass's own space."""
    M = MATERIAL.get(style, MATERIAL["ROUGH"])
    f = 0.55 + 0.45 * max(0.0, strength)
    r_hole = 0.5 * d * M["hole"]
    R_c = d * M["crater"] * f
    h_c = d * M["depth"] * f
    if p.through:
        h_c = min(h_c, 0.45 * p.thickness)
    else:
        h_c = min(h_c, max(0.8 * p.depth, 0.6 * d))
    # radial cracks run about as far as the projectile went in: a shallow hit
    # in a big block cracks around the hole, not the whole block
    reach = min(d * M["reach"] * f, 0.9 * size, 1.5 * p.depth + 1.2 * R_c + 2.0 * d)
    out = dict(r_hole=r_hole, R_c=R_c, h_c=h_c, reach=reach)
    if p.through and M["exit"] > 0.0:
        out["R_x"] = R_c * M["exit"]
        out["h_x"] = min(h_c * M["exit"], 0.5 * p.thickness)
    elif p.scab:
        rest = max(p.thickness - p.depth, 0.2 * d)
        out["R_x"] = max(R_c * 1.3, 1.8 * rest + d)
        out["h_x"] = 0.95 * rest
    return out


def layout(passes, d, strength, style, n, rng, inside, chaos, variation, focus,
           candidates, size, metric=None, eject=True, intact=False, zone=None):
    """Seeds for a projectile's passes and the rest of the model.

    Returns (seeds, tags). The near zone takes most of the piece budget,
    the far field the rest; how much of each structure fits is found by
    trying a coarser and finer layout until the count is right. Debris the
    hit throws out (eject) is not counted: the piece count is what stays."""
    M = MATERIAL.get(style, MATERIAL["ROUGH"])
    jit = 0.35 + 0.65 * max(0.0, min(1.0, chaos))
    state = rng.getstate()
    C = np.asarray(candidates, dtype=np.float64)
    A = np.array([tuple(p.entry) for p in passes])
    B = np.array([tuple(p.end) for p in passes])
    plans = [plan(p, d, strength, style, size) for p in passes]
    zone_in = None
    if zone is not None:
        # the artist's sphere of breaking off: the structure fills it, the rest stays whole
        Zm, Zinv = zone
        zone_in = lambda q: (Zinv @ q).length <= 1.0
        zr = max(Zm.col[i].to_3d().length for i in range(3))
        for pl in plans:
            pl["reach"] = zr
        intact = True
    reach = max(pl["reach"] for pl in plans)

    # how much of the model is out of the damage's reach: that share of the
    # budget makes the big chunks away from the hit
    dist = np.full(len(C), np.inf)
    for a, b in zip(A, B):
        ab = b - a
        t = np.clip(((C - a) @ ab) / max(float(ab @ ab), 1e-24), 0.0, 1.0)
        dist = np.minimum(dist, np.linalg.norm(C - (a + t[:, None] * ab), axis=1))
    far_share = float((dist > reach).mean()) if len(C) else 0.0
    if zone_in is not None:
        far_share = float(np.mean([not zone_in(Vector(c)) for c in C])) if len(C) else 0.0
    n_far = int(round(n * far_share * (0.6 - 0.4 * max(0.0, min(1.0, focus)))))
    if far_share > 0.15 and n > 6:
        n_far = max(n_far, 1)
    n_near = max(2, n - n_far)
    if intact and far_share > 0.02:
        # stopped inside, no scab: past the damage the body stays ONE piece
        n_near = max(2, n - 1)

    def counted(tags):
        # with eject the craters are carved out and no flake seed is placed:
        # every seed is a piece that stays
        return len(tags)

    def build(level):
        rng.setstate(state)
        z = Zones()
        lo, hi = M["spokes"]
        count = max(3, int(round(lo + (hi - lo) * level)))
        # a crater of five facets reads as a box: its flakes fly away
        # anyway, so it keeps a rounder outline at any budget
        crater_count = max(count, 7)
        for p, pl in zip(passes, plans):
            D = (p.end - p.entry).normalized() if p.depth > 1e-9 else -p.n_in
            ref = Vector((1, 0, 0)) if abs(D.x) < 0.9 else Vector((0, 1, 0))
            angles = _spokes(count, rng, jit)
            crater_angles = _spokes(crater_count, rng, jit) if crater_count != count else angles
            rings = 2 if level > 0.55 else 1
            if M["crater"] > 0.0:
                _crater(z, p.entry, -p.n_in, ref, pl["R_c"], pl["h_c"], pl["r_hole"], crater_angles,
                        rings, rng, jit, "crater", flakes=not eject)
            if "R_x" in pl:
                S = p.end if p.through else p.back
                _crater(z, S, -p.n_out, ref, pl["R_x"], pl["h_x"], pl["r_hole"] if p.through else 0.0,
                        crater_angles, rings, rng, jit, "exit" if p.through else "scab",
                        flakes=not eject)
            if M["lining"]:
                z0 = pl["h_c"]
                z1 = p.depth - (pl.get("h_x", 0.0) if p.through else 0.0)
                step = d * (1.3 + 3.5 * (1.0 - level))
                _lining(z, p.entry, D, ref, z0, z1, pl["r_hole"], d, step,
                        4 if level < 0.5 else 5, rng, jit)
            if not p.through and M["crater"] > 0.0:
                z.add(p.end + D * (0.9 * d), "tip")
            rho0 = max(pl["R_c"] * 1.15, pl["r_hole"] + 2.4 * d)
            span = p.depth + (0.0 if p.through else 0.6 * rho0)
            sect_reach = rho0 + (pl["reach"] - rho0) * (0.35 + 0.65 * level)
            _sectors(z, p.entry, D, ref, angles, rho0, sect_reach, max(span, 0.5 * d),
                     rng, jit)
        # material only, never in the channel, never two seeds on one spot
        keep_p, keep_t = [], []
        gap = 0.16 * d
        for q, tag in zip(z.points, z.tags):
            if any(_near_channel(q, p, pl["r_hole"] * 1.08) for p, pl in zip(passes, plans)):
                continue
            if any((q - k).length < gap for k in keep_p):
                continue
            if zone_in is not None and not zone_in(q):
                continue
            if not inside(q):
                continue
            keep_p.append(q)
            keep_t.append(tag)
        return keep_p, keep_t

    lo_l, hi_l = 0.0, 1.0
    best = build(0.0)
    if counted(best[1]) < n_near:
        for _ in range(9):
            mid = 0.5 * (lo_l + hi_l)
            trial = build(mid)
            if counted(trial[1]) <= n_near:
                best, lo_l = trial, mid
            else:
                hi_l = mid
    seeds, tags = list(best[0]), list(best[1])
    if counted(tags) > n_near:
        # even the sparsest anatomy is too much: keep what matters most
        # few pieces: radial cracks first - two of them split the block in
        # two along the channel, the way a hit really cleaves it
        rank = {"sector": 0, "rim": 1, "below": 2, "lining": 3, "tip": 4,
                "crater": 5, "exit": 5, "scab": 5}
        kept = sorted(sorted(range(len(seeds)), key=lambda k: (rank.get(tags[k], 9), k))[:n_near])
        seeds = [seeds[k] for k in kept]
        tags = [tags[k] for k in kept]

    # the far field: evenly spread big chunks, kept clear of the damage
    n_far = max(0, n - counted(tags))
    if intact and far_share > 0.02:
        n_far = 12          # guards of the intact rest, cut as one union
        if zone_in is not None:
            # a shell of guards just outside the sphere: the whole piece's
            # border follows the sphere instead of wherever the guards fell
            Zm = zone[0]
            golden = math.pi * (3.0 - math.sqrt(5.0))
            for k in range(64):
                y = 1.0 - 2.0 * (k + 0.5) / 64
                r = math.sqrt(max(0.0, 1.0 - y * y))
                q = Zm @ (Vector((math.cos(golden * k) * r, y, math.sin(golden * k) * r)) * 1.12)
                if inside(q) and all((q - s).length > 0.16 * d for s in seeds):
                    seeds.append(q)
                    tags.append("far")
            C = np.array([c for c in C if not zone_in(Vector(c))]) if len(C) else C
    if n_far and len(C):
        X = C if metric is None else C @ np.asarray(metric).T
        S0 = np.array([tuple(s) for s in seeds]) if seeds else np.empty((0, 3))
        S0 = S0 if metric is None else S0 @ np.asarray(metric).T
        dmin = np.full(len(X), np.inf)
        for s in S0:
            dmin = np.minimum(dmin, np.linalg.norm(X - s, axis=1))
        rng.setstate(state)
        for _ in range(n_far):
            score = dmin * np.array([rng.uniform(1.0 - 0.3 * jit, 1.0) for _ in range(len(X))])
            k = int(np.argmax(score))
            if not np.isfinite(dmin[k]) and len(S0):
                break
            seeds.append(Vector(C[k]))
            tags.append("far")
            dmin = np.minimum(dmin, np.linalg.norm(X - X[k], axis=1))
    return seeds, tags


def _near_channel(q, p, radius):
    a, b = p.entry, p.end
    ab = b - a
    l2 = ab.length_squared
    t = 0.0 if l2 < 1e-24 else max(0.0, min(1.0, (q - a).dot(ab) / l2))
    return (q - (a + ab * t)).length < radius


# --------------------------------------------------------------------------
# the channel
# --------------------------------------------------------------------------

def channel_mesh(passes, d, radius, sides, margin, rng, uv_names, inside_mat, fid=CHANNEL_FID,
                 coarse=False):
    """Closed tube the projectile left: from just outside the first entry to
    its tip (a blunt cone, the nose) or out past the far face. Crushed walls
    are not round: the radius wanders a little from ring to ring - unless a
    vertex limit asks for the plainest tube (coarse)."""
    first, last = passes[0], passes[-1]
    D = (last.end - first.entry)
    if D.length < 1e-12:
        D = -first.n_in
    D.normalize()
    a, u, v = _frame(D)
    start = first.entry - D * margin
    length = (last.end - start).dot(D)
    if last.through:
        length += margin
        nose = 0.0
    else:
        nose = min(0.9 * d, 0.45 * max(length - margin, 1e-9))
    tube = max(length - nose, 1e-9)
    rings = 2 if coarse else max(2, int(math.ceil(tube / max(0.8 * d, 1e-9))) + 1)
    bm = bmesh.new()
    loops = []
    for i in range(rings):
        t = tube * i / (rings - 1)
        c = start + D * t
        wobble = 1.0 if coarse or i == 0 or (i == rings - 1 and last.through) else None
        ring = []
        for k in range(sides):
            ph = 2.0 * math.pi * k / sides
            r = radius * (wobble if wobble else 1.0 + rng.uniform(-0.12, 0.12))
            ring.append(bm.verts.new(c + (u * math.cos(ph) + v * math.sin(ph)) * r))
        loops.append(ring)
    faces = []
    for i in range(rings - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            f = bm.faces.new((loops[i][k], loops[i][k2], loops[i + 1][k2], loops[i + 1][k]))
            faces.append((f, k))
    cap0 = bm.faces.new(list(reversed(loops[0])))
    faces.append((cap0, 0))
    if nose > 0.0:
        apex = bm.verts.new(start + D * (tube + nose))
        for k in range(sides):
            k2 = (k + 1) % sides
            faces.append((bm.faces.new((loops[-1][k], loops[-1][k2], apex)), k))
    else:
        faces.append((bm.faces.new(loops[-1]), 0))
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("_slicer_channel")
    bm.to_mesh(me)
    bm.free()
    nf = len(me.polygons)
    sector = np.array([min(3, (k * 4) // max(sides, 1)) for _f, k in faces], dtype=np.int32)
    # bm.to_mesh keeps face order: one id per quarter of the tube, so the
    # walls unwrap in strips instead of one twisted island
    cut = me.attributes.new("slicer_cut", "BOOLEAN", "FACE")
    cut.data.foreach_set("value", np.ones(nf, dtype=bool))
    ids = me.attributes.new("slicer_fid", "INT", "FACE")
    ids.data.foreach_set("value", (fid + sector[:nf]).astype(np.int32))
    src = me.attributes.new("slicer_srcface", "INT", "FACE")
    src.data.foreach_set("value", np.full(nf, -1, dtype=np.int32))
    if inside_mat:
        me.polygons.foreach_set("material_index", np.full(nf, inside_mat, dtype=np.int32))
    for name in uv_names:
        me.uv_layers.new(name=name)
    me.update()
    return me


def _hull2d(points):
    pts = sorted(set((round(x, 9), round(y, 9)) for x, y in points))
    if len(pts) < 3:
        return pts

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def crater_mesh(S, a, R, depth, r_inner, sides, rng, uv_names, inside_mat, fid, coarse=False,
                section=None, axis=None):
    """Closed jagged cone of the material a crater throws out: its rim at the
    surface point S, its bottom `depth` in along a. Carved out of the volume
    like the channel, so the crater is exactly its physical size, never the
    size of whatever cells happened to surround it."""
    a, u, v = _frame(a)
    if section:
        # by the object: the crater flares out of the projectile's own outline
        pts = section
        if axis is not None and Vector(axis).length > 1e-12:
            # the hole a rod leaves in the surface: its cross-section (the run
            # along the rod dropped), slid along the rod onto the surface. The
            # whole rod projected onto the surface was its footprint laid flat
            D = Vector(axis).normalized()
            dn = D.dot(a)
            dn = math.copysign(max(abs(dn), 0.3), dn if dn != 0.0 else 1.0)
            pts = []
            for p in section:
                q = (p - S) - D * (p - S).dot(D)
                pts.append(S + q - D * (q.dot(a) / dn))
        hull = _hull2d([((p - S).dot(u), (p - S).dot(v)) for p in pts])
        if len(hull) >= 3:
            return _section_crater(S, a, u, v, hull, R, depth, rng, uv_names, inside_mat, fid,
                                   coarse)
    bm = bmesh.new()
    off = 0.2 * R + 1e-3
    # the bottom stays well wider than the channel, which then pierces it
    # cleanly: two nearly coincident walls are what a boolean cannot cut
    bottom = max(1.6 * r_inner, 0.14 * R)
    middle = max(r_inner + 0.5 * (R - r_inner), 1.5 * bottom)
    rings = ((-off, max(R * 1.05, 1.2 * middle), 0.12), (0.45 * depth, middle, 0.15),
             (depth, bottom, 0.1))
    if coarse:
        rings = (rings[0], rings[2])
    loops = []
    for t, radius, wob in rings:
        ring = []
        for k in range(sides):
            ph = 2.0 * math.pi * k / sides
            r = radius * (1.0 if coarse else 1.0 + rng.uniform(-wob, wob))
            ring.append(bm.verts.new(S + a * t + (u * math.cos(ph) + v * math.sin(ph)) * r))
        loops.append(ring)
    for i in range(len(loops) - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            bm.faces.new((loops[i][k], loops[i][k2], loops[i + 1][k2], loops[i + 1][k]))
    bm.faces.new(list(reversed(loops[0])))
    bm.faces.new(loops[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    # a jagged ring makes its quads non-planar: fix the diagonals before the
    # boolean picks its own on each side
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("_slicer_crater")
    bm.to_mesh(me)
    bm.free()
    nf = len(me.polygons)
    me.attributes.new("slicer_cut", "BOOLEAN", "FACE").data.foreach_set("value", np.ones(nf, dtype=bool))
    me.attributes.new("slicer_fid", "INT", "FACE").data.foreach_set(
        "value", np.full(nf, fid, dtype=np.int32))
    me.attributes.new("slicer_srcface", "INT", "FACE").data.foreach_set(
        "value", np.full(nf, -1, dtype=np.int32))
    if inside_mat:
        me.polygons.foreach_set("material_index", np.full(nf, inside_mat, dtype=np.int32))
    for name in uv_names:
        me.uv_layers.new(name=name)
    me.update()
    return me


def _section_crater(S, a, u, v, hull, R, depth, rng, uv_names, inside_mat, fid, coarse):
    """A crater as a widening copy of the projectile's outline: a square rod
    leaves a square funnel. The bottom is wider than the rod, which pierces it."""
    cx = sum(p[0] for p in hull) / len(hull)
    cy = sum(p[1] for p in hull) / len(hull)
    prof = [(x - cx, y - cy) for x, y in hull]
    rmax = max(max(math.hypot(x, y) for x, y in prof), 1e-9)
    top = max(R / rmax, 1.6)
    off = 0.2 * R + 1e-3
    rings = [(-off, top * 1.05, 0.06), (0.45 * depth, 0.5 * (top + 1.3), 0.08), (depth, 1.3, 0.0)]
    if coarse:
        rings = [rings[0], rings[2]]
    bm = bmesh.new()
    loops = []
    for t, scale, wob in rings:
        ring = []
        for x, y in prof:
            s = scale * (1.0 if coarse else 1.0 + rng.uniform(-wob, wob))
            ring.append(bm.verts.new(S + a * t + u * (cx + x * s) + v * (cy + y * s)))
        loops.append(ring)
    n = len(prof)
    for i in range(len(loops) - 1):
        for k in range(n):
            k2 = (k + 1) % n
            bm.faces.new((loops[i][k], loops[i][k2], loops[i + 1][k2], loops[i + 1][k]))
    bm.faces.new(list(reversed(loops[0])))
    bm.faces.new(loops[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("_slicer_crater")
    bm.to_mesh(me)
    bm.free()
    nf = len(me.polygons)
    me.attributes.new("slicer_cut", "BOOLEAN", "FACE").data.foreach_set("value", np.ones(nf, dtype=bool))
    me.attributes.new("slicer_fid", "INT", "FACE").data.foreach_set(
        "value", np.full(nf, fid, dtype=np.int32))
    me.attributes.new("slicer_srcface", "INT", "FACE").data.foreach_set(
        "value", np.full(nf, -1, dtype=np.int32))
    if inside_mat:
        me.polygons.foreach_set("material_index", np.full(nf, inside_mat, dtype=np.int32))
    for name in uv_names:
        me.uv_layers.new(name=name)
    me.update()
    return me
