# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the pieces go: seed points inside the model.

One seed = one piece (a cell that crosses a gap can still split into more). The
pattern of the seeds is most of what makes glass read as glass and wood as wood,
so each material picks one:

UNIFORM  - even chunks (blue noise). Stone, snow, concrete.
IMPACT   - the same, but crowded around the point of impact: small debris
           there, big chunks far away.
RADIAL   - rings and spokes around the impact: the spider-web of broken glass.
GRAIN    - even chunks in a space squashed along the grain, so the cells come
           out long along the fibres: splinters.

Seeds are always kept apart by a fraction of the local spacing. Two seeds that
nearly coincide make a sliver cell, and a nearly regular layout makes vertices
where eight cells meet - both are what break a Voronoi complex.
"""

import math
import random

import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

_DIRS = (Vector((0.5773, 0.5774, 0.5773)), Vector((-0.2673, 0.8018, -0.5345)),
         Vector((0.8321, -0.4438, 0.3328)))


class Volume:
    """Inside test for the model.

    Closed parts: ray parity along three directions, majority vote - exact for
    a watertight mesh. Open parts: the side of the nearest face, which is the
    best an open surface allows.
    """

    def __init__(self, closed_parts, open_parts, diag):
        """Parts are (verts, triangles, lo, hi); verts may be shared by all
        parts - only the triangles say which vertices a part uses."""
        self.eps = 1e-6 * diag
        self.far = 4.0 * diag
        self.closed = [(BVHTree.FromPolygons(v, tris, all_triangles=True), lo, hi)
                       for v, tris, lo, hi in closed_parts]
        self.open = [(BVHTree.FromPolygons(v, tris, all_triangles=True), lo, hi)
                     for v, tris, lo, hi in open_parts]

    def _parity(self, bvh, x, d):
        count = 0
        o = x
        travelled = 0.0
        for _ in range(64):
            hit, _n, _i, dist = bvh.ray_cast(o, d, self.far - travelled)
            if hit is None:
                break
            count += 1
            travelled += dist + self.eps
            o = hit + d * self.eps
        return count & 1

    def inside(self, x):
        for bvh, lo, hi in self.closed:
            if (x[0] < lo[0] or x[0] > hi[0] or x[1] < lo[1] or x[1] > hi[1]
                    or x[2] < lo[2] or x[2] > hi[2]):
                continue
            # majority of three rays; the third is only cast when the first
            # two disagree, which is rare away from edges
            v1 = self._parity(bvh, x, _DIRS[0])
            v2 = self._parity(bvh, x, _DIRS[1])
            if v1 == v2:
                if v1:
                    return True
                continue
            if self._parity(bvh, x, _DIRS[2]):
                return True
        for bvh, lo, hi in self.open:
            if (x[0] < lo[0] or x[0] > hi[0] or x[1] < lo[1] or x[1] > hi[1]
                    or x[2] < lo[2] or x[2] > hi[2]):
                continue
            loc, nor, _i, _d = bvh.find_nearest(x)
            if loc is not None and (x - loc).dot(nor) < 0.0:
                return True
        return False

    def nearest(self, x):
        """Closest point on any part's surface."""
        best = None
        for bvh, _lo, _hi in self.closed + self.open:
            loc, _n, _i, d = bvh.find_nearest(x)
            if loc is not None and (best is None or d < best[0]):
                best = (d, loc)
        return best[1] if best else None


def _bounds(verts):
    lo = Vector([min(v[i] for v in verts) for i in range(3)])
    hi = Vector([max(v[i] for v in verts) for i in range(3)])
    return lo, hi


def candidates(volume, lo, hi, count, rng, max_tries=None):
    """Up to `count` random points inside the model. Also returns the fraction
    of the box that is inside, i.e. an estimate of the model's volume."""
    out = []
    tries = 0
    max_tries = max_tries or count * 40
    size = hi - lo
    while len(out) < count and tries < max_tries:
        p = Vector((lo.x + rng.random() * size.x, lo.y + rng.random() * size.y,
                    lo.z + rng.random() * size.z))
        tries += 1
        if volume.inside(p):
            out.append(p)
    frac = len(out) / float(max(tries, 1))
    return out, frac


def _to_np(pts):
    return np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float64)


def farthest_points(C, n, rng, metric=None, weight=None):
    """Indices of n well-spread points of C (N x 3), blue-noise style.

    metric: 3x3 numpy array, distances are measured after applying it.
    weight: per-candidate density boost (>= 1); higher = seeds crowd there.
    """
    X = C @ metric.T if metric is not None else C
    N = len(X)
    w = weight if weight is not None else np.ones(N)
    first = int(np.argmax(w)) if weight is not None else rng.randrange(N)
    chosen = [first]
    d = np.linalg.norm(X - X[first], axis=1)
    for _ in range(1, min(n, N)):
        k = int(np.argmax(d * w))
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(X - X[k], axis=1))
    return chosen


def _darts(X, n, rng, rmin):
    """Indices of n candidates thrown at random, none closer than its rmin
    to another. Even seeds make cells alike - round, blunt, one size; random
    ones make long and short pieces with sharp corners, like a real break."""
    order = list(range(len(X)))
    rng.shuffle(order)
    picked = []
    P = np.empty((0, 3))
    for k in order:
        if len(picked) >= n:
            break
        if len(picked) and np.min(np.linalg.norm(P - X[k], axis=1)) < rmin[k]:
            continue
        picked.append(k)
        P = np.vstack([P, X[k]])
    if picked and len(picked) < n:
        d = np.full(len(X), np.inf)
        for k in picked:
            d = np.minimum(d, np.linalg.norm(X - X[k], axis=1))
        while len(picked) < min(n, len(X)):
            k = int(np.argmax(d))
            picked.append(k)
            d = np.minimum(d, np.linalg.norm(X - X[k], axis=1))
    return picked


def uniform(C, n, rng, spacing, variation, metric=None, weight=None, chaos=0.0):
    """UNIFORM / IMPACT / GRAIN seeds from candidate points C (N x 3).

    variation 0..1: 0 = even chunks; 1 = mixed big chunks and small ones.
    chaos 0..1: 0 = seeds spread as evenly as possible (blunt, alike
    pieces); 1 = thrown at random with only a small gap (sharp, varied).
    Returns a list of Vector.
    """
    N = len(C)
    X = C @ metric.T if metric is not None else C
    w = weight if weight is not None else np.ones(N)
    # local spacing: crowded regions get proportionally tighter spacing
    local = spacing / np.cbrt(w)

    n_sat = int(round(n * 0.35 * variation * variation))
    n_main = max(2, n - n_sat)
    if chaos > 0.0:
        chosen = _darts(X, n_main, rng, local * (0.9 - 0.58 * min(1.0, chaos)))
    else:
        chosen = farthest_points(C, n_main, rng, metric, weight)

    placed = []

    def free(k, r_min):
        if not placed:
            return True
        P = X[placed]
        return float(np.min(np.linalg.norm(P - X[k], axis=1))) >= r_min

    # jitter each seed to a random nearby candidate, never onto a neighbour
    for k in chosen:
        r_j = variation * 0.45 * local[k]
        r_min = 0.22 * local[k]
        best = k
        if r_j > 0.0:
            dist = np.linalg.norm(X - X[k], axis=1)
            near = np.nonzero(dist <= r_j)[0]
            order = list(near)
            rng.shuffle(order)
            for j in order[:24]:
                if free(j, r_min):
                    best = int(j)
                    break
        if free(best, r_min):
            placed.append(best)
        elif free(k, r_min * 0.5):
            placed.append(k)

    # satellites: small pieces wedged next to big ones
    tries = 0
    while n_sat > 0 and tries < n_sat * 40 and len(placed) < n:
        tries += 1
        host = placed[rng.randrange(len(placed))]
        r_lo, r_hi = 0.28 * local[host], 0.55 * local[host]
        dist = np.linalg.norm(X - X[host], axis=1)
        ring = np.nonzero((dist >= r_lo) & (dist <= r_hi))[0]
        if len(ring) == 0:
            continue
        j = int(ring[rng.randrange(len(ring))])
        if free(j, 0.22 * local[j]):
            placed.append(j)
            n_sat -= 1
    return [Vector(C[k]) for k in placed]


def impact_weight(C, impact, radius, focus):
    """Density boost around the impact point: up to 1 + 9*focus times denser."""
    d = np.linalg.norm(C - np.array(impact), axis=1)
    return 1.0 + 9.0 * focus * np.exp(-(d / radius) ** 2)


def grain_metric(axis, stretch):
    """Squash the grain direction by `stretch`: cells come out that much longer."""
    a = np.array(axis, dtype=np.float64)
    a /= np.linalg.norm(a)
    return np.eye(3) - (1.0 - 1.0 / stretch) * np.outer(a, a)


def radial(C, n, center, axis, rng, variation):
    """Spider-web seeds: rings and spokes around the impact.

    Chosen from C, the points known to be inside the model, so every seed
    lands in material: for each (ring, spoke) slot the nearest inside point is
    taken, and a slot the shape does not reach is simply empty. Rings crowd
    towards the centre, which is what makes the tiny shards at the impact and
    the long ones at the rim. A thin object (a pane) gets a flat web; a bulky
    one gets the web at every depth.
    """
    a = np.array(axis, dtype=np.float64)
    a /= np.linalg.norm(a)
    ref = np.array((0.0, 0.0, 1.0)) if abs(a[2]) < 0.9 else np.array((1.0, 0.0, 0.0))
    u = np.cross(a, ref)
    u /= np.linalg.norm(u)
    w = np.cross(a, u)
    c0 = np.array(center, dtype=np.float64)
    D = C - c0
    along = D @ a
    plane = D - np.outer(along, a)
    r = np.linalg.norm(plane, axis=1)
    phi = np.arctan2(plane @ w, plane @ u)
    rmax = float(r.max()) if len(r) else 1.0
    thin = float(np.std(along)) < 0.12 * rmax
    a_lo, a_hi = float(along.min()), float(along.max())
    jit = 0.1 + 0.3 * variation

    # Spokes stay aligned from ring to ring on purpose. Two seeds at the same
    # radius are split by a plane through the impact point, so aligned spokes
    # give continuous radial cracks, and seeds along one spoke are split by
    # concentric ones: the spider web falls out of the Voronoi diagram itself.
    spin = [rng.uniform(-1.0, 1.0) for _ in range(64)]

    def layout(count):
        # many spokes, few rings: long thin wedges, as glass really breaks;
        # uneven gaps between the spokes so the web is not a dartboard
        spokes = max(10, min(36, int(round(math.sqrt(count * 10.0)))))
        # outer rings carry about 1.7 seeds per spoke (the branches below)
        rings = max(1, int(math.ceil((count * 1.05 - spokes) / (1.7 * spokes))) + 1)
        gaps = [rng.uniform(0.45, 1.55) for _ in range(spokes)]
        base = np.cumsum([0.0] + gaps[:-1]) / sum(gaps) * spokes
        # no seed at the impact itself: the first ring's wedges meet there in
        # a star. The rings stay inside 0.7 of the reach, so the outermost
        # shards run on as long wedges to the edge instead of closing into
        # blocks
        picked = []
        taken = set()
        # rings measured along each spoke from how far the material reaches
        # that way, so a rectangle gets long edge shards on every side
        reach = []
        for j in range(spokes):
            th0 = 2.0 * math.pi * base[j] / spokes
            sec = np.abs((phi - th0 + math.pi) % (2.0 * math.pi) - math.pi) < math.pi / spokes
            reach.append(float(r[sec].max()) if sec.any() else rmax)
        prev = 0.0
        for k in range(rings):
            fk = 0.7 * ((k + 1.0) / rings) ** 1.6
            df = max(fk - prev, 1e-9) * 0.5
            prev = fk
            # past the first ring a crack forks: a seed half way to the next
            # spoke (7 times in 10) halves the shards - long thin wedges
            for j, h in [(j, h) for j in range(spokes) for h in (0.0, 0.5)
                         if h == 0.0 or (k > 0 and rng.random() < 0.7)]:
                rk = reach[j] * fk
                dr = max(reach[j] * df, 1e-9)
                nxt = base[j + 1] if j + 1 < spokes else spokes
                th = 2.0 * math.pi * (base[j] + h * (nxt - base[j]) + spin[j % 64] * jit * 0.15
                                      + rng.uniform(-jit, jit) * 0.12) / spokes
                rr = rk * (1.0 + rng.uniform(-jit, jit) * 0.35)
                ds = max(2.0 * math.pi * rr / spokes * (0.25 if h else 0.5), 1e-9)
                dphi = np.abs((phi - th + math.pi) % (2.0 * math.pi) - math.pi)
                score = ((r - rr) / dr) ** 2 + (dphi * rr / ds) ** 2
                if not thin:
                    ta = rng.uniform(a_lo, a_hi)
                    score = score + ((along - ta) / max(0.35 * (a_hi - a_lo), 1e-9)) ** 2
                best = int(np.argmin(score))
                if score[best] > 4.0 or best in taken:
                    continue
                taken.add(best)
                picked.append(best)
        return picked

    want = n
    picked = layout(want)
    for _ in range(3):
        if len(picked) >= 0.85 * n:
            break
        want = int(want * n / max(len(picked), 1)) + 1
        picked = layout(want)
    return [Vector(C[k]) for k in picked]


def _mid_along(volume, base, a, span):
    """Midpoint of the first stretch of the model met along the line.

    Ray casts, not sampling: a pane of glass is far thinner than any sane
    sampling step, and stepping along the line would jump straight over it.
    """
    start = base - a * (span * 0.5)
    best = None
    for bvh, _lo, _hi in volume.closed + volume.open:
        hit, _n, _i, d1 = bvh.ray_cast(start, a, span)
        if hit is None:
            continue
        hit2, _n2, _i2, d2 = bvh.ray_cast(hit + a * volume.eps, a, span)
        if hit2 is None:
            continue
        if best is None or d1 < best[0]:
            best = (d1, (hit + hit2) * 0.5)
    if best is None:
        return None
    mid = best[1]
    return mid if volume.inside(mid) else None
