"""Flat leaf outlines as triangle meshes (numpy only).

A leaf blade is built from one or more *sectors*. A sector has a vein running down its middle and
a margin on each side of it. A simple or pinnately lobed leaf is one sector around the midrib; a
palmately lobed leaf (maple, plane) is a fan of sectors that share the points between the lobes.
Every triangle corner stores its position relative to the vein of its own sector, which is what
lets a shader draw midrib and side veins without any image texture.

Lengths are in units of the blade length: the blade runs from (0, 0) at the stalk to (0, 1) at the
tip, with x to the side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Margin simplification tolerance (blade lengths), points along the vein, tooth limit, inner rows.
DETAIL = {
    "low": {"tolerance": 0.035, "axis": 3, "max_teeth": 0, "inner": False},
    "medium": {"tolerance": 0.014, "axis": 5, "max_teeth": 6, "inner": False},
    "high": {"tolerance": 0.0022, "axis": 14, "max_teeth": 99, "inner": True},
}


@dataclass
class FlatLeaf:
    """A flat blade. ``xy`` are vertices, ``tris`` counter-clockwise triangles seen from the upper side."""

    xy: np.ndarray      # (N, 2)
    tris: np.ndarray    # (M, 3)
    uv: np.ndarray      # (M, 3, 2) signed distance from the sector's vein, distance along that vein
    edge: np.ndarray    # (N,) 0 on a vein, 1 on the margin
    vein: np.ndarray    # (N,) distance from the nearest main vein, for folding
    area: float         # blade area for a blade of length 1

    @property
    def triangle_count(self) -> int:
        return len(self.tris)


def profile(t: np.ndarray, widest: float, base_point: float, tip_point: float, fullness: float = 2.0) -> np.ndarray:
    """Half-width along a simple blade, from 0 to 1 and back to 0.

    ``widest`` is where the blade is broadest (0 at the stalk, 1 at the tip). ``base_point`` and
    ``tip_point`` shape the ends: 0.5 is round, 1 comes to a point, 1.6 is drawn out. A higher
    ``fullness`` keeps the sides parallel for longer.
    """
    t = np.asarray(t, dtype=float)
    s = np.where(t < widest, 1.0 - t / max(widest, 1e-6), (t - widest) / max(1.0 - widest, 1e-6))
    e = np.where(t < widest, base_point, tip_point)
    return np.clip(1.0 - np.clip(s, 0, 1) ** fullness, 0.0, 1.0) ** e


def simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Indices kept by Ramer-Douglas-Peucker simplification of an open polyline."""
    n = len(points)
    keep = np.zeros(n, bool)
    keep[[0, n - 1]] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p, q = points[a], points[b]
        d = q - p
        rel = points[a + 1:b] - p
        ln = np.hypot(*d)
        dist = np.hypot(rel[:, 0], rel[:, 1]) if ln < 1e-9 else np.abs(d[0] * rel[:, 1] - d[1] * rel[:, 0]) / ln
        i = int(np.argmax(dist))
        if dist[i] > tolerance:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return np.nonzero(keep)[0]


def _saw(phase: np.ndarray, sharpness: float) -> np.ndarray:
    """A tooth that rises toward the leaf tip and drops off sharply."""
    f = phase - np.floor(phase)
    return np.where(f < 0.88, (f / 0.88) ** sharpness, (1.0 - f) / 0.12)


def _clip_ears(points: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles that fill a simple polygon, cutting off the best-shaped ear first.

    Teeth lean over the notches beside them. Matching a margin to the vein by distance along the
    leaf would turn triangles over there, which shades as dark slivers; ears never overlap.
    Ear clipping follows Meisters, "Polygons have ears" (1975).
    """
    p = np.asarray(points, float)
    x, y = p[:, 0], p[:, 1]
    ring = list(range(len(p)))
    if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:
        ring.reverse()

    def cross(a, b, c):
        return (x[b] - x[a]) * (y[c] - y[a]) - (y[b] - y[a]) * (x[c] - x[a])

    def rate(k: int) -> float:
        """Shape of the ear at place ``k``: positive for a usable one, higher is closer to equilateral."""
        a, b, c = ring[k - 1], ring[k], ring[(k + 1) % len(ring)]
        area = cross(a, b, c)
        if area <= 1e-10:
            return area - 1.0
        rest = np.array([i for i in ring if i not in (a, b, c)], int)
        if len(rest) and ((cross(a, b, rest) >= -1e-10) & (cross(b, c, rest) >= -1e-10)
                          & (cross(c, a, rest) >= -1e-10)).any():
            return area - 2.0
        return area / (((p[a] - p[b]) ** 2).sum() + ((p[b] - p[c]) ** 2).sum() + ((p[c] - p[a]) ** 2).sum())

    rating = [rate(k) for k in range(len(ring))]
    out = []
    while len(ring) > 3:
        k = int(np.argmax(rating))
        if rating[k] <= 0:   # an ear may have become free since it was last looked at
            rating = [rate(i) for i in range(len(ring))]
            k = int(np.argmax(rating))
        out.append((ring[k - 1], ring[k], ring[(k + 1) % len(ring)]))
        del ring[k], rating[k]
        for i in (k - 1, k % len(ring)):
            rating[i] = rate(i)
    out.append(tuple(ring))
    return out


class _Builder:
    """Collects vertices and triangles of the sectors of one blade."""

    def __init__(self):
        self.xy, self.edge, self.vein = [], [], []
        self.tris, self.uv = [], []

    def add(self, points, edge, vein) -> list[int]:
        start = len(self.xy)
        self.xy += [tuple(p) for p in points]
        self.edge += list(np.broadcast_to(edge, len(points)))
        self.vein += list(np.broadcast_to(vein, len(points)))
        return list(range(start, start + len(points)))

    def fill(self, row, other, local: dict[int, tuple[float, float]]) -> None:
        """Triangles between two rows of vertices that run the same way. Rows may share their ends."""
        ids = list(row) + [i for i in reversed(other) if i not in (row[0], row[-1])]
        tris = [tuple(ids[i] for i in tri) for tri in _clip_ears(np.array(self.xy)[ids])]
        self.tris += tris
        self.uv += [[local[i] for i in tri] for tri in tris]

    def finish(self) -> FlatLeaf:
        xy = np.array(self.xy, float)
        tris = np.array(self.tris, int)
        e1, e2 = xy[tris[:, 1]] - xy[tris[:, 0]], xy[tris[:, 2]] - xy[tris[:, 0]]
        area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
        return FlatLeaf(xy, tris, np.array(self.uv, float), np.array(self.edge, float), np.array(self.vein, float),
                        float(area))


def _side(builder: _Builder, axis_ids, axis_v, margin_ids, margin_t, inner: bool, to_xy, local: dict) -> None:
    """Fill one half of a sector between its vein and one margin."""
    if not inner:
        builder.fill(margin_ids, axis_ids, local)
        return
    # An extra row partway out lets the blade curve sideways instead of folding like card.
    rows_v = axis_v[1:-1]
    m_uv = np.array([local[i] for i in margin_ids])
    margin_t = np.maximum.accumulate(np.asarray(margin_t, float))
    fine = np.linspace(0.0, margin_t[-1], 200)
    u_fine = np.interp(fine, margin_t, m_uv[:, 0])
    pts, loc = [], []
    reach = 0.6 * (axis_v[1] - axis_v[0])
    for v in rows_v:
        # stay inside the narrowest place nearby, so that the row never leaves the blade at a notch
        near = u_fine[np.abs(fine - v) <= reach]
        u = 0.55 * near[np.argmin(np.abs(near))]
        w = v + 0.55 * (np.interp(v, margin_t, m_uv[:, 1]) - v)
        loc.append((u, w))
        pts.append(to_xy(np.array([u]), np.array([w]))[0])
    ids = builder.add(pts, 0.55, [abs(p[0]) for p in loc])
    for i, p in zip(ids, loc):
        local[i] = p
    row = [axis_ids[0]] + ids + [axis_ids[-1]]
    builder.fill(margin_ids, row, local)
    builder.fill(row, axis_ids, local)


def simple_leaf(width=0.5, widest=0.45, base_point=0.6, tip_point=1.0, fullness=2.0, heart=0.0, asymmetry=0.0,
                teeth=0, tooth_depth=0.02, double_teeth=0.0, wavy=0.0, lobes=0, lobe_depth=0.5, lobe_forward=0.45,
                detail="medium", rng=None) -> FlatLeaf:
    """A one-vein blade: elliptic, ovate, heart-shaped, toothed, or pinnately lobed like oak.

    ``width`` is the full width over the length. ``lobes`` counts lobes per side.
    """
    rng = rng or np.random.default_rng(0)
    lod = DETAIL[detail]
    b = _Builder()
    axis_v = np.linspace(0.0, 1.0, lod["axis"])
    if asymmetry:
        # one half starts higher on the vein, and needs a vertex there
        axis_v = np.unique(np.append(axis_v, asymmetry))
    axis_ids = b.add(np.stack([np.zeros_like(axis_v), axis_v], 1), 0.0, 0.0)
    n = 900
    t = np.linspace(0.0, 1.0, n)
    # crowd samples toward both ends, where round shapes turn fastest
    t = 0.5 - 0.5 * np.cos(np.pi * t)
    for sign in (-1.0, 1.0):
        w = 0.5 * width * profile(t, widest * (1 + rng.normal(0, 0.03)), base_point, tip_point, fullness)
        forward = np.zeros_like(t)
        if lobes:
            edges = np.linspace(0.0, 1.0, lobes + 1) ** 0.92
            edges[1:-1] += rng.normal(0, 0.16 / lobes, lobes - 1)
            phase = np.interp(t, edges, np.arange(lobes + 1))
            f = phase - np.floor(np.minimum(phase, lobes - 1e-6))
            bump = np.clip(np.sin(np.pi * f), 0, 1) ** 0.6
            which = np.minimum(phase.astype(int), lobes - 1)
            size = 1.0 + rng.normal(0, 0.10, lobes)
            # the first gap is shallow and the last lobe closes the tip
            deep = lobe_depth * np.interp(t, [0.0, 0.2, 0.75, 1.0], [0.25, 1.0, 0.9, 0.25])
            w = w * (1.0 - deep * (1.0 - bump)) * size[which] ** bump
            forward = lobe_forward * w * np.interp(t, [0, 0.8, 1.0], [1.0, 0.8, 0.0])
        if wavy:
            w = w * (1.0 + wavy * np.sin(2 * np.pi * (t * 5.5 + rng.random())))
        count = min(teeth, lod["max_teeth"])
        if count:
            depth = tooth_depth * (1.0 if count == teeth else 1.25)
            s = t ** 1.05 * count + rng.random()
            s = s + 0.12 * np.sin(2 * np.pi * (t * 3.1 + rng.random()))
            big = _saw(s, 1.15)
            if double_teeth and count == teeth:
                big = (1 - 0.45 * double_teeth) * big + 0.45 * double_teeth * _saw(s * 3.0, 1.0)
            fade = np.clip(t / 0.12, 0, 1) * np.clip(w / (0.16 * width), 0, 1)
            w = np.where(w > 0, w + depth * fade * (big - 0.45), w)
            forward = forward + 0.9 * depth * fade * big
        w = np.maximum(w, 0.0)
        y = t + forward
        if heart:
            across = np.clip(w / (0.5 * width), 0, 1)
            y = y - heart * np.sin(np.pi * across ** 0.8) * np.clip(1.0 - t / max(widest, 0.05), 0, 1) ** 0.8
        if asymmetry and sign > 0:
            y = y + asymmetry * np.clip(1.0 - t / 0.45, 0, 1) ** 2 * (t > 0)
        first = int(np.searchsorted(axis_v, asymmetry)) if asymmetry and sign > 0 else 0
        y[0], y[-1], w[0], w[-1] = axis_v[first], 1.0, 0.0, 0.0
        pts = np.stack([sign * w, y], 1)
        keep = simplify(pts, lod["tolerance"])
        inner_keep = keep[1:-1]
        ids = b.add(pts[inner_keep], 1.0, np.abs(pts[inner_keep, 0]))
        margin_ids = [axis_ids[first]] + ids + [axis_ids[-1]]
        margin_t = [axis_v[first]] + list(np.maximum(t[inner_keep], axis_v[first])) + [1.0]
        local = {i: (b.xy[i][0], b.xy[i][1]) for i in axis_ids + ids}
        _side(b, axis_ids[first:], axis_v[first:], margin_ids, margin_t, lod["inner"],
              lambda u, v: np.stack([u, v], 1), local)
    return b.finish()


def _lobe_side(q, start, span, width, teeth, depth, tip_point, rng) -> tuple[np.ndarray, np.ndarray]:
    """One margin of a palmate lobe: distance along the lobe (0 to 1) and distance from its vein.

    ``start`` is the half-width where the lobe leaves its neighbor, or None for the free outer
    side of the lowest lobes. Without teeth the lobe is lance-shaped; with teeth, hollow arcs run
    from one sharp point to the next.
    """
    if not teeth:
        body = width * profile(q, 0.42, 0.62, tip_point, 2.0)
        if start is not None:
            body = np.maximum(body, start * np.clip(1 - q / 0.35, 0, 1) ** 1.5 + body * np.clip(q / 0.35, 0, 1))
        return q, body
    knots = [(0.0, start if start is not None else 0.0)]
    if start is None:
        knots.append((0.16, 0.62 * width))
    for i in range(teeth):
        at = (0.34 if teeth == 1 else 0.24 + 0.40 * i / (teeth - 1)) + rng.normal(0, 0.012)
        body = width * (1.0 - at) ** 0.7
        reach = body + depth * (1.0 - 0.5 * at) * (1 + rng.normal(0, 0.12))
        knots.append((at + 0.22 * depth / span, reach))
        knots.append((at + 0.24 * depth / span + 0.004, body * 0.82))
    knots.append((1.0, 0.0))
    qs, us = [], []
    for i in range(len(knots) - 1):
        (qa, ua), (qb, ub) = knots[i], knots[i + 1]
        f = np.linspace(0, 1, 40, endpoint=i == len(knots) - 2)
        to_point = i == len(knots) - 2 or (ub > ua and not (start is None and i == 0))
        # hollow arc: runs forward first and then flares out to the point
        cq, cu = qa + 0.60 * (qb - qa), ua + (-0.10 if ub > ua else 0.70) * (ub - ua)
        if not to_point:
            cq, cu = (qa + qb) / 2, (ua + ub) / 2 + (0.14 * width if start is None and i == 0 else 0.0)
        qs.append((1 - f) ** 2 * qa + 2 * f * (1 - f) * cq + f ** 2 * qb)
        us.append((1 - f) ** 2 * ua + 2 * f * (1 - f) * cu + f ** 2 * ub)
    return np.concatenate(qs), np.maximum(np.concatenate(us), 0.0)


def palmate_leaf(lobes=5, lobe_spread=210.0, basal_length=0.55, sinus=0.45, lobe_width=0.17, lobe_teeth=2,
                 lobe_tooth_depth=0.07, tip_point=1.0, teeth=0, tooth_depth=0.02, detail="medium",
                 rng=None) -> FlatLeaf:
    """A blade whose main veins fan out from the stalk: maple, Japanese maple, plane.

    ``lobe_spread`` is the angle in degrees between the two lowest lobes, ``basal_length`` their
    length compared with the middle lobe, ``sinus`` how far out the gaps between lobes reach
    (small is deeply cut), ``lobe_width`` the half-width of a lobe over its length.
    ``lobe_teeth`` are the few large points on each side of a lobe, ``teeth`` a fine serration.
    """
    rng = rng or np.random.default_rng(0)
    lod = DETAIL[detail]
    half = np.radians(lobe_spread) / 2
    ang = np.linspace(-half, half, lobes)
    rel = np.abs(ang) / half
    length = 1.0 - (1.0 - basal_length) * rel ** 1.5
    ang = ang * (1 - 0.06 * (1 - rel)) + np.where(rel > 0, rng.normal(0, 0.035, lobes), 0)
    length = length * np.where(rel > 0, 1 + rng.normal(0, 0.03, lobes), 1)
    b = _Builder()
    center = b.add([(0.0, 0.0)], 0.0, 0.0)[0]
    mid = (ang[1:] + ang[:-1]) / 2
    reach = sinus * np.sqrt(length[1:] * length[:-1]) * (1 + rng.normal(0, 0.05, lobes - 1))
    notch = np.stack([np.sin(mid) * reach, np.cos(mid) * reach], 1)
    gap = (ang[1:] - ang[:-1]) / 2
    notch_ids = b.add(notch, 1.0, reach * np.sin(gap))
    coarse = lobe_teeth if detail != "low" else min(lobe_teeth, 1)
    for k in range(lobes):
        along = np.array([np.sin(ang[k]), np.cos(ang[k])])
        across = np.array([along[1], -along[0]])
        L = length[k]

        def to_xy(u, v, along=along, across=across):
            return np.outer(u, across) + np.outer(v, along)

        n_axis = max(3, int(round(lod["axis"] * (0.6 + 0.4 * L))))
        axis_v = np.linspace(0.0, L, n_axis)
        local = {center: (0.0, 0.0)}
        ids = b.add(to_xy(np.zeros(n_axis - 1), axis_v[1:]), 0.0, 0.0)
        axis_ids = [center] + ids
        local.update({i: (0.0, v) for i, v in zip(ids, axis_v[1:])})
        for sign in (-1.0, 1.0):
            j = k - 1 if sign < 0 else k
            shared = 0 <= j < lobes - 1
            v0, u0 = 0.0, 0.0
            if shared:
                rel_p = notch[j]
                v0, u0 = float(rel_p @ along), float(abs(rel_p @ across))
            q = np.linspace(0.0, 1.0, 400)
            q, body = _lobe_side(q, u0 if shared else None, L - v0, lobe_width * L, coarse if shared else
                                 min(coarse, 1), lobe_tooth_depth * L, tip_point, rng)
            v = v0 + q * (L - v0)
            lead = np.zeros_like(q)
            fine = min(teeth, lod["max_teeth"])
            if fine:
                fade = np.clip(q / 0.06, 0, 1) * np.clip(body / (0.5 * lobe_width * L), 0, 1)
                saw = _saw(q * fine + rng.random(), 1.1)
                body = body + tooth_depth * fade * (saw - 0.4)
                lead = 0.8 * tooth_depth * fade * saw
            if shared:
                # stay on this side of the line that halves the gap to the next lobe
                body = np.minimum(body, 0.97 * (v + lead) * u0 / v0)
                body[0] = u0
            body[-1] = 0.0
            loc_v = v + lead
            pts = to_xy(sign * body, loc_v)
            keep = simplify(pts, lod["tolerance"])[1:-1]
            ids = b.add(pts[keep], 1.0, body[keep])
            local.update({i: (sign * body[m], loc_v[m]) for i, m in zip(ids, keep)})
            if shared:
                start = notch_ids[j]
                local[start] = (sign * u0, v0)
                margin_ids = [center, start] + ids + [axis_ids[-1]]
                margin_t = [0.0, v0] + list(v[keep]) + [L]
            else:
                margin_ids = [center] + ids + [axis_ids[-1]]
                margin_t = [0.0] + list(v[keep]) + [L]
            _side(b, axis_ids, list(axis_v), margin_ids, margin_t, lod["inner"], to_xy, local)
    return b.finish()
