"""Rock shapes from a distance field, in pure numpy.

A rock is described by a function that is negative inside and positive outside, in units where
the longest side is about 2. The function starts as a solid bounded by a handful of nearly flat
faces and is then broken and worn the way stone is:

* faces are slightly curved and warped, so none is a perfect plane;
* notches take out corners along the rock's own joint directions, leaving steps;
* beds of harder and softer stone stand out or are worn back;
* cracks open along joints;
* weathering rounds edges and roughens the surface at ever smaller scales.

The surface is extracted with the surface nets method (Gibson, "Constrained elastic surface nets",
MICCAI 1998), which gives evenly sized four-sided faces, and the points are then moved onto
the exact surface.

A rock with an ``age`` is cut from its own fresh shape: the solid is what the fresh rock and the
worn one have in common, in the fresh rock's scale and place. So a sequence of ages shows one
stone that only ever loses material, standing still.

``wear`` goes on from there. Water reaches a corner from three sides, an edge from two and a face from
one, so corners rot first and a block ends as a ball: spheroidal weathering, which leaves round
boulders in granite country. Here a ball closes in on the rock from outside. The first thing it touches
are the corners, and at the end it is about the largest ball that was in the stone from the start, with
the remains of the deepest ledges and cracks in it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .. import native
from .terrain_noise import fbm3, noise3, scars3


@dataclass
class RockMesh:
    """Mesh arrays of one rock, with per-vertex data for the shader."""

    points: np.ndarray    # (n, 3) meters, z = 0 is the ground line
    quads: np.ndarray     # (m, 4) vertex indices, counter-clockwise from outside
    cavity: np.ndarray    # (n,) 0 on open faces, 1 deep in cracks and corners
    edge: np.ndarray      # (n,) 0 on faces, 1 on sharp outer edges
    bed: np.ndarray       # (n,) position across the layering, in meters
    middle: np.ndarray | None = None    # (3,) middle of the largest ball in the rock, in meters
    ball: float = 0.0     # radius of that ball in meters
    solid: "Solid | None" = None        # the sampled solid, kept for what grows on the rock


def _smooth_max(a: np.ndarray, b: np.ndarray, k) -> np.ndarray:
    """Larger of two distances, with the crease between them rounded over a width ``k``."""
    if (native.core and isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype == np.float64 and a.shape == b.shape
            and (type(k) is float or isinstance(k, np.ndarray) and k.dtype == np.float32 and k.shape == a.shape)):
        return native.core.smooth_max(a, b, k)
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0.0, 1.0)
    return b + (a - b) * h + k * h * (1.0 - h)


def _add_face(before, along: np.ndarray, r2: np.ndarray, offset, curve, relief, rounding: np.ndarray) -> np.ndarray:
    """Distance to a face at ``offset`` that bulges by ``curve``, rounded into the faces ``before`` it."""
    if (native.core and along.ndim == 1 and along.dtype == r2.dtype == rounding.dtype == np.float32
            and isinstance(offset, np.float64) and isinstance(curve, np.float64) and (relief is None or relief.dtype == np.float64)):
        return native.core.add_face(before, along, r2, offset, curve, relief, rounding)
    face = along - offset + curve * (r2 - along * along)
    if relief is not None:
        face = face + relief
    return face if before is None else _smooth_max(face, before, rounding)


def _smooth_min(a: np.ndarray, b: np.ndarray, k) -> np.ndarray:
    return -_smooth_max(-a, -b, k)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = _unit(np.asarray(axis, float))
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) * c + s * k + (1 - c) * np.outer([x, y, z], [x, y, z])


@dataclass
class _Block:
    """A solid bounded by curved faces: ``n . p - c + curve * (distance from the face axis)^2``."""

    center: np.ndarray
    normals: np.ndarray
    offsets: np.ndarray
    curves: np.ndarray


class RockField:
    """The distance function of one rock. ``p`` is a RockParams."""

    def __init__(self, p, seed: int):
        self.p = p
        self.seed = int(seed) & 0x7FFFFFFF
        rng = np.random.default_rng([self.seed, 5501])
        self.half = np.array([1.0, p.width * rng.uniform(0.9, 1.1), p.height * rng.uniform(0.9, 1.1)])
        # The rock's own frame: two upright joint directions and the layering.
        # Upended layers strike along the rock's length, so that slabs stand on edge.
        turn = rng.uniform(-np.pi, np.pi) * max(0.0, 1.0 - p.bed_tilt / 45.0)
        tilt_axis = np.array([np.cos(turn), np.sin(turn), 0.0])
        tilt = _rotation(tilt_axis, np.radians(p.bed_tilt) * rng.uniform(0.8, 1.2))
        self.frame = tilt @ _rotation(np.array([0.0, 0.0, 1.0]), rng.uniform(-0.25, 0.25))
        self.bed_axis = self.frame[:, 2]
        self.blocks = self._make_blocks(rng)
        self.notches = self._make_notches(rng)
        self.cracks = self._make_cracks(rng)
        self.edge_width = 0.012 + 0.42 * p.roundness ** 1.6
        # How far each bed stands out, per face: rows are beds, columns are faces.
        self.bed_relief = rng.uniform(-1.0, 1.0, (3, 64, 32)).astype(np.float32)
        self.bed_shift = rng.uniform(-1.0, 1.0, 64).astype(np.float32)

    # ------------------------------------------------------------------ construction
    def _face_set(self, rng, half: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Faces of one block: joint faces first, then random ones that clip corners and edges."""
        p = self.p
        normals, offsets = [], []
        jitter = 0.10 + 0.25 * (1.0 - p.jointing)
        joints = int(round(6 * p.jointing))
        order = rng.permutation(6) if joints < 6 else np.arange(6)
        for k in order[:joints]:
            axis, sign = divmod(int(k), 2)
            n = self.frame[:, axis] * (1.0 if sign else -1.0)
            n = _unit(n + rng.normal(size=3) * jitter)
            normals.append(n)
            offsets.append(np.linalg.norm(half * n) * rng.uniform(0.78, 0.97) if p.jointing < 0.5
                           else np.abs(n @ (half * np.sign(n) * (np.abs(n) > 0.35))) * rng.uniform(0.86, 1.0))
        while len(normals) < count:
            n = _unit(rng.normal(size=3))
            # Spread the faces: skip a direction that nearly repeats an earlier one.
            if normals and max(float(n @ m) for m in normals) > 0.93:
                continue
            reach = np.linalg.norm(half * n)
            normals.append(n)
            offsets.append(reach * rng.uniform(*((0.78, 0.99) if p.jointing < 0.5 else (0.98, 1.22))))
        normals = np.array(normals)
        curves = np.clip(rng.normal(0.05 + 0.45 * p.roundness, 0.07, len(normals)), -0.06, None)
        return normals, np.array(offsets), curves

    def _make_blocks(self, rng) -> list[_Block]:
        p = self.p
        count = int(round(p.facets))
        if p.blocks <= 1:
            return [_Block(np.zeros(3), *self._face_set(rng, self.half, count))]
        blocks = []
        for i in range(p.blocks):
            # Blocks stand side by side along the outcrop; the tallest are near the middle.
            t = (i + 0.5) / p.blocks * 2.0 - 1.0 + rng.uniform(-0.25, 0.25) / p.blocks
            across = rng.uniform(-0.45, 0.45)
            tall = rng.uniform(0.55, 1.0) * (1.0 - 0.55 * t * t) * (1.0 - 0.5 * abs(across))
            half = np.array([rng.uniform(1.2, 2.3) / p.blocks + 0.18, rng.uniform(0.45, 0.8), 1.0]) * self.half
            half[2] = self.half[2] * tall
            center = np.array([t * 0.80 * self.half[0], across * self.half[1], half[2] - self.half[2]])
            blocks.append(_Block(center, *self._face_set(rng, half, count)))
        return blocks

    def _make_notches(self, rng) -> list[tuple]:
        """Broken-out corners: each removes the space beyond two faces of the rock's joint directions."""
        notches = []
        for _ in range(int(round(self.p.breaks))):
            a, b = rng.choice(3, 2, replace=False)
            weights = self.half
            na = _unit(self.frame[:, a] * rng.choice([-1.0, 1.0]) + rng.normal(size=3) * 0.16)
            nb = _unit(self.frame[:, b] * rng.choice([-1.0, 1.0]) + rng.normal(size=3) * 0.16)
            if na[2] < -0.5 or nb[2] < -0.5:
                continue
            ca = np.linalg.norm(weights * na) * rng.uniform(0.40, 0.86)
            cb = np.linalg.norm(weights * nb) * rng.uniform(0.40, 0.90)
            # Many breaks do not run the whole length of the rock.
            end = _unit(np.cross(na, nb)) * rng.choice([-1.0, 1.0])
            ce = np.linalg.norm(weights * end) * rng.uniform(-0.9, 0.35)
            notches.append((na, ca, nb, cb, end, ce))
        return notches

    def _make_cracks(self, rng) -> list[tuple]:
        cracks = []
        for _ in range(int(round(self.p.cracks))):
            axis = rng.choice(3, p=[0.4, 0.4, 0.2])
            n = _unit(self.frame[:, axis] + rng.normal(size=3) * 0.12)
            offset = np.linalg.norm(self.half * n) * rng.uniform(-0.6, 0.6)
            cracks.append((n, offset, rng.uniform(0.6, 1.3), int(rng.integers(1 << 30))))
        return cracks

    # -------------------------------------------------------------------- evaluation
    def __call__(self, q: np.ndarray, finest: float = 0.0) -> np.ndarray:
        """Signed distance at points ``q``. Noise finer than ``finest`` is left out."""
        p = self.p
        seed = self.seed
        q = np.asarray(q, np.float32)
        # Bend space a little, so that faces undulate and edges wander.
        w = q + 0.10 * (0.35 + p.irregularity) * noise3(q * 1.5, seed + 100, 3)
        # Beds thinner than the mesh can carry are left out, so this list may be empty.
        beds = self._beds(w, finest) if p.strata > 0.0 else []
        w += 0.030 * (0.2 + p.irregularity) * noise3(q * 4.3, seed + 110, 3)
        rounding = self.edge_width * (1.0 + 0.7 * noise3(q * 2.3, seed + 120))

        d = None
        for block in self.blocks:
            local = w - block.center.astype(np.float32)
            r2 = np.einsum("...i,...i", local, local)
            db = None
            for f, (n, c, curve) in enumerate(zip(block.normals, block.offsets, block.curves)):
                relief = None
                if beds:
                    # Beds show on faces that cut across them, not on faces that follow them.
                    across = 1.0 - abs(float(n @ self.bed_axis)) ** 4
                    relief = across * self._bed_offset(beds, f)
                db = _add_face(db, local @ n.astype(np.float32), r2, c, 0.5 * curve, relief, rounding)
            d = db if d is None else np.minimum(d, db)
        # Wear takes off whatever sticks out beyond a rounded envelope.
        envelope = self.half * (1.42 - 0.40 * p.roundness)
        radial = np.sqrt((((w / envelope.astype(np.float32)) ** 2).sum(axis=-1)))
        d = _smooth_max((radial - 1.0) * float(envelope.min()), d, 0.05 + 0.30 * p.roundness)

        sharp = 0.25 * rounding + 0.006
        for na, ca, nb, cb, end, ce in self.notches:
            beyond = np.minimum(np.minimum(w @ na.astype(np.float32) - ca, w @ nb.astype(np.float32) - cb),
                                w @ end.astype(np.float32) - ce)
            d = _smooth_max(d, beyond, sharp)
        if beds:
            d = d + 0.30 * self._bed_offset(beds, 31) + self._partings(beds, finest)

        # Cracks start as hairlines and are opened by frost and rain.
        opened = 1.0 if p.age is None else 0.35 + 0.65 * min(1.0, 1.4 * p.age)
        for n, c, width, cseed in self.cracks:
            width = width * opened
            wander = 0.05 * fbm3(q * 2.2, cseed & 0xFFFF, 3)
            t = np.abs(w @ n.astype(np.float32) - c + wander)
            open_here = np.clip(0.55 + 1.6 * noise3(q * 1.3, (cseed >> 4) & 0xFFFF), 0.0, 1.0)
            # A crack narrower than the mesh can carry would break up into beads.
            gap = max(0.016 * width, 1.5 * finest)
            d = d + 0.085 * width * open_here * np.exp(-(t / gap) ** 1.4)

        return d + self._weathering(q, finest)

    def _beds(self, w: np.ndarray, finest: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """For thick, middle and thin layers: bed number, place within the bed, and weight."""
        p = self.p
        level = (w @ self.bed_axis.astype(np.float32)) / p.bed_thickness + 0.05 * noise3(w * 2.0, self.seed + 130)
        out = []
        for scale, amp in ((1.0, 1.0), (0.41, 0.42), (0.13, 0.16)):
            if scale * p.bed_thickness < 3.0 * finest:
                break
            x = level / scale
            # Uneven spacing: shift each boundary by its own amount.
            base = np.floor(x)
            shift = self.bed_shift.take(base.astype(np.int64) & 63) * 0.42
            number = np.where(x - base > 0.5 + shift, base + 1.0, base)
            start = number - 0.5 + self.bed_shift.take((number.astype(np.int64) - 1) & 63) * 0.42
            stop = number + 0.5 + self.bed_shift.take(number.astype(np.int64) & 63) * 0.42
            out.append((number.astype(np.int64) & 63, (x - start) / (stop - start), amp))
        return out

    def _bed_offset(self, beds, face: int) -> np.ndarray:
        """How far the beds are worn back (positive) or stand out (negative) on one face."""
        total = 0.0
        for k, (number, within, amp) in enumerate(beds):
            table = self.bed_relief[k, :, face % 32]
            # Bed tops and bottoms are rounded off by wear.
            worn = (2.0 * np.abs(within - 0.5)) ** 6
            total = total + amp * (table.take(number) + 0.35 * worn)
        return total * 0.13 * self.p.strata * min(1.0, self.p.bed_thickness / 0.12)

    def _partings(self, beds, finest: float) -> np.ndarray:
        """Thin dark gaps between some of the beds."""
        number, within, _ = beds[0]
        width = max(0.07, 1.6 * finest / self.p.bed_thickness)
        open_here = np.clip(self.bed_relief[0, :, 30].take(number), 0.0, 1.0)
        return 0.11 * self.p.strata * open_here * np.exp(-(within / width) ** 2)

    def _weathering(self, q: np.ndarray, finest: float) -> np.ndarray:
        """Noise relief, each octave finer and weaker. Some areas are rougher than others."""
        p = self.p
        patchy = np.clip(0.75 + 1.1 * noise3(q * 1.7, self.seed + 140), 0.25, 1.6)
        total = np.zeros(q.shape[:-1], np.float32)
        if p.chipping > 0.0:
            # Flakes break off where the stone is least supported, so scars come in patches.
            struck = np.clip(0.55 + 1.5 * noise3(q * 1.2 + 9.0, self.seed + 145), 0.12, 1.3) * p.chipping
            stretch = np.asarray(1.0 + 1.4 * p.strata * np.abs(self.bed_axis), np.float32)
            for wavelength, amp in ((0.62, 0.135), (0.25, 0.050), (0.10, 0.017)):
                if wavelength > 5.0 * finest:
                    total -= amp * struck * (scars3(q * stretch / wavelength + 2.7, self.seed + 146) - 0.12)
        wavelength, k = 0.42, 0
        while wavelength > max(2.2 * finest, 0.012):
            n = noise3(q / wavelength + 3.3 * k, self.seed + 150 + k)
            # Folding part of the noise gives pits and small sharp scars, not only bumps.
            shaped = 0.55 * n + 0.45 * (0.35 - np.abs(n)) * 1.4
            total += 0.075 * p.roughness * wavelength ** 0.85 * shaped * (patchy if k > 0 else 1.0)
            wavelength *= 0.5
            k += 1
        return total


# -------------------------------------------------------------------------- surface extraction

def _upsample(coarse: np.ndarray, stride: int) -> np.ndarray:
    """Linear interpolation of a lattice onto one ``stride`` times finer."""
    out = coarse
    for axis in range(3):
        n = out.shape[axis]
        pos = np.arange((n - 1) * stride + 1) / stride
        i = np.minimum(pos.astype(int), n - 2)
        shape = [1, 1, 1]
        shape[axis] = -1
        t = (pos - i).astype(np.float32).reshape(shape)
        out = np.take(out, i, axis=axis) * (1.0 - t) + np.take(out, i + 1, axis=axis) * t
    return out


def _sample_field(field, lo: np.ndarray, cell: float, counts: np.ndarray, finest: float) -> np.ndarray:
    """Field values on a lattice, exact near the surface and interpolated elsewhere."""
    stride = 4
    coarse_counts = (counts - 1) // stride + 1
    axes = [lo[a] + np.arange(coarse_counts[a]) * cell * stride for a in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    coarse = field(points, finest).reshape(coarse_counts)
    # A block of cells can hold surface only if its corners are close to it or differ in sign.
    low, high = np.abs(coarse), coarse
    least = np.full(coarse_counts - 1, np.inf, np.float32)
    signs = np.zeros(coarse_counts - 1, np.int8)
    cx, cy, cz = coarse_counts
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                window = (slice(i, cx - 1 + i), slice(j, cy - 1 + j), slice(k, cz - 1 + k))
                least = np.minimum(least, low[window])
                signs += high[window] < 0.0
    near = (least < 1.05 * stride * cell) | ((signs > 0) & (signs < 8))
    values = _upsample(coarse.astype(np.float32), stride)
    near_full = np.zeros(counts, bool)
    for i, j, k in np.argwhere(near):
        near_full[tuple(slice(n * stride, (n + 1) * stride + 1) for n in (i, j, k))] = True
    index = np.argwhere(near_full)
    values[near_full] = field(lo + index * cell, finest)
    return values


def _look_up(values: np.ndarray, lo: np.ndarray, cell: float, points: np.ndarray) -> np.ndarray:
    """Linear interpolation of lattice values at points."""
    pos = np.clip((points - lo) / cell, 0.0, np.array(values.shape) - 1.001)
    i = pos.astype(np.int64)
    t = (pos - i).astype(np.float32)
    total = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                weight = np.abs(1 - a - t[:, 0]) * np.abs(1 - b - t[:, 1]) * np.abs(1 - c - t[:, 2])
                total = total + weight * values[i[:, 0] + a, i[:, 1] + b, i[:, 2] + c]
    return total


def surface_nets(values: np.ndarray, lo: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Four-sided mesh of the zero surface of a lattice of values (negative inside)."""
    inside = values < 0.0
    nx, ny, nz = values.shape
    count = np.zeros((nx - 1, ny - 1, nz - 1), np.int8)
    offsets = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for i, j, k in offsets:
        count += inside[i:nx - 1 + i, j:ny - 1 + j, k:nz - 1 + k]
    active = (count > 0) & (count < 8)
    cells = np.argwhere(active)
    vertex = np.full(active.shape, -1, np.int64)
    vertex[active] = np.arange(len(cells))
    total = np.zeros((len(cells), 3))
    crossings = np.zeros(len(cells))
    corner = {o: values[cells[:, 0] + o[0], cells[:, 1] + o[1], cells[:, 2] + o[2]] for o in offsets}
    for a in offsets:
        for axis in range(3):
            if a[axis]:
                continue
            b = tuple(1 if n == axis else a[n] for n in range(3))
            va, vb = corner[a], corner[b]
            cross = (va < 0.0) != (vb < 0.0)
            t = np.where(cross, va / np.where(cross, va - vb, 1.0), 0.0)
            point = np.tile(np.array(a, float), (len(cells), 1))
            point[:, axis] = t
            total += point * cross[:, None]
            crossings += cross
    points = lo + (cells + total / crossings[:, None]) * cell

    quads = []
    for axis in range(3):
        u, v = [n for n in range(3) if n != axis]
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis], upper[axis] = slice(0, -1), slice(1, None)
        a, b = inside[tuple(lower)], inside[tuple(upper)]
        edges = np.argwhere(a != b)
        limit = np.array([values.shape[u] - 1, values.shape[v] - 1])
        edges = edges[((edges[:, (u, v)] > 0) & (edges[:, (u, v)] < limit)).all(axis=1)]
        ring = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = edges.copy()
            c[:, u] += du
            c[:, v] += dv
            ring.append(vertex[c[:, 0], c[:, 1], c[:, 2]])
        quad = np.stack(ring, axis=1)
        leaving = a[edges[:, 0], edges[:, 1], edges[:, 2]]
        # The ring turns with the axis for x and z, and against it for y.
        flip = leaving if axis == 1 else ~leaving
        quad[flip] = quad[flip][:, ::-1]
        quads.append(quad)
    return points, np.concatenate(quads)


def _gradient(field, points: np.ndarray, step: float, finest: float) -> np.ndarray:
    """Field gradient from four samples at the corners of a tetrahedron."""
    corners = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
    g = np.zeros_like(points)
    for c in corners:
        g += c * field(points + step * c, finest)[:, None]
    return g / (4.0 * step)


def _largest_piece(points: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the biggest connected part and drop loose crumbs."""
    label = np.arange(len(points))
    while True:
        low = label[quads].min(axis=1)
        new = label.copy()
        for k in range(4):
            np.minimum.at(new, quads[:, k], low)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    ids, counts = np.unique(label, return_counts=True)
    keep = label == ids[np.argmax(counts)]
    index = np.cumsum(keep) - 1
    return points[keep], index[quads[keep[quads[:, 0]]]]


class _WornField:
    """What a fresh rock and its worn self have in common."""

    def __init__(self, fresh: RockField, worn: RockField):
        self.fresh, self.worn = fresh, worn
        self.half, self.bed_axis = fresh.half, fresh.bed_axis

    def __call__(self, q: np.ndarray, finest: float = 0.0) -> np.ndarray:
        return np.maximum(self.fresh(q, finest), self.worn(q, finest))


class _BallField:
    """A rock on its way to becoming a ball: the solid it has in common with a ball that closes in on it.

    ``wear`` is 0 for the untouched rock and 1 for the ball. The solid at one wear holds the solid at every greater
    wear, because the ball only shrinks and the seam between the two only widens.
    """

    # The seam between ball and rock at the end, in units of half the rock's length. It is narrow, so that what is left
    # of ledges and cracks keeps its edges.
    SEAM = 0.10
    # Relief on the ball, so that it stays a stone: low hills, sharp-edged knobs in three sizes, and the rock's own weathering.
    HILLS, KNOBS, RELIEF = 0.012, ((0.30, 0.040), (0.14, 0.021), (0.065, 0.010)), 0.9

    def __init__(self, field, stone: RockField, wear: float, middle: np.ndarray, radius: float, reach: float):
        """``middle`` and ``radius`` are the ball at wear 1. ``reach`` is how far from the middle the rock extends."""
        self.field, self.stone, self.half, self.bed_axis = field, stone, field.half, field.bed_axis
        self.middle = np.asarray(middle, np.float32)
        self.seam = 0.04 + (self.SEAM - 0.04) * wear
        outside = reach + 0.12                          # where the ball does not touch the rock yet
        self.radius = outside + (radius - outside) * wear

    def __call__(self, q: np.ndarray, finest: float = 0.0) -> np.ndarray:
        q = np.asarray(q, np.float32)
        out = q - self.middle
        away = np.sqrt((out * out).sum(axis=-1))
        hills = self.HILLS * (0.6 + self.stone.p.irregularity) * noise3(q * 2.6, self.stone.seed + 170)
        ball = away - self.radius + 2.0 * hills + self.RELIEF * self.stone._weathering(q, finest)
        for k, (width, depth) in enumerate(self.KNOBS):
            if width > 5.0 * finest:
                # Folded noise: round-backed knobs with narrow clefts between them.
                ball += depth * (0.55 - 2.2 * np.abs(noise3(q / width + 5.1 * k, self.stone.seed + 180 + k)))
        inner = self.field(q, finest)
        return _smooth_max(np.asarray(ball, np.float64), np.asarray(inner, np.float64), self.seam)


def _largest_ball(values: np.ndarray, lo: np.ndarray, cell: float, points: np.ndarray, inside: float = 0.94) -> tuple[np.ndarray, float]:
    """Middle and radius of the largest ball of which the share ``inside`` of the surface lies in the solid.

    Asking for a little less than all of it lets a ball reach over a notch or a crack, which it then keeps as a hollow.
    """
    way = np.random.default_rng(12).normal(size=(240, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    # Candidates are the deepest places, thinned to a few hundred.
    deep = np.argwhere(values < 0.55 * values.min())
    deep = lo + deep[:: max(1, len(deep) // 400)] * cell
    reach = np.sqrt(((deep[:, None] - points[None, ::max(1, len(points) // 1500)]) ** 2).sum(axis=2)).min(axis=1)
    order = np.argsort(-reach)[:60]
    best, radius = deep[order[0]], float(reach[order[0]])
    for spot in deep[order]:
        # Grow this ball in small steps as long as it beats the best one so far.
        while (_look_up(values, lo, cell, spot + (radius + 0.01) * way) < 0.0).mean() >= inside:
            best, radius = spot, radius + 0.01
    return best, radius


# Cells along the longest side of the coarse rock that settles scale, ground line and which side is up.
STANCE_DETAIL = 72


@dataclass
class Solid:
    """The lattice of distances a rock was cut from, to be read at places given in the rock's own meters."""

    values: np.ndarray
    lo: np.ndarray
    cell: float
    scale: np.ndarray
    shift: np.ndarray

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Distance to the stone in meters, negative inside. Far from the surface it is only roughly right."""
        size = abs(float(self.scale[0]))
        return size * _look_up(self.values, self.lo, self.cell, (points - self.shift) / self.scale)

    def facing(self, points: np.ndarray, over: float) -> np.ndarray:
        """Direction away from the stone at each point, with dents smaller than ``over`` meters left out."""
        slope = np.stack([self.distance(points + step) - self.distance(points - step) for step in over * np.eye(3)], axis=1)
        return slope / np.maximum(np.linalg.norm(slope, axis=1, keepdims=True), 1e-9)

    def hollow(self, points: np.ndarray, facing: np.ndarray, over: float) -> np.ndarray:
        """How enclosed each point is at the size ``over`` in meters: 0 on a flat or bulging face, 1 deep in a corner."""
        return np.clip(1.0 - self.distance(points + over * facing) / over, 0.0, 1.0)

    def cast(self, middle: np.ndarray, way: np.ndarray, reach: float) -> np.ndarray:
        """The outermost place on the stone in each direction ``way`` (unit vectors) from ``middle``, or NaN where
        there is none. The search starts ``reach`` meters out."""
        far = np.full(len(way), float(reach))
        outside = far.copy()
        size = abs(float(self.scale[0])) * self.cell
        for _ in range(120):
            gap = self.distance(middle + far[:, None] * way)
            going = (gap > 0.0) & (far > 0.0)
            if not going.any():
                break
            outside[going] = far[going]
            # The distances are not exact, so go a little less than they allow.
            far[going] -= np.maximum(0.6 * gap[going], 0.05 * size)
        # Now each ray has a place outside and one inside; close in on the surface between them.
        inside = np.maximum(far, 0.0)
        for _ in range(12):
            half = 0.5 * (inside + outside)
            within = self.distance(middle + half[:, None] * way) < 0.0
            inside, outside = np.where(within, half, inside), np.where(within, outside, half)
        far = np.where(far > 0.0, 0.5 * (inside + outside), far)
        spots = middle + far[:, None] * way
        spots[far <= 0.0] = np.nan
        return spots


def _solid(field, half: np.ndarray, detail: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Sampled field of a rock: values, lowest corner and cell size."""
    reach = half * 1.16 + 0.08
    cell = 2.0 / detail
    counts = (np.ceil(2.0 * reach / cell / 4.0).astype(int) + 1) * 4 + 1
    lo = -0.5 * (counts - 1) * cell
    values = _sample_field(field, lo, cell, counts, cell)
    # Close the surface where a rock would run out of the lattice.
    for axis in range(3):
        for end in (0, -1):
            face = [slice(None)] * 3
            face[axis] = end
            values[tuple(face)] = np.maximum(values[tuple(face)], 0.5 * cell)
    return values, lo, cell


def _stance(points: np.ndarray, flip: bool, size: float, sink: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale per axis and shift that stand a rock of the asked ``size`` on the ground line z = 0."""
    scale = size / np.ptp(points, axis=0).max() * (np.array([1.0, -1.0, -1.0]) if flip else np.ones(3))
    points = points * scale
    lo, hi = points.min(axis=0), points.max(axis=0)
    shift = -0.5 * (lo + hi)
    shift[2] = -(lo[2] + _ground_line(points, sink))
    return scale, shift


def make_rock(p, seed: int, size: float | None = None, detail: int | None = None) -> RockMesh:
    """Shape one rock. ``size`` is its longest side in meters, ``detail`` the cells along that side.

    ``p`` holds the traits to show. When ``p.age`` is set the rock is cut from its fresh shape and keeps that
    shape's scale and place (see the module docstring).
    """
    size = size or p.size
    field = worn = RockField(p, seed)
    if p.age is not None:
        fresh = RockField(replace(p, age=0.0, roundness=0.0, roughness=min(p.roughness, 0.12)), seed)
        field = _WornField(fresh, worn)
        values, lo, cell = _solid(fresh, fresh.half, STANCE_DETAIL)
        points = _largest_piece(*surface_nets(values, lo, cell))[0]
        stance = _stance(points, p.blocks <= 1 and _top_heavy(values, lo, cell), size, p.sink)
    middle, radius = None, 0.0
    if p.wear > 0.0 or p.greenery > 0.0:
        # The rock before it was worn settles where the ball will be, and where the worn rock stays.
        if p.age is None:
            values, lo, cell = _solid(field, field.half, STANCE_DETAIL)
            points = _largest_piece(*surface_nets(values, lo, cell))[0]
        middle, radius = _largest_ball(values, lo, cell, points)
        if p.wear > 0.0:
            if p.age is None:
                stance = _stance(points, p.blocks <= 1 and _top_heavy(values, lo, cell), size, p.sink)
            field = _BallField(field, worn, p.wear, middle, radius, float(np.linalg.norm(points - middle, axis=1).max()))
    values, lo, cell = _solid(field, field.half, int(detail or p.detail))
    points, quads = surface_nets(values, lo, cell)
    points, quads = _largest_piece(points, quads)
    gradient = _gradient(field, points, 0.5 * cell, cell)
    length2 = np.maximum(np.einsum("ij,ij->i", gradient, gradient), 0.25)
    move = -(field(points, cell) / length2)[:, None] * gradient
    far = np.linalg.norm(move, axis=1, keepdims=True)
    points = points + move * np.minimum(1.0, 0.6 * cell / np.maximum(far, 1e-9))
    normal = gradient / np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), 1e-9)
    cavity, edge = np.zeros(len(points)), np.zeros(len(points))
    for h, weight in ((0.035, 0.45), (0.10, 0.35), (0.22, 0.20)):
        cavity += weight * np.clip(1.0 - _look_up(values, lo, cell, points + normal * h) / h, 0.0, 1.0)
        edge += weight * np.clip(1.0 + _look_up(values, lo, cell, points - normal * h) / h, 0.0, 1.0)
    bed = points @ field.bed_axis
    if p.age is None and p.wear <= 0.0:
        # A rock comes to rest on its broad side.
        stance = _stance(points, p.blocks <= 1 and _top_heavy(values, lo, cell), size, p.sink)
    scale, shift = stance
    points = points * scale + shift
    if middle is not None:
        middle, radius = middle * scale + shift, radius * abs(float(scale[0]))
    solid = Solid(values, lo, cell, scale, shift) if p.greenery > 0.0 else None
    return RockMesh(points.astype(np.float32), quads.astype(np.int32), cavity.astype(np.float32),
                    edge.astype(np.float32), (bed * abs(scale[0])).astype(np.float32), middle, radius, solid)


def _ground_line(points: np.ndarray, sink: float) -> float:
    """Height above the lowest point at which the soil meets the rock.

    At least ``sink`` of the height is below ground. Soil also fills the space under a rock's
    curved belly, so the line is raised until the sides there no longer lean outward much;
    otherwise a rounded boulder looks like an egg on a table.
    """
    z = points[:, 2]
    height = np.ptp(z)
    if sink <= 0.0:
        return 0.0
    base = z.min()
    levels = base + np.linspace(0.02, 0.45, 18) * height
    spread = np.array([np.ptp(points[np.abs(z - level) < 0.03 * height, :2], axis=0).prod() for level in levels])
    broad = levels[np.argmax(spread >= 0.86 * spread.max())] - base
    return max(sink * height, min(broad, 2.2 * sink * height))


def _top_heavy(values: np.ndarray, lo: np.ndarray, cell: float) -> bool:
    """True if more of the solid lies in the upper half of its height than in the lower."""
    area = (values < 0.0).sum(axis=(0, 1))
    rows = np.nonzero(area)[0]
    middle = 0.5 * (rows[0] + rows[-1])
    return float((area * np.arange(len(area))).sum() / area.sum()) > middle
