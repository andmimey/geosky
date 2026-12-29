"""The shape of a floating island, in pure numpy: a lid of turf, a body of soil and a keel of broken rock.

The keel is made the way bedrock comes apart. Joints divide the rock into blocks, slightly uneven and
tilted together with the beds; a block belongs to the island if its middle lies above the underside
the island was torn off along, and is gone if it does not. So the underside is bounded by whole block
faces at every scale: large blocks, then smaller ones knocked off their corners, then the scars of
flakes. The blocks are the cells of a jittered lattice (Worley, "A cellular texture basis function",
SIGGRAPH 1996), and the distance to the nearest face between a kept cell and a lost one is known
exactly, which gives crisp edges.

The soil lies on the rock under the turf, is thickest near the middle and crumbles away at the sides.
Coordinates are meters; the grass stands at about z = 0 and the keel hangs below it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import native
from .rock_shape import _gradient, _largest_piece, _look_up, _sample_field, surface_nets
from .terrain_noise import fbm2, fbm3, noise2, noise3, scars3

GOLDEN = np.radians(137.508)


def _step(x, lo, hi):
    """0 below ``lo``, 1 above ``hi``, smooth between."""
    t = np.clip((np.asarray(x, np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class Solid:
    """Mesh arrays of the soil or the rock, with values for the shaders."""

    points: np.ndarray    # (n, 3) meters
    quads: np.ndarray     # (m, 4)
    normal: np.ndarray    # (n, 3) outward
    cavity: np.ndarray    # (n,) 0 on open faces, 1 deep in cracks and corners
    edge: np.ndarray      # (n,) 0 on faces, 1 on sharp outer edges
    bed: np.ndarray       # (n,) position across the beds, in meters
    depth: np.ndarray     # (n,) depth below the turf


class Plan:
    """The island seen from above: its outline, the lie of its top and how deep it hangs at each spot."""

    def __init__(self, p, seed: int):
        self.p, self.seed = p, int(seed)
        rng = np.random.default_rng([self.seed & 0x7FFFFFFF, 6151])
        # the main point hangs a little off center, lesser ones around it
        a = rng.uniform(0.0, 2.0 * np.pi)
        at = [0.10 * p.radius * np.array([np.cos(a), np.sin(a)])]
        depth, reach = [p.depth], [0.98 * p.radius]
        for i in range(p.spurs):
            b = a + GOLDEN * (i + 1) + rng.normal(0.0, 0.25)
            r = p.radius * rng.uniform(0.30, 0.62)
            at.append(r * np.array([np.cos(b), np.sin(b)]))
            depth.append(p.depth * rng.uniform(0.34, 0.62))
            reach.append(p.radius * rng.uniform(0.22, 0.38))
        self.points, self.depths, self.reaches = np.array(at), np.array(depth), np.array(reach)

    # ------------------------------------------------------------------- outline and top
    def edge(self, angle: np.ndarray) -> np.ndarray:
        """Distance of the turf's edge from the middle in the direction ``angle`` (radians)."""
        p, c, s = self.p, np.cos(angle), np.sin(angle)
        broad = noise2(1.1 * c + 3.7, 1.1 * s - 1.9, self.seed + 11)
        bays = noise2(2.9 * c - 5.1, 2.9 * s + 2.3, self.seed + 12)
        torn = fbm2(9.0 * c, 9.0 * s, self.seed + 13, 4, 0.55)
        return p.radius * (1.0 + p.outline * (1.1 * broad + 0.55 * bays + 0.16 * torn))

    def across(self, x, y) -> np.ndarray:
        """0 in the middle of the island, 1 at the edge of the turf, more beyond it."""
        return np.hypot(x, y) / self.edge(np.arctan2(y, x))

    def lie(self, x, y) -> np.ndarray:
        """Height of the ground if the turf went on past the edge."""
        p = self.p
        r = np.hypot(x, y) / p.radius
        waves = 0.65 * noise2(np.asarray(x) / 4.2, np.asarray(y) / 4.2, self.seed + 21) + 0.35 * noise2(np.asarray(x) / 1.5, np.asarray(y) / 1.5, self.seed + 22)
        rise = p.mound * (1.0 - np.minimum(r, 1.4) ** 2)
        middle = p.mound + p.relief * float(0.65 * noise2(0.0, 0.0, self.seed + 21) + 0.35 * noise2(0.0, 0.0, self.seed + 22))
        return rise + p.relief * waves - middle       # the middle of the island is at height 0

    def height(self, x, y) -> np.ndarray:
        """Height of the turf: it rolls over at the edge, where nothing holds it from below."""
        slack = _step(self.across(x, y), 1.0 - 0.75 / self.p.radius, 1.0 + 0.1 / self.p.radius)
        return self.lie(x, y) - 0.30 * self.p.overhang / 0.35 * slack ** 1.6

    # ----------------------------------------------------------------------- underside
    def hang(self, x, y) -> np.ndarray:
        """How far below the turf the rock reaches at each spot; 0 and less where there is none."""
        p = self.p
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        bent = p.raggedness * 0.9
        wx = x + bent * noise2(x / 2.6, y / 2.6, self.seed + 31)
        wy = y + bent * noise2(x / 2.6 + 9.0, y / 2.6, self.seed + 32)
        out = np.full(np.shape(x), -1.0)
        for i, (c, d, r) in enumerate(zip(self.points, self.depths, self.reaches)):
            t = np.clip(1.0 - np.hypot(wx - c[0], wy - c[1]) / r, 0.0, 1.0)
            power = 0.75 + 1.1 * p.taper if i == 0 else 0.8 + 0.5 * p.taper
            out = np.maximum(out, np.where(t > 0.0, d * t ** power, -1.0))
        rough = 1.0 + 0.55 * p.raggedness * noise2(wx / 1.9, wy / 1.9, self.seed + 33)
        base = p.soil_depth * (0.9 + 0.5 * noise2(x / 2.2, y / 2.2, self.seed + 34)) + 0.5 * p.block_size
        side = _step(self.across(x, y), 1.0 - 0.9 * p.overhang / p.radius * 3.0, 0.80)
        return np.where(out > 0.0, np.maximum(out * rough, base * side), -1.0)


class RockField:
    """Distance to the surface of the broken rock (negative inside)."""

    def __init__(self, plan: Plan):
        p, self.plan = plan.p, plan
        self.seed = plan.seed
        rng = np.random.default_rng([self.seed & 0x7FFFFFFF, 6211])
        strike, dip = rng.uniform(0.0, 2.0 * np.pi), np.radians(p.bed_tilt)
        up = np.array([np.sin(dip) * np.cos(strike), np.sin(dip) * np.sin(strike), np.cos(dip)])
        one = np.cross(up, [np.cos(strike + 0.6), np.sin(strike + 0.6), 0.0])
        one /= np.linalg.norm(one)
        #: rows are the three joint directions; the last is square to the beds
        self.frame = np.stack([one, np.cross(up, one), up])
        size = p.block_size
        self.coarse = _Lattice(self.frame, np.array([1.15, 0.78, 1.05]) * size, 0.46, self.seed + 41)
        self.fine = _Lattice(self.frame, np.array([0.46, 0.34, 0.38]) * size, 0.60, self.seed + 42)
        reach = 1.15 * p.radius
        self.lo, self.hi = np.array([-reach, -reach, -1.35 * p.depth]), np.array([reach, reach, 1.0])
        self.coarse.keep(self.lo, self.hi, self._belongs)
        self.fine.keep(self.lo, self.hi, self._unbroken)

    def _belongs(self, q: np.ndarray, rand: np.ndarray) -> np.ndarray:
        """Whether a large block is part of the island, from the place of its middle."""
        p, plan = self.plan.p, self.plan
        below = plan.lie(q[:, 0], q[:, 1]) - q[:, 2]
        hang = plan.hang(q[:, 0], q[:, 1])
        # rock stands up into the soil here and there, more of it with a high rock_show
        cover = p.soil_depth * (1.15 - 0.9 * p.rock_show) * (0.75 + 0.5 * rand) + 0.30 * p.block_size
        rim = plan.across(q[:, 0], q[:, 1]) < 0.93 - 0.35 * p.overhang / p.radius
        return (below < hang - 0.30 * p.block_size) & (below > cover) & rim

    def _unbroken(self, q: np.ndarray, rand: np.ndarray) -> np.ndarray:
        """Whether a small block is still in place: those at the corners of large ones often are not."""
        inside = -self.coarse.distance(q.astype(np.float32))[0]
        size = self.plan.p.block_size
        return inside > size * (0.42 * rand ** 1.5 * (0.35 + 0.65 * self.plan.p.raggedness) - 0.05)

    def __call__(self, q: np.ndarray, finest: float = 0.0) -> np.ndarray:
        p = self.plan.p
        q = np.asarray(q, np.float32)
        # joints run on for meters but bend a little, which also makes blocks larger here and smaller there
        bent = q + 0.34 * p.block_size * noise3(q / 3.1, self.seed + 51, 3) + 0.035 * p.block_size * noise3(q / 0.7, self.seed + 52, 3)
        big, seam = self.coarse.distance(bent)
        small, chink = self.fine.distance(bent)
        f = np.maximum(big, small)
        # joints between large blocks stand open at the surface and close a little way in; those between
        # small ones are only creases
        gape = np.clip(1.6 * noise3(q / 1.3 + 5.0, self.seed + 53) + 0.15, 0.0, 1.0)
        f = np.maximum(f, 0.075 * p.block_size * gape * np.clip(1.0 + f / 0.28, 0.0, 1.0) - seam)
        f = f + 0.045 * p.block_size * np.clip(1.0 - seam / (0.07 * p.block_size), 0.0, 1.0) ** 2
        f = f + 0.025 * p.block_size * np.clip(1.0 - chink / (0.075 * p.block_size), 0.0, 1.0) ** 2
        near = np.abs(f) < 0.5
        s = q[near]
        relief = 0.030 * fbm3(s * 1.5, self.seed + 61, 3) + 0.016 * fbm3(s * 6.0, self.seed + 62, 3, 0.55)
        flakes = 0.055 * scars3(s * 2.2, self.seed + 63, 1.1) + 0.026 * scars3(s * 6.0 + 3.0, self.seed + 64, 1.1)
        level = s @ self.frame[2].astype(np.float32)
        ledges = 0.022 * noise2(level * 3.4, 0.4 * fbm3(s * 0.6, self.seed + 65, 2), self.seed + 66)
        f[near] += p.roughness * (relief - flakes + ledges + 0.012)
        return f


class _Lattice:
    """Blocks between joints: the cells around jittered lattice points, in the frame of the joints."""

    def __init__(self, frame: np.ndarray, size: np.ndarray, jitter: float, seed: int):
        self.to_cell = (frame / size[:, None]).astype(np.float32)      # world to lattice units
        self.to_world = frame.T * size[None, :]
        self.jitter, self.seed = jitter, seed

    def keep(self, lo: np.ndarray, hi: np.ndarray, test) -> None:
        """Place the lattice points that matter between ``lo`` and ``hi`` and ask ``test`` which blocks stay."""
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        cells = corners @ self.to_cell.T
        self.first = np.floor(cells.min(axis=0)).astype(np.int64) - 3
        self.count = np.ceil(cells.max(axis=0)).astype(np.int64) + 4 - self.first
        rng = np.random.default_rng([self.seed & 0x7FFFFFFF, 6311])
        index = np.stack(np.meshgrid(*[np.arange(n) for n in self.count], indexing="ij"), axis=-1).reshape(-1, 3)
        place = index + self.first + 0.5 + self.jitter * (rng.random((len(index), 3)) - 0.5)
        # every other row is set over, as in a wall
        place[:, 0] += 0.35 * ((index[:, 2] + index[:, 1]) % 2)
        self.place = place.astype(np.float32)
        self.kept = test(place @ self.to_world.T, rng.random(len(index)))

    def distance(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the outside of the kept blocks, and to the joint with the next kept block, in meters."""
        best, who = self._nearest(q @ self.to_cell.T)

        def face(a, b):
            """Distance to the plane halfway between two lattice points, positive on the side of ``b``."""
            across = self.place[who[b]] - self.place[who[a]]
            steep = np.linalg.norm(across @ self.to_cell, axis=1)     # world gradient of the squared difference
            return (best[a] - best[b]) / np.maximum(2.0 * steep, 1e-6)

        none, all_kept = best[0] > 1e5, best[2] > 1e5
        out = np.where(none, 0.6, np.where(all_kept, -0.6, np.clip(face(0, 2), -0.6, 0.6)))
        seam = np.where(best[1] > 1e5, 0.6, np.clip(-face(0, 1), 0.0, 0.6))
        return out.astype(np.float32), seam.astype(np.float32)

    def _nearest(self, u: np.ndarray) -> tuple[list, list]:
        """Squared distances to the nearest kept block, the second kept one and the nearest lost one, and which they are."""
        if native.core and u.dtype == np.float32:
            return native.core.blocks(u, self.place, self.kept, self.first.tolist(), self.count.tolist())
        base = np.floor(u).astype(np.int64) - self.first
        n = len(u)
        best = [np.full(n, 1e6, np.float32) for _ in range(3)]       # nearest kept, second kept, nearest lost
        who = [np.zeros(n, np.int64) for _ in range(3)]
        _, ny, nz = self.count
        limit = self.count - 1
        for dx in (-1, 0, 1):
            ix = np.clip(base[:, 0] + dx, 0, limit[0]) * ny * nz
            for dy in (-1, 0, 1):
                ixy = ix + np.clip(base[:, 1] + dy, 0, limit[1]) * nz
                for dz in (-1, 0, 1):
                    i = ixy + np.clip(base[:, 2] + dz, 0, limit[2])
                    d = u - self.place[i]
                    d2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
                    kept = self.kept[i]
                    first = kept & (d2 < best[0])
                    second = kept & ~first & (d2 < best[1])
                    best[1] = np.where(first, best[0], np.where(second, d2, best[1]))
                    who[1] = np.where(first, who[0], np.where(second, i, who[1]))
                    best[0], who[0] = np.where(first, d2, best[0]), np.where(first, i, who[0])
                    lost = ~kept & (d2 < best[2])
                    best[2], who[2] = np.where(lost, d2, best[2]), np.where(lost, i, who[2])
        return best, who


class SoilField:
    """Distance to the surface of the soil under the turf (negative inside)."""

    def __init__(self, plan: Plan):
        self.plan, self.seed = plan, plan.seed
        p = plan.p
        reach = 1.15 * p.radius
        self.lo, self.hi = np.array([-reach, -reach, -2.2 * p.soil_depth - 0.6]), np.array([reach, reach, 0.6])

    def __call__(self, q: np.ndarray, finest: float = 0.0) -> np.ndarray:
        p, plan = self.plan.p, self.plan
        q = np.asarray(q, np.float32)
        x, y, z = q[:, 0].astype(np.float64), q[:, 1].astype(np.float64), q[:, 2].astype(np.float64)
        turn = np.arctan2(y, x)
        r, edge = np.hypot(x, y), plan.edge(turn)
        below = plan.lie(x, y) - z
        # soil slumps back under the turf: hollow just below the roots, then leaning in toward the rock
        along = edge * turn
        bays = noise2(along / 1.9, below * 0.25, self.seed + 71)
        rills = np.abs(noise2(along / 0.55, below * 0.35 + 7.0, self.seed + 72))
        back = p.overhang * (0.65 + 0.7 * bays) + 0.62 * np.maximum(below - 0.10, 0.0) ** 1.15 + 0.16 * p.raggedness * (1.0 - 2.0 * rills)
        side = (r - (edge - back)) * 0.84
        floor = p.soil_depth * (0.85 + 0.75 * noise2(x / 1.7, y / 1.7, self.seed + 73) + 0.35 * noise2(x / 0.6, y / 0.6, self.seed + 74))
        under = below - floor
        lid = -(below - 0.05)
        k = 0.22
        h = np.clip(0.5 + 0.5 * (side - under) / k, 0.0, 1.0)
        f = np.maximum(under + (side - under) * h + k * h * (1.0 - h), lid).astype(np.float32)
        near = np.abs(f) < 0.5
        s = q[near]
        clods = 0.13 * scars3(s * 2.9, self.seed + 75, 0.5) + 0.065 * scars3(s * 7.5, self.seed + 76, 0.5)
        crumbs = 0.07 * fbm3(s * 2.0, self.seed + 77, 4, 0.62) + 0.022 * fbm3(s * 12.0, self.seed + 78, 2)
        f[near] += (0.5 + 0.7 * p.raggedness) * (crumbs + clods - 0.04) * np.clip(4.0 * below[near], 0.15, 1.0)
        return f


def extract(field, cell: float, plan: Plan, axis: np.ndarray, largest: bool) -> Solid:
    """Mesh the surface of a field and work out what its shader needs to know."""
    counts = (np.ceil((field.hi - field.lo) / cell / 4.0).astype(int) + 1) * 4 + 1
    values = _sample_field(_in_parts(field), field.lo, cell, counts, cell)
    for a in range(3):
        for end in (0, -1):
            face = [slice(None)] * 3
            face[a] = end
            values[tuple(face)] = np.maximum(values[tuple(face)], 0.5 * cell)
    points, quads = surface_nets(values, field.lo, cell)
    if largest:
        points, quads = _largest_piece(points, quads)
    gradient = _gradient(_in_parts(field), points, 0.5 * cell, cell)
    size2 = np.maximum(np.einsum("ij,ij->i", gradient, gradient), 0.25)
    move = -(_in_parts(field)(points, cell) / size2)[:, None] * gradient
    far = np.linalg.norm(move, axis=1, keepdims=True)
    points = points + move * np.minimum(1.0, 0.6 * cell / np.maximum(far, 1e-9))
    normal = gradient / np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), 1e-9)
    cavity, edge = np.zeros(len(points)), np.zeros(len(points))
    for h, weight in ((0.05, 0.40), (0.14, 0.35), (0.32, 0.25)):
        cavity += weight * np.clip(1.0 - _look_up(values, field.lo, cell, points + normal * h) / h, 0.0, 1.0)
        edge += weight * np.clip(1.0 + _look_up(values, field.lo, cell, points - normal * h) / h, 0.0, 1.0)
    depth = plan.lie(points[:, 0], points[:, 1]) - points[:, 2]
    return Solid(points, quads, normal, cavity, edge, points @ axis, depth)


def _in_parts(field, most: int = 400_000):
    """The same field, worked out a few hundred thousand points at a time to save memory."""
    def call(q, finest=0.0):
        if len(q) <= most:
            return field(q, finest)
        return np.concatenate([field(q[i:i + most], finest) for i in range(0, len(q), most)])
    return call


# ------------------------------------------------------------------------------------------- turf

def turf(plan: Plan, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """The lid of the island as (points, quads): a round sheet that rolls over at the edge. Grass grows on it."""
    p = plan.p
    around = int(np.ceil(2.0 * np.pi * p.radius / cell / 4.0)) * 4
    angle = np.arange(around) * 2.0 * np.pi / around
    edge = plan.edge(angle)
    inner = np.linspace(0.0, 1.0, int(np.ceil(p.radius / cell)) + 1)[1:]
    radius = edge[None, :] * inner[:, None]
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    z = plan.height(x, y)
    # the last strip bends down and in, to disappear in the lip
    x = np.vstack([x, (edge - 0.02) * np.cos(angle)])
    y = np.vstack([y, (edge - 0.02) * np.sin(angle)])
    z = np.vstack([z, z[-1] - 0.05])
    points = np.concatenate([[[0.0, 0.0, float(plan.height(0.0, 0.0))]], np.stack([x, y, z], axis=-1).reshape(-1, 3)])
    rings = len(x)
    i, j = np.meshgrid(np.arange(rings - 1), np.arange(around), indexing="ij")
    k = (j + 1) % around
    quads = 1 + np.stack([i * around + j, (i + 1) * around + j, (i + 1) * around + k, i * around + k], axis=-1).reshape(-1, 4)
    # the innermost ring closes to the middle with narrow quads that share a corner
    j = np.arange(0, around, 2)
    middle = np.stack([np.zeros(len(j), int), 1 + j, 1 + (j + 1) % around, 1 + (j + 2) % around], axis=-1)
    return points, np.concatenate([middle, quads])


def lip(plan: Plan, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """The torn edge of the turf as (points, quads): a ragged curtain of dark earth and root felt that hangs from the
    rim, longer in some places than in others, and closes to the soil behind it."""
    p = plan.p
    around = int(np.ceil(2.0 * np.pi * p.radius / cell))
    angle = np.arange(around) * 2.0 * np.pi / around
    edge, c, s = plan.edge(angle), np.cos(angle), np.sin(angle)
    ax, ay = p.radius * c, p.radius * s             # meters along the rim, for the noise
    length = 0.15 + 0.16 * noise2(ax / 1.1, ay / 1.1, plan.seed + 81) + 0.12 * noise2(ax / 0.32, ay / 0.32, plan.seed + 82) + 0.05 * noise2(ax / 0.11, ay / 0.11, plan.seed + 83)
    length = np.maximum(length, 0.03)
    rim = plan.height(edge * c, edge * s)
    down = np.array([0.0, 0.15, 0.32, 0.50, 0.68, 0.85, 1.0, 0.97, 0.85, 0.70])
    back = np.array([0.025, 0.0, 0.0, 0.01, 0.025, 0.045, 0.08, 0.16, 0.30, 0.60])
    r = edge[None, :] - back[:, None]
    points = np.stack([r * c, r * s, rim[None, :] - 0.01 - down[:, None] * length[None, :]], axis=-1).reshape(-1, 3)
    lumps = 0.075 * noise3(points / 0.30, plan.seed + 84) + 0.035 * noise3(points / 0.10, plan.seed + 85)
    lumps *= np.repeat(np.clip(6.0 * down, 0.0, 1.0), around)
    points += lumps[:, None] * np.stack([np.tile(c, len(down)), np.tile(s, len(down)), np.zeros(len(points))], axis=1)
    i, j = np.meshgrid(np.arange(len(down) - 1), np.arange(around), indexing="ij")
    k = (j + 1) % around
    return points, np.stack([i * around + j, (i + 1) * around + j, (i + 1) * around + k, i * around + k], axis=-1).reshape(-1, 4)


# ------------------------------------------------------------------------------------------ roots

def tubes(paths: np.ndarray, radii: np.ndarray, sides: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Tubes along paths (n, k, 3) with radii (n, k), as (points, quads)."""
    n, k, _ = paths.shape
    t = np.gradient(paths, axis=1)
    t /= np.maximum(np.linalg.norm(t, axis=2, keepdims=True), 1e-9)
    side = np.cross(t, np.array([0.31, 0.17, 0.94]))
    side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-6)
    other = np.cross(t, side)
    a = 2.0 * np.pi * np.arange(sides) / sides
    ring = side[:, :, None] * np.cos(a)[None, None, :, None] + other[:, :, None] * np.sin(a)[None, None, :, None]
    points = (paths[:, :, None] + radii[:, :, None, None] * ring).reshape(-1, 3)
    b, i, j = np.meshgrid(np.arange(n), np.arange(k - 1), np.arange(sides), indexing="ij")
    base = b * k * sides
    quads = np.stack([base + i * sides + j, base + i * sides + (j + 1) % sides,
                      base + (i + 1) * sides + (j + 1) % sides, base + (i + 1) * sides + j], axis=-1).reshape(-1, 4)
    return points, quads


def _wander(rng, start, heading, length, steps: int, fall: float, crook: float) -> np.ndarray:
    """Paths (n, steps, 3) that set out along ``heading``, sag by ``fall`` per meter and wander."""
    n = len(start)
    path = np.zeros((n, steps, 3))
    path[:, 0] = start
    d = heading / np.linalg.norm(heading, axis=1, keepdims=True)
    step = (length / (steps - 1))[:, None]
    for i in range(1, steps):
        d = d + step * np.array([0.0, 0.0, -fall]) + crook * rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        path[:, i] = path[:, i - 1] + step * d
    return path


def roots(plan: Plan, soil: Solid) -> list[tuple[np.ndarray, np.ndarray]]:
    """Torn roots that hang out of the soil, as a list of (points, quads): thick ones with their side roots, then the fine fringe."""
    p = plan.p
    rng = np.random.default_rng([plan.seed & 0x7FFFFFFF, 6421])
    out = []
    side = (soil.normal[:, 2] < 0.55) & (soil.depth > 0.12)
    if p.roots > 0 and side.any():
        # thick roots leave the soil at the sides, most of them in the upper half of it
        weight = np.where(side, np.exp(-soil.depth / (0.55 * p.soil_depth)), 0.0)
        pick = rng.choice(len(soil.points), p.roots, p=weight / weight.sum())
        at, normal = soil.points[pick], soil.normal[pick]
        size = rng.random(p.roots) ** 2.2
        length = p.root_length * (0.35 + 0.9 * size) * rng.uniform(0.7, 1.2, p.roots)
        thick = 0.006 + 0.026 * size
        outward = normal + np.array([0.0, 0.0, -0.35]) + 0.45 * rng.normal(size=(p.roots, 3))
        steps = 22
        path = _wander(rng, at - 0.10 * normal, outward, length + 0.10, steps, 2.6, 0.16)
        taper = np.linspace(1.0, 0.0, steps) ** 0.8
        out.append(tubes(path, thick[:, None] * (0.14 + 0.86 * taper)[None], 7))
        # two generations of side roots
        parents, sizes, lengths = path, thick, length
        for share, count in ((0.45, 5), (0.40, 4)):
            owner = np.repeat(np.arange(len(parents)), count)
            node = rng.integers(4, parents.shape[1] - 1, len(owner))
            start = parents[owner, node]
            ahead = parents[owner, node] - parents[owner, node - 1]
            ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
            heading = ahead + 0.8 * rng.normal(size=(len(owner), 3))
            left = 1.0 - node / parents.shape[1]
            thin = np.maximum(sizes[owner] * share * (0.3 + 0.7 * left), 0.0012)
            reach = lengths[owner] * share * rng.uniform(0.5, 1.3, len(owner))
            branch = _wander(rng, start, heading, reach, 12, 3.0, 0.20)
            out.append(tubes(branch, thin[:, None] * np.linspace(1.0, 0.25, 12)[None], 4))
            parents, sizes, lengths = branch, thin, reach
    count = int(p.fringe * 2.0 * np.pi * p.radius)
    if count > 0:
        # hair roots under the lip of the turf
        a = rng.uniform(0.0, 2.0 * np.pi, count)
        edge = plan.edge(a)
        r = edge - 0.02 - 0.30 * rng.random(count) ** 1.5
        x, y = r * np.cos(a), r * np.sin(a)
        start = np.stack([x, y, plan.height(edge * np.cos(a), edge * np.sin(a)) - 0.06], axis=1)
        heading = np.stack([0.35 * np.cos(a), 0.35 * np.sin(a), np.full(count, -1.0)], axis=1) + 0.35 * rng.normal(size=(count, 3))
        length = 0.06 + 0.32 * rng.random(count) ** 2.0
        path = _wander(rng, start, heading, length, 7, 3.0, 0.20)
        thick = 0.0009 + 0.0016 * rng.random(count)
        out.append(tubes(path, thick[:, None] * np.linspace(1.0, 0.4, 7)[None], 3))
    return out
