"""Density of a soft layered sheet of high cloud, altostratus thinning into cirrostratus, in plain numpy.

A cumulus is heaped up by rising air. A sheet is the opposite: moist air slides slowly upward over a wide
area, and the wind draws whatever condenses out into long threads. It has no billows and no hard edge
anywhere, and the sun and the land show through it where it is thin. It is built from that:

1. Veils. The sheet is a stack of thin veils, one above the other. Each has a soft skin on both sides, a
   height that rises and falls in long gentle waves, and trails of falling ice under it that lag behind
   where the wind is slower below.
2. Streaks. The water in a veil is a sum of noises stretched along the wind, each narrower than the one
   before and longer for its width. The exponential of that sum gives fine bright threads in a smooth
   veil. A slow sideways bend keeps the threads from running dead straight.
3. Openings. One broad noise, shared by all veils and varied a little in each, says where the sheet closes
   and where it thins out. The veils end at slightly different places, so an opening is a slope of light
   and not a hole.
4. Wind. Every veil travels with the wind at its own height, so the veils slide over each other, and the
   pattern of each changes slowly on the way. Nothing is stretched without end by the shear, and any
   moment can be worked out without the ones before it.

All patterns are functions of place, seed and time alone and are evaluated from smooth gradient noise, not
read from a table, so the sheet has no creases, two grids of different fineness show the same cloud, and
nothing pops from one moment to the next.

Nothing here imports Blender. Times are in minutes, lengths in meters, wind speeds in meters per second.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from ..ground.terrain_noise import noise3
from .density import smoothstep

WORKERS = 6
NOISE_STD = 0.286                      # of noise3, to turn it into units of its standard deviation
REACH = 2.7                            # a veil ends this many half-thicknesses from its middle, where its skin is at 0.07 percent
OCTAVES = 5                            # noises in the threads of a veil, each finer than the one before
CEILING = 3.0                          # density bends over softly toward this, so that no thread turns solid
FAINT = 1.5e-3                         # thinner than this is clear air


@dataclass
class Box:
    """A regular grid with its own spacing along each axis: ``origin`` is the center of voxel (0, 0, 0)."""

    origin: np.ndarray
    voxel: tuple[float, float, float]
    shape: tuple[int, int, int]


@dataclass
class Veil:
    """One veil of the sheet, before its patterns are worked out."""

    key: int                           # seed of its own noises
    height: float                      # middle, in meters above the base
    half: float                        # half-thickness in meters
    share: float                       # share of the sheet's water
    speed: float                       # wind at its height, m/s
    heading: float                     # turn of its streaks from the wind at the base, in radians
    slant: float                       # meters its threads lean sideways for every meter of height


def _noise(u: np.ndarray, v: np.ndarray, cell_u: float, cell_v: float, phase: float, seed: int, turn: float = 0.0) -> np.ndarray:
    """Smooth noise with a standard deviation near 1 whose features are ``cell_u`` long and ``cell_v`` wide."""
    a, b = u / cell_u, v / cell_v
    c, s = math.cos(turn), math.sin(turn)
    p = np.empty((*np.broadcast_shapes(a.shape, b.shape), 3), np.float32)
    p[..., 0], p[..., 1], p[..., 2] = c * a - s * b + 11.7, s * a + c * b - 5.3, phase
    return noise3(p, seed) / np.float32(NOISE_STD)


def stack(thickness: float, seed: int, veils: int, edge_softness: float, curl: float, base_water: float, drift: float,
          shear: float) -> list[Veil]:
    """The veils from the lowest to the highest."""
    rng = np.random.default_rng([seed, 29])
    share = rng.uniform(0.7, 1.3, veils) * (base_water + (1.0 - base_water) * np.minimum(1.6 * (np.arange(veils) + 0.5) / veils, 1.0))
    share /= share.sum()
    out = []
    for k in range(veils):
        level = (k + 0.5 + rng.uniform(-0.25, 0.25)) / veils
        half = thickness * (0.02 + 0.08 * edge_softness) * rng.uniform(0.75, 1.3)
        height = thickness * (0.12 + 0.76 * level)
        # the wind turns a little with height, so the threads of one veil cross those of the next at a small angle
        heading = curl * (0.30 * (level - 0.5) + rng.uniform(-0.08, 0.08))
        out.append(Veil(int(rng.integers(1 << 30)), height, half, float(share[k]), drift + shear * height / 1000.0, heading,
                        float(rng.choice((-1.0, 1.0)) * rng.uniform(1.2, 2.6))))
    return out


def _outline(size, wind: float, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Distance from the middle as a share of the ellipse the sheet covers: 1 on its edge."""
    x = u * math.sin(wind) - v * math.cos(wind)
    y = u * math.cos(wind) + v * math.sin(wind)
    return np.hypot(x / (0.5 * size[0]), y / (0.5 * size[1])).astype(np.float32)


def sheet_cloud(size, spacing, seed: int, *, time: float = 0.0, wind: float = 0.5 * math.pi, ring=(0.0, math.inf), cells=None,
                veils: int = 7, coverage: float = 0.9, streak_length: float = 2600.0, streak_width: float = 420.0,
                curl: float = 0.5, wispiness: float = 0.4, undulation: float = 0.08, wave_length: float = 1200.0,
                trails: float = 0.5, edge_softness: float = 0.5, base_water: float = 0.45, unevenness: float = 0.35, drift: float = 10.0,
                shear: float = 8.0, renewal: float = 45.0) -> tuple[np.ndarray, Box]:
    """Density of the sheet at a moment. The first axis runs along the wind, the second to its left, the third up.

    ``size`` is width, depth and thickness of the area in meters, an ellipse whose rim fades out, and ``wind``
    the bearing of the wind in it, in radians. ``spacing`` is the distance between voxels along each axis.
    ``ring`` (inner, outer) keeps only what lies between two radii, so that a fine middle fits into a coarse surrounding.
    The part that begins at a radius and the part that ends there are cut along the same line, which follows ``cells``, the
    spacing of the coarser of the two grids (its own when left out). They do not lie over each other: Cycles does not add
    up two volumes in the same place, and a strip in which they fade into each other comes out too thin.

    The mean over height of a closed part of the sheet is 1. The other settings are documented in
    ``geosky.sky.clouds.CloudParams``.
    """
    thickness = float(size[2])
    layers = stack(thickness, seed, veils, edge_softness, curl, base_water, drift, shear)
    slope = 1.2 + 4.0 * trails                      # meters a trail lags behind for every meter it hangs down
    longest = 1.0 + 2.2 * trails                    # how much farther a veil reaches down than up
    top = max(w.height + REACH * w.half for w in layers) + 2.5 * undulation * thickness
    bottom = min(w.height - REACH * longest * w.half for w in layers) - 2.5 * undulation * thickness
    reach = [min(ring[1], 0.5 * math.hypot(size[0] * a, size[1] * b)) for a, b in
             ((math.sin(wind), math.cos(wind)), (math.cos(wind), math.sin(wind)))]
    counts = [int(math.ceil(r / d)) for r, d in zip(reach, spacing)]
    levels = np.arange(math.floor(bottom / spacing[2]), math.ceil(top / spacing[2]) + 1) * spacing[2]
    u = np.arange(-counts[0], counts[0] + 1)[:, None] * float(spacing[0])
    v = np.arange(-counts[1], counts[1] + 1)[None, :] * float(spacing[1])

    r = np.hypot(u, v).astype(np.float32)
    area = 1.0 - smoothstep(_outline(size, wind, u, v), 0.62, 1.0)
    if math.isfinite(ring[1]) or ring[0] > 0.0:
        cu, cv = cells or spacing[:2]
        # one cell short of the radius, so that the middle ends inside its grid
        cut = np.hypot(np.rint(u / cu) * cu, np.rint(v / cv) * cv) + cu
        area = area * ((cut >= ring[0]) & (cut < ring[1]))

    # Above and below its middle a veil reads its pattern from a little farther along and to one side, so that
    # its threads hang at a slant. The patterns need that much room around the grid.
    far = max(REACH * longest * w.half + 2.5 * undulation * thickness for w in layers)
    room = [int(math.ceil(slope * far / spacing[0])) + 2, int(math.ceil(max(abs(w.slant) for w in layers) * far / spacing[1])) + 2]
    wide, broadside = (np.arange(-n - m, n + m + 1) * float(d) for n, m, d in zip(counts, room, spacing))
    wide, broadside = wide[:, None], broadside[None, :]

    # What all veils share travels with the wind in the middle of the sheet.
    gone = 60.0 * time * (drift + 0.5 * shear * thickness / 1000.0)
    phase, key = time / renewal, int(np.random.default_rng([seed, 31]).integers(1 << 30))
    wave = _noise(u - gone, v, wave_length, 2.6 * wave_length, 0.7 * phase, key + 1, 0.12)
    # Threads that go through the whole stack, so that it does not average out to an even white.
    bent = broadside + 0.09 * curl * streak_length * _noise(wide - gone, broadside, 1.6 * streak_length, 1.6 * streak_length, 0.5 * phase, key + 2)
    common = 0.8 * _noise(wide - gone, bent, 1.2 * streak_length, 1.5 * streak_width, phase, key + 3)
    broad = _noise(wide - gone, broadside, 1.7 * streak_length, 0.75 * streak_length, 0.5 * phase, key)
    limit = NormalDist().inv_cdf(1.0 - min(coverage, 0.999))
    soft = 0.5 + 0.9 * edge_softness
    contrast = 0.2 + 1.0 * wispiness

    def patterns(w: Veil) -> tuple:
        """Water (on the longer axis), height, and half-thickness upward and downward of one veil."""
        c, s = math.cos(w.heading), math.sin(w.heading)

        def carried(a, b):
            return c * a + s * b - 60.0 * time * w.speed, c * b - s * a

        a, b = carried(wide, broadside)
        bend = _noise(a, b, 1.3 * streak_length, 1.3 * streak_length, 0.5 * phase, w.key)
        b = b + curl * 0.11 * streak_length * bend
        # Threads too fine for this grid are left out of it, and the rest keep the strength they have on a fine one.
        weights = [(0.48 + 0.28 * wispiness) ** k for k in range(OCTAVES)]
        whole = 0.64 + sum(q * q for q in weights)
        threads, shown = common, 0.64
        for k, q in enumerate(weights):
            if k and streak_width / 2.1 ** k < 2.0 * spacing[1]:
                break
            threads = threads + np.float32(q) * _noise(a, b, streak_length / 1.5 ** k, streak_width / 2.1 ** k, phase * 1.3 ** k, w.key + 10 + k, 0.65 * k)
            shown += q * q
        threads = threads * np.float32(contrast / math.sqrt(whole))
        own = 0.72 * broad \
            + 0.69 * _noise(a, b, 1.2 * streak_length, 0.5 * streak_length, 0.6 * phase, w.key + 20)
        closed = smoothstep(own.astype(np.float32), limit - soft, limit + soft)
        water = closed * np.exp(threads - np.float32(0.5 * contrast ** 2 * shown / whole) + np.float32(unevenness) * own)

        a, b = carried(u, v)
        b = b + curl * 0.11 * streak_length * _noise(a, b, 1.3 * streak_length, 1.3 * streak_length, 0.5 * phase, w.key)
        lift = 0.65 * wave + 0.45 * _noise(a, b, 1.5 * wave_length, 1.5 * wave_length, 0.7 * phase, w.key + 30)
        # folds that run with the threads, as in a cloth that hangs loosely
        lift = lift + 0.55 * _noise(a, b, 0.9 * streak_length, 1.3 * streak_width, phase, w.key + 31) \
            + 0.20 * _noise(a, b, 0.5 * streak_length, 0.5 * streak_width, 1.3 * phase, w.key + 32, 0.5)
        middle = w.height + undulation * thickness * 2.5 * np.tanh(lift / 2.5)
        hanging = smoothstep(_noise(a, b, 0.6 * streak_length, 1.2 * streak_width, phase, w.key + 40), -1.2, 1.8)
        up = np.float32(w.half)
        down = w.half * (1.0 + (longest - 1.0) * hanging)
        # each veil keeps its water however far its trails spread it
        gain = w.share * thickness / (0.5 * math.sqrt(math.pi) * (up + down))
        return water.astype(np.float32), middle.astype(np.float32), up, down.astype(np.float32), gain.astype(np.float32)

    with ThreadPoolExecutor(WORKERS) as pool:
        maps = list(pool.map(patterns, layers))
        out = np.zeros((*r.shape, len(levels)), np.float32)

        def fill(j: int) -> None:
            z = float(levels[j])
            total = np.zeros(r.shape, np.float32)
            for w, (water, middle, up, down, gain) in zip(layers, maps):
                away = np.float32(z) - middle
                if away.min() > REACH * up or (away + REACH * down).max() < 0.0:
                    continue
                skin = np.exp(-(away / np.where(away > 0.0, up, down)) ** 2)
                # the trail under a veil is what fell from the part of it that has already moved on
                here = water
                for axis, lean in enumerate((slope, w.slant)):
                    shift = lean * (w.height - z) / spacing[axis] + room[axis]
                    first = min(max(int(math.floor(shift)), 0), 2 * room[axis] - 1)
                    part = np.float32(min(max(shift - first, 0.0), 1.0))
                    low, high = (np.take(here, range(first + n, first + n + r.shape[axis]), axis=axis) for n in (0, 1))
                    here = low + (high - low) * part
                total += gain * skin * here
            total /= np.sqrt(1.0 + (total / np.float32(CEILING)) ** 2)
            total *= area
            total[total < FAINT] = 0.0
            out[:, :, j] = total

        list(pool.map(fill, range(len(levels))))
    return out, Box(np.array([u[0, 0], v[0, 0], levels[0]]), tuple(float(s) for s in spacing), out.shape)
